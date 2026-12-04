//! GPU wiring of the KV manager and the commands that drive it with real dimensions:
//! the round trip against tensors recorded from the reference forward, the canonical-tile probe
//! (decode path vs prefill path), the timing bench and the context budget.

use crate::arena::{Layout, NoEviction, MIB};
use crate::cuda::{self, Context, DeviceBuffer, Dim, Module, PinnedBuffer};
use crate::kv::{Dtype, KvConfig, KvManager, Placement, GLOBAL_VISITS};
use crate::kvtest::{layout_for, staging_layout, Driver, Rows, Synthetic};
use crate::launch;
use crate::mem::{GpuMem, Loc, Mem};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const DESC_REGION: &str = "copy descriptors";
pub const PROBE_REGION: &str = "probe scratch";

/// A GPU-backed manager on its own arena. Field order is drop order: manager, then memory, then context.
pub struct GpuKv {
    pub m: KvManager<GpuMem>,
    pub layout: Layout,
    pub probe_off: u64,
    pub module: Module,
    _host: PinnedBuffer,
    pub arena: DeviceBuffer,
    pub ctx: Context,
}

impl GpuKv {
    pub fn new(cfg: KvConfig, arena_bytes: u64, host_snap_bytes: u64) -> Result<GpuKv, String> {
        let ctx = Context::new(0).map_err(|e| e.to_string())?;
        let module = Module::load(crate::engine::CUBIN).map_err(|e| e.to_string())?;
        let extra = vec![(DESC_REGION.to_string(), MIB), (PROBE_REGION.to_string(), 64 * MIB)];
        let (layout, offs) = layout_for(&cfg, arena_bytes, 4_478_976, &extra)?;
        let nk = cfg.fixed_regions().len();
        let (desc_off, probe_off) = (offs[nk], offs[nk + 1]);
        let arena = DeviceBuffer::alloc(arena_bytes as usize).map_err(|e| e.to_string())?;
        let (_, stage_bytes) = staging_layout(&cfg);
        let host = PinnedBuffer::alloc((stage_bytes + host_snap_bytes) as usize).map_err(|e| e.to_string())?;
        let mem = GpuMem::new(arena.ptr, arena_bytes, host.as_ptr(), host.bytes as u64, desc_off, MIB, &module)?;
        let el = crate::arena::Elastic::new(&layout);
        let pool = crate::kv::HostPool::new(stage_bytes, host_snap_bytes);
        let m = KvManager::new(cfg, mem, el, &offs[..nk], pool)?;
        Ok(GpuKv { m, layout, probe_off, module, _host: host, arena, ctx })
    }
}

// ------------------------------------------------------------------------------------------------
// rows recorded from the reference forward (tools/record_reference.py); branch 0 = the recording
// ------------------------------------------------------------------------------------------------

pub struct Recorded {
    pub dir: PathBuf,
    pub n: u64,
    kv: Vec<[File; 2]>,
    conv: Vec<[File; 4]>,
    head: File,
    pub local: Vec<u32>,
}

fn read_meta_n(dir: &Path) -> Result<u64, String> {
    // meta.json: {"tokens": [...], ...}; the count of tokens is all we need here
    let s = std::fs::read_to_string(dir.join("meta.json")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let v = crate::safetensors::parse_json(s.as_bytes())?;
    match v.get("tokens") {
        Some(crate::safetensors::Json::Arr(a)) => Ok(a.len() as u64),
        _ => Err("meta.json: no tokens".into()),
    }
}

impl Recorded {
    pub fn open(dir: &Path) -> Result<Recorded, String> {
        let n = read_meta_n(dir)?;
        let o = |p: String| File::open(dir.join(&p)).map_err(|e| format!("{p}: {e}"));
        let mut kv = Vec::new();
        let mut conv = Vec::new();
        for v in 0..48 {
            kv.push([o(format!("kv/{v:02}.k.bin"))?, o(format!("kv/{v:02}.v.bin"))?]);
            conv.push([
                o(format!("conv/{v:02}.k.bin"))?,
                o(format!("conv/{v:02}.v.bin"))?,
                o(format!("conv/{v:02}.attn.bin"))?,
                o(format!("conv/{v:02}.mlp.bin"))?,
            ]);
        }
        let local = (0..48u32).filter(|v| !GLOBAL_VISITS.contains(v)).collect();
        Ok(Recorded { dir: dir.to_path_buf(), n, kv, conv, head: o("head.bin".into())?, local })
    }
    fn read(f: &File, row: u64, out: &mut [u8]) {
        f.read_exact_at(out, row * out.len() as u64).expect("recorded row");
    }
}

impl Rows for Recorded {
    fn global(&self, k: usize, s: u32, kv: u32, pos: u64, b: u32, out: &mut [u8]) {
        if b != 0 || k != 0 || pos >= self.n {
            return Synthetic.global(k, s, kv, pos, b, out);
        }
        assert_eq!(out.len(), 2048, "round trip runs with bf16 extents");
        Recorded::read(&self.kv[GLOBAL_VISITS[s as usize] as usize][kv as usize], pos, out);
    }
    fn ring(&self, k: usize, r: usize, s: usize, pos: u64, b: u32, out: &mut [u8]) {
        if b != 0 || k != 0 || pos >= self.n {
            return Synthetic.ring(k, r, s, pos, b, out);
        }
        match r {
            0 => Recorded::read(&self.kv[self.local[s / 2] as usize][s % 2], pos, out),
            1 => Recorded::read(&self.conv[s / 4][s % 4], pos, out),
            _ => Recorded::read(&self.head, pos, out),
        }
    }
}

/// The reference's own SessionState at a chunk boundary (state_{n}/): what its attention and convs
/// read. Compares the manager's rings (and, at the end, the global extents) with it byte for byte.
pub fn compare_with_reference_state<M: Mem>(m: &mut KvManager<M>, rec: &Recorded, n: u64) -> Result<Option<usize>, String> {
    let d = rec.dir.join(format!("state_{n}"));
    if !d.exists() {
        return Ok(None);
    }
    let views = std::fs::read_to_string(d.join("views.json")).map_err(|e| e.to_string())?;
    let views = crate::safetensors::parse_json(views.as_bytes())?;
    let mut checked = 0;
    let field = |v: &crate::safetensors::Json, key: &str| -> u64 {
        match v.get(key) {
            Some(crate::safetensors::Json::Int(i)) => *i,
            _ => 0,
        }
    };
    // read each ring region once, then index it the way a kernel does (slot = position % cap)
    let ring_bytes = |m: &mut KvManager<M>, r: usize| -> Result<(Vec<u8>, Vec<u64>, u64), String> {
        let ring = &m.kinds[0].rings[r];
        let (base, offs, cap, size) = (ring.base, ring.stream_off.clone(), ring.cap(), ring.spec.bytes());
        let mut b = vec![0u8; size as usize];
        m.mem.read(Loc::dev(base), &mut b)?;
        Ok((b, offs, cap))
    };
    let (swa, swa_off, swa_cap) = ring_bytes(m, 0)?;
    for (li, &v) in rec.local.iter().enumerate() {
        let vv = views.get(&v.to_string()).ok_or("views.json: missing visit")?;
        let (start, len) = (field(vv, "start"), field(vv, "length"));
        if start + len != n || len != n.min(1024) {
            return Err(format!("reference view of visit {v}: start {start} len {len} at n {n}"));
        }
        for kv in 0..2 {
            let bytes = std::fs::read(d.join(format!("kv.{v:02}.{}.bin", ["k", "v"][kv]))).map_err(|e| e.to_string())?;
            for i in 0..len {
                let a = (swa_off[2 * li + kv] + ((start + i) % swa_cap) * 2048) as usize;
                if swa[a..a + 2048] != bytes[(i * 2048) as usize..((i + 1) * 2048) as usize] {
                    return Err(format!("SWA visit {v} {} position {} differs from the reference state", ["K", "V"][kv], start + i));
                }
                checked += 1;
            }
        }
    }
    let (conv, conv_off, conv_cap) = ring_bytes(m, 1)?;
    for v in 0..48usize {
        for (j, name) in ["k", "v", "attn", "mlp"].iter().enumerate() {
            let w = if j < 2 { 2048 } else { 4608 };
            let bytes = std::fs::read(d.join(format!("conv.{v:02}.{name}.bin"))).map_err(|e| e.to_string())?;
            for i in 0..3u64 {
                if n + i < 3 {
                    continue; // the reference holds zeros for positions before 0; kernels mask them
                }
                let x = n + i - 3;
                let a = (conv_off[4 * v + j] + (x % conv_cap) * w as u64) as usize;
                if conv[a..a + w] != bytes[(i as usize) * w..(i as usize + 1) * w] {
                    return Err(format!("conv visit {v} {name} position {x} differs from the reference state"));
                }
                checked += 1;
            }
        }
    }
    let e = m.cfg.e;
    let mut ext_bytes: Vec<Vec<u8>> = Vec::new();
    for (s, &v) in GLOBAL_VISITS.iter().enumerate() {
        let p = d.join(format!("kv.{v:02}.k.bin"));
        if !p.exists() {
            continue; // global views are dumped at the final boundary only
        }
        if ext_bytes.is_empty() {
            for i in 0..n.div_ceil(e) as usize {
                let ext = m.kinds[0].log[i].ext.clone();
                let mut b = vec![0u8; (ext.streams as u64 * 2 * ext.plane_bytes()) as usize];
                m.mem.read(Loc::dev(ext.units.offset), &mut b)?;
                ext_bytes.push(b);
            }
        }
        for kv in 0..2u32 {
            let bytes = std::fs::read(d.join(format!("kv.{v:02}.{}.bin", ["k", "v"][kv as usize]))).map_err(|e| e.to_string())?;
            for x in 0..n {
                let plane = (2 * s as u64 + kv as u64) * e * 2048;
                let a = (plane + (x % e) * 2048) as usize;
                if ext_bytes[(x / e) as usize][a..a + 2048] != bytes[(x * 2048) as usize..((x + 1) * 2048) as usize] {
                    return Err(format!("global visit {v} position {x} differs from the reference state"));
                }
                checked += 1;
            }
        }
    }
    Ok(Some(checked))
}

/// One step of a round-trip script.
#[derive(Debug, Clone)]
pub enum Step {
    /// Append the next `t` recorded positions.
    Rec(u64),
    /// Append `t` synthetic positions of branch `b` (a divergent continuation).
    Syn(u64, u32),
    Truncate(u64),
    Snapshot(Placement),
    /// Restore the i-th snapshot taken so far.
    Restore(usize),
    /// Fork the i-th snapshot (becomes a new snapshot index).
    Fork(usize),
}

pub fn chunkings(n: u64) -> Vec<(String, Vec<Step>)> {
    use Step::*;
    let mut v = Vec::new();
    // 1. the recording's own chunks: state_{n} comparisons at every boundary
    v.push(("chunks of 512".to_string(), (0..n.div_ceil(512)).map(|i| Rec(512.min(n - i * 512))).collect()));
    // 2. single tokens (the decode path), then sizes that hit R, R+1, the ring capacity and beyond
    let mut s = Vec::new();
    for _ in 0..300 {
        s.push(Rec(1));
    }
    let mut pos = 300;
    for t in [1u64, 3, 64, 65, 1088, 1100, 7, 999, 63, 2] {
        s.push(Rec(t));
        pos += t;
    }
    while pos < n {
        let t = 700.min(n - pos);
        s.push(Rec(t));
        pos += t;
    }
    v.push(("single tokens, then 1/3/64/65/1088/1100/... (crosses E=4096)".to_string(), s));
    // 3. divergence, rollback, snapshot, restore and fork in the middle of the recording
    let s = vec![
        Rec(2000),
        Snapshot(Placement::Gpu),
        Syn(30, 7),
        Truncate(2000), // rollback within R: no data is recomputed
        Rec(50),
        Syn(1100, 8),   // overwrites the whole SWA window
        Restore(0),     // copy back
        Rec(2096),      // 4096 = E: the tail fills exactly
        Rec(104),       // 4200: the tail is extent 1
        Snapshot(Placement::Host),
        Fork(1),
        Syn(64, 9),     // first writer at the shared frontier: no copy
        Snapshot(Placement::Gpu), // protect the first writer's rows (index 3)
        Restore(2),     // activate the fork
        Syn(10, 10),    // second writer: one tail copy
        Restore(3),     // the first writer's branch is intact
        Restore(1),
        Rec(n - 4200),
    ];
    v.push(("divergence, rollback, restore, fork across the extent edge".to_string(), s));
    v
}

pub struct RoundTrip {
    pub name: String,
    pub checks: usize,
    pub reference_rows: usize,
    pub cow_copies: u64,
    pub restores_copied: u64,
    pub restores_fast: u64,
    pub secs: f64,
}

/// Run one script: after every step, verify every byte a kernel would read (all global rows through
/// the table, every ring window) against the oracle, and against the reference's own state where
/// it was dumped.
pub fn run_script<M: Mem>(m: &mut KvManager<M>, rec: &Recorded, name: &str, script: &[Step], full_every: usize) -> Result<RoundTrip, String> {
    let t0 = Instant::now();
    m.reset()?;
    let mut d = Driver::new(rec, &m.cfg);
    let mut snaps: Vec<(crate::kv::Snapshot, Vec<u32>)> = Vec::new();
    let mut rp = RoundTrip { name: name.into(), checks: 0, reference_rows: 0, cow_copies: 0, restores_copied: 0, restores_fast: 0, secs: 0.0 };
    let c0 = m.counters.clone();
    for (i, st) in script.iter().enumerate() {
        match st {
            Step::Rec(t) => {
                // recorded rows are only valid on the recorded lineage: the history must be all branch 0
                if d.hist.iter().any(|b| *b != 0) {
                    return Err(format!("step {i}: recorded append on a divergent history"));
                }
                for c in chunk_sizes(*t, m.cfg.t_max as u64) {
                    d.append(m, c, 0, &mut NoEviction).map_err(|e| format!("step {i}: {e}"))?;
                }
            }
            Step::Syn(t, b) => {
                for c in chunk_sizes(*t, m.cfg.t_max as u64) {
                    d.append(m, c, *b, &mut NoEviction).map_err(|e| format!("step {i}: {e}"))?;
                }
            }
            Step::Truncate(p) => d.truncate(m, *p).map_err(|e| format!("step {i}: {e}"))?,
            Step::Snapshot(pl) => {
                let s = m.snapshot(*pl).map_err(|e| format!("step {i}: {e}"))?;
                snaps.push((s, d.hist.clone()));
            }
            Step::Restore(j) => {
                let h = snaps[*j].1.clone();
                let copied = d.restore(m, &snaps[*j].0, &h).map_err(|e| format!("step {i}: {e}"))?;
                if copied {
                    rp.restores_copied += 1;
                } else {
                    rp.restores_fast += 1;
                }
            }
            Step::Fork(j) => {
                let f = m.fork(&snaps[*j].0);
                let h = snaps[*j].1.clone();
                snaps.push((f, h));
            }
        }
        if i % full_every == 0 || i + 1 == script.len() || !matches!(st, Step::Rec(1)) {
            d.check(m).map_err(|e| format!("{name}, after step {i} ({st:?}): {e}"))?;
            rp.checks += 1;
            if d.hist.iter().all(|b| *b == 0) {
                if let Some(c) = compare_with_reference_state(m, rec, m.n).map_err(|e| format!("{name}, step {i}: {e}"))? {
                    rp.reference_rows += c;
                }
            }
        }
    }
    rp.cow_copies = m.counters.cow_copies - c0.cow_copies;
    rp.secs = t0.elapsed().as_secs_f64();
    Ok(rp)
}

fn chunk_sizes(t: u64, t_max: u64) -> Vec<u64> {
    let mut v = Vec::new();
    let mut left = t;
    while left > 0 {
        let c = left.min(t_max);
        v.push(c);
        left -= c;
    }
    v
}

// ------------------------------------------------------------------------------------------------
// canonical tiles: the same query row, decode path vs prefill path, must give identical bits
// ------------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KeySrc {
    pub mode: i32,
    pub dtype: i32,
    pub extents: u64,
    pub k_plane_off: u64,
    pub v_plane_off: u64,
    pub e: i32,
    pub _p0: i32,
    pub k_ring: u64,
    pub v_ring: u64,
    pub wr: i32,
    pub _p1: i32,
    pub k_stage: u64,
    pub v_stage: u64,
    pub stage_start: i32,
    pub stage_len: i32,
    pub row_stride: i32,
    pub stage_stride: i32,
}

pub struct Probe {
    f: cuda::Function,
    q: u64,
    out: u64,
    stage: u64,
}
impl Probe {
    pub fn new(g: &GpuKv) -> Result<Probe, String> {
        let base = g.arena.ptr + g.probe_off;
        let mut rng = crate::util::Rng(42);
        let q: Vec<u8> = (0..24 * 128).flat_map(|_| (rng.uniform() * 4.0).to_le_bytes()).collect();
        cuda::memcpy_htod(base, &q).map_err(|e| e.to_string())?;
        Ok(Probe { f: g.module.function("attn_probe").map_err(|e| e.to_string())?, q: base, out: base + 16384, stage: base + 32768 })
    }
    pub fn run(&self, g: &GpuKv, src: KeySrc, lo: i32, x: i32, tile: i32) -> Result<Vec<u8>, String> {
        let (q, out) = (self.q, self.out);
        launch!(self.f, Dim::new((24, 1, 1), 128, 0), &g.m.mem.stream; src, q, lo, x, tile, out).map_err(|e| e.to_string())?;
        g.m.mem.stream.synchronize().map_err(|e| e.to_string())?;
        let mut o = vec![0u8; 24 * 128 * 4];
        cuda::memcpy_dtoh(&mut o, out).map_err(|e| e.to_string())?;
        Ok(o)
    }
}

/// Append recorded chunks; for every chunk longer than R (staged), run the local-attention probe of
/// one local visit for its last queries twice - before commit (keys from ring + the chunk's own rows,
/// copied to device staging) and after commit (all keys from the ring) - and require equal bits.
/// Then compare the global probe through extents with the same keys laid out contiguously.
pub fn probe_canonical(g: &mut GpuKv, rec: &Recorded, local_visit_slot: usize, tile: i32) -> Result<(usize, usize), String> {
    let probe = Probe::new(g)?;
    g.m.reset()?;
    let mut d = Driver::new(rec, &g.m.cfg);
    let elem = 2i32;
    let row = 1024 * elem;
    let (ks, vs) = (2 * local_visit_slot, 2 * local_visit_slot + 1);
    let mut equal = 0;
    let stage_host = staging_layout(&g.m.cfg).0;
    let mut pos = 0u64;
    for t in [700u64, 300, 1100, 37, 1088, 900, 65, 811] {
        let t = t.min(rec.n - pos);
        if t == 0 {
            break;
        }
        d.write_planned(&mut g.m, t, 0, &mut NoEviction).map_err(|e| e.to_string())?;
        let n0 = g.m.n;
        let staged = g.m.ring_write_loc(0, 0, ks, n0).is_none();
        let queries: Vec<u64> = (n0 + t - 4.min(t)..n0 + t).collect();
        let mut before = Vec::new();
        if staged {
            // the step's chunk buffer for this stream: device rows [n0, n0 + t)
            for (si, stage) in [(ks, probe.stage), (vs, probe.stage + 8 * MIB)] {
                let mut buf = vec![0u8; (t * row as u64) as usize];
                g.m.mem.read(Loc::host(stage_host[0][0][si]), &mut buf)?;
                cuda::memcpy_htod(stage, &buf).map_err(|e| e.to_string())?;
            }
            let ring = &g.m.kinds[0].rings[0];
            let base = g.arena.ptr;
            for &x in &queries {
                let src = KeySrc {
                    mode: 1,
                    dtype: 1,
                    k_ring: base + ring.base + ring.stream_off[ks],
                    v_ring: base + ring.base + ring.stream_off[vs],
                    wr: ring.cap() as i32,
                    k_stage: probe.stage,
                    v_stage: probe.stage + 8 * MIB,
                    stage_start: n0 as i32,
                    stage_len: t as i32,
                    row_stride: row,
                    stage_stride: row,
                    ..Default::default()
                };
                let lo = (x as i64 - 1023).max(0) as i32;
                before.push(probe.run(g, src, lo, x as i32, tile)?);
            }
        }
        let stage = d.stage.clone();
        let rows: Vec<Vec<Vec<u64>>> = g.m.cfg.kinds.iter().map(|k| k.rings.iter().map(|r| r.row_bytes.clone()).collect()).collect();
        g.m.commit(&|k, r, s, j| Loc::host(stage[k][r][s] + j * rows[k][r][s]))?;
        d.hist.extend(std::iter::repeat_n(0u32, t as usize));
        pos += t;
        if staged {
            let ring = &g.m.kinds[0].rings[0];
            let base = g.arena.ptr;
            for (i, &x) in queries.iter().enumerate() {
                let src = KeySrc {
                    mode: 1,
                    dtype: 1,
                    k_ring: base + ring.base + ring.stream_off[ks],
                    v_ring: base + ring.base + ring.stream_off[vs],
                    wr: ring.cap() as i32,
                    row_stride: row,
                    stage_stride: row,
                    ..Default::default()
                };
                let lo = (x as i64 - 1023).max(0) as i32;
                let after = probe.run(g, src, lo, x as i32, tile)?;
                if after != before[i] {
                    return Err(format!("local probe: query {x} differs between prefill path and decode path"));
                }
                equal += 1;
            }
        }
    }
    d.check(&mut g.m)?;
    // global: extents vs one contiguous copy of the same stream
    let n = g.m.n;
    let s = 3u32; // visit 23
    let lin_k = probe.stage;
    let lin_v = probe.stage + 16 * MIB;
    for (kv, dst) in [(0u32, lin_k), (1, lin_v)] {
        let mut x = 0;
        while x < n {
            let end = n.min((x / g.m.cfg.e + 1) * g.m.cfg.e);
            let mut buf = vec![0u8; ((end - x) * 2048) as usize];
            g.m.mem.read(g.m.global_loc(0, s, kv, x), &mut buf)?;
            cuda::memcpy_htod(dst + x * 2048, &buf).map_err(|e| e.to_string())?;
            x = end;
        }
    }
    let table = g.arena.ptr + g.m.kinds[0].table_off + 16 + 16 * g.m.kinds[0].rings.len() as u64;
    let ext0 = &g.m.kinds[0].log[0].ext;
    let mut gequal = 0;
    for x in [0u64, 1, 1023, 4095, 4096, 4097, n - 1] {
        if x >= n {
            continue;
        }
        let via_ext = KeySrc {
            mode: 0,
            dtype: 1,
            extents: table,
            k_plane_off: ext0.row_off(s, 0, 0) - ext0.units.offset,
            v_plane_off: ext0.row_off(s, 1, 0) - ext0.units.offset,
            e: g.m.cfg.e as i32,
            row_stride: row,
            ..Default::default()
        };
        let linear = KeySrc { mode: 1, dtype: 1, wr: 1 << 30, k_stage: lin_k, v_stage: lin_v, stage_start: 0, stage_len: n as i32, row_stride: row, stage_stride: row, ..Default::default() };
        let a = probe.run(g, via_ext, 0, x as i32, 256)?;
        let b = probe.run(g, linear, 0, x as i32, 256)?;
        if a != b {
            return Err(format!("global probe: query {x} differs between extents and a contiguous layout"));
        }
        gequal += 1;
    }
    Ok((equal, gequal))
}

// ------------------------------------------------------------------------------------------------
// timings
// ------------------------------------------------------------------------------------------------

fn time_ms(reps: usize, mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    f()?;
    let mut v = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        f()?;
        v.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(crate::util::median(&mut v))
}

/// Fill to `n` positions with in-place appends of R rows (no row data: timing only).
fn fill(m: &mut KvManager<GpuMem>, n: u64, r: u64) -> Result<(), String> {
    while m.n < n {
        let t = r.min(n - m.n);
        m.begin_append(t, &mut NoEviction).map_err(|e| e.to_string())?;
        m.commit(&|_, _, _, _| Loc::host(0))?;
    }
    Ok(())
}

pub fn bench_e(e: u64, arena_bytes: u64) -> Result<Vec<(String, f64)>, String> {
    let cfg = KvConfig::target(e, 64 * e, Dtype::Fp8, Dtype::Fp8, 64, 64, 512, 64);
    let mut g = GpuKv::new(cfg, arena_bytes, 512 * MIB)?;
    let m = &mut g.m;
    let mut out = Vec::new();
    let n = 3 * e + e - 2; // tail holds E - 2 rows
    fill(m, n, 64)?;
    let free_a = g_free(m)?;
    let eb = m.extent_bytes()[0] as f64;
    out.push((format!("global KV bytes per token at n = {n} (KiB)"), eb / n as f64 / 1024.0));
    out.push(("global KV bytes per token at n = 1 extent + 1 (KiB, granularity)".into(), (2.0 * eb / 4.0) / (e + 1) as f64 / 1024.0));
    out.push(("fixed bytes: tables + rings (MiB)".into(), m.fixed_bytes() as f64 / MIB as f64));
    let s_bytes = m.snapshot_bytes() as f64;
    out.push(("snapshot bytes (MiB)".into(), s_bytes / MIB as f64));
    for pl in [Placement::Gpu, Placement::Host] {
        let t = time_ms(10, || m.snapshot(pl).map(drop).map_err(|e| e.to_string()))?;
        out.push((format!("snapshot, ring copy to {pl:?} (ms)"), t));
        let s = m.snapshot(pl).map_err(|e| e.to_string())?;
        // restore with copy: overwrite the window first (append 1100 rows staged from host zeros)
        let mut tr = Vec::new();
        for _ in 0..6 {
            fill_staged(m, 1100)?;
            let t0 = Instant::now();
            m.restore(&s).map_err(|e| e.to_string())?;
            tr.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        tr.remove(0);
        out.push((format!("restore, ring copy from {pl:?} (ms)"), crate::util::median(&mut tr)));
        drop(s);
    }
    let s = m.snapshot(Placement::Gpu).map_err(|e| e.to_string())?;
    let t = time_ms(10, || {
        m.begin_append(2, &mut NoEviction).map_err(|e| e.to_string())?;
        m.commit(&|_, _, _, _| Loc::host(0))?;
        m.restore(&s).map(drop).map_err(|e| e.to_string())
    })?;
    out.push(("append 2 + restore without copy (ms)".into(), t));
    let t = time_ms(20, || {
        let f = m.fork(&s);
        drop(f);
        Ok(())
    })?;
    out.push(("fork (ms)".into(), t));
    // tail copy-on-write: `s` claims E - 2 rows of the tail, `s2` one more; restoring `s` and
    // appending one row is a divergent write into a tail someone else claims beyond it
    m.restore(&s).map_err(|e| e.to_string())?;
    m.begin_append(1, &mut NoEviction).map_err(|e| e.to_string())?;
    m.commit(&|_, _, _, _| Loc::host(0))?;
    let s2 = m.snapshot(Placement::Host).map_err(|e| e.to_string())?;
    let mut tc = Vec::new();
    for _ in 0..8 {
        m.restore(&s).map_err(|e| e.to_string())?;
        let c0 = m.counters.cow_bytes;
        let t0 = Instant::now();
        m.begin_append(1, &mut NoEviction).map_err(|e| e.to_string())?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        m.commit(&|_, _, _, _| Loc::host(0))?;
        if m.counters.cow_bytes - c0 != (e - 2) * 16384 {
            return Err(format!("expected a tail copy of {} rows", e - 2));
        }
        tc.push(dt);
    }
    tc.remove(0);
    drop(s2);
    out.push((format!("tail copy-on-write of {} rows = {:.0} MiB (ms)", e - 2, ((e - 2) * 16384) as f64 / MIB as f64), crate::util::median(&mut tc)));
    let t = time_ms(10, || {
        m.begin_append(1, &mut NoEviction).map_err(|e| e.to_string())?;
        m.commit(&|_, _, _, _| Loc::host(0))
    })?;
    out.push(("append 1 position, in place (begin + commit, ms)".into(), t));
    let t = time_ms(5, || fill_staged(m, 512))?;
    out.push(("append 512 positions, staged commit from host (ms)".into(), t));
    let free_b = g_free(m)?;
    out.push(("device free memory change across the bench (MiB)".into(), (free_b as f64 - free_a as f64) / MIB as f64));
    drop(s);
    Ok(out)
}

fn fill_staged(m: &mut KvManager<GpuMem>, t: u64) -> Result<(), String> {
    let t_max = m.cfg.t_max as u64;
    let mut left = t;
    while left > 0 {
        let c = left.min(t_max);
        m.begin_append(c, &mut NoEviction).map_err(|e| e.to_string())?;
        let (st, _) = staging_layout(&m.cfg);
        let rows: Vec<Vec<Vec<u64>>> = m.cfg.kinds.iter().map(|k| k.rings.iter().map(|r| r.row_bytes.clone()).collect()).collect();
        m.commit(&|k, r, s, j| Loc::host(st[k][r][s] + j * rows[k][r][s]))?;
        left -= c;
    }
    Ok(())
}

fn g_free(_m: &KvManager<GpuMem>) -> Result<u64, String> {
    let mut f = 0usize;
    let mut t = 0usize;
    // cuMemGetInfo through the current context
    let r = unsafe { cuda_mem_get_info(&mut f, &mut t) };
    if r != 0 {
        return Err(format!("cuMemGetInfo failed: {r}"));
    }
    Ok(f as u64)
}
extern "C" {
    #[link_name = "cuMemGetInfo_v2"]
    fn cuda_mem_get_info(free: *mut usize, total: *mut usize) -> i32;
}
