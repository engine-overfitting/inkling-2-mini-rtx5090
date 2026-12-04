//! Test driver for the KV manager: plays the role of the step's kernels (writes the rows an append
//! produces, keeps staged rows in the host region) and checks everything a kernel would read
//! against an oracle. Used by the unit tests (CPU backend, synthetic rows) and by `inkling-rt
//! kv-roundtrip` (GPU or CPU backend, rows recorded from the reference forward).

use crate::arena::{EvictionPolicy, Layout, LayoutSpec, MIB};
use crate::kv::{KvConfig, KvError, KvManager, Snapshot};
use crate::mem::{Loc, Mem};

/// Source of row bytes: what the model would produce for each position on a given branch.
pub trait Rows {
    /// Global row of kind k, stream s, plane kv at position `pos` on branch `b`.
    fn global(&self, k: usize, s: u32, kv: u32, pos: u64, b: u32, out: &mut [u8]);
    /// Ring row (ring r, ring stream s) at position `pos` on branch `b`.
    fn ring(&self, k: usize, r: usize, s: usize, pos: u64, b: u32, out: &mut [u8]);
}

/// Deterministic synthetic rows: every byte is a hash of its coordinates.
pub struct Synthetic;
fn fill(out: &mut [u8], seed: u64) {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for b in out.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 32) as u8;
    }
}
impl Rows for Synthetic {
    fn global(&self, k: usize, s: u32, kv: u32, pos: u64, b: u32, out: &mut [u8]) {
        fill(out, ((k as u64) << 60) ^ ((s as u64) << 52) ^ ((kv as u64) << 50) ^ (pos << 16) ^ b as u64 ^ 0x1111);
    }
    fn ring(&self, k: usize, r: usize, s: usize, pos: u64, b: u32, out: &mut [u8]) {
        fill(out, ((k as u64) << 60) ^ ((r as u64) << 56) ^ ((s as u64) << 44) ^ (pos << 16) ^ b as u64 ^ 0x2222);
    }
}

/// Build a manager on an arena that holds nothing but the KV state (tests and benchmarks).
pub fn layout_for(cfg: &KvConfig, arena_bytes: u64, slot_unit: u64, extra_fixed: &[(String, u64)]) -> Result<(Layout, Vec<u64>), String> {
    let mut fixed = cfg.fixed_regions();
    fixed.extend_from_slice(extra_fixed);
    let spec = LayoutSpec {
        arena_bytes,
        resident: vec![],
        fixed,
        slot_unit,
        min_slot_units: 0,
        kv_unit: cfg.kv_unit(),
        min_kv_units: 0,
        fixed_align: 4096,
    };
    let l = Layout::plan(&spec)?;
    let offs = l.regions[1..].iter().map(|r| r.offset).collect();
    Ok((l, offs))
}

/// Host-region layout of staged ring rows: per (kind, ring, stream) a block of t_max rows.
pub fn staging_layout(cfg: &KvConfig) -> (Vec<Vec<Vec<u64>>>, u64) {
    let mut off = 0;
    let mut v = Vec::new();
    for kind in &cfg.kinds {
        let mut kr = Vec::new();
        for r in &kind.rings {
            let mut rs = Vec::new();
            for rb in &r.row_bytes {
                rs.push(off);
                off += rb * cfg.t_max as u64;
            }
            kr.push(rs);
        }
        v.push(kr);
    }
    (v, crate::arena::align_up(off, 1 << 20))
}

/// The oracle: which branch wrote each position of the current lineage.
pub struct Driver<'a, R: Rows> {
    pub rows: &'a R,
    pub hist: Vec<u32>,
    pub stage: Vec<Vec<Vec<u64>>>,
}

impl<'a, R: Rows> Driver<'a, R> {
    pub fn new(rows: &'a R, cfg: &KvConfig) -> Self {
        Driver { rows, hist: Vec::new(), stage: staging_layout(cfg).0 }
    }

    /// Append `t` positions written by branch `b`: plan, "kernel" writes, commit.
    pub fn append<M: Mem>(&mut self, m: &mut KvManager<M>, t: u64, b: u32, pol: &mut dyn EvictionPolicy) -> Result<(), KvError> {
        self.write_planned(m, t, b, pol)?;
        let stage = self.stage.clone();
        let rows: Vec<Vec<Vec<u64>>> = m.cfg.kinds.iter().map(|k| k.rings.iter().map(|r| r.row_bytes.clone()).collect()).collect();
        m.commit(&|k, r, s, j| Loc::host(stage[k][r][s] + j * rows[k][r][s])).map_err(KvError::Resource)?;
        self.hist.extend(std::iter::repeat_n(b, t as usize));
        Ok(())
    }

    /// Plan an append and write its rows, without committing (for cancel tests). Rows are written
    /// in contiguous runs (one write per extent piece of a plane, per ring run), as a kernel would.
    pub fn write_planned<M: Mem>(&mut self, m: &mut KvManager<M>, t: u64, b: u32, pol: &mut dyn EvictionPolicy) -> Result<(), KvError> {
        m.begin_append(t, pol)?;
        let n0 = m.n;
        let e = m.cfg.e;
        let mut buf = Vec::new();
        for k in 0..m.kinds.len() {
            if let Some(g) = m.kinds[k].spec.global.clone() {
                let mut x = n0;
                while x < n0 + t {
                    let end = (n0 + t).min((x / e + 1) * e); // stay inside one extent
                    let rb = m.kinds[k].log[(x / e) as usize].ext.row_bytes as usize;
                    for s in 0..g.streams {
                        for kv in 0..2 {
                            buf.resize((end - x) as usize * rb, 0);
                            for (i, p) in (x..end).enumerate() {
                                self.rows.global(k, s, kv, p, b, &mut buf[i * rb..(i + 1) * rb]);
                            }
                            let loc = m.global_loc(k, s, kv, x);
                            m.mem.write(loc, &buf).map_err(KvError::Resource)?;
                        }
                    }
                    x = end;
                }
            }
            for r in 0..m.kinds[k].rings.len() {
                let spec = m.kinds[k].rings[r].spec.clone();
                let cap = spec.cap() as u64;
                for (s, &rb) in spec.row_bytes.iter().enumerate() {
                    let rb = rb as usize;
                    if m.ring_write_loc(k, r, s, n0).is_some() {
                        for (slot, off, rows) in crate::kv::slot_runs(cap, n0, t) {
                            buf.resize(rows as usize * rb, 0);
                            for i in 0..rows {
                                self.rows.ring(k, r, s, n0 + off + i, b, &mut buf[i as usize * rb..(i as usize + 1) * rb]);
                            }
                            let ring = &m.kinds[k].rings[r];
                            let loc = Loc::dev(ring.base + ring.stream_off[s] + slot * rb as u64);
                            m.mem.write(loc, &buf).map_err(KvError::Resource)?;
                        }
                    } else {
                        buf.resize(t as usize * rb, 0);
                        for j in 0..t {
                            self.rows.ring(k, r, s, n0 + j, b, &mut buf[j as usize * rb..(j as usize + 1) * rb]);
                        }
                        m.mem.write(Loc::host(self.stage[k][r][s]), &buf).map_err(KvError::Resource)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Verify every byte a kernel would read at boundary n: all global rows [0, n) through the
    /// device table, and every ring's last `keep` positions. Positions before 0 are never read
    /// (kernels mask them: zero conv taps, no attention keys), so they are not checked.
    /// Device memory is read in bulk (each extent and each ring region once).
    pub fn check<M: Mem>(&self, m: &mut KvManager<M>) -> Result<(), String> {
        let n = m.n;
        if n != self.hist.len() as u64 {
            return Err(format!("length {n} != oracle {}", self.hist.len()));
        }
        let mut want = vec![0u8; 1 << 16];
        for k in 0..m.kinds.len() {
            // the table as a kernel sees it
            let tb = m.cfg.table_bytes(k) as usize;
            let mut t = vec![0u8; tb];
            m.mem.read(m.table_loc(k), &mut t)?;
            let len = u32::from_le_bytes(t[0..4].try_into().unwrap()) as u64;
            let n_ext = u32::from_le_bytes(t[8..12].try_into().unwrap()) as usize;
            if len != n {
                return Err(format!("table len {len} != n {n}"));
            }
            let o = 16 + 16 * m.kinds[k].rings.len();
            let ptrs: Vec<u64> = (0..n_ext).map(|i| u64::from_le_bytes(t[o + 8 * i..o + 8 * i + 8].try_into().unwrap())).collect();
            if ptrs != m.extent_ptrs(k) {
                return Err("table extent pointers differ from the log".into());
            }
            if let Some(g) = m.kinds[k].spec.global.clone() {
                if (n_ext as u64) < n.div_ceil(m.cfg.e) {
                    return Err(format!("{n_ext} extents cannot hold {n} positions"));
                }
                for ei in 0..n.div_ceil(m.cfg.e) as usize {
                    let ext = m.kinds[k].log[ei].ext.clone();
                    let mut bytes = vec![0u8; (ext.streams as u64 * 2 * ext.plane_bytes()) as usize];
                    // read through the table pointer, as a kernel would
                    m.mem.read(Loc::dev(ptrs[ei] - m.mem.dev_base()), &mut bytes)?;
                    let rb = ext.row_bytes as usize;
                    for x in ei as u64 * m.cfg.e..n.min((ei as u64 + 1) * m.cfg.e) {
                        for s in 0..g.streams {
                            for kv in 0..2 {
                                let a = ((2 * s as u64 + kv as u64) * ext.plane_bytes() + (x % m.cfg.e) * ext.row_bytes) as usize;
                                self.rows.global(k, s, kv, x, self.hist[x as usize], &mut want[..rb]);
                                if bytes[a..a + rb] != want[..rb] {
                                    return Err(format!("kind {k} global stream {s} kv {kv} pos {x} differs (n={n})"));
                                }
                            }
                        }
                    }
                }
            }
            for r in 0..m.kinds[k].rings.len() {
                let (spec, base, offs) = {
                    let ring = &m.kinds[k].rings[r];
                    (ring.spec.clone(), ring.base, ring.stream_off.clone())
                };
                let mut bytes = vec![0u8; spec.bytes() as usize];
                m.mem.read(Loc::dev(base), &mut bytes)?;
                let keep = spec.keep as u64;
                let cap = spec.cap() as u64;
                for (s, &rb) in spec.row_bytes.iter().enumerate() {
                    let rb = rb as usize;
                    for x in n.saturating_sub(keep)..n {
                        let a = (offs[s] + (x % cap) * rb as u64) as usize;
                        self.rows.ring(k, r, s, x, self.hist[x as usize], &mut want[..rb]);
                        if bytes[a..a + rb] != want[..rb] {
                            return Err(format!("kind {k} ring {} stream {s} pos {x} differs (n={n})", spec.name));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn truncate<M: Mem>(&mut self, m: &mut KvManager<M>, p: u64) -> Result<(), KvError> {
        m.truncate(p)?;
        self.hist.truncate(p as usize);
        Ok(())
    }

    pub fn restore<M: Mem>(&mut self, m: &mut KvManager<M>, s: &Snapshot, hist: &[u32]) -> Result<bool, KvError> {
        let copied = m.restore(s)?;
        self.hist = hist.to_vec();
        Ok(copied)
    }
}

/// A CPU-backed manager for tests: arena of `arena_mib`, host region for staging plus snapshots.
pub fn new_cpu(cfg: KvConfig, arena_mib: u64, slot_unit: u64, host_snap_mib: u64) -> KvManager<crate::mem::CpuMem> {
    let (l, offs) = layout_for(&cfg, arena_mib * MIB, slot_unit, &[]).unwrap();
    let (_, stage_bytes) = staging_layout(&cfg);
    let mem = crate::mem::CpuMem::new(l.arena_bytes as usize, (stage_bytes + host_snap_mib * MIB) as usize);
    let el = crate::arena::Elastic::new(&l);
    let pool = crate::kv::HostPool::new(stage_bytes, host_snap_mib * MIB);
    KvManager::new(cfg, mem, el, &offs, pool).unwrap()
}
