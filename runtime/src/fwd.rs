//! Engine forward v0: the full text forward of Inkling 2 Mini as a fixed sequence of kernel launches
//! per chunk (decode = a chunk of one), on top of the runtime's arena and the KV manager.
//!
//! Structure mirrors the reference forward (`serving-engine/inkling/reference/model.py`) visit by
//! visit, so every hook point of the reference has a counterpart here (`Probe::point`): a probe can
//! compare our tensor with a dump of the reference's and overwrite it (teacher forcing). Numerics are
//! the v0 ones of `kernels/engine_kernels.cu` (fp64 reductions rounded once, as the reference).
//!
//! Provenance: the model architecture is defined by the Inkling 2 Mini checkpoint and its reference implementation in
//! vLLM (https://github.com/vllm-project/vllm, Apache-2.0). Our reference forward was written against that
//! implementation and this engine against our reference; no vLLM code is copied here.

use crate::arena::{BoundaryMove, EvictionPolicy, NoEviction, NoMoveError, MIB};
use crate::cuda::{self, Dim, Function, PinnedBuffer, Stream};
use crate::engine::{Config as RtConfig, Runtime, SLOT_TABLES, UNEMBED_FP8, UNEMBED_FP8_SCALE};
use crate::kv::{Dtype, ExtentFormat, FarKvPolicy, FarSeal, KvConfig, KvError, KvManager, Placement, Snapshot, GLOBAL_VISITS};
use crate::{launch, launch_pdl};
use crate::mem::{GpuMem, Loc, Mem};
use crate::model::{ExpertFormat, N_EXPERTS, N_LAYERS};
use crate::residency::{PrepareStats, ResidencyConfig, ResidencyManager, ResidencyMode};
use std::cell::{Cell, RefCell};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

#[path = "../kernels/ext/exact_projections/formats/reconstruct.rs"]
mod projection_screen;
#[path = "turn_placement.rs"]
mod turn_placement;
use turn_placement::TurnPlacement;

pub const D: usize = 2304;
#[cfg(feature = "placement-bench")]
#[path = "placement_bench_engine.rs"]
pub mod placement_bench;
#[cfg(feature = "placement-bench")]
#[path = "route_traffic.rs"]
mod route_traffic;
pub const H: usize = 24;
pub const KVW: usize = 1024; // 8 KV heads x 128
pub const VOCAB: usize = 200058;
/// Matches the session guard/model limit; not the extent-rounded allocation size.
pub const MODEL_CONTEXT_TOKENS: u64 = 1_048_576;
const EPS: f32 = 1e-6;
const QK_CLIP: f32 = 22.627416997969522;
const REL_CLIP: f32 = 8.0;

// ------------------------------------------------------------------------------------------------
// device-side argument structs (must match engine_kernels.cu)
// ------------------------------------------------------------------------------------------------
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RowSrc {
    pub ring: u64,
    pub chunk: u64,
    pub n0: i64,
    pub cap: i32,
    pub row_bytes: i32,
    pub chunk_stride: i32,
    pub dtype: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RowDst {
    pub ring: u64,
    pub chunk: u64,
    pub extents: u64,
    pub n0: i64,
    pub plane_off: i64,
    pub cap: i32,
    pub row_bytes: i32,
    pub chunk_stride: i32,
    pub dtype: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct KSrc {
    pub k: RowSrc,
    pub v: RowSrc,
    pub extents: u64,
    pub k_plane: i64,
    pub v_plane: i64,
    pub e: i32,
    pub row_bytes: i32,
    pub dtype_global: i32,
}
/// Extent view of opus-kern's attention kernels (`struct Ext` in attn_kernels.cu).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AttnExt {
    pub base: u64,
    pub dtype: u64,
    pub e: i32,
    pub stream: i32,
    pub s: i32,
}
/// Canonical chunk of the global attention reduction (kernel-global-attention results: 1024).
pub const ATTN_CHUNK: i32 = 1024;

/// Task multirow-scan-kernel: which global decode / verify scan runs.
///   0 = scanC (q1 for one row, q8 for 2..8 rows, the tiled prefill kernel above 8 rows)
///   1 = scanm for 2..16 rows (scanC q1 for one row)
///   2 = scanm for 1..16 rows
/// Default from the cargo feature `multirow-scan` (2) or 0; the environment variable INKLING_SCANM overrides it
/// when an Engine is created; examples may store into it directly.
pub static MULTIROW_SCAN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(if cfg!(feature = "multirow-scan") { 2 } else { 0 });
/// Keys the global-attention partial scratch (a_part, a_gpart) is sized for: at least 64k, so that short contexts can
/// still split a multi-row scan into enough chunks (multirow-scan-kernel; 6.5 MB at most).
fn part_keys(capacity: u64) -> usize { (capacity as usize).max(65536) }
/// Rows handled by one scanm launch (larger blocks go to the tiled prefill kernel).
pub const SCANM_MAX_ROWS: usize = 16;

/// One scanm kernel configuration (serving-engine/experiments/multirow_scan/scanm_kernels.cu).
#[derive(Clone, Copy)]
struct ScanMK {
    f: Function,
    nt: usize,      // n-tiles of 8 query columns: handles 3 * nq <= 8 * nt
    sk: usize,      // keys per stage (chunks are multiples of it)
    threads: u32,
    smem: u32,
}
impl ScanMK {
    fn load(m: &crate::cuda::Module, name: &str, nt: usize, cg: usize, kg: usize, sk: usize, ns: usize, flags: usize) -> Result<ScanMK, String> {
        let f = m.function(name).map_err(|e| format!("{name}: {e}"))?;
        // mirror of ScanM<...>::SMEM
        let ftile = if flags & 8 != 0 { sk * 512 } else { 0 };
        let stages = (ns * sk * 256 + ftile).max(nt / cg * 8 * 130 * 4);
        let smem = (stages + nt * 2048 + 64 * 9 + 16) as u32;
        f.set_max_dynamic_smem(smem as i32).map_err(|e| e.to_string())?;
        Ok(ScanMK { f, nt, sk, threads: (cg * kg * 32) as u32, smem })
    }
}
/// attn_prefill_tiled: 2 buffers x (K + V) x 64 keys x 136 halves (attn.c prefill()).
const PREFILL_SMEM: i32 = 2 * 2 * 64 * 136 * 2;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ResSrc {
    pub blocks: [u64; 8],
    pub nb: i32,
    pub last: u64,
    pub addend: u64,
    pub stride: i64,
}

// ------------------------------------------------------------------------------------------------
// probes (teacher forcing / comparison)
// ------------------------------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DT {
    Bf16,
    F32,
    I32,
}
impl DT {
    pub fn bytes(self) -> usize {
        match self {
            DT::Bf16 => 2,
            _ => 4,
        }
    }
}
#[derive(Clone, Debug)]
pub struct DevTensor {
    pub ptr: u64,
    pub shape: Vec<usize>,
    pub dt: DT,
}
impl DevTensor {
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dt.bytes()
    }
}
/// Called at every hook point (after the stream has been synchronized). May overwrite the tensor.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinSeg {
    x: u64,
    x_stride: i64,
    w: u64,
    out: u64,
    out_stride: i64,
    n: i32,
    tile0: i32,
}
/// Task fp8-attn-proj: one FP8 segment (weights e4m3 [n, k] + f32 scale per row).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinSeg8 {
    x: u64,
    x_stride: i64,
    w: u64,
    scale: u64,
    out: u64,
    out_stride: i64,
    n: i32,
    tile0: i32,
    fmt: i32,
    pad_: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinSegs8 {
    s: [LinSeg8; 8],
    count: i32,
    k: i32,
    t: i32,
    mode: i32,
}
/// Task fp8-attn-proj experiment B: byte ranges for k_l2_prefetch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PfSegs {
    p: [u64; 8],
    n: [i64; 8],
    count: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LinSegs {
    s: [LinSeg; 8],
    count: i32,
    k: i32,
    t: i32,
    mode: i32,
}

pub trait Probe {
    fn point(&mut self, name: &str, visit: Option<usize>, t: &DevTensor);
    /// A value the engine did not compute (e.g. the MoE of a layer whose experts are not loaded):
    /// a forcing probe replaces it without counting it as a comparison.
    fn force_only(&mut self, name: &str, visit: Option<usize>, t: &DevTensor) {
        self.point(name, visit, t)
    }
}

const DSPARK_TAPS: [usize; 3] = [5, 23, 41];
const DSPARK_ROW_BYTES: usize = 4 * D * 2;

/// A successful target forward's compact BF16 [rows, 4, D] tensor. The last axis is
/// contiguous. Planes are pre-visit 5, 23, 41 residual partials and final normalized hidden.
/// Borrowing the engine's feature storage prevents a later forward from replacing these rows.
pub struct DSparkFeatureRows<'a> {
    /// The learned draft in this crate can consume these rows on-device while the view is live.
    pub(crate) storage: &'a cuda::DeviceBuffer,
    stream: &'a Stream,
    start: u64,
    rows: usize,
}
impl DSparkFeatureRows<'_> {
    pub fn start_position(&self) -> u64 { self.start }
    pub fn rows(&self) -> usize { self.rows }
    pub fn shape(&self) -> [usize; 3] { [self.rows, 4, D] }
    pub fn allocated_bytes(&self) -> usize { self.storage.bytes }
    /// Enqueue feature consumers here before releasing the view and reusing the allocation.
    pub fn stream(&self) -> &Stream { self.stream }
    /// Diagnostic readback of exactly the committed rows, in native row/tap/hidden order.
    pub fn read_bf16_bytes(&self) -> Result<Vec<u8>, String> {
        let mut bytes = vec![0; self.rows * DSPARK_ROW_BYTES];
        cuda::memcpy_dtoh(&mut bytes, self.storage.ptr).map_err(|e| e.to_string())?;
        Ok(bytes)
    }
}

#[derive(Clone, Copy)]
struct DSparkDestination { ptr: u64, bytes: usize }
impl DSparkDestination {
    fn capture(self, tap: usize, src: u64, rows: usize, stream: &Stream) -> Result<(),String> {
        let width = D * 2;
        let offset = tap * width;
        let ptr = self.ptr.checked_add(offset as u64).ok_or("DSpark feature address overflow")?;
        let dst = cuda::DeviceRows { ptr, pitch: DSPARK_ROW_BYTES, bytes: self.bytes.checked_sub(offset).ok_or("DSpark tap outside allocation")? };
        let src = cuda::DeviceRows { ptr: src, pitch: width, bytes: rows * width };
        cuda::copy_device_rows(dst, src, width, rows, stream).map_err(|e| e.to_string())
    }
}

// ------------------------------------------------------------------------------------------------
// arithmetic modes
// ------------------------------------------------------------------------------------------------
/// *Exact*: fp64 reductions rounded at the reference's rounding points; contract = bit equality with
/// the reference forward; the oracle inside the runtime. *Fast*: tensor-core / fp32-accumulate
/// kernels with a fixed reduction order that depends only on absolute positions and weight indices;
/// contract = bit equality with itself across batchings, chunkings, decode vs prefill and extent
/// placement, and agreement with Exact within the measured one-ulp noise floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arith {
    Exact,
    Fast,
}
/// Mode per sublayer group, so exact and fast variants can be swapped one group at a time.
#[derive(Clone, Copy, Debug)]
pub struct Modes {
    pub projections: Arith,
    pub experts: Arith,
    pub unembedding: Arith,
    pub global_attention: Arith,
    pub local_attention: Arith,
    pub small_ops: Arith,
}
impl Modes {
    pub fn exact() -> Modes {
        Modes { projections: Arith::Exact, experts: Arith::Exact, unembedding: Arith::Exact, global_attention: Arith::Exact, local_attention: Arith::Exact, small_ops: Arith::Exact }
    }
}

/// Target output weight precision. Both choices use the production fast linear kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ServingHead {
    Bf16,
    #[default]
    Fp8,
}

impl std::str::FromStr for ServingHead {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            _ => Err(format!("unknown target head {value} (expected bf16 or fp8)")),
        }
    }
}

/// GPU time per component (CUDA events between category marks on the step's stream).
pub struct Timer {
    events: Vec<cuda::Event>,
    used: usize,
    cats: Vec<&'static str>,
}
impl Timer {
    pub fn new(n: usize) -> Result<Timer, String> {
        Ok(Timer { events: (0..n).map(|_| cuda::Event::new(true)).collect::<Result<_, _>>().map_err(|e| e.to_string())?, used: 0, cats: vec![] })
    }
    /// Per-category milliseconds of the marks recorded since the last call (stream must be idle).
    pub fn take(&mut self) -> Vec<(&'static str, f64)> {
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for i in 0..self.used.saturating_sub(1) {
            let ms = cuda::Event::elapsed_ms(&self.events[i], &self.events[i + 1]).unwrap_or(0.0) as f64;
            match out.iter_mut().find(|x| x.0 == self.cats[i]) {
                Some(x) => x.1 += ms,
                None => out.push((self.cats[i], ms)),
            }
        }
        self.used = 0;
        self.cats.clear();
        out
    }
}

pub const C_PROJ: &str = "attention projections (q/r/gate/sink/k/v/wo)";
pub const C_EXPERTS: &str = "MoE experts (quantize, w13, swiglu, w2, combine)";
pub const C_ROUTER: &str = "router";
pub const C_SMALL: &str = "conv, attn_res, norms, loop controllers, residual";
pub const C_UNEMBED: &str = "unembedding";
pub const C_LOCAL: &str = "local attention (40 visits)";
pub const C_GLOBAL: &str = "global attention (8 visits)";
pub const C_IO: &str = "sampling, input prep, embedding";

// ------------------------------------------------------------------------------------------------
// configuration, weights, scratch
// ------------------------------------------------------------------------------------------------
pub struct EngineConfig {
    pub snapshot: PathBuf,
    pub arena_bytes: u64,
    pub kv: Dtype,
    pub e: u64,
    pub capacity: u64,
    pub t_max: u32,
    /// Layers whose experts are loaded into slots (all 24 for a full forward).
    pub expert_layers: Vec<usize>,
    pub host_snap_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub index: usize,
    pub layer: usize,
    pub pass: usize,
    pub global: bool,
    /// Global: stream 0..8 of the extents; local: 0..40 (SWA ring streams 2s, 2s + 1).
    pub stream: usize,
}

pub fn visits() -> Vec<Visit> {
    let mut v = Vec::new();
    let mut order: Vec<(usize, usize)> = (0..6).map(|i| (i, 0)).collect();
    for p in 0..3 {
        order.extend((6..18).map(|i| (i, p)));
    }
    order.extend((18..24).map(|i| (i, 0)));
    let (mut g, mut l) = (0, 0);
    for (n, (i, p)) in order.into_iter().enumerate() {
        let global = matches!(i, 5 | 11 | 17 | 23);
        let stream = if global { g } else { l };
        if global { g += 1 } else { l += 1 }
        v.push(Visit { index: n, layer: i, pass: p, global, stream });
    }
    debug_assert_eq!(v.iter().filter(|x| x.global).map(|x| x.index as u32).collect::<Vec<_>>(), GLOBAL_VISITS.to_vec());
    v
}

#[derive(Default, Clone)]
struct LayerW {
    wq: u64,
    wr: u64,
    gate: u64,
    sink: u64,
    wk: u64,
    wv: u64,
    wo: u64,
    k_conv: u64,
    v_conv: u64,
    k_proj: u64,
    v_proj: u64,
    q_scale: u64,
    r_scale: u64,
    rel_proj: u64,
    attn_sconv: u64,
    mlp_sconv: u64,
    attn_norm: [u64; 3],
    mlp_norm: u64,
    router: u64,
    router_bias: u64,
    amax13: u64,
    amax2: u64,
    rcp13: f32,
    rcp2: f32,
    ctrl: [[u64; 3]; 4], // (down, gain, forget) per stream attn, k, v, mlp
    /// Task fp8-attn-proj: (fp8 weight, f32 row scale) of (q, r, gate, sink, k, v, o); all 0 when BF16.
    p8: [(u64, u64); 7],
    mx: bool,
    global: bool,
}

/// Bump allocator over the scratch region.
struct Bump {
    base: u64,
    off: u64,
    end: u64,
}
impl Bump {
    fn take(&mut self, bytes: usize) -> u64 {
        let p = self.base + self.off;
        self.off = crate::arena::align_up(self.off + bytes as u64, 256);
        assert!(self.base + self.off <= self.end, "engine scratch too small");
        p
    }
}

/// Private append staging: one reusable full-chunk workspace plus a retained
/// tail for each visit/stream. Short calls write directly into their tail bank,
/// so decode adds no retention copies. Eight extra rows preserve the existing
/// fast kernels' whole-eight-row read/write padding without touching neighbors.
/// All offsets are relative to either the workspace or the tail allocation;
/// persistent ring layout and KvManager's staged-row callback are unchanged.
#[derive(Debug, Clone)]
struct TailStagePlan {
    max_rows: usize,
    cap: usize,
    compact: bool,
    groups: usize,
    row_bytes: Vec<usize>,
    work_offsets: Vec<u64>,
    tail_offsets: Vec<u64>,
    work_bytes: usize,
    tail_bytes: usize,
}

impl TailStagePlan {
    fn new(max_rows: usize, cap: usize, groups: usize, row_bytes: &[usize]) -> Self {
        assert!(max_rows > 0 && cap > 0 && groups > 0 && !row_bytes.is_empty());
        assert!(row_bytes.iter().all(|&n| n > 0));
        // Near the cap, one extra workspace can outweigh the retained-tail
        // saving. Keep the old direct layout rather than expanding staging.
        let compact = max_rows > cap && (max_rows + 8) + groups * (cap + 8) < groups * (max_rows + 8);
        let work_rows = if compact { max_rows + 8 } else { 0 };
        let tail_rows = if compact { cap + 8 } else { max_rows + 8 };
        let mut work_offsets = Vec::with_capacity(row_bytes.len());
        let mut tail_offsets = Vec::with_capacity(groups * row_bytes.len());
        let (mut work_bytes, mut tail_bytes) = (0usize, 0usize);
        for &bytes in row_bytes {
            work_offsets.push(work_bytes as u64);
            work_bytes += work_rows * bytes;
        }
        for _ in 0..groups {
            for &bytes in row_bytes {
                tail_offsets.push(tail_bytes as u64);
                tail_bytes += tail_rows * bytes;
            }
        }
        Self { max_rows, cap, compact, groups, row_bytes: row_bytes.to_vec(), work_offsets,
               tail_offsets, work_bytes, tail_bytes }
    }

    fn uses_workspace(&self, rows: usize) -> bool {
        assert!(rows > 0 && rows <= self.max_rows);
        self.compact && rows > self.cap
    }

    fn current(&self, tails: u64, workspace: u64, group: usize, stream: usize, rows: usize) -> u64 {
        assert!(group < self.groups && stream < self.row_bytes.len());
        if self.uses_workspace(rows) {
            workspace + self.work_offsets[stream]
        } else {
            tails + self.tail_offsets[group * self.row_bytes.len() + stream]
        }
    }

    /// Source for a row requested by commit. `j` is relative to the actual call,
    /// not to its allocation size. All retained rows of one stream are contiguous.
    fn committed_row(&self, stream: usize, rows: usize, j: usize) -> u64 {
        assert!(rows > 0 && rows <= self.max_rows && stream < self.tail_offsets.len());
        let first = rows.saturating_sub(self.cap);
        assert!(j >= first && j < rows);
        let source_row = if self.uses_workspace(rows) { j - first } else { j };
        self.tail_offsets[stream] + (source_row * self.row_bytes[stream % self.row_bytes.len()]) as u64
    }

    /// (workspace source offset, private-tail destination offset, byte count).
    fn retention_copy(&self, group: usize, stream: usize, rows: usize) -> Option<(u64, u64, usize)> {
        assert!(group < self.groups && stream < self.row_bytes.len());
        if !self.uses_workspace(rows) {
            return None;
        }
        let bytes = self.row_bytes[stream];
        Some((self.work_offsets[stream] + ((rows - self.cap) * bytes) as u64,
              self.tail_offsets[group * self.row_bytes.len() + stream], self.cap * bytes))
    }
}

/// One storage choice drives both persistent ring geometry and private append staging.
/// Global extents keep EngineConfig::kv; conv/head state remains BF16 independently.
fn target_state_layout(cfg: &EngineConfig, swa_dtype: Dtype) -> (KvConfig, TailStagePlan, TailStagePlan) {
    let kvc = KvConfig::target(cfg.e, cfg.capacity, cfg.kv, swa_dtype, 64, 64, cfg.t_max, 64);
    let ring_elem = swa_dtype.bytes() as usize;
    let swa = TailStagePlan::new(cfg.t_max as usize, kvc.kinds[0].rings[0].cap() as usize,
                                40, &[KVW * ring_elem, KVW * ring_elem]);
    let conv = TailStagePlan::new(cfg.t_max as usize, kvc.kinds[0].rings[1].cap() as usize,
                                 48, &[KVW * 2, KVW * 2, D * 2, D * 2]);
    (kvc, swa, conv)
}

/// Minimum free device VRAM (MiB) required before growing KV past 512k tokens (overridable via INKLING_MIN_FREE_VRAM_MIB).
pub const MIN_SAFE_FREE_VRAM_MIB: u64 = 128;

/// Task fp8-attn-proj, quality experiment (INKLING_PROJ_FAKEQ = fp8 | nv4 | nv4x2): replace every BF16 attention
/// projection in place by its quantize -> dequantize round trip, rounded back to bf16 (adds <= 2^-9 relative
/// rounding on top of the format's error). Measures a format's end-to-end cost before writing its kernel.
fn proj_fakeq(rt: &Runtime, fmt: &str) -> Result<(), String> {
    fn bf(x: f32) -> u16 { let b = x.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 }
    fn fb(h: u16) -> f32 { f32::from_bits((h as u32) << 16) }
    fn rne(x: f32) -> f32 { x.round_ties_even() }
    fn e4m3(x: f32) -> f32 { // round to e4m3 (RN, satfinite), x >= 0
        if x <= 0.0 { return 0.0; }
        let e = x.log2().floor().max(-6.0);
        let step = (e - 3.0).exp2();
        (rne(x / step) * step).min(448.0)
    }
    fn e2m1(x: f32) -> f32 {
        let a = x.abs();
        let v = if a <= 0.25 { 0.0 } else if a < 0.75 { 0.5 } else if a <= 1.25 { 1.0 } else if a < 1.75 { 1.5 }
            else if a <= 2.5 { 2.0 } else if a < 3.5 { 3.0 } else if a <= 5.0 { 4.0 } else { 6.0 };
        if x < 0.0 { -v } else { v }
    }
    fn nv4_row(r: &[f32], out: &mut [f32]) { // inkling.reference.quant.nvfp4_quantize (four-over-six), dequantized
        let amax = r.iter().fold(0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 { out.fill(0.0); return; }
        let enc = 1536.0 / amax; let outer = amax / 1536.0;
        for (b, ob) in r.chunks(16).zip(out.chunks_mut(16)) {
            let bmax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let mut best = (f32::INFINITY, [0f32; 16]);
            for div in [6.0f32, 4.0] {
                let sc = e4m3((bmax * enc / div).min(448.0));
                let inv = if sc > 0.0 { 1.0 / (sc * outer) } else { 0.0 };
                let mut q = [0f32; 16]; let mut err = 0f32;
                for i in 0..16 { q[i] = e2m1(b[i] * inv) * sc * outer; err += (q[i] - b[i]).abs(); }
                if err < best.0 { best = (err, q); }
            }
            ob.copy_from_slice(&best.1[..ob.len()]);
        }
    }
    fn fp8_row(r: &[f32], out: &mut [f32]) {
        let amax = r.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        for (o, &v) in out.iter_mut().zip(r) { *o = v.signum() * e4m3(v.abs() / sc) * sc; }
    }
    let t0 = std::time::Instant::now();
    for l in 0..N_LAYERS {
        for kind in 0..7 {
            let name = crate::engine::proj_tensor_name(l, kind);
            let t = &rt.header.tensors[&name];
            let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
            let ptr = rt.tensor_ptr(&name);
            let mut raw = vec![0u8; n * k * 2];
            cuda::memcpy_dtoh(&mut raw, ptr).map_err(|e| e.to_string())?;
            let w: Vec<f32> = raw.chunks_exact(2).map(|c| fb(u16::from_le_bytes([c[0], c[1]]))).collect();
            let mut o = vec![0f32; n * k];
            std::thread::scope(|sc| {
                let nt = 16;
                let rows_per = n.div_ceil(nt);
                for (wc, oc) in w.chunks(rows_per * k).zip(o.chunks_mut(rows_per * k)) {
                    let fmt = fmt.to_string();
                    sc.spawn(move || {
                        let mut tmp = vec![0f32; k];
                        for (r, orow) in wc.chunks(k).zip(oc.chunks_mut(k)) {
                            match fmt.as_str() {
                                "fp8" => fp8_row(r, orow),
                                "nv4" => nv4_row(r, orow),
                                _ => { // nv4x2: residual quantized with its own row scale
                                    nv4_row(r, orow);
                                    let res: Vec<f32> = r.iter().zip(orow.iter()).map(|(a, b)| a - b).collect();
                                    nv4_row(&res, &mut tmp);
                                    for (x, y) in orow.iter_mut().zip(&tmp) { *x += *y; }
                                }
                            }
                        }
                    });
                }
            });
            let out: Vec<u8> = o.iter().flat_map(|&v| bf(v).to_le_bytes()).collect();
            cuda::memcpy_htod(ptr, &out).map_err(|e| e.to_string())?;
        }
    }
    eprintln!("INKLING_PROJ_FAKEQ={fmt}: 168 projections replaced in {:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}
/// Task fp8-attn-proj experiment B: INKLING_L2PF (0 off, 1 qkv+o, 2 qkv, 3 o), INKLING_L2PF_CTAS (max CTAs, 32).
fn l2pf_mode() -> i32 {
    static M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("INKLING_L2PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// Task verify-clean-floor: the same switch for 2..8-row (verify) steps, INKLING_L2PF_M; default 4: wo of each visit into
/// L2 on a side stream while attention runs (-0.12 / -0.15 ms per 8 / 4-row step at 4k alone) and the next visit's gate
/// projection while the combine / controller run (INKLING_L2PF_M_IN, a further -0.03..-0.08 ms); byte-identical, measured
/// in results/2026-11-30-verify-clean-floor. 1-row steps keep INKLING_L2PF (default off). INKLING_L2PF_M=0: off, 6: wo only.
fn l2pf_mode_m() -> i32 {
    static M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("INKLING_L2PF_M").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}
fn l2pf_m_in() -> &'static [usize] {
    static V: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("INKLING_L2PF_M_IN").unwrap_or_else(|_| "2".into())
        .split(',').filter_map(|x| x.trim().parse().ok()).filter(|&k: &usize| k < 6).collect())
}
/// Task step-bus-gap-4: L2 prefetch of the routed experts' bytes on the side stream, forked after the router (the ids
/// exist when the router node completes): INKLING_L2PF_EXP 0 off, 1 = w2 + its scales of every routed expert, 2 = from
/// the middle of w13's codes to the slot end, 3 = the whole slot. INKLING_L2PF_EXP_ROWS (default "1-8"): row counts it
/// applies to; INKLING_L2PF_EXP_CTAS (default 16). Bytes into L2 only (same bits).
/// Task step-bus-gap-4: where the next visit's input-projection prefetch (INKLING_L2PF / _M input modes) forks:
/// INKLING_L2PF_IN_AT (1-row steps only; 2..8-row steps keep the after-MoE fork) 0 = after the MoE (as before), 1 = after the router (while the experts stream), 2 = after the
/// SwiGLU (while w2 streams), 3 = after the current visit's input projections (during its attention). INKLING_L2PF_IN = the input kinds for 1-row steps (q 0, r 1, gate 2, sink 3, k 4, v 5;
/// default all six, as before).
fn l2pf_in_at() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_L2PF_IN_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
fn l2pf_t1_in() -> &'static [usize] {
    static V: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("INKLING_L2PF_IN").unwrap_or_else(|_| "0,2,4,5,1,3".into())
        .split(',').filter_map(|x| x.trim().parse().ok()).filter(|&k: &usize| k < 6).collect())
}
/// Task step-bus-gap-4: small kernels that L2-prefetch their non-predecessor inputs (DRAM-cold weights, rings and
/// earlier activations) before griddepcontrol.wait. INKLING_SMALL_PF bit mask: 1 = the post-MoE combine kernels
/// (k_combine_post_moe_c8 / _msg_c8), 2 = k_post_attn_c8 in 1-row steps (8: in every step), 4 = k_pre_attn_bias4 (local
/// layers, 1 row; measured at 4k in results/2026-12-01-step-bus-gap-4). Default 7; 0 = the old
/// kernels. Same arithmetic, same bits.
fn small_pf() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_SMALL_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(7))
}
/// Task step-bus-gap-4: INKLING_L2PF_SWA=1 prefetches a local visit's sliding-window K / V ring rows (the 1023 rows
/// before the step, 2 MiB) into L2 from the side stream, forked before the visit's input projections, so the tile64
/// split reads them from L2 (1: 1-row steps; 2, the default: also 2..8-row steps; 0: off). INKLING_L2PF_SWA_CTAS (default 16).
fn l2pf_swa() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_L2PF_SWA").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
fn l2pf_exp() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_L2PF_EXP").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
fn l2pf_exp_rows(t: usize) -> bool {
    static V: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let (lo, hi) = *V.get_or_init(|| {
        let s = std::env::var("INKLING_L2PF_EXP_ROWS").unwrap_or_else(|_| "1-8".into());
        let (a, b) = s.split_once('-').unwrap_or((&s, &s));
        (a.trim().parse().unwrap_or(1), b.trim().parse().unwrap_or(8))
    });
    (lo..=hi).contains(&t)
}
fn l2pf_exp_ctas() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_L2PF_EXP_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}
/// Task proj-kind-ablation: storage format per projection kind (q, r, gate, sink, k, v, o).
/// Historical fast-image and far-KV mix: two-term NVFP4 for the six inputs and BF16 for wo. On all-FP8 KV
/// this mix alone measured 1.18 one-ULP floors at ~950k. Production serving defaults to checkpoint BF16 for all seven.
/// INKLING_FP8_PROJ=1 puts every kind in INKLING_PROJ_FMT (fp8, default,
/// or nv4x2), INKLING_FP8_PROJ=0 every kind in BF16; INKLING_PROJ_MIX="q=bf16,o=nv4x2,..." then overrides single kinds.
pub const PROJ_DEFAULT_MIX: [u8; 7] = [2, 2, 2, 2, 2, 2, 0];
fn proj_formats(default_on: bool) -> Result<[u8; 7], String> {
    use crate::engine::{PROJ_BF16_FMT, PROJ_FP8_FMT, PROJ_NV4X2_FMT};
    let code = |f: &str| match f {
        "bf16" => Ok(PROJ_BF16_FMT), "fp8" => Ok(PROJ_FP8_FMT), "nv4x2" => Ok(PROJ_NV4X2_FMT),
        x => Err(format!("projection format {x}: bf16 | fp8 | nv4x2")),
    };
    let mut f = match std::env::var("INKLING_FP8_PROJ").ok().as_deref() {
        Some("1") | Some("true") | Some("on") => [code(std::env::var("INKLING_PROJ_FMT").ok().as_deref().unwrap_or("fp8"))?; 7],
        Some("0") | Some("false") | Some("off") => [PROJ_BF16_FMT; 7],
        _ if default_on => PROJ_DEFAULT_MIX,
        _ => [PROJ_BF16_FMT; 7],
    };
    if let Ok(mix) = std::env::var("INKLING_PROJ_MIX") {
        for item in mix.split(',').filter(|x| !x.is_empty()) {
            let (k, v) = item.split_once('=').ok_or(format!("INKLING_PROJ_MIX item {item}: kind=format"))?;
            f[crate::engine::proj_kind_index(k).ok_or(format!("INKLING_PROJ_MIX kind {k}: q|r|gate|sink|k|v|o"))?] = code(v)?;
        }
    }
    Ok(f)
}
fn env_on_default_off(name: &str) -> bool { env_bool_default(name, false) }
fn l2pf_ctas() -> i64 {
    static M: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("INKLING_L2PF_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}
/// Task step-bus-gap-4: INKLING_L2PF_CTAS1 = the prefetch grid limit for 1-row steps (default INKLING_L2PF_CTAS).
fn l2pf_ctas1() -> i64 {
    static M: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("INKLING_L2PF_CTAS1").ok().and_then(|v| v.parse().ok()).unwrap_or_else(l2pf_ctas))
}
fn env_bool_default(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref() {
        Some("1") | Some("true") | Some("on") => true,
        Some("0") | Some("false") | Some("off") => false,
        _ => default,
    }
}

/// Global attention partials occupy their own full-size region. Local attention and the
/// subsequent MoE phase run at different points of the same target stream. The MoE
/// slices remain disjoint, including the down buffer read by the post-MoE kernel.
/// Wide global prefill uses a_pscr and a_part together, so a_pscr is kept separate.
struct VisitScratchReuse {
    moe_bytes: [usize; 6],
    local_bytes: usize,
    phases: VisitPhases,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitPhases { Off, Controller, Full }

impl VisitPhases {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None | Some("0") | Some("off") => Ok(Self::Off),
            Some("controller") => Ok(Self::Controller),
            Some("1") | Some("full") => Ok(Self::Full),
            Some(v) => Err(format!("INKLING_REUSE_PHASE_SCRATCH={v}: expected off, controller or full")),
        }
    }
}

impl VisitScratchReuse {
    fn for_rows(t_max: usize, phases: VisitPhases) -> Self {
        let t = t_max + 8;
        let r8 = 8 * t;
        Self { moe_bytes: [r8 * D * 2, r8 * D * 2, t * D, t * 144, r8 * 1152, r8 * 72],
               local_bytes: LA_GROUPS * LA_PART, phases }
    }

    fn moe_span(&self) -> u64 {
        self.moe_bytes.iter().map(|&bytes| crate::arena::align_up(bytes as u64, 256)).sum()
    }

    fn saved_bytes(&self) -> u64 {
        self.moe_span() + crate::arena::align_up(self.local_bytes as u64, 256)
    }

    fn bind(&self, scratch: &mut Scratch, partial_bytes: usize) {
        let base = scratch.a_part;
        assert!(self.local_bytes <= partial_bytes && self.moe_span() <= partial_bytes as u64);
        scratch.la_part = base;
        let mut moe = Bump { base, off: 0, end: base + partial_bytes as u64 };
        [scratch.gu, scratch.down, scratch.qc1, scratch.qs1, scratch.qc2, scratch.qs2] =
            self.moe_bytes.map(|bytes| moe.take(bytes));
    }
}

fn global_partial_bytes(capacity: u64) -> usize {
    (part_keys(capacity).div_ceil(1024) + 1) * 8 * 24 * 130 * 4
}

fn scratch_bytes_for(
    t_max: usize, capacity: u64, swa_stage_plan: &TailStagePlan, conv_stage_plan: &TailStagePlan, lean_vram: bool,
) -> u64 {
    let t = t_max + 8;
    let td = t * D;
    let r8 = 8 * t;
    let mut need = 0usize;
    let mut add = |b: usize| need += crate::arena::align_up(b as u64, 256) as usize;
    for _ in 0..12 { add(td * 2); }
    for b in [3 * td * 4, 3 * td * 4, td * 4, 4 * td * 4, 3 * td * 2, 2 * td * 2, t * 64 * 2, td * 4, td * 4, td * 4] {
        add(b);
    }
    for b in [t * 3072 * 2, t * 384 * 2, t * 3072 * 2, t * 24 * 2, t * 32 * 2, t * 32 * 2, t * KVW * 2, t * KVW * 2, t * KVW * 2, t * KVW * 2, t * 3072 * 2, t * 384 * 2, t * 3072 * 4, t * 24 * 4, t * 3072 * 2, td * 2, td * 4, td * 2, t * 128 * 4, t * 8 * 4, t * 8 * 4] {
        add(b);
    }
    let exact_moe_mul = if lean_vram { 0 } else { 1 };
    for b in [r8 * D * 2 * exact_moe_mul, r8 * 4, r8 * D * 2, r8 * 1152 * 2 * exact_moe_mul, r8 * 1152 * 2 * exact_moe_mul, r8 * 4, r8 * D * 2, td * 2, td * 2, LOGIT_ROWS * VOCAB * 4, 64 * 4] {
        add(b);
    }
    if !lean_vram {
        add(ATT_ROWS * H * (capacity as usize).min(EXACT_KEYS) * 8);
    }
    add(t.max(8) * H * 1024 * 2);
    add(8 * (3 * t + 128) * 3 * 130 * 4);
    for b in [t * D, t * 144, r8 * 1152, r8 * 72, (1 + (t + 128) * 9) * 4, 4 * (t + 64), LA_GROUPS * LA_PART, LA_GROUPS * 8 * 4] {
        add(b);
    }
    add(global_partial_bytes(capacity));
    add((part_keys(capacity).div_ceil(1024 * 32) + 1) * 8 * 24 * 130 * 4);
    for b in [swa_stage_plan.tail_bytes, conv_stage_plan.tail_bytes, swa_stage_plan.work_bytes, conv_stage_plan.work_bytes,
              td * 2, 4 * BLEND_M_ROWS * 64 * 2, 4 * BLEND_M_ROWS * D * 4, 4 * BLEND_M_ROWS * 4, LOGIT_ROWS * 64 * 8, (LOGIT_ROWS + 1) * 4] {
        add(b);
    }
    need as u64 + 4 * MIB
}

fn build_scratch(
    sbase: u64, scratch_bytes: u64, t_max: usize, capacity: u64,
    swa_stage_plan: &TailStagePlan, conv_stage_plan: &TailStagePlan, lean_vram: bool, reuse: Option<&VisitScratchReuse>,
) -> (Scratch, u64) {
    let t = t_max + 8;
    let td = t * D;
    let r8 = 8 * t;
    let exact_moe_mul = if lean_vram { 0 } else { 1 };
    let mut b = Bump { base: sbase, off: 0, end: sbase + scratch_bytes };
    let phases = reuse.map_or(VisitPhases::Off, |r| r.phases);
    let partial_bytes = global_partial_bytes(capacity);
    let prefill_bytes = 8 * (3 * t + 128) * 3 * 130 * 4;
    // Reserve the two scan owners first only in the new layout. While their scans
    // are idle the same addresses hold other activations. Keep the six MoE
    // slices at the start of a_part, including down used by the post-MoE kernel.
    let partial = (phases != VisitPhases::Off).then(|| b.take(partial_bytes));
    let prefill = (phases == VisitPhases::Full).then(|| b.take(prefill_bytes));
    let moe_span = reuse.map_or(0, VisitScratchReuse::moe_span);
    let mut controller = partial.map(|base| Bump { base, off: moe_span, end: base + partial_bytes as u64 });
    let mut pre_post = prefill.map(|base| Bump { base, off: 0, end: base + prefill_bytes as u64 });
    let mut ctl = |main: &mut Bump, bytes| controller.as_mut().unwrap_or(main).take(bytes);
    let mut pp = |main: &mut Bump, bytes| pre_post.as_mut().unwrap_or(main).take(bytes);
    let blocks = (0..12).map(|_| b.take(td * 2)).collect();
    let dedicated = |bytes| if reuse.is_some() { 0 } else { bytes };
    let mut scratch = Scratch {
        blocks,
        inputs: [ctl(&mut b, 3 * td * 4), ctl(&mut b, 3 * td * 4)],
        dests: b.take(td * 4),
        messages: b.take(4 * td * 4),
        xs: ctl(&mut b, 3 * td * 2),
        pair: ctl(&mut b, 2 * td * 2),
        hidden: ctl(&mut b, t * 64 * 2),
        g: ctl(&mut b, td * 4),
        f: ctl(&mut b, td * 4),
        blend: ctl(&mut b, td * 4),
        qraw: pp(&mut b, t * 3072 * 2),
        rraw: pp(&mut b, t * 384 * 2),
        gate: b.take(t * 3072 * 2),
        sink: b.take(t * 24 * 2),
        kdyn: pp(&mut b, t * 32 * 2),
        vdyn: pp(&mut b, t * 32 * 2),
        yk: pp(&mut b, t * KVW * 2),
        yv: pp(&mut b, t * KVW * 2),
        k: pp(&mut b, t * KVW * 2),
        v: pp(&mut b, t * KVW * 2),
        q: b.take(t * 3072 * 2),
        rq: b.take(t * 384 * 2),
        o: b.take(t * 3072 * 4),
        lse: b.take(t * 24 * 4),
        core: b.take(t * 3072 * 2),
        attn_out: pp(&mut b, td * 2),
        mix: pp(&mut b, td * 4),
        mlp_in: pp(&mut b, td * 2),
        rlogits: b.take(t * 128 * 4),
        ids: b.take(t * 8 * 4),
        gammas: b.take(t * 8 * 4),
        a1: b.take(r8 * D * 2 * exact_moe_mul),
        amax1: b.take(r8 * 4),
        gu: b.take(dedicated(r8 * D * 2)),
        h: b.take(r8 * 1152 * 2 * exact_moe_mul),
        a2: b.take(r8 * 1152 * 2 * exact_moe_mul),
        amax2: b.take(r8 * 4),
        down: b.take(dedicated(r8 * D * 2)),
        y: pp(&mut b, td * 2),
        embed_rows: ctl(&mut b, td * 2),
        logits: b.take(LOGIT_ROWS * VOCAB * 4),
        argmax: b.take(64 * 4),
        scores: if lean_vram { 0 } else { b.take(ATT_ROWS * H * (capacity as usize).min(EXACT_KEYS) * 8) },
        a_bias: b.take(t.max(8) * H * 1024 * 2),
        qc1: b.take(dedicated(t * D)),
        qs1: b.take(dedicated(t * 144)),
        qc2: b.take(dedicated(r8 * 1152)),
        qs2: b.take(dedicated(r8 * 72)),
        grp: b.take((1 + (t + 128) * 9) * 4),
        counters: b.take(4 * (t + 64)),
        route_hist: b.take(48 * 8 * 4 + ROUTE_HIST_M_BYTES),
        la_part: b.take(dedicated(LA_GROUPS * LA_PART)),
        la_ctr: b.take(LA_GROUPS * 8 * 4),
        a_pscr: prefill.unwrap_or_else(|| b.take(prefill_bytes)),
        a_part: partial.unwrap_or_else(|| b.take(partial_bytes)),
        a_gpart: b.take((part_keys(capacity).div_ceil(1024 * 32) + 1) * 8 * 24 * 130 * 4),
        stage_swa: b.take(swa_stage_plan.tail_bytes),
        stage_conv: b.take(conv_stage_plan.tail_bytes),
        work_swa: b.take(swa_stage_plan.work_bytes),
        work_conv: b.take(conv_stage_plan.work_bytes),
        stage_head: b.take(td * 2),
        hid_m: b.take(4 * BLEND_M_ROWS * 64 * 2),
        blend_m: b.take(4 * BLEND_M_ROWS * D * 4),
        ctr_m: b.take(4 * BLEND_M_ROWS * 4),
        am_part: b.take(LOGIT_ROWS * 64 * 8),
        am_ctr: b.take((LOGIT_ROWS + 1) * 4),
    };
    if let Some(layout) = reuse {
        layout.bind(&mut scratch, global_partial_bytes(capacity));
    }
    let phase_savings = controller.map_or(0, |p| p.off - moe_span) + pre_post.map_or(0, |p| p.off);
    (scratch, phase_savings)
}

/// Task verify-clean-floor: multi-row routing history after the T=1 one in `route_hist`: per visit [rows, ids[8][8]] i32.
const ROUTE_HIST_M_BYTES: usize = 48 * 80 * 4;
fn zero_scratch_counters(s: &Scratch, t_max: usize) -> Result<(), String> {
    let t = t_max + 8;
    cuda::memset_d8(s.am_ctr, 0, (LOGIT_ROWS + 1) * 4).map_err(|e| e.to_string())?;
    cuda::memset_d8(s.ctr_m, 0, 4 * BLEND_M_ROWS * 4).map_err(|e| e.to_string())?;
    cuda::memset_d8(s.counters, 0, 4 * (t + 64)).map_err(|e| e.to_string())?;
    cuda::memset_d8(s.route_hist, 0, 48 * 8 * 4 + ROUTE_HIST_M_BYTES).map_err(|e| e.to_string())?;
    cuda::memset_d8(s.la_ctr, 0, LA_GROUPS * 8 * 4).map_err(|e| e.to_string())?;
    Ok(())
}

struct Scratch {
    blocks: Vec<u64>,  // pool of bf16 [T, D]
    inputs: [u64; 2],  // fp32-sized [3, T, D] (bf16 or fp32 content)
    dests: u64,        // prelude dests fp32 [1, T, D]
    messages: u64,     // fp32 [4, T, D]
    xs: u64,           // bf16 [3, T, D]
    pair: u64,         // bf16 [T, 2D]
    hidden: u64,       // bf16 [T, 64]
    g: u64,
    f: u64,
    blend: u64, // fp32 [T, D]
    qraw: u64,
    rraw: u64,
    gate: u64,
    sink: u64,
    kdyn: u64,
    vdyn: u64,
    yk: u64,
    yv: u64,
    k: u64,
    v: u64,
    q: u64,
    rq: u64,
    o: u64,
    lse: u64,
    core: u64,
    attn_out: u64,
    mix: u64, // fp32 [T, D] (bf16 when normed)
    mlp_in: u64,
    rlogits: u64,
    ids: u64,
    gammas: u64,
    a1: u64,
    amax1: u64,
    gu: u64,
    h: u64,
    a2: u64,
    amax2: u64,
    down: u64,
    y: u64,
    embed_rows: u64,
    logits: u64, // fp32 [LOGIT_ROWS, V]
    argmax: u64,
    scores: u64, // fp64 [ATT_ROWS][24][capacity]
    a_bias: u64, // bf16 [8][24][1024]
    a_part: u64, // fp32 [chunks][8][24][130]
    qc1: u64, // packed activation codes, w13 input [T][2304] (NVFP4 uses half)
    qs1: u64, // scales [T][144]
    qc2: u64, // w2 input [8T][1152]
    qs2: u64, // [8T][72]
    grp: u64, // k_group / e_group_sorted output, 1 + (t + 128) * 9 ints
    counters: u64, // zeroed once; kernels reset what they use (k_router [T], k_blend_up [T], k_local_attn [8])
    route_hist: u64, // router-latency: the last T=1 routing of every visit, i32 [48][8] (prefetch predictor)
    la_part: u64,  // k_local_attn partials [6][8][24][130] f32 per group, LA_GROUPS groups
    la_ctr: u64,   // k_local_attn_groups counters [8] per group (zeroed once; decode uses `counters`)
    a_pscr: u64, // tiled prefill scratch: 8 * (3T + 128) * 3 * 130 fp32
    a_gpart: u64,
    // Private retained ring tails (commit sources) and reusable full-call workspaces.
    stage_swa: u64,
    stage_conv: u64,
    work_swa: u64,
    work_conv: u64,
    stage_head: u64,
    hid_m: u64,   // bf16 [4][BLEND_M_ROWS][64]
    blend_m: u64, // fp32 [4][BLEND_M_ROWS][D]
    ctr_m: u64,   // u32 [4][BLEND_M_ROWS], zeroed once, reset by k_blend_up_m
    am_part: u64, // k_argmax_wide partials: f32 [LOGIT_ROWS][64], then i32 [LOGIT_ROWS][64]
    am_ctr: u64,  // u32 [LOGIT_ROWS + 1] (the last one: k_sample_gumbel), zeroed once, reset in-kernel
}
/// Prefill sliding-window groups per k_local_attn_groups launch, and the partials block of one group.
const LA_GROUPS: usize = 32;
/// f_linear_wide / f_linear_seg_wide (engine_fast.cu WIDE_NT = 4, WIDE_RT = 4): weight rows and x rows
/// per CTA, and the dynamic shared memory of the split-K fold (7 x 32 x 64 floats).
const WIDE_N: usize = 64;
const WIDE_T: usize = 32;
const WIDE_SMEM: usize = 7 * 32 * 64 * 4;
const LA_PART: usize = 6 * 8 * 24 * 130 * 4; // decode_kernels.cu: part [LA_MAX_SR = 6][8][3 NQ][130] f32
/// Logits rows a forward can keep (the sampled verify transaction: anchor + up to 15 drafts; task copy-chain-15, was 8).
pub const LOGIT_ROWS: usize = 16;
/// Rows the tools score per forward by default (the scored-chunk grids of quality_sample / context_quality, `tf`, ...):
/// unchanged at 8 when LOGIT_ROWS grew to 16, so their outputs stay as before.
pub const SCORE_ROWS: usize = 8;
const ATT_ROWS: usize = 16;
/// Keys the exact attention's score scratch holds (exact mode is for short-context checks).
pub const EXACT_KEYS: usize = 16384;

pub struct Kernels {
    rmsnorm: Function,
    linear: Function,
    static_conv: Function,
    dynamic_conv: Function,
    kv_post: Function,
    store_kv: Function,
    qr_post: Function,
    attention: Function,
    attn_gate: Function,
    attn_res: Function,
    blend_mix: Function,
    route: Function,
    quant_nvfp4: Function,
    quant_mxfp8: Function,
    expert_gemm: Function,
    swiglu: Function,
    combine: Function,
    /// task exact-kv-adaptive-alias
    expert_hits: Function,
    residual: Function,
    softcap: Function,
    argmax: Function,
    group_sorted: Function,
    f_linear: Function,
    f_linear_tc1: Function,
    f_linear_tc8: Function,
    f_linear_seg1: Function,
    f_linear_seg8: Function,
    f_linear_wide: Function,
    f_linear_seg_wide: Function,
    f_quant_bf16_fp8_row: Function,
    f_linear_fp8_tc1: Function,
    f_linear8_seg1: Function,
    f_linear_m_seg1: Function,
    f_dq_nv4x2_bf16: Function,
    f_linear4x2_seg1: Function,
    f_linear4x2_seg_wide: Function,
    k_l2_prefetch: Function,
    k_l2pf_experts: Function,
    f_linear8_seg_wide: Function,
    f_expert_gemm: Function,
    f_attention: Function,
    a_bias: Function,
    a_scan1: Function,
    a_scan8: Function,
    a_scanm: Vec<ScanMK>,
    /// task verify-row-cost: single-column-group kernels for 9..13 rows at contexts up to 512k (n4u, n5u)
    a_scanm_short: Vec<ScanMK>,
    /// task copy-chain-15: the u-family scans (n4u, n5u, n6u: SK 64, CG 1, KG 4) for one-launch 9..16-row steps whose
    /// rows are bit-equal to the 8-row n3u scan (n6u approved by the user 2026-12-02)
    a_scanm_u: Vec<ScanMK>,
    a_group: Function,
    a_combine: Function,
    a_prefill: Function,
    a_local_prefill: Function,
}

/// Fast decode kernels of kernel-decode-fusion (None when built without decode_kernels.cu).
pub struct DecodeK {
    rmsnorm: Function,
    attn_res: Function,
    post_attn: Function,
    post_moe: Function,
    /// 8-CTA cluster variants (one element per thread, fast-mode tolerance)
    attn_res_c8: Function,
    post_attn_c8: Function,
    /// task step-bus-gap-4: k_post_attn_c8 with the pre-wait L2 prefetches (INKLING_SMALL_PF bit 2: 1-row steps, bit 8: all)
    post_attn_c8_pf: Function,
    post_moe_c8: Function,
    /// Fused e_combine + k_post_moe_c8 (and parallel independent messages attn_res_c8) for T = 1
    combine_post_moe_c8: Function,
    combine_post_moe_msg_c8: Function,
    /// Hardware SM120 PTX NVFP4 SwiGLU+quant (I = 1152, 0 SMEM hs[], bit-identical)
    swq_nvfp4_fast: Function,
    /// Parallel-softmax + hardware-NVFP4 T = 1 router+quant (bit-identical)
    route_quant_v2_nv: Function,
    route_quant_v2_mx: Function,
    /// task router-latency: the same routing with a shorter chain (INKLING_ROUTE_FAST=1)
    route_fast_nv: Function,
    route_fast_pfh_nv: Function,
    route_fast_mx: Function,
    route_fast_pfh_mx: Function,
    /// task verify-clean-floor: k_route_quant_m with the shorter per-token chain (2..8 rows)
    route_fast_m_nv: Function,
    route_fast_m_mx: Function,
    /// the same with predicted-expert prefetch CTAs and a multi-row routing history (task verify-clean-floor)
    route_fast_mpf_nv: Function,
    route_fast_mpf_mx: Function,
    /// Vectorized weight-prefetched global pre-attention (and fused global rel_bias4)
    pre_attn_fast: Function,
    pre_attn_fast_bias4: Function,
    quant_nvfp4: Function,
    quant_mxfp8: Function,
    group: Function,
    group16: Function,
    nv_w13: Function,
    nv_w2: Function,
    mx_w13: Function,
    mx_w2: Function,
    /// TMA-staged variants (same bits): weights fetched before griddepcontrol.wait, launched with PDL
    nv_w13_s: Function,
    nv_w2_s: Function,
    mx_w13_s: Function,
    mx_w2_s: Function,
    /// prefill (wide-n) experts: one CTA multiplies a staged weight tile with up to 64 rows of one expert
    group_wide: Function,
    nv_w13_w: Function,
    nv_w2_w: Function,
    mx_w13_w: Function,
    mx_w2_w: Function,
    swq_nvfp4: Function,
    swq_mxfp8: Function,
    router: Function,
    /// T = 1: router + top-8 + grouping + w13 input quantizer in one launch (same bits)
    route_quant_nv: Function,
    route_quant_mx: Function,
    blend_down: Function,
    blend_up: Function,
    /// up to 4 controller streams per launch pair (blockIdx.z = stream), same per-element arithmetic
    blend_down_m: Function,
    blend_up_m: Function,
    /// one whole controller per 8-CTA cluster (one launch for up to 4 streams)
    ctrl_c8: Function,
    /// k_ctrl_c8 with several tokens per cluster (same bits), and the resident-cluster limit it is sized by
    ctrl_c8n: Function,
    ctrl_c8_maxc: u32,
    /// e_argmax over 64 CTAs per row (same result)
    argmax_wide: Function,
    /// Session's Gumbel-max temperature sampler on the device
    sample_gumbel: Function,
    pre_attn: Function,
    /// k_pre_attn + k_rel_bias in one launch (local layers; same bits)
    pre_attn_bias: Function,
    /// the same with the bias table spread over 96 more CTAs (same bits)
    pre_attn_bias4: Function,
    /// the same for 2..8-row steps with one bias CTA per (r head, column quarter) for all rows (same bits)
    pre_attn_bias4m: Function,
    rel_bias: Function,
    local_q1: Function,
    local_q8: Function,
    local_groups: Function,
    /// task verify-row-cost: 2..8-row verify steps. Router + top-8 + grouping + w13 quantizer in one launch
    /// (same bits as k_router + k_group + k_quant_*); local attention with one 8-column tile per CTA (same bits as q8)
    route_quant_m_nv: Function,
    route_quant_m_mx: Function,
    local_q8c: Function,
    /// experiment (INKLING_LOCAL_W=64|128): sub-ranges of 64 / 128 keys + a separate fold (not bit-identical to q8)
    local_w64: Function,
    local_w128: Function,
    local_fold_w: Function,
}
/// `struct BlendSet` of decode_kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct BlendSet {
    dest: [u64; 4],
    msg: [u64; 4],
    down: [u64; 4],
    gain: [u64; 4],
    forget: [u64; 4],
    norm_w: [u64; 4],
    out: [u64; 4],
    hidden: u64,
    blend: u64,
    counters: u64,
    eps: f32,
}
/// Rows the multi-stream controller scratch (hid_m / blend_m / ctr_m) is sized for.
const BLEND_M_ROWS: usize = 8;
/// `struct PreAttn` of decode_kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PreAttn {
    pub ck: u64,
    pub cv: u64,
    pub xk: u64,
    pub xv: u64,
    pub kproj: u64,
    pub vproj: u64,
    pub kconv: u64,
    pub vconv: u64,
    pub qraw: u64,
    pub rraw: u64,
    pub qscale: u64,
    pub rscale: u64,
    pub kout: u64,
    pub vout: u64,
    pub q: u64,
    pub rq: u64,
    pub n0: i64,
    pub global: i32,
    pub conv_scale: f32,
    pub clip: f32,
    pub eps: f32,
    pub qclip: f32,
    pub rclip: f32,
}
/// Fast small kernels of decode_kernels.cu all start with griddepcontrol.wait (every CTA, before any
/// exit), so they may be launched with programmatic dependent launch; INKLING_SMALL_PDL=0 turns it off.
fn small_pdl() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_SMALL_PDL").map(|v| v != "0").unwrap_or(true))
}
// Ordinary forwards use the original 8-row decode/prefill boundary. Only a sampled
// verify transaction widens it. The override compares families within that transaction.
const DEFAULT_DECODE_ROWS: usize = 8;
fn sampled_verify_family_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("INKLING_VERIFY_FAMILY_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16).clamp(DEFAULT_DECODE_ROWS, LOGIT_ROWS))
}
/// Task copy-chain-15: INKLING_SCANM_SPLIT8 (default on): the global scan of a 9..16-row step runs per 8-row group (see
/// the scanm branch of the global visit); 0 = one multi-row launch (n4u / n5u / n4 / n6t3, other bits than 8-row steps).
/// INKLING_SCAN16 (default on): a 9..16-row step's global scan as one u-family launch when its chunking allows (see the
/// scanm branch); 0 = always per 8-row group.
fn scan16_one() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| env_bool_default("INKLING_SCAN16", true))
}
/// task joint-kv-default (review P1-1): every 9..16-row forward scans the global KV with the sampled-verify
/// wide family (one u-family launch, else one launch per 8-row group), not only sampled verification. Appends
/// and greedy / teacher-forced blocks of 9..16 rows used n4 / n6t3 (sk = 32) above 512k keys, which the joint
/// K+V reader does not implement, so a packed session fell back to the host-mapped raw view. The choice depends
/// only on t, so raw and joint storage on one executable run the same kernels. Projections, local attention and
/// MoE keep their prefill path for these rows (decode_family_rows is unchanged).
pub(crate) fn wide_scan_rows(t: usize) -> bool {
    (DEFAULT_DECODE_ROWS + 1..=SCANM_MAX_ROWS).contains(&t)
}
fn scanm_split8() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| env_bool_default("INKLING_SCANM_SPLIT8", true))
}
/// Default-on switch for A/B comparisons: `NAME=0` turns the fast path off (read once).
/// The 8-CTA cluster small ops (k_attn_res_c8, k_post_attn_c8, k_post_moe_c8, k_ctrl_c8; one element per thread)
/// are built for decode and verify steps. At prefill widths they cost twice the one-CTA-per-row kernels
/// (262k prefill: 23.7 s against 12.2 s for the small-op category, task prefill-smallop-regression), so steps with
/// more rows than this use the earlier kernels. INKLING_C8_MAX_ROWS overrides (test.sh sets it high so the
/// chunking-invariance digest keeps one kernel family for every chunk width).
fn c8_max_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("INKLING_C8_MAX_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}
/// Task long-prefill-speed: router logits as one GEMM for >= 512-row steps (INKLING_PREFILL_TC_ROUTER=0: off).
fn prefill_tc_router() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| env_bool_default("INKLING_PREFILL_TC_ROUTER", true))
}
/// Task long-prefill-speed: tiled local-attention prefill for steps of >= 512 rows. INKLING_PREFILL_LOCAL=0 (old
/// 8-row-group kernel) | 1 (tiled, bias table) | 2 (tiled, bias on the fly; default: 61 -> 19 ms per 2048-row
/// chunk, measured, results/2026-11-30-long-prefill-speed).
/// Task prefill-constant-part: wide pre-attention (INKLING_PREFILL_WIDE_PRE) and MT-4 NVFP4 expert GEMMs
/// (INKLING_PREFILL_MOE_MT4) for prefill steps; both default on, byte-identical to the kernels they replace.
fn prefill_wide_pre() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| env_bool_default("INKLING_PREFILL_WIDE_PRE", true))
}
fn prefill_moe_mt4() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| env_bool_default("INKLING_PREFILL_MOE_MT4", true))
}
fn prefill_local_mode() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("INKLING_PREFILL_LOCAL").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
/// Local attention for 2..8-row steps: sub-ranges of 64 keys + k_local_fold_w (default since the noise-floor check,
/// results/2026-11-30-verify-row-cost addendum: KL(main || w64) 0.92-1.12x the one-ulp floor at 4k, no significant dKL);
/// INKLING_LOCAL_W=0 restores k_local_attn_q8c (bit-identical to the old q8), 128 selects 128-key sub-ranges.
fn local_w() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("INKLING_LOCAL_W").ok().as_deref() { Some("0") => 0, Some("128") => 128, _ => 64 })
}
/// Task verify-clean-floor: INKLING_CTRL_C8N_MAXC overrides the resident-cluster count k_ctrl_c8n's grid is sized by
/// (measurement only; default: cuOccupancyMaxActiveClusters).
fn ctrl_c8n_gy() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("INKLING_CTRL_C8N_MAXC").ok().and_then(|v| v.parse().ok()))
}
/// Task router-latency: T=1 routing. INKLING_ROUTE_FAST=2 (default): k_route_fast_* + predicted-expert prefetch;
/// 1: the shorter chain without prefetch; 0: main's k_route_quant_v2. Same bits in every mode.
fn route_fast() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_FAST").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
/// Experts prefetched per NVFP4 visit (INKLING_ROUTE_PF_K, default 3: 9 MB, one router window of bus time).
/// Task verify-clean-floor: 2..8-row routing through k_route_fast_m_* (same bits as k_router + k_group + k_quant_*).
/// Default on; INKLING_ROUTE_FAST_M=0 restores the split kernels.
fn route_fast_m() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_FAST_M").map(|v| v != "0").unwrap_or(true))
}
/// Task verify-clean-floor: predicted-expert prefetch for 2..8-row steps (INKLING_ROUTE_PF_M: 0 off, 1 loop passes 2-3
/// from the previous pass, 2 (default) also elsewhere from the previous multi-row step); experts per NVFP4 / MXFP8 visit
/// INKLING_ROUTE_PF_KM / INKLING_ROUTE_PF_KM_MX (3 / 2; 5 and 8 measured slower). 4k: -0.15 / -0.18 / -0.15 ms at
/// 2 / 4 / 8 rows, 262k -0.13; byte-identical (L2 only). Only without a residency manager (the multi-row fast router).
fn route_pf_m() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_PF_M").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
fn route_pf_km() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_PF_KM").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}
fn route_pf_km_mx() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_PF_KM_MX").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
/// INKLING_ROUTE_FAST_RES (1 | 2 | 3): T=1 routing mode when a residency manager is attached (see Engine::moe).
/// Default 3: measured equal to 2 and +0.5 tok/s over 1 at ~966k exact + adaptive (results/2026-11-30-verify-clean-floor),
/// and it never reads a host-aliased expert over PCIe.
fn route_fast_res() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_FAST_RES").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}
fn route_pf_k() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_PF_K").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}
/// Experts prefetched per MXFP8 visit (INKLING_ROUTE_PF_K_MX, default 2: 11 MB of 5.5 MB w13 each).
fn route_pf_k_mx() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKLING_ROUTE_PF_K_MX").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
fn env_on(name: &'static str) -> bool {
    static CACHE: std::sync::Mutex<Vec<(&'static str, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut c = CACHE.lock().unwrap();
    if let Some(&(_, v)) = c.iter().find(|x| x.0 == name) { return v; }
    let v = std::env::var(name).map(|v| v != "0").unwrap_or(true);
    c.push((name, v));
    v
}
/// Visit indices at which a captured step is split into separately launched graphs, so the host
/// captures later visits while the GPU runs earlier ones. INKLING_GRAPH_CUTS="none" or a list.
fn graph_cuts() -> &'static [usize] {
    static CUTS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    CUTS.get_or_init(|| match std::env::var("INKLING_GRAPH_CUTS") {
        Ok(v) if v == "none" => Vec::new(),
        Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => vec![1, 4, 12, 24, 36],
    })
}
/// Rows of the step being enqueued (set at the start of every forward). PDL on the small kernels pays at decode
/// widths; at prefill widths (2048 rows) it cost 1.2 s of a 262k prefill (task prefill-smallop-regression).
static STEP_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
fn small_pdl_now() -> bool {
    small_pdl() && STEP_ROWS.load(std::sync::atomic::Ordering::Relaxed) <= c8_max_rows()
}
macro_rules! launch_small {
    ($f:expr, $d:expr, $s:expr; $($a:expr),* $(,)?) => {{
        if small_pdl_now() { launch_pdl!($f, $d, $s; $($a),*) } else { launch!($f, $d, $s; $($a),*) }
    }};
}
/// k_local_attn_q*: dynamic shared memory (decode_kernels.cu LA_SMEM_BYTES).
const LA_SMEM: i32 = 73728;
/// Full-window T=1 SM120 split and merge. The source and regeneration command are in ptx/local_attention_tiles.
struct LocalAttentionTiles {
    split: Function,
    merge: Function,
    _modules: [cuda::Module; 2],
}

impl LocalAttentionTiles {
    const SPLIT: &'static [u8] = include_bytes!(concat!(env!("OUT_DIR"), "/local_tile_split.cubin"));
    const MERGE: &'static [u8] = include_bytes!(concat!(env!("OUT_DIR"), "/local_tile_merge.cubin"));

    fn enabled(mode: Option<&std::ffi::OsStr>) -> Result<bool, String> {
        match mode {
            None => Ok(true),
            Some(value) if value == "tile64" => Ok(true),
            Some(value) if value == "legacy" => Ok(false),
            _ => Err("INKLING_LOCAL_ATTENTION must be tile64 or legacy".into()),
        }
    }

    fn load_for_decode(decode_available: bool) -> Result<Option<Self>, String> {
        let mode = std::env::var_os("INKLING_LOCAL_ATTENTION");
        if !Self::enabled(mode.as_deref())? || !decode_available {
            return Ok(None);
        }
        let load = |bytes: &[u8], entry: &str| -> Result<(cuda::Module, Function), String> {
            let module = cuda::Module::load(bytes).map_err(|e| format!("tile64 {entry}: {e}"))?;
            let func = module.function(entry).map_err(|e| format!("tile64 {entry}: {e}"))?;
            Ok((module, func))
        };
        let (a, split) = load(Self::SPLIT, "_split")?;
        let (b, merge) = load(Self::MERGE, "_merge")?;
        Ok(Some(Self { split, merge, _modules: [a, b] }))
    }

    fn supports(t: usize, n0: u64, k: RowSrc, v: RowSrc) -> bool {
        t == 1 && n0 >= 1023 && [k, v].iter().all(|row|
            row.dtype == 0 && row.cap == 1088 && row.row_bytes == 1024 && row.chunk_stride == 1024 &&
            row.n0 == n0 as i64 && row.ring != 0 && row.chunk != 0)
    }

    fn run(&self, kv: KSrc, s: &Scratch, n0: u64, stream: &Stream) -> Result<(), String> {
        let pos = n0 as i32;
        let first = pos - 1023;
        let null = 0u64; // Triton global and profiling scratch, both zero bytes in these modules.
        // Partial[16][24][130] entirely fits the existing local-attention scratch.
        const _: () = assert!(16 * 24 * 130 * 4 <= LA_GROUPS * LA_PART);
        crate::cuda::prof::hint(1024 * 2048);
        if small_pdl_now() {
            launch_pdl!(self.split, Dim::new((8, 16, 1), 128, 36864), stream;
                kv.k.ring, kv.v.ring, kv.k.chunk, kv.v.chunk, s.q, s.a_bias, s.la_part,
                pos, first, null, null).map_err(|e| format!("tile64 local split: {e}"))?;
            launch_pdl!(self.merge, Dim::new((24, 1, 1), 128, 0), stream;
                s.la_part, s.gate, s.sink, s.o, s.lse, s.core, null, null)
                .map_err(|e| format!("tile64 local merge: {e}"))
        } else {
            crate::cuda::prof::hint(1024 * 2048);
            launch!(self.split, Dim::new((8, 16, 1), 128, 36864), stream;
                kv.k.ring, kv.v.ring, kv.k.chunk, kv.v.chunk, s.q, s.a_bias, s.la_part,
                pos, first, null, null).map_err(|e| format!("tile64 local split: {e}"))?;
            launch!(self.merge, Dim::new((24, 1, 1), 128, 0), stream;
                s.la_part, s.gate, s.sink, s.o, s.lse, s.core, null, null)
                .map_err(|e| format!("tile64 local merge: {e}"))
        }
    }
}

#[cfg(test)]
mod local_tile_tests {
    use super::*;

    #[test]
    fn default_and_legacy_controls() {
        assert!(LocalAttentionTiles::enabled(None).unwrap());
        assert!(LocalAttentionTiles::enabled(Some("tile64".as_ref())).unwrap());
        assert!(!LocalAttentionTiles::enabled(Some("legacy".as_ref())).unwrap());
        assert!(LocalAttentionTiles::enabled(Some("".as_ref())).is_err());
    }

    #[test]
    fn tile64_requires_a_full_fp8_window_and_single_staged_row() {
        let row = RowSrc { ring: 1, chunk: 2, n0: 1023, cap: 1088, row_bytes: 1024, chunk_stride: 1024, dtype: 0 };
        assert!(LocalAttentionTiles::supports(1, 1023, row, row));
        assert!(!LocalAttentionTiles::supports(2, 1023, row, row));
        let early = RowSrc { n0: 1022, ..row };
        assert!(!LocalAttentionTiles::supports(1, 1022, early, early));
        for wrong in [RowSrc { dtype: 1, ..row }, RowSrc { cap: 1024, ..row },
            RowSrc { row_bytes: 2048, ..row }, RowSrc { chunk_stride: 2048, ..row },
            RowSrc { n0: 1022, ..row }, RowSrc { ring: 0, ..row }, RowSrc { chunk: 0, ..row }] {
            assert!(!LocalAttentionTiles::supports(1, 1023, row, wrong));
            assert!(!LocalAttentionTiles::supports(1, 1023, wrong, row));
        }
    }
}

/// `struct Norms` of decode_kernels.cu: per-query norm weights (null = fp32 output).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Norms {
    pub w: [u64; 4],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ResidencyCounters {
    /// Host seam invocations, including graph capture; not a count of GPU graph replays.
    pub prepare_calls: u64,
    pub distinct: u64,
    pub hits: u64,
    pub promotions: u64,
    pub fallback: u64,
    pub evictions: u64,
    pub promotion_payload_bytes: u64,
    pub boundary_move_batches: u64,
    pub relocated_slots: u64,
    pub evicted_slots: u64,
    pub failed_appends: u64,
    pub reconciliations: u64,
}
impl ResidencyCounters {
    fn record(&mut self, s: PrepareStats) {
        self.prepare_calls = self.prepare_calls.saturating_add(1);
        self.distinct = self.distinct.saturating_add(s.distinct as u64);
        self.hits = self.hits.saturating_add(s.hits as u64);
        self.promotions = self.promotions.saturating_add(s.promotions as u64);
        self.fallback = self.fallback.saturating_add(s.fallback as u64);
        self.evictions = self.evictions.saturating_add(s.evictions as u64);
        self.promotion_payload_bytes = self.promotion_payload_bytes.saturating_add(s.promotion_payload_bytes);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EngineResidencyStats {
    pub mode: ResidencyMode,
    pub ready: bool,
    pub graph_capture_supported: bool,
    pub pinned_bytes: u64,
    pub requested_budget_bytes: u64,
    pub reserved_slot_bytes: u64,
    pub resident_payload_bytes: u64,
    pub total: ResidencyCounters,
    pub last_prepare: PrepareStats,
}

/// Cumulative physical boundary costs. Counters survive reset_residency_stats so receipts
/// can safely take operation deltas. A moved slot is an allocation, not a byte/unit count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryStats {
    pub slots_moved: u64,
    /// Actual cached expert copies invalidated by boundary repair, including non-victim keys
    /// because the current manager invalidates all cache entries after any pool boundary move.
    pub experts_evicted: u64,
}
impl BoundaryStats {
    pub fn since(self, before: Self) -> Self {
        Self { slots_moved: self.slots_moved.saturating_sub(before.slots_moved),
            experts_evicted: self.experts_evicted.saturating_sub(before.experts_evicted) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotPolicy {
    /// Prefer GPU without changing any expert owner; use host on NoCapacity/WouldMoveSlots.
    PreferGpu,
    Host,
    GpuNoMoves,
    /// Explicit expert-cache reclamation. Requires attached exact host backing.
    GpuReclaim,
}

pub struct SnapshotOutcome {
    pub snapshot: Snapshot,
    pub actual_placement: Placement,
    pub fallback_reason: Option<NoMoveError>,
    pub slots_moved: u64,
    pub experts_evicted: u64,
}

fn snapshot_can_fallback(error: &KvError) -> Option<NoMoveError> {
    match error {
        KvError::SnapshotAllocation(e @ (NoMoveError::WouldMoveSlots | NoMoveError::NoCapacity)) => Some(*e),
        _ => None,
    }
}

fn validate_forward_request(ids: &[u32], n0: u64, capacity: u64, max_rows: usize, logit_rows: usize) -> Result<(), String> {
    if ids.is_empty() || ids.len() > max_rows || logit_rows > LOGIT_ROWS || logit_rows > ids.len() {
        return Err("forward rows/logit rows outside allocated capacity".into());
    }
    if ids.iter().any(|&id| id as usize >= VOCAB) {
        return Err("token ID outside model vocabulary".into());
    }
    let end = n0.checked_add(u64::try_from(ids.len()).map_err(|_| "CAPACITY_EXCEEDED: forward length overflow")?)
        .ok_or("CAPACITY_EXCEEDED: context position overflow")?;
    if end > capacity || end > MODEL_CONTEXT_TOKENS {
        return Err("CAPACITY_EXCEEDED: forward exceeds configured/model context capacity".into());
    }
    Ok(())
}

fn graph_policy(poisoned: bool, residency: Option<(bool, bool)>, requested: bool, has_probe: bool) -> Result<bool, String> {
    if poisoned {
        return Err("Engine state is poisoned; rebuild Engine before further execution".into());
    }
    if residency.is_some_and(|(ready, _)| !ready) {
        return Err("expert residency is not ready; forward rejected before append".into());
    }
    Ok(requested && !has_probe && residency.is_none_or(|(_, capture)| capture))
}

/// Global extent storage observed by this Engine. Logical format counts refer to the
/// current committed session; peaks include the private destination before its publication.
#[derive(Clone, Copy, Debug, Default)]
pub struct FarKvStats {
    /// "always-seal" preserves the original experiment; "elastic" is pressure-triggered.
    pub policy: &'static str,
    pub pressure_checks: u64,
    /// One event drains the entire currently eligible unshared far prefix.
    pub pressure_events: u64,
    /// Successful nonempty batches (pressure events with only pinned/near pages do not count).
    pub pressure_batches: u64,
    pub first_pressure_frontier: Option<u64>,
    pub largest_pressure_batch: u64,
    /// The append (+ future pack reserve) still cannot fit all experts after that batch.
    pub pressure_unresolved: u64,
    pub near_rows: u64,
    pub far_rows: u64,
    pub fp8_bytes: u64,
    pub nvfp4_bytes: u64,
    pub seal_calls: u64,
    pub seal_source_bytes: u64,
    pub seal_packed_bytes: u64,
    pub seal_wall_ms: f64,
    pub peak_kv_used_bytes: u64,
    pub peak_kv_carved_bytes: u64,
    pub last_query_start: u64,
    pub last_query_rows: u64,
    pub last_query_far_rows: u64,
}

/// Task exact-kv-mode: exact-precision far KV. The global KV is never sealed to FP8-K/NVFP4-V while the
/// coldest experts can make room for it: when the next append does not fit, the coldest experts (by an
/// English calibration, hits per slot unit; compiled in from experiments/nvfp4_k_scan/calib) are aliased to
/// pinned host memory under ResidencyMode::AliasOnly (static, CUDA graphs kept), as few as needed plus
/// EXACT_HEADROOM_EXTENTS of room so re-planning is rare. Only when even all experts aliased would not make
/// room does the ordinary far seal run. Aliasing moves bytes only: the arithmetic is the all-FP8 reference's.
pub struct ExactKv {
    /// expert keys (layer * 128 + expert), coldest first
    order: Vec<usize>,
    /// number of experts currently aliased (a prefix of `order`)
    pub cold: usize,
    pub events: u64,
    pub make_room_ms: f64,
    /// task exact-kv-adaptive-alias: per-session adaptive alias set (INKLING_EXACT_KV_ADAPT=1)
    adapt: Option<ExactAdapt>,
    /// task spec-full-context-alias: the automatic alias of the DEFAULT far format (FP8 K + NVFP4 V). The far policy
    /// seals exactly as without it; experts are aliased only when an allocation the default makes (a seal destination,
    /// the next KV extent) would not fit beside every resident expert. Created by the engine at that point, never before.
    pub auto: bool,
}
/// Task spec-full-context-alias: state of the automatic alias (None from `auto_alias_state` until it engaged).
#[derive(Clone, Copy, Debug, Default)]
pub struct AutoAliasState {
    /// KV length when it engaged
    pub engaged_at: u64,
    /// experts currently aliased to pinned host memory
    pub aliased: usize,
    /// make-room events (the first one attaches the residency manager)
    pub events: u64,
    pub make_room_ms: f64,
    /// ms of the first event (host backing load + first placement)
    pub engage_ms: f64,
    pub adapt: ExactAdaptStats,
}
/// Task exact-kv-adaptive-alias: the per-session adaptive alias set of exact mode.
/// Policy: a device counter (e_expert_hits, after every router) counts routed selections per expert. Every `interval`
/// forwards (idle, between forwards) the host reads and clears it and updates a decayed score
/// `ema = ema * decay + count`. Within each slot size (NVFP4 one unit, MXFP8 two), the hottest aliased expert swaps
/// with the coldest resident one while `ema_aliased >= ratio * ema_resident + margin` (hysteresis), at most
/// `max_swaps` per check; spare pool leases are filled first. A swap is one H2D copy of the promoted expert (the
/// bytes the next hit would read over PCIe anyway) and a slot-table update; nothing else moves. The session starts
/// from the static English set and all scores 0 (ties by the static rank), so nothing changes before the first
/// evidence. Make-room events alias the least-scored resident experts and use the cheap path (shrink_static).
struct ExactAdapt {
    hits: cuda::DeviceBuffer,
    balance_batch: bool,
    turn: TurnPlacement,
    draft_swaps: bool,
    ema: Vec<f64>,
    /// static rank position of every key (0 = coldest): the tie-break
    rank: Vec<usize>,
    forwards: u64,
    interval: u64,
    decay: f64,
    ratio: f64,
    margin: f64,
    max_swaps: usize,
    pub stats: ExactAdaptStats,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ExactAdaptStats {
    pub checks: u64,
    pub swaps: u64,
    pub swap_bytes: u64,
    pub swap_ms: f64,
    pub cheap_events: u64,
    pub cheap_moved: u64,
    pub full_events: u64,
}
fn env_f(k: &str, d: f64) -> f64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
pub const EXACT_HEADROOM_EXTENTS: u64 = 16;
/// Headroom in FP8 extents for exact mode's make-room events: INKLING_EXACT_KV_HEADROOM (task exact-kv-mode gap
/// addition: a mounted session that only decodes needs little), else EXACT_HEADROOM_EXTENTS.
pub fn exact_kv_headroom() -> u64 {
    std::env::var("INKLING_EXACT_KV_HEADROOM").ok().and_then(|v| v.parse().ok()).unwrap_or(EXACT_HEADROOM_EXTENTS)
}
const EXACT_RANK: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/calib/expert_rank_en.txt"));
/// Parse the calibration file: one line per expert `layer expert hits`, any order; returns keys coldest first
/// by hits per slot unit (MXFP8 layers 20..23 take two units), ties by key.
pub fn exact_kv_rank(text: &str) -> Result<Vec<usize>, String> {
    let mut hits = vec![u64::MAX; N_LAYERS * N_EXPERTS];
    for l in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let v: Vec<u64> = l.split_whitespace().map(|x| x.parse().map_err(|_| format!("bad rank line {l:?}"))).collect::<Result<_, _>>()?;
        if v.len() != 3 || v[0] as usize >= N_LAYERS || v[1] as usize >= N_EXPERTS { return Err(format!("bad rank line {l:?}")); }
        hits[v[0] as usize * N_EXPERTS + v[1] as usize] = v[2];
    }
    if hits.contains(&u64::MAX) { return Err("rank file does not cover all 3,072 experts".into()); }
    let units = |k: usize| if k / N_EXPERTS >= 20 { 2.0 } else { 1.0 };
    let mut order: Vec<usize> = (0..N_LAYERS * N_EXPERTS).collect();
    order.sort_by(|&a, &b| (hits[a] as f64 / units(a)).total_cmp(&(hits[b] as f64 / units(b))).then(a.cmp(&b)));
    Ok(order)
}

struct FarGlobalKv {
    policy: FarKvPolicy,
    elastic: bool,
    reserve_slots: u64,
    stats: FarKvStats,
    pack: Function,
    pack_fp8k_nv4v: Function,
    pack_fp8k_s0: Function,
    _module: cuda::Module,
}
impl FarGlobalKv {
    const CUBIN: &'static [u8] = include_bytes!(concat!(env!("OUT_DIR"), "/seal_extent.cubin"));
    // Version the age rule, seal timing, and input/scale/code ordering as part of the image ABI.
    const IDENTITY: &'static [u8] = b"inkling-far-kv-v1/fp8-source/channel16-e4m3-e2m1-rne/before-next-call";

    const ELASTIC_IDENTITY: &'static [u8] = b"inkling-elastic-far-v2/first-fit-append-plus-pack-reserve/oldest-unshared-full-batch/near16";

    fn load(policy: FarKvPolicy, elastic: bool, reserve_slots: u64) -> Result<Self, String> {
        let module = cuda::Module::load(Self::CUBIN).map_err(|e| format!("far KV seal module: {e}"))?;
        let pack = module.function("seal_global_fp8_nvfp4").map_err(|e| format!("far KV seal symbol: {e}"))?;
        let pack_fp8k_nv4v = module.function("seal_global_fp8_fp8k_nv4v").map_err(|e| format!("far KV fp8k symbol: {e}"))?;
        let pack_fp8k_s0 = module.function("seal_global_fp8_fp8k_s0").map_err(|e| format!("far KV fp8k_s0 symbol: {e}"))?;
        Ok(Self { policy, elastic, reserve_slots, stats: FarKvStats { policy: if elastic { "elastic" } else { "always-seal" }, ..Default::default() }, pack, pack_fp8k_nv4v, pack_fp8k_s0, _module: module })
    }
}

/// Frontier shared by serving proposal width and pressure-gated lossless KV.
pub const LONG_KV_FRONTIER: u64 = 700_000;

#[derive(Clone, Copy, PartialEq)]
enum StorageMode { Native, SwaAblation, Bf16Oracle, FarNvfp4(u32), ElasticFarNvfp4, JointFp8, JointThreshold }

#[cfg(feature = "joint-fp8")]
#[path = "joint_serving.rs"]
mod joint_serving;
#[cfg(feature = "joint-checkpoint")]
#[path = "joint_checkpoint_serving.rs"]
mod joint_checkpoint_serving;
#[cfg(feature = "joint-checkpoint")]
pub use crate::kv::joint_kv_store::idle::{IdleInterrupt, IdleProgress};

pub struct Engine {
    #[cfg(feature = "joint-fp8")]
    joint: Option<joint_serving::Serving>,
    #[cfg(feature = "joint-fp8")]
    joint_threshold: bool,
    #[cfg(feature = "joint-checkpoint")]
    joint_idle: Option<crate::kv::joint_kv_store::idle::IdleStore>,
    #[cfg(feature = "joint-checkpoint")]
    joint_idle_generation: Option<u64>,
    #[cfg(feature = "joint-checkpoint")]
    joint_idle_completions: u64,
    #[cfg(feature = "placement-bench")]
    route_traffic: Option<RefCell<route_traffic::RouteTraffic>>,
    #[cfg(feature = "placement-bench")]
    document_hits: Option<cuda::DeviceBuffer>,
    dspark_storage: Option<cuda::DeviceBuffer>,
    // Field order is deliberate: mapped backing must die while Runtime/context still lives.
    oracle: RefCell<Option<crate::oracle::Oracle>>,
    residency: RefCell<Option<ResidencyManager>>,
    /// Task spec-full-context-alias: the automatic alias's host backing, built in the background before it engages.
    alias_preload: Option<crate::residency::Preload>,
    residency_mode: Option<ResidencyMode>,
    residency_total: Cell<ResidencyCounters>,
    residency_last: Cell<PrepareStats>,
    boundary_total: Cell<BoundaryStats>,
    forward_poisoned: bool,
    // Only a real eager output-head submission or a graph launch can overwrite saved logits.
    pub(crate) last_forward_may_write_logits: bool,
    image_loading: bool,
    image_identity: Option<crate::session_image::Identity>,
    // Ownership precedes kv/rt so a drained quarantine frees units before the arena.
    image_quarantine: Option<(Option<crate::kv::image::ImportOwner>, Vec<u8>)>,
    far_global_kv: Option<FarGlobalKv>,
    /// Task exact-kv-mode: opt-in exact-precision far KV (see ExactKv).
    exact_kv: Option<ExactKv>,
    strict_fp8_kv: bool,
    /// Task spec-full-context-alias: the automatic alias of the default far format is armed (default on for far
    /// engines; INKLING_AUTO_ALIAS=0 or set_auto_alias(false) turns it off), and (engaged_at, engage_ms) once engaged.
    auto_alias: bool,
    auto_alias_engaged: Option<(u64, f64)>,
    far_quarantine: Option<FarSeal>,
    /// Experiment (feature `far-repair`): exact FP8 repair of the NVFP4-selected far keys.
    #[cfg(feature = "far-repair")]
    pub far_repair: RefCell<Option<crate::far_repair::FarRepair>>,
    /// Feature `far-repair` (task fused-repair-default): the 1M default decode repair, maintained by forward().
    #[cfg(feature = "far-repair")]
    pub fused_auto: Option<crate::far_repair::FusedRepairConfig>,
    #[cfg(feature = "far-repair")]
    fused_far_rows_seen: u64,
    /// Fast far-key prefill attention (tasks prefill-far-4bit, long-prefill-speed).
    pub prefill_far4: RefCell<Option<crate::prefill_far4::PrefillFar4>>,
    /// Task long-prefill-speed: tensor-core loop controller for >= 512-row steps (INKLING_PREFILL_TC_BLEND=0: off).
    prefill_blend: Option<crate::prefill_far4::PrefillBlend>,
    /// Experiment (feature `offload-drop`, task offload-precise-kv-1m): in pass 3 (visits 30..42), a
    /// non-resident selection of rank >= .0 is dropped instead of fetched; .1 = renormalize.
    #[cfg(feature = "offload-drop")]
    pub drop_pass3: Cell<Option<(usize, bool)>>,
    #[cfg(feature = "offload-drop")]
    pub drop_count: Cell<u64>,
    /// Host wall ms spent in RouteDma prepare (sync + readback + policy + H2D promotions).
    #[cfg(feature = "offload-drop")]
    pub prepare_ms: Cell<f64>,
    pub kv: KvManager<GpuMem>,
    pub cfg: EngineConfig,
    swa_dtype: Dtype,
    // Explicit quality-only construction is not represented by native persistence identity.
    swa_quality_only: bool,
    pub visits: Vec<Visit>,
    k: Kernels,
    lw: Vec<LayerW>,
    attn_q: Vec<(u64, usize)>, // layer -> (ptr, rows)
    mlp_q: Vec<u64>,
    msg_q: Vec<u64>,
    out_q: u64,
    embed_norm: u64,
    final_norm: u64,
    unembed: u64,
    unembed_fp8: Option<(u64, u64)>,
    target_fp8_unembed: bool,
    embed_host: PinnedBuffer,
    embed_stage: PinnedBuffer,
    s: Scratch,
    scratch_kv: Option<crate::arena::KvUnits>,
    lean_vram: bool,
    scratch_shrunk_at: Option<u64>,
    swa_ring_cap: usize,
    conv_ring_cap: usize,
    t_max: usize,
    swa_stage_plan: TailStagePlan,
    conv_stage_plan: TailStagePlan,
    loaded: Vec<bool>,
    pub modes: Modes,
    pub timer: std::cell::RefCell<Option<Timer>>,
    local_tiles: Option<LocalAttentionTiles>,
    _attn_mod: crate::cuda::Module,
    _scanm_mod: crate::cuda::Module,
    _dec_mod: crate::cuda::Module,
    pub dk: Option<DecodeK>,
    /// Replay decode steps (T rows, no probe) as one CUDA graph: captured per step (the position is in
    /// the arguments), applied to the executable graph with cuGraphExecUpdate.
    pub use_graph: bool,
    /// Maximum width using the decode kernel family in this forward. Owned by this
    /// Engine so simultaneous ordinary and verification forwards cannot share a mode.
    decode_family_rows: usize,
    /// Task dspark-device-loop: a decision enqueued right after the logits of the next forward.
    #[cfg(feature = "dspark")]
    pub(crate) dspark_tail: Option<crate::dspark_verify::DecisionTail>,
    /// One executable graph per step segment (see GRAPH_CUTS), keyed by row count.
    graph_exec: std::cell::RefCell<Vec<Option<(usize, cuda::GraphExec)>>>,
    pub graph_stats: std::cell::Cell<(u64, u64)>, // (updates, instantiations)
    /// Segments already launched by the step being captured (graph_cut).
    graph_segs: std::cell::Cell<usize>,
    /// HOST_PROF: when the first segment of the last captured step was launched
    first_launch: std::cell::Cell<Option<std::time::Instant>>,
    /// host seconds per phase of graph steps: begin_append, capture, update+launch, wait for GPU, commit
    pub host_times: std::cell::Cell<[f64; 5]>,
    /// Experiment B (INKLING_L2PF >= 4): side stream + fork / join events for concurrent L2 prefetch.
    l2pf_side: Option<(cuda::Stream, cuda::Event, cuda::Event)>,
    l2pf_pending: std::cell::Cell<bool>,
    _host: PinnedBuffer,
    // Destroy all Engine-owned CUDA resources first; Runtime owns the primary context and
    // drops it last. Declaration order, not named constructor order, determines Rust Drop.
    pub rt: Runtime,
}

fn read_f32(path: &std::path::Path, off: u64, n: usize) -> Vec<f32> {
    let f = std::fs::File::open(path).unwrap();
    let mut b = vec![0u8; n * 4];
    f.read_exact_at(&mut b, off).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

impl Engine {
    /// Opt-in persistent target sessions. Pin full checkpoint bytes and arithmetic before loading.
    /// Ordinary construction avoids this extra I/O and cannot export/import context images.
    pub fn new_for_images(cfg: EngineConfig, modes: Modes) -> Result<Engine, String> {
        Self::new_image_engine(cfg, modes, StorageMode::Native)
    }

    /// Persistent counterpart of new_with_far_nvfp4. Bind the selected codec and age rule.
    pub fn new_for_images_with_far_nvfp4(cfg: EngineConfig, modes: Modes) -> Result<Engine, String> {
        Self::new_for_images_with_far_nvfp4_window(cfg, modes, 1)
    }
    pub fn new_for_images_with_far_nvfp4_window(cfg: EngineConfig, modes: Modes, near_extents: u32) -> Result<Engine, String> {
        if modes.global_attention != Arith::Fast {
            return Err("far NVFP4 images require fast global attention".into());
        }
        Self::new_image_engine(cfg, modes, StorageMode::FarNvfp4(near_extents))
    }

    /// Pressure-triggered serving identity, distinct from the historical always-seal policy.
    pub fn new_for_images_with_elastic_far_nvfp4(cfg: EngineConfig, modes: Modes) -> Result<Engine, String> {
        if modes.global_attention != Arith::Fast {
            return Err("elastic far NVFP4 images require fast global attention".into());
        }
        Self::new_image_engine(cfg, modes, StorageMode::ElasticFarNvfp4)
    }

    /// Production chat and benchmark policy. Exact KV uses the existing high-pressure expert alias;
    /// fast KV can seal old values. An optional draft reads the quantized head independently of the target.
    pub fn new_for_serving(cfg: EngineConfig, modes: Modes, fast_kv: bool, images: bool, head: ServingHead, draft: bool) -> Result<Engine, String> {
        Self::new_serving_policy(cfg, modes, fast_kv, images, head, draft, false)
    }

    #[cfg(feature = "joint-checkpoint")]
    pub fn new_checkpoint_serving(cfg: EngineConfig, modes: Modes, fast_kv: bool, head: ServingHead, draft: bool) -> Result<Engine, String> {
        Self::new_serving_policy(cfg, modes, fast_kv, true, head, draft, true)
    }

    fn new_serving_policy(cfg: EngineConfig, modes: Modes, fast_kv: bool, images: bool, head: ServingHead, draft: bool, checkpoints: bool) -> Result<Engine, String> {
        if cfg.kv != Dtype::Fp8 || modes.global_attention != Arith::Fast || modes.unembedding != Arith::Fast {
            return Err("serving requires FP8 KV, fast global attention and fast output arithmetic".into());
        }
        let joint_env = std::env::var("INKLING_JOINT_FP8");
        let mut joint_mode = joint_env.as_deref();
        // task joint-kv-default (user decision 2026-12-06): the lossless joint K+V far KV is the default
        // in builds that carry its readers, under the staged threshold rule (>= LONG_KV_FRONTIER rows and
        // cold experts to repay). Lossy (fast) KV keeps its own sealing policy. INKLING_JOINT_FP8=0 is the
        // off switch; below the frontier the threshold policy resolves to the stock storage mode anyway.
        if cfg!(feature = "joint-fp8-prefill") && !fast_kv && matches!(joint_mode, Err(std::env::VarError::NotPresent) | Ok("")) {
            joint_mode = Ok("threshold");
        }
        if checkpoints {
            match joint_mode {
                Err(std::env::VarError::NotPresent) | Ok("" | "threshold") => joint_mode = Ok("threshold"),
                _ => return Err("checkpoint serving requires threshold original-FP8 storage".into()),
            }
        }
        let storage = match joint_mode {
            Err(std::env::VarError::NotPresent) | Ok("") | Ok("0") => StorageMode::ElasticFarNvfp4,
            Ok("threshold") if fast_kv => return Err("threshold joint FP8 requires original-FP8 serving".into()),
            Ok("threshold") if !cfg!(feature = "joint-fp8-prefill") => return Err("threshold joint FP8 requires joint-fp8-prefill".into()),
            Ok("threshold") if !checkpoints && cfg.capacity < LONG_KV_FRONTIER => StorageMode::ElasticFarNvfp4,
            Ok("threshold") => StorageMode::JointThreshold,
            Ok("1") if fast_kv => return Err("joint FP8 requires original-FP8 serving".into()),
            Ok("1") if cfg!(feature = "joint-fp8") => StorageMode::JointFp8,
            Ok("1") => return Err("INKLING_JOINT_FP8=1 requires the joint-fp8 build feature".into()),
            _ => return Err("INKLING_JOINT_FP8 must be 0, 1 or threshold".into()),
        };
        let heads = Some((head, draft));
        let mut eng = if images {
            Self::new_image_engine_with_heads(cfg, modes, storage, false, heads)?
        } else {
            let mut eng = Self::new_internal2(cfg, Dtype::Fp8, storage, true, false, heads)?;
            eng.modes = modes;
            eng
        };
        if !fast_kv {
            eng.strict_fp8_kv = true;
            eng.enable_exact_kv()?;
        }
        Ok(eng)
    }

    fn new_image_engine(cfg: EngineConfig, modes: Modes, storage: StorageMode) -> Result<Engine, String> {
        Self::new_image_engine_with_heads(cfg, modes, storage, modes.projections == Arith::Fast, None)
    }

    fn new_image_engine_with_heads(cfg: EngineConfig, modes: Modes, storage: StorageMode, default_low_bit_proj: bool, heads: Option<(ServingHead, bool)>) -> Result<Engine, String> {
        if cfg.expert_layers != (0..N_LAYERS).collect::<Vec<_>>() {
            return Err("session images require all 24 target expert layers".into());
        }
        let mut identity = crate::session_image::computation_identity(&cfg.snapshot, modes)?;
        let swa_dtype = cfg.kv;
        let mut eng = Self::new_internal2(cfg, swa_dtype, storage, modes.unembedding == Arith::Fast, default_low_bit_proj, heads)?;
        let after = crate::session_image::computation_identity(&eng.cfg.snapshot, modes)?;
        if after != identity { return Err("checkpoint changed while loading Engine".into()); }
        if eng.local_tiles.is_some() && modes.local_attention == Arith::Fast && eng.cfg.kv == Dtype::Fp8 {
            // Bind the arithmetic actually selected by this Engine, including its compiled modules.
            identity.computation = crate::session_image::hash_parts(&[
                &identity.computation, LocalAttentionTiles::SPLIT, LocalAttentionTiles::MERGE,
            ])?;
        }
        if eng.rt.fp8_proj {
            let fmt = eng.rt.proj_fmt;
            identity.computation = crate::session_image::hash_parts(&[&identity.computation, b"attn-proj-formats-v1", &fmt])?;
        }
        if let Some(far) = eng.far_global_kv.as_ref() {
            identity.computation = crate::session_image::hash_parts(&[
                &identity.computation, FarGlobalKv::IDENTITY, FarGlobalKv::CUBIN,
                &far.policy.near_rows.to_le_bytes(), &far.policy.rollback_rows.to_le_bytes(),
            ])?;
            // Preserve the old hash byte-for-byte for the explicit always-seal constructors.
            if far.elastic {
                identity.computation = crate::session_image::hash_parts(&[
                    &identity.computation, FarGlobalKv::ELASTIC_IDENTITY, &far.reserve_slots.to_le_bytes(),
                ])?;
            }
        }
        eng.modes = modes;
        eng.image_identity = Some(identity);
        Ok(eng)
    }

    pub fn new(cfg: EngineConfig) -> Result<Engine, String> {
        let swa_dtype = cfg.kv;
        Self::new_internal(cfg, swa_dtype, StorageMode::Native, true)
    }

    /// Native engine with BF16 unembedding kept resident by default (for Arith::Exact unembedding callers).
    pub fn new_exact_unembed(cfg: EngineConfig) -> Result<Engine, String> {
        let swa_dtype = cfg.kv;
        Self::new_internal(cfg, swa_dtype, StorageMode::Native, false)
    }

    /// Opt-in target FP8 serving with immutable far global extents packed to NVFP4.
    /// The caller sets fast global attention before forwarding (as for Engine::new).
    pub fn new_with_far_nvfp4(cfg: EngineConfig) -> Result<Engine, String> {
        Self::new_with_far_nvfp4_window(cfg, 1)
    }
    pub fn new_with_far_nvfp4_window(cfg: EngineConfig, near_extents: u32) -> Result<Engine, String> {
        Self::new_internal(cfg, Dtype::Fp8, StorageMode::FarNvfp4(near_extents), true)
    }

    /// Default production Fast/FP8 storage policy. Keep 16 extent lengths plus rollback raw;
    /// demote only when a forthcoming append and one pack workspace threaten full expert fit.
    /// Engine::new remains unchanged for Exact, BF16, graphs and diagnostic callers.
    pub fn new_with_elastic_far_nvfp4(cfg: EngineConfig) -> Result<Engine, String> {
        Self::new_internal(cfg, Dtype::Fp8, StorageMode::ElasticFarNvfp4, true)
    }

    /// Quality-only storage ablation: cfg.kv selects global KV and swa_dtype selects local KV.
    /// Arithmetic modes and exact expert transport remain caller-controlled as for new().
    /// Even same-dtype controls reject Session/snapshot/image APIs until their identity can
    /// express this constructor; use direct Engine::forward and report both storage dtypes.
    pub fn new_with_swa_dtype(cfg: EngineConfig, swa_dtype: Dtype) -> Result<Engine, String> {
        Self::new_internal(cfg, swa_dtype, StorageMode::SwaAblation, true)
    }

    /// Actual SWA storage dtype, independent of the global dtype in cfg.kv.
    pub fn swa_dtype(&self) -> Dtype {
        self.swa_dtype
    }

    /// Experimental append-only oracle: full BF16 history is pageable host memory, while one
    /// reusable visit cache lives inside the preallocated arena. Only direct eager forward is
    /// supported; Session/snapshot/image/graph/residency APIs are explicitly excluded.
    pub fn new_bf16_oracle(cfg: EngineConfig) -> Result<Engine, String> {
        if cfg.kv != Dtype::Bf16 || cfg.e != 4096 || cfg.expert_layers != (0..N_LAYERS).collect::<Vec<_>>() {
            return Err("BF16 oracle requires BF16, E4096 and all 24 resident expert layers".into());
        }
        let mut engine = Self::new_internal(cfg, Dtype::Bf16, StorageMode::Bf16Oracle, true)?;
        if engine.dk.is_none() { return Err("BF16 oracle requires production decode kernels; fallback arithmetic is unsupported".into()); }
        engine.modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast,
            global_attention: Arith::Fast, local_attention: Arith::Fast, small_ops: Arith::Fast };
        Ok(engine)
    }

    fn new_internal(cfg: EngineConfig, swa_dtype: Dtype, storage: StorageMode, default_fp8_unembed: bool) -> Result<Engine, String> {
        Self::new_internal2(cfg, swa_dtype, storage, default_fp8_unembed, matches!(storage, StorageMode::FarNvfp4(_) | StorageMode::ElasticFarNvfp4), None)
    }

    /// `default_fp8_proj` selects the historical mixed format for legacy constructors. Production serving uses
    /// original BF16 weights unless an explicit format override is supplied. See `proj_formats`.
    fn new_internal2(cfg: EngineConfig, swa_dtype: Dtype, storage: StorageMode, default_fp8_unembed: bool, default_fp8_proj: bool, heads: Option<(ServingHead, bool)>) -> Result<Engine, String> {
        crate::util::start_mark("engine: begin");
        let joint = matches!(storage, StorageMode::JointFp8 | StorageMode::JointThreshold);
        #[cfg(feature = "joint-fp8")]
        let joint_threshold = storage == StorageMode::JointThreshold;
        let storage = if joint { StorageMode::ElasticFarNvfp4 } else { storage };

        let oracle_enabled = storage == StorageMode::Bf16Oracle;
        let swa_quality_only = storage == StorageMode::SwaAblation;
        if cfg.capacity == 0 || cfg.capacity > MODEL_CONTEXT_TOKENS || cfg.t_max == 0 || cfg.t_max > 65536 {
            return Err("Engine capacity must be 1..1048576 and t_max 1..65536".into());
        }
        let t = cfg.t_max as usize + 8;
        let (mut kvc, swa_stage_plan, conv_stage_plan) = target_state_layout(&cfg, swa_dtype);
        let swa_ring_cap = kvc.kinds[0].rings[0].cap() as usize;
        let conv_ring_cap = kvc.kinds[0].rings[1].cap() as usize;
        let default_elastic_near = if FarKvPolicy::format_from_env() == crate::kv::ExtentFormat::Fp8KNv4V { 2 } else { 16 };
        let far_near = match storage { StorageMode::FarNvfp4(near) => Some(near), StorageMode::ElasticFarNvfp4 => Some(default_elastic_near), _ => None };
        if storage == StorageMode::ElasticFarNvfp4 && cfg.expert_layers != (0..N_LAYERS).collect::<Vec<_>>() {
            return Err("elastic far NVFP4 requires all 24 expert layers".into());
        }
        let far_policy = far_near.map(|near| FarKvPolicy::with_near_extents(&kvc, near)).transpose()?;
        let oracle_layout = if oracle_enabled {
            kvc.kinds[0].global = None; // Real ring-only manager, never a fictitious context limit.
            Some(crate::oracle::Layout::new(cfg.capacity, cfg.e)?)
        } else { None };
        // Default lean_vram to ON for far-KV serving engines, and fp8_unembed to ON for all engines
        // except explicit Arith::Exact unembedding constructors (overridable via env).
        let lean_vram = env_bool_default("INKLING_LEAN_VRAM", far_policy.is_some());
        let target_fp8_unembed = heads.map_or_else(
            || env_bool_default("INKLING_FP8_UNEMBED", default_fp8_unembed),
            |(head, _)| head == ServingHead::Fp8,
        );
        let fp8_unembed = target_fp8_unembed || heads.is_some_and(|(_, draft)| draft);
        let proj_fmt = proj_formats(default_fp8_proj)?;
        let fp8_proj = proj_fmt.iter().any(|&f| f != crate::engine::PROJ_BF16_FMT);
        let projection_screen = projection_screen::from_env(fp8_proj)?;
        let ordinary_scratch = scratch_bytes_for(cfg.t_max as usize, cfg.capacity, &swa_stage_plan, &conv_stage_plan, lean_vram);
        // At 512 rows the normal serving region is fixed; its addresses never move over a turn.
        // Leave alternate constructors (including a_part_ptr probes) and elastic resize paths alone.
        // task joint-kv-default: full phase-scratch reuse is the default wherever its preconditions hold
        // (lean full-context serving, t_max=512; validated 3 seeds x 8 kinds, frees ~135 MiB).
        // INKLING_REUSE_PHASE_SCRATCH=off turns it off; an explicit value keeps its strict checks.
        let phases = if heads.is_some() {
            match std::env::var("INKLING_REUSE_PHASE_SCRATCH").ok().as_deref() {
                None if cfg.t_max == 512 && cfg.capacity == MODEL_CONTEXT_TOKENS && lean_vram => VisitPhases::Full,
                v => VisitPhases::parse(v)?,
            }
        } else { VisitPhases::Off };
        let reuse = if heads.is_some() && (phases != VisitPhases::Off || env_on_default_off("INKLING_REUSE_VISIT_SCRATCH")) {
            if cfg.t_max != 512 || cfg.capacity != MODEL_CONTEXT_TOKENS || !lean_vram {
                return Err("fixed visit scratch reuse requires lean full-context serving with t_max=512".into());
            }
            Some(VisitScratchReuse::for_rows(cfg.t_max as usize, phases))
        } else { None };
        // Run the same address planner at base zero to size the optional slices before
        // reserving the arena. Its padded shapes and alignment have a single source.
        let phase_savings = if phases == VisitPhases::Off { 0 } else {
            build_scratch(0, ordinary_scratch, cfg.t_max as usize, cfg.capacity,
                          &swa_stage_plan, &conv_stage_plan, lean_vram, reuse.as_ref()).1
        };
        let scratch_bytes = ordinary_scratch - reuse.as_ref().map_or(0, VisitScratchReuse::saved_bytes) - phase_savings;
        if phase_savings != 0 {
            eprintln!("PHASE_SCRATCH extra_saved_bytes={phase_savings}");
        }
        if reuse.is_some() {
            eprintln!("VISIT_SCRATCH ordinary_bytes={ordinary_scratch} reserved_bytes={scratch_bytes} saved_bytes={}",
                      ordinary_scratch - scratch_bytes);
        }
        let elastic_scratch = far_policy.is_some() && cfg.t_max > 512;
        let mut extra = kvc.fixed_regions();
        let nk = extra.len();
        extra.push(("copy descriptors".into(), MIB));
        extra.push(("derived weights (scaled queries)".into(), 4 * MIB));
        if let Some(layout) = oracle_layout {
            extra.push((crate::oracle::CACHE_REGION.into(), layout.cache_bytes));
            extra.push((crate::oracle::TABLE_REGION.into(), layout.table_bytes));
        }
        let n_slots: u64 = cfg.expert_layers.iter().map(|&l| if l >= 20 { 256 } else { 128 }).sum::<u64>().max(1);
        let rc = RtConfig {
            snapshot: cfg.snapshot.clone(),
            arena_bytes: cfg.arena_bytes,
            slot_units: n_slots,
            extent_bytes: if joint { 2 * MIB } else { far_policy.as_ref().map_or_else(|| kvc.kv_unit(), |p| p.kv_unit()) },
            extents: 0,
            scratch_bytes: if elastic_scratch { 2 * MIB } else { scratch_bytes },
            staging_bufs: 8,
            staging_chunk: 64 * MIB,
            extra_fixed: extra.clone(),
            fp8_unembed,
            bf16_unembed: !target_fp8_unembed,
            proj_fmt,
        };
        let mut rt = Runtime::start(&rc)?;
        let scratch_kv = if elastic_scratch {
            let units = scratch_bytes.div_ceil(rt.elastic.kv_unit());
            let (ku, _) = rt.elastic.alloc_kv(units, 1, &mut NoEviction)?;
            Some(ku)
        } else { None };
        // task engine-start-time: buffered positional reads (page cache) with 8 readers into the pinned staging ring
        let opts = crate::loader::LoadOptions::start()?;
        rt.load_resident(opts)?;
        crate::util::start_mark("engine: resident weights");
        if let Some(formats) = projection_screen {
            projection_screen::apply(&rt, formats)?;
        }
        if !fp8_proj {
            if let Ok(f) = std::env::var("INKLING_PROJ_FAKEQ") { proj_fakeq(&rt, &f)?; }
        }
        for &l in &cfg.expert_layers {
            rt.load_expert_layer(l, opts)?;
        }
        crate::util::start_mark("engine: experts");
        let region = |rt: &Runtime, name: &str| rt.layout.region(name).offset;
        let kv_offs: Vec<u64> = extra[..nk].iter().map(|(n, _)| region(&rt, n)).collect();
        let desc_off = region(&rt, "copy descriptors");
        let (_, stage_host) = crate::kvtest::staging_layout(&kvc);
        let host = PinnedBuffer::alloc((stage_host + cfg.host_snap_bytes.max(MIB)) as usize).map_err(|e| e.to_string())?;
        crate::util::start_mark("engine: KV host pinned alloc");
        let mem = GpuMem::new(rt.arena.ptr, rt.layout.arena_bytes, host.as_ptr(), host.bytes as u64, desc_off, MIB, &rt.module)?;
        let pool = crate::kv::HostPool::new(stage_host, cfg.host_snap_bytes);
        let mut kv = KvManager::new(kvc, mem, rt.elastic.clone(), &kv_offs, pool)?;
        let far_global_kv = if let (Some(policy), Some(near)) = (far_policy, far_near) {
            if joint { kv.bind_far_policy(policy, 2 * MIB)?; } else { kv.enable_far_nvfp4_window(near)?; }
            Some(FarGlobalKv::load(policy, storage == StorageMode::ElasticFarNvfp4, n_slots)?)
        } else { None };
        crate::util::start_mark("engine: KV manager");
        let oracle = if let Some(layout) = oracle_layout {
            Some(crate::oracle::Oracle::new(layout,
                rt.arena.ptr + region(&rt, crate::oracle::CACHE_REGION),
                rt.arena.ptr + region(&rt, crate::oracle::TABLE_REGION))?)
        } else { None };

        // weights
        let tp = |n: &str| rt.tensor_ptr(&format!("model.llm.{n}"));
        let file = rt.file.clone();
        let mut lw = Vec::new();
        for l in 0..N_LAYERS {
            let a = |n: &str| tp(&format!("layers.{l}.attn.{n}"));
            let global = matches!(l, 5 | 11 | 17 | 23);
            let mut w = LayerW {
                wq: if proj_fmt[0] != 0 { 0 } else { a("wq_du.weight") },
                wr: if proj_fmt[1] != 0 { 0 } else { a("wr_du.weight") },
                gate: if proj_fmt[2] != 0 { 0 } else { a("gate_attn.weight") },
                sink: if proj_fmt[3] != 0 { 0 } else { a("attn_sink_proj.weight") },
                wk: if proj_fmt[4] != 0 { 0 } else { a("wk_dv.weight") },
                wv: if proj_fmt[5] != 0 { 0 } else { a("wv_dv.weight") },
                wo: if proj_fmt[6] != 0 { 0 } else { a("wo_ud.weight") },
                q_scale: a("q_l2_clip.scale"),
                r_scale: a("rel_l2_clip.scale"),
                rel_proj: a("rel_logits_proj.proj"),
                attn_sconv: tp(&format!("layers.{l}.attn_sconv.weight")),
                mlp_sconv: tp(&format!("layers.{l}.mlp_sconv.weight")),
                mlp_norm: tp(&format!("layers.{l}.mlp_norm.weight")),
                router: tp(&format!("layers.{l}.mlp.gate.weight")),
                router_bias: tp(&format!("layers.{l}.mlp.gate.bias")),
                p8: std::array::from_fn(|kind| if proj_fmt[kind] != 0 { rt.proj_fp8_ptr(l, kind) } else { (0, 0) }),
                mx: l >= 20,
                global,
                ..Default::default()
            };
            if global {
                w.k_conv = a("k_sconv.static_w");
                w.v_conv = a("v_sconv.static_w");
                w.k_proj = a("k_sconv.weight_proj");
                w.v_proj = a("v_sconv.weight_proj");
                w.attn_norm = [
                    tp(&format!("layers.{l}.q_input_norm.weight")),
                    tp(&format!("layers.{l}.k_input_norm.weight")),
                    tp(&format!("layers.{l}.v_input_norm.weight")),
                ];
            } else {
                w.k_conv = a("k_sconv.weight");
                w.v_conv = a("v_sconv.weight");
                let n = tp(&format!("layers.{l}.attn_norm.weight"));
                w.attn_norm = [n, n, n];
            }
            if l < 20 {
                w.amax13 = tp(&format!("layers.{l}.mlp.experts.w13_weight_amax"));
                w.amax2 = tp(&format!("layers.{l}.mlp.experts.w2_weight_amax"));
                for (dst, name) in [(&mut w.rcp13, "w13"), (&mut w.rcp2, "w2")] {
                    let t = rt.header.get(&format!("model.llm.layers.{l}.mlp.experts.{name}_weight_outer_scale_denominator"))?;
                    let den = read_f32(&file, t.offset, 1)[0];
                    *dst = 1.0f32 / (1536.0f32 * den);
                }
            }
            if (6..18).contains(&l) {
                for (s, name) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                    let c = |n: &str| tp(&format!("layers.{l}.controllers.{name}.{n}"));
                    w.ctrl[s] = [c("down_weight"), c("gain_weight"), c("forget_weight")];
                }
            }
            lw.push(w);
        }
        // derived: queries scaled by D^-1/2 (fp32), uploaded into their region
        let scale = (D as f64).powf(-0.5) as f32;
        let dbase = rt.arena.ptr + region(&rt, "derived weights (scaled queries)");
        let mut dw: Vec<u8> = Vec::new();
        let put = |v: &[f32], dw: &mut Vec<u8>| -> u64 {
            let off = dw.len() as u64;
            for x in v {
                dw.extend_from_slice(&(x * scale).to_le_bytes());
            }
            while dw.len() % 256 != 0 {
                dw.push(0);
            }
            dbase + off
        };
        let tens = |name: &str| -> Result<Vec<f32>, String> {
            let t = rt.header.get(&format!("model.llm.{name}"))?;
            Ok(read_f32(&file, t.offset, (t.bytes / 4) as usize))
        };
        let mut attn_q = vec![(0u64, 0usize); N_LAYERS];
        let mut mlp_q = vec![0u64; N_LAYERS];
        for i in 0..N_LAYERS {
            if i + 1 < N_LAYERS {
                let v = tens(&format!("attn_res.attn_queries.{i}"))?;
                attn_q[i + 1] = (put(&v, &mut dw), v.len() / D);
            }
            mlp_q[i] = put(&tens(&format!("attn_res.mlp_queries.{i}"))?, &mut dw);
        }
        let out_q = put(&tens("attn_res.output_query")?, &mut dw);
        let qq = tens("middle_cycle_cross_pass_queries")?;
        let kvq = tens("middle_cycle_cross_pass_kv_queries")?;
        let mut msg_q = vec![0u64; N_LAYERS];
        for (c, layer) in (6..18).enumerate() {
            let row = |v: &Vec<f32>, r: usize| v[r * D..(r + 1) * D].to_vec();
            let mut v = row(&qq, 2 * c);
            v.extend(row(&kvq, 2 * c));
            v.extend(row(&kvq, 2 * c + 1));
            v.extend(row(&qq, 2 * c + 1));
            msg_q[layer] = put(&v, &mut dw);
        }
        assert!(dw.len() as u64 <= 4 * MIB);
        cuda::memcpy_htod(dbase, &dw).map_err(|e| e.to_string())?;
        crate::util::start_mark("engine: layer pointers + derived weights");
        // embedding table in pinned host memory (task engine-start-time: read by 8 positional readers)
        let et = rt.header.get("model.llm.embed.weight")?.clone();
        let embed_host = PinnedBuffer::alloc(et.bytes as usize).map_err(|e| e.to_string())?;
        crate::util::start_mark("engine: embedding table pinned alloc");
        {
            let f = std::fs::File::open(&file).map_err(|e| e.to_string())?;
            let dst = unsafe { std::slice::from_raw_parts_mut(embed_host.as_ptr(), et.bytes as usize) };
            let per = dst.len().div_ceil(8);
            std::thread::scope(|sc| {
                let hs: Vec<_> = dst.chunks_mut(per).enumerate()
                    .map(|(i, c)| { let f = &f; sc.spawn(move || f.read_exact_at(c, et.offset + (i * per) as u64)) }).collect();
                hs.into_iter().try_for_each(|h| h.join().map_err(|_| "embedding reader panicked".to_string())?.map_err(|e| e.to_string()))
            })?;
        }
        let embed_stage = PinnedBuffer::alloc(t * D * 2).map_err(|e| e.to_string())?;
        crate::util::start_mark("engine: embedding table read");

        let attn_mod = crate::cuda::Module::load(crate::engine::ATTN_CUBIN).map_err(|e| e.to_string())?;
        let scanm_mod = crate::cuda::Module::load(crate::engine::SCANM_CUBIN).map_err(|e| e.to_string())?;
        if let Ok(v) = std::env::var("INKLING_SCANM") {
            MULTIROW_SCAN.store(v.parse().map_err(|_| "INKLING_SCANM: 0, 1 or 2")?, std::sync::atomic::Ordering::Relaxed);
        }
        let dec_mod = crate::cuda::Module::load(crate::engine::DECODE_CUBIN).map_err(|e| e.to_string())?;
        let dk = (|| -> Result<DecodeK, crate::cuda::CuError> {
            let g = |n: &str| dec_mod.function(n);
            Ok(DecodeK {
                rmsnorm: g("k_rmsnorm")?,
                attn_res: g("k_attn_res")?,
                attn_res_c8: g("k_attn_res_c8")?,
                post_attn: g("k_post_attn")?,
                post_attn_c8: g("k_post_attn_c8")?,
                post_attn_c8_pf: g("k_post_attn_c8_pf")?,
                post_moe: g("k_post_moe")?,
                post_moe_c8: g("k_post_moe_c8")?,
                combine_post_moe_c8: g(if small_pf() & 1 != 0 { "k_combine_post_moe_c8_pf" } else { "k_combine_post_moe_c8" })?,
                combine_post_moe_msg_c8: g(if small_pf() & 1 != 0 { "k_combine_post_moe_msg_c8_pf" } else { "k_combine_post_moe_msg_c8" })?,
                swq_nvfp4_fast: g("k_swiglu_quant_nvfp4_fast")?,
                route_quant_v2_nv: g("k_route_quant_v2_nvfp4")?,
                route_quant_v2_mx: g("k_route_quant_v2_mxfp8")?,
                route_fast_nv: g("k_route_fast_nvfp4")?,
                route_fast_pfh_nv: g("k_route_fast_pfh_nvfp4")?,
                route_fast_mx: g("k_route_fast_mxfp8")?,
                route_fast_pfh_mx: g("k_route_fast_pfh_mxfp8")?,
                route_fast_m_nv: g("k_route_fast_m_nvfp4")?,
                route_fast_m_mx: g("k_route_fast_m_mxfp8")?,
                route_fast_mpf_nv: g("k_route_fast_mpf_nvfp4")?,
                route_fast_mpf_mx: g("k_route_fast_mpf_mxfp8")?,
                pre_attn_fast: g("k_pre_attn_fast")?,
                pre_attn_fast_bias4: g("k_pre_attn_fast_bias4")?,
                quant_nvfp4: g("k_quant_nvfp4")?,
                quant_mxfp8: g("k_quant_mxfp8")?,
                group: g("k_group")?,
                group16: g("k_group16")?,
                nv_w13: g("k_expert_nvfp4_w13")?,
                nv_w2: g("k_expert_nvfp4_w2")?,
                mx_w13: g("k_expert_mxfp8_w13")?,
                mx_w2: g("k_expert_mxfp8_w2")?,
                nv_w13_s: g("k_expert_nvfp4_w13_s")?,
                nv_w2_s: g("k_expert_nvfp4_w2_s")?,
                mx_w13_s: g("k_expert_mxfp8_w13_s")?,
                mx_w2_s: g("k_expert_mxfp8_w2_s")?,
                group_wide: g("k_group_wide")?,
                nv_w13_w: g("k_expert_nvfp4_w13_wide")?,
                nv_w2_w: g("k_expert_nvfp4_w2_wide")?,
                mx_w13_w: g("k_expert_mxfp8_w13_wide")?,
                mx_w2_w: g("k_expert_mxfp8_w2_wide")?,
                swq_nvfp4: g("k_swiglu_quant_nvfp4")?,
                swq_mxfp8: g("k_swiglu_quant_mxfp8")?,
                router: g("k_router")?,
                route_quant_nv: g("k_route_quant_nvfp4")?,
                route_quant_mx: g("k_route_quant_mxfp8")?,
                blend_down: g("k_blend_down")?,
                blend_up: g("k_blend_up")?,
                blend_down_m: g("k_blend_down_m")?,
                blend_up_m: g("k_blend_up_m")?,
                ctrl_c8: g("k_ctrl_c8")?,
                ctrl_c8n: g("k_ctrl_c8n")?,
                ctrl_c8_maxc: {
                    let f = g("k_ctrl_c8n")?;
                    let n = cuda::max_active_clusters(f, Dim::new((8, 1, 1), 288, 0)).map(|n| n.max(1) as u32).unwrap_or(16);
                    if std::env::var_os("INKLING_CTRL_C8N_SHOW").is_some() { eprintln!("k_ctrl_c8n: {n} resident clusters"); }
                    n
                },
                argmax_wide: g("k_argmax_wide")?,
                sample_gumbel: g("k_sample_gumbel")?,
                pre_attn: g("k_pre_attn")?,
                pre_attn_bias: g("k_pre_attn_bias")?,
                pre_attn_bias4: g(if small_pf() & 4 != 0 { "k_pre_attn_bias4_pf" } else { "k_pre_attn_bias4" })?,
                pre_attn_bias4m: g("k_pre_attn_bias4m")?,
                rel_bias: g("k_rel_bias")?,
                local_q1: {
                    let f = g("k_local_attn_q1")?;
                    f.set_max_dynamic_smem(LA_SMEM)?;
                    f
                },
                local_q8: {
                    let f = g("k_local_attn_q8")?;
                    f.set_max_dynamic_smem(LA_SMEM)?;
                    f
                },
                local_groups: {
                    let f = g("k_local_attn_groups")?;
                    f.set_max_dynamic_smem(LA_SMEM)?;
                    f
                },
                route_quant_m_nv: g("k_route_quant_m_nvfp4")?,
                route_quant_m_mx: g("k_route_quant_m_mxfp8")?,
                local_q8c: {
                    let f = g("k_local_attn_q8c")?;
                    f.set_max_dynamic_smem(LA_SMEM)?;
                    f
                },
                local_w64: {
                    let f = g("k_local_attn_w64")?;
                    f.set_max_dynamic_smem(LA_SMEM)?;
                    f
                },
                local_w128: {
                    let f = g("k_local_attn_w128")?;
                    f.set_max_dynamic_smem(LA_SMEM)?;
                    f
                },
                local_fold_w: g("k_local_fold_w")?,
            })
        })()
        .ok();
        crate::util::start_mark("engine: attn/scanm/decode modules");
        let local_tiles = LocalAttentionTiles::load_for_decode(dk.is_some())?;
        crate::util::start_mark("engine: local attention tiles");
        let m = &rt.module;
        let f = |n: &str| m.function(n).map_err(|e| e.to_string());
        let k = Kernels {
            rmsnorm: f("e_rmsnorm")?,
            linear: f("e_linear")?,
            static_conv: f("e_static_conv")?,
            dynamic_conv: f("e_dynamic_conv")?,
            kv_post: f("e_kv_post")?,
            store_kv: f("e_store_kv")?,
            qr_post: f("e_qr_post")?,
            attention: f("e_attention")?,
            attn_gate: f("e_attn_gate")?,
            attn_res: f("e_attn_res")?,
            blend_mix: f("e_blend_mix")?,
            route: f("e_route")?,
            quant_nvfp4: f("e_quant_nvfp4")?,
            quant_mxfp8: f("e_quant_mxfp8")?,
            expert_gemm: f("e_expert_gemm")?,
            swiglu: f("e_swiglu")?,
            combine: f("e_combine")?,
            expert_hits: f("e_expert_hits")?,
            residual: f("e_residual")?,
            softcap: f("e_softcap")?,
            argmax: f("e_argmax")?,
            group_sorted: f("e_group_sorted")?,
            f_linear: f("f_linear")?,
            f_linear_tc1: f("f_linear_tc1")?,
            f_linear_tc8: f("f_linear_tc8")?,
            f_linear_seg1: f("f_linear_seg1")?,
            f_linear_seg8: f("f_linear_seg8")?,
            f_linear_wide: {
                let g = f("f_linear_wide")?;
                g.set_max_dynamic_smem(WIDE_SMEM as i32).map_err(|e| e.to_string())?;
                g
            },
            f_linear_seg_wide: {
                let g = f("f_linear_seg_wide")?;
                g.set_max_dynamic_smem(WIDE_SMEM as i32).map_err(|e| e.to_string())?;
                g
            },
            f_quant_bf16_fp8_row: f("f_quant_bf16_fp8_row")?,
            f_linear_fp8_tc1: f("f_linear_fp8_tc1")?,
            f_linear8_seg1: f("f_linear8_seg1")?,
            f_linear_m_seg1: f("f_linearM_seg1")?,
            f_dq_nv4x2_bf16: f("f_dq_nv4x2_bf16")?,
            f_linear4x2_seg1: f("f_linear4x2_seg1")?,
            f_linear4x2_seg_wide: {
                let g = f("f_linear4x2_seg_wide")?;
                g.set_max_dynamic_smem(WIDE_SMEM as i32).map_err(|e| e.to_string())?;
                g
            },
            k_l2_prefetch: f("k_l2_prefetch")?,
            k_l2pf_experts: f("k_l2pf_experts")?,
            f_linear8_seg_wide: {
                let g = f("f_linear8_seg_wide")?;
                g.set_max_dynamic_smem(WIDE_SMEM as i32).map_err(|e| e.to_string())?;
                g
            },
            f_expert_gemm: f("f_expert_gemm")?,
            f_attention: f("f_attention")?,
            a_bias: attn_mod.function("rel_bias").map_err(|e| e.to_string())?,
            a_scan1: attn_mod.function("attn_scanC_q1_c1024").map_err(|e| e.to_string())?,
            a_scan8: attn_mod.function("attn_scanC_q8_c1024").map_err(|e| e.to_string())?,
            a_scanm: {
                // configurations chosen in agent-doc/results/2026-11-26-multirow-scan-kernel (smallest nt that fits)
                let m = &scanm_mod;
                // INKLING_SCANM_F16QK=1: f16-accumulate QK above 8 rows (faster, gated on quality, off by default)
                let qk16 = std::env::var("INKLING_SCANM_F16QK").map_or(false, |v| v == "1");
                // task verify-row-cost: INKLING_SCANM_SET=name,name,... replaces the set (smallest nt that fits wins)
                const CFG: [(&str, usize, usize, usize, usize, usize, usize); 9] = [
                    ("scanm_n1", 1, 1, 4, 64, 3, 0), ("scanm_n2u", 2, 1, 4, 64, 2, 0), ("scanm_n3u", 3, 1, 4, 64, 2, 0),
                    ("scanm_n3s3", 3, 1, 4, 64, 3, 0), ("scanm_n4u", 4, 1, 4, 64, 2, 0), ("scanm_n5u", 5, 1, 4, 64, 2, 0),
                    ("scanm_n4", 4, 2, 2, 32, 2, 0), ("scanm_n6t3", 6, 2, 2, 32, 2, 0), ("scanm_n3t", 3, 1, 2, 32, 2, 0)];
                if let Ok(set) = std::env::var("INKLING_SCANM_SET") {
                    let mut v = Vec::new();
                    for name in set.split(',') {
                        let c = CFG.iter().find(|c| c.0 == name).ok_or(format!("INKLING_SCANM_SET: unknown {name}"))?;
                        v.push(ScanMK::load(m, c.0, c.1, c.2, c.3, c.4, c.5, c.6)?);
                    }
                    v.sort_by_key(|k| k.nt);
                    v
                } else {
                vec![
                    ScanMK::load(m, "scanm_n1", 1, 1, 4, 64, 3, 0)?,
                    ScanMK::load(m, "scanm_n2u", 2, 1, 4, 64, 2, 0)?,
                    ScanMK::load(m, "scanm_n3u", 3, 1, 4, 64, 2, 0)?,
                    if qk16 { ScanMK::load(m, "scanm_n4q", 4, 2, 2, 32, 2, 2)? } else { ScanMK::load(m, "scanm_n4", 4, 2, 2, 32, 2, 0)? },
                    if qk16 { ScanMK::load(m, "scanm_n6t3q", 6, 2, 2, 32, 2, 2)? } else { ScanMK::load(m, "scanm_n6t3", 6, 2, 2, 32, 2, 0)? },
                ]
                }
            },
            a_scanm_u: vec![ScanMK::load(&scanm_mod, "scanm_n4u", 4, 1, 4, 64, 2, 0)?, ScanMK::load(&scanm_mod, "scanm_n5u", 5, 1, 4, 64, 2, 0)?,
                ScanMK::load(&scanm_mod, "scanm_n6u", 6, 1, 4, 64, 2, 0)?],
            a_scanm_short: if std::env::var("INKLING_SCANM_SHORT").map_or(true, |v| v != "0") {
                vec![ScanMK::load(&scanm_mod, "scanm_n4u", 4, 1, 4, 64, 2, 0)?, ScanMK::load(&scanm_mod, "scanm_n5u", 5, 1, 4, 64, 2, 0)?]
            } else { Vec::new() },
            a_group: attn_mod.function("attn_combine_group").map_err(|e| e.to_string())?,
            a_combine: attn_mod.function("attn_combine").map_err(|e| e.to_string())?,
            a_prefill: {
                let f = attn_mod.function("attn_prefill_tiled").map_err(|e| e.to_string())?;
                f.set_max_dynamic_smem(PREFILL_SMEM).map_err(|e| e.to_string())?;
                f
            },
            a_local_prefill: {
                let f = attn_mod.function("attn_local_prefill").map_err(|e| e.to_string())?;
                f.set_max_dynamic_smem(PREFILL_SMEM + 4096).map_err(|e| e.to_string())?;
                f
            },
        };
        crate::util::start_mark("engine: kernel functions");
        // scratch
        let sbase = match &scratch_kv {
            Some(ku) => rt.arena.ptr + ku.offset,
            None => rt.arena.ptr + region(&rt, crate::engine::SCRATCH),
        };
        let (s, bound_phase_savings) = build_scratch(sbase, scratch_bytes, cfg.t_max as usize, cfg.capacity, &swa_stage_plan, &conv_stage_plan, lean_vram, reuse.as_ref());
        assert_eq!(bound_phase_savings, phase_savings);
        // task engine-start-time: the quantized projections / FP8 unembedding come from the workspace cache when it
        // holds this weight file's and these formats' bytes (spot-checked), else they are computed and stored
        let qcache = crate::quant_cache::QuantCache::for_runtime(&rt).unwrap_or_else(|e| { eprintln!("quant cache: off ({e})"); None });
        let mut cached = false;
        if let Some(c) = &qcache {
            match c.load(&rt, opts) {
                Ok(true) => match c.spot_check(&rt, &k.f_quant_bf16_fp8_row, sbase, scratch_bytes, opts)? {
                    Ok(()) => cached = true,
                    Err(e) => eprintln!("quant cache: {} is stale ({e}); recomputing", c.path.display()),
                },
                Ok(false) => {}
                Err(e) => eprintln!("quant cache: reading {} failed ({e}); recomputing", c.path.display()),
            }
            crate::util::start_mark(if cached { "engine: quantized weights from the cache" } else { "engine: quant cache miss" });
        }
        if !cached {
            if fp8_unembed {
                rt.load_unembed_fp8(sbase, scratch_bytes, &k.f_quant_bf16_fp8_row, opts)?;
                crate::util::start_mark("engine: fp8 unembedding");
            }
            if fp8_proj {
                let t0 = std::time::Instant::now();
                rt.load_proj_fp8(sbase, scratch_bytes, &k.f_quant_bf16_fp8_row, opts)?;
                if env_on("INKLING_FP8_PROJ_LOG") { eprintln!("fp8_proj: quantized 168 projections in {:.3} s", t0.elapsed().as_secs_f64()); }
                crate::util::start_mark("engine: low-bit projections");
            }
            if let Some(c) = &qcache {
                match c.store(&rt) {
                    Ok(()) => eprintln!("quant cache: wrote {} ({} MiB)", c.path.display(), c.total_bytes() >> 20),
                    Err(e) => eprintln!("quant cache: writing {} failed ({e})", c.path.display()),
                }
                crate::util::start_mark("engine: quant cache written");
            }
        }
        zero_scratch_counters(&s, cfg.t_max as usize)?;
        let host = host;
        let mut built = Engine {
            #[cfg(feature = "placement-bench")]
            route_traffic: route_traffic::RouteTraffic::configured()?,
            #[cfg(feature = "placement-bench")]
            document_hits: None,
            dspark_storage: None,
            oracle: RefCell::new(oracle),
            residency: RefCell::new(None),
            alias_preload: None,
            residency_mode: None,
            boundary_total: Cell::new(BoundaryStats::default()),
            residency_total: Cell::new(ResidencyCounters::default()),
            residency_last: Cell::new(PrepareStats::default()),
            forward_poisoned: false,
            last_forward_may_write_logits: false,
            image_loading: false,
            image_identity: None,
            image_quarantine: None,
            far_global_kv,
            far_quarantine: None,
            #[cfg(feature = "far-repair")]
            far_repair: RefCell::new(None),
            #[cfg(feature = "far-repair")]
            fused_auto: None,
            #[cfg(feature = "far-repair")]
            fused_far_rows_seen: 0,
            // Task long-prefill-speed: the fast far-key prefill attention is the default for Fast global attention
            // (far keys of > 8-row steps on block-scaled FP8/FP4 tensor cores; INKLING_FAST_PREFILL=0 restores the
            // tiled f16 kernel for all keys). Measured 2.7x faster to ~950k at 1.34x the decode floor (one-ulp
            // prefill noise: 1.51x), results/2026-11-30-long-prefill-speed.
            prefill_blend: if env_bool_default("INKLING_PREFILL_TC_BLEND", true) { Some(crate::prefill_far4::PrefillBlend::new()?) } else { None },
            prefill_far4: RefCell::new(if env_bool_default("INKLING_FAST_PREFILL", true) {
                let mut p = crate::prefill_far4::PrefillFar4::new()?;
                p.fp8_mid = true;
                Some(p)
            } else { None }),
            #[cfg(feature = "offload-drop")]
            drop_pass3: Cell::new(None),
            #[cfg(feature = "offload-drop")]
            drop_count: Cell::new(0),
            #[cfg(feature = "offload-drop")]
            prepare_ms: Cell::new(0.0),
            swa_dtype,
            swa_quality_only,
            kv,
            embed_norm: tp("embed_norm.weight"),
            final_norm: tp("norm.weight"),
            target_fp8_unembed,
            unembed: if target_fp8_unembed { 0 } else { tp("unembed.weight") },
            unembed_fp8: if fp8_unembed { Some((rt.region_ptr(UNEMBED_FP8), rt.region_ptr(UNEMBED_FP8_SCALE))) } else { None },
            rt,
            visits: visits(),
            k,
            lw,
            attn_q,
            mlp_q,
            msg_q,
            out_q,
            embed_host,
            embed_stage,
            s,
            scratch_kv,
            lean_vram,
            scratch_shrunk_at: None,
            swa_ring_cap,
            conv_ring_cap,
            t_max: cfg.t_max as usize,
            swa_stage_plan,
            conv_stage_plan,
            loaded: (0..N_LAYERS).map(|l| cfg.expert_layers.contains(&l)).collect(),
            modes: Modes::exact(),
            timer: std::cell::RefCell::new(None),
            local_tiles,
            _attn_mod: attn_mod,
            _scanm_mod: scanm_mod,
            _dec_mod: dec_mod,
            dk,
            use_graph: false,
            decode_family_rows: DEFAULT_DECODE_ROWS,
            #[cfg(feature = "dspark")]
            dspark_tail: None,
            graph_exec: std::cell::RefCell::new(Vec::new()),
            graph_stats: std::cell::Cell::new((0, 0)),
            graph_segs: std::cell::Cell::new(0),
            first_launch: std::cell::Cell::new(None),
            host_times: std::cell::Cell::new([0.0; 5]),
            l2pf_side: if l2pf_mode() >= 4 || l2pf_mode_m() >= 4 || l2pf_exp() > 0 || l2pf_swa() > 0 {
                Some((cuda::Stream::new().map_err(|e| e.to_string())?, cuda::Event::new(false).map_err(|e| e.to_string())?,
                      cuda::Event::new(false).map_err(|e| e.to_string())?))
            } else { None },
            l2pf_pending: std::cell::Cell::new(false),
            cfg,
            _host: host,
            exact_kv: None,
            #[cfg(feature = "joint-fp8")]
            joint: if joint && !joint_threshold { Some(joint_serving::Serving::load(false)?) } else { None },
            #[cfg(feature = "joint-fp8")]
            joint_threshold,
            #[cfg(feature = "joint-checkpoint")]
            joint_idle: None,
            #[cfg(feature = "joint-checkpoint")]
            joint_idle_generation: None,
            #[cfg(feature = "joint-checkpoint")]
            joint_idle_completions: 0,
            strict_fp8_kv: false,
            auto_alias: std::env::var("INKLING_AUTO_ALIAS").map_or(true, |v| v != "0"),
            auto_alias_engaged: None,
        };
        // task exact-kv-mode: opt-in exact-precision far KV (INKLING_EXACT_KV=1; far-window engines only)
        if heads.is_none() && built.far_global_kv.is_some() && std::env::var("INKLING_EXACT_KV").is_ok_and(|v| v == "1") {
            built.enable_exact_kv()?;
        }
        crate::util::start_mark("engine: built");
        Ok(built)
    }

    fn stream(&self) -> &Stream {
        &self.kv.mem.stream
    }

    /// Task engine-start-time (byte round-trip test of the start): the pinned host embedding table as loaded.
    pub fn embedding_table(&self) -> &[u8] {
        self.embed_host.as_slice()
    }

    /// Crate-private immutable weights, owned by this Engine (feature dspark). Consumers must keep
    /// the Engine alive until all queued reads finish.
    #[cfg(feature = "dspark")]
    pub(crate) fn dspark_readout_head(&self) -> (u64, &cuda::Stream) {
        (self.unembed, self.stream())
    }

    /// Arena-resident FP8 unembedding weight + per-row scales + kernel for DSpark readout (feature dspark).
    #[cfg(feature = "dspark")]
    pub(crate) fn dspark_readout_head_fp8(&self) -> Option<(u64, u64, Function)> {
        self.unembed_fp8.map(|(w8, sc)| (w8, sc, self.k.f_linear_fp8_tc1))
    }

    /// One checked native BF16 row from the shared pinned embedding table (feature dspark).
    #[cfg(feature = "dspark")]
    pub(crate) fn dspark_anchor_embedding(&self, id: u32) -> Result<&[u8], String> {
        self.ensure_idle()?;
        if id as usize >= VOCAB { return Err("DSpark anchor is outside the target vocabulary".into()); }
        let offset = (id as usize).checked_mul(D * 2).ok_or("DSpark embedding offset overflow")?;
        self.embed_host.as_slice().get(offset..offset + D * 2)
            .ok_or_else(|| "DSpark embedding row is outside the loaded table".into())
    }

    /// The immutable learned target embedding norm on device (feature dspark).
    #[cfg(feature = "dspark")]
    pub(crate) fn dspark_embed_norm(&self) -> Result<u64, String> {
        self.ensure_idle()?;
        if self.embed_norm == 0 { return Err("DSpark target embedding norm is not loaded".into()); }
        Ok(self.embed_norm)
    }

    /// Device address of the target logits rows of the last forward ([rows, VOCAB] f32, post-softcap).
    #[cfg(feature = "dspark")]
    pub(crate) fn dspark_logits_ptr(&self) -> u64 { self.s.logits }
    /// Task copy-chain-15 (examples/verify_rows --sampled): arm the fused device decision for the next forward at the
    /// current frontier, as `Session::verify_sampled_block_device` does (the tail runs only if that forward scores all rows).
    #[cfg(feature = "dspark")]
    pub fn arm_decision_tail(&mut self, tail: crate::dspark_verify::DecisionTail) { self.dspark_tail = Some(tail); }

    fn execution_graph_policy(&self, has_probe: bool) -> Result<bool, String> {
        self.check_image_modes()?;
        // Far NVFP4 changes only device-side extent formats (sealed before capture, outside the step);
        // the step is captured afresh every call, so graphs are allowed (INKLING_FAR_GRAPH=0: eager only).
        if self.far_global_kv.is_some() && (self.modes.global_attention != Arith::Fast || (self.use_graph && !env_on("INKLING_FAR_GRAPH"))
            || self.cfg.kv != Dtype::Fp8 || self.swa_dtype != Dtype::Fp8 || self.cfg.e != 4096
            || self.kv.cfg.e != self.cfg.e || self.cfg.capacity != self.kv.cfg.capacity) {
            return Err("far NVFP4 requires eager fast global attention and its original target FP8 geometry".into());
        }
        if self.swa_quality_only && self.kv.kinds[0].spec.global.as_ref().map(|g| g.dtype_new) != Some(self.cfg.kv) {
            return Err("SWA quality Engine global dtype changed after allocation".into());
        }
        if let Some(oracle) = self.oracle.borrow().as_ref() {
            let layout = oracle.layout();
            if self.use_graph || crate::session_image::mode_bits(self.modes) != 63 || self.dk.is_none() {
                return Err("BF16 oracle requires eager all-Fast arithmetic and production decode kernels on every call".into());
            }
            if self.cfg.kv != Dtype::Bf16 || self.swa_dtype != Dtype::Bf16 || self.cfg.e != layout.e || self.cfg.capacity != layout.capacity
                || self.cfg.t_max as usize != self.t_max || self.kv.cfg.capacity != layout.capacity
                || self.kv.cfg.e != layout.e || self.kv.kinds[0].spec.global.is_some()
                || self.visits.len() != 48 || self.visits.iter().zip(visits()).any(|(a,b)|
                    (a.index,a.layer,a.pass,a.global,a.stream) != (b.index,b.layer,b.pass,b.global,b.stream)) {
                return Err("BF16 oracle configuration/visit geometry changed".into());
            }
            if oracle.logical_len() != self.kv.n { return Err("BF16 oracle frontier differs from rings; direct KV mutation is unsupported".into()); }
        }
        let residency = self.residency.borrow();
        graph_policy(self.forward_poisoned, residency.as_ref().map(|m| (m.is_ready(), m.supports_graph_capture())), self.use_graph, has_probe)
    }

    pub(crate) fn check_session_state(&self) -> Result<(), String> {
        self.reject_swa_quality_state_api("Session/image state operations")?;
        self.reject_oracle_state_api("Session state operations")?;
        self.ensure_idle()?;
        self.execution_graph_policy(false)?;
        Ok(())
    }

    fn check_image_modes(&self) -> Result<(), String> {
        if self.image_identity.as_ref().is_some_and(|i| i.modes != crate::session_image::mode_bits(self.modes)) {
            return Err("INCOMPATIBLE_STATE: image Engine arithmetic modes changed".into());
        }
        Ok(())
    }

    fn ensure_idle(&self) -> Result<(), String> {
        if self.image_loading { return Err("Engine image import is loading; operation rejected".into()); }
        if self.forward_poisoned {
            return Err("Engine state is poisoned; rebuild Engine".into());
        }
        if self.kv.plan.is_some() || self.kv.far_seal_pending() {
            return Err("operation requires an idle Engine (append or far extent conversion pending)".into());
        }
        if let Some(oracle) = self.oracle.borrow().as_ref() {
            if oracle.pending() || oracle.logical_len() != self.kv.n {
                return Err("BF16 oracle pending/frontier mismatch; direct KV mutation is unsupported".into());
            }
        }
        Ok(())
    }

    fn reject_oracle_state_api(&self, operation: &str) -> Result<(), String> {
        if self.oracle.borrow().is_some() {
            return Err(format!("BF16 oracle does not support {operation}; use direct append-only Engine::forward"));
        }
        Ok(())
    }

    fn reject_swa_quality_state_api(&self, operation: &str) -> Result<(), String> {
        if self.swa_quality_only {
            return Err(format!("SWA quality Engine does not support {operation}; separate SWA dtype is not in persistence identity"));
        }
        Ok(())
    }

    pub fn oracle_stats(&self) -> Option<crate::oracle::OracleStats> {
        self.oracle.borrow().as_ref().map(|o| o.stats())
    }

    /// Physical payload in the live table, plus counters for completed conversions on this Engine.
    /// Source and destination coexistence and additional snapshot references count toward the peaks.
    pub fn far_kv_stats(&self) -> Option<FarKvStats> {
        let mut stats = self.far_global_kv.as_ref()?.stats;
        let kind = &self.kv.kinds[0];
        let global = kind.spec.global.as_ref()?;
        let e = self.kv.cfg.e;
        stats.far_rows = self.kv.far_rows();
        stats.near_rows = self.kv.near_rows();
        stats.nvfp4_bytes = self.kv.kinds[0].log.iter().filter(|h| h.ext.dtype.is_lossy()).map(|h| h.ext.total_bytes()).sum();
        stats.fp8_bytes = kind.log.iter().filter(|h| h.ext.dtype == ExtentFormat::Fp8).count() as u64 * global.extent_bytes(e, Dtype::Fp8);
        stats.seal_calls = self.kv.counters.sealed_extents;
        stats.seal_source_bytes = self.kv.counters.sealed_source_bytes;
        stats.seal_packed_bytes = self.kv.counters.sealed_destination_bytes;
        Some(stats)
    }

    fn record_far_peak(&mut self) {
        if let Some(far) = self.far_global_kv.as_mut() {
            let st = self.kv.elastic.stats();
            far.stats.peak_kv_used_bytes = far.stats.peak_kv_used_bytes.max(st.kv_used * st.kv_unit);
            far.stats.peak_kv_carved_bytes = far.stats.peak_kv_carved_bytes.max(st.kv_carved * st.kv_unit);
        }
    }

    /// Run only before begin_append, on committed storage with a future reader. No accepted
    /// token is lost/reported twice if packing fails. A snapshot may keep its old physical node.
    fn seal_far_history(&mut self, t: u64, caller: &mut dyn EvictionPolicy) -> Result<(), String> {
        self.seal_far_history_impl(t, caller, false)
    }
    /// `force` (elastic only): drain the eligible far pages now, as a pressure event would, even though the next
    /// append still fits. Task long-prefill-speed: prepare_adaptive_chunk seals before it shrinks the scratch.
    fn seal_far_history_impl(&mut self, t: u64, caller: &mut dyn EvictionPolicy, force: bool) -> Result<(), String> {
        let (elastic, reserve_slots) = { let far = self.far_global_kv.as_ref().unwrap(); (far.elastic, far.reserve_slots) };
        if self.exact_kv.as_ref().is_some_and(|x| !x.auto) {
            // task exact-kv-mode: never seal while cold experts can make room; seal only beyond that
            let requests = self.kv.far_append_requests(t);
            if self.strict_fp8_kv && self.residency.get_mut().is_none()
                && self.kv.n / self.kv.cfg.e != (self.kv.n + t) / self.kv.cfg.e {
                self.auto_alias_preload_gate();
            }
            // An append entirely inside the current extent needs neither space nor a placement forecast.
            if self.strict_fp8_kv && requests.is_empty() && !force { return Ok(()); }
            if self.auto_alias_fits(&requests) { return Ok(()); }
            if self.exact_kv_make_room(&requests)? { return Ok(()); }
            if self.strict_fp8_kv {
                return Err("exact FP8 KV does not fit even with all experts on the host".into());
            }
        }
        // task spec-full-context-alias: the automatic alias of the default format. The default seal runs unchanged; before
        // each allocation it makes (a seal destination of the fixed window, or of the elastic policy once engaged; the
        // next KV extent after the seal) the allocation is checked against every resident expert, and only if it does
        // not fit are the coldest experts aliased. Before that point nothing differs from the default but two host checks
        // at extent crossings.
        let auto = self.auto_alias_armed();
        // (checked at extent crossings only)
        if auto && self.exact_kv.is_none() && self.kv.n / self.kv.cfg.e != (self.kv.n + t) / self.kv.cfg.e {
            self.auto_alias_preload_gate();
        }
        if auto {
            let dst = self.far_global_kv.as_ref().unwrap().policy.packed_units();
            // exactly the default's decision whether this call seals (the elastic pressure rule below, or the fixed window)
            let seals = if elastic {
                let mut requests = self.kv.far_append_requests(t);
                if requests.is_empty() && !force { false } else {
                    if !force && self.kv.n + t < self.kv.cfg.capacity { requests.push((dst, 1)); }
                    (force || !self.kv.elastic.kv_requests_fit(&requests, reserve_slots)) && self.kv.next_elastic_far_seal_index().is_some()
                }
            } else { self.kv.next_far_seal_index().is_some() };
            if seals { self.auto_alias_room(&[(dst, 1)])?; }
        }
        self.seal_far_default(t, caller, force, elastic, reserve_slots)?;
        if auto {
            let requests = self.kv.far_append_requests(t);
            if !requests.is_empty() { self.auto_alias_room(&requests)?; }
        }
        Ok(())
    }
    fn seal_far_default(&mut self, t: u64, caller: &mut dyn EvictionPolicy, force: bool, elastic: bool, reserve_slots: u64) -> Result<(), String> {
        let mut requests = if elastic { self.kv.far_append_requests(t) } else { Vec::new() };
        if elastic && requests.is_empty() && !force { return Ok(()); }
        if elastic && !force {
            // The next append comes first in the forecast. Its raw page(s) plus one 36 MiB
            // destination must fit; that reserve prevents the first conversion itself from
            // consuming the last full-model expert space. It is not a permanent allocation.
            if self.kv.n + t < self.kv.cfg.capacity { requests.push((self.far_global_kv.as_ref().unwrap().policy.packed_units(), 1)); }
            self.far_global_kv.as_mut().unwrap().stats.pressure_checks += 1;
            if self.kv.elastic.kv_requests_fit(&requests, reserve_slots) { return Ok(()); }
            self.far_global_kv.as_mut().unwrap().stats.pressure_events += 1;
        }
        let mut batch_sealed = 0_u64;
        // Once pressure triggers, drain all eligible unshared pages oldest-first. Packing one
        // page per marginal deficit interleaves new raw tails with 36 MiB pages and strands
        // 28 MiB holes. A full batch preserves first-fit compactness without another copy or
        // a relocation transaction. The next no-pressure append stays raw as before.
        loop {
            let next = if elastic { self.kv.next_elastic_far_seal_index() } else { self.kv.next_far_seal_index() };
            let Some(index) = next else { break; };
            let started = std::time::Instant::now();
            let mut eviction = self.residency.borrow().as_ref().map(|m| m.eviction_policy());
            let policy = eviction.as_mut().map(|p| p as &mut dyn EvictionPolicy).unwrap_or(&mut *caller);
            let prepared = if elastic { self.kv.prepare_elastic_far_seal(index, policy) }
                else { self.kv.prepare_far_seal(index, policy) };
            let (seal, boundary) = match prepared {
                Ok(prepared) => prepared,
                Err(cause) => {
                    // Elastic can report a failure after trying to relocate owners. Never
                    // allow a live expert table to keep slots that now belong to another node.
                    if self.residency.get_mut().is_some() {
                        return Err(self.abort_append(cause));
                    }
                    let owners: std::collections::BTreeMap<_, _> = self.rt.elastic.resident()
                        .into_iter().map(|(slot, owner)| (owner, slot)).collect();
                    let intact = self.rt.slot_map.iter().flatten().enumerate().all(|(owner, entry)|
                        entry.is_none_or(|slot| owners.get(&(owner as u32)) == Some(&slot)));
                    if !intact {
                        self.poison_execution();
                        return Err(format!("{cause}; native expert ownership changed without backing; Engine poisoned"));
                    }
                    return Err(cause);
                }
            };
            self.record_far_peak();
            if let Err(e) = self.apply_residency_boundary(&[boundary]) {
                return Err(self.abort_far_seal(seal, e, true));
            }
            // Global-attention partials have no live data between forwards. The kernel writes
            // its rejection word here without introducing another allocation or changing layout.
            let status = self.s.a_part;
            let src = self.rt.arena.ptr + seal.src_offset();
            let dst = self.rt.arena.ptr + seal.dst_offset();
            let far_ref = self.far_global_kv.as_ref().unwrap();
            let pack = match seal.dst_format() {
                ExtentFormat::Fp8KNv4V => far_ref.pack_fp8k_nv4v,
                ExtentFormat::Fp8KS0 => far_ref.pack_fp8k_s0,
                _ => far_ref.pack,
            };
            let result = (|| {
                if (seal.rows(), seal.streams(), seal.src_row_bytes(), seal.dst_row_bytes()) != (4096,8,1024,576) {
                    return Err("far KV extent does not match the compiled pack geometry".into());
                }
                cuda::memset_d8_async(status, 0, 4, self.stream()).map_err(|e| e.to_string())?;
                launch!(pack, Dim::new((16384,1,1), 256, 0), self.stream(); src, dst, status)
                    .map_err(|e| e.to_string())?;
                self.stream().synchronize().map_err(|e| e.to_string())?;
                let mut flags = [0u8; 4];
                cuda::memcpy_dtoh(&mut flags, status).map_err(|e| e.to_string())?;
                if flags != [0;4] {
                    return Err(format!("far KV extent {index} contains nonfinite FP8; source retained"));
                }
                #[cfg(feature = "far-repair")]
                if let Some(repair) = self.far_repair.get_mut().as_mut() { repair.capture(index, src)?; }
                self.kv.publish_far_seal(&seal)
            })();
            if let Err(e) = result { return Err(self.abort_far_seal(seal, e, false)); }
            drop(seal);
            self.kv.elastic.release_free_kv();
            let counters = &mut self.far_global_kv.as_mut().unwrap().stats;
            counters.seal_wall_ms += started.elapsed().as_secs_f64() * 1000.;
            if elastic {
                if batch_sealed == 0 {
                    counters.pressure_batches += 1;
                    counters.first_pressure_frontier.get_or_insert(self.kv.n);
                }
                batch_sealed += 1;
                counters.largest_pressure_batch = counters.largest_pressure_batch.max(batch_sealed);
            }
        }
        if elastic && !self.kv.elastic.kv_requests_fit(&requests, reserve_slots) {
            self.far_global_kv.as_mut().unwrap().stats.pressure_unresolved += 1;
        }
        Ok(())
    }

    /// Feature `prefill-far4`: route the far part of T > 8 fast global visits through the 4-bit kernels.
    /// Task long-prefill-speed: the fast far-key prefill attention (far keys of T > 8 global visits on
    /// block-scaled FP8/FP4 tensor cores, near keys on the tiled kernel). Same as enable_prefill_far4 plus fp8_mid.
    pub fn set_fast_prefill(&mut self, on: bool) -> Result<(), String> {
        self.enable_prefill_far4(on)?;
        self.set_prefill_far4_fp8_mid(on);
        Ok(())
    }
    pub fn fast_prefill_on(&self) -> bool {
        self.prefill_far4.borrow().as_ref().is_some_and(|p| p.enabled)
    }
    pub fn fast_prefill_stats(&self) -> String {
        self.prefill_far4.borrow().as_ref().map(|p| format!("{:?}", p.stats)).unwrap_or_else(|| "off".into())
    }
    pub fn enable_prefill_far4(&mut self, on: bool) -> Result<(), String> {
        if on && self.prefill_far4.get_mut().is_none() {
            *self.prefill_far4.get_mut() = Some(crate::prefill_far4::PrefillFar4::new()?);
        }
        if let Some(p) = self.prefill_far4.get_mut().as_mut() { p.enabled = on; }
        Ok(())
    }
    /// Feature `prefill-far4`: also route FP8 extents beyond the bias window through the fp8 far kernel.
    pub fn set_prefill_far4_fp8_mid(&mut self, on: bool) {
        if let Some(p) = self.prefill_far4.get_mut().as_mut() { p.fp8_mid = on; }
    }
    /// Feature `prefill-far4`: global streams (bit s = stream s) whose FP8 middle uses exact-Q f16 QK (`far_attn_f8h`).
    pub fn set_prefill_far4_mid_exact_q(&mut self, mask: u8) {
        if let Some(p) = self.prefill_far4.get_mut().as_mut() { p.mid_exact_q = mask; }
    }
    /// Feature `prefill-far4`: global streams whose FP8 middle uses exact Q and f16 P (`far_attn_f8hh`).
    pub fn set_prefill_far4_mid_f16_p(&mut self, mask: u8) {
        if let Some(p) = self.prefill_far4.get_mut().as_mut() { p.mid_f16_p = mask; }
    }
    /// Feature `prefill-far4`: NVFP4 far keys with a one-term NVFP4 Q (`far_attn_q1`).
    pub fn set_prefill_far4_far_q1(&mut self, on: bool) {
        if let Some(p) = self.prefill_far4.get_mut().as_mut() { p.far_q1 = on; }
    }
    fn prefill_far_work_bytes(&self) -> u64 {
        ((self.cfg.capacity.div_ceil(1024)) + 1) * 8 * 24 * 130 * 4
    }

    fn prefill_far4_visit(&self, x: AttnExt, n0: u64, t: usize) -> Result<bool, String> {
        let mut guard = self.prefill_far4.borrow_mut();
        let Some(pf) = guard.as_mut() else { return Ok(false); };
        if self.oracle.borrow().is_some() { return Ok(false); }
        #[cfg(feature = "joint-fp8")]
        let direct = self.joint.as_ref().and_then(|j| j.direct_fn());
        #[cfg(not(feature = "joint-fp8"))]
        let direct = None;
        let log = &self.kv.kinds[0].log;
        let mut runs: Vec<(crate::kv::ExtentFormat, usize)> = Vec::new();
        for h in log.iter() {
            let mut format = h.ext.dtype;
            if format == ExtentFormat::JointFp8 {
                #[cfg(feature = "joint-fp8")]
                if self.joint.as_ref().is_some_and(|j| j.wide_active || j.direct_active) { format = ExtentFormat::Fp8; }
            }
            match runs.last_mut() { Some(r) if r.0 == format => r.1 += 1, _ => runs.push((format, 1)) }
        }
        let s = &self.s;
        // the decode partial buffer (s.a_part) is idle during a T > 8 visit
        let used = pf.visit(self.stream(), x, direct, &runs, n0, t, s.q, s.a_bias, s.gate, s.sink, s.a_pscr, s.core, s.lse, s.o,
                 s.a_part, self.prefill_far_work_bytes())?;
        if direct.is_some() && !used { return Err("stock-only prefill cannot read a packed resident table".into()); }
        Ok(used)
    }
    /// Feature `offload-drop`: cumulative RouteDma prepare host ms [GPU wait, host work, promotion copies].
    #[cfg(feature = "offload-drop")]
    pub fn residency_timing(&self) -> [f64; 3] {
        self.residency.borrow().as_ref().map(|m| m.timing).unwrap_or([0.0; 3])
    }
    /// Feature `prefill-far4` (task quality-1m-default): a fixed-window far-NVFP4 engine that has not
    /// sealed anything yet (an all-FP8 prefill under a window larger than the document) takes a new
    /// near window; `seal_far_now` then packs everything older, as after an FP8 image attach.
    #[cfg(feature = "prefill-far4")]
    pub fn retarget_far_window(&mut self, near_extents: u32) -> Result<(), String> {
        self.ensure_idle()?;
        let far = self.far_global_kv.as_mut().ok_or("not a far-NVFP4 engine")?;
        if far.elastic { return Err("the elastic far policy has no fixed window".into()); }
        far.policy = self.kv.retarget_far_window_unpacked(near_extents)?;
        Ok(())
    }
    /// Task exact-kv-mode: switch this far-window engine to exact-precision far KV (see ExactKv). Idle only.
    pub fn enable_exact_kv(&mut self) -> Result<(), String> {
        if self.exact_kv.as_ref().is_some_and(|x| x.auto) { return Err("the automatic alias is engaged; release it first".into()); }
        self.enable_exact_kv_with(false)
    }
    /// `auto`: the automatic alias of the default far format (spec-full-context-alias): same alias machinery (adaptive
    /// set unless INKLING_EXACT_KV_ADAPT=0), but the far policy keeps sealing as the default does.
    fn enable_exact_kv_with(&mut self, auto: bool) -> Result<(), String> {
        if self.far_global_kv.is_none() { return Err("exact KV needs a far-window engine".into()); }
        let order = match std::env::var("INKLING_EXACT_KV_RANK") {
            Ok(p) => exact_kv_rank(&std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?)?,
            Err(_) => exact_kv_rank(EXACT_RANK)?,
        };
        self.exact_kv = Some(ExactKv { order, cold: 0, events: 0, make_room_ms: 0.0, adapt: None, auto });
        // task spec-full-context-alias: the adaptive set is exact mode's default (measured +28 / +56 / +67 % plain / w3 /
        // w5 at ~966k, results/2026-11-30-exact-kv-adaptive-alias); INKLING_EXACT_KV_ADAPT=0 keeps the static English set
        if std::env::var("INKLING_EXACT_KV_ADAPT").map_or(true, |v| v != "0") {
            self.exact_kv_enable_adapt(env_f("INKLING_EXACT_KV_ADAPT_INTERVAL", 16.0) as u64, env_f("INKLING_EXACT_KV_ADAPT_DECAY", 0.5),
                env_f("INKLING_EXACT_KV_ADAPT_RATIO", 2.0), env_f("INKLING_EXACT_KV_ADAPT_MARGIN", 2.0),
                env_f("INKLING_EXACT_KV_ADAPT_MAX", 128.0) as usize)?;
        }
        Ok(())
    }
    /// Task spec-full-context-alias: arm (default) or disarm the automatic alias of the default far format. Disarming
    /// does not undo an engaged alias (see auto_alias_release). Idle only.
    pub fn set_auto_alias(&mut self, on: bool) { self.auto_alias = on; }
    pub fn auto_alias_on(&self) -> bool { self.auto_alias }
    /// Task spec-full-context-alias: Some once the automatic alias has engaged (until auto_alias_release).
    pub fn auto_alias_state(&self) -> Option<AutoAliasState> {
        let (engaged_at, engage_ms) = self.auto_alias_engaged?;
        let x = self.exact_kv.as_ref().filter(|x| x.auto || self.strict_fp8_kv)?;
        if x.cold == 0 || self.residency_mode != Some(ResidencyMode::AliasOnly) { return None; }
        Some(AutoAliasState { engaged_at, aliased: x.cold, events: x.events, make_room_ms: x.make_room_ms, engage_ms,
            adapt: x.adapt.as_ref().map(|a| a.stats).unwrap_or_default() })
    }
    /// The automatic alias may act: armed, a far-format engine, every expert layer loaded, and the experts either native
    /// (no residency manager) or under its own manager. Engines that manage experts otherwise (RouteDma caches, fused
    /// repair, exact mode, the oracle) are left alone.
    fn auto_alias_armed(&self) -> bool {
        if !self.auto_alias || self.far_global_kv.is_none() || self.oracle.borrow().is_some() { return false; }
        #[cfg(feature = "far-repair")]
        if self.fused_auto.is_some() { return false; }
        match self.exact_kv.as_ref() {
            Some(x) => x.auto,
            None => self.residency.borrow().is_none() && self.loaded.len() == N_LAYERS && self.loaded.iter().all(|x| *x),
        }
    }
    /// Task alias-preload-gate: (tokens until the automatic alias must engage, whether that is before the capacity),
    /// derived from bytes. The default far format costs `packed` bytes per token once sealed (12,800 B for FP8 K +
    /// NVFP4 V), and at any length it keeps the youngest `w` extents in FP8 (the near window + rollback rows + the open
    /// tail). Room = free arena bytes now (gap above the expert slots + carved, unused KV units) + what sealing the FP8
    /// extents that will age out frees + what the scratch shrink to 512 rows frees (Session appends do it near the end),
    /// minus one packed extent of reserve. The alias engages when the room is used up: in room / packed-bytes-per-token
    /// tokens. Slot fragmentation is ignored (it can make the alias engage earlier: then the backing is loaded at
    /// engagement as before).
    fn auto_alias_forecast(&self) -> Option<(u64, bool)> {
        let far = self.far_global_kv.as_ref()?;
        let policy = self.kv.far_policy()?;
        let e = self.kv.cfg.e;
        let unit = self.kv.elastic.kv_unit();
        let g = self.kv.kinds[0].spec.global.as_ref()?;
        let fp8_b = g.extent_bytes(e, Dtype::Fp8).div_ceil(unit) * unit;
        // Strict serving keeps each extent in FP8 throughout its lifetime.
        let growth_b = if self.strict_fp8_kv { fp8_b } else { far.policy.packed_units() * unit };
        let st = self.rt.elastic.stats();
        let top = st.highest_used_unit_end.unwrap_or(st.base);
        let free = st.boundary.saturating_sub(top) + st.kv_carved.saturating_sub(st.kv_used) * st.kv_unit;
        let w = policy.retain_rows().div_ceil(e) + 1;
        let log = &self.kv.kinds[0].log;
        let fp8_now = log.iter().filter(|h| h.ext.dtype == ExtentFormat::Fp8).count() as u64;
        let seal_gain = fp8_now.saturating_sub(w) * (fp8_b - growth_b);
        let shrink_gain = if self.scratch_kv.is_some() && self.t_max > 512 {
            let cur = scratch_bytes_for(self.t_max, self.cfg.capacity, &self.swa_stage_plan, &self.conv_stage_plan, self.lean_vram);
            let sw = TailStagePlan::new(512, self.swa_ring_cap, 40, &[KVW * self.swa_dtype.bytes() as usize, KVW * self.swa_dtype.bytes() as usize]);
            let cv = TailStagePlan::new(512, self.conv_ring_cap, 48, &[KVW * 2, KVW * 2, D * 2, D * 2]);
            let small = scratch_bytes_for(512, self.cfg.capacity, &sw, &cv, self.lean_vram);
            (cur.div_ceil(unit) * unit).saturating_sub(small.div_ceil(unit) * unit)
        } else { 0 };
        let room = (free + seal_gain + shrink_gain).saturating_sub(growth_b);
        let tokens = room * e / growth_b;
        let cap = self.kv.cfg.capacity.min(self.cfg.capacity);
        Some((tokens, self.kv.n + tokens < cap))
    }
    /// Task alias-preload-gate: start building the host backing in the background only when the alias will be needed
    /// before the capacity and the forecast engagement is at most INKLING_AUTO_ALIAS_PRELOAD_TOKENS away (default 65,536:
    /// ~6 s of load is ~25k tokens at the fastest append rate measured, ~4.2k tok/s bulk fill, so 2.5x of margin, and the
    /// pinned 14.6 GiB is held for at most ~65k tokens plus the forecast error; 0 = never preload, load at engagement). A
    /// started preload is dropped (its pinned memory freed) when the forecast moves past twice that distance or past the
    /// capacity (a rollback, a new chat).
    fn auto_alias_preload_gate(&mut self) {
        static T: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let t = *T.get_or_init(|| std::env::var("INKLING_AUTO_ALIAS_PRELOAD_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(65_536));
        let Some((tokens, needed)) = self.auto_alias_forecast() else { return };
        if std::env::var_os("INKLING_AUTO_ALIAS_TRACE").is_some() {
            eprintln!("auto alias: forecast at n={}: engage in {tokens} tokens, before capacity: {needed}", self.kv.n);
        }
        if self.alias_preload.is_some() {
            if !needed || tokens > 2 * t {
                eprintln!("auto alias: preload dropped at n={} (forecast {tokens} tokens, needed {needed})", self.kv.n);
                self.alias_preload = None;
            }
            return;
        }
        if t == 0 || !needed || tokens > t { return; }
        match crate::residency::Preload::start(&self.rt) {
            Ok(p) => { eprintln!("auto alias: preloading the expert host backing at n={} (forecast engagement in {tokens} tokens)", self.kv.n); self.alias_preload = Some(p); }
            Err(e) => eprintln!("auto alias: preload not started: {e}"),
        }
    }
    /// Pinned host bytes of the automatic alias now (the preload or the manager's backing): task alias-preload-gate.
    pub fn auto_alias_host_bytes(&self) -> u64 {
        let pre = self.alias_preload.as_ref().map_or(0, |p| p.bytes());
        let active = self.residency_mode == Some(ResidencyMode::AliasOnly)
            && self.exact_kv.as_ref().is_some_and(|x| x.auto || self.strict_fp8_kv);
        let man = if active { self.residency.borrow().as_ref().map_or(0, |m| m.pinned_bytes()) } else { 0 };
        pre + man
    }
    /// Would `requests` succeed as the default allocates them? Not engaged: exactly as alloc_kv with NoEviction would
    /// (relocation of native slots into lower holes allowed; the unit-count test alone is optimistic: it counts holes a
    /// 2-unit expert cannot use). Engaged: without moving any lease (a moved lease would drop the alias placement).
    fn auto_alias_fits(&self, requests: &[(u64, u64)]) -> bool {
        let cold = self.exact_kv.as_ref().map_or(0, |x| x.cold);
        if !self.kv.elastic.kv_requests_fit(requests, self.exact_kv_reserve(cold)) { return false; }
        if requests.is_empty() { return true; }
        match self.kv.elastic.kv_requests_sim(requests) {
            None => false,
            Some(moved) => !moved || self.residency_mode.is_none(),
        }
    }
    /// Make `requests` (KV unit runs) fit beside the resident experts: nothing if they fit, else alias (engaging the
    /// automatic alias the first time). If even every expert aliased does not make room, nothing more is done here and
    /// the allocation fails as it would without the alias.
    fn auto_alias_room(&mut self, requests: &[(u64, u64)]) -> Result<(), String> {
        if self.auto_alias_fits(requests) { return Ok(()); }
        let t0 = std::time::Instant::now();
        let engaging = self.exact_kv.is_none();
        if engaging {
            self.enable_exact_kv_with(true)?;
        }
        let ok = self.exact_kv_make_room(requests)?;
        if engaging {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            self.auto_alias_engaged = Some((self.kv.n, ms));
            eprintln!("auto alias: engaged at n={} ({} experts aliased, {:.0} ms){}", self.kv.n,
                self.exact_kv.as_ref().map_or(0, |x| x.cold), ms, if ok { "" } else { "; does not fit even with every expert aliased" });
        }
        Ok(())
    }
    /// Task spec-full-context-alias, tests only: engage the automatic alias now, making room for `extents` FP8 extents
    /// beyond the current KV (so experts get aliased although everything fits). Idle only.
    pub fn auto_alias_engage_for_test(&mut self, extents: u64) -> Result<(), String> {
        if !self.auto_alias_armed() { return Err("the automatic alias is not armed for this engine".into()); }
        self.ensure_idle()?;
        let units = {
            let g = self.kv.kinds[0].spec.global.as_ref().ok_or("no global KV")?;
            g.extent_bytes(self.kv.cfg.e, Dtype::Fp8).div_ceil(self.kv.elastic.kv_unit())
        };
        let req = vec![(units, 1); extents as usize];
        if self.auto_alias_fits(&req) {
            return Err(format!("{extents} more extents still fit beside every expert: nothing to alias"));
        }
        self.auto_alias_room(&req)
    }
    /// Task spec-full-context-alias: give the aliased experts back when everything fits again (e.g. after a new
    /// session or a large rollback): restore every expert to ordinary residency and detach the manager. Ok(false) if it
    /// is not engaged or the KV is still too large (nothing changes then). Idle only.
    pub fn auto_alias_release(&mut self) -> Result<bool, String> {
        // A caller may attach RouteDma before creating the empty Session for an image import.
        // Only AliasOnly is the serving policy's own settled placement.
        let serving_placement = self.strict_fp8_kv && matches!(self.residency_mode, Some(ResidencyMode::AliasOnly));
        if !serving_placement && !self.exact_kv.as_ref().is_some_and(|x| x.auto) {
            // task alias-preload-gate: a preload that never engaged is freed too (New chat, rollback)
            if self.alias_preload.take().is_some() { eprintln!("auto alias: preload dropped at release (n={})", self.kv.n); }
            return Ok(false);
        }
        self.ensure_idle()?;
        let _ = self.compact_kv()?;
        if !self.kv.elastic.kv_requests_fit(&[], self.exact_kv_reserve(0)) { return Ok(false); }
        self.detach_residency()?;
        if self.strict_fp8_kv {
            // A new chat returns experts to the GPU and keeps the all-FP8 policy armed for its next long turn.
            let ek = self.exact_kv.as_mut().unwrap();
            ek.cold = 0;
            ek.events = 0;
            ek.make_room_ms = 0.0;
            if let Some(a) = &ek.adapt {
                ek.order.sort_unstable_by_key(|&key| a.rank[key]);
            }
        } else {
            self.exact_kv = None;
        }
        self.auto_alias_engaged = None;
        self.alias_preload = None;
        Ok(true)
    }
    /// New chat also discards the previous turn when there is no alias to release, or a long base still needs one.
    pub fn reset_chat_placement(&mut self) -> Result<bool, String> {
        let released = self.auto_alias_release();
        if !matches!(released, Ok(true)) { self.clear_adapt_history(false)?; }
        released
    }
    /// Task exact-kv-adaptive-alias: turn on the adaptive alias set of an exact-mode engine (also mid-session; the
    /// current aliased set is the starting point). Parameters: see ExactAdapt.
    pub fn exact_kv_enable_adapt(&mut self, interval: u64, decay: f64, ratio: f64, margin: f64, max_swaps: usize) -> Result<(), String> {
        let ek = self.exact_kv.as_mut().ok_or("exact KV is not enabled")?;
        let hits = cuda::DeviceBuffer::alloc(N_LAYERS * N_EXPERTS * 4).map_err(|e| e.to_string())?;
        cuda::memset_d8(hits.ptr, 0, hits.bytes).map_err(|e| e.to_string())?;
        let mut rank = vec![0; N_LAYERS * N_EXPERTS];
        for (i, &k) in ek.order.iter().enumerate() { rank[k] = i; }
        let balance_batch = std::env::var("INKLING_EXACT_KV_BALANCE_BATCH").as_deref() == Ok("1");
        let turn = TurnPlacement::new(env_bool_default("INKLING_EXACT_KV_TURN", self.strict_fp8_kv));
        let draft_swaps = env_bool_default("INKLING_EXACT_KV_DRAFT_SWAP", true);
        ek.adapt = Some(ExactAdapt { hits, balance_batch, turn, draft_swaps, ema: vec![0.0; N_LAYERS * N_EXPERTS], rank, forwards: 0, interval, decay, ratio, margin,
            max_swaps, stats: ExactAdaptStats::default() });
        // graphs captured without the counter launch must be re-captured with it
        self.drain_and_destroy_graphs()?;
        Ok(())
    }
    /// Slot units the resident (not aliased) experts need when the `k` coldest are aliased: the reserve that a KV
    /// request must leave below the boundary in exact mode (the far policy's own reserve is "every expert").
    fn exact_kv_reserve(&self, k: usize) -> u64 {
        let units = |key: usize| if key / N_EXPERTS >= 20 { 2u64 } else { 1u64 };
        let total: u64 = (0..N_LAYERS * N_EXPERTS).map(units).sum();
        let cold: u64 = self.exact_kv.as_ref().map_or(0, |x| x.order[..k].iter().map(|&key| units(key)).sum());
        total - cold
    }
    /// Task exact-kv-adaptive-alias: headroom in FP8 extents (INKLING_EXACT_KV_HEADROOM; default 2 with the adaptive
    /// set, whose make-room events are cheap; else 16).
    fn exact_kv_headroom_now(&self) -> u64 {
        let adapt = self.exact_kv.as_ref().is_some_and(|x| x.adapt.is_some());
        std::env::var("INKLING_EXACT_KV_HEADROOM").ok().and_then(|v| v.parse().ok())
            .unwrap_or(if adapt { 2 } else { EXACT_HEADROOM_EXTENTS })
    }
    pub fn exact_kv_adapt_stats(&self) -> Option<ExactAdaptStats> { self.exact_kv.as_ref()?.adapt.as_ref().map(|a| a.stats) }
    fn clear_adapt_history(&mut self, keep_open_prompt: bool) -> Result<(), String> {
        if let Some(a) = self.exact_kv.as_mut().and_then(|ek| ek.adapt.as_mut()) {
            cuda::memset_d8(a.hits.ptr, 0, a.hits.bytes).map_err(|e| e.to_string())?;
            a.ema.fill(0.0);
            a.forwards = 0;
            a.turn.clear_history(keep_open_prompt);
            a.stats = ExactAdaptStats::default();
        }
        Ok(())
    }
    /// Only a live AliasOnly placement can act on the router counts.
    fn exact_hits_ptr(&self) -> Option<u64> {
        let a = self.exact_kv.as_ref()?.adapt.as_ref()?;
        self.residency.borrow().as_ref()?.supports_graph_capture().then_some(a.hits.ptr)
    }
    /// Task exact-kv-adaptive-alias: between forwards, every `interval` forwards, update the scores and swap.
    /// `force` runs the check now (tests).
    pub fn exact_kv_adapt_check(&mut self, force: bool) -> Result<usize, String> {
        if self.exact_hits_ptr().is_none() { return Ok(0); }
        let a = self.exact_kv.as_mut().unwrap().adapt.as_mut().unwrap();
        a.forwards += 1;
        if !force && !a.turn.due(a.forwards, a.interval) { return Ok(0); }
        self.update_adapt_placement(false).map(|(count, _)| count)
    }

    /// The caller owns the idle target. A deferred copy must be finished by the enclosing draft operation.
    fn update_adapt_placement(&mut self, deferred: bool) -> Result<(usize, u64), String> {
        let t0 = std::time::Instant::now();
        self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let a = self.exact_kv.as_mut().unwrap().adapt.as_mut().unwrap();
        let mut raw = vec![0u8; a.hits.bytes];
        cuda::memcpy_dtoh(&mut raw, a.hits.ptr).map_err(|e| e.to_string())?;
        cuda::memset_d8(a.hits.ptr, 0, a.hits.bytes).map_err(|e| e.to_string())?;
        let counts = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as f64);
        let mut decay = a.decay;
        if (a.balance_batch || a.turn.in_reply()) && decay > 0.0 && decay < 1.0 {
            // Prefill can contribute hundreds of rows per forward; a speculative round has only a few.
            // Cap historical mass at the steady-state weight of an interval of the current size.
            let current: f64 = counts.clone().sum();
            let previous: f64 = a.ema.iter().sum();
            if current > 0.0 && previous > 0.0 {
                decay = decay.min((decay / (1.0 - decay)) * current / previous);
            }
        }
        for (score, hits) in a.ema.iter_mut().zip(counts) { *score = *score * decay + hits; }
        a.stats.checks += 1;
        a.turn.checked();
        let (ema, rank, ratio, margin, maxs) = (a.ema.clone(), a.rank.clone(), a.ratio, a.margin, a.max_swaps);
        let m = self.residency.get_mut().as_ref().unwrap();
        let resident: Vec<bool> = (0..N_LAYERS * N_EXPERTS).map(|k| m.is_resident(k)).collect();
        let spare = m.spare_leases();
        let (mut promote, mut demote) = (Vec::new(), Vec::new());
        for mx in [false, true] {
            let class = |k: usize| (k / N_EXPERTS >= 20) == mx;
            // hottest aliased first (ties: statically warmer first), coldest resident first (ties: statically colder)
            let mut cold: Vec<usize> = (0..N_LAYERS * N_EXPERTS).filter(|&k| class(k) && !resident[k] && ema[k] > 0.0).collect();
            cold.sort_by(|&x, &y| ema[y].total_cmp(&ema[x]).then(rank[y].cmp(&rank[x])));
            let mut res: Vec<usize> = (0..N_LAYERS * N_EXPERTS).filter(|&k| class(k) && resident[k]).collect();
            res.sort_by(|&x, &y| ema[x].total_cmp(&ema[y]).then(rank[x].cmp(&rank[y])));
            let mut free = if mx { spare / 2 } else { spare };
            let (mut i, mut j) = (0, 0);
            while i < cold.len() && promote.len() < maxs {
                let c = cold[i];
                if free > 0 { promote.push(c); demote.push(None); free -= 1; i += 1; continue; }
                if j >= res.len() || ema[c] < ratio * ema[res[j]] + margin { break; }
                promote.push(c); demote.push(Some(res[j])); i += 1; j += 1;
            }
        }
        if promote.is_empty() { return Ok((0, 0)); }
        let manager = self.residency.get_mut().as_mut().unwrap();
        let transfer = if deferred {
            manager.begin_alias_swap(&self.rt, &promote, &demote)
        } else {
            manager.alias_swap(&self.rt, &promote, &demote)
        };
        if !deferred || transfer.is_err() {
            self.record_adapt_placement(transfer.as_ref().copied().unwrap_or_default());
        }
        self.exact_kv.as_mut().unwrap().adapt.as_mut().unwrap().stats.swap_ms += t0.elapsed().as_secs_f64() * 1e3;
        transfer
    }

    /// Account for the manager's published table after success, a rollback, or recovery to exact host aliases.
    fn record_adapt_placement(&mut self, (count, bytes): (usize, u64)) {
        let manager = self.residency.get_mut().as_ref().unwrap();
        if !manager.supports_graph_capture() {
            self.poison_execution();
            return;
        }
        let ek = self.exact_kv.as_mut().unwrap();
        let (mut aliased, resident): (Vec<_>, Vec<_>) = ek.order.iter().copied().partition(|&key| !manager.is_resident(key));
        ek.cold = aliased.len();
        aliased.extend(resident);
        ek.order = aliased;
        let a = ek.adapt.as_mut().unwrap();
        a.stats.swaps += count as u64;
        a.stats.swap_bytes += bytes;
    }
    pub fn exact_kv_state(&self) -> Option<(usize, u64, f64)> { self.exact_kv.as_ref().map(|x| (x.cold, x.events, x.make_room_ms)) }

    /// Task exact-kv-mode: make room for `requests` (KV unit runs, as far_append_requests) plus the headroom by
    /// aliasing the fewest coldest experts. Attaches the residency manager (AliasOnly) the first time. Idle only.
    /// Ok(false): even with every expert aliased the requests do not fit (the caller seals instead).
    fn exact_kv_make_room(&mut self, requests: &[(u64, u64)]) -> Result<bool, String> {
        let t0 = std::time::Instant::now();
        let fp8_units = {
            let g = self.kv.kinds[0].spec.global.as_ref().ok_or("no global KV")?;
            g.extent_bytes(self.kv.cfg.e, Dtype::Fp8).div_ceil(self.kv.elastic.kv_unit())
        };
        let mut want = requests.to_vec();
        let room = (self.kv.cfg.capacity.saturating_sub(self.kv.n)).div_ceil(self.kv.cfg.e).min(self.exact_kv_headroom_now());
        want.extend(std::iter::repeat((fp8_units, 1)).take(room as usize));
        let Some(limit) = self.kv.elastic.kv_requests_boundary_unit(&want) else { return Ok(false) };
        if self.residency.get_mut().is_none() {
            let ta = std::time::Instant::now();
            let cfg = ResidencyConfig { resident_bytes: 0, max_rows: self.t_max.max(512), mode: ResidencyMode::AliasOnly,
                verify_initial_payload: false, poison_released_slots: false, poison_promotions: false };
            // task spec-full-context-alias: a backing preloaded in the background (waits for it if still running)
            let pre = match self.alias_preload.take().map(|p| p.finish()) {
                Some(Ok(b)) => { if std::env::var_os("INKLING_RESIDENCY_TIMING").is_some() {
                    eprintln!("exact KV: preloaded backing (pinned alloc {:.0} ms, read {:.0} ms, waited {:.0} ms)", b.alloc_ms, b.read_ms, ta.elapsed().as_secs_f64() * 1e3); }
                    Some(b) }
                Some(Err(e)) => { eprintln!("auto alias: preload failed ({e}); loading now"); None }
                None => None,
            };
            self.attach_residency_with(cfg, pre)?;
            if std::env::var_os("INKLING_RESIDENCY_TIMING").is_some() { eprintln!("exact KV: residency attach {:.0} ms", ta.elapsed().as_secs_f64() * 1e3); }
        }
        // task exact-kv-adaptive-alias: with a populated static placement, the cheap event: alias the least-scored
        // resident experts and move only the residents that sit above the new boundary (device-to-device)
        if self.exact_kv.as_ref().unwrap().adapt.is_some() && std::env::var("INKLING_EXACT_KV_CHEAP").map_or(true, |v| v != "0")
            && self.exact_kv.as_ref().unwrap().cold > 0
            && self.residency.get_mut().as_ref().is_some_and(|m| m.supports_graph_capture()) {
            if let Some(ok) = self.exact_kv_make_room_cheap(limit, t0)? { return Ok(ok); }
        }
        let ek = self.exact_kv.as_ref().unwrap();
        let k = self.residency.get_mut().as_ref().unwrap().static_cold_prefix(&self.rt, limit, &ek.order, ek.cold)?;
        let mut mask = [false; N_LAYERS * N_EXPERTS];
        for &key in &ek.order[..k] { mask[key] = true; }
        let (resident, _) = self.apply_static_cold_offload(&mask)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let ek = self.exact_kv.as_mut().unwrap();
        ek.cold = k;
        ek.events += 1;
        ek.make_room_ms += ms;
        if self.strict_fp8_kv && k > 0 && self.auto_alias_engaged.is_none() {
            self.auto_alias_engaged = Some((self.kv.n, ms));
        }
        if std::env::var_os("INKLING_RESIDENCY_TIMING").is_some() {
            let bytes = self.residency.get_mut().as_ref().unwrap().resident_payload_bytes();
            eprintln!("exact KV: static placement n={} cold={k} resident={resident} payload_bytes={bytes} elapsed_ms={ms:.1}", self.kv.n);
        }
        Ok(true)
    }

    /// Task exact-kv-adaptive-alias: the cheap make-room event. Some(true) done, Some(false) does not fit even with
    /// every expert aliased (caller seals), None: the cheap path could not place the residents (caller uses the full one).
    fn exact_kv_make_room_cheap(&mut self, limit: u64, t0: std::time::Instant) -> Result<Option<bool>, String> {
        {
            // alias next: the least-scored resident experts (ties: static rank)
            let ek = self.exact_kv.as_mut().unwrap();
            let a = ek.adapt.as_ref().unwrap();
            let (ema, rank) = (a.ema.clone(), a.rank.clone());
            let c = ek.cold;
            ek.order[c..].sort_by(|&x, &y| ema[x].total_cmp(&ema[y]).then(rank[x].cmp(&rank[y])));
        }
        let ek = self.exact_kv.as_ref().unwrap();
        let k = self.residency.get_mut().as_ref().unwrap().static_cold_prefix(&self.rt, limit, &ek.order, ek.cold)?;
        let order = &ek.order;
        let mut mask = [false; N_LAYERS * N_EXPERTS];
        for &x in &order[..k] { mask[x] = true; }
        self.ensure_idle()?;
        let r = self.residency.get_mut().as_mut().unwrap().shrink_static(&self.rt, &mask, limit as u32);
        match r {
            Ok((moved, _freed)) => {
                let ek = self.exact_kv.as_mut().unwrap();
                ek.cold = k;
                ek.events += 1;
                ek.make_room_ms += t0.elapsed().as_secs_f64() * 1e3;
                let st = &mut ek.adapt.as_mut().unwrap().stats;
                st.cheap_events += 1;
                st.cheap_moved += moved as u64;
                Ok(Some(true))
            }
            Err(e) => {
                eprintln!("exact KV: cheap make-room fell back to the full re-copy: {e}");
                if let Some(a) = self.exact_kv.as_mut().unwrap().adapt.as_mut() { a.stats.full_events += 1; }
                Ok(None)
            }
        }
    }

    /// Task exact-kv-mode: after attaching an FP8 session image (RouteDma residency), settle into exact mode:
    /// compact the KV and alias the fewest cold experts that leave the headroom. Replaces seal + detach.
    pub fn settle_exact_kv(&mut self) -> Result<(), String> {
        if self.exact_kv.is_none() { return Err("exact KV is not enabled".into()); }
        self.ensure_idle()?;
        let _ = self.compact_kv()?;
        if !self.exact_kv_make_room(&[])? { return Err("exact KV: the session does not fit even with every expert aliased".into()); }
        Ok(())
    }

    /// Finish a production image import after the temporary RouteDma placement. Release the pinned
    /// host backing whenever all experts fit. On a long import apply the same KV format as a fresh chat.
    pub fn settle_serving_image(&mut self) -> Result<(), String> {
        self.ensure_idle()?;
        let _ = self.compact_kv()?;
        if self.kv.elastic.kv_requests_fit(&[], self.exact_kv_reserve(0)) {
            return self.detach_residency();
        }
        if self.strict_fp8_kv {
            if !self.exact_kv_make_room(&[])? {
                return Err("exact FP8 image does not fit even with all experts on the host".into());
            }
            return Ok(());
        }
        self.seal_far_history_impl(0, &mut NoEviction, true)?;
        let _ = self.compact_kv()?;
        if !self.auto_alias || self.kv.elastic.kv_requests_fit(&[], self.exact_kv_reserve(0)) {
            return self.detach_residency();
        }
        self.auto_alias_room(&[])?;
        if !self.auto_alias_fits(&[]) {
            return Err("speed-mode image does not fit even with all experts on the host".into());
        }
        Ok(())
    }

    /// Feature `prefill-far4`: run the far-NVFP4 seal now (as the next forward would).
    #[cfg(all(feature = "prefill-far4", not(feature = "far-repair")))]
    pub fn seal_far_now(&mut self) -> Result<(), String> {
        if self.far_global_kv.is_none() { return Err("not a far-NVFP4 engine".into()); }
        self.ensure_idle()?;
        self.seal_far_history(0, &mut NoEviction)?;
        self.rt.ctx.synchronize().map_err(|e| e.to_string())
    }

    /// Pack the global KV extents into the topmost free KV units and move the elastic boundary back
    /// over what that frees (task quality-1m-default). Needed after an image attach + far seal, where
    /// each 36 MiB packed extent lands below the 64 MiB FP8 sources and the freed sources leave holes
    /// that `release_free_kv` cannot return. Returns (extents moved, bytes copied, KV units released).
    pub fn compact_kv(&mut self) -> Result<(u64, u64, u64), String> {
        self.ensure_idle()?;
        self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let (moved, bytes) = self.kv.compact_extents()?;
        self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let released = self.kv.elastic.release_free_kv();
        Ok((moved, bytes, released))
    }

    /// Feature `far-repair` (task fused-repair-default): make the fused hot-region repair this Engine's decode
    /// path (D-2026-11-26-1m-default-fused-hot-repair). Call before the first seal (before attach_image or the
    /// prefill). From then on forward(): after every batch seal compacts the KV carve; at the first seal
    /// detaches expert residency (all experts resident; a detach that does not fit keeps the cache attached and
    /// the repair off), carves the hot region inside the arena and turns the fused scans on; before every
    /// later forward it runs the hot-region bookkeeping of the previous one and its asynchronous promotion.
    #[cfg(feature = "far-repair")]
    pub fn enable_fused_repair(&mut self, cfg: crate::far_repair::FusedRepairConfig) -> Result<(), String> {
        if self.far_repair.get_mut().is_none() { self.enable_far_repair_capture()?; }
        self.fused_auto = Some(cfg);
        self.fused_far_rows_seen = 0;
        Ok(())
    }

    /// Feature `far-repair`: state of the automatic repair (None until the first seal prepared it).
    #[cfg(feature = "far-repair")]
    pub fn fused_repair_status(&self) -> Option<String> {
        let g = self.far_repair.borrow();
        let fr = g.as_ref()?;
        let h = fr.hot.as_ref()?;
        Some(format!("hot cap={} rows={} table_bytes={} side_bytes={} step={} fused_on={} promoted_total={} steps_total={} last={:?}",
            h.cap, h.rows, h.table_bytes, h.side_bytes, h.step, fr.fused.as_ref().is_some_and(|f| f.on), h.promoted_total, h.steps_total, h.last))
    }

    #[cfg(feature = "far-repair")]
    fn fused_repair_maintain(&mut self, t: u64) -> Result<(), String> {
        let cfg = self.fused_auto.clone().unwrap();
        // 1. bookkeeping + promotion of the previous forward (needs its kernels finished)
        let active = self.far_repair.get_mut().as_ref().is_some_and(|f| f.fused_active());
        if active && self.fused_far_rows_seen > 0 {
            self.stream().synchronize().map_err(|e| e.to_string())?;
            self.far_repair.get_mut().as_mut().unwrap().hot_after_step()?;
        }
        // 2. the KV must always be able to grow: if this append (plus a pack destination) no longer fits
        //    beside every expert, give the hot region back and turn the repair off
        if active {
            let mut req = self.kv.far_append_requests(t);
            req.push((9, 1));
            let used = self.kv.elastic.stats().units_used;
            if !self.kv.elastic.kv_requests_fit(&req, used) {
                self.ensure_idle()?;
                self.stream().synchronize().map_err(|e| e.to_string())?;
                let fr = self.far_repair.get_mut().as_mut().unwrap();
                fr.drop_hot()?;
                self.kv.elastic.release_free_kv();
                eprintln!("fused repair off at n={}: the KV needs the hot region's units to grow", self.kv.n);
                self.fused_auto = None;
                return Ok(());
            }
        }
        // 3. after a seal batch: compact; at the first one, set up the hot region
        let far = self.kv.far_rows();
        if far == self.fused_far_rows_seen { return Ok(()); }
        let (moved, _, released) = self.compact_kv()?;
        if std::env::var_os("Q1M_COMPACT_LOG").is_some() {
            let st = self.kv.elastic.stats();
            eprintln!("fused repair: compact at n={} far_rows={far}: moved={moved} released={released} kv_carved={} kv_used={} slot_capacity={} slot_used={}",
                self.kv.n, st.kv_carved, st.kv_used, st.units_capacity, st.units_used);
        }
        let first = self.fused_far_rows_seen == 0;
        self.fused_far_rows_seen = far;
        if !first { return Ok(()); }
        if self.residency.get_mut().is_some() {
            if let Err(e) = self.set_residency_budget(cfg.all_experts_bytes).and_then(|_| self.detach_residency()) {
                eprintln!("fused repair off: experts do not all fit ({e})");
                self.fused_auto = None;
                return Ok(());
            }
        }
        let e = self.cfg.e as usize;
        let rows = (self.cfg.capacity as usize).div_ceil(e) * e;
        let far_cap = rows.saturating_sub(self.far_global_kv.as_ref().map(|f| f.policy.retain_rows() as usize).unwrap_or(0));
        // the hot region may only take what is left after the KV grows to capacity beside every expert:
        // reserve the packed growth (9,216 B per token) plus two FP8 extents of window turnover
        let es = self.kv.elastic.stats();
        let free = (es.units_capacity.saturating_sub(es.units_used)) * es.unit;
        // (measured: 2 x 64 MiB of turnover was 2 units short at 1,009,265 tokens; seals and 4 MiB KV vs 4.27 MiB
        // slot units fragment the boundary, so keep 5 % and six FP8 extents on top)
        let reserve = self.cfg.capacity.saturating_sub(self.kv.n) * 9216 / 100 * 105 + 6 * 64 * crate::arena::MIB;
        let per_slot = (crate::far_repair::PLANES * (crate::far_repair::HOT_ROW + 8)) as u64;
        let index = crate::far_repair::FarRepair::hot_table_bytes(0, rows);
        let fit = (free.saturating_sub(reserve).saturating_sub(index) / per_slot) as usize;
        let cap = ((cfg.hot_frac * far_cap as f64).ceil() as usize).min(fit);
        if cap < 4096 {
            eprintln!("fused repair off: {} MiB free beside the experts, {} MiB reserved for KV growth: no hot region", free >> 20, reserve >> 20);
            self.fused_auto = None;
            return Ok(());
        }
        let bytes = crate::far_repair::FarRepair::hot_table_bytes(cap, rows);
        eprintln!("fused repair: hot region {cap} rows per plane ({:.1} % of {far_cap}), {} MiB; {} MiB free, {} MiB reserved",
            100.0 * cap as f64 / far_cap as f64, bytes >> 20, free >> 20, reserve >> 20);
        let ku = self.kv.elastic.kv_unit();
        let carve = match self.kv.elastic.alloc_kv_no_moves(bytes.div_ceil(ku), 1) {
            Ok((units, _)) => (self.rt.arena.ptr + units.offset, units),
            Err(err) => { eprintln!("fused repair off: no room for a {bytes} B hot region ({err:?})"); self.fused_auto = None; return Ok(()); }
        };
        let fr = self.far_repair.get_mut().as_mut().unwrap();
        fr.setup_hot(cap, rows, Some(carve))?;
        let h = fr.hot.as_mut().unwrap();
        h.async_fetch = true;
        fr.setup_fused(cfg.t)?;
        let f = fr.fused.as_mut().unwrap();
        f.ts = cfg.ts;
        f.flags = i32::from(cfg.admit_strong_only) | (cfg.hit_bonus.clamp(0, 0xfff) << 8);
        f.on = true;
        fr.enabled = true;
        fr.mode = crate::far_repair::RepairMode::Hot;
        fr.topk = 0;
        fr.question_k = cfg.question_k;
        fr.stage_chunk = cfg.stage_chunk;
        Ok(())
    }

    /// Feature `far-repair`: start capturing FP8 sources at every later seal.
    #[cfg(feature = "far-repair")]
    pub fn enable_far_repair_capture(&mut self) -> Result<(), String> {
        if self.far_global_kv.is_none() { return Err("far repair requires a far-NVFP4 engine".into()); }
        if self.kv.far_rows() != 0 { return Err("far repair capture must start before the first seal".into()); }
        *self.far_repair.get_mut() = Some(crate::far_repair::FarRepair::new()?);
        Ok(())
    }
    /// Feature `far-repair`: run the far-NVFP4 seal now (as the next forward would).
    #[cfg(feature = "far-repair")]
    pub fn seal_far_now(&mut self) -> Result<(), String> {
        if self.far_global_kv.is_none() { return Err("not a far-NVFP4 engine".into()); }
        self.ensure_idle()?;
        self.seal_far_history(0, &mut NoEviction)?;
        self.rt.ctx.synchronize().map_err(|e| e.to_string())
    }
    /// Called by Session::new after kv.reset(): release any per-session FarRepair state (hot region,
    /// pinned host FP8 originals, lse_prev, pending async worker) while keeping `fused_auto` armed.
    pub(crate) fn on_session_reset(&mut self) -> Result<(), String> {
        #[cfg(feature = "joint-fp8")]
        if self.joint.is_some() {
            self.drain_and_destroy_graphs()?;
            self.joint.as_mut().unwrap().reset_views();
        }
        // task spec-full-context-alias: a new session gives the automatically aliased experts back
        if self.strict_fp8_kv || self.exact_kv.as_ref().is_some_and(|x| x.auto) {
            if let Err(e) = self.reset_chat_placement() { eprintln!("auto alias: release at session reset failed: {e}"); }
        }
        #[cfg(feature = "far-repair")]
        {
            if let Some(fr) = self.far_repair.get_mut().as_mut() {
                fr.clear_session()?;
            }
            self.kv.elastic.release_free_kv();
            self.fused_far_rows_seen = 0;
        }
        Ok(())
    }

    /// Called by Session::truncate / Session::restore after kv rollback: join pending async worker,
    /// reset lse_prev, truncate captured host FP8 extents beyond current nfar, and reset hot region
    /// when `reset_hot` is true so no stale rows from a rolled-back/diverged branch survive.
    pub(crate) fn on_session_rewind(&mut self, reset_hot: bool) -> Result<(), String> {
        #[cfg(feature = "joint-fp8")]
        if reset_hot {
            if let Some(joint) = self.joint.as_mut() { joint.retain_active_mirrors(&self.kv.kinds[0]); }
        }
        #[cfg(feature = "far-repair")]
        {
            let nfar = self.kv.kinds[0].log.iter().take_while(|h| h.ext.dtype == ExtentFormat::Nvfp4).count();
            if let Some(fr) = self.far_repair.get_mut().as_mut() {
                fr.on_rewind(nfar, reset_hot)?;
            }
            self.fused_far_rows_seen = self.kv.far_rows();
        }
        #[cfg(not(feature = "far-repair"))]
        let _ = reset_hot;
        Ok(())
    }

    #[cfg(feature = "far-repair")]
    fn far_repair_visit(&self, x: AttnExt, t: usize) -> Result<(), String> {
        if self.oracle.borrow().is_some() { return Ok(()); }
        let mut guard = self.far_repair.borrow_mut();
        let Some(repair) = guard.as_mut() else { return Ok(()); };
        if !repair.enabled {
            return repair.keep_lse(x, self.s.lse, t, self.stream());
        }
        // visits repaired inside their scan (scanR q1 or scanmr) need only lse saved
        if let Some(f) = repair.fused.as_mut() {
            if std::mem::replace(&mut f.did, false) {
                return repair.keep_lse(x, self.s.lse, t, self.stream());
            }
        }
        let nfar = self.kv.kinds[0].log.iter().take_while(|h| h.ext.dtype == ExtentFormat::Nvfp4).count();
        let s = &self.s;
        repair.run(x, nfar, s.q, s.lse, s.o, s.gate, s.sink, s.core, t, self.stream())?;
        // keep_lse AFTER repair.run so question forwards store the repaired lse, not unrepaired NVFP4 lse
        repair.keep_lse(x, self.s.lse, t, self.stream())
    }

    /// Feature `far-repair`: run the fused selection + correction scan for a single-row visit.
    #[cfg(feature = "far-repair")]
    #[allow(clippy::too_many_arguments)]
    fn far_repair_scan1(&self, x: AttnExt, q: u64, bias: u64, p0: i32, part: u64, nchunks: u32, smem: u32) -> Result<bool, String> {
        if self.oracle.borrow().is_some() { return Ok(false); }
        let mut guard = self.far_repair.borrow_mut();
        let Some(repair) = guard.as_mut() else { return Ok(false); };
        if !repair.fused_active() { return Ok(false); }
        let nfar = self.kv.kinds[0].log.iter().take_while(|h| h.ext.dtype == ExtentFormat::Nvfp4).count();
        repair.launch_scan1(x, q, bias, p0, part, nchunks, smem, nfar * self.cfg.e as usize, self.stream())?;
        Ok(true)
    }

    /// Feature `far-repair`: the fused scanm kernel (any 1..16 rows) in place of the plain one.
    #[cfg(feature = "far-repair")]
    #[allow(clippy::too_many_arguments)]
    fn far_repair_scanm(&self, nt: usize, threads: u32, smem: u32, x: AttnExt, q: u64, bias: u64, p0: i32, nq: i32, ch: i32,
                        part: u64, nchunks: u32) -> Result<bool, String> {
        if self.oracle.borrow().is_some() { return Ok(false); }
        let mut guard = self.far_repair.borrow_mut();
        let Some(repair) = guard.as_mut() else { return Ok(false); };
        if !repair.fused_active() { return Ok(false); }
        let nfar = self.kv.kinds[0].log.iter().take_while(|h| h.ext.dtype == ExtentFormat::Nvfp4).count();
        repair.launch_scanm(nt, threads, smem, x, q, bias, p0, nq, ch, part, nchunks, nfar * self.cfg.e as usize, self.stream())
    }

    fn abort_far_seal(&mut self, seal: FarSeal, cause: String, repair_residency: bool) -> String {
        // Retain both physical nodes until every stream has drained and the old table is visible.
        let cleanup = (|| {
            self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
            self.kv.cancel_far_seal_after_drain(&seal)?;
            self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
            if repair_residency {
                if let Some(manager) = self.residency.get_mut().as_mut() {
                    manager.reconcile_after_failed_append(&self.rt)?;
                    let mut total = self.residency_total.get();
                    total.reconciliations += 1;
                    self.residency_total.set(total);
                }
            }
            Ok::<(),String>(())
        })();
        if let Err(e) = cleanup {
            self.far_quarantine = Some(seal);
            self.poison_execution();
            return format!("{cause}; far KV recovery failed: {e}; Engine poisoned, extent owners retained");
        }
        drop(seal);
        self.kv.elastic.release_free_kv();
        cause
    }

    /// One-shot deterministic failure after 1..8 visit captures, before any ring/global commit.
    pub fn oracle_fail_after_capture(&mut self, visits: Option<usize>) -> Result<(), String> {
        self.ensure_idle()?;
        self.oracle.get_mut().as_mut().ok_or("not a BF16 oracle Engine")?.inject_failure(visits)
    }

    /// Bounded committed global storage read, for independent resident/oracle byte comparison.
    /// `visit` is the absolute visit ID (5,11,17,23,29,35,41,47). Bytes are native storage rows.
    pub fn global_kv_host(&self, visit: usize, start: u64, rows: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        self.ensure_idle()?;
        let si = GLOBAL_VISITS.iter().position(|&v| v as usize == visit).ok_or("not a global visit")?;
        if rows > crate::oracle::MAX_EXPORT_ROWS || start.checked_add(rows as u64).is_none_or(|e| e > self.kv.n) {
            return Err("global export exceeds bounded committed range".into());
        }
        if let Some(oracle) = self.oracle.borrow().as_ref() { return oracle.read(si, start, rows); }
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let mut planes = [Vec::new(), Vec::new()];
        for plane in 0..2 {
            let mut p = start;
            while p < start + rows as u64 {
                let e = self.kv.cfg.e;
                let ext = &self.kv.kinds[0].log[(p / e) as usize].ext;
                let count = (start + rows as u64 - p).min(e - p % e);
                let mut b = vec![0u8; (count * ext.row_bytes) as usize];
                if ext.dtype == ExtentFormat::JointFp8 {
                    let mut packed = vec![0u8; ext.total_bytes() as usize];
                    cuda::memcpy_dtoh(&mut packed, self.rt.arena.ptr + ext.units.offset).map_err(|e| e.to_string())?;
                    let raw = crate::kv::joint_kv_store::codec::unpack(&packed)?;
                    let off = (((2 * si + plane) as u64 * e + p % e) * ext.row_bytes) as usize;
                    let bytes = b.len();
                    b.copy_from_slice(&raw[off..off+bytes]);
                } else {
                    cuda::memcpy_dtoh(&mut b, self.rt.arena.ptr + ext.row_off(si as u32, plane as u32, p % e)).map_err(|e| e.to_string())?;
                }
                planes[plane].extend_from_slice(&b); p += count;
            }
        }
        let [k,v] = planes;
        Ok((k,v))
    }

    pub(crate) fn poison_session_state(&mut self, cause: String) -> String {
        self.poison_execution();
        format!("{cause}; Session device-state operation failed; Engine poisoned")
    }

    fn poison_execution(&mut self) {
        self.forward_poisoned = true;
        if let Some(manager) = self.residency.get_mut().as_mut() {
            manager.poison();
        }
    }

    /// Covers the main, KV, residency-copy and local-attention side streams.
    fn drain_and_destroy_graphs(&mut self) -> Result<(), String> {
        if let Err(e) = self.rt.ctx.synchronize() {
            self.poison_execution();
            return Err(format!("context drain failed; Engine poisoned: {e}"));
        }
        self.graph_exec.get_mut().clear();
        Ok(())
    }

    /// Idle-only exact native host backing. All 24 expert layers must already be loaded.
    /// RouteDma uses eager execution even when use_graph is requested; ready AliasOnly permits
    /// capture. Never publish ordinary Runtime slot tables while this manager is attached.
    /// Activation failure retains the manager/backing; inspect readiness and destroy/rebuild.
    pub fn attach_residency(&mut self, cfg: ResidencyConfig) -> Result<(), String> {
        self.attach_residency_with(cfg, None)
    }
    fn attach_residency_with(&mut self, cfg: ResidencyConfig, pre: Option<crate::residency::HostBacking>) -> Result<(), String> {
        self.reject_oracle_state_api("expert residency changes")?;
        self.ensure_idle()?;
        if self.residency.get_mut().is_some() {
            return Err("residency already attached; detach before changing mode".into());
        }
        if self.loaded.len() != N_LAYERS || !self.loaded.iter().all(|x| *x) {
            return Err("residency requires all 24 expert layers loaded".into());
        }
        if cfg.max_rows < self.t_max || cfg.max_rows > 65536 {
            return Err("residency max_rows must cover Engine t_max and be <=65536".into());
        }
        self.drain_and_destroy_graphs()?;
        let mode = cfg.mode;
        let manager = ResidencyManager::load_with(&self.rt, cfg, pre)?;
        self.clear_adapt_history(true)?;
        self.residency_mode = Some(mode);
        *self.residency.get_mut() = Some(manager); // Own backing before any alias publication.
        self.reset_residency_stats();
        self.residency.get_mut().as_mut().unwrap().activate(&mut self.rt)
    }

    /// Idle-only budget reconfiguration. Destroys graphs before addresses may change.
    pub fn set_residency_budget(&mut self, bytes: u64) -> Result<(), String> {
        self.reject_oracle_state_api("expert residency changes")?;
        self.ensure_idle()?;
        if self.residency.get_mut().is_none() {
            return Err("residency is not attached".into());
        }
        self.drain_and_destroy_graphs()?;
        self.residency.get_mut().as_mut().unwrap().set_budget(&self.rt, bytes)
    }

    /// Idle-only mode + budget reconfiguration without reloading host backing.
    pub fn set_residency_mode(&mut self, mode: ResidencyMode, bytes: u64) -> Result<(), String> {
        self.reject_oracle_state_api("expert residency changes")?;
        self.ensure_idle()?;
        if self.residency.get_mut().is_none() {
            return Err("residency is not attached".into());
        }
        self.drain_and_destroy_graphs()?;
        self.residency.get_mut().as_mut().unwrap().set_mode(&self.rt, mode, bytes)?;
        if self.residency_mode != Some(mode) { self.clear_adapt_history(true)?; }
        self.residency_mode = Some(mode);
        self.reset_residency_stats();
        Ok(())
    }

    /// Idle-only static coldest-expert host offload under AliasOnly (keeps CUDA graph capture active).
    /// Returns (resident_experts, reserved_slot_bytes).
    pub fn apply_static_cold_offload(
        &mut self,
        cold_mask: &[bool; N_LAYERS * N_EXPERTS],
    ) -> Result<(usize, u64), String> {
        self.reject_oracle_state_api("expert residency changes")?;
        self.ensure_idle()?;
        if self.residency.get_mut().is_none() {
            return Err("residency is not attached".into());
        }
        self.drain_and_destroy_graphs()?;
        let out = self
            .residency
            .get_mut()
            .as_mut()
            .unwrap()
            .apply_static_cold_offload(&self.rt, cold_mask)?;
        if self.residency_mode != Some(ResidencyMode::AliasOnly) { self.clear_adapt_history(true)?; }
        self.residency_mode = Some(ResidencyMode::AliasOnly);
        self.reset_residency_stats();
        Ok(out)
    }

    pub fn current_t_max(&self) -> usize {
        self.t_max
    }
    pub fn a_part_ptr(&self) -> u64 {
        self.s.a_part
    }
    pub fn scratch_shrunk_at(&self) -> Option<u64> {
        self.scratch_shrunk_at
    }

    /// Check that free device VRAM outside the arena is above the safe margin (default 128 MiB,
    /// overridable via INKLING_MIN_FREE_VRAM_MIB) before growing KV past 512k or capturing graphs.
    pub fn check_vram_margin_with(&self, min_free_mib: u64) -> Result<(), String> {
        if min_free_mib == 0 { return Ok(()); }
        if let Ok((free, _)) = self.rt.ctx.mem_info() {
            let free_mib = (free as u64) >> 20;
            if free_mib < min_free_mib {
                return Err(format!(
                    "device free VRAM ({free_mib} MiB) below safe margin ({min_free_mib} MiB) at n={}; refusing to grow past safe VRAM limit",
                    self.kv.n
                ));
            }
        }
        Ok(())
    }

    pub fn check_vram_margin(&self) -> Result<(), String> {
        let min_mib = std::env::var("INKLING_MIN_FREE_VRAM_MIB")
            .ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(MIN_SAFE_FREE_VRAM_MIB);
        self.check_vram_margin_with(min_mib)
    }

    /// Shrink elastic activation scratch in place from current t_max (e.g. 2048) down to `new_t_max`
    /// (e.g. 512), returning ~742 MiB of KV units to the elastic pool for near-1M KV growth.
    pub fn shrink_scratch_to(&mut self, new_t_max: usize) -> Result<bool, String> {
        if self.scratch_kv.is_none() || new_t_max >= self.t_max || new_t_max == 0 {
            return Ok(false);
        }
        self.ensure_idle()?;
        self.drain_and_destroy_graphs()?;
        let ring_elem = self.swa_dtype.bytes() as usize;
        let new_swa = TailStagePlan::new(new_t_max, self.swa_ring_cap, 40, &[KVW * ring_elem, KVW * ring_elem]);
        let new_conv = TailStagePlan::new(new_t_max, self.conv_ring_cap, 48, &[KVW * 2, KVW * 2, D * 2, D * 2]);
        let new_bytes = scratch_bytes_for(new_t_max, self.cfg.capacity, &new_swa, &new_conv, self.lean_vram);
        let new_units = new_bytes.div_ceil(self.rt.elastic.kv_unit());
        // Drop old elastic scratch at the top of KV space (0..old_units) and immediately re-claim 0..new_units.
        drop(self.scratch_kv.take());
        let (new_ku, _) = self.rt.elastic.alloc_kv(new_units, 1, &mut NoEviction)?;
        let sbase = self.rt.arena.ptr + new_ku.offset;
        let (new_s, _) = build_scratch(sbase, new_bytes, new_t_max, self.cfg.capacity, &new_swa, &new_conv, self.lean_vram, None);
        zero_scratch_counters(&new_s, new_t_max)?;
        self.s = new_s;
        self.scratch_kv = Some(new_ku);
        self.t_max = new_t_max;
        self.swa_stage_plan = new_swa;
        self.conv_stage_plan = new_conv;
        self.kv.cfg.t_max = new_t_max as u32;
        if self.scratch_shrunk_at.is_none() {
            self.scratch_shrunk_at = Some(self.kv.n);
        }
        // Slide existing KV extents up into the freed top hole and return units to the elastic boundary.
        let _ = self.compact_kv()?;
        Ok(true)
    }

    /// Adaptive chunk sizing for Session::append / forward: keeps t_max=2048 until free elastic space
    /// drops below 192 MiB (enough for one FP8 extent + seal workspace + margin), then shrinks scratch
    /// in place to t_max=512 so full 1,048,576-token fp8k fits beside all 24 experts with zero slowdown
    /// below the switchover point.
    pub fn prepare_adaptive_chunk(&mut self, _incoming_rows: usize) -> Result<usize, String> {
        if self.kv.n >= 512_000 {
            self.check_vram_margin()?;
        }
        if self.scratch_kv.is_some() && self.t_max > 512 {
            let free = |e: &Self| {
                let st = e.rt.elastic.stats();
                st.units_capacity.saturating_sub(st.units_used) * e.rt.layout.slot_unit
                    + st.kv_carved.saturating_sub(st.kv_used) * e.rt.elastic.kv_unit()
            };
            // Task long-prefill-speed: the elastic far seal (FP8 -> FP8-K/NVFP4-V, which pressure would do a few
            // appends later anyway) comes before shrinking the prefill chunk; a 512-row chunk costs ~40 % more per
            // token at 800k+ (measured, results/2026-11-30-long-prefill-speed).
            // Only a large batch (>= 64 FP8 extents, 256k tokens, behind the near window) is worth it: sealing one extent at a time
            // nets 14 MiB and the free-space test counts expert-slot holes the next raw extent cannot use (measured:
            // per-extent sealing ran into "expert slots in the way" at ~985k), so after the batch the old rule
            // (shrink to 512 rows) takes over near the end, as before.
            if free(self) < 192 * MIB && self.far_global_kv.as_ref().is_some_and(|f| f.elastic)
                && self.kv.near_rows() >= 64 * self.kv.cfg.e
                && self.kv.next_elastic_far_seal_index().is_some() && std::env::var_os("INKLING_SHRINK_FIRST").is_none() {
                self.seal_far_history_impl(0, &mut NoEviction, true)?;
            }
            if free(self) < 192 * MIB {
                self.shrink_scratch_to(512)?;
            }
        }
        Ok(self.t_max)
    }

    /// Restore every native payload to ordinary GPU ownership before releasing mapped backing.
    /// Insufficient room returns an error with exact aliases still attached; it never drops them.
    pub fn detach_residency(&mut self) -> Result<(), String> {
        self.reject_oracle_state_api("expert residency changes")?;
        self.ensure_idle()?;
        if self.residency.get_mut().is_none() {
            return Err("residency is not attached".into());
        }
        self.drain_and_destroy_graphs()?;
        let budget = self.residency_stats().map(|s| s.requested_budget_bytes);
        let mut res = self.residency.get_mut().as_mut().unwrap().restore_all_resident(&mut self.rt);
        if res.is_err() && self.scratch_kv.is_some() && self.t_max > 512 {
            if self.shrink_scratch_to(512).unwrap_or(false) {
                res = self.residency.get_mut().as_mut().unwrap().restore_all_resident(&mut self.rt);
            }
        }
        if let Err(e) = res {
            // A failed restore leaves the exact-alias fallback (experts read from host memory, ~94 ms per token
            // at ~950k, task fused-repair-default). Never stay there silently: refill the cache pool.
            let Some(b) = budget else { return Err(format!("{e}; residency budget unknown, exact-alias fallback remains")); };
            return match self.residency.get_mut().as_mut().unwrap().set_budget(&self.rt, b) {
                Ok(()) => Err(format!("{e}; the expert cache was restored at its previous budget ({} MiB), residency stays attached", b >> 20)),
                Err(e2) => Err(format!("{e}; restoring the expert cache failed too: {e2}")),
            };
        }
        self.residency.get_mut().take();
        self.residency_mode = None;
        self.clear_adapt_history(false)?;
        Ok(())
    }

    pub fn residency_stats(&self) -> Option<EngineResidencyStats> {
        self.residency.borrow().as_ref().map(|m| EngineResidencyStats {
            mode: self.residency_mode.unwrap(), ready: m.is_ready() && !self.forward_poisoned,
            graph_capture_supported: m.supports_graph_capture() && !self.forward_poisoned,
            pinned_bytes: m.pinned_bytes(), requested_budget_bytes: m.resident_budget_bytes(),
            reserved_slot_bytes: m.reserved_slot_bytes(), resident_payload_bytes: m.resident_payload_bytes(),
            total: self.residency_total.get(), last_prepare: self.residency_last.get(),
        })
    }

    pub fn reset_residency_stats(&self) {
        self.residency_total.set(ResidencyCounters::default());
        self.residency_last.set(PrepareStats::default());
    }

    pub fn boundary_stats(&self) -> BoundaryStats {
        self.boundary_total.get()
    }

    /// All allocation callers route ownership repair through this seam. Pool owners are
    /// synthetic slot allocations: count actual cached expert copies before invalidation.
    fn apply_residency_boundary(&mut self, moves: &[BoundaryMove]) -> Result<(), String> {
        let changed = moves.iter().any(|m| !m.evicted.is_empty() || !m.relocated.is_empty());
        let moved = moves.iter().map(|m| m.relocated.len() as u64).sum::<u64>();
        let mut invalidated = 0;
        if let Some(manager) = self.residency.get_mut().as_mut() {
            let cached = manager.cached_expert_count() as u64;
            manager.apply_boundary_moves(&self.rt, moves)?;
            if changed {
                invalidated = cached;
                let mut total = self.residency_total.get();
                total.boundary_move_batches = total.boundary_move_batches.saturating_add(1);
                total.relocated_slots = total.relocated_slots.saturating_add(moved);
                total.evicted_slots = total.evicted_slots.saturating_add(moves.iter().map(|m| m.evicted.len() as u64).sum());
                self.residency_total.set(total);
            }
        } else {
            // Without native host backing there is no owner capable of repairing moved
            // expert bytes. A custom caller policy must not let execution use stale tables.
            if changed {
                self.poison_execution();
                return Err("expert boundary movement without attached residency; Engine poisoned".into());
            }
        }
        let mut total = self.boundary_total.get();
        total.slots_moved = total.slots_moved.saturating_add(moved);
        total.experts_evicted = total.experts_evicted.saturating_add(invalidated);
        self.boundary_total.set(total);
        Ok(())
    }

    /// Snapshot at an idle boundary. Default policy never moves or evicts expert owners;
    /// explicit GpuReclaim owns all resulting table repair before returning the snapshot.
    pub fn snapshot_state(&mut self, policy: SnapshotPolicy) -> Result<SnapshotOutcome, String> {
        self.reject_swa_quality_state_api("snapshots")?;
        self.reject_oracle_state_api("snapshots")?;
        self.ensure_idle()?;
        self.execution_graph_policy(false)?; // Readiness gate before any allocation/copy.
        if policy == SnapshotPolicy::GpuReclaim && self.residency.get_mut().is_none() {
            return Err("GpuReclaim snapshots require attached expert host backing".into());
        }
        self.drain_and_destroy_graphs()?;
        #[cfg(feature = "joint-fp8")]
        {
            self.arm_joint_live_if_needed()?;
            if self.joint.is_some() { self.seal_joint_document()?; }
        }
        let before = self.boundary_stats();
        let mut fallback_reason = None;
        let (snapshot, actual_placement) = if policy == SnapshotPolicy::GpuReclaim {
            let mut eviction = self.residency.borrow().as_ref().unwrap().eviction_policy();
            let result = self.kv.snapshot_with_policy(Placement::Gpu, &mut eviction);
            let (snapshot, moves) = match result {
                Ok(value) => value,
                Err(e) => return Err(self.abort_snapshot(e.to_string(), true)),
            };
            if let Err(e) = self.apply_residency_boundary(&moves) {
                // Copy completed successfully; no later operation reads this private snapshot.
                // Return its units before reconciling the allocator's final owner state.
                drop(snapshot);
                return Err(self.abort_snapshot(e, true));
            }
            (snapshot, Placement::Gpu)
        } else {
            let mut placement = if policy == SnapshotPolicy::Host { Placement::Host } else { Placement::Gpu };
            let mut result = self.kv.snapshot(placement);
            if policy == SnapshotPolicy::PreferGpu {
                if let Some(reason) = result.as_ref().err().and_then(snapshot_can_fallback) {
                    // Strict allocator rejected before mutation: warm expert cache is intact.
                    fallback_reason = Some(reason);
                    placement = Placement::Host;
                    result = self.kv.snapshot(placement);
                }
            }
            let snapshot = match result {
                Ok(snapshot) => snapshot,
                Err(e) => return Err(self.abort_snapshot(e.to_string(), false)),
            };
            (snapshot, placement)
        };
        self.record_far_peak();
        let delta = self.boundary_stats().since(before);
        Ok(SnapshotOutcome { snapshot, actual_placement, fallback_reason,
            slots_moved: delta.slots_moved, experts_evicted: delta.experts_evicted })
    }

    fn abort_snapshot(&mut self, cause: String, reconcile: bool) -> String {
        if let Err(e) = self.rt.ctx.synchronize() {
            self.poison_execution();
            return format!("{cause}; snapshot drain failed: {e}; Engine poisoned, backing retained");
        }
        self.kv.release_failed_snapshot_after_drain();
        if reconcile {
            if let Some(manager) = self.residency.get_mut().as_mut() {
                let cached = manager.cached_expert_count() as u64;
                let result = manager.reconcile_after_failed_append(&self.rt);
                let mut total = self.residency_total.get();
                total.reconciliations = total.reconciliations.saturating_add(1);
                self.residency_total.set(total);
                let mut boundary = self.boundary_total.get();
                boundary.experts_evicted = boundary.experts_evicted.saturating_add(cached.saturating_sub(manager.cached_expert_count() as u64));
                self.boundary_total.set(boundary);
                if let Err(e) = result {
                    return format!("{cause}; snapshot residency reconciliation failed: {e}; retry rejected");
                }
            }
        }
        cause
    }

    /// No pending token is materialized: this reads only the computed frontier and its tags.
    pub(crate) fn save_session_image(&mut self, path: &std::path::Path, tokens: &[u32], revision: u64)
        -> Result<crate::session_image::ImageReceipt, String> {
        self.check_session_state()?;
        let identity = self.image_identity.clone().ok_or("use Engine::new_for_images for persistence")?;
        self.drain_and_destroy_graphs()?;
        let state = self.kv.image_descriptor()?;
        let mut buffer = vec![0;crate::session_image::STREAM_BUFFER_BYTES];
        let mut read_failed = false;
        let result = if self.kv.kinds[0].log.iter().any(|h| h.ext.dtype == ExtentFormat::JointFp8) {
            crate::session_image::save_joint(path,identity,tokens,revision,state,&mut self.kv,&mut read_failed,&mut buffer)
        } else {
            let spans = (0..state.records()).map(|i| self.kv.image_export_spans(&state,i)).collect::<Result<Vec<_>,_>>()?;
            crate::session_image::save(path,identity,tokens,revision,state,&spans,&mut self.kv.mem,&mut read_failed,&mut buffer)
        };
        if read_failed {
            self.poison_execution();
            if self.rt.ctx.synchronize().is_err() { self.image_quarantine = Some((None,buffer)); }
        }
        result
    }

    /// Validates structure first, then checks each upload source once while owning
    /// private allocations through publication. No payload pre-read or device readback.
    pub(crate) fn attach_session_image(&mut self, path: &std::path::Path)
        -> Result<(Vec<u32>,u64,u32,crate::session_image::ImageReceipt),String> {
        self.check_session_state()?;
        let identity = self.image_identity.as_ref().ok_or("use Engine::new_for_images for persistence")?;
        let mut image = crate::session_image::validate(path,identity,&self.kv.cfg)?;
        if self.strict_fp8_kv && image.state().extents.iter().any(|e| e.dtype != crate::kv::ExtentFormat::Fp8) {
            return Err("INCOMPATIBLE_STATE: exact serving requires an all-FP8 session image".into());
        }
        let mut owner = self.kv.image_import_begin(image.state().clone())?;
        self.drain_and_destroy_graphs()?;
        #[cfg(feature = "joint-fp8")]
        let pressure = self.joint_image_has_pressure(image.state());
        #[cfg(feature = "joint-fp8")]
        let use_sidecar = self.open_joint_image(&mut image, path, pressure)?;
        let before = self.boundary_stats();
        let mut buffer = vec![0;crate::session_image::STREAM_BUFFER_BYTES];
        self.image_loading = true;
        let result = (|| {
            while owner.allocated() < owner.desc.extents.len() {
                let mut policy = self.residency.borrow().as_ref().map(|m|m.eviction_policy());
                let mut no_eviction = NoEviction;
                let policy = policy.as_mut().map(|p| p as &mut dyn EvictionPolicy).unwrap_or(&mut no_eviction);
                #[cfg(feature = "joint-fp8")]
                let packed = if use_sidecar { image.joint_payload(owner.allocated()) } else { None };
                #[cfg(feature = "joint-fp8")]
                let moves = self.kv.image_allocate_next_with_joint(&mut owner, packed.as_ref(), policy)?;
                #[cfg(not(feature = "joint-fp8"))]
                let moves = self.kv.image_allocate_next(&mut owner, policy)?;
                self.apply_residency_boundary(&[moves])?;
                #[cfg(feature = "joint-fp8")]
                if let Some(payload) = packed { image.upload_joint(&mut self.kv, &owner, payload)?; }
                self.record_far_peak();
            }
            self.kv.image_zero_unwritten(&owner)?;
            for i in 0..owner.desc.records() {
                #[cfg(feature = "joint-fp8")]
                if use_sidecar {
                    image.load_import_record(&mut self.kv, &owner, i, &mut buffer)?;
                    continue;
                }
                let spans = self.kv.image_import_spans(&owner,i)?;
                image.load_record(i,&spans,&mut self.kv.mem,&mut buffer)?;
            }
            self.rt.ctx.synchronize().map_err(|e|e.to_string())?;
            self.kv.image_publish(&mut owner)?;
            #[cfg(feature = "joint-fp8")]
            if pressure { self.kv.joint_skip_imported_raw(joint_serving::NEAR_EXTENTS); }
            #[cfg(feature = "joint-checkpoint")]
            if let (Some(store), Some(root)) = (self.joint_idle.as_mut(), image.immutable_store_root()) {
                if std::fs::canonicalize(root).ok().as_deref() == Some(store.root()) {
                    for (index, object) in image.imported_immutable() {
                        store.adopt_imported(&self.kv, index, object)?;
                    }
                }
            }
            // Internal head reconstruction is allowed while public Session calls stay gated.
            let next = if self.kv.n>0 {self.head_logits()?} else {0};
            self.rt.ctx.synchronize().map_err(|e|e.to_string())?;
            Ok::<u32,String>(next)
        })();
        match result {
            Ok(next) => {
                self.image_loading = false;
                let delta = self.boundary_stats().since(before);
                let mut receipt = image.receipt();
                #[cfg(feature = "joint-fp8")]
                if pressure {
                    eprintln!("JOINT_IMAGE n={} manifest={} index={} extents={} encoded_bytes={} allocated_bytes={} raw_bytes={} misses={}",
                        self.kv.n, receipt.manifest_sha256, use_sidecar, receipt.joint_sidecar_extents,
                        receipt.joint_sidecar_encoded_bytes, receipt.joint_sidecar_allocated_bytes,
                        receipt.joint_sidecar_raw_equivalent_bytes, receipt.joint_sidecar_misses);
                    if !use_sidecar && !image.is_checkpoint() {
                        self.spawn_joint_sidecar_build(path, image.state().extents.len());
                    }
                }
                receipt.head_recomputations = u64::from(self.kv.n>0);
                receipt.slots_moved = delta.slots_moved;
                receipt.experts_evicted = delta.experts_evicted;
                Ok((std::mem::take(&mut image.tokens),image.revision(),next,receipt))
            }
            Err(cause) => Err(self.abort_image_import(cause,owner,buffer)),
        }
    }

    fn abort_image_import(&mut self, cause:String, owner:crate::kv::image::ImportOwner, buffer:Vec<u8>) -> String {
        if let Err(e) = self.rt.ctx.synchronize() {
            self.poison_execution();
            self.image_quarantine = Some((Some(owner),buffer));
            return format!("{cause}; image drain failed: {e}; Engine poisoned, ownership retained");
        }
        // Once table publication begins, do not claim the previous empty state is recoverable.
        if owner.publication_started {
            self.poison_execution();
            self.image_quarantine = Some((Some(owner),buffer));
            return format!("{cause}; image publication/head failed; Engine poisoned");
        }
        if let Err(e) = self.kv.image_abort_empty() {
            self.poison_execution();
            self.image_quarantine = Some((Some(owner),buffer));
            return format!("{cause}; image cleanup failed: {e}; Engine poisoned");
        }
        // Cleanup's writes must drain too before releasing any private import backing.
        if let Err(e) = self.rt.ctx.synchronize() {
            self.poison_execution();
            self.image_quarantine = Some((Some(owner),buffer));
            return format!("{cause}; image cleanup drain failed: {e}; Engine poisoned");
        }
        drop(owner);
        self.kv.elastic.release_free_kv();
        let repair = self.residency.get_mut().as_mut().map(|m|m.reconcile_after_failed_append(&self.rt)).unwrap_or(Ok(()));
        if let Err(e) = repair {
            self.poison_execution();
            return format!("{cause}; image ownership reconciliation failed: {e}; Engine poisoned");
        }
        self.image_loading = false;
        cause
    }

    /// Task exact-kv-adaptive-alias: the fused T=1 / verify routing chain needs no residency seam when the manager is
    /// in AliasOnly (its prepare is a no-op: every slot-table entry is a resident slot or an exact host alias), so exact
    /// mode may take it (INKLING_EXACT_KV_FUSED_ROUTE=0 keeps the separate router). Without a manager: as before.
    fn fused_route_ok(&self) -> bool {
        match self.residency.borrow().as_ref() {
            None => true,
            Some(m) => self.exact_kv.is_some() && m.supports_graph_capture()
                && std::env::var("INKLING_EXACT_KV_FUSED_ROUTE").map_or(true, |v| v != "0"),
        }
    }
    /// Task exact-kv-adaptive-alias: count this visit's routed experts (exact mode with the adaptive set only).
    fn count_expert_hits(&self, layer: usize, t: usize) -> Result<(), String> {
        #[cfg(feature = "placement-bench")]
        if let Some(trace) = &self.route_traffic {
            trace.borrow_mut().visit(layer, t, self.s.ids, self.stream())?;
        }
        #[cfg(feature = "placement-bench")]
        if let Some(hits) = &self.document_hits {
            self.record_router_counts(hits.ptr, layer, t)?;
        }
        if let Some(p) = self.exact_hits_ptr() {
            self.record_router_counts(p, layer, t)?;
        }
        Ok(())
    }
    fn record_router_counts(&self, p:u64, layer:usize, t:usize) -> Result<(),String> {
            let n = (8 * t) as i32;
            let l = layer as i32;
            launch_small!(self.k.expert_hits, Dim::new(((8 * t).div_ceil(256).min(64) as u32, 1, 1), 256, 0), self.stream(); self.s.ids, n, l, p)
                .map_err(|e| e.to_string())
    }
    fn prepare_expert_residency(&self, layer: usize, ids: u64, rows: usize) -> Result<(), String> {
        // This borrow ends here, before another probe or expert kernel is called.
        if let Some(manager) = self.residency.borrow_mut().as_mut() {
            #[cfg(feature = "offload-drop")]
            let t0 = std::time::Instant::now();
            let stats = manager.prepare(&self.rt, layer, ids, rows)?;
            #[cfg(feature = "offload-drop")]
            self.prepare_ms.set(self.prepare_ms.get() + t0.elapsed().as_secs_f64() * 1e3);
            let mut total = self.residency_total.get();
            total.record(stats);
            self.residency_total.set(total);
            self.residency_last.set(stats);
        }
        Ok(())
    }

    /// Abort only our append. A table-publication error may have installed plan=Some; earlier
    /// failed allocations may also have moved Elastic owners without returning their move list.
    fn abort_append(&mut self, cause: String) -> String {
        let mut total = self.residency_total.get();
        total.failed_appends = total.failed_appends.saturating_add(1);
        self.residency_total.set(total);
        if let Err(e) = self.rt.ctx.synchronize() {
            self.poison_execution();
            // Keep pending ownership/backing alive if an in-flight device access cannot be drained.
            return format!("{cause}; abort drain failed: {e}; Engine poisoned, pending state retained");
        }
        if let Some(oracle) = self.oracle.get_mut().as_mut() { oracle.abort_after_drain(); }
        let cancelled = if self.kv.plan.is_some() { self.kv.cancel() } else { Ok(()) };
        if cancelled.is_err() {
            self.poison_execution(); // Owner-state latch cannot be cleared by alias repair.
        }
        let reconciled = if let Some(manager) = self.residency.get_mut().as_mut() {
            let mut total = self.residency_total.get();
            total.reconciliations = total.reconciliations.saturating_add(1);
            self.residency_total.set(total);
            manager.reconcile_after_failed_append(&self.rt)
        } else { Ok(()) };
        if cancelled.is_err() || reconciled.is_err() {
            format!("{cause}; cancellation={cancelled:?}; residency reconciliation={reconciled:?}; retry rejected")
        } else {
            cause
        }
    }

    /// Close the current timing category and open `cat` (no-op unless a timer is attached).
    fn mark(&self, cat: &'static str) {
        if let Some(t) = self.timer.borrow_mut().as_mut() {
            if t.used < t.events.len() {
                let _ = t.events[t.used].record(self.stream());
                t.cats.push(cat);
                t.used += 1;
            }
        }
    }
    /// Small ops (norms, attn_res, convs, controllers, quantizers) have one variant: the exact
    /// kernels are cheap and already canonical, so `small_ops: Fast` runs them unchanged.
    fn need(&self, _m: Arith, _what: &str) -> Result<(), String> {
        Ok(())
    }

    // ---------------------------------------------------------------- launch helpers
    fn rmsnorm(&self, x: u64, in_f32: i32, x_stride: i64, w: u64, eps: f32, out: u64, out_stride: i64, rows: usize, d: i32) -> Result<(), String> {
        let f = match (&self.dk, self.modes.small_ops) {
            (Some(dk), Arith::Fast) => dk.rmsnorm,
            _ => self.k.rmsnorm,
        };
        if self.dk.is_some() && self.modes.small_ops == Arith::Fast {
            return launch_small!(f, Dim::new((rows as u32, 1, 1), 256, 0), self.stream(); x, in_f32, x_stride, w, eps, out, out_stride, d)
                .map_err(|e| e.to_string());
        }
        launch!(f, Dim::new((rows as u32, 1, 1), 256, 0), self.stream(); x, in_f32, x_stride, w, eps, out, out_stride, d)
            .map_err(|e| e.to_string())
    }
    /// out[t, n] = x[t] . W[n] (fp64), bf16 (mode 0) or fp32 (1).
    fn linear(&self, x: u64, x_stride: i64, w: u64, n: usize, k: usize, t: usize, out: u64, out_stride: i64, mode: i32) -> Result<(), String> {
        self.linear_m(Arith::Exact, x, x_stride, w, n, k, t, out, out_stride, mode)
    }
    #[allow(clippy::too_many_arguments)]
    fn linear_m(&self, a: Arith, x: u64, x_stride: i64, w: u64, n: usize, k: usize, t: usize, out: u64, out_stride: i64, mode: i32) -> Result<(), String> {
        let (n_, k_, t_) = (n as i32, k as i32, t as i32);
        let f = if a == Arith::Fast { self.k.f_linear } else { self.k.linear };
        launch!(f, Dim::new((n.div_ceil(8) as u32, t.div_ceil(8) as u32, 1), 256, 0), self.stream();
                x, x_stride, w, n_, k_, t_, out, out_stride, mode)
        .map_err(|e| e.to_string())
    }
    /// Attention projections: Exact as linear_m; Fast on the bf16 tensor cores (f_linear_tc*: the same
    /// per-element chain for any T, 8-row tiles x1 for decode/verify, x8 for prefill).
    #[allow(clippy::too_many_arguments)]
    fn proj(&self, x: u64, x_stride: i64, w: u64, n: usize, k: usize, t: usize, out: u64, out_stride: i64, mode: i32) -> Result<(), String> {
        if self.modes.projections != Arith::Fast {
            return self.linear_m(self.modes.projections, x, x_stride, w, n, k, t, out, out_stride, mode);
        }
        assert!(k % 256 == 0 && x_stride % 8 == 0 && x % 16 == 0);
        let (n_, k_, t_) = (n as i32, k as i32, t as i32);
        if t > self.decode_family_rows {
            // prefill: 64 weight rows x 32 x rows per CTA (same per-element chain)
            return launch_pdl!(self.k.f_linear_wide, Dim::new((n.div_ceil(WIDE_N) as u32, t.div_ceil(WIDE_T) as u32, 1), 256, WIDE_SMEM as u32), self.stream();
                               x, x_stride, w, n_, k_, t_, out, out_stride, mode)
            .map_err(|e| e.to_string());
        }
        let (f, rows) = (self.k.f_linear_tc1, 8);
        launch_pdl!(f, Dim::new((n.div_ceil(16) as u32, t.div_ceil(rows) as u32, 1), 256, 0), self.stream();
                x, x_stride, w, n_, k_, t_, out, out_stride, mode)
        .map_err(|e| e.to_string())
    }
    /// Several Fast projections with the same K in one launch (f_linear_seg*): segments
    /// (x, x_stride, w, n, out, out_stride); bits equal to one proj() per segment.
    fn proj_segs(&self, segs: &[(u64, i64, u64, usize, u64, i64)], k: usize, t: usize) -> Result<(), String> {
        assert!(self.modes.projections == Arith::Fast && segs.len() <= 8 && k % 256 == 0);
        let mut p = LinSegs { k: k as i32, t: t as i32, count: segs.len() as i32, ..Default::default() };
        let mut tiles = 0i32;
        let unit = if t > self.decode_family_rows { WIDE_N } else { 16 };
        for (i, &(x, xs, w, n, out, os)) in segs.iter().enumerate() {
            assert!(xs % 8 == 0 && x % 16 == 0);
            p.s[i] = LinSeg { x, x_stride: xs, w, out, out_stride: os, n: n as i32, tile0: tiles };
            tiles += n.div_ceil(unit) as i32;
        }
        if t > self.decode_family_rows {
            return launch_pdl!(self.k.f_linear_seg_wide, Dim::new((tiles as u32, t.div_ceil(WIDE_T) as u32, 1), 256, WIDE_SMEM as u32), self.stream(); p)
                .map_err(|e| e.to_string());
        }
        launch_pdl!(self.k.f_linear_seg1, Dim::new((tiles as u32, t.div_ceil(8) as u32, 1), 256, 0), self.stream(); p).map_err(|e| e.to_string())
    }
    /// Task fp8-attn-proj: FP8 projections with the same K in one launch; segments (x, x_stride, (w8, scale), n, out, out_stride).
    fn proj_segs8(&self, segs: &[(u64, i64, (u64, u64), usize, u64, i64)], k: usize, t: usize, nv: bool) -> Result<(), String> {
        assert!(self.modes.projections == Arith::Fast && segs.len() <= 8 && k % 256 == 0);
        let mut p = LinSegs8 { k: k as i32, t: t as i32, count: segs.len() as i32, ..Default::default() };
        let mut tiles = 0i32;
        let unit = if t > self.decode_family_rows { if nv { 32 } else { WIDE_N } } else { 16 };
        for (i, &(x, xs, (w, sc), n, out, os)) in segs.iter().enumerate() {
            assert!(xs % 8 == 0 && x % 16 == 0 && w != 0);
            p.s[i] = LinSeg8 { x, x_stride: xs, w, scale: sc, out, out_stride: os, n: n as i32, tile0: tiles, fmt: if nv { 2 } else { 1 }, pad_: 0 };
            tiles += n.div_ceil(unit) as i32;
        }
        if t > self.decode_family_rows {
            let f = if nv { self.k.f_linear4x2_seg_wide } else { self.k.f_linear8_seg_wide };
            return launch_pdl!(f, Dim::new((tiles as u32, t.div_ceil(WIDE_T) as u32, 1), 256, WIDE_SMEM as u32), self.stream(); p)
                .map_err(|e| e.to_string());
        }
        launch_pdl!(if nv { self.k.f_linear4x2_seg1 } else { self.k.f_linear8_seg1 }, Dim::new((tiles as u32, t.div_ceil(8) as u32, 1), 256, 0), self.stream(); p).map_err(|e| e.to_string())
    }
    /// Experiment B (INKLING_L2PF=1 qkv+o, =2 qkv only, =3 o only): bulk-prefetch the projection weights of
    /// layer `l` into L2 (`input`: the six input projections; else wo). Decode widths only.
    fn l2_prefetch(&self, l: usize, input: bool, t: usize) -> Result<(), String> {
        let mode0 = if (2..=self.decode_family_rows).contains(&t) { l2pf_mode_m() } else { l2pf_mode() };
        let fork = mode0 >= 4;
        let mode = if fork { mode0 - 3 } else { mode0 };
        if mode <= 0 || t > self.decode_family_rows || (input && mode == 3) || (!input && mode == 2) { return Ok(()); }
        let lw = &self.lw[l];
        let bf = [(lw.wq, 3072usize, D), (lw.wr, 384, D), (lw.gate, 3072, D), (lw.sink, 24, D), (lw.wk, KVW, D), (lw.wv, KVW, D), (lw.wo, D, 3072)];
        let mut p = PfSegs::default();
        // 2..8-row steps: the input kinds of INKLING_L2PF_M_IN (q 0, r 1, gate 2, sink 3, k 4, v 5; default "2", gate only:
        // what streams while the combine / controller run without competing with the experts, measured)
        let kin: &[usize] = if (2..=self.decode_family_rows).contains(&t) { l2pf_m_in() } else { l2pf_t1_in() };
        let kinds: &[usize] = if input { kin } else { &[6] };
        let mut total = 0i64;
        for &kd in kinds {
            let (w, n, k) = bf[kd];
            let (ptr, bytes) = if lw.p8[kd].0 != 0 {
                (lw.p8[kd].0, if self.rt.proj_fmt[kd] == crate::engine::PROJ_NV4X2_FMT { (n * k + n * k / 8) as i64 } else { (n * k) as i64 })
            } else { (w, (n * k * 2) as i64) };
            p.p[p.count as usize] = ptr;
            p.n[p.count as usize] = bytes;
            p.count += 1;
            total += bytes;
        }
        // INKLING_L2PF_TPC: 4 KiB pieces per CTA (default 256 = one per thread); fewer gives a wider grid
        let tpc = std::env::var("INKLING_L2PF_TPC").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(256).max(1);
        let ctas = ((total / 4096 + tpc - 1) / tpc).clamp(1, if t == 1 { l2pf_ctas1() } else { l2pf_ctas() }) as u32;
        if let (true, Some((side, fork_ev, join_ev))) = (fork, self.l2pf_side.as_ref()) {
            // concurrent branch: forked after the current tail of the main stream, joined at the next capture end
            fork_ev.record(self.stream()).map_err(|e| e.to_string())?;
            side.wait(fork_ev).map_err(|e| e.to_string())?;
            launch!(self.k.k_l2_prefetch, Dim::new((ctas, 1, 1), 256, 0), side; p).map_err(|e| e.to_string())?;
            join_ev.record(side).map_err(|e| e.to_string())?;
            self.l2pf_pending.set(true);
            return Ok(());
        }
        launch_pdl!(self.k.k_l2_prefetch, Dim::new((ctas, 1, 1), 256, 0), self.stream(); p).map_err(|e| e.to_string())
    }
    /// Task step-bus-gap-4: fork a side-stream branch after the router that prefetches the routed experts' bytes
    /// (INKLING_L2PF_EXP) into L2 while w13 runs on the main stream. Graph steps (capture) only, decode widths only.
    fn l2pf_experts(&self, layer: usize, t: usize) -> Result<(), String> {
        let mode = l2pf_exp();
        if mode == 0 || !l2pf_exp_rows(t) { return Ok(()); }
        let Some((side, fork_ev, join_ev)) = self.l2pf_side.as_ref() else { return Ok(()) };
        let g = &self.rt.geometry[layer];
        let from = match mode { 1 => g.part_offset_in_slot(2), 2 => g.part_offset_in_slot(1) / 2, _ => 0 } as i64;
        let bytes = g.bytes as i64 - from;
        let table = self.rt.region_ptr(SLOT_TABLES) + (layer * N_EXPERTS * 8) as u64;
        let n = (t * 8) as i32;
        let (lo, hi) = (self.rt.arena.ptr, self.rt.arena.ptr + self.rt.arena.bytes as u64);
        fork_ev.record(self.stream()).map_err(|e| e.to_string())?;
        side.wait(fork_ev).map_err(|e| e.to_string())?;
        launch!(self.k.k_l2pf_experts, Dim::new((l2pf_exp_ctas(), 1, 1), 256, 0), side; self.s.ids, n, table, from, bytes, lo, hi)
            .map_err(|e| e.to_string())?;
        join_ev.record(side).map_err(|e| e.to_string())?;
        self.l2pf_pending.set(true);
        Ok(())
    }
    /// Task step-bus-gap-4 (INKLING_L2PF_SWA): side-stream L2 prefetch of a local visit's window rows [n0 - 1023, n0).
    fn l2pf_swa_rows(&self, vis: &Visit, n0: u64, t: usize) -> Result<(), String> {
        let m = l2pf_swa();
        if m == 0 || vis.global || t > self.decode_family_rows || (t > 1 && m < 2) || n0 < 1023 || self.swa_dtype != Dtype::Fp8 { return Ok(()); }
        let Some((side, fork_ev, join_ev)) = self.l2pf_side.as_ref() else { return Ok(()) };
        let cap = self.kv.kinds[0].rings[0].cap() as u64;
        let row = KVW as u64;
        let first = n0 - 1023;
        let mut p = PfSegs::default();
        for kv in 0..2 {
            let base = self.ring_base(0, 2 * vis.stream + kv);
            let (a, b) = (first % cap, (first + 1023) % cap);
            if a < b {
                p.p[p.count as usize] = base + a * row; p.n[p.count as usize] = ((b - a) * row) as i64; p.count += 1;
            } else {
                p.p[p.count as usize] = base + a * row; p.n[p.count as usize] = ((cap - a) * row) as i64; p.count += 1;
                if b > 0 { p.p[p.count as usize] = base; p.n[p.count as usize] = (b * row) as i64; p.count += 1; }
            }
        }
        let ctas = std::env::var("INKLING_L2PF_SWA_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(16u32);
        fork_ev.record(self.stream()).map_err(|e| e.to_string())?;
        side.wait(fork_ev).map_err(|e| e.to_string())?;
        launch!(self.k.k_l2_prefetch, Dim::new((ctas, 1, 1), 256, 0), side; p).map_err(|e| e.to_string())?;
        join_ev.record(side).map_err(|e| e.to_string())?;
        self.l2pf_pending.set(true);
        Ok(())
    }
    /// Join the concurrent prefetch branch into the main stream (before a capture ends / the forward returns).
    fn l2pf_join(&self) -> Result<(), String> {
        if self.l2pf_pending.replace(false) {
            if let Some((_, _, join_ev)) = self.l2pf_side.as_ref() { self.stream().wait(join_ev).map_err(|e| e.to_string())?; }
        }
        Ok(())
    }
    /// The output projection wo of a visit: core [t, 3072] -> out [t, D] (FP8 when loaded so).
    /// Prefill (t > 8) with two-term NVFP4 kind `kind`: dequantize it into its BF16 staging slot, return the slot.
    fn proj_dq(&self, lw: &LayerW, kind: usize, n: usize, k: usize) -> Result<u64, String> {
        let base = self.rt.region_ptr(crate::engine::PROJ_DQ);
        let off: u64 = (0..kind).map(|j| { let (_, _, nn, kk) = self.rt.proj_fp8[0][j]; crate::arena::align_up(nn * kk * 2, 256) }).sum();
        let dst = base + off;
        let (w, sc) = lw.p8[kind];
        let (n_, k_) = (n as i32, k as i32);
        let blocks = (n * k / 16) as u32;
        launch!(self.k.f_dq_nv4x2_bf16, Dim::new((blocks.div_ceil(256), 1, 1), 256, 0), self.stream(); w, sc, n_, k_, dst)
            .map_err(|e| e.to_string())?;
        Ok(dst)
    }
    fn proj_wo(&self, lw: &LayerW, x: u64, t: usize, out: u64) -> Result<(), String> {
        if lw.p8[6].0 != 0 {
            if self.modes.projections != Arith::Fast { return Err("Arith::Exact projections are unavailable with FP8 attention projections (INKLING_FP8_PROJ=0)".into()); }
            if t > self.decode_family_rows && self.rt.proj_fmt[6] == crate::engine::PROJ_NV4X2_FMT && !env_on_default_off("INKLING_PROJ_NV4X2_WIDE") {
                let w = self.proj_dq(lw, 6, D, 3072)?;
                return self.proj(x, 3072, w, D, 3072, t, out, D as i64, 0);
            }
            return self.proj_segs8(&[(x, 3072, lw.p8[6], D, out, D as i64)], 3072, t, self.rt.proj_fmt[6] == crate::engine::PROJ_NV4X2_FMT);
        }
        self.proj(x, 3072, lw.wo, D, 3072, t, out, D as i64, 0)
    }
    fn attn_res(&self, blocks: &[u64], last: u64, addend: u64, q: u64, qn: usize, t: usize, norm: u64, out: u64) -> Result<(), String> {
        let mut src = ResSrc { nb: blocks.len() as i32, last, addend, stride: D as i64, ..Default::default() };
        assert!(blocks.len() <= 8);
        src.blocks[..blocks.len()].copy_from_slice(blocks);
        let (qn_, t_) = (qn as i32, t as i32);
        let (ne, e) = (1e-6f32, 1e-6f32);
        let f = match (&self.dk, self.modes.small_ops) {
            (Some(dk), Arith::Fast) => dk.attn_res,
            _ => self.k.attn_res,
        };
        if let (Some(dk), Arith::Fast) = (&self.dk, self.modes.small_ops) {
            if t <= c8_max_rows() && env_on("INKLING_AR_C8") {
                return launch_small!(dk.attn_res_c8, Dim::new((8, t as u32, 1), 288, 0), self.stream(); src, q, qn_, t_, norm, ne, e, out)
                    .map_err(|e| e.to_string());
            }
            return launch_small!(f, Dim::new((t as u32, 1, 1), 256, 0), self.stream(); src, q, qn_, t_, norm, ne, e, out)
                .map_err(|e| e.to_string());
        }
        launch!(f, Dim::new((t as u32, 1, 1), 256, 0), self.stream(); src, q, qn_, t_, norm, ne, e, out)
            .map_err(|e| e.to_string())
    }
    fn ew(&self, n: usize) -> Dim {
        Dim::new((n.div_ceil(256) as u32, 1, 1), 256, 0)
    }

    // ---------------------------------------------------------------- the forward of one chunk
    /// Extra resident GPU bytes owned by optional DSpark feature capture, outside the arena.
    pub fn dspark_feature_bytes(&self) -> usize {
        self.dspark_storage.as_ref().map_or(0, |buffer| buffer.bytes)
    }

    /// Explicit GPU scratch outside the target arena (18,432 bytes per row). Zero releases
    /// it. Repeating a capacity reuses the allocation. An ordinary engine allocates none.
    pub fn set_dspark_feature_capacity(&mut self, rows: usize) -> Result<(), String> {
        self.ensure_idle()?;
        if rows > self.t_max { return Err("DSpark feature capacity exceeds engine t_max".into()); }
        let bytes = rows.checked_mul(DSPARK_ROW_BYTES).ok_or("DSpark feature size overflow")?;
        if self.dspark_feature_bytes() != bytes {
            // A consumer may have queued more work on the feature stream after publication.
            if self.dspark_storage.is_some() { self.stream().synchronize().map_err(|e| e.to_string())?; }
            self.dspark_storage = if rows == 0 { None } else {
                Some(cuda::DeviceBuffer::alloc(bytes).map_err(|e| e.to_string())?)
            };
        }
        Ok(())
    }

    /// Eager forward plus four same-stream device feature copies. Only a successfully
    /// committed call returns a view. No address or published length is cached across calls.
    pub fn forward_with_dspark_features(&mut self, ids: &[u32], logit_rows: usize,
        pol: &mut dyn EvictionPolicy) -> Result<(Vec<u32>, DSparkFeatureRows<'_>), String> {
        self.last_forward_may_write_logits = false;
        self.preflight_dspark_features(ids.len())?;
        let buf = self.dspark_storage.as_ref().unwrap();
        let dst = DSparkDestination { ptr: buf.ptr, bytes: buf.bytes };
        let start = self.kv.n;
        let result = self.forward_impl(ids, logit_rows, &mut None, pol, Some(dst))?;
        Ok((result, DSparkFeatureRows {
            storage: self.dspark_storage.as_ref().unwrap(), stream: self.stream(), start, rows: ids.len(),
        }))
    }

    /// Forward one sampled verification block (anchor + draft) and score each row. The
    /// Session publishes captured features after it trims any rejected suffix. Both the
    /// host oracle and the fused/unfused device verifier use this same target forward.
    pub fn forward_sampled_verify(&mut self, ids: &[u32], capture_features: bool,
        pol: &mut dyn EvictionPolicy) -> Result<Vec<u32>, String> {
        self.decode_family_rows = sampled_verify_family_max();
        let result = if capture_features {
            self.forward_with_dspark_features(ids, ids.len(), pol).map(|(argmax, _)| argmax)
        } else {
            self.forward(ids, ids.len(), &mut None, pol)
        };
        self.decode_family_rows = DEFAULT_DECODE_ROWS;
        // An error before scoring can leave a fused decision unconsumed.
        #[cfg(feature = "dspark")]
        { self.dspark_tail = None; }
        result
    }

    /// Validate capture before a Session verification transaction can mutate target state.
    pub(crate) fn preflight_dspark_features(&self, rows: usize) -> Result<(), String> {
        self.ensure_idle()?;
        if self.visits != visits() || self.loaded.iter().any(|&loaded| !loaded) {
            return Err("DSpark features require the complete 48-visit target model".into());
        }
        let buf = self.dspark_storage.as_ref().ok_or("reserve DSpark feature capacity first")?;
        if rows == 0 || rows > buf.bytes / DSPARK_ROW_BYTES {
            return Err("DSpark feature row capacity exceeded".into());
        }
        Ok(())
    }

    /// Internal handoff immediately after a successful feature forward and optional suffix
    /// truncation (Session transaction only).
    pub(crate) fn retained_dspark_features(&self, start: u64, rows: usize) -> DSparkFeatureRows<'_> {
        let storage = self.dspark_storage.as_ref().expect("capture preflight retained its allocation");
        assert!(rows > 0 && rows <= storage.bytes / DSPARK_ROW_BYTES);
        assert_eq!(start.checked_add(rows as u64), Some(self.kv.n));
        DSparkFeatureRows { storage, stream: self.stream(), start, rows }
    }

    /// Forward `ids` (T <= t_max) at the session's current length; commits the state. Returns the
    /// argmax token of each of the last `logit_rows` positions (logits are left in the logits
    /// buffer, see `logits_host`).
    pub fn forward(&mut self, ids: &[u32], logit_rows: usize, probe: &mut Option<&mut dyn Probe>, pol: &mut dyn EvictionPolicy) -> Result<Vec<u32>, String> {
        self.forward_impl(ids, logit_rows, probe, pol, None)
    }
    fn forward_impl(&mut self, ids: &[u32], logit_rows: usize, probe: &mut Option<&mut dyn Probe>,
        pol: &mut dyn EvictionPolicy, features: Option<DSparkDestination>) -> Result<Vec<u32>, String> {
        self.last_forward_may_write_logits = false;
        let t = ids.len();
        STEP_ROWS.store(t, std::sync::atomic::Ordering::Relaxed);
        let hp0 = std::time::Instant::now();
        self.ensure_idle()?;
        // Feature far-repair (experiment builds only) uses an embedding-noise probe for its one-ulp yardstick.
        if self.image_identity.is_some() && probe.is_some() && !cfg!(feature = "far-repair") {
            return Err("persistent image Engine rejects mutable forward probes".into());
        }
        validate_forward_request(ids, self.kv.n, self.cfg.capacity.min(self.kv.cfg.capacity), self.t_max.min(self.cfg.t_max as usize), logit_rows)?;
        if self.kv.n >= 512_000 {
            self.check_vram_margin()?;
        }
        let use_graph = self.execution_graph_policy(probe.is_some())?;
        #[cfg(feature = "joint-checkpoint")]
        self.checkpoint_append_pressure(t as u64)?;
        #[cfg(feature = "joint-fp8")]
        self.arm_joint_live_if_needed()?;
        #[cfg(feature = "joint-fp8")]
        let use_graph = if self.joint.is_some() {
            self.prepare_joint_forward(t)?;
            use_graph && !self.joint.as_ref().unwrap().wide_active
        } else { use_graph };
        let hp1 = std::time::Instant::now();
        if self.exact_kv.as_ref().is_some_and(|x| x.adapt.is_some()) { self.exact_kv_adapt_check(false)?; }
        if self.far_global_kv.is_some() { self.seal_far_history(t as u64, pol)?; }
        #[cfg(feature = "far-repair")]
        if self.fused_auto.is_some() { self.fused_repair_maintain(t as u64)?; }
        // the exact question repair (17..=512 rows) streams FP8 originals and synchronizes: never inside a capture
        #[cfg(feature = "far-repair")]
        let use_graph = use_graph && !(t > 16 && t <= crate::far_repair::QUESTION_MAX_ROWS
            && self.far_repair.borrow().as_ref().is_some_and(|f| f.enabled && f.question_k > 0));
        if let Some(oracle) = self.oracle.get_mut().as_mut() { oracle.begin(self.kv.n, t)?; }
        // An owned snapshot releases the RefCell borrow before Elastic mutates owners. Caller
        // policy is used only without residency; attached cache owners need the manager's policy.
        let mut residency_policy = self.residency.borrow().as_ref().map(|m| m.eviction_policy());
        let h0 = std::time::Instant::now();
        let append = self.kv.begin_append(t as u64,
            residency_policy.as_mut().map(|p| p as &mut dyn EvictionPolicy).unwrap_or(pol))
            .map(|plan| plan.moves.clone()).map_err(|e| e.to_string());
        let moves = match append {
            Ok(moves) => moves,
            Err(e) => return Err(self.abort_append(e)),
        };
        if !moves.is_empty() && self.far_global_kv.is_some() { self.record_far_peak(); }
        if let Err(e) = self.apply_residency_boundary(&moves) {
            return Err(self.abort_append(e));
        }
        #[cfg(feature = "joint-fp8")]
        if self.joint.as_ref().is_some_and(|j| j.wide_active) {
            if let Err(e) = self.publish_joint_wide_table() { return Err(self.abort_append(e)); }
        }
        self.host_add(0, h0);
        let hp2 = std::time::Instant::now();
        let n0 = self.kv.n;
        #[cfg(feature = "placement-bench")]
        if let Some(trace) = &self.route_traffic {
            let result = trace.borrow_mut().begin(n0, ids, self.residency.borrow().as_ref());
            if let Err(e) = result { return Err(self.abort_append(e)); }
        }
        let r = if use_graph {
            self.forward_graph(ids, n0, logit_rows, features)
        } else {
            self.forward_inner(ids, n0, logit_rows, probe, false, features)
        };
        let output = match r { Ok(output) => output, Err(e) => return Err(self.abort_append(e)) };
        #[cfg(feature = "placement-bench")]
        if let Some(trace) = &self.route_traffic {
            let result = trace.borrow_mut().finish();
            if let Err(e) = result { return Err(self.abort_append(e)); }
        }
        let oracle_ready = self.oracle.borrow().as_ref().map(|o| o.ready()).unwrap_or(Ok(()));
        if let Err(e) = oracle_ready { return Err(self.abort_append(e)); }
        let hp3 = std::time::Instant::now();
        let h0 = std::time::Instant::now();
        if let Err(e) = self.commit(t, n0) {
            // Commit may already have copied some ring rows or consumed plan. Cancellation alone
            // cannot prove their restoration; retain backing and reject every subsequent forward.
            self.poison_execution();
            return Err(self.abort_append(format!("commit failed: {e}; Engine poisoned")));
        }
        // Infallible logical publication, after the fallible device/ring commit succeeded.
        if let Some(a) = self.exact_kv.as_mut().and_then(|x| x.adapt.as_mut()) {
            a.turn.committed();
        }
        if let Some(oracle) = self.oracle.get_mut().as_mut() { oracle.publish(); }
        if let Some(far) = self.far_global_kv.as_mut() {
            far.stats.last_query_start = n0;
            far.stats.last_query_rows = t as u64;
            far.stats.last_query_far_rows = self.kv.far_rows();
        }
        self.host_add(4, h0);
        if t == 1 && std::env::var_os("INKLING_HOST_PROF").is_some() {
            let us = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e6;
            let hp4 = std::time::Instant::now();
            let fl = self.first_launch.get().map(|f| us(hp2, f)).unwrap_or(-1.0);
            eprintln!("HOST_PROF us: checks {:.1} begin_append {:.1} forward {:.1} (first segment launched after {:.1}) commit {:.1}", us(hp0, hp1), us(hp1, hp2), us(hp2, hp3), fl, us(hp3, hp4));
        }
        Ok(output)
    }
    fn host_add(&self, i: usize, since: std::time::Instant) {
        let mut h = self.host_times.get();
        h[i] += since.elapsed().as_secs_f64();
        self.host_times.set(h);
    }

    fn commit(&mut self, t: usize, n0: u64) -> Result<(), String> {
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let base = self.rt.arena.ptr;
        let (sw, sc, sh) = (self.s.stage_swa - base, self.s.stage_conv - base, self.s.stage_head - base);
        let swa_plan = self.swa_stage_plan.clone();
        let conv_plan = self.conv_stage_plan.clone();
        let staged = move |_k: usize, r: usize, s: usize, j: u64| -> Loc {
            match r {
                0 => Loc::dev(sw + swa_plan.committed_row(s, t, j as usize)),
                1 => Loc::dev(sc + conv_plan.committed_row(s, t, j as usize)),
                _ => Loc::dev(sh + j * D as u64 * 2),
            }
        };
        // in-place rings (T <= R): the step kept its rows in staging; put them into the slots now
        let in_place = self.kv.plan.as_ref().unwrap().in_place[0].clone();
        let mut ops = Vec::new();
        for (ri, &ip) in in_place.iter().enumerate() {
            if !ip {
                continue;
            }
            let ring = &self.kv.kinds[0].rings[ri];
            for (s, &rb) in ring.spec.row_bytes.iter().enumerate() {
                for j in 0..t as u64 {
                    ops.push(crate::mem::CopyOp { dst: Loc::dev(ring.slot_off(s, n0 + j)), src: staged(0, ri, s, j), bytes: rb });
                }
            }
        }
        self.kv.mem.copy(&ops)?;
        self.kv.commit(&staged)
    }

    /// Chunk (keys per CTA) of the scanm global scan: about 64-128 chunks per KV head, at most 4096 keys
    /// (measured best at 262k and ~950k, multirow-scan-kernel), a multiple of the kernel's stage, and few enough
    /// partials for the a_part / a_gpart scratch sized for 24 columns per 1024 keys of capacity.
    /// Partial-scratch capacities of the scan (a_part rows of 130 floats, a_gpart rows), as scanm_chunk sizes them.
    fn single_wide_scan(&self, n0: u64, t: usize, wide_verify: bool) -> Option<(ScanMK, usize)> {
        if !wide_verify || !scan16_one() { return None; }
        let km = self.k.a_scanm_u.iter().find(|k| 8 * k.nt >= 3 * t).copied()?;
        let ch = self.scanm_chunk(n0 as usize + 8, 8, 64);
        let keys = n0 as usize + t;
        let (pc, gc) = self.scanm_caps();
        (ch == self.scanm_chunk(n0 as usize + 16, 8, 64)
            && keys.div_ceil(ch) * 3 * t <= pc
            && keys.div_ceil(ch).div_ceil(32) * 3 * t <= gc).then_some((km, ch))
    }

    fn ordinary_verify_scan(&self, t: usize, short: bool) -> Option<ScanMK> {
        let pick = if short { self.k.a_scanm_short.iter().find(|k| 8 * k.nt >= 3 * t) } else { None };
        pick.or_else(|| self.k.a_scanm.iter().find(|k| 8 * k.nt >= 3 * t)).copied()
    }

    fn launch_verify_scan(&self, km: ScanMK, x: AttnExt, q: u64, bias: u64, p0: i32, nq: i32,
        chunk: i32, partials: u64, nchunks: u32) -> Result<(), String> {
        #[cfg(feature = "joint-fp8")]
        if let Some(joint) = self.joint.as_ref().filter(|j| j.use_packed) {
            return joint.scan.launch(km.nt, km.sk, km.threads, km.smem, x, q, bias, p0, nq,
                chunk, partials, nchunks, self.stream());
        }
        launch!(km.f, Dim { grid: (8,nchunks,1), block: (km.threads,1,1), smem: km.smem }, self.stream();
            x, q, bias, p0, nq, chunk, partials).map_err(|e| e.to_string())
    }
    fn scanm_caps(&self) -> (usize, usize) {
        let cap = part_keys(self.cfg.capacity);
        ((cap.div_ceil(1024) + 1) * 24, (cap.div_ceil(1024 * 32) + 1) * 24)
    }
    fn scanm_chunk(&self, keys: usize, t: usize, sk: usize) -> usize {
        let (part_cap, gpart_cap) = self.scanm_caps();
        // one n-tile (1-2 rows): ~128 chunks per head; more columns: ~64 (both measured best at 262k fp8 and ~950k)
        let per = if t <= 2 { 128 } else { 64 };
        let mut ch = keys.div_ceil(per).div_ceil(sk).max(1) * sk;
        static CHMAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        // task verify-row-cost: chunks of up to 8192 keys for 3+ rows above 512k keys (fewer partials and CTAs at ~1M:
        // mscan ~950k n3u 8 rows 1.196 -> 1.169 ms per visit). Up to 512k and for 1-2 rows the 4096 cap stays, so those
        // steps keep main's chunking (and bits).
        let chmax = *CHMAX.get_or_init(|| std::env::var("INKLING_SCANM_CHMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        let chmax = if chmax > 0 { chmax } else if t <= 2 || keys <= 524_288 { 4096 } else { 8192 };
        ch = ch.min(chmax).max(sk);
        while keys.div_ceil(ch) * 3 * t > part_cap || keys.div_ceil(ch).div_ceil(32) * 3 * t > gpart_cap { ch *= 2; }
        ch
    }
    fn sync_probe(&self, probe: &mut Option<&mut dyn Probe>, name: &str, visit: Option<usize>, ptr: u64, shape: &[usize], dt: DT) -> Result<(), String> {
        if let Some(p) = probe.as_deref_mut() {
            self.stream().synchronize().map_err(|e| e.to_string())?;
            p.point(name, visit, &DevTensor { ptr, shape: shape.to_vec(), dt });
        }
        Ok(())
    }

    /// The step as one graph: capture the launches, update (or instantiate) the executable graph,
    /// launch it, read the argmax.
    fn forward_graph(&mut self, ids: &[u32], n0: u64, logit_rows: usize, features: Option<DSparkDestination>) -> Result<Vec<u32>, String> {
        let rows = logit_rows;
        crate::cuda::prof::step_begin();
        let h0 = std::time::Instant::now();
        self.stream().begin_capture().map_err(|e| e.to_string())?;
        let r = self.forward_inner(ids, n0, logit_rows, &mut None, true, features);
        let rj = self.l2pf_join();
        let g = self.stream().end_capture_graph().map_err(|e| e.to_string())?;
        rj?;
        r?;
        self.host_add(1, h0);
        let h0 = std::time::Instant::now();
        self.last_forward_may_write_logits = rows != 0;
        self.launch_segment(self.graph_segs.get(), ids.len(), &g)?;
        self.host_add(2, h0);
        let h0 = std::time::Instant::now();
        self.stream().synchronize().map_err(|e| e.to_string())?;
        self.host_add(3, h0);
        crate::cuda::prof::step_end();
        let mut am = vec![0u8; rows * 4];
        cuda::memcpy_dtoh(&mut am, self.s.argmax).map_err(|e| e.to_string())?;
        Ok(am.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Update (or instantiate) the executable graph of step segment `seg` from `g` and launch it.
    fn launch_segment(&self, seg: usize, t: usize, g: &cuda::Graph) -> Result<(), String> {
        let mut ges = self.graph_exec.borrow_mut();
        if ges.len() <= seg { ges.resize_with(seg + 1, || None); }
        let ge = &mut ges[seg];
        let (mut up, mut inst) = self.graph_stats.get();
        let reuse = matches!(ge.as_ref(), Some((n, e)) if *n == t && e.update(g));
        if reuse {
            up += 1;
        } else {
            *ge = Some((t, cuda::GraphExec::instantiate(g).map_err(|e| e.to_string())?));
            inst += 1;
        }
        self.graph_stats.set((up, inst));
        if seg == 0 { self.first_launch.set(Some(std::time::Instant::now())); }
        ge.as_ref().unwrap().1.launch(self.stream()).map_err(|e| e.to_string())
    }

    /// While capturing a step: close the graph of the visits so far, launch it, and continue
    /// capturing, so the host records the rest of the step while the GPU runs the first part.
    fn graph_cut(&self, seg: usize, t: usize) -> Result<(), String> {
        self.l2pf_join()?;
        let g = self.stream().end_capture_graph().map_err(|e| e.to_string())?;
        self.launch_segment(seg, t, &g)?;
        drop(g);
        self.stream().begin_capture().map_err(|e| e.to_string())
    }

    fn forward_inner(&mut self, ids: &[u32], n0: u64, logit_rows: usize, probe: &mut Option<&mut dyn Probe>,
        capturing: bool, features: Option<DSparkDestination>) -> Result<Vec<u32>, String> {
        // Also defend this internal entry point; outer forward ran the same checks before plan.
        validate_forward_request(ids, n0, self.cfg.capacity.min(self.kv.cfg.capacity), self.t_max.min(self.cfg.t_max as usize), logit_rows)?;
        let graph_allowed = self.execution_graph_policy(probe.is_some())?;
        if capturing && !graph_allowed {
            return Err("graph capture is not permitted for current residency/probe policy".into());
        }
        let t = ids.len();
        let td = t * D;
        // ---- embedding: host row gather -> device -> rms_norm(embed_norm) -> stack block 0
        self.mark(C_IO);
        self.need(self.modes.small_ops, "small ops")?;
        {
            let src = self.embed_host.as_slice();
            let dst = unsafe { std::slice::from_raw_parts_mut(self.embed_stage.as_ptr(), t * D * 2) };
            for (i, &id) in ids.iter().enumerate() {
                dst[i * D * 2..(i + 1) * D * 2].copy_from_slice(&src[id as usize * D * 2..(id as usize + 1) * D * 2]);
            }
            unsafe { cuda::memcpy_htod_async(self.s.embed_rows, self.embed_stage.as_ptr(), t * D * 2, self.stream()) }.map_err(|e| e.to_string())?;
        }
        let mut free: Vec<u64> = self.s.blocks.iter().rev().cloned().collect();
        let mut stack: Vec<u64> = vec![free.pop().unwrap()];
        self.rmsnorm(self.s.embed_rows, 0, D as i64, self.embed_norm, EPS, stack[0], D as i64, t, D as i32)?;
        self.sync_probe(probe, "embed", None, stack[0], &[t, D], DT::Bf16)?;

        let mut nb = 0usize;
        // inputs: (ptr, Q, is_f32) or none
        let mut inputs: Option<(u64, usize, bool)> = None;
        let mut in_sel = 0usize;
        let mut bank: Option<[u64; 2]> = None;
        let mut msg_precomputed = false;
        let (mut prelude_blocks, mut prelude_partial) = (0usize, 0u64);
        let mut prelude_dests_ready = false;
        let visits = self.visits.clone();
        self.graph_segs.set(0);
        let cuts = graph_cuts();
        for (n, vis) in visits.iter().enumerate() {
            if capturing && cuts.contains(&n) {
                let seg = self.graph_segs.get();
                self.graph_cut(seg, t)?;
                self.graph_segs.set(seg + 1);
            }
            let (i, p) = (vis.layer, vis.pass);
            if i == 6 && p == 0 {
                prelude_blocks = nb;
                prelude_partial = stack[nb]; // never written again (layer 6 opens a new block)
            } else if i == 6 {
                // restart from the prelude; the previous pass's two blocks become the bank
                let nbk = [stack[prelude_blocks + 1], stack[prelude_blocks + 2]];
                if let Some(old) = bank.replace(nbk) {
                    free.extend(old);
                }
                for &blk in &stack[prelude_blocks + 3..] {
                    free.push(blk);
                }
                stack.truncate(prelude_blocks);
                stack.push(prelude_partial);
                nb = prelude_blocks;
                if !prelude_dests_ready {
                    self.mark(C_SMALL);
                    let (q, qn) = self.attn_q[6];
                    self.attn_res(&stack[..nb], prelude_partial, 0, q, qn, t, 0, self.s.dests)?;
                    prelude_dests_ready = true;
                }
                inputs = Some((self.s.dests, 1, true));
                msg_precomputed = false;
            }
            if let Some(dst) = features {
                if let Some(tap) = DSPARK_TAPS.iter().position(|&v| v == n) {
                    dst.capture(tap, stack[nb], t, self.stream())?;
                }
            }
            let (next_q, next_qn, next_norm, next_msg) = if n + 1 == visits.len() {
                (self.out_q, 1usize, Some([self.final_norm; 3]), None)
            } else {
                let nv = visits[n + 1];
                let (q, qn) = self.attn_q[nv.layer];
                let nm = if nv.pass > 0 && nv.layer != 6 {
                    bank.map(|bk| (bk, self.msg_q[nv.layer]))
                } else {
                    None
                };
                (q, qn, if nv.pass > 0 { None } else { Some(self.lw[nv.layer].attn_norm) }, nm)
            };
            let next_buf = self.s.inputs[in_sel];
            in_sel ^= 1;
            let (new_nb, out_f32, did_precompute_msg) = self.run_visit(
                vis, &mut stack, &mut free, nb, inputs, if p > 0 { bank } else { None }, msg_precomputed,
                next_q, next_qn, next_norm, next_buf, next_msg, n0, t, probe,
            )?;
            msg_precomputed = did_precompute_msg;
            // Every source-mutating probe and conv/attention reader is complete
            // or ordered before us on the main stream. Keep tails private until commit.
            self.retain_visit_tails(vis, t)?;
            if vis.global {
                if let Some(oracle) = self.oracle.borrow_mut().as_mut() { oracle.capture(vis.stream, self.stream())?; }
            }
            nb = new_nb;
            inputs = Some((next_buf, next_qn, out_f32));
        }
        self.l2pf_join()?;
        // final hidden = inputs[0] (bf16, normed by `norm`) -> head staging, logits
        let (fh, _, _) = inputs.unwrap();
        if let Some(dst) = features { dst.capture(3, fh, t, self.stream())?; }
        cuda::memcpy_dtod_async(self.s.stage_head, fh, td * 2, self.stream()).map_err(|e| e.to_string())?;
        self.sync_probe(probe, "final_hidden", None, self.s.stage_head, &[t, D], DT::Bf16)?;
        let rows = logit_rows;
        let first = t - rows;
        self.mark(C_UNEMBED);
        self.need(self.modes.unembedding, "unembedding")?;
        if !capturing { self.last_forward_may_write_logits = rows != 0; }
        self.unembed_logits(self.s.stage_head + (first * D * 2) as u64, rows)?;
        let nl = rows * VOCAB;
        let cap = 30.0f32;
        let nl_ = nl as i64;
        launch!(self.k.softcap, self.ew(nl), self.stream(); self.s.logits, nl_, cap).map_err(|e| e.to_string())?;
        self.sync_probe(probe, "logits", None, self.s.logits, &[rows, VOCAB], DT::F32)?;
        let v_ = VOCAB as i32;
        self.mark(C_IO);
        match (&self.dk, self.modes.small_ops) {
            (Some(dk), Arith::Fast) if env_on("INKLING_ARGMAX_WIDE") => {
                let (pv, pi) = (self.s.am_part, self.s.am_part + (LOGIT_ROWS * 64 * 4) as u64);
                launch!(dk.argmax_wide, Dim::new((64, rows as u32, 1), 256, 0), self.stream(); self.s.logits, v_, self.s.argmax, pv, pi, self.s.am_ctr)
                    .map_err(|e| e.to_string())?;
            }
            _ => launch!(self.k.argmax, Dim::new((rows as u32, 1, 1), 256, 0), self.stream(); self.s.logits, v_, self.s.argmax).map_err(|e| e.to_string())?,
        }
        #[cfg(feature = "dspark")]
        if let Some(tail) = self.dspark_tail.take() {
            // only the verify forward it was armed for: same frontier, all rows scored, a block of <= LOGIT_ROWS (16)
            if tail.n0 == n0 && rows == t && (1..=LOGIT_ROWS).contains(&t) { tail.enqueue(self.stream(), self.s.logits, rows, VOCAB, n0)?; }
        }
        self.mark(C_IO);
        if capturing {
            return Ok(vec![]);
        }
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let mut am = vec![0u8; rows * 4];
        cuda::memcpy_dtoh(&mut am, self.s.argmax).map_err(|e| e.to_string())?;
        let _ = first;
        Ok(am.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Timing helper: advance the session to `n` positions without computing (extents opened and
    /// zeroed, rings zero), so a step can be timed at any depth without the prefill.
    pub fn fake_fill(&mut self, n: u64) -> Result<(), String> {
        self.reject_oracle_state_api("synthetic fill")?;
        if self.far_global_kv.is_some() { return Err("far NVFP4 requires a real FP8 source; fake_fill is unsupported".into()); }
        self.ensure_idle()?;
        if self.image_identity.is_some() { return Err("persistent image Engine rejects synthetic state".into()); }
        if self.residency.get_mut().is_some() {
            return Err("fake_fill is unsupported while residency is attached; use real forward".into());
        }
        if n > self.cfg.capacity.min(self.kv.cfg.capacity) || n > MODEL_CONTEXT_TOKENS {
            return Err("CAPACITY_EXCEEDED: fake_fill exceeds configured/model context capacity".into());
        }
        self.kv.reset()?;
        while self.kv.n < n {
            let t = (n - self.kv.n).min(64);
            self.kv.begin_append(t, &mut NoEviction).map_err(|e| e.to_string())?;
            self.kv.commit(&|_, _, _, _| Loc::dev(0))?;
        }
        for h in &self.kv.kinds[0].log {
            cuda::memset_d8_async(self.rt.arena.ptr + h.ext.units.offset, 0, h.ext.units.bytes as usize, self.stream()).map_err(|e| e.to_string())?;
        }
        self.stream().synchronize().map_err(|e| e.to_string())
    }

    /// Final hidden rows of the last forward (bf16 bits, [T, D]).
    pub fn final_hidden_host(&self, t: usize) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; t * D * 2];
        cuda::memcpy_dtoh(&mut b, self.s.stage_head).map_err(|e| e.to_string())?;
        Ok(b)
    }

    /// Recompute the logits of the last computed position from the head ring (no transformer
    /// work: the output head only). Returns the argmax; logits row 0 holds the logits.
    pub fn head_logits(&mut self) -> Result<u32, String> {
        self.execution_graph_policy(true)?;
        let n = self.kv.n;
        if n == 0 {
            return Err("empty session has no next logits".into());
        }
        let result = self.head_logits_impl(n);
        if result.is_err() { self.poison_execution(); }
        result
    }

    fn head_logits_impl(&mut self, n: u64) -> Result<u32, String> {
        let src = self.rt.arena.ptr + self.kv.kinds[0].rings[2].slot_off(0, n - 1);
        cuda::memcpy_dtod_async(self.s.stage_head, src, D * 2, self.stream()).map_err(|e| e.to_string())?;
        self.unembed_logits(self.s.stage_head, 1)?;
        let (nl, cap, v_) = (VOCAB as i64, 30.0f32, VOCAB as i32);
        launch!(self.k.softcap, self.ew(VOCAB), self.stream(); self.s.logits, nl, cap).map_err(|e| e.to_string())?;
        launch!(self.k.argmax, Dim::new((1, 1, 1), 256, 0), self.stream(); self.s.logits, v_, self.s.argmax).map_err(|e| e.to_string())?;
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let mut am = [0u8; 4];
        cuda::memcpy_dtoh(&mut am, self.s.argmax).map_err(|e| e.to_string())?;
        Ok(u32::from_le_bytes(am))
    }

    fn unembed_logits(&self, x: u64, rows: usize) -> Result<(), String> {
        if rows == 0 { return Ok(()); }
        if self.target_fp8_unembed && self.modes.unembedding == Arith::Fast {
            if let Some((w8, sc)) = self.unembed_fp8 {
                let (xs, os) = (D as i64, VOCAB as i64);
                let (n_, k_, t_, mode) = (VOCAB as i32, D as i32, rows as i32, 1i32);
                return launch_pdl!(
                    self.k.f_linear_fp8_tc1,
                    Dim::new((VOCAB.div_ceil(16) as u32, rows.div_ceil(8) as u32, 1), 256, 0),
                    self.stream();
                    x, xs, w8, sc, n_, k_, t_, self.s.logits, os, mode
                ).map_err(|e| e.to_string());
            }
        }
        if self.unembed == 0 {
            return Err("Arith::Exact unembedding is unavailable when INKLING_FP8_UNEMBED=1".into());
        }
        self.linear_m(self.modes.unembedding, x, D as i64, self.unembed, VOCAB, D, rows, self.s.logits, VOCAB as i64, 1)
    }

    /// Evaluate unembedding + softcap(30.0) on up to LOGIT_ROWS bf16 hidden rows [rows, D] -> f32 logits [rows, VOCAB].
    pub fn eval_unembed_rows(&self, hidden_bf16: &[u16], rows: usize) -> Result<Vec<f32>, String> {
        assert!(rows <= LOGIT_ROWS && hidden_bf16.len() == rows * D);
        let bytes = unsafe { std::slice::from_raw_parts(hidden_bf16.as_ptr() as *const u8, rows * D * 2) };
        cuda::memcpy_htod(self.s.stage_head, bytes).map_err(|e| e.to_string())?;
        self.unembed_logits(self.s.stage_head, rows)?;
        let (nl, cap) = ((rows * VOCAB) as i64, 30.0f32);
        launch!(self.k.softcap, self.ew(rows * VOCAB), self.stream(); self.s.logits, nl, cap).map_err(|e| e.to_string())?;
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let mut out = vec![0.0f32; rows * VOCAB];
        let ob = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        cuda::memcpy_dtoh(ob, self.s.logits).map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// FNV-1a digest of every byte of state a kernel reads at the current length: global rows
    /// [0, n) of every stream through the table, and every ring's last `keep` positions.
    pub fn state_digest(&mut self) -> Result<u64, String> {
        self.ensure_idle()?;
        let n = self.kv.n;
        let mut h: u64 = 0xcbf29ce484222325;
        let mut eat = |b: &[u8]| {
            for x in b {
                h ^= *x as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        let e = self.cfg.e;
        for i in 0..n.div_ceil(e) as usize {
            if self.oracle.borrow().is_some() {
                let start = i as u64 * e;
                let rows = (n - start).min(e) as usize;
                for visit in GLOBAL_VISITS { let (k,v) = self.global_kv_host(visit as usize, start, rows)?; eat(&k); eat(&v); }
                continue;
            }
            let ext = self.kv.kinds[0].log[i].ext.clone();
            let rows = (n - i as u64 * e).min(e);
            if ext.dtype == ExtentFormat::JointFp8 {
                eat(&self.kv.joint_raw_extent(i)?);
                continue;
            }
            for s in 0..ext.streams {
                for kv in 0..2 {
                    let mut b = vec![0u8; (rows * ext.row_bytes) as usize];
                    cuda::memcpy_dtoh(&mut b, self.rt.arena.ptr + ext.row_off(s, kv, 0)).map_err(|e| e.to_string())?;
                    eat(&b);
                }
            }
        }
        for r in 0..self.kv.kinds[0].rings.len() {
            let ring = &self.kv.kinds[0].rings[r];
            let keep = ring.spec.keep as u64;
            for (si, &rb) in ring.spec.row_bytes.iter().enumerate() {
                for x in n.saturating_sub(keep)..n {
                    let mut b = vec![0u8; rb as usize];
                    cuda::memcpy_dtoh(&mut b, self.rt.arena.ptr + ring.slot_off(si, x)).map_err(|e| e.to_string())?;
                    eat(&b);
                }
            }
        }
        Ok(h)
    }

    /// Copy the logits of the last forward (rows x VOCAB fp32) to the host.
    /// Gumbel-max sample of logits row `row` of the last forward at temperature `t` with the per-position
    /// key (Session's formula), computed on the device: one u32 comes back instead of the logit row.
    /// None when the fast decode kernels are not loaded (the caller samples on the host).
    pub fn sample_device(&self, row: usize, t: f32, key: u64) -> Result<Option<u32>, String> {
        let dk = match (&self.dk, self.modes.small_ops) {
            (Some(dk), Arith::Fast) if row < LOGIT_ROWS && env_on("INKLING_DEVICE_SAMPLE") => dk,
            _ => return Ok(None),
        };
        let x = self.s.logits + (row * VOCAB * 4) as u64;
        let v_ = VOCAB as i32;
        let (pv, pi, out) = (self.s.am_part, self.s.am_part + (64 * 8) as u64, self.s.argmax + 63 * 4);
        let ctr = self.s.am_ctr + (LOGIT_ROWS * 4) as u64;
        launch!(dk.sample_gumbel, Dim::new((64, 1, 1), 256, 0), self.stream(); x, v_, t, key, out, pv, pi, ctr)
            .map_err(|e| e.to_string())?;
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let mut b = [0u8; 4];
        cuda::memcpy_dtoh(&mut b, out).map_err(|e| e.to_string())?;
        Ok(Some(u32::from_le_bytes(b)))
    }

    pub fn logits_host(&self, rows: usize) -> Result<Vec<f32>, String> {
        let mut b = vec![0u8; rows * VOCAB * 4];
        cuda::memcpy_dtoh(&mut b, self.s.logits).map_err(|e| e.to_string())?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn conv_stage(&self, visit: usize, s: usize, t: usize) -> u64 {
        self.conv_stage_plan.current(self.s.stage_conv, self.s.work_conv, visit, s, t)
    }
    fn retain_visit_tails(&self, visit: &Visit, t: usize) -> Result<(), String> {
        for stream in 0..4 {
            if let Some((src, dst, bytes)) = self.conv_stage_plan.retention_copy(visit.index, stream, t) {
                cuda::memcpy_dtod_async(self.s.stage_conv + dst, self.s.work_conv + src, bytes, self.stream())
                    .map_err(|e| e.to_string())?;
            }
        }
        if !visit.global {
            for stream in 0..2 {
                if let Some((src, dst, bytes)) = self.swa_stage_plan.retention_copy(visit.stream, stream, t) {
                    cuda::memcpy_dtod_async(self.s.stage_swa + dst, self.s.work_swa + src, bytes, self.stream())
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }
    fn ring_base(&self, r: usize, stream: usize) -> u64 {
        let ring = &self.kv.kinds[0].rings[r];
        self.rt.arena.ptr + ring.base + ring.stream_off[stream]
    }
    fn conv_hist(&self, visit: usize, s: usize, n0: u64, t: usize) -> RowSrc {
        let w = if s < 2 { KVW } else { D };
        let ring = &self.kv.kinds[0].rings[1];
        RowSrc {
            ring: self.ring_base(1, 4 * visit + s),
            chunk: self.conv_stage(visit, s, t),
            n0: n0 as i64,
            cap: ring.cap() as i32,
            row_bytes: (w * 2) as i32,
            chunk_stride: (w * 2) as i32,
            dtype: 1,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_visit(
        &self, vis: &Visit, stack: &mut Vec<u64>, free: &mut Vec<u64>, nb: usize, inputs: Option<(u64, usize, bool)>,
        bank: Option<[u64; 2]>, msg_precomputed: bool, next_q: u64, next_qn: usize, next_norm: Option<[u64; 3]>,
        next_buf: u64, next_msg: Option<([u64; 2], u64)>, n0: u64, t: usize,
        probe: &mut Option<&mut dyn Probe>,
    ) -> Result<(usize, bool, bool), String> {
        let (i, vi) = (vis.layer, Some(vis.index));
        let lw = &self.lw[i];
        let td = t * D;
        let td2 = (td * 2) as u64;
        let partial = stack[nb];
        if let Some((ip, qn, f32_)) = inputs {
            self.sync_probe(probe, "visit_in", vi, ip, &[qn, t, D], if f32_ { DT::F32 } else { DT::Bf16 })?;
        }
        // ---- attention inputs (xq, xk, xv) bf16
        self.mark(C_SMALL);
        let xs = self.s.xs;
        let mut messages = false;
        let no_memcpy = probe.is_none();
        let (xq, xk, xv) = if let Some(bk) = bank {
            if !msg_precomputed {
                self.attn_res(&bk[..1], bk[1], 0, self.msg_q[i], 4, t, 0, self.s.messages)?;
            }
            self.sync_probe(probe, "messages", vi, self.s.messages, &[4, t, D], DT::F32)?;
            messages = true;
            let (ip, qn, _) = inputs.unwrap();
            let streams: Vec<(usize, u64, u64, u64, u64)> = (0..3).map(|s| {
                let dest = ip + if qn == 1 { 0 } else { (s * td * 4) as u64 };
                (s, dest, self.s.messages + (s * td * 4) as u64, lw.attn_norm[s], xs + (s * td * 2) as u64)
            }).collect();
            if !self.blend_multi(i, &streams, t)? {
                for &(s, dest, msg, nw, out) in &streams {
                    self.blend(i, s, dest, msg, nw, out, t)?;
                }
            }
            (xs, xs + td2, xs + 2 * td2)
        } else if let Some((ip, qn, _)) = inputs {
            if no_memcpy {
                if qn == 1 { (ip, ip, ip) } else { (ip, ip + td2, ip + 2 * td2) }
            } else {
                for s in 0..3 {
                    let src = ip + if qn == 1 { 0 } else { (s * td * 2) as u64 };
                    cuda::memcpy_dtod_async(xs + (s * td * 2) as u64, src, td * 2, self.stream()).map_err(|e| e.to_string())?;
                }
                (xs, xs + td2, xs + 2 * td2)
            }
        } else {
            self.rmsnorm(partial, 0, D as i64, lw.attn_norm[0], EPS, xs, D as i64, t, D as i32)?;
            if no_memcpy {
                (xs, xs, xs)
            } else {
                for s in 1..3 {
                    cuda::memcpy_dtod_async(xs + (s * td * 2) as u64, xs, td * 2, self.stream()).map_err(|e| e.to_string())?;
                }
                (xs, xs + td2, xs + 2 * td2)
            }
        };
        self.sync_probe(probe, "attn_in", vi, xs, &[3, t, D], DT::Bf16)?;
        // ---- attention
        self.attention(vis, xq, xk, xv, n0, t, probe)?;
        let attn_proj = self.conv_stage(vis.index, 2, t);
        self.sync_probe(probe, "attn_out", vi, attn_proj, &[t, D], DT::Bf16)?;
        self.mark(C_SMALL);
        let (d_, t_) = (D as i32, t as i32);
        let sc5 = (5.0f64).powf(-0.5) as f32;
        let first = i % 6 == 0;
        let mix_norm = if messages { 0 } else { lw.mlp_norm };
        let fused = if self.modes.small_ops == Arith::Fast { self.dk.as_ref() } else { None };
        let res_src = |blocks: &[u64], last: u64, addend: u64| {
            let mut r = ResSrc { nb: blocks.len() as i32, last, addend, stride: D as i64, ..Default::default() };
            r.blocks[..blocks.len()].copy_from_slice(blocks);
            r
        };
        let (ne, ee) = (1e-6f32, 1e-6f32);
        if let Some(dk) = fused {
            // conv of attn_proj + the MLP input mix in one launch
            let hist = self.conv_hist(vis.index, 2, n0, t);
            let src = if first { res_src(&stack[..nb + 1], 0, 0) } else { res_src(&stack[..nb], partial, 0) };
            let nm = Norms { w: [mix_norm, 0, 0, 0] };
            let fi = first as i32;
            let (f, dim) = if t <= c8_max_rows() && env_on("INKLING_AR_C8") { (if (t == 1 && small_pf() & 2 != 0) || small_pf() & 8 != 0 { dk.post_attn_c8_pf } else { dk.post_attn_c8 }, Dim::new((8, t as u32, 1), 288, 0)) } else { (dk.post_attn, Dim::new((t as u32, 1, 1), 256, 0)) };
            launch_small!(f, dim, self.stream();
                    attn_proj, hist, lw.attn_sconv, sc5, fi, self.s.attn_out, src, self.mlp_q[i], t_, nm, ne, ee, self.s.mix)
            .map_err(|e| e.to_string())?;
            self.sync_probe(probe, "attn_conv_out", vi, self.s.attn_out, &[t, D], DT::Bf16)?;
        } else {
            let hist = self.conv_hist(vis.index, 2, n0, t);
            launch!(self.k.static_conv, Dim::new((D.div_ceil(256) as u32, t as u32, 1), 256, 0), self.stream();
                    attn_proj, hist, lw.attn_sconv, d_, t_, sc5, self.s.attn_out).map_err(|e| e.to_string())?;
            self.sync_probe(probe, "attn_conv_out", vi, self.s.attn_out, &[t, D], DT::Bf16)?;
            if first {
                self.attn_res(&stack[..nb + 1], self.s.attn_out, 0, self.mlp_q[i], 1, t, mix_norm, self.s.mix)?;
            } else {
                self.attn_res(&stack[..nb], partial, self.s.attn_out, self.mlp_q[i], 1, t, mix_norm, self.s.mix)?;
            }
        }
        self.sync_probe(probe, "mlp_mix", vi, self.s.mix, &[1, t, D], if messages { DT::F32 } else { DT::Bf16 })?;
        let mlp_in = if messages {
            let st = [(3usize, self.s.mix, self.s.messages + (3 * td * 4) as u64, lw.mlp_norm, self.s.mlp_in)];
            if !self.blend_multi(i, &st, t)? {
                self.blend(i, 3, self.s.mix, self.s.messages + (3 * td * 4) as u64, lw.mlp_norm, self.s.mlp_in, t)?;
            }
            self.s.mlp_in
        } else {
            self.s.mix
        };
        self.sync_probe(probe, "moe_in", vi, mlp_in, &[t, D], DT::Bf16)?;
        // ---- MoE (output = the mlp conv input, kept in conv staging)
        let moe_out = self.conv_stage(vis.index, 3, t);
        // task verify-row-cost: 2..8-row steps too (rows t > 0 recompute earlier rows' moe_out from the expert outputs)
        let fuse_combine = (t == 1 || (t <= 8 && env_on("INKLING_COMBINE_M"))) && probe.is_none() && fused.is_some() && self.loaded[vis.layer]
            && self.modes.experts == Arith::Fast && t <= c8_max_rows() && env_on("INKLING_AR_C8");
        self.moe(vis, mlp_in, t, moe_out, fuse_combine, probe)?;
        if probe.is_none() && vis.index + 1 < self.visits.len() && (t > 1 || l2pf_in_at() == 0) { self.l2_prefetch(self.visits[vis.index + 1].layer, true, t)?; }
        self.mark(C_SMALL);
        if self.loaded[vis.layer] {
            self.sync_probe(probe, "moe_out", vi, moe_out, &[t, D], DT::Bf16)?;
        } else if let Some(p) = probe.as_deref_mut() {
            self.stream().synchronize().map_err(|e| e.to_string())?;
            p.force_only("moe_out", vi, &DevTensor { ptr: moe_out, shape: vec![t, D], dt: DT::Bf16 });
        }
        let out = if first { free.pop().ok_or("block pool exhausted")? } else { partial };
        let new_nb = if first { nb + 1 } else { nb };
        let hist = self.conv_hist(vis.index, 3, n0, t);
        let mut did_precompute_msg = false;
        if let Some(dk) = fused {
            // mlp conv + residual + the next visit's input mix in one launch
            let src = res_src(&stack[..new_nb], 0, 0);
            let nm = match next_norm {
                Some(nn) => Norms { w: [nn[0], nn[1], nn[2], 0] },
                None => Norms::default(),
            };
            let (fi, q_) = (first as i32, next_qn as i32);
            if fuse_combine && next_msg.is_some() {
                let (nbk, mq) = next_msg.unwrap();
                let msrc = res_src(&nbk[..1], nbk[1], 0);
                launch_small!(dk.combine_post_moe_msg_c8, Dim::new((8, t as u32, 2), 288, 0), self.stream();
                    self.s.down, moe_out, hist, lw.mlp_sconv, sc5, fi, partial, self.s.attn_out, out, src,
                    next_q, q_, t_, nm, ne, ee, next_buf, msrc, mq, self.s.messages)
                .map_err(|e| e.to_string())?;
                did_precompute_msg = true;
            } else if fuse_combine {
                launch_small!(dk.combine_post_moe_c8, Dim::new((8, t as u32, 1), 288, 0), self.stream();
                    self.s.down, moe_out, hist, lw.mlp_sconv, sc5, fi, partial, self.s.attn_out, out, src,
                    next_q, q_, t_, nm, ne, ee, next_buf)
                .map_err(|e| e.to_string())?;
            } else {
                let (f, dim) = if t <= c8_max_rows() && env_on("INKLING_AR_C8") { (dk.post_moe_c8, Dim::new((8, t as u32, 1), 288, 0)) } else { (dk.post_moe, Dim::new((t as u32, 1, 1), 256, 0)) };
                launch_small!(f, dim, self.stream();
                        moe_out, hist, lw.mlp_sconv, sc5, fi, partial, self.s.attn_out, out, src, next_q, q_, t_, nm, ne, ee, next_buf)
                .map_err(|e| e.to_string())?;
            }
            if first {
                stack.push(out);
            }
            self.sync_probe(probe, "partial", vi, stack[new_nb], &[t, D], DT::Bf16)?;
        } else {
            launch!(self.k.static_conv, Dim::new((D.div_ceil(256) as u32, t as u32, 1), 256, 0), self.stream();
                    moe_out, hist, lw.mlp_sconv, d_, t_, sc5, self.s.y).map_err(|e| e.to_string())?;
            // ---- residual update
            let fi = first as i32;
            let n_ = td as i64;
            launch!(self.k.residual, self.ew(td), self.stream(); partial, self.s.attn_out, self.s.y, fi, n_, out).map_err(|e| e.to_string())?;
            if first {
                stack.push(out);
            }
            self.sync_probe(probe, "partial", vi, stack[new_nb], &[t, D], DT::Bf16)?;
            // ---- next visit's inputs
            let nbn = new_nb;
            let norm = next_norm.map(|n| n[0]).unwrap_or(0);
            if let Some(nn) = next_norm {
                // [Q, D] norm weights: q/k/v input norms of a global layer are separate tensors, so run
                // attn_res once per query when they are not contiguous
                if next_qn == 1 || (nn[1] == nn[0] + (D * 2) as u64 && nn[2] == nn[1] + (D * 2) as u64) {
                    self.attn_res(&stack[..nbn], stack[nbn], 0, next_q, next_qn, t, norm, next_buf)?;
                } else {
                    for q in 0..next_qn {
                        self.attn_res(&stack[..nbn], stack[nbn], 0, next_q + (q * D * 4) as u64, 1, t, nn[q], next_buf + (q * td * 2) as u64)?;
                    }
                }
            } else {
                self.attn_res(&stack[..nbn], stack[nbn], 0, next_q, next_qn, t, 0, next_buf)?;
            }
        }
        let nb = new_nb;
        let f32_out = next_norm.is_none();
        self.sync_probe(probe, "visit_out", vi, next_buf, &[next_qn, t, D], if f32_out { DT::F32 } else { DT::Bf16 })?;
        Ok((nb, f32_out, did_precompute_msg))
    }

    /// Several loop controllers of one visit in one launch pair (k_blend_down_m / k_blend_up_m,
    /// blockIdx.z = stream; per element the same arithmetic as `blend`). Streams are
    /// (controller, dest, msg, norm_w, out). Returns false when the fast multi-stream path does not apply.
    fn blend_multi(&self, layer: usize, streams: &[(usize, u64, u64, u64, u64)], t: usize) -> Result<bool, String> {
        let dk = match (&self.dk, self.modes.small_ops) {
            (Some(dk), Arith::Fast) if !streams.is_empty() && streams.len() <= 4
                && ((t <= c8_max_rows() && env_on("INKLING_CTRL_C8")) || (t <= BLEND_M_ROWS && env_on("INKLING_BLEND_M"))) => dk,
            _ => return Ok(false),
        };
        let mut b = BlendSet { hidden: self.s.hid_m, blend: self.s.blend_m, counters: self.s.ctr_m, eps: EPS, ..Default::default() };
        for (z, &(c, dest, msg, nw, out)) in streams.iter().enumerate() {
            let [down, gain, forget] = self.lw[layer].ctrl[c];
            b.dest[z] = dest;
            b.msg[z] = msg;
            b.down[z] = down;
            b.gain[z] = gain;
            b.forget[z] = forget;
            b.norm_w[z] = nw;
            b.out[z] = out;
        }
        let z = streams.len() as u32;
        if t <= c8_max_rows() && env_on("INKLING_CTRL_C8") {
            if t <= BLEND_M_ROWS && std::env::var_os("INKLING_CHECK_CTRL").is_some() {
                // debug (eager only): per-operation comparison of k_ctrl_c8 against the two-kernel chain
                launch!(dk.blend_down_m, Dim::new((8, t as u32, z), 256, 0), self.stream(); b).map_err(|e| e.to_string())?;
                launch!(dk.blend_up_m, Dim::new((9, t as u32, z), 256, 0), self.stream(); b).map_err(|e| e.to_string())?;
                self.stream().synchronize().map_err(|e| e.to_string())?;
                let n = t * D * 2;
                let mut want = vec![vec![0u8; n]; streams.len()];
                for (zz, w) in want.iter_mut().enumerate() { cuda::memcpy_dtoh(w, b.out[zz]).map_err(|e| e.to_string())?; }
                launch!(dk.ctrl_c8, Dim::new((8, t as u32, z), 288, 0), self.stream(); b).map_err(|e| e.to_string())?;
                self.stream().synchronize().map_err(|e| e.to_string())?;
                for (zz, w) in want.iter().enumerate() {
                    let mut got = vec![0u8; n];
                    cuda::memcpy_dtoh(&mut got, b.out[zz]).map_err(|e| e.to_string())?;
                    let f = |v: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([v[2 * i], v[2 * i + 1]]) as u32) << 16) as f64;
                    let (mut d2, mut r2, mut same) = (0f64, 0f64, 0usize);
                    for i in 0..t * D { let (x, y) = (f(w, i), f(&got, i)); d2 += (x - y) * (x - y); r2 += x * x; same += (x == y) as usize; }
                    eprintln!("CTRL_CHECK layer {layer} stream {} rows {t}: rel l2 {:.3e}, bit-identical {}/{}", streams[zz].0, (d2 / r2).sqrt(), same, t * D);
                }
                return Ok(true);
            }
            // task verify-clean-floor: more clusters than can be resident (8 rows x 3 streams = 24 against ~20) ran in
            // two waves; k_ctrl_c8n keeps one wave and loops its cluster over tokens (same bits). INKLING_CTRL_C8N=0: off.
            let maxc = ctrl_c8n_gy().unwrap_or(dk.ctrl_c8_maxc as usize);
            if t * z as usize > dk.ctrl_c8_maxc as usize && env_on("INKLING_CTRL_C8N") {
                let gy = (maxc / z as usize).clamp(1, t) as u32;
                let t_ = t as i32;
                launch_small!(dk.ctrl_c8n, Dim::new((8, gy, z), 288, 0), self.stream(); b, t_).map_err(|e| e.to_string())?;
                return Ok(true);
            }
            launch_small!(dk.ctrl_c8, Dim::new((8, t as u32, z), 288, 0), self.stream(); b).map_err(|e| e.to_string())?;
            return Ok(true);
        }
        launch_small!(dk.blend_down_m, Dim::new((8, t as u32, z), 256, 0), self.stream(); b).map_err(|e| e.to_string())?;
        launch_small!(dk.blend_up_m, Dim::new((9, t as u32, z), 256, 0), self.stream(); b).map_err(|e| e.to_string())?;
        Ok(true)
    }

    /// Loop controller s of core layer `layer`: dest, msg fp32 [T, D] -> bf16 [T, D] at `out`.
    fn blend(&self, layer: usize, s: usize, dest: u64, msg: u64, norm_w: u64, out: u64, t: usize) -> Result<(), String> {
        let [down, gain, forget] = self.lw[layer].ctrl[s];
        let td = t * D;
        if let (Some(pb), true, Arith::Fast) = (&self.prefill_blend, t >= 512, self.modes.small_ops) {
            // task long-prefill-speed (from t/neon-exp): pair norm, the 64-row down matrix as a tensor-core GEMM,
            // gain/forget on tensor cores, then the RMSNorm
            let t_ = t as i32;
            launch!(pb.pair_norm, Dim::new((t as u32, 1, 1), 256, 0), self.stream(); dest, msg, self.s.pair, t_).map_err(|e| e.to_string())?;
            self.proj(self.s.pair, (2 * D) as i64, down, 64, 2 * D, t, self.s.hidden, 64, 0)?;
            launch!(pb.up_tc, Dim::new(((D / 32) as u32, t.div_ceil(64) as u32, 1), 256, 0), self.stream();
                    dest, msg, self.s.hidden, gain, forget, t_, self.s.blend).map_err(|e| e.to_string())?;
            return self.rmsnorm(self.s.blend, 1, D as i64, norm_w, EPS, out, D as i64, t, D as i32);
        }
        if let (Some(dk), Arith::Fast) = (&self.dk, self.modes.small_ops) {
            // the whole controller in two launches
            launch_small!(dk.blend_down, Dim::new((8, t as u32, 1), 256, 0), self.stream(); dest, msg, down, self.s.hidden).map_err(|e| e.to_string())?;
            let e = EPS;
            launch_small!(dk.blend_up, Dim::new((9, t as u32, 1), 256, 0), self.stream();
                    dest, msg, self.s.hidden, gain, forget, norm_w, e, self.s.blend, self.s.counters, out)
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        let pair = self.s.pair;
        // pair = bf16([rms(dest), rms(msg)]) [T, 2D]
        self.rmsnorm(dest, 1, D as i64, 0, 1e-6, pair, (2 * D) as i64, t, D as i32)?;
        self.rmsnorm(msg, 1, D as i64, 0, 1e-6, pair + (D * 2) as u64, (2 * D) as i64, t, D as i32)?;
        let m = self.modes.small_ops;
        self.linear_m(m, pair, (2 * D) as i64, down, 64, 2 * D, t, self.s.hidden, 64, 0)?;
        self.linear_m(m, self.s.hidden, 64, gain, D, 64, t, self.s.g, D as i64, 1)?;
        self.linear_m(m, self.s.hidden, 64, forget, D, 64, t, self.s.f, D as i64, 1)?;
        let n_ = td as i64;
        launch!(self.k.blend_mix, self.ew(td), self.stream(); dest, msg, self.s.g, self.s.f, n_, self.s.blend).map_err(|e| e.to_string())?;
        self.rmsnorm(self.s.blend, 1, D as i64, norm_w, EPS, out, D as i64, t, D as i32)
    }

    fn attention(&self, vis: &Visit, xq: u64, xk: u64, xv: u64, n0: u64, t: usize, probe: &mut Option<&mut dyn Probe>) -> Result<(), String> {
        if vis.global {
            if let Some(oracle) = self.oracle.borrow_mut().as_mut() { oracle.activate(vis.stream, n0, t, self.stream())?; }
        }
        let lw = &self.lw[vis.layer];
        let vi = Some(vis.index);
        let s = &self.s;
        if probe.is_none() { self.l2pf_swa_rows(vis, n0, t)?; }
        self.mark(C_PROJ);
        self.need(self.modes.projections, "projections")?;
        let (ck, cv) = (self.conv_stage(vis.index, 0, t), self.conv_stage(vis.index, 1, t));
        let d = D as i64;
        if self.rt.fp8_proj && (0..6).any(|k| lw.p8[k].0 != 0) {
            if self.modes.projections != Arith::Fast { return Err("Arith::Exact projections are unavailable with low-bit attention projections (INKLING_FP8_PROJ=0)".into()); }
            // one launch per storage format, largest streams first (task proj-kind-ablation: mixed formats)
            let all = [(0usize, xq, s.qraw, 3072usize), (2, xq, s.gate, 3072), (4, xk, ck, KVW), (5, xv, cv, KVW), (1, xq, s.rraw, 384), (3, xq, s.sink, 24)];
            let fmts: Vec<u8> = all.iter().map(|a| self.rt.proj_fmt[a.0]).collect();
            if t <= self.decode_family_rows && fmts.iter().any(|&f| f != fmts[0]) && !env_on_default_off("INKLING_PROJ_MIX_SPLIT") {
                let bfw = [lw.wq, lw.wr, lw.gate, lw.sink, lw.wk, lw.wv];
                let mut p = LinSegs8 { k: D as i32, t: t as i32, count: 6, ..Default::default() };
                let mut tiles = 0i32;
                for (i, &(k, x, o, n)) in all.iter().enumerate() {
                    let f = self.rt.proj_fmt[k];
                    let (w, sc) = if f == crate::engine::PROJ_BF16_FMT { (bfw[k], 0) } else { lw.p8[k] };
                    p.s[i] = LinSeg8 { x, x_stride: d, w, scale: sc, out: o, out_stride: n as i64, n: n as i32, tile0: tiles, fmt: f as i32, pad_: 0 };
                    tiles += n.div_ceil(16) as i32;
                }
                launch_pdl!(self.k.f_linear_m_seg1, Dim::new((tiles as u32, t.div_ceil(8) as u32, 1), 256, 0), self.stream(); p).map_err(|e| e.to_string())?;
            } else {
            // prefill: two-term NVFP4 kinds are dequantized to BF16 staging and join the BF16 launch
            let dq = t > self.decode_family_rows && !env_on_default_off("INKLING_PROJ_NV4X2_WIDE");
            let mut bf: Vec<(u64, i64, u64, usize, u64, i64)> = Vec::new();
            for &(k, x, o, n) in all.iter() {
                if lw.p8[k].0 == 0 {
                    bf.push((x, d, [lw.wq, lw.wr, lw.gate, lw.sink, lw.wk, lw.wv][k], n, o, n as i64));
                } else if dq && self.rt.proj_fmt[k] == crate::engine::PROJ_NV4X2_FMT {
                    bf.push((x, d, self.proj_dq(lw, k, n, D)?, n, o, n as i64));
                }
            }
            if !bf.is_empty() { self.proj_segs(&bf, D, t)?; }
            for fmt in [crate::engine::PROJ_FP8_FMT, crate::engine::PROJ_NV4X2_FMT] {
                if dq && fmt == crate::engine::PROJ_NV4X2_FMT { continue; }
                let lo: Vec<(u64, i64, (u64, u64), usize, u64, i64)> = all.iter().filter(|a| lw.p8[a.0].0 != 0 && self.rt.proj_fmt[a.0] == fmt)
                    .map(|&(k, x, o, n)| (x, d, lw.p8[k], n, o, n as i64)).collect();
                if !lo.is_empty() { self.proj_segs8(&lo, D, t, fmt == crate::engine::PROJ_NV4X2_FMT)?; }
            }
            }
        } else if self.modes.projections == Arith::Fast {
            // all input projections of the visit in one launch (largest streams first)
            self.proj_segs(&[(xq, d, lw.wq, 3072, s.qraw, 3072), (xq, d, lw.gate, 3072, s.gate, 3072), (xk, d, lw.wk, KVW, ck, KVW as i64),
                             (xv, d, lw.wv, KVW, cv, KVW as i64), (xq, d, lw.wr, 384, s.rraw, 384), (xq, d, lw.sink, 24, s.sink, 24)], D, t)?;
        } else {
            self.proj(xq, d, lw.wq, 3072, D, t, s.qraw, 3072, 0)?;
            self.proj(xq, d, lw.wr, 384, D, t, s.rraw, 384, 0)?;
            self.proj(xq, d, lw.gate, 3072, D, t, s.gate, 3072, 0)?;
            self.proj(xq, d, lw.sink, 24, D, t, s.sink, 24, 0)?;
            self.proj(xk, d, lw.wk, KVW, D, t, ck, KVW as i64, 0)?;
            self.proj(xv, d, lw.wv, KVW, D, t, cv, KVW as i64, 0)?;
        }
        if probe.is_none() { self.l2_prefetch(vis.layer, false, t)?; }
        // task step-bus-gap-4: INKLING_L2PF_IN_AT=3 forks the next visit's input-projection prefetch here, after this
        // visit's input projections (it streams during this visit's attention / wo / router chain, then sits in L2
        // through the expert phase)
        if probe.is_none() && t == 1 && l2pf_in_at() == 3 && vis.index + 1 < self.visits.len() { self.l2_prefetch(self.visits[vis.index + 1].layer, true, t)?; }
        self.sync_probe(probe, "conv_k", vi, ck, &[t, KVW], DT::Bf16)?;
        self.sync_probe(probe, "conv_v", vi, cv, &[t, KVW], DT::Bf16)?;
        let (c_, t_) = (KVW as i32, t as i32);
        let gl = vis.global as i32;
        let n0_ = n0 as i64;
        let (kd, vd, ksrc) = self.kv_targets(vis, n0, t)?;
        let pre = if self.modes.small_ops == Arith::Fast { self.dk.as_ref() } else { None };
        // local layers: the bias table comes out of pre-attention (no probe may replace rel_q in between)
        // decode / verify widths only (same bits either way): at prefill widths the fused table is slower
        // than k_rel_bias (task prefill-smallop-regression)
        let fast_global_pre = pre.is_some() && vis.global && self.modes.global_attention == Arith::Fast
            && probe.is_none() && t <= c8_max_rows() && env_on("INKLING_PRE_BIAS");
        let bias_fused = (pre.is_some() && !vis.global && self.modes.local_attention == Arith::Fast
            && probe.is_none() && t <= c8_max_rows() && env_on("INKLING_PRE_BIAS"))
            || fast_global_pre;
        if let Some(dk) = pre {
            // convs (static or dynamic taps) + K clip / V norm + KV store + q / r post in one launch
            self.mark(C_SMALL);
            let (hk, hv) = (self.conv_hist(vis.index, 0, n0, t), self.conv_hist(vis.index, 1, n0, t));
            let p = PreAttn {
                ck,
                cv,
                xk,
                xv,
                kproj: lw.k_proj,
                vproj: lw.v_proj,
                kconv: lw.k_conv,
                vconv: lw.v_conv,
                qraw: s.qraw,
                rraw: s.rraw,
                qscale: lw.q_scale,
                rscale: lw.r_scale,
                kout: s.k,
                vout: s.v,
                q: s.q,
                rq: s.rq,
                n0: n0_,
                global: gl,
                conv_scale: if vis.global { (9.0f64).powf(-0.5) as f32 } else { (5.0f64).powf(-0.5) as f32 },
                clip: QK_CLIP,
                eps: EPS,
                qclip: QK_CLIP,
                rclip: REL_CLIP,
            };
            if bias_fused {
                let (rp, ab) = (lw.rel_proj, s.a_bias);
                let (f, units) = if fast_global_pre {
                    (dk.pre_attn_fast_bias4, 160)
                } else if env_on("INKLING_BIAS4") && (2..=8).contains(&t) && env_on("INKLING_BIAS4M") {
                    // task verify-clean-floor: relproj read once per (head, quarter), not once per row (same bits)
                    (dk.pre_attn_bias4m, 64 + 96u32.div_ceil(t as u32))
                } else if env_on("INKLING_BIAS4") {
                    (dk.pre_attn_bias4, 160)
                } else {
                    (dk.pre_attn_bias, 64)
                };
                launch_small!(f, Dim::new((t as u32, units, 1), 128, 0), self.stream(); p, hk, hv, kd, vd, rp, ab).map_err(|e| e.to_string())?;
            } else {
                if let (Some(pb), true) = (&self.prefill_blend, t >= 512 && prefill_wide_pre()) {
                    // task prefill-constant-part: 16 rows per CTA, byte-identical to k_pre_attn / k_pre_attn_fast
                    let t_ = t as i32;
                    launch!(pb.pre_attn_wide, Dim::new((t.div_ceil(16) as u32, 43, 1), 128, 0), self.stream(); p, hk, hv, kd, vd, t_)
                        .map_err(|e| e.to_string())?;
                } else {
                let pf = if vis.global { dk.pre_attn_fast } else { dk.pre_attn };
                launch_small!(pf, Dim::new((t as u32, 64, 1), 128, 0), self.stream(); p, hk, hv, kd, vd).map_err(|e| e.to_string())?;
                }
            }
            self.sync_probe(probe, "k", vi, s.k, &[t, 8, 128], DT::Bf16)?;
            self.sync_probe(probe, "v", vi, s.v, &[t, 8, 128], DT::Bf16)?;
            if probe.is_some() {
                // a probe may have replaced k / v: write them into the state again
                launch!(self.k.store_kv, self.ew(t * KVW), self.stream(); s.k, s.v, kd, vd, t_).map_err(|e| e.to_string())?;
            }
        } else {
            let grid = Dim::new((KVW.div_ceil(256) as u32, t as u32, 1), 256, 0);
            if vis.global {
                self.mark(C_SMALL);
                self.proj(xk, D as i64, lw.k_proj, 32, D, t, s.kdyn, 32, 0)?;
                self.proj(xv, D as i64, lw.v_proj, 32, D, t, s.vdyn, 32, 0)?;
                let sc9 = (9.0f64).powf(-0.5) as f32;
                let (hk, hv) = (self.conv_hist(vis.index, 0, n0, t), self.conv_hist(vis.index, 1, n0, t));
                launch!(self.k.dynamic_conv, grid, self.stream(); ck, hk, lw.k_conv, s.kdyn, c_, t_, sc9, s.yk).map_err(|e| e.to_string())?;
                launch!(self.k.dynamic_conv, grid, self.stream(); cv, hv, lw.v_conv, s.vdyn, c_, t_, sc9, s.yv).map_err(|e| e.to_string())?;
            } else {
                self.mark(C_SMALL);
                let sc5 = (5.0f64).powf(-0.5) as f32;
                let (hk, hv) = (self.conv_hist(vis.index, 0, n0, t), self.conv_hist(vis.index, 1, n0, t));
                launch!(self.k.static_conv, grid, self.stream(); ck, hk, lw.k_conv, c_, t_, sc5, s.yk).map_err(|e| e.to_string())?;
                launch!(self.k.static_conv, grid, self.stream(); cv, hv, lw.v_conv, c_, t_, sc5, s.yv).map_err(|e| e.to_string())?;
            }
            let (clip, eps) = (QK_CLIP, EPS);
            launch!(self.k.kv_post, Dim { grid: (t as u32, 8, 2), block: (128, 1, 1), smem: 0 }, self.stream(); s.yk, s.yv, s.k, s.v, clip, eps)
                .map_err(|e| e.to_string())?;
            self.sync_probe(probe, "k", vi, s.k, &[t, 8, 128], DT::Bf16)?;
            self.sync_probe(probe, "v", vi, s.v, &[t, 8, 128], DT::Bf16)?;
            // write K / V into the state
            launch!(self.k.store_kv, self.ew(t * KVW), self.stream(); s.k, s.v, kd, vd, t_).map_err(|e| e.to_string())?;
            // q / rel_q
            let (qc, rc) = (QK_CLIP, REL_CLIP);
            launch!(self.k.qr_post, Dim { grid: (t as u32, 24, 2), block: (128, 1, 1), smem: 0 }, self.stream();
                    s.qraw, s.rraw, lw.q_scale, lw.r_scale, n0_, gl, qc, rc, s.q, s.rq).map_err(|e| e.to_string())?;
        }
        self.sync_probe(probe, "q", vi, s.q, &[t, 24, 128], DT::Bf16)?;
        self.sync_probe(probe, "rel_q", vi, s.rq, &[t, 24, 16], DT::Bf16)?;
        // fast local attention: kernel-decode-fusion's sliding-window kernel (canonical tree + window)
        if !vis.global && self.modes.local_attention == Arith::Fast {
            // Task long-prefill-speed (ported from neon-w1's t/neon-exp worktree): tiled sliding-window prefill
            // (128 query-head rows per CTA, 64-key tiles in shared memory, f16 MMAs). 1 = bias table, 2 = bias on the fly.
            let local_mode = prefill_local_mode();
            // >= 512 rows only: a ~100-row question step ran 90 -> 120 ms at ~950k with the tiled kernel (3 CTAs per
            // KV head; measured), the 8-row-group kernel spreads small steps better.
            if t >= 512 && local_mode > 0 {
                self.mark(C_LOCAL);
                let ks = ksrc;
                let otf = local_mode >= 2;
                let bias_ptr = if otf { 0u64 } else {
                    if !bias_fused {
                        launch!(self.k.a_bias, Dim::new((t as u32, 24, 1), 256, 0), self.stream(); s.rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                    }
                    s.a_bias
                };
                let (p0_, t_) = (n0 as i32, t as i32);
                let smem = (PREFILL_SMEM + if otf { 4096 } else { 0 }) as u32;
                launch!(self.k.a_local_prefill, Dim { grid: ((3 * t).div_ceil(128) as u32, 8, 1), block: (256, 1, 1), smem }, self.stream();
                        ks.k, ks.v, s.q, bias_ptr, s.rq, lw.rel_proj, p0_, t_, s.gate, s.sink, s.core, s.lse, s.o)
                    .map_err(|e| e.to_string())?;
                self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
                self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
                self.mark(C_PROJ);
                return self.proj(s.core, 3072, lw.wo, D, 3072, t, self.conv_stage(vis.index, 2, t), D as i64, 0);
            }
            if let Some(dk) = &self.dk {
                self.mark(C_LOCAL);
                let ks = ksrc;
                if !bias_fused {
                    launch_small!(dk.rel_bias, Dim::new((t as u32, 24, 1), 256, 0), self.stream(); s.rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                }
                if t > self.decode_family_rows {
                    // prefill: all 8-row groups in one launch (k_local_attn_groups), at most LA_GROUPS groups
                    // per launch so the partials stay small; same per-row bits as k_local_attn_q8 / q1
                    let mut r0 = 0usize;
                    while r0 < t {
                        let rows = (t - r0).min(8 * LA_GROUPS);
                        let g = rows.div_ceil(8);
                        let off = |w: usize| (r0 * w) as u64;
                        let (p0_, t_) = ((n0 as usize + r0) as i32, rows as i32);
                        let (qq, bb, gt, sk) = (s.q + off(3072 * 2), s.a_bias + off(24 * 1024 * 2), s.gate + off(3072 * 2), s.sink + off(24 * 2));
                        let (o, ls, co) = (s.o + off(3072 * 4), s.lse + off(24 * 4), s.core + off(3072 * 2));
                        launch!(dk.local_groups, Dim { grid: (8, 6, g as u32), block: (128, 1, 1), smem: LA_SMEM as u32 }, self.stream();
                                ks.k, ks.v, qq, bb, p0_, t_, s.la_part, s.la_ctr, gt, sk, o, ls, co)
                        .map_err(|e| e.to_string())?;
                        r0 += rows;
                    }
                } else if let Some(tiles) = self.local_tiles.as_ref().filter(|_|
                    LocalAttentionTiles::supports(t, n0, ks.k, ks.v)) {
                    tiles.run(ks, s, n0, self.stream())?;
                } else {
                  // task copy-chain-15: 9..16-row steps run the 2..8-row kernels once per 8-row group (rows r0..r0+8 at
                  // positions n0+r0..: their partial layouts hold 8 rows); each row gets the bits of an 8-row step
                  let mut r0 = 0usize;
                  while r0 < t {
                    let tg = (t - r0).min(8);
                    let off = |w: usize| (r0 * w) as u64;
                    let (sq, sb, sg, ssk) = (s.q + off(3072 * 2), s.a_bias + off(24 * 1024 * 2), s.gate + off(3072 * 2), s.sink + off(24 * 2));
                    let (so, sl, sc) = (s.o + off(3072 * 4), s.lse + off(24 * 4), s.core + off(3072 * 2));
                    let nq = if tg == 1 { 1 } else { 8 };
                    let p0 = (n0 as usize + r0) as i64;
                    // sub-ranges of 256 keys touched by the rows' windows (one CTA each)
                    let c_lo = ((p0 - 1023).max(0) / 256) as i32;
                    let c_hi = ((p0 + tg as i64 - 1) / 256) as i32;
                    let p0_ = p0 as i32;
                    let srw = local_w();
                    if nq == 8 && srw > 0 {
                        // sub-ranges of srw keys, one 8-column tile per CTA, then k_local_fold_w (flat fold order)
                        let (s_lo, s_hi) = ((p0 - 1023).max(0) / srw as i64, (p0 + tg as i64 - 1) / srw as i64);
                        let (s_lo_, nsr_, t_) = (s_lo as i32, (s_hi - s_lo + 1) as i32, tg as i32);
                        let step_bytes = if ks.k.dtype == 1 { 16 * (272 + 272) } else { 16 * (144 + 144) };
                        let f = if srw == 64 { dk.local_w64 } else { dk.local_w128 };
                        launch_small!(f, Dim { grid: (8, nsr_ as u32, (3 * tg).div_ceil(8) as u32), block: (128, 1, 1), smem: (srw / 16 * step_bytes) as u32 }, self.stream();
                                ks.k, ks.v, sq, sb, p0_, s_lo_, t_, s.la_part)
                        .map_err(|e| e.to_string())?;
                        launch_small!(dk.local_fold_w, Dim { grid: (8, 3 * tg as u32, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                s.la_part, nsr_, sg, ssk, so, sl, sc)
                        .map_err(|e| e.to_string())?;
                    } else if nq == 8 && env_on("INKLING_LOCAL_Q8C") {
                        // task verify-row-cost: one 8-column tile per CTA (q1's per-CTA work), same bits as q8
                        let t_ = tg as i32;
                        launch_small!(dk.local_q8c, Dim { grid: (8, (c_hi - c_lo + 1) as u32, (3 * tg).div_ceil(8) as u32), block: (128, 1, 1), smem: LA_SMEM as u32 }, self.stream();
                                ks.k, ks.v, sq, sb, p0_, c_lo, t_, s.la_part, s.la_ctr, sg, ssk, so, sl, sc)
                        .map_err(|e| e.to_string())?;
                    } else {
                    let f = if nq == 1 { dk.local_q1 } else { dk.local_q8 };
                    launch!(f, Dim { grid: (8, (c_hi - c_lo + 1) as u32, 1), block: (128, 1, 1), smem: LA_SMEM as u32 }, self.stream();
                            ks.k, ks.v, sq, sb, p0_, c_lo, s.la_part, s.counters, sg, ssk, so, sl, sc)
                    .map_err(|e| e.to_string())?;
                    }
                    r0 += tg;
                  }
                }
                self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
                self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
                self.mark(C_PROJ);
                return self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t));
            }
        }
        // Fast global attention: FP8/NVFP4 and BF16 storage, all converted to F16 MMA
        // operands. BF16 storage is not a lossless consumer: Q/P and the existing canonical
        // partition/reduction topology are unchanged, including F16 operand rounding.
        if vis.global && self.modes.global_attention == Arith::Fast {
            self.mark(C_GLOBAL);
            let (x, opened) = if let Some(oracle) = self.oracle.borrow().as_ref() {
                (oracle.attention_ext(), oracle.opened_rows())
            } else {
                let kind = &self.kv.kinds[0];
                let tbl = self.rt.arena.ptr + kind.table_off + 16 + 16 * kind.rings.len() as u64;
                #[cfg(feature = "joint-fp8")]
                let tbl = self.joint.as_ref().filter(|j| j.wide_active).map_or(tbl, |j| j.table_ptr());
                (AttnExt { base: tbl, dtype: tbl + 8 * self.kv.cfg.max_extents(), e: self.cfg.e as i32, stream: vis.stream as i32, s: 8 },
                    self.kv.kinds[0].log.len() as u64 * self.cfg.e)
            };
            let scanm_mode = MULTIROW_SCAN.load(std::sync::atomic::Ordering::Relaxed);
            if t <= SCANM_MAX_ROWS && (scanm_mode == 2 || (scanm_mode == 1 && t > 1)) && self.cfg.e % 64 == 0 {
                // task copy-chain-15: one u-family launch (n4u / n5u / n6u) for a 9..16-row step, with the chunk an 8-row
                // step uses at n0 (and at n0 + 8: else the per-group scan below), so every row is bit-equal to the n3u scan
                // of 8-row steps (same template, stage size and chunk partition; columns independent)
                let wide_verify = wide_scan_rows(t);
                let one = self.single_wide_scan(n0, t, wide_verify);
                if let Some((km, ch)) = one {
                    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("SCAN16 one u-family launch: {t} rows at n0 {n0}, nt {}, chunk {ch}", km.nt);
                    }
                    if !bias_fused {
                        launch!(self.k.a_bias, Dim::new((t as u32, 24, 1), 256, 0), self.stream(); s.rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                    }
                    let (p0, nq) = (n0 as i32, t as i32);
                    let keys = n0 as usize + t;
                    let nchunks = (keys - 1) / ch + 1;
                    let ch_ = ch as i32;
                    crate::cuda::prof::hint(keys as u64 * 2048);
                    self.launch_verify_scan(km, x, s.q, s.a_bias, p0, nq, ch_, s.a_part, nchunks as u32)?;
                    let ng = nchunks.div_ceil(32) as u32;
                    if small_pdl_now() {
                        launch_pdl!(self.k.a_group, Dim { grid: (ng, t as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq, p0, ch_, s.a_gpart)
                            .map_err(|e| e.to_string())?;
                        launch_pdl!(self.k.a_combine, Dim { grid: (t as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                s.a_gpart, nq, p0, ch_, s.gate, s.sink, s.core, s.lse, s.o).map_err(|e| e.to_string())?;
                    } else {
                        launch!(self.k.a_group, Dim { grid: (ng, t as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq, p0, ch_, s.a_gpart)
                            .map_err(|e| e.to_string())?;
                        launch!(self.k.a_combine, Dim { grid: (t as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                s.a_gpart, nq, p0, ch_, s.gate, s.sink, s.core, s.lse, s.o).map_err(|e| e.to_string())?;
                    }
                    #[cfg(feature = "far-repair")]
                    self.far_repair_visit(x, t)?;
                    self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
                    self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
                    self.mark(C_PROJ);
                    return self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t));
                }
                if wide_verify && scanm_split8() {
                    // task copy-chain-15: a 9..16-row step scans each 8-row group with the kernel, chunking and key range
                    // of a standalone step of those rows (rows r0.. at n0 + r0, keys up to n0 + r0 + tg - 1), so every
                    // row is bit-equal to the same row of an 8-row step. Existing kernels and shapes only; the price is
                    // one K/V read per group. The fused far-repair scan is not used here (far_repair_visit repairs after).
                    if !bias_fused {
                        launch!(self.k.a_bias, Dim::new((t as u32, 24, 1), 256, 0), self.stream(); s.rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                    }
                    let mut r0 = 0usize;
                    while r0 < t {
                        let tg = (t - r0).min(8);
                        let km = self.k.a_scanm.iter().find(|k| 8 * k.nt >= 3 * tg).copied().ok_or("scanm: no kernel for an 8-row group")?;
                        let off = |w: usize| (r0 * w) as u64;
                        let (p0, nq) = ((n0 as usize + r0) as i32, tg as i32);
                        let keys = n0 as usize + r0 + tg;
                        let ch = self.scanm_chunk(keys, tg, km.sk);
                        let nchunks = (keys - 1) / ch + 1;
                        let ch_ = ch as i32;
                        let (qq, bb) = (s.q + off(3072 * 2), s.a_bias + off(24 * 1024 * 2));
                        let (gt, sk_, co, ls, o) = (s.gate + off(3072 * 2), s.sink + off(24 * 2), s.core + off(3072 * 2), s.lse + off(24 * 4), s.o + off(3072 * 4));
                        crate::cuda::prof::hint(keys as u64 * 2048);
                        self.launch_verify_scan(km, x, qq, bb, p0, nq, ch_, s.a_part, nchunks as u32)?;
                        let ng = nchunks.div_ceil(32) as u32;
                        if small_pdl_now() {
                            launch_pdl!(self.k.a_group, Dim { grid: (ng, tg as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq, p0, ch_, s.a_gpart)
                                .map_err(|e| e.to_string())?;
                            launch_pdl!(self.k.a_combine, Dim { grid: (tg as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                    s.a_gpart, nq, p0, ch_, gt, sk_, co, ls, o).map_err(|e| e.to_string())?;
                        } else {
                            launch!(self.k.a_group, Dim { grid: (ng, tg as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq, p0, ch_, s.a_gpart)
                                .map_err(|e| e.to_string())?;
                            launch!(self.k.a_combine, Dim { grid: (tg as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                    s.a_gpart, nq, p0, ch_, gt, sk_, co, ls, o).map_err(|e| e.to_string())?;
                        }
                        r0 += tg;
                    }
                    #[cfg(feature = "far-repair")]
                    self.far_repair_visit(x, t)?;
                    self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
                    self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
                    self.mark(C_PROJ);
                    return self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t));
                }
                // task multirow-scan-kernel: one scan for all t rows (reads keys up to n0 + t - 1 only)
                // task verify-row-cost: 9..13 rows below 512k keys use one column group (n4u / n5u: K/V decoded once
                // per key; mscan 262k 10 rows 0.372 vs n4 0.442 ms, 12 rows 0.415 vs n6t3 0.466); longer contexts keep
                // n4 / n6t3, which are bus-bound there after the edge fixes (~950k: 1.190 / 1.215 vs 1.229 / 1.257)
                let short = (n0 as usize + t) <= 524_288 && (9..=13).contains(&t);
                if let Some(km) = self.ordinary_verify_scan(t, short) {
                    let (p0, nq) = (n0 as i32, t as i32);
                    if !bias_fused {
                        launch!(self.k.a_bias, Dim::new((t as u32, 24, 1), 256, 0), self.stream(); s.rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                    }
                    let keys = n0 as usize + t;
                    let ch = self.scanm_chunk(keys, t, km.sk);
                    let nchunks = (keys - 1) / ch + 1;
                    let ch_ = ch as i32;
                    #[cfg(feature = "far-repair")]
                    let fused = !short && self.far_repair_scanm(km.nt, km.threads, km.smem, x, s.q, s.a_bias, p0, nq, ch_, s.a_part, nchunks as u32)?;
                    #[cfg(not(feature = "far-repair"))]
                    let fused = false;
                    if !fused {
                    crate::cuda::prof::hint(keys as u64 * 2048);
                    self.launch_verify_scan(km, x, s.q, s.a_bias, p0, nq, ch_, s.a_part, nchunks as u32)?;
                    }
                    let ng = nchunks.div_ceil(32) as u32;
                    if small_pdl_now() {
                        launch_pdl!(self.k.a_group, Dim { grid: (ng, t as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq, p0, ch_, s.a_gpart)
                            .map_err(|e| e.to_string())?;
                        launch_pdl!(self.k.a_combine, Dim { grid: (t as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                s.a_gpart, nq, p0, ch_, s.gate, s.sink, s.core, s.lse, s.o).map_err(|e| e.to_string())?;
                    } else {
                        launch!(self.k.a_group, Dim { grid: (ng, t as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq, p0, ch_, s.a_gpart)
                            .map_err(|e| e.to_string())?;
                        launch!(self.k.a_combine, Dim { grid: (t as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                                s.a_gpart, nq, p0, ch_, s.gate, s.sink, s.core, s.lse, s.o).map_err(|e| e.to_string())?;
                    }
                    #[cfg(feature = "far-repair")]
                    self.far_repair_visit(x, t)?;
                    self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
                    self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
                    self.mark(C_PROJ);
                    return self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t));
                }
            }
            if t > 1 && (t > 8 || n0 + 8 > opened) {
                // rows 2..T: the tiled prefill kernel, bit-equal per row to the decode kernel
                let (p0, t_) = (n0 as i32, t as i32);
                launch!(self.k.a_bias, Dim::new((t as u32, 24, 1), 256, 0), self.stream(); s.rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                let split = self.prefill_far4_visit(x, n0, t)?;
                if !split {
                launch!(self.k.a_prefill, Dim { grid: ((3 * t).div_ceil(128) as u32, 8, 1), block: (256, 1, 1), smem: PREFILL_SMEM as u32 }, self.stream();
                        x, s.q, s.a_bias, p0, t_, s.gate, s.sink, s.a_pscr, s.core, s.lse, s.o).map_err(|e| e.to_string())?;
                }
                #[cfg(feature = "far-repair")]
                self.far_repair_visit(x, t)?;
                self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
                self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
                self.mark(C_PROJ);
                return self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t));
            }
            let mut r0 = 0usize;
            while r0 < t {
                // 1 row: the q1 scan; 2..8 rows: the q8 scan on an 8-row group (padding rows read
                // positions up to n0 + 7, inside opened extents, and write padded scratch rows)
                let nq = if t - r0 >= 2 { 8 } else { 1 };
                let p0 = (n0 as usize + r0) as i32;
                let nq_ = nq as i32;
                let off = |w: usize| (r0 * w) as u64;
                let (rq, qq) = (s.rq + off(24 * 16 * 2), s.q + off(24 * 128 * 2));
                launch!(self.k.a_bias, Dim::new((nq as u32, 24, 1), 256, 0), self.stream(); rq, lw.rel_proj, s.a_bias).map_err(|e| e.to_string())?;
                let nchunks = (p0 + nq_ - 1) / ATTN_CHUNK + 1;
                let nt = (3 * nq + 7) / 8;
                let smem = (nt * 8 * 2 * 32 * 4 + nt * 8 * 130 * 4) as u32;
                let scan = if nq == 8 { self.k.a_scan8 } else { self.k.a_scan1 };
                #[cfg(feature = "far-repair")]
                let fused = nq == 1 && self.far_repair_scan1(x, qq, s.a_bias, p0, s.a_part, nchunks as u32, smem)?;
                #[cfg(not(feature = "far-repair"))]
                let fused = false;
                if !fused {
                launch!(scan, Dim { grid: (8, nchunks as u32, 1), block: (128, 1, 1), smem }, self.stream(); x, qq, s.a_bias, p0, s.a_part)
                    .map_err(|e| e.to_string())?;
                }
                let ng = ((nchunks + 31) / 32) as u32;
                let ch = ATTN_CHUNK;
                launch!(self.k.a_group, Dim { grid: (ng, nq as u32, 24), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_part, nq_, p0, ch, s.a_gpart)
                    .map_err(|e| e.to_string())?;
                let (g, sk, co, ls, o) = (s.gate + off(3072 * 2), s.sink + off(24 * 2), s.core + off(3072 * 2), s.lse + off(24 * 4), s.o + off(3072 * 4));
                launch!(self.k.a_combine, Dim { grid: (nq as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream(); s.a_gpart, nq_, p0, ch, g, sk, co, ls, o)
                    .map_err(|e| e.to_string())?;
                r0 += nq.min(t - r0);
            }
            #[cfg(feature = "far-repair")]
            self.far_repair_visit(x, t)?;
            self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
            self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
            self.mark(C_PROJ);
            return self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t));
        }
        // attention core in groups of ATT_ROWS queries
        self.mark(if vis.global { C_GLOBAL } else { C_LOCAL });
        self.need(if vis.global { self.modes.global_attention } else { self.modes.local_attention }, "attention")?;
        let maxk = (self.cfg.capacity as usize).min(EXACT_KEYS) as i64;
        if vis.global && n0 as usize + t > EXACT_KEYS {
            return Err(format!("exact / provisional global attention holds {EXACT_KEYS} keys; use the fast kernel"));
        }
        for tb in (0..t).step_by(ATT_ROWS) {
            let rows = ATT_ROWS.min(t - tb);
            let tb_ = tb as i32;
            let am = if vis.global { self.modes.global_attention } else { self.modes.local_attention };
            let af = if am == Arith::Fast { self.k.f_attention } else { self.k.attention };
            launch!(af, Dim { grid: (rows as u32, 24, 1), block: (128, 1, 1), smem: 0 }, self.stream();
                    s.q, s.rq, lw.rel_proj, ksrc, gl, n0_, tb_, maxk, s.scores, s.o, s.lse).map_err(|e| e.to_string())?;
        }
        self.sync_probe(probe, "attn_lse", vi, s.lse, &[t, 24], DT::F32)?;
        launch!(self.k.attn_gate, self.ew(t * 3072), self.stream(); s.o, s.lse, s.gate, s.sink, t_, s.core).map_err(|e| e.to_string())?;
        self.sync_probe(probe, "attn_core", vi, s.core, &[t, 3072], DT::Bf16)?;
        self.mark(C_PROJ);
        self.proj_wo(lw, s.core, t, self.conv_stage(vis.index, 2, t))
    }

    /// Where this call's K / V rows go, and where the attention reads keys.
    fn kv_targets(&self, vis: &Visit, n0: u64, t: usize) -> Result<(RowDst, RowDst, KSrc), String> {
        if vis.global {
            if let Some(oracle) = self.oracle.borrow().as_ref() { return oracle.targets(vis.stream, n0); }
        }
        let dtype = if vis.global { self.cfg.kv } else { self.swa_dtype };
        let elem = dtype.bytes() as i32;
        let dt = match dtype {
            Dtype::Fp8 => 0,
            Dtype::Bf16 => 1,
        };
        let row = KVW as i32 * elem;
        if vis.global {
            let kind = &self.kv.kinds[0];
            let table = self.rt.arena.ptr + kind.table_off + 16 + 16 * kind.rings.len() as u64;
            let plane = self.cfg.e as i64 * row as i64;
            let s = vis.stream as i64;
            let mk = |kv: i64| RowDst { extents: table, n0: n0 as i64, plane_off: (2 * s + kv) * plane, cap: self.cfg.e as i32, row_bytes: row, dtype: dt, ..Default::default() };
            let ks = KSrc { extents: table, k_plane: 2 * s * plane, v_plane: (2 * s + 1) * plane, e: self.cfg.e as i32, row_bytes: row, dtype_global: dt, ..Default::default() };
            Ok((mk(0), mk(1), ks))
        } else {
            let cap = self.kv.kinds[0].rings[0].cap() as i32;
            let st = |kv: usize| self.swa_stage_plan.current(self.s.stage_swa, self.s.work_swa, vis.stream, kv, t);
            let d = |kv: usize| RowDst { chunk: st(kv), n0: n0 as i64, cap, row_bytes: row, chunk_stride: row, dtype: dt, ..Default::default() };
            let src = |kv: usize| RowSrc { ring: self.ring_base(0, 2 * vis.stream + kv), chunk: st(kv), n0: n0 as i64, cap, row_bytes: row, chunk_stride: row, dtype: dt };
            Ok((d(0), d(1), KSrc { k: src(0), v: src(1), ..Default::default() }))
        }
    }

    fn moe(&self, vis: &Visit, x: u64, t: usize, out: u64, skip_combine: bool, probe: &mut Option<&mut dyn Probe>) -> Result<(), String> {
        let lw = &self.lw[vis.layer];
        let vi = Some(vis.index);
        let s = &self.s;
        self.mark(C_ROUTER);
        let (t_, rs) = (t as i32, 8.0f32);
        if let (Some(dk), Arith::Fast, Arith::Fast) = (&self.dk, self.modes.small_ops, self.modes.experts) {
            if t == 1 && probe.is_none() && self.loaded[vis.layer] && self.fused_route_ok()
                && !cfg!(feature = "offload-drop") && env_on("INKLING_ROUTE_QUANT") {
                let mx = self.rt.geometry[vis.layer].format == ExpertFormat::Mxfp8;
                // With a residency manager attached (exact KV mode with fused routing, task exact-kv-adaptive-alias)
                // slot-table entries may be host aliases of non-resident experts: no predicted-expert prefetch there,
                // the shorter routing chain alone (same bits).
                // INKLING_ROUTE_FAST_RES chooses the behaviour under a residency manager: 1 = shorter chain without
                // prefetch, 2 = prefetch every predicted slot (host aliases included), 3 = prefetch only slots inside
                // the device arena (aliases skipped). Measured choice in results/2026-11-30-verify-clean-floor.
                let res = self.residency.borrow().is_some();
                let rf = match route_fast() { 2 if res => route_fast_res(), x => x };
                if rf == 2 || rf == 3 {
                    // task router-latency: the shorter routing chain (same ids / gammas / grp / codes as
                    // k_route_quant_v2) plus 16 CTAs that prefetch the w13 of k predicted experts into L2 while the
                    // router runs. Predictor: the previous loop pass at this layer (same token) on loop passes 2-3,
                    // else this visit's previous token. No residency manager here, so every slot-table entry is a
                    // resident slot; a wrong guess only costs bus time inside the window.
                    let pred_visit = if vis.pass >= 1 { vis.index - 12 } else { vis.index };
                    let pred = s.route_hist + (pred_visit * 32) as u64;
                    let hist = s.route_hist + (vis.index * 32) as u64;
                    let table = self.rt.region_ptr(SLOT_TABLES) + (vis.layer * N_EXPERTS * 8) as u64;
                    let bytes = self.rt.geometry[vis.layer].part_offset_in_slot(2) as i32;
                    let (f, k) = if mx { (dk.route_fast_pfh_mx, route_pf_k_mx()) } else { (dk.route_fast_pfh_nv, route_pf_k()) };
                    let (res_lo, res_hi) = if rf == 3 { (self.rt.arena.ptr, self.rt.arena.ptr + self.rt.arena.bytes as u64) } else { (0u64, u64::MAX) };
                    launch_small!(f, Dim::new((17 + 16, 1, 1), 256, 0), self.stream();
                        x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas, s.grp, s.qc1, s.qs1, s.amax1,
                        pred, table, k, bytes, hist, res_lo, res_hi)
                        .map_err(|e| e.to_string())?;
                } else if rf == 1 {
                    // the shorter chain alone; rlogits row 1 holds the select values
                    let (noflag, nodbg) = (0u64, 0u64);
                    let f = if mx { dk.route_fast_mx } else { dk.route_fast_nv };
                    launch_small!(f, Dim::new((17, 1, 1), 256, 0), self.stream();
                        x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas, s.grp, s.qc1, s.qs1, s.amax1,
                        noflag, nodbg)
                        .map_err(|e| e.to_string())?;
                } else {
                    let f = if mx { dk.route_quant_v2_mx } else { dk.route_quant_v2_nv };
                    launch_small!(f, Dim::new((17, 1, 1), 256, 0), self.stream();
                        x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas, s.grp, s.qc1, s.qs1, s.amax1)
                        .map_err(|e| e.to_string())?;
                }
                self.mark(C_EXPERTS);
                if probe.is_none() {
                    self.l2pf_experts(vis.layer, t)?;
                    if t == 1 && l2pf_in_at() == 1 && vis.index + 1 < self.visits.len() { self.l2_prefetch(self.visits[vis.index + 1].layer, true, t)?; }
                }
                self.count_expert_hits(vis.layer, t)?;
                return self.moe_production(dk, vis, x, t, out, true, skip_combine);
            }
            // task verify-clean-floor: 2..8-row steps through k_route_fast_m (same bits as k_router + k_group + k_quant).
            // Select values go to rlogits rows 8..15: needs t_max + 8 >= 16 scratch rows.
            // task spec-full-context-alias: also under an AliasOnly manager of exact mode / the automatic alias
            // (fused_route_ok: no routing seam needed there); the prefetch CTAs only touch slots inside the arena
            if (2..=8).contains(&t) && route_fast_m() && self.cfg.t_max >= 8 && probe.is_none() && self.loaded[vis.layer]
                && self.fused_route_ok() && !cfg!(feature = "offload-drop") && env_on("INKLING_ROUTE_QUANT") {
                let mx = self.rt.geometry[vis.layer].format == ExpertFormat::Mxfp8;
                let pfm = route_pf_m();
                if pfm >= 1 {
                    // task verify-clean-floor: + 16 CTAs that prefetch the w13 of the experts most rows of an earlier
                    // multi-row routing of this layer chose: the previous loop pass (same rows) on passes 2-3; with
                    // INKLING_ROUTE_PF_M=2 also this visit's routing of the previous multi-row step elsewhere. L2 only.
                    let hm = s.route_hist + (48 * 8 * 4) as u64;
                    let pred_visit = if vis.pass >= 1 { Some(vis.index - 12) } else if pfm >= 2 { Some(vis.index) } else { None };
                    let pred = hm + (pred_visit.unwrap_or(vis.index) * 80 * 4) as u64;
                    let hist = hm + (vis.index * 80 * 4) as u64;
                    let table = self.rt.region_ptr(SLOT_TABLES) + (vis.layer * N_EXPERTS * 8) as u64;
                    let bytes = self.rt.geometry[vis.layer].part_offset_in_slot(2) as i32;
                    let k = if pred_visit.is_none() { 0 } else if mx { route_pf_km_mx() } else { route_pf_km() };
                    let (res_lo, res_hi) = (self.rt.arena.ptr, self.rt.arena.ptr + self.rt.arena.bytes as u64);
                    let f = if mx { dk.route_fast_mpf_mx } else { dk.route_fast_mpf_nv };
                    launch_small!(f, Dim::new((17 + 16, t as u32, 1), 256, 0), self.stream();
                        x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas, s.grp, s.qc1, s.qs1, s.amax1,
                        pred, table, k, bytes, hist, res_lo, res_hi)
                        .map_err(|e| e.to_string())?;
                } else {
                let f = if mx { dk.route_fast_m_mx } else { dk.route_fast_m_nv };
                launch_small!(f, Dim::new((17, t as u32, 1), 256, 0), self.stream();
                    x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas, s.grp, s.qc1, s.qs1, s.amax1)
                    .map_err(|e| e.to_string())?;
                }
                self.mark(C_EXPERTS);
                if probe.is_none() {
                    self.l2pf_experts(vis.layer, t)?;
                    if t == 1 && l2pf_in_at() == 1 && vis.index + 1 < self.visits.len() { self.l2_prefetch(self.visits[vis.index + 1].layer, true, t)?; }
                }
                self.count_expert_hits(vis.layer, t)?;
                return self.moe_production(dk, vis, x, t, out, true, skip_combine);
            }
            // task verify-row-cost: the same single launch for 2..8-row verify steps (same bits as the split kernels).
            // Opt-in (INKLING_ROUTE_QUANT_M=1): measured neutral at 4k (CUPTI: router -0.27 ms, experts +0.27 ms per
            // 8-row step; the split kernels already overlap through PDL, the cost is the ids -> w13 dependency).
            if (2..=8).contains(&t) && probe.is_none() && self.loaded[vis.layer] && self.fused_route_ok()
                && !cfg!(feature = "offload-drop") && env_on("INKLING_ROUTE_QUANT")
                && std::env::var("INKLING_ROUTE_QUANT_M").map_or(false, |v| v == "1") {
                let mx = self.rt.geometry[vis.layer].format == ExpertFormat::Mxfp8;
                let f = if mx { dk.route_quant_m_mx } else { dk.route_quant_m_nv };
                launch_small!(f, Dim::new((17, t as u32, 1), 256, 0), self.stream();
                    x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas, s.grp, s.qc1, s.qs1, s.amax1)
                    .map_err(|e| e.to_string())?;
                self.mark(C_EXPERTS);
                if probe.is_none() {
                    self.l2pf_experts(vis.layer, t)?;
                    if t == 1 && l2pf_in_at() == 1 && vis.index + 1 < self.visits.len() { self.l2_prefetch(self.visits[vis.index + 1].layer, true, t)?; }
                }
                self.count_expert_hits(vis.layer, t)?;
                return self.moe_production(dk, vis, x, t, out, true, skip_combine);
            }
        }
        if t >= 512 && self.modes.small_ops == Arith::Fast && prefill_tc_router() {
            // task long-prefill-speed (from t/neon-exp): router logits as one tensor-core GEMM, then top-8
            self.proj(x, D as i64, lw.router, 128, D, t, s.rlogits, 128, 1)?;
            self.sync_probe(probe, "router_logits", vi, s.rlogits, &[t, 128], DT::F32)?;
            launch!(self.k.route, Dim::new((t.div_ceil(64) as u32, 1, 1), 64, 0), self.stream(); s.rlogits, lw.router_bias, t_, rs, s.ids, s.gammas)
                .map_err(|e| e.to_string())?;
        } else if let (Some(dk), Arith::Fast) = (&self.dk, self.modes.small_ops) {
            launch_small!(dk.router, Dim::new((16, t as u32, 1), 256, 0), self.stream(); x, lw.router, lw.router_bias, rs, s.rlogits, s.counters, s.ids, s.gammas)
                .map_err(|e| e.to_string())?;
            self.sync_probe(probe, "router_logits", vi, s.rlogits, &[t, 128], DT::F32)?;
        } else {
            self.linear_m(self.modes.small_ops, x, D as i64, lw.router, 128, D, t, s.rlogits, 128, 1)?;
            self.sync_probe(probe, "router_logits", vi, s.rlogits, &[t, 128], DT::F32)?;
            launch!(self.k.route, Dim::new((t.div_ceil(64) as u32, 1, 1), 64, 0), self.stream(); s.rlogits, lw.router_bias, t_, rs, s.ids, s.gammas)
                .map_err(|e| e.to_string())?;
        }
        self.sync_probe(probe, "experts", vi, s.ids, &[t, 8], DT::I32)?;
        #[cfg(feature = "offload-drop")]
        if let (Some((min_rank, renorm)), true) = (self.drop_pass3.get(), (30..42).contains(&vis.index)) {
            if let Some(manager) = self.residency.borrow_mut().as_mut() {
                let n = manager.drop_nonresident(&self.rt, vis.layer, s.ids, s.gammas, t, min_rank, renorm)?;
                self.drop_count.set(self.drop_count.get() + n as u64);
            }
        }
        self.prepare_expert_residency(vis.layer, s.ids, t)?;
        self.count_expert_hits(vis.layer, t)?;
        self.sync_probe(probe, "expert_weights", vi, s.gammas, &[t, 8], DT::F32)?;
        if !self.loaded[vis.layer] {
            // experts of this layer are not in slots (partial-model runs): leave moe_out to the probe
            return cuda::memset_d8_async(out, 0, t * D * 2, self.stream()).map_err(|e| e.to_string());
        }
        self.mark(C_EXPERTS);
        if self.modes.experts == Arith::Fast {
            if let Some(dk) = &self.dk {
                return self.moe_production(dk, vis, x, t, out, false, skip_combine);
            }
        }
        let r = 8 * t;
        self.need(self.modes.experts, "experts")?;
        let table = self.rt.region_ptr(SLOT_TABLES) + (vis.layer * N_EXPERTS * 8) as u64;
        let g = &self.rt.geometry[vis.layer];
        let mx = (g.format == ExpertFormat::Mxfp8) as i32;
        let (w13, s13, w2, s2) = (0i64, g.part_offset_in_slot(1) as i64, g.part_offset_in_slot(2) as i64, g.part_offset_in_slot(3) as i64);
        let (r_, n_, k1, k2, rep8, rep1) = (r as i32, D as i32, D as i32, 1152i32, 8i32, 1i32);
        if mx == 0 {
            launch!(self.k.quant_nvfp4, Dim::new((r as u32, 1, 1), 128, 0), self.stream(); x, k1, rep8, s.a1, s.amax1).map_err(|e| e.to_string())?;
        } else {
            launch!(self.k.quant_mxfp8, Dim::new((r as u32, 1, 1), 128, 0), self.stream(); x, k1, rep8, s.a1).map_err(|e| e.to_string())?;
        }
        let ggrid = Dim::new((D.div_ceil(8) as u32, r as u32, 1), 256, 0);
        let eg = if self.modes.experts == Arith::Fast { self.k.f_expert_gemm } else { self.k.expert_gemm };
        launch!(eg, ggrid, self.stream(); s.a1, s.ids, table, w13, s13, n_, k1, mx, s.amax1, lw.amax13, lw.rcp13, r_, s.gu)
            .map_err(|e| e.to_string())?;
        let (i_, gc, uc) = (1152i32, 4.0f32, 25.0f32);
        launch!(self.k.swiglu, self.ew(r * 1152), self.stream(); s.gu, s.gammas, r_, i_, gc, uc, s.h).map_err(|e| e.to_string())?;
        if mx == 0 {
            launch!(self.k.quant_nvfp4, Dim::new((r as u32, 1, 1), 128, 0), self.stream(); s.h, k2, rep1, s.a2, s.amax2).map_err(|e| e.to_string())?;
        } else {
            launch!(self.k.quant_mxfp8, Dim::new((r as u32, 1, 1), 128, 0), self.stream(); s.h, k2, rep1, s.a2).map_err(|e| e.to_string())?;
        }
        launch!(eg, ggrid, self.stream(); s.a2, s.ids, table, w2, s2, n_, k2, mx, s.amax2, lw.amax2, lw.rcp2, r_, s.down)
            .map_err(|e| e.to_string())?;
        let d_ = D as i32;
        launch!(self.k.combine, self.ew(t * D), self.stream(); s.down, t_, d_, out).map_err(|e| e.to_string())
    }
}

impl Engine {
    /// MoE with kernel-decode-fusion's kernels: packed quantizers, grouped block-scaled mma for w13
    /// and w2, swiglu fused with the w2 quantizer. Groups hold at most 8 tokens, so longer chunks run
    /// in 8-token sub-batches (each row's bits do not depend on the batch).
    /// Prefill MoE with kernel-decode's wide-n experts: quantize -> k_group_wide -> w13_wide ->
    /// swiglu-quant -> w2_wide -> combine, all with PDL. Bits equal the decode kernels' per row.
    fn moe_prefill(&self, dk: &DecodeK, vis: &Visit, x: u64, t: usize, out: u64) -> Result<(), String> {
        let lw = &self.lw[vis.layer];
        let s = &self.s;
        let table = self.rt.region_ptr(SLOT_TABLES) + (vis.layer * N_EXPERTS * 8) as u64;
        let g = &self.rt.geometry[vis.layer];
        let mx = g.format == ExpertFormat::Mxfp8;
        let (w13, s13, w2, s2) = (0i64, g.part_offset_in_slot(1) as i64, g.part_offset_in_slot(2) as i64, g.part_offset_in_slot(3) as i64);
        let (d_, k2, i_, gc, uc) = (D as i32, 1152i32, 1152i32, 4.0f32, 25.0f32);
        let xs = D as i64;
        let r = 8 * t;
        let r_ = r as i32;
        let maxit = (r / 64 + 128) as u32;
        // grouping scratch inside grp: start[128], cnt[128], perm[R], items[1 + 2 maxit]
        let (start, cnt, perm) = (s.grp, s.grp + 128 * 4, s.grp + 256 * 4);
        let items = perm + (r * 4) as u64;
        if mx {
            launch_pdl!(dk.quant_mxfp8, Dim::new((t as u32, 1, 1), 128, 0), self.stream(); x, xs, d_, s.qc1, s.qs1).map_err(|e| e.to_string())?;
        } else {
            launch_pdl!(dk.quant_nvfp4, Dim::new((t as u32, 1, 1), 160, 0), self.stream(); x, xs, d_, s.qc1, s.qs1, s.amax1).map_err(|e| e.to_string())?;
        }
        launch_pdl!(dk.group_wide, Dim::new((1, 1, 1), 1024, 0), self.stream(); s.ids, r_, start, cnt, perm, items).map_err(|e| e.to_string())?;
        let (adiv8, adiv1) = (8i32, 1i32);
        // task prefill-constant-part: NVFP4 layers use the MT-4 instantiations (byte-identical, fewer activation re-reads)
        let mt4 = if mx || !prefill_moe_mt4() { None } else { self.prefill_blend.as_ref() };
        let (f13, sm13, mt13) = if mx { (dk.mx_w13_w, 38272, 1) } else if let Some(pb) = mt4 { (pb.nv_w13_mt4, 83968, 4) } else { (dk.nv_w13_w, 41984, 2) };
        let (b13, b2) = (g.part_offset_in_slot(2), g.bytes - g.part_offset_in_slot(2));
        crate::cuda::prof::hint(r.min(N_EXPERTS) as u64 * b13);
        launch_pdl!(f13, Dim::new(((D / (16 * mt13)) as u32, maxit, 1), 256, sm13), self.stream();
                    s.qc1, s.qs1, s.amax1, adiv8, start, cnt, perm, items, table, w13, s13, d_, d_, lw.amax13, lw.rcp13, s.gu).map_err(|e| e.to_string())?;
        if mx {
            launch_pdl!(dk.swq_mxfp8, Dim::new((r as u32, 1, 1), 128, 0), self.stream(); s.gu, s.gammas, r_, i_, gc, uc, s.qc2, s.qs2).map_err(|e| e.to_string())?;
        } else {
            launch_pdl!(dk.swq_nvfp4_fast, Dim::new((r as u32, 1, 1), 288, 0), self.stream(); s.gu, s.gammas, r_, i_, gc, uc, s.qc2, s.qs2, s.amax2).map_err(|e| e.to_string())?;
        }
        let (f2, sm2, mt2) = if mx { (dk.mx_w2_w, 38528, 2) } else if let Some(pb) = mt4 { (pb.nv_w2_mt4, 42496, 4) } else { (dk.nv_w2_w, 21248, 2) };
        crate::cuda::prof::hint(r.min(N_EXPERTS) as u64 * b2);
        launch_pdl!(f2, Dim::new(((D / (16 * mt2)) as u32, maxit, 1), 256, sm2), self.stream();
                    s.qc2, s.qs2, s.amax2, adiv1, start, cnt, perm, items, table, w2, s2, d_, k2, lw.amax2, lw.rcp2, s.down).map_err(|e| e.to_string())?;
        let t_ = t as i32;
        launch!(self.k.combine, self.ew(t * D), self.stream(); s.down, t_, d_, out).map_err(|e| e.to_string())
    }
    /// `routed`: k_route_quant already wrote ids, gammas, grp and the w13 input codes (T = 1).
    fn moe_production(&self, dk: &DecodeK, vis: &Visit, x: u64, t: usize, out: u64, routed: bool, skip_combine: bool) -> Result<(), String> {
        // kernel-decode's staged pipeline: grouping, then the activation quantizer, w13, swiglu +
        // quantizer and w2 with programmatic dependent launch (each kernel's weight fetch overlaps
        // the previous kernel), then the combine. A decode / verify step (t <= 8) groups with k_group;
        // a prefill chunk groups all 8t rows by expert (e_group_sorted). Same bits either way.
        let lw = &self.lw[vis.layer];
        let s = &self.s;
        let table = self.rt.region_ptr(SLOT_TABLES) + (vis.layer * N_EXPERTS * 8) as u64;
        let g = &self.rt.geometry[vis.layer];
        let mx = g.format == ExpertFormat::Mxfp8;
        let (s13, w2, s2) = (g.part_offset_in_slot(1) as i64, g.part_offset_in_slot(2) as i64, g.part_offset_in_slot(3) as i64);
        let w13 = 0i64;
        let (d_, k2, i_, gc, uc) = (D as i32, 1152i32, 1152i32, 4.0f32, 25.0f32);
        let xs = D as i64;
        let r = 8 * t;
        let r_ = r as i32;
        if t > self.decode_family_rows {
            return self.moe_prefill(dk, vis, x, t, out);
        }
        let ng = r as u32;
        if routed {
        } else if t > 8 {
        // task copy-chain-15: 9..16-row steps: k_group16 (R <= 128; an expert chosen by more than 8 rows gets a second
        // group, since a group is one 8-column mma tile); the expert GEMMs are unchanged, each column independent
        launch_small!(dk.group16, Dim::new((1, 1, 1), 128, 0), self.stream(); s.ids, r_, s.grp).map_err(|e| e.to_string())?;
        if mx {
            launch_pdl!(dk.quant_mxfp8, Dim::new((t as u32, 1, 1), 128, 0), self.stream(); x, xs, d_, s.qc1, s.qs1).map_err(|e| e.to_string())?;
        } else {
            launch_pdl!(dk.quant_nvfp4, Dim::new((t as u32, 1, 1), 160, 0), self.stream(); x, xs, d_, s.qc1, s.qs1, s.amax1).map_err(|e| e.to_string())?;
        }
        } else {
        launch_small!(dk.group, Dim::new((1, 1, 1), 64, 0), self.stream(); s.ids, r_, s.grp).map_err(|e| e.to_string())?;
        // w13 input: one quantization per token (the 8 rows of a token share it: adiv = 8)
        if mx {
            launch_pdl!(dk.quant_mxfp8, Dim::new((t as u32, 1, 1), 128, 0), self.stream(); x, xs, d_, s.qc1, s.qs1).map_err(|e| e.to_string())?;
        } else {
            launch_pdl!(dk.quant_nvfp4, Dim::new((t as u32, 1, 1), 160, 0), self.stream(); x, xs, d_, s.qc1, s.qs1, s.amax1).map_err(|e| e.to_string())?;
        }
        }
        let (adiv8, adiv1) = (8i32, 1i32);
        let (f13, sm13) = if mx { (dk.mx_w13_s, 38272) } else { (dk.nv_w13_s, 20992) };
        // gpuprof manifest: expert bytes read through the slot table (exact for T = 1: 8 distinct experts; an upper bound above)
        let (b13, b2) = (g.part_offset_in_slot(2), g.bytes - g.part_offset_in_slot(2));
        crate::cuda::prof::hint(r.min(N_EXPERTS) as u64 * b13);
        launch_pdl!(f13, Dim::new(((D / 16) as u32, ng, 1), 128, sm13), self.stream();
                    s.qc1, s.qs1, s.amax1, adiv8, s.grp, table, w13, s13, d_, d_, lw.amax13, lw.rcp13, s.gu).map_err(|e| e.to_string())?;
        if mx {
            launch_pdl!(dk.swq_mxfp8, Dim::new((r as u32, 1, 1), 128, 0), self.stream(); s.gu, s.gammas, r_, i_, gc, uc, s.qc2, s.qs2).map_err(|e| e.to_string())?;
        } else {
            launch_pdl!(dk.swq_nvfp4_fast, Dim::new((r as u32, 1, 1), 288, 0), self.stream(); s.gu, s.gammas, r_, i_, gc, uc, s.qc2, s.qs2, s.amax2).map_err(|e| e.to_string())?;
        }
        if routed && t == 1 && l2pf_in_at() == 2 && vis.index + 1 < self.visits.len() { self.l2_prefetch(self.visits[vis.index + 1].layer, true, t)?; }
        let (f2, sm2) = if mx { (dk.mx_w2_s, 38528) } else { (dk.nv_w2_s, 21248) };
        crate::cuda::prof::hint(r.min(N_EXPERTS) as u64 * b2);
        launch_pdl!(f2, Dim::new(((D / 32) as u32, ng, 1), 128, sm2), self.stream();
                    s.qc2, s.qs2, s.amax2, adiv1, s.grp, table, w2, s2, d_, k2, lw.amax2, lw.rcp2, s.down).map_err(|e| e.to_string())?;
        if skip_combine {
            return Ok(());
        }
        let t_ = t as i32;
        launch!(self.k.combine, self.ew(t * D), self.stream(); s.down, t_, d_, out).map_err(|e| e.to_string())
    }
}

/// The default engine configuration for a full forward.
pub fn full_config(snapshot: PathBuf, kv: Dtype, capacity: u64, t_max: u32, layers: Vec<usize>, arena_mib: u64) -> EngineConfig {
    EngineConfig { snapshot, arena_bytes: arena_mib * MIB, kv, e: 4096, capacity, t_max, expert_layers: layers, host_snap_bytes: 256 * MIB }
}

pub fn no_eviction() -> NoEviction {
    NoEviction
}

#[cfg(test)]
mod residency_integration_tests {
    #[test]
    fn snapshot_fallback_is_only_for_atomic_allocation_failures() {
        for error in [NoMoveError::WouldMoveSlots, NoMoveError::NoCapacity] {
            assert_eq!(snapshot_can_fallback(&KvError::SnapshotAllocation(error)), Some(error));
        }
        for error in [KvError::SnapshotAllocation(NoMoveError::InvalidRequest), KvError::Busy,
            KvError::Resource("CUDA copy failed".into())] {
            assert_eq!(snapshot_can_fallback(&error), None);
        }
    }

    #[test]
    fn boundary_receipt_deltas_keep_physical_moves_distinct_from_cached_experts() {
        let before = BoundaryStats { slots_moved: 7, experts_evicted: 10 };
        let after = BoundaryStats { slots_moved: 9, experts_evicted: 110 };
        assert_eq!(after.since(before), BoundaryStats { slots_moved: 2, experts_evicted: 100 });
        assert_eq!(before.since(after), BoundaryStats::default());
    }

    use super::*;

    #[test]
    fn preflight_limits_are_logical_and_checked() {
        assert!(validate_forward_request(&[7], 16, 17, 8, 1).is_ok());
        assert!(validate_forward_request(&[7, 8], 16, 17, 8, 1).unwrap_err().starts_with("CAPACITY_EXCEEDED:"));
        assert!(validate_forward_request(&[7], MODEL_CONTEXT_TOKENS - 1, u64::MAX, 8, 1).is_ok());
        assert!(validate_forward_request(&[7, 8], MODEL_CONTEXT_TOKENS - 1, u64::MAX, 8, 1).is_err());
        assert!(validate_forward_request(&[7], u64::MAX, u64::MAX, 8, 1).unwrap_err().starts_with("CAPACITY_EXCEEDED:"));
    }

    #[test]
    fn preflight_rejects_bad_rows_and_tokens_without_touching_state() {
        for (ids, max_rows, logits) in [(&[][..], 8, 0), (&[1, 2][..], 1, 1),
                                       (&[1][..], 8, 2), (&[VOCAB as u32][..], 8, 1)] {
            assert!(validate_forward_request(ids, 0, 128, max_rows, logits).is_err());
        }
        assert!(validate_forward_request(&[0, VOCAB as u32 - 1], 0, 2, 2, 0).is_ok());
    }

    #[test]
    fn readiness_gate_precedes_graph_preference() {
        for requested in [false, true] {
            for probe in [false, true] {
                assert!(graph_policy(false, Some((false, false)), requested, probe).is_err());
                assert!(graph_policy(true, None, requested, probe).is_err());
                assert!(graph_policy(true, Some((true, true)), requested, probe).is_err());
            }
        }
    }

    #[test]
    fn route_dma_falls_back_and_alias_only_preserves_graphs() {
        assert!(!graph_policy(false, Some((true, false)), true, false).unwrap());
        assert!(graph_policy(false, Some((true, true)), true, false).unwrap());
        assert!(!graph_policy(false, Some((true, true)), true, true).unwrap());
        assert!(graph_policy(false, None, true, false).unwrap());
        assert!(!graph_policy(false, None, false, false).unwrap());
    }

    #[test]
    fn prepare_counters_are_nonwrapping_metadata() {
        let mut total = ResidencyCounters::default();
        total.record(PrepareStats { distinct: 8, hits: 3, promotions: 4, fallback: 1,
                                    evictions: 2, promotion_payload_bytes: 1024, ..Default::default() });
        total.record(PrepareStats::default()); // AliasOnly still records seam invocation.
        assert_eq!((total.prepare_calls, total.distinct, total.hits, total.promotions, total.fallback), (2, 8, 3, 4, 1));
        assert_eq!((total.evictions, total.promotion_payload_bytes), (2, 1024));
        total.prepare_calls = u64::MAX;
        total.record(PrepareStats::default());
        assert_eq!(total.prepare_calls, u64::MAX);
    }
}

#[cfg(test)]
mod tail_stage_tests {
    use super::*;
    use crate::kv::slot_runs;

    #[test]
    fn fixed_visit_scratch_preserves_every_simultaneous_range() {
        let cfg = storage_config(Dtype::Fp8, 512);
        let (_, swa, conv) = target_state_layout(&cfg, Dtype::Fp8);
        let base = 0x1000_0000;
        let ordinary_bytes = scratch_bytes_for(512, cfg.capacity, &swa, &conv, true);
        let reuse = VisitScratchReuse::for_rows(512, VisitPhases::Off);
        assert_eq!(ordinary_bytes, 480_274_944);
        assert_eq!(reuse.saved_bytes(), 63_872_768);
        let candidate_bytes = ordinary_bytes - reuse.saved_bytes();
        let (stock, _) = build_scratch(base, ordinary_bytes, 512, cfg.capacity, &swa, &conv, true, None);
        let (shared, _) = build_scratch(base, candidate_bytes, 512, cfg.capacity, &swa, &conv, true, Some(&reuse));
        let layout = |s: &Scratch| [
            (s.gu, reuse.moe_bytes[0]), (s.down, reuse.moe_bytes[1]),
            (s.qc1, reuse.moe_bytes[2]), (s.qs1, reuse.moe_bytes[3]),
            (s.qc2, reuse.moe_bytes[4]), (s.qs2, reuse.moe_bytes[5]),
        ];
        let disjoint = |mut ranges: Vec<(u64, usize)>| {
            ranges.sort_unstable();
            assert!(ranges.iter().all(|(start, _)| start % 256 == 0));
            assert!(ranges.windows(2).all(|r| r[0].0 + r[0].1 as u64 <= r[1].0));
        };
        let partial = global_partial_bytes(cfg.capacity);
        let prefill = 8 * (3 * (512 + 8) + 128) * 3 * 130 * 4;
        let mut stock_ranges = layout(&stock).to_vec();
        stock_ranges.extend([(stock.la_part, reuse.local_bytes), (stock.a_part, partial), (stock.a_pscr, prefill)]);
        disjoint(stock_ranges);
        disjoint(layout(&shared).to_vec());
        assert!(layout(&shared).iter().all(|(p,n)| *p >= shared.a_part && *p + *n as u64 <= shared.a_part + partial as u64));
        assert_eq!(shared.la_part, shared.a_part);
        // Wide attention needs both ranges at once. Group reduction and local synchronization
        // counters have their own locations and survive the visit workspace being overwritten.
        disjoint(vec![(shared.a_part, partial), (shared.a_pscr, prefill),
                      (shared.a_gpart, (32 + 1) * 8 * 24 * 130 * 4), (shared.la_ctr, LA_GROUPS * 8 * 4)]);
        // End-to-end pointer delta checks agreement between the reservation and Bump.
        assert_eq!(stock.am_ctr - shared.am_ctr, reuse.saved_bytes());
        assert!(shared.am_ctr + ((LOGIT_ROWS + 1) * 4) as u64 <= base + candidate_bytes);
    }

    fn storage_config(global: Dtype, t_max: u32) -> EngineConfig {
        EngineConfig { snapshot: PathBuf::new(), arena_bytes: 28000 * MIB, kv: global,
            e: 4096, capacity: MODEL_CONTEXT_TOKENS, t_max, expert_layers: Vec::new(), host_snap_bytes: 0 }
    }

    #[test]
    fn phase_scratch_covers_padded_shapes_and_live_ranges() {
        fn disjoint(mut ranges: Vec<(u64, usize)>) {
            ranges.retain(|r| r.1 != 0);
            ranges.sort_unstable();
            assert!(ranges.iter().all(|&(p, _)| p % 256 == 0));
            assert!(ranges.windows(2).all(|r| r[0].0 + r[0].1 as u64 <= r[1].0));
        }
        let cfg = storage_config(Dtype::Fp8, 512);
        let (_, swa, conv) = target_state_layout(&cfg, Dtype::Fp8);
        let ordinary = scratch_bytes_for(512, cfg.capacity, &swa, &conv, true);
        let base = 0x5000_0000;
        let (stock, _) = build_scratch(base, ordinary, 512, cfg.capacity, &swa, &conv, true, None);
        let t = 512 + 8;
        let td = t * D;
        let partial = global_partial_bytes(cfg.capacity);
        let prefill = 8 * (3 * t + 128) * 3 * 130 * 4;
        for (phases, extra, reserved) in [(VisitPhases::Controller, 57_574_400, 358_827_776),
                                          (VisitPhases::Full, 77_475_840, 338_926_336)] {
            let layout = VisitScratchReuse::for_rows(512, phases);
            let (_, sizing) = build_scratch(0, ordinary, 512, cfg.capacity, &swa, &conv, true, Some(&layout));
            assert_eq!(sizing, extra);
            assert_eq!(ordinary - layout.saved_bytes() - extra, reserved);
            let (s, bound) = build_scratch(base, reserved, 512, cfg.capacity, &swa, &conv, true, Some(&layout));
            assert_eq!(bound, sizing);
            assert_eq!(stock.am_ctr - s.am_ctr, ordinary - reserved);
            assert!(s.am_ctr + ((LOGIT_ROWS + 1) * 4) as u64 <= base + reserved);

            let ctl = [(s.inputs[0], 3*td*4), (s.inputs[1], 3*td*4), (s.xs, 3*td*2),
                       (s.pair, 2*td*2), (s.hidden, t*64*2), (s.g, td*4), (s.f, td*4),
                       (s.blend, td*4), (s.embed_rows, td*2)];
            let pp = [(s.qraw, t*3072*2), (s.rraw, t*384*2), (s.kdyn, t*32*2), (s.vdyn, t*32*2),
                      (s.yk, t*KVW*2), (s.yv, t*KVW*2), (s.k, t*KVW*2), (s.v, t*KVW*2),
                      (s.attn_out, td*2), (s.mix, td*4), (s.mlp_in, td*2), (s.y, td*2)];
            assert!(ctl.iter().all(|&(p,n)| p >= s.a_part + layout.moe_span() && p + n as u64 <= s.a_part + partial as u64));
            if phases == VisitPhases::Full {
                assert!(pp.iter().all(|&(p,n)| p >= s.a_pscr && p + n as u64 <= s.a_pscr + prefill as u64));
            } else {
                let mut dedicated = pp.to_vec();
                dedicated.push((s.a_pscr, prefill));
                disjoint(dedicated);
            }
            // The controller, projection, blend, MoE, and post-MoE slices can all
            // be accounted for independently, including down while next_buf is written.
            let mut visits = ctl.to_vec();
            visits.extend(pp);
            visits.extend([s.gu,s.down,s.qc1,s.qs1,s.qc2,s.qs2].into_iter().zip(layout.moe_bytes));
            disjoint(visits);
            assert_eq!(s.la_part, s.a_part);
            assert!(layout.local_bytes as u64 <= layout.moe_span());

            // Both complete scan workspaces alongside scan operands, residual/message
            // state, persistent route/counter words, private tails and public outputs.
            let mut scan = vec![(s.a_part, partial), (s.a_pscr, prefill), (s.a_bias, t*H*1024*2),
                (s.a_gpart, (part_keys(cfg.capacity).div_ceil(1024*32)+1)*8*24*130*4),
                (s.q,t*3072*2), (s.rq,t*384*2), (s.gate,t*3072*2), (s.sink,t*24*2), (s.o,t*3072*4),
                (s.core,t*3072*2), (s.lse,t*24*4), (s.messages,4*td*4), (s.dests,td*4),
                (s.stage_swa,swa.tail_bytes), (s.work_swa,swa.work_bytes),
                (s.stage_conv,conv.tail_bytes), (s.work_conv,conv.work_bytes), (s.stage_head,td*2),
                (s.logits,LOGIT_ROWS*VOCAB*4), (s.ids,t*8*4), (s.route_hist,48*8*4+ROUTE_HIST_M_BYTES),
                (s.counters,4*(t+64)), (s.ctr_m,4*BLEND_M_ROWS*4), (s.la_ctr,LA_GROUPS*8*4)];
            assert_eq!(s.blocks.len(), 12);
            scan.extend(s.blocks.iter().map(|&p| (p, td*2)));
            disjoint(scan);
        }
    }

    #[test]
    fn separate_swa_dtype_covers_persistent_private_and_host_geometry() {
        for global in [Dtype::Fp8, Dtype::Bf16] {
            let cfg = storage_config(global, 2048);
            let (fp8, fp8_stage, fp8_conv) = target_state_layout(&cfg, Dtype::Fp8);
            let (bf16, bf16_stage, bf16_conv) = target_state_layout(&cfg, Dtype::Bf16);
            for kvc in [&fp8, &bf16] {
                let log = kvc.kinds[0].global.as_ref().unwrap();
                assert_eq!(log.dtype_new, global);
                assert_eq!(log.extent_bytes(cfg.e, log.dtype_new), 8 * 2 * 4096 * 1024 * global.bytes());
                assert_eq!(kvc.kinds[0].rings[1].row_bytes, [2048, 2048, 4608, 4608].repeat(48));
                assert_eq!(kvc.kinds[0].rings[2].row_bytes, [4608]);
            }
            assert_eq!(fp8.kinds[0].rings[0].row_bytes, vec![1024; 80]);
            assert_eq!(bf16.kinds[0].rings[0].row_bytes, vec![2048; 80]);
            assert_eq!(bf16.kinds[0].rings[0].bytes() - fp8.kinds[0].rings[0].bytes(), 85 * MIB);
            assert_eq!(bf16_stage.tail_bytes - fp8_stage.tail_bytes, 80 * (1088 + 8) * 1024);
            assert_eq!(bf16_stage.work_bytes - fp8_stage.work_bytes, 2 * (2048 + 8) * 1024);
            assert_eq!(bf16_conv.tail_bytes, fp8_conv.tail_bytes);
            assert_eq!(bf16_conv.work_bytes, fp8_conv.work_bytes);
            assert_eq!(crate::kvtest::staging_layout(&bf16).1 - crate::kvtest::staging_layout(&fp8).1, 160 * MIB);
        }
    }

    #[test]
    fn dtype_specific_staging_addresses_stay_within_allocation() {
        for global in [Dtype::Fp8, Dtype::Bf16] {
            for swa in [Dtype::Fp8, Dtype::Bf16] {
                for max_rows in [1, 8, 1088, 1089, 2048] {
                    let (_, stage, _) = target_state_layout(&storage_config(global, max_rows), swa);
                    let width = 1024 * swa.bytes() as usize;
                    for rows in [1, 8.min(max_rows), max_rows] {
                        for group in 0..40 {
                            for stream in 0..2 {
                                let start = stage.current(0, 0, group, stream, rows as usize) as usize;
                                let end = if stage.uses_workspace(rows as usize) {
                                    stage.work_offsets.get(stream + 1).copied().unwrap_or(stage.work_bytes as u64)
                                } else {
                                    stage.tail_offsets.get(2 * group + stream + 1).copied().unwrap_or(stage.tail_bytes as u64)
                                } as usize;
                                assert!(start + (rows as usize).div_ceil(8) * 8 * width <= end);
                                let last = stage.committed_row(2 * group + stream, rows as usize, rows as usize - 1) as usize;
                                assert!(last + width <= stage.tail_bytes);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn capacity_and_padding_never_expand_old_staging() {
        for (groups, cap, widths) in [(48, 67, vec![2048, 2048, 4608, 4608]),
                                     (40, 1088, vec![1024, 1024]),
                                     (40, 1088, vec![2048, 2048])] {
            for max_rows in [1, 3, 8, 64, 65, 67, 68, 69, 71, 72, 1088, 1089, 1116, 1117, 2048, 4096] {
                let plan = TailStagePlan::new(max_rows, cap, groups, &widths);
                let old = groups * (max_rows + 8) * widths.iter().sum::<usize>();
                assert!(plan.work_bytes + plan.tail_bytes <= old);
                for rows in [1, 8.min(max_rows), cap.min(max_rows), max_rows] {
                    let padded = rows.div_ceil(8) * 8;
                    for group in 0..groups {
                        for (stream, &width) in widths.iter().enumerate() {
                            let base = plan.current(0, 0, group, stream, rows) as usize;
                            let allocation_end = if plan.uses_workspace(rows) {
                                plan.work_offsets.get(stream + 1).copied().unwrap_or(plan.work_bytes as u64)
                            } else {
                                plan.tail_offsets.get(group * widths.len() + stream + 1)
                                    .copied().unwrap_or(plan.tail_bytes as u64)
                            } as usize;
                            assert!(base + padded * width <= allocation_end,
                                    "whole-eight-row write crosses bank: max={max_rows} rows={rows} group={group} stream={stream}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn actual_rows_choose_direct_or_workspace_without_decode_copies() {
        let plan = TailStagePlan::new(4096, 67, 48, &[2048, 2048, 4608, 4608]);
        for rows in [1, 3, 8, 64, 65, 67] {
            assert!(!plan.uses_workspace(rows));
            for group in 0..48 {
                for stream in 0..4 {
                    assert!(plan.retention_copy(group, stream, rows).is_none());
                    assert_eq!(plan.current(100, 90000000, group, stream, rows),
                               100 + plan.committed_row(4 * group + stream, rows, 0));
                }
            }
        }
        for rows in [68, 72, 2048, 4096] {
            assert!(plan.uses_workspace(rows));
            for group in 0..48 {
                for stream in 0..4 {
                    let (src, dst, bytes) = plan.retention_copy(group, stream, rows).unwrap();
                    assert_eq!(src, plan.work_offsets[stream] + ((rows - 67) * plan.row_bytes[stream]) as u64);
                    assert_eq!(dst, plan.committed_row(4 * group + stream, rows, rows - 67));
                    assert_eq!(bytes, 67 * plan.row_bytes[stream]);
                }
            }
        }
        // The original layout fallback still commits the correct nonzero j0.
        let fallback = TailStagePlan::new(68, 67, 48, &[2, 2, 4, 4]);
        assert!(!fallback.compact);
        assert_eq!(fallback.committed_row(0, 68, 1), 2);
    }

    fn byte_pattern(call: usize, group: usize, stream: usize, row: usize, byte: usize) -> u8 {
        ((call * 71 + group * 37 + stream * 19 + row * 11 + byte * 3) & 255) as u8
    }

    /// CPU execution model of original full staging versus compact private
    /// staging. The actual KvManager slot_runs and callback convention are used.
    /// Stream widths are reduced to keep exhaustive boundary tests small.
    fn exercise(plan: &TailStagePlan) {
        let streams = plan.groups * plan.row_bytes.len();
        let mut tails = vec![0xA5u8; plan.tail_bytes];
        let mut work = vec![0x5Au8; plan.work_bytes];
        let mut ring: Vec<Vec<u8>> = (0..streams).map(|s| vec![0xCC; plan.cap * plan.row_bytes[s % plan.row_bytes.len()]]).collect();
        let mut expected = ring.clone();
        // Includes multiple wrap boundaries and changing actualT below Tmax.
        let mut n0 = plan.cap as u64 - 1;
        for (call, rows) in [1, 3, 64, 65, 67, 68, 1088, 1089, 2048, 4096, 8, 1].into_iter().enumerate() {
            if rows > plan.max_rows { continue; }
            let before = ring.clone();
            // First attempt fails midway; no private staging operation may
            // mutate live rings. A retry rewrites every needed tail.
            for fail_after in [Some(plan.groups / 2), None] {
                for group in 0..plan.groups {
                    for stream in 0..plan.row_bytes.len() {
                        let width = plan.row_bytes[stream];
                        let offset = plan.current(0, 0, group, stream, rows) as usize;
                        let buffer = if plan.uses_workspace(rows) { &mut work } else { &mut tails };
                        for row in 0..rows {
                            for byte in 0..width {
                                buffer[offset + row * width + byte] = byte_pattern(call, group, stream, row, byte);
                            }
                        }
                        // A source-mutating probe acts before tail retention.
                        buffer[offset + (rows - 1) * width] ^= 0xD3;
                        if let Some((src, dst, bytes)) = plan.retention_copy(group, stream, rows) {
                            tails[dst as usize..dst as usize + bytes].copy_from_slice(&work[src as usize..src as usize + bytes]);
                        }
                    }
                    if fail_after == Some(group) { break; }
                }
                assert_eq!(ring, before, "private retention changed a committed ring before commit");
                if fail_after.is_some() { continue; }
                let keep = rows.min(plan.cap);
                let first = rows - keep;
                for stream in 0..streams {
                    let (group, local) = (stream / plan.row_bytes.len(), stream % plan.row_bytes.len());
                    let width = plan.row_bytes[local];
                    for (slot, off, count) in slot_runs(plan.cap as u64, n0 + first as u64, keep as u64) {
                        let j = first + off as usize;
                        let src = plan.committed_row(stream, rows, j) as usize;
                        if count > 1 {
                            assert_eq!(plan.committed_row(stream, rows, j + 1), src as u64 + width as u64);
                        }
                        let bytes = count as usize * width;
                        ring[stream][slot as usize * width..slot as usize * width + bytes]
                            .copy_from_slice(&tails[src..src + bytes]);
                    }
                    // Independent naive full-stage oracle, including the probe.
                    for j in first..rows {
                        let slot = (n0 as usize + j) % plan.cap;
                        for byte in 0..width {
                            let mut value = byte_pattern(call, group, local, j, byte);
                            if j == rows - 1 && byte == 0 { value ^= 0xD3; }
                            expected[stream][slot * width + byte] = value;
                        }
                    }
                }
            }
            assert_eq!(ring, expected, "compact/full-stage commit differ for call={call}, rows={rows}");
            n0 += rows as u64;
        }
    }

    #[test]
    fn commit_geometry_matches_full_staging_across_wrap_cancel_and_probes() {
        exercise(&TailStagePlan::new(4096, 67, 48, &[2, 2, 4, 4]));
        exercise(&TailStagePlan::new(4096, 1088, 40, &[2, 2]));
        exercise(&TailStagePlan::new(68, 67, 48, &[2, 2, 4, 4]));
        exercise(&TailStagePlan::new(1089, 1088, 40, &[2, 2]));
    }

    #[test]
    fn one_call_never_aliases_distinct_visit_tails() {
        let plan = TailStagePlan::new(2048, 67, 48, &[2048, 2048, 4608, 4608]);
        for stream in 0..plan.tail_offsets.len() - 1 {
            let end = plan.committed_row(stream, 2048, 2047) + plan.row_bytes[stream % 4] as u64;
            assert!(end <= plan.tail_offsets[stream + 1]);
        }
        // Different loop passes of the same physical layer still have own banks.
        assert_ne!(plan.current(0, 0, 11, 0, 1), plan.current(0, 0, 23, 0, 1));
        assert_ne!(plan.current(0, 0, 23, 0, 1), plan.current(0, 0, 35, 0, 1));
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // All streams, including residency DMA and attention side streams, must drain before
        // executable graphs or mapped backing disappear. The manager's per-buffer Drop retains
        // buffers on unrecoverable context errors rather than freeing in-flight host memory.
        if self.rt.ctx.synchronize().is_err() {
            self.poison_execution();
            if let Some(backing) = self.dspark_storage.take() { std::mem::forget(backing); }
            if let Some(backing) = self.image_quarantine.take() { std::mem::forget(backing); }
            if let Some(backing) = self.oracle.get_mut().take() { std::mem::forget(backing); }
        }
        self.graph_exec.get_mut().clear();
    }
}
