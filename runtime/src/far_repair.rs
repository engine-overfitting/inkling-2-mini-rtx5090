//! Far-KV exact repair, an experiment behind the non-default Cargo feature `far-repair`
//! (tasks far-repair-native-1m and far-repair-hot-region; design R1 / Decision 1 in
//! agent-doc/design/model-properties-and-redesign.md).
//!
//! With far NVFP4 on, every seal copies the FP8 source extent to pinned host memory before the
//! packed extent replaces it. Per fast global-attention visit, per query row, query head and packed
//! extent, the top-`topk` keys by NVFP4 score get their exact FP8 contribution in place of the NVFP4
//! one (serving-engine/experiments/far_repair_native/repair_kernels.cu). Where the FP8 rows come from:
//! - `Exact` / `Null` (far-repair-native-1m): every visit stages all of that visit's FP8 planes from
//!   the host (a test harness; 13.4 GiB per forward at ~950k).
//! - `Hot` (far-repair-hot-region): only from a GPU hot region of `cap` rows per plane
//!   (plane = global visit x kv head, row = one key's 128 B K + 128 B V of that kv head). Selected
//!   rows that are not resident keep their NVFP4 contribution and are queued; `hot_after_step`
//!   promotes them (LRU eviction, staged DMA from pinned host memory) between steps, so a miss is
//!   repaired from the next token on. The step never reads host memory.
use crate::arena::KvUnits;
use crate::cuda::{self, DeviceBuffer, Dim, Event, Function, Module, PinnedBuffer, Stream};
use crate::fwd::AttnExt;
use crate::launch;
use std::time::Instant;

pub const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/far_repair.cubin"));
/// Fused selection + correction inside the single-row scan (task quality-1m-default).
pub const SCAN_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/far_repair_scan.cubin"));
/// The same repair fused into the scanm kernels (task fused-repair-default), by n-tiles: 1, 2, 3, 4, 6.
pub const SCANM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/far_repair_scanm.cubin"));
/// Base SMEM of ScanM<1,1,4,64,2,0> (2 stages x 16 KiB + 2 KiB q + 592 B table).
const SCANM_N1_S2_BASE_SMEM: u32 = 2 * 64 * 256 + 2048 + 64 * 9 + 16;
const SCANM_NAMES: [(usize, &str, usize, bool, u32); 5] = [
    (1, "scanmr_n1", 4096, false, 0),
    (2, "scanmr_n2u", 1024, false, 0),
    (3, "scanmr_n3u", 1024, false, 0),
    (4, "scanmr_n4", 2048, false, 0),
    (6, "scanmr_n6t3", 2048, false, 0),
];
fn scanm_n1_spec() -> (&'static str, usize, bool, u32) {
    match std::env::var("Q1M_N1_VARIANT").ok().as_deref() {
        Some("1024") => ("scanmr_n1_c1024", 1024, false, 0),
        Some("1536") => ("scanmr_n1_c1536", 1536, false, 0),
        Some("2048") => ("scanmr_n1_c2048", 2048, false, 0),
        Some("4096") | None | Some("") => ("scanmr_n1", 4096, false, 0),
        Some("s2_1792") => ("scanmr_n1_s2_c1792", 1792, false, SCANM_N1_S2_BASE_SMEM),
        Some("s2_g4096") => ("scanmr_n1_s2_g4096", 4096, true, SCANM_N1_S2_BASE_SMEM),
        Some("s3_g4096") => ("scanmr_n1_s3_g4096", 4096, true, 0),
        Some(other) => {
            eprintln!("far_repair: unknown Q1M_N1_VARIANT={other}, falling back to scanmr_n1 (4096)");
            ("scanmr_n1", 4096, false, 0)
        }
    }
}
/// Largest multi-row forward that gets the exact (chunked) question repair; longer ones are prefill.
pub const QUESTION_MAX_ROWS: usize = 512;
/// Candidate list per scan CTA (SR_CAP in scan_repair.cu): 256 entries of 8 bytes, after q as f32.
const SCAN_EXTRA_SMEM: usize = 3 * 128 * 4 + 1024 * 8;
/// Rows per 4096-row extent; FP8 rows are 1024 bytes; an extent holds 8 streams x 2 planes.
const E: usize = 4096;
const FP8_ROW: usize = 1024;
const PLANE: usize = E * FP8_ROW;
const EXTENT: usize = 16 * PLANE;
/// Largest top-k per (row, head, extent); MAXK in repair_kernels.cu.
pub const MAX_TOPK: i32 = 256;
const SMEM: usize = (3 * 4096 + 3 * 128) * 4 + 256 * 4 + 3 * MAX_TOPK as usize * 4 + 8 * 3 * 130 * 4;
const SMEM2: usize = (3 * 4096 + 3 * 128) * 4 + 3 * 256 * 4 + 3 * MAX_TOPK as usize * 4;
/// Upper bound of nsplit * rows per launch (partials buffer).
const MAX_SPLIT_ROWS: usize = 4096;
/// Hot region: 64 planes (8 global visits x 8 kv heads), 256-byte rows.
pub const PLANES: usize = 64;
pub const HOT_ROW: usize = 256;
/// Host gather and device staging chunk of the promotion path (rows). Asynchronous promotion
/// (quality-1m-default) moves at most this many rows per step; the rest is selected again later.
const STAGE_ROWS: usize = 1 << 19;

/// A promotion whose CPU gather and H2D copy run on a worker thread while the next step computes.
struct PendingFetch {
    handle: std::thread::JoinHandle<Result<(f64, f64), String>>,
    rows: usize,
}

/// The 1M default configuration (D-2026-11-26-1m-default-fused-hot-repair), for Engine::enable_fused_repair.
#[derive(Clone, Debug)]
pub struct FusedRepairConfig {
    /// Hot region rows as a fraction of the far rows at full capacity.
    pub hot_frac: f64,
    /// Candidate threshold and strong threshold, log2 units below the previous row's log-normalizer.
    pub t: f32,
    pub ts: f32,
    /// Exact top-k repair of multi-row (> 16 rows) forwards from the FP8 originals, streamed in chunks.
    pub question_k: i32,
    pub stage_chunk: usize,
    /// Expert budget that holds every expert (residency is detached at the first seal).
    pub all_experts_bytes: u64,
    /// Promote only strong-candidate misses (admission filter against LRU churn).
    pub admit_strong_only: bool,
    /// LRU bonus of a hit in steps (a reused row outlives fresh inserts by this much).
    pub hit_bonus: i32,
}
impl FusedRepairConfig {
    pub fn default_1m() -> FusedRepairConfig {
        FusedRepairConfig { hot_frac: 0.12, t: 14.0, ts: 8.0, question_k: 128, stage_chunk: 16, all_experts_bytes: 14944 << 20, admit_strong_only: false, hit_bonus: 16 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairMode {
    /// NVFP4 rows replaced by the staged FP8 originals.
    Exact,
    /// Control: the "new" rows are the same NVFP4 rows (measures the correction arithmetic alone).
    Null,
    /// Exact FP8 rows only from the GPU hot region; misses are promoted between steps.
    Hot,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RepairStats {
    pub visits: u64,
    pub rows: u64,
    pub staged_bytes: u64,
    pub max_far_extents: u64,
    /// Validation (`check`): visits compared, and visits whose partials differed.
    pub checked: u64,
    pub check_old_new_diff: u64,
    pub check_hot_exact_diff: u64,
    /// Gathered question repair: distinct rows selected by pass 1, and rows promoted for pass 2.
    pub question_selected: u64,
    pub question_promoted: u64,
}

/// What one decode step did to the hot region (filled by `hot_after_step`).
#[derive(Clone, Copy, Debug, Default)]
pub struct HotStepStats {
    pub step: u32,
    /// Distinct (plane, row) selected by any head; of those not resident.
    pub sel_rows: u64,
    pub miss_rows: u64,
    /// Rows promoted (the fetch volume is promoted rows x 256 B).
    pub promoted_rows: u64,
    pub overflow_rows: u64,
    /// (head, key) pairs that hit / missed, and their NVFP4 attention weights.
    pub pair_hits: f64,
    pub pair_misses: f64,
    pub mass_hit: f64,
    pub mass_miss: f64,
    /// Resident rows after the promotion (sum over planes).
    pub resident_rows: u64,
    /// GPU time of the repair kernels during the step (events; 0 unless `time_kernels`).
    pub repair_ms: f64,
    pub compact_ms: f64,
    pub gather_ms: f64,
    pub dma_insert_ms: f64,
    pub fetch_wall_ms: f64,
    /// Fused mode: (head, key) candidates of the step, and those beyond a CTA's list capacity.
    pub cand: u64,
    pub cand_overflow: u64,
    /// Miss classes (Q1M_MISS_CLASS=1): rows never resident before, evicted earlier, still waiting for the
    /// asynchronous insert of an earlier request.
    pub miss_cold: u64,
    pub miss_evicted: u64,
    pub miss_late: u64,
}

/// Host mirror of the hot region for classifying misses (task fused-repair-default, item 3).
struct MissClassifier {
    /// per plane and row: 0 never resident, 1 resident, 2 evicted, 3 requested (insert pending)
    state: Vec<Vec<u8>>,
    /// per plane: slot -> row
    row_of: Vec<Vec<i32>>,
    /// the last promotion's (plane, row) list in insert order and its per-plane offsets
    pending: Vec<i32>,
    pending_off: Vec<i32>,
}

/// Arguments of attn_scanR_q1_c1024 and scanmr_* (HotScan in scan_repair.cu / scanm_repair.cu).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HotScanArgs {
    kv: u64,
    slot_of: u64,
    stamp: u64,
    req: u64,
    sel: u64,
    stats: u64,
    counts: u64,
    lse_prev: u64,
    plane_off: u64,
    cand_g: u64,
    c: i32,
    r: i32,
    step: i32,
    far_rows: i32,
    t: f32,
    ts: f32,
    /// scanmr only (HotScan.flags): bit 0 = promote only strong-candidate misses; bit 1 = K-only; bits 8..19 = LRU hit bonus
    flags: i32,
    pad: i32,
}

/// Fused hot-region repair: candidates are far keys with weight >= 2^-T against the previous row's
/// normalizer of the same visit and head; the scan repairs the resident ones in its CTA partial.
pub struct FusedScan {
    scan: Function,
    _module: Module,
    /// (nt, sr_cap, gmem_cand, base_smem_override, func)
    scanm: Vec<(usize, usize, bool, u32, Function)>,
    _module_m: Module,
    /// Optional global-memory candidate scratch for GMEM_CAND=1 scanmr variants.
    cand_g: Option<DeviceBuffer>,
    /// The last global visit was repaired inside its scan (far_repair_visit then only keeps lse).
    pub did: bool,
    /// [2][8 visits][24 heads] natural-log lse of the previous two forwards (+inf = none).
    lse_prev: DeviceBuffer,
    counts: DeviceBuffer,
    /// Threshold in log2 units below lse; strong candidates (kept first on overflow) above `ts`.
    pub t: f32,
    pub ts: f32,
    /// bit 0: admission filter - only strong-candidate misses are promoted (task fused-repair-default, item 3)
    pub flags: i32,
    pub on: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HotArgs {
    kv: u64,
    slot_of: u64,
    stamp: u64,
    req: u64,
    sel: u64,
    stats: u64,
    plane_off: u64,
    c: i32,
    r: i32,
    step: i32,
    elim: i32,
    phase: i32,
    pad: i32,
}

pub struct HotRegion {
    /// Average/uniform row capacity per plane in use, and the largest the storage was sized for.
    pub cap: usize,
    pub cap_max: usize,
    /// Per-plane hot capacities and exclusive prefix sum (plane_off[PLANES] == total_slots <= PLANES * cap_max).
    pub plane_cap: [usize; PLANES],
    pub plane_off: [usize; PLANES + 1],
    pub total_slots: usize,
    pub total_slots_max: usize,
    /// Rows per plane in the row index (whole extents).
    pub rows: usize,
    _arena: Option<KvUnits>,
    _own: Option<DeviceBuffer>,
    /// Bytes of the four big tables (storage, slot_of, row_of, stamp) and of the side buffers.
    pub table_bytes: u64,
    pub side_bytes: u64,
    kv: u64,
    slot_of: u64,
    row_of: u64,
    stamp: u64,
    plane_cap_dev: DeviceBuffer,
    plane_off_dev: DeviceBuffer,
    bitmaps: DeviceBuffer,
    stats: DeviceBuffer,
    counts: DeviceBuffer,
    n_used: DeviceBuffer,
    miss: DeviceBuffer,
    victims: DeviceBuffer,
    off: DeviceBuffer,
    dstage: DeviceBuffer,
    hstage: PinnedBuffer,
    hmiss: PinnedBuffer,
    fetch: Stream,
    pub step: u32,
    /// No promotions (validation: a fixed resident set).
    pub freeze: bool,
    pub last: HotStepStats,
    /// task exact-kv-mode bench: rows promoted (host -> device, 256 B each) and steps since attach
    pub promoted_total: u64,
    pub steps_total: u64,
    /// Asynchronous promotion: the misses of step s are gathered and copied during step s + 1 and
    /// inserted after it, so they are repaired from step s + 2 on.
    pub async_fetch: bool,
    pending: Option<PendingFetch>,
    classifier: Option<MissClassifier>,
    /// Optional per-plane telemetry accumulator (Q1M_DUMP_PLANES=<path>):
    /// [sel, miss, listed, pair_hits, pair_misses, mass_hit, mass_miss, cand, cand_ovf, steps].
    plane_acc: Option<Vec<[f64; 10]>>,
    plane_dump_turn: usize,
}

impl HotRegion {
    fn words(&self) -> usize { self.rows / 32 }
    fn args(&self, elim: i32) -> HotArgs {
        let w = self.words();
        HotArgs { kv: self.kv, slot_of: self.slot_of, stamp: self.stamp, req: self.bitmaps.ptr,
            sel: self.bitmaps.ptr + (PLANES * w * 4) as u64, stats: self.stats.ptr,
            plane_off: self.plane_off_dev.ptr,
            c: self.cap as i32, r: self.rows as i32, step: self.step as i32, elim, phase: 0, pad: 0 }
    }
}

pub struct FarRepair {
    /// FP8 source of packed extent i (whole 64 MiB extent, device layout), captured at its seal.
    host: Vec<Option<PinnedBuffer>>,
    staging: Option<DeviceBuffer>,
    part: DeviceBuffer,
    part2: DeviceBuffer,
    status: DeviceBuffer,
    partial: Function,
    partial2: Function,
    finalize: Function,
    compact: Function,
    victims: Function,
    insert: Function,
    _module: Module,
    pub enabled: bool,
    pub topk: i32,
    pub mode: RepairMode,
    /// Use far_repair_partial2 for Exact / Null too (it is bit-identical to far_repair_partial).
    pub v2: bool,
    /// Validation: every visit also runs the other kernel / source and compares partials bitwise.
    pub check: bool,
    /// Repair only packed extents < elim (validation).
    pub elim: i32,
    /// Record GPU time of the repair kernels per step (events).
    pub time_kernels: bool,
    /// Hot mode, rows > 1: two passes with a synchronous promotion between them (gathered question repair).
    pub question_gather: bool,
    /// Exact mode: stream the FP8 originals through a buffer of this many extents (0 = stage all at once).
    pub stage_chunk: usize,
    /// Hot mode: multi-row forwards that reach run() (> 16 rows: questions) get exact chunked top-k repair.
    pub question_k: i32,
    /// Timing only: 1 = scoring alone, 2 = scoring + selection (the output is then not a repair).
    pub phase: i32,
    pub stats: RepairStats,
    pub hot: Option<HotRegion>,
    pub fused: Option<FusedScan>,
    events: Vec<(Event, Event)>,
    events_used: usize,
}

fn e<T: std::fmt::Display>(x: T) -> String { x.to_string() }

impl FarRepair {
    pub fn new() -> Result<FarRepair, String> {
        let module = Module::load(CUBIN).map_err(|e| format!("far repair module: {e}"))?;
        let f = |n: &str| module.function(n).map_err(e);
        let (partial, partial2, finalize) = (f("far_repair_partial")?, f("far_repair_partial2")?, f("far_repair_finalize")?);
        let (compact, victims, insert) = (f("hot_compact")?, f("hot_victims")?, f("hot_insert")?);
        partial.set_max_dynamic_smem(SMEM as i32).map_err(e)?;
        partial2.set_max_dynamic_smem(SMEM2 as i32).map_err(e)?;
        let part = DeviceBuffer::alloc(MAX_SPLIT_ROWS * 24 * 130 * 4).map_err(e)?;
        let part2 = DeviceBuffer::alloc(MAX_SPLIT_ROWS * 24 * 130 * 4).map_err(e)?;
        let status = DeviceBuffer::alloc(4).map_err(e)?;
        cuda::memset_d8(status.ptr, 0, 4).map_err(e)?;
        Ok(FarRepair { host: Vec::new(), staging: None, part, part2, status, partial, partial2, finalize, compact, victims,
            insert, _module: module, enabled: false, topk: 64, mode: RepairMode::Exact, v2: false, check: false,
            elim: i32::MAX, time_kernels: false, question_gather: false, stage_chunk: 0, question_k: 0, phase: 0, stats: RepairStats::default(), hot: None, fused: None, events: Vec::new(), events_used: 0 })
    }

    /// Load the fused scan kernel (task quality-1m-default) with threshold `t` (log2 units).
    pub fn setup_fused(&mut self, t: f32) -> Result<(), String> {
        if self.fused.is_none() {
            let module = Module::load(SCAN_CUBIN).map_err(|e| format!("fused scan module: {e}"))?;
            let scan = module.function("attn_scanR_q1_c1024").map_err(e)?;
            let lse_prev = DeviceBuffer::alloc(2 * 8 * 24 * 4).map_err(e)?;
            let counts = DeviceBuffer::alloc(PLANES * 2 * 4).map_err(e)?;
            cuda::memset_d8(counts.ptr, 0, counts.bytes).map_err(e)?;
            let mm = Module::load(SCANM_CUBIN).map_err(|e| format!("fused scanm module: {e}"))?;
            let mut scanm = Vec::new();
            let mut need_gmem_sr: usize = 0;
            for (nt, n, sr_cap, gmem, base_sm) in SCANM_NAMES {
                let (n, sr_cap, gmem, base_sm) = if nt == 1 { scanm_n1_spec() } else { (n, sr_cap, gmem, base_sm) };
                if gmem { need_gmem_sr = need_gmem_sr.max(sr_cap); }
                scanm.push((nt, sr_cap, gmem, base_sm, mm.function(n).map_err(e)?));
            }
            // Pre-allocate global candidate scratch outside CUDA graph capture (256 max chunks x 8 kv heads x sr_cap x 8 B).
            let cand_g = if need_gmem_sr > 0 {
                let need = 256 * 8 * need_gmem_sr * 8;
                Some(DeviceBuffer::alloc(need).map_err(|err| format!("scanm global cand {need} B: {err}"))?)
            } else { None };
            self.fused = Some(FusedScan { scan, _module: module, scanm, _module_m: mm, cand_g, did: false, lse_prev, counts, t, ts: t, flags: 0, on: false });
            self.reset_lse_prev()?;
        }
        let f = self.fused.as_mut().unwrap();
        f.t = t;
        Ok(())
    }

    /// Forget the previous rows' normalizers (+inf: the next single-row scan selects nothing).
    pub fn reset_lse_prev(&mut self) -> Result<(), String> {
        if let Some(f) = self.fused.as_ref() {
            let b: Vec<u8> = (0..2 * 8 * 24).flat_map(|_| f32::INFINITY.to_le_bytes()).collect();
            cuda::memcpy_htod(f.lse_prev.ptr, &b).map_err(e)?;
        }
        Ok(())
    }

    /// True when the fused scan should replace the plain single-row scan of this visit.
    pub fn fused_active(&self) -> bool {
        self.enabled && self.mode == RepairMode::Hot && self.hot.is_some() && self.fused.as_ref().is_some_and(|f| f.on)
    }

    /// Launch the fused scan in place of attn_scanC_q1_c1024 (same grid, same partial layout).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_scan1(&mut self, x: AttnExt, q: u64, bias: u64, p0: i32, part: u64, nchunks: u32, smem: u32,
                        far_rows: usize, stream: &Stream) -> Result<(), String> {
        let tp = self.timing_pair()?;
        if let Some(i) = tp { self.events[i].0.record(stream).map_err(e)?; }
        let h = self.hot.as_ref().ok_or("fused scan without a hot region")?;
        let f = self.fused.as_ref().ok_or("fused scan not set up")?;
        if far_rows > h.rows { return Err(format!("hot region row index covers {} rows < {far_rows}", h.rows)); }
        let a = HotScanArgs { kv: h.kv, slot_of: h.slot_of, stamp: h.stamp, req: h.bitmaps.ptr,
            sel: h.bitmaps.ptr + (PLANES * h.words() * 4) as u64, stats: h.stats.ptr, counts: f.counts.ptr,
            lse_prev: f.lse_prev.ptr + (x.stream as u64) * 24 * 4, plane_off: h.plane_off_dev.ptr, cand_g: 0,
            c: h.cap as i32, r: h.rows as i32, step: h.step as i32,
            far_rows: far_rows as i32, t: f.t, ts: f.ts.min(f.t), flags: 0, pad: 0 };
        let sm = smem + SCAN_EXTRA_SMEM as u32;
        launch!(f.scan, Dim { grid: (8, nchunks, 1), block: (128, 1, 1), smem: sm }, stream; x, q, bias, p0, part, a)
            .map_err(e)?;
        if let Some(i) = tp { self.events[i].1.record(stream).map_err(e)?; }
        self.fused.as_mut().unwrap().did = true;
        self.stats.visits += 1;
        self.stats.rows += 1;
        Ok(())
    }

    /// Launch the fused scanm kernel with `nt` n-tiles in place of the plain one (same grid and arguments;
    /// `smem` = the plain kernel's dynamic shared memory).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_scanm(&mut self, nt: usize, threads: u32, smem: u32, x: AttnExt, q: u64, bias: u64, p0: i32, nq: i32,
                        ch: i32, part: u64, nchunks: u32, far_rows: usize, stream: &Stream) -> Result<bool, String> {
        let tp = self.timing_pair()?;
        let h = self.hot.as_ref().ok_or("fused scan without a hot region")?;
        let f = self.fused.as_mut().ok_or("fused scan not set up")?;
        let Some(&(_, sr_cap, gmem, base_smem_override, func)) = f.scanm.iter().find(|(n, _, _, _, _)| *n == nt) else { return Ok(false); };
        if far_rows > h.rows { return Err(format!("hot region row index covers {} rows < {far_rows}", h.rows)); }
        let cand_g_ptr = if gmem {
            let need = (nchunks as usize) * 8 * sr_cap * 8;
            if f.cand_g.as_ref().is_none_or(|b| b.bytes < need) {
                return Err(format!("scanm global cand buffer too small: need {need} B"));
            }
            f.cand_g.as_ref().unwrap().ptr
        } else { 0 };
        if let Some(i) = tp { self.events[i].0.record(stream).map_err(e)?; }
        let a = HotScanArgs { kv: h.kv, slot_of: h.slot_of, stamp: h.stamp, req: h.bitmaps.ptr,
            sel: h.bitmaps.ptr + (PLANES * h.words() * 4) as u64, stats: h.stats.ptr, counts: f.counts.ptr,
            lse_prev: f.lse_prev.ptr + (x.stream as u64) * 24 * 4, plane_off: h.plane_off_dev.ptr, cand_g: cand_g_ptr,
            c: h.cap as i32, r: h.rows as i32, step: h.step as i32,
            far_rows: far_rows as i32, t: f.t, ts: f.ts.min(f.t), flags: f.flags, pad: 0 };
        let base_sm = if base_smem_override > 0 { base_smem_override } else { smem };
        let extra_sm = if gmem { 16u32 } else { (sr_cap * 8 + 16) as u32 };
        let sm = base_sm + extra_sm;
        func.set_max_dynamic_smem(sm as i32).map_err(e)?;
        launch!(func, Dim { grid: (8, nchunks, 1), block: (threads, 1, 1), smem: sm }, stream; x, q, bias, p0, nq, ch, part, a)
            .map_err(e)?;
        if let Some(i) = tp { self.events[i].1.record(stream).map_err(e)?; }
        self.fused.as_mut().unwrap().did = true;
        self.stats.visits += 1;
        self.stats.rows += nq as u64;
        Ok(true)
    }

    /// After every global visit (any row count, repair on or off): shift prev -> prev2 and keep the
    /// last row's (post-repair) lse for the next single-row fused scan of this visit.
    pub fn keep_lse(&self, x: AttnExt, lse: u64, t: usize, stream: &Stream) -> Result<(), String> {
        if let Some(f) = self.fused.as_ref() {
            let off = (x.stream as u64) * 24 * 4;
            let prev2_off = (8 * 24 * 4) as u64 + off;
            cuda::memcpy_dtod_async(f.lse_prev.ptr + prev2_off, f.lse_prev.ptr + off, 24 * 4, stream).map_err(e)?;
            cuda::memcpy_dtod_async(f.lse_prev.ptr + off, lse + ((t - 1) * 24 * 4) as u64, 24 * 4, stream)
                .map_err(e)?;
        }
        Ok(())
    }

    /// Copy the FP8 source extent at arena address `src` (about to be packed as log index `index`).
    pub fn capture(&mut self, index: usize, src: u64) -> Result<(), String> {
        let mut b = PinnedBuffer::alloc(EXTENT).map_err(|e| format!("far repair host extent {index}: {e}"))?;
        cuda::memcpy_dtoh(b.as_mut_slice(), src).map_err(e)?;
        if self.host.len() <= index { self.host.resize_with(index + 1, || None); }
        self.host[index] = Some(b);
        Ok(())
    }

    pub fn captured_extents(&self) -> usize { self.host.iter().filter(|h| h.is_some()).count() }
    pub fn host_bytes(&self) -> u64 { (self.captured_extents() * EXTENT) as u64 }

    /// Diagnostic readback for defect reproduction: (zombie_slots, orphan_slot_of, total_used_slots, non_inf_lse_prev).
    pub fn debug_audit(&self) -> Result<(usize, usize, usize, usize), String> {
        let non_inf = if let Some(f) = self.fused.as_ref() {
            let mut lb = vec![0u8; 8 * 24 * 4];
            cuda::memcpy_dtoh(&mut lb, f.lse_prev.ptr).map_err(e)?;
            lb.chunks_exact(4).filter(|c| f32::from_le_bytes((*c).try_into().unwrap()).is_finite()).count()
        } else { 0 };
        let Some(h) = self.hot.as_ref() else { return Ok((0, 0, 0, non_inf)); };
        let mut nu_b = vec![0u8; PLANES * 4];
        cuda::memcpy_dtoh(&mut nu_b, h.n_used.ptr).map_err(e)?;
        let mut ro_b = vec![0u8; h.total_slots * 4];
        cuda::memcpy_dtoh(&mut ro_b, h.row_of).map_err(e)?;
        let mut so_b = vec![0u8; PLANES * h.rows * 4];
        cuda::memcpy_dtoh(&mut so_b, h.slot_of).map_err(e)?;
        let (mut zombies, mut orphans, mut total_used) = (0usize, 0usize, 0usize);
        for p in 0..PLANES {
            let u = i32::from_le_bytes(nu_b[p * 4..p * 4 + 4].try_into().unwrap()) as usize;
            total_used += u;
            for s in 0..u.min(h.plane_cap[p]) {
                let off = (h.plane_off[p] + s) * 4;
                let r = i32::from_le_bytes(ro_b[off..off + 4].try_into().unwrap());
                if r < 0 || (r as usize) >= h.rows { continue; }
                let soff = (p * h.rows + r as usize) * 4;
                let cur = i32::from_le_bytes(so_b[soff..soff + 4].try_into().unwrap());
                if cur != s as i32 {
                    zombies += 1;
                    if cur < 0 { orphans += 1; }
                }
            }
        }
        Ok((zombies, orphans, total_used, non_inf))
    }

    /// Diagnostic readback of lse_prev [8 * 24] floats.
    pub fn debug_lse_prev(&self) -> Result<Vec<f32>, String> {
        let Some(f) = self.fused.as_ref() else { return Ok(Vec::new()); };
        let mut lb = vec![0u8; 8 * 24 * 4];
        cuda::memcpy_dtoh(&mut lb, f.lse_prev.ptr).map_err(e)?;
        Ok(lb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Device bytes of the hot tables for `cap` rows per plane and a row index of `rows` per plane:
    /// storage 256 B + row_of 4 B + stamp 4 B per slot, slot_of 4 B per indexed row.
    pub fn hot_table_bytes(cap: usize, rows: usize) -> u64 {
        (PLANES * cap * (HOT_ROW + 8) + PLANES * rows * 4) as u64
    }

    /// Set up the hot region. `carve` = (device address, owning KV units) of at least
    /// `hot_table_bytes(cap_max, rows)` bytes inside the arena; None allocates outside the arena.
    pub fn setup_hot(&mut self, cap_max: usize, rows: usize, carve: Option<(u64, KvUnits)>) -> Result<(), String> {
        if rows % 4096 != 0 || cap_max == 0 { return Err("hot region: rows must be whole extents, cap > 0".into()); }
        let need = Self::hot_table_bytes(cap_max, rows);
        let (base, arena, own) = match carve {
            Some((p, u)) => {
                if u.bytes < need { return Err(format!("hot region carve {} B < {need} B", u.bytes)); }
                (p, Some(u), None)
            }
            None => { let b = DeviceBuffer::alloc(need as usize).map_err(e)?; (b.ptr, None, Some(b)) }
        };
        let kv = base;
        let slot_of = kv + (PLANES * cap_max * HOT_ROW) as u64;
        let row_of = slot_of + (PLANES * rows * 4) as u64;
        let stamp = row_of + (PLANES * cap_max * 4) as u64;
        let w = rows / 32;
        let a = |n: usize| DeviceBuffer::alloc(n).map_err(e);
        let (bitmaps, stats, counts, n_used) = (a(2 * PLANES * w * 4)?, a(PLANES * 4 * 4)?, a(PLANES * 4 * 4)?, a(PLANES * 4)?);
        let (plane_cap_dev, plane_off_dev) = (a(PLANES * 4)?, a((PLANES + 1) * 4)?);
        let (miss, victims, off) = (a(PLANES * cap_max * 4)?, a(PLANES * cap_max * 4)?, a((PLANES + 1) * 4)?);
        let dstage = a(STAGE_ROWS * HOT_ROW)?;
        let hstage = PinnedBuffer::alloc(STAGE_ROWS * HOT_ROW).map_err(e)?;
        let hmiss = PinnedBuffer::alloc(PLANES * cap_max * 4).map_err(e)?;
        let side = (bitmaps.bytes + stats.bytes + counts.bytes + n_used.bytes + plane_cap_dev.bytes + plane_off_dev.bytes + miss.bytes + victims.bytes + off.bytes + dstage.bytes) as u64;
        let mut plane_off = [0usize; PLANES + 1];
        for p in 0..PLANES { plane_off[p + 1] = plane_off[p] + cap_max; }
        let dump_on = std::env::var_os("Q1M_DUMP_PLANES").is_some();
        self.hot = Some(HotRegion { cap: cap_max, cap_max, plane_cap: [cap_max; PLANES], plane_off,
            total_slots: PLANES * cap_max, total_slots_max: PLANES * cap_max,
            rows, _arena: arena, _own: own, table_bytes: need, side_bytes: side,
            kv, slot_of, row_of, stamp, plane_cap_dev, plane_off_dev, bitmaps, stats, counts, n_used, miss, victims, off, dstage, hstage, hmiss,
            fetch: Stream::new().map_err(e)?, step: 1, freeze: false, last: HotStepStats::default(), promoted_total: 0, steps_total: 0, async_fetch: false, pending: None, classifier: None,
            plane_acc: dump_on.then(|| vec![[0.0; 10]; PLANES]), plane_dump_turn: 0 });
        self.reset_hot(cap_max)
    }

    /// Flush per-plane telemetry (if Q1M_DUMP_PLANES=<path> is set and any steps ran).
    pub fn flush_plane_telemetry(&mut self) {
        let Some(h) = self.hot.as_mut() else { return; };
        let Some(acc) = h.plane_acc.as_mut() else { return; };
        if acc.iter().all(|r| r[9] == 0.0) { return; }
        let path = match std::env::var("Q1M_DUMP_PLANES") { Ok(p) if !p.is_empty() => p, _ => return };
        h.plane_dump_turn += 1;
        let turn = h.plane_dump_turn;
        let mut buf = String::new();
        if turn == 1 {
            buf.push_str("turn\tplane\tstream\tkh\tcap\tsteps\tsel\tmiss\tlisted\tpair_hit\tpair_miss\tmass_hit\tmass_miss\tcand\tcand_ovf\n");
        }
        for p in 0..PLANES {
            let r = acc[p];
            buf.push_str(&format!(
                "{turn}\t{p}\t{}\t{}\t{}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.6}\t{:.6}\t{:.0}\t{:.0}\n",
                p / 8, p % 8, h.plane_cap[p], r[9], r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]
            ));
            acc[p] = [0.0; 10];
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(turn > 1).write(true).truncate(turn == 1).open(&path) {
            let _ = std::io::Write::write_all(&mut f, buf.as_bytes());
        }
    }

    /// Give the hot region (and its arena units) back; the repair is off afterwards.
    pub fn drop_hot(&mut self) -> Result<(), String> {
        self.flush_plane_telemetry();
        if let Some(h) = self.hot.as_mut() { if let Some(p) = h.pending.take() { p.handle.join().map_err(|_| "fetch worker panicked")??; } }
        self.hot = None;
        if let Some(f) = self.fused.as_mut() { f.on = false; f.did = false; }
        self.enabled = false;
        Ok(())
    }

    /// Clear all per-session state (Session::new): join async worker, release hot region & arena carve,
    /// free all captured pinned FP8 host extents, drop question staging, and reset lse_prev.
    pub fn clear_session(&mut self) -> Result<(), String> {
        self.drop_hot()?;
        self.host.clear();
        self.staging = None;
        self.reset_lse_prev()?;
        self.stats = RepairStats::default();
        self.events_used = 0;
        Ok(())
    }

    /// Invalidate stale state after Session::truncate or Session::restore.
    /// Joins any pending async worker, resets lse_prev, drops captured host extents >= nfar, and
    /// optionally empties the hot region so no stale rows from a rolled-back/diverged branch survive.
    pub fn on_rewind(&mut self, nfar: usize, reset_hot: bool) -> Result<(), String> {
        if let Some(h) = self.hot.as_mut() {
            if let Some(p) = h.pending.take() { p.handle.join().map_err(|_| "fetch worker panicked")??; }
        }
        self.host.truncate(nfar);
        self.reset_lse_prev()?;
        if let Some(f) = self.fused.as_mut() { f.did = false; }
        if reset_hot {
            if let Some(cap) = self.hot.as_ref().map(|h| h.cap) {
                self.reset_hot(cap)?;
            }
        }
        Ok(())
    }

    /// Empty the hot region and use `cap` average rows per plane (total slots = PLANES * cap <= total_slots_max).
    /// When `Q1M_PLANE_WEIGHTS` is set (64 comma-separated floats, or 8 per-visit floats, or `@path`),
    /// distributes the exact same total slots non-uniformly across the 64 planes.
    pub fn reset_hot(&mut self, cap: usize) -> Result<(), String> {
        let caps = Self::plane_caps_from_env(cap)?;
        self.reset_hot_planes(caps)
    }

    fn plane_caps_from_env(cap: usize) -> Result<[usize; PLANES], String> {
        let Ok(raw) = std::env::var("Q1M_PLANE_WEIGHTS") else { return Ok([cap; PLANES]); };
        let spec = raw.trim();
        if spec.is_empty() { return Ok([cap; PLANES]); }
        let text = if let Some(path) = spec.strip_prefix('@') {
            std::fs::read_to_string(path).map_err(|err| format!("Q1M_PLANE_WEIGHTS {path}: {err}"))?
        } else {
            spec.to_string()
        };
        let vals: Vec<f64> = text.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f64>().map_err(|_| format!("bad Q1M_PLANE_WEIGHTS entry '{s}'")))
            .collect::<Result<_, _>>()?;
        let weights: [f64; PLANES] = match vals.len() {
            PLANES => {
                let mut w = [0.0; PLANES];
                w.copy_from_slice(&vals);
                w
            }
            8 => {
                let mut w = [0.0; PLANES];
                for s in 0..8 { for kh in 0..8 { w[s * 8 + kh] = vals[s]; } }
                w
            }
            n => return Err(format!("Q1M_PLANE_WEIGHTS expects 8 or 64 weights, got {n}")),
        };
        if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err("Q1M_PLANE_WEIGHTS: weights must be finite and >= 0".into());
        }
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 { return Err("Q1M_PLANE_WEIGHTS: sum of weights must be > 0".into()); }
        let total = PLANES * cap;
        let mut caps = [0usize; PLANES];
        let mut frac = Vec::with_capacity(PLANES);
        let mut used = 0usize;
        for p in 0..PLANES {
            let exact = (weights[p] / sum) * total as f64;
            let fl = exact.floor() as usize;
            caps[p] = fl;
            used += fl;
            frac.push((exact - fl as f64, p));
        }
        frac.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for &(_, p) in frac.iter().take(total - used) {
            caps[p] += 1;
        }
        Ok(caps)
    }

    /// Empty the hot region with arbitrary per-plane capacities summing to <= total_slots_max.
    pub fn reset_hot_planes(&mut self, caps: [usize; PLANES]) -> Result<(), String> {
        self.flush_plane_telemetry();
        let h = self.hot.as_mut().ok_or("no hot region")?;
        if let Some(p) = h.pending.take() { p.handle.join().map_err(|_| "fetch worker panicked")??; }
        let total: usize = caps.iter().sum();
        if total == 0 || total > h.total_slots_max {
            return Err(format!("hot total slots {total} outside 1..={}", h.total_slots_max));
        }
        let mut plane_off = [0usize; PLANES + 1];
        for p in 0..PLANES { plane_off[p + 1] = plane_off[p] + caps[p]; }
        h.plane_cap = caps;
        h.plane_off = plane_off;
        h.total_slots = total;
        h.cap = total / PLANES;
        let cap_b: Vec<u8> = caps.iter().flat_map(|&v| (v as i32).to_le_bytes()).collect();
        let off_b: Vec<u8> = plane_off.iter().flat_map(|&v| (v as i32).to_le_bytes()).collect();
        cuda::memcpy_htod(h.plane_cap_dev.ptr, &cap_b).map_err(e)?;
        cuda::memcpy_htod(h.plane_off_dev.ptr, &off_b).map_err(e)?;
        cuda::memset_d8(h.slot_of, 0xff, PLANES * h.rows * 4).map_err(e)?;
        cuda::memset_d8(h.row_of, 0xff, total * 4).map_err(e)?;
        cuda::memset_d8(h.stamp, 0, total * 4).map_err(e)?;
        cuda::memset_d8(h.bitmaps.ptr, 0, h.bitmaps.bytes).map_err(e)?;
        cuda::memset_d8(h.stats.ptr, 0, h.stats.bytes).map_err(e)?;
        cuda::memset_d8(h.n_used.ptr, 0, h.n_used.bytes).map_err(e)?;
        h.step = 1;
        h.freeze = false;
        h.classifier = std::env::var_os("Q1M_MISS_CLASS").map(|_| MissClassifier {
            state: vec![vec![0u8; h.rows]; PLANES],
            row_of: (0..PLANES).map(|p| vec![-1i32; h.plane_cap[p]]).collect(),
            pending: Vec::new(), pending_off: vec![0; PLANES + 1] });
        h.last = HotStepStats::default();
        Ok(())
    }

    /// Validation: make every row of packed extents < n resident (all planes), then freeze.
    pub fn hot_fill_extents(&mut self, n: usize) -> Result<(), String> {
        let h = self.hot.as_ref().ok_or("no hot region")?;
        if n * E > h.cap || n * E > h.rows { return Err("hot fill: extents do not fit".into()); }
        let w = h.words();
        for p in 0..PLANES {
            cuda::memset_d8(h.bitmaps.ptr + (p * w * 4) as u64, 0xff, n * E / 8).map_err(e)?;
        }
        self.hot_after_step()?;
        self.hot.as_mut().unwrap().freeze = true;
        Ok(())
    }

    fn timing_pair(&mut self) -> Result<Option<usize>, String> {
        if !self.time_kernels { return Ok(None); }
        if self.events_used == self.events.len() { self.events.push((Event::new(true).map_err(e)?, Event::new(true).map_err(e)?)); }
        self.events_used += 1;
        Ok(Some(self.events_used - 1))
    }

    /// Correct one global visit's attention output in place. `nfar` leading extents are packed.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, x: AttnExt, nfar: usize, q: u64, lse: u64, o: u64, gate: u64, sink: u64, core: u64,
               t: usize, stream: &Stream) -> Result<(), String> {
        // topk = 0 still runs the finalize pass (a plumbing control: must reproduce the NVFP4 output bits)
        if !self.enabled || nfar == 0 { return Ok(()); }
        if !(0..=MAX_TOPK).contains(&self.topk) { return Err(format!("far repair topk must be 0..={MAX_TOPK}")); }
        let hot_mode = self.mode == RepairMode::Hot;
        // multi-row forwards beyond question size are prefill: no repair (the scoring pass costs rows x far bytes)
        if self.mode == RepairMode::Hot && t > QUESTION_MAX_ROWS && !self.check { return Ok(()); }
        if self.mode == RepairMode::Hot && t > 1 && self.question_k > 0 && self.stage_chunk > 0 && !self.check && !self.question_gather {
            let k = std::mem::replace(&mut self.topk, self.question_k);
            let r = self.run_chunked(x, nfar, q, lse, o, gate, sink, core, t, stream);
            self.topk = k;
            return r;
        }
        if self.mode == RepairMode::Exact && self.stage_chunk > 0 && !self.check {
            if std::env::var_os("Q1M_CHUNK_CHECK").is_none() {
                return self.run_chunked(x, nfar, q, lse, o, gate, sink, core, t, stream);
            }
            // validation: chunked vs all-at-once staging on the same inputs (o, lse compared)
            let (no, nl) = (t * 24 * 128 * 4, t * 24 * 4);
            let save = |p: u64, n: usize| -> Result<Vec<u8>, String> { stream.synchronize().map_err(e)?; let mut v = vec![0u8; n]; cuda::memcpy_dtoh(&mut v, p).map_err(e)?; Ok(v) };
            let nc = t * 24 * 128 * 2;
            let (o0, l0, k0) = (save(o, no)?, save(lse, nl)?, save(core, nc)?);
            self.run_chunked(x, nfar, q, lse, o, gate, sink, core, t, stream)?;
            let (o1, l1, k1) = (save(o, no)?, save(lse, nl)?, save(core, nc)?);
            cuda::memcpy_htod(o, &o0).map_err(e)?;
            cuda::memcpy_htod(lse, &l0).map_err(e)?;
            cuda::memcpy_htod(core, &k0).map_err(e)?;
            let ch = std::mem::replace(&mut self.stage_chunk, 0);
            let r = self.run(x, nfar, q, lse, o, gate, sink, core, t, stream);
            self.stage_chunk = ch;
            r?;
            let (o2, l2, k2) = (save(o, no)?, save(lse, nl)?, save(core, nc)?);
            let core_diff = k1.chunks_exact(2).zip(k2.chunks_exact(2)).filter(|(a, b)| a != b).count();
            let core_none = k0.chunks_exact(2).zip(k2.chunks_exact(2)).filter(|(a, b)| a != b).count();
            println!("CHUNK_CHECK_CORE visit={} differing bf16 (chunked,full)={core_diff} (none,full)={core_none} of {}", x.stream, nc / 2);
            if std::env::var_os("Q1M_CHUNK_KEEP").is_some() { cuda::memcpy_htod(o, &o1).map_err(e)?; cuda::memcpy_htod(lse, &l1).map_err(e)?; cuda::memcpy_htod(core, &k1).map_err(e)?; }
            let f = |v: &[u8]| v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
            let (a0, a1, a2) = (f(&o0), f(&o1), f(&o2));
            let (b0, b1, b2) = (f(&l0), f(&l1), f(&l2));
            let d = |a: &[f32], b: &[f32]| { let n: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum(); let m: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum(); (n / m).sqrt() };
            let mx = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            println!("CHUNK_CHECK visit={} rows={t} o_rel(chunked,full)={:.3e} o_rel(none,full)={:.3e} lse_max(chunked,full)={:.3e} lse_max(none,full)={:.3e}",
                x.stream, d(&a1, &a2), d(&a0, &a2), mx(&b1, &b2), mx(&b0, &b2));
            return Ok(());
        }
        let staged_needed = !hot_mode || self.check;
        if staged_needed && (0..nfar).any(|i| self.host.get(i).is_none_or(|h| h.is_none())) {
            return Err(format!("far repair: FP8 originals of the first {nfar} packed extents were not all captured"));
        }
        if hot_mode {
            let h = self.hot.as_ref().ok_or("hot mode without a hot region")?;
            if nfar * E > h.rows { return Err(format!("hot region row index covers {} extents < {nfar}", h.rows / E)); }
        }
        let need = nfar * 2 * PLANE;
        let mut staged = 0u64;
        if staged_needed {
            if self.staging.as_ref().is_none_or(|s| s.bytes < need) {
                self.staging = None;
                self.staging = Some(DeviceBuffer::alloc(need).map_err(|e| format!("far repair staging {need} B: {e}"))?);
            }
            staged = self.staging.as_ref().unwrap().ptr;
            let s = x.stream as usize;
            for i in 0..nfar {
                let h = self.host[i].as_ref().unwrap();
                unsafe {
                    cuda::memcpy_htod_async(staged + (i * 2 * PLANE) as u64, h.as_ptr().add(2 * s * PLANE), 2 * PLANE, stream)
                        .map_err(e)?;
                }
            }
            self.stats.staged_bytes += need as u64;
        }
        let rows = t;
        let nsplit = (2048 / (8 * rows)).clamp(1, nfar).min(MAX_SPLIT_ROWS / rows).max(1);
        let (nfar_, t_, ns_, k_) = (nfar as i32, rows as i32, nsplit as i32, self.topk);
        let e0_: i32 = 0;
        let mode_of = |m: RepairMode| match m { RepairMode::Exact => 0i32, RepairMode::Null => 1, RepairMode::Hot => 2 };
        let status = self.status.ptr;
        let tp = self.timing_pair()?;
        if let Some(i) = tp { self.events[i].0.record(stream).map_err(e)?; }
        let mut hot_args = self.hot.as_ref().map(|h| h.args(self.elim)).unwrap_or(HotArgs { elim: self.elim, ..Default::default() });
        hot_args.phase = self.phase;
        let launch_old = |f: &FarRepair, part: u64, m: i32| -> Result<(), String> {
            launch!(f.partial, Dim { grid: (nsplit as u32, 8, rows as u32), block: (256, 1, 1), smem: SMEM as u32 }, stream;
                    x, staged, nfar_, q, lse, t_, ns_, k_, m, part, status).map_err(e)
        };
        let launch_new = |f: &FarRepair, part: u64, m: i32, h: HotArgs| -> Result<(), String> {
            launch!(f.partial2, Dim { grid: (8, nsplit as u32, rows as u32), block: (256, 1, 1), smem: SMEM2 as u32 }, stream;
                    x, staged, h, e0_, nfar_, q, lse, t_, ns_, k_, m, part, status).map_err(e)
        };
        let part = self.part.ptr;
        if self.check {
            // (a) old kernel vs new kernel, same staged FP8 rows; (b) [hot mode] new kernel from the hot
            // region vs new kernel from the staged rows (equal when every repaired row is resident).
            let m = if hot_mode { 0 } else { mode_of(self.mode) };
            launch_old(self, part, m)?;
            launch_new(self, self.part2.ptr, m, HotArgs { elim: i32::MAX, ..hot_args })?;
            let diff_a = self.compare_parts(nsplit * rows, stream)?;
            if diff_a { self.stats.check_old_new_diff += 1; }
            if hot_mode {
                launch_new(self, self.part2.ptr, 0, hot_args)?;
                launch_new(self, part, 2, hot_args)?;
                if self.compare_parts(nsplit * rows, stream)? { self.stats.check_hot_exact_diff += 1; }
            }
            self.stats.checked += 1;
        } else if hot_mode && rows > 1 && self.question_gather {
            // gathered question repair (task fused-repair-default): pass 1 selects and marks the rows that
            // are not resident, they are gathered from the pinned originals and inserted synchronously,
            // pass 2 repairs from the hot region. No full-extent staging.
            launch_new(self, part, 2, hot_args)?;
            stream.synchronize().map_err(e)?;
            let st = self.hot_promote_now()?;
            self.stats.question_promoted += st.promoted_rows;
            self.stats.question_selected += st.sel_rows;
            let mut a2 = self.hot.as_ref().map(|h| h.args(self.elim)).unwrap();
            a2.phase = self.phase;
            launch_new(self, part, 2, a2)?;
        } else if hot_mode || self.v2 {
            launch_new(self, part, mode_of(self.mode), hot_args)?;
        } else {
            launch_old(self, part, mode_of(self.mode))?;
        }
        let null: u64 = 0;
        launch!(self.finalize, Dim { grid: (rows as u32, 24, 1), block: (128, 1, 1), smem: 0 }, stream;
                part, ns_, t_, gate, sink, o, lse, core, null).map_err(e)?;
        if let Some(i) = tp { self.events[i].1.record(stream).map_err(e)?; }
        if !hot_mode || self.check {
            stream.synchronize().map_err(e)?;
            self.check_status()?;
        }
        self.stats.visits += 1;
        self.stats.rows += rows as u64;
        self.stats.max_far_extents = self.stats.max_far_extents.max(nfar as u64);
        Ok(())
    }

    /// Exact repair with the FP8 originals streamed through a bounded device buffer of `stage_chunk`
    /// extents (task fused-repair-default: the question forward beside a full arena). Per chunk: H2D of
    /// the chunk's two planes of this visit, far_repair_partial2 over its extents, finalize. Finalize
    /// rewrites o and lse, and the next chunk's partials are taken against the new lse, so the chunks
    /// compose exactly: o' = (o e^L + U1 + U2 + ...) / (e^L + D1 + D2 + ...).
    #[allow(clippy::too_many_arguments)]
    fn run_chunked(&mut self, x: AttnExt, nfar: usize, q: u64, lse: u64, o: u64, gate: u64, sink: u64, core: u64,
                   t: usize, stream: &Stream) -> Result<(), String> {
        if (0..nfar).any(|i| self.host.get(i).is_none_or(|h| h.is_none())) {
            return Err(format!("far repair: FP8 originals of the first {nfar} packed extents were not all captured"));
        }
        let ch = self.stage_chunk;
        let need = ch * 2 * PLANE;
        if std::env::var_os("Q1M_CHUNK_SYNC").is_some() { stream.synchronize().map_err(e)?; }
        if self.staging.as_ref().is_none_or(|s| s.bytes < need) {
            self.staging = None;
            self.staging = Some(DeviceBuffer::alloc(need).map_err(|e| format!("far repair chunk staging {need} B: {e}"))?);
        }
        let buf = self.staging.as_ref().unwrap().ptr;
        let s = x.stream as usize;
        let rows = t;
        let tp = self.timing_pair()?;
        if let Some(i) = tp { self.events[i].0.record(stream).map_err(e)?; }
        let h = HotArgs { elim: i32::MAX, ..Default::default() };
        let (t_, k_, m0, status, part, null) = (rows as i32, self.topk, 0i32, self.status.ptr, self.part.ptr, 0u64);
        let mut c0 = 0;
        while c0 < nfar {
            let c1 = (c0 + ch).min(nfar);
            for i in c0..c1 {
                let hb = self.host[i].as_ref().unwrap();
                // same stream: the copy waits for the previous chunk's kernels that read the buffer
                unsafe {
                    cuda::memcpy_htod_async(buf + ((i - c0) * 2 * PLANE) as u64, hb.as_ptr().add(2 * s * PLANE), 2 * PLANE, stream)
                        .map_err(e)?;
                }
            }
            let nsplit = (2048 / (8 * rows)).clamp(1, c1 - c0).min(MAX_SPLIT_ROWS / rows).max(1);
            let staged = buf.wrapping_sub((c0 * 2 * PLANE) as u64);
            let (e0_, nfar_, ns_) = (c0 as i32, c1 as i32, nsplit as i32);
            launch!(self.partial2, Dim { grid: (8, nsplit as u32, rows as u32), block: (256, 1, 1), smem: SMEM2 as u32 }, stream;
                    x, staged, h, e0_, nfar_, q, lse, t_, ns_, k_, m0, part, status).map_err(e)?;
            launch!(self.finalize, Dim { grid: (rows as u32, 24, 1), block: (128, 1, 1), smem: 0 }, stream;
                    part, ns_, t_, gate, sink, o, lse, core, null).map_err(e)?;
            self.stats.staged_bytes += ((c1 - c0) * 2 * PLANE) as u64;
            if std::env::var_os("Q1M_CHUNK_SYNC2").is_some() { stream.synchronize().map_err(e)?; }
            c0 = c1;
        }
        if let Some(i) = tp { self.events[i].1.record(stream).map_err(e)?; }
        stream.synchronize().map_err(e)?;
        self.check_status()?;
        self.stats.visits += 1;
        self.stats.rows += rows as u64;
        self.stats.max_far_extents = self.stats.max_far_extents.max(nfar as u64);
        Ok(())
    }

    fn compare_parts(&self, n: usize, stream: &Stream) -> Result<bool, String> {
        stream.synchronize().map_err(e)?;
        let bytes = n * 24 * 130 * 4;
        let mut a = vec![0u8; bytes];
        let mut b = vec![0u8; bytes];
        cuda::memcpy_dtoh(&mut a, self.part.ptr).map_err(e)?;
        cuda::memcpy_dtoh(&mut b, self.part2.ptr).map_err(e)?;
        Ok(a != b)
    }

    fn check_status(&self) -> Result<(), String> {
        let mut flags = [0u8; 4];
        cuda::memcpy_dtoh(&mut flags, self.status.ptr).map_err(e)?;
        if flags != [0; 4] { return Err(format!("far repair kernel status {:?}", u32::from_le_bytes(flags))); }
        Ok(())
    }

    /// Between decode steps (the caller has synchronized the forward): collect the step's hit
    /// statistics and promote the rows that missed (LRU victims, CPU gather from the pinned FP8
    /// originals into a pinned stage, H2D on the fetch stream, insert kernel). Not on the step's path.
    pub fn hot_after_step(&mut self) -> Result<HotStepStats, String> { self.hot_after_step_impl(false) }

    /// `hot_after_step` with the promotion done synchronously even in asynchronous mode (gathered
    /// question repair: the second pass must see every row the first pass selected).
    pub fn hot_promote_now(&mut self) -> Result<HotStepStats, String> { self.hot_after_step_impl(true) }

    fn hot_after_step_impl(&mut self, force_sync: bool) -> Result<HotStepStats, String> {
        self.check_status()?;
        let mut repair_ms = 0.0;
        for i in 0..self.events_used {
            repair_ms += Event::elapsed_ms(&self.events[i].0, &self.events[i].1).map_err(e)? as f64;
        }
        self.events_used = 0;
        let host = &self.host;
        let h = self.hot.as_mut().ok_or("no hot region")?;
        if h.step >= 3000 {
            // LRU stamps live in 4096 histogram bins: rebase by 2048 (older stamps clamp to 0) so sessions run on
            let n = h.total_slots;
            let mut b = vec![0u8; n * 4];
            cuda::memcpy_dtoh(&mut b, h.stamp).map_err(e)?;
            for c in b.chunks_exact_mut(4) {
                let v = u32::from_le_bytes(c.try_into().unwrap()).saturating_sub(2048);
                c.copy_from_slice(&v.to_le_bytes());
            }
            cuda::memcpy_htod(h.stamp, &b).map_err(e)?;
            h.step -= 2048;
        }
        let t_all = Instant::now();
        let w = h.words() as i32;
        let (poff_dev, pcap_dev) = (h.plane_off_dev.ptr, h.plane_cap_dev.ptr);
        let fs = &h.fetch;
        // asynchronous mode: insert what the worker gathered and copied during the step just finished
        let (mut async_gather_ms, mut async_dma_ms, mut async_insert_ms) = (0.0, 0.0, 0.0);
        if let Some(pf) = h.pending.take() {
            let (g, d) = pf.handle.join().map_err(|_| "fetch worker panicked")??;
            if pf.rows == 0 { async_gather_ms = g; async_dma_ms = d; } else {
            async_gather_ms = g;
            async_dma_ms = d;
            let t0 = Instant::now();
            let (g0_, g1_, r_, step_) = (0i32, pf.rows as i32, h.rows as i32, h.step as i32);
            let (mp, vp, op, so, ro, kv, ds, sp) = (h.miss.ptr, h.victims.ptr, h.off.ptr, h.slot_of, h.row_of, h.kv, h.dstage.ptr, h.stamp);
            launch!(self.insert, Dim { grid: (pf.rows.div_ceil(8) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, fs;
                    mp, vp, op, g0_, g1_, poff_dev, r_, so, ro, sp, kv, ds, step_).map_err(e)?;
            fs.synchronize().map_err(e)?;
            async_insert_ms = t0.elapsed().as_secs_f64() * 1e3;
            classify_insert(&mut h.classifier, h.victims.ptr, &h.plane_off, pf.rows)?;
            }
        }
        let ev0 = Event::new(true).map_err(e)?;
        let ev1 = Event::new(true).map_err(e)?;
        ev0.record(fs).map_err(e)?;
        let (bm, sl, so, mi, co) = (h.bitmaps.ptr, h.bitmaps.ptr + (PLANES * h.words() * 4) as u64, h.slot_of, h.miss.ptr, h.counts.ptr);
        let r_compact = h.rows as i32;
        launch!(self.compact, Dim { grid: (PLANES as u32, 1, 1), block: (1024, 1, 1), smem: 0 }, fs; bm, sl, so, w, r_compact, poff_dev, pcap_dev, mi, co).map_err(e)?;
        ev1.record(fs).map_err(e)?;
        let mut counts = vec![0u8; PLANES * 16];
        let mut stats = vec![0u8; PLANES * 16];
        fs.synchronize().map_err(e)?;
        cuda::memcpy_dtoh(&mut counts, co).map_err(e)?;
        cuda::memcpy_dtoh(&mut stats, h.stats.ptr).map_err(e)?;
        cuda::memset_d8(h.stats.ptr, 0, h.stats.bytes).map_err(e)?;
        let compact_ms = Event::elapsed_ms(&ev0, &ev1).map_err(e)? as f64;
        let ci = |p: usize, k: usize| i32::from_le_bytes(counts[(p * 4 + k) * 4..(p * 4 + k) * 4 + 4].try_into().unwrap()) as u64;
        let sf = |p: usize, k: usize| f32::from_le_bytes(stats[(p * 4 + k) * 4..(p * 4 + k) * 4 + 4].try_into().unwrap()) as f64;
        let mut st = HotStepStats { step: h.step, repair_ms, compact_ms, ..Default::default() };
        let mut plane_cand = [0u64; PLANES];
        let mut plane_cand_ovf = [0u64; PLANES];
        if let Some(f) = self.fused.as_ref() {
            if std::env::var_os("Q1M_DEBUG_LSE").is_some() {
                let mut lb = vec![0u8; 8 * 24 * 4];
                cuda::memcpy_dtoh(&mut lb, f.lse_prev.ptr).map_err(e)?;
                let v: Vec<f32> = lb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                println!("LSE_PREV step={} v0={:?} v7={:?}", h.step, &v[..6], &v[7 * 24..7 * 24 + 6]);
            }
            let mut fc = vec![0u8; PLANES * 8];
            cuda::memcpy_dtoh(&mut fc, f.counts.ptr).map_err(e)?;
            cuda::memset_d8(f.counts.ptr, 0, f.counts.bytes).map_err(e)?;
            for p in 0..PLANES {
                plane_cand[p] = u32::from_le_bytes(fc[p * 8..p * 8 + 4].try_into().unwrap()) as u64;
                plane_cand_ovf[p] = u32::from_le_bytes(fc[p * 8 + 4..p * 8 + 8].try_into().unwrap()) as u64;
                st.cand += plane_cand[p];
                st.cand_overflow += plane_cand_ovf[p];
            }
        }
        for p in 0..PLANES {
            st.sel_rows += ci(p, 0);
            st.miss_rows += ci(p, 1);
            st.overflow_rows += ci(p, 1) - ci(p, 2);
            st.pair_hits += sf(p, 0);
            st.pair_misses += sf(p, 1);
            st.mass_hit += sf(p, 2);
            st.mass_miss += sf(p, 3);
            if let Some(acc) = h.plane_acc.as_mut() {
                acc[p][0] += ci(p, 0) as f64;
                acc[p][1] += ci(p, 1) as f64;
                acc[p][2] += ci(p, 2) as f64;
                acc[p][3] += sf(p, 0);
                acc[p][4] += sf(p, 1);
                acc[p][5] += sf(p, 2);
                acc[p][6] += sf(p, 3);
                acc[p][7] += plane_cand[p] as f64;
                acc[p][8] += plane_cand_ovf[p] as f64;
                acc[p][9] += 1.0;
            }
        }
        if !h.freeze {
            let mut taken: Vec<usize> = (0..PLANES).map(|p| ci(p, 2) as usize).collect();
            let raw_total: usize = taken.iter().sum();
            // Fair per-plane water-filling cap BEFORE hot_victims so spike steps never starve later
            // visits (3..7) and n_used[p] never desyncs from the promoted rows.
            if h.async_fetch && !force_sync && raw_total > STAGE_ROWS {
                let mut capped = vec![0usize; PLANES];
                let mut rem = STAGE_ROWS;
                let mut active: Vec<usize> = (0..PLANES).filter(|&p| taken[p] > 0).collect();
                while rem > 0 && !active.is_empty() {
                    let share = (rem / active.len()).max(1);
                    let mut next = Vec::with_capacity(active.len());
                    for p in active {
                        let room = taken[p] - capped[p];
                        let add = room.min(share).min(rem);
                        capped[p] += add;
                        rem -= add;
                        if capped[p] < taken[p] { next.push(p); }
                        if rem == 0 { break; }
                    }
                    active = next;
                }
                for p in 0..PLANES {
                    counts[(p * 4 + 2) * 4..(p * 4 + 2) * 4 + 4].copy_from_slice(&(capped[p] as i32).to_le_bytes());
                }
                cuda::memcpy_htod(co, &counts).map_err(e)?;
                taken = capped;
            }
            let mut off = vec![0i32; PLANES + 1];
            for p in 0..PLANES { off[p + 1] = off[p] + taken[p] as i32; }
            let total = off[PLANES] as usize;
            let (nu, sp, vi) = (h.n_used.ptr, h.stamp, h.victims.ptr);
            let status = self.status.ptr;
            launch!(self.victims, Dim { grid: (PLANES as u32, 1, 1), block: (1024, 1, 1), smem: 0 }, fs; co, nu, sp, poff_dev, pcap_dev, vi, status)
                .map_err(e)?;
            // the missed row lists, plane by plane, into one concatenated pinned array
            for p in 0..PLANES {
                if taken[p] == 0 { continue; }
                unsafe {
                    cuda::memcpy_dtoh_async(h.hmiss.as_ptr().add(off[p] as usize * 4), h.miss.ptr + (h.plane_off[p] * 4) as u64,
                        taken[p] * 4, fs).map_err(e)?;
                }
            }
            let offb: Vec<u8> = off.iter().flat_map(|v| v.to_le_bytes()).collect();
            fs.synchronize().map_err(e)?;
            cuda::memcpy_htod(h.off.ptr, &offb).map_err(e)?;
            let miss: &[i32] = unsafe { std::slice::from_raw_parts(h.hmiss.as_ptr() as *const i32, total) };
            if let Some(c) = h.classifier.as_mut() {
                for p in 0..PLANES {
                    for &r in &miss[off[p] as usize..off[p + 1] as usize] {
                        match c.state[p][r as usize] { 2 => st.miss_evicted += 1, 3 => st.miss_late += 1, _ => st.miss_cold += 1 }
                        c.state[p][r as usize] = 3;
                    }
                }
                c.pending = miss.to_vec();
                c.pending_off = off.clone();
            }
            if h.async_fetch && !force_sync {
                // worker: CPU gather of (at most STAGE_ROWS) rows, then H2D on its own stream; the insert
                // follows after the next step (above). Raw addresses stay valid: the worker is joined
                // before the stage, the lists or the originals can change.
                let rows = total.min(STAGE_ROWS);
                let miss_v = miss[..rows].to_vec();
                let off_v = off.clone();
                let hosts: Vec<(u64, usize)> = host.iter().map(|b| b.as_ref().map_or((0, 0), |b| (b.as_ptr() as u64, b.as_slice().len()))).collect();
                let (hs, hl, ds) = (h.hstage.as_ptr() as u64, h.hstage.as_slice().len(), h.dstage.ptr);
                let handle = std::thread::spawn(move || -> Result<(f64, f64), String> {
                    let _ctx = cuda::Context::new(0).map_err(e)?;
                    let st = Stream::new().map_err(e)?;
                    let t0 = Instant::now();
                    let stage = unsafe { std::slice::from_raw_parts_mut(hs as *mut u8, hl) };
                    let views: Vec<Option<&[u8]>> = hosts.iter().map(|&(p, n)| if p == 0 { None } else { Some(unsafe { std::slice::from_raw_parts(p as *const u8, n) }) }).collect();
                    gather_raw(&views, &miss_v, &off_v, 0, rows, stage)?;
                    let g = t0.elapsed().as_secs_f64() * 1e3;
                    let t1 = Instant::now();
                    unsafe { cuda::memcpy_htod_async(ds, hs as *const u8, rows * HOT_ROW, &st).map_err(e)?; }
                    st.synchronize().map_err(e)?;
                    Ok((g, t1.elapsed().as_secs_f64() * 1e3))
                });
                h.pending = Some(PendingFetch { handle, rows });
                st.promoted_rows = rows as u64;
                st.gather_ms = async_gather_ms;
                st.dma_insert_ms = async_dma_ms + async_insert_ms;
                let mut nu = vec![0u8; PLANES * 4];
                cuda::memcpy_dtoh(&mut nu, h.n_used.ptr).map_err(e)?;
                st.resident_rows = nu.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u64).sum();
                st.fetch_wall_ms = t_all.elapsed().as_secs_f64() * 1e3;
                h.step += 1;
                h.promoted_total += st.promoted_rows; h.steps_total += 1;
                h.promoted_total += st.promoted_rows; h.steps_total += 1;
        h.last = st;
                return Ok(st);
            }
            let mut gather_ms = 0.0;
            let mut dma_ms = 0.0;
            let mut g0 = 0;
            while g0 < total {
                let g1 = (g0 + STAGE_ROWS).min(total);
                let t0 = Instant::now();
                gather(host, miss, &off, g0, g1, h.hstage.as_mut_slice())?;
                gather_ms += t0.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                unsafe { cuda::memcpy_htod_async(h.dstage.ptr, h.hstage.as_ptr(), (g1 - g0) * HOT_ROW, fs).map_err(e)?; }
                let (g0_, g1_, r_, step_) = (g0 as i32, g1 as i32, h.rows as i32, h.step as i32);
                let (mp, vp, op, so, ro, kv, ds) = (h.miss.ptr, h.victims.ptr, h.off.ptr, h.slot_of, h.row_of, h.kv, h.dstage.ptr);
                launch!(self.insert, Dim { grid: ((g1 - g0).div_ceil(8) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, fs;
                        mp, vp, op, g0_, g1_, poff_dev, r_, so, ro, sp, kv, ds, step_).map_err(e)?;
                fs.synchronize().map_err(e)?;
                dma_ms += t0.elapsed().as_secs_f64() * 1e3;
                g0 = g1;
            }
            st.promoted_rows = total as u64;
            classify_insert(&mut h.classifier, h.victims.ptr, &h.plane_off, total)?;
            st.gather_ms = gather_ms;
            st.dma_insert_ms = dma_ms;
        }
        let mut nu = vec![0u8; PLANES * 4];
        cuda::memcpy_dtoh(&mut nu, h.n_used.ptr).map_err(e)?;
        st.resident_rows = nu.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u64).sum();
        st.fetch_wall_ms = t_all.elapsed().as_secs_f64() * 1e3;
        h.step += 1;
        h.last = st;
        self.check_status()?;
        Ok(st)
    }
}

impl Drop for FarRepair {
    fn drop(&mut self) {
        self.flush_plane_telemetry();
    }
}

/// Mirror an insert of `rows` rows of the promotion list into the classifier (victims read back from the device).
fn classify_insert(cl: &mut Option<MissClassifier>, victims: u64, plane_off: &[usize; PLANES + 1], rows: usize) -> Result<(), String> {
    let Some(c) = cl.as_mut() else { return Ok(()); };
    for p in 0..PLANES {
        let (a, b) = (c.pending_off[p] as usize, (c.pending_off[p + 1] as usize).min(rows));
        if b <= a { continue; }
        let mut v = vec![0u8; (b - a) * 4];
        cuda::memcpy_dtoh(&mut v, victims + (plane_off[p] * 4) as u64).map_err(e)?;
        for (i, w) in v.chunks_exact(4).enumerate() {
            let slot = i32::from_le_bytes(w.try_into().unwrap()) as usize;
            let row = c.pending[a + i] as usize;
            if c.state[p][row] == 1 { continue; }
            let old = c.row_of[p][slot];
            if old >= 0 { c.state[p][old as usize] = 2; }
            c.row_of[p][slot] = row as i32;
            c.state[p][row] = 1;
        }
    }
    Ok(())
}

/// `gather` over plain byte views of the originals (the asynchronous worker's form).
fn gather_raw(host: &[Option<&[u8]>], miss: &[i32], off: &[i32], g0: usize, g1: usize, stage: &mut [u8]) -> Result<(), String> {
    let n = g1 - g0;
    if n == 0 { return Ok(()); }
    let tmax = std::env::var("Q1M_GATHER_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16).max(1);
    let threads = tmax.min(n.div_ceil(4096)).max(1);
    let per = n.div_ceil(threads);
    let bad = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|sc| {
        for (ti, chunk) in stage[..n * HOT_ROW].chunks_mut(per * HOT_ROW).enumerate() {
            let bad = &bad;
            sc.spawn(move || {
                let a = g0 + ti * per;
                let mut p = off.partition_point(|&o| o as usize <= a) - 1;
                for (k, dst) in chunk.chunks_exact_mut(HOT_ROW).enumerate() {
                    let g = a + k;
                    while off[p + 1] as usize <= g { p += 1; }
                    let row = miss[g] as usize;
                    let (ext, j, s, kh) = (row / E, row % E, p / 8, p % 8);
                    let Some(Some(b)) = host.get(ext) else { bad.store(true, std::sync::atomic::Ordering::Relaxed); return; };
                    let k0 = ((2 * s) * E + j) * FP8_ROW + kh * 128;
                    let v0 = ((2 * s + 1) * E + j) * FP8_ROW + kh * 128;
                    dst[..128].copy_from_slice(&b[k0..k0 + 128]);
                    dst[128..].copy_from_slice(&b[v0..v0 + 128]);
                }
            });
        }
    });
    if bad.into_inner() { return Err("hot gather: a missed row's extent was not captured".into()); }
    Ok(())
}

/// CPU gather of promoted rows [g0, g1) into `stage` (row = [K 128 B][V 128 B] of the plane's kv head).
fn gather(host: &[Option<PinnedBuffer>], miss: &[i32], off: &[i32], g0: usize, g1: usize, stage: &mut [u8]) -> Result<(), String> {
    let n = g1 - g0;
    let threads = 16.min(n.div_ceil(4096)).max(1);
    let per = n.div_ceil(threads);
    let bad = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|sc| {
        for (ti, chunk) in stage[..n * HOT_ROW].chunks_mut(per * HOT_ROW).enumerate() {
            let bad = &bad;
            sc.spawn(move || {
                let a = g0 + ti * per;
                let mut p = off.partition_point(|&o| o as usize <= a) - 1;
                for (k, dst) in chunk.chunks_exact_mut(HOT_ROW).enumerate() {
                    let g = a + k;
                    while off[p + 1] as usize <= g { p += 1; }
                    let row = miss[g] as usize;
                    let (ext, j, s, kh) = (row / E, row % E, p / 8, p % 8);
                    let Some(Some(src)) = host.get(ext) else { bad.store(true, std::sync::atomic::Ordering::Relaxed); return; };
                    let b = src.as_slice();
                    let k0 = ((2 * s) * E + j) * FP8_ROW + kh * 128;
                    let v0 = ((2 * s + 1) * E + j) * FP8_ROW + kh * 128;
                    dst[..128].copy_from_slice(&b[k0..k0 + 128]);
                    dst[128..].copy_from_slice(&b[v0..v0 + 128]);
                }
            });
        }
    });
    if bad.into_inner() { return Err("hot gather: a missed row's extent was not captured".into()); }
    Ok(())
}
