//! Far keys in 4-bit form for prefill global attention, an experiment behind the non-default Cargo
//! feature `prefill-far4` (task prefill-far-4bit; design R3 in agent-doc/design/model-properties-and-redesign.md).
//!
//! In a T > 8 fast global visit, the leading packed (NVFP4) extents that every query row sees in full and
//! beyond the 1024-position relative bias are the *far* keys. They go through `far_attn_q2`
//! (serving-engine/experiments/prefill_far_4bit/far_kernels.cu): QK on the block-scaled FP4 tensor cores
//! with K exactly as stored and Q quantized as two NVFP4 terms, PV on the block-scaled FP8 tensor cores
//! (P e4m3 with a power-of-two scale per row and 32 keys, V decoded NVFP4 -> e4m3), fp32 online state,
//! a flat key-partitioned scan merged in fp32. The remaining (near) keys run through
//! `attn_prefill_tiled_near`, today's tiled kernel started at the first near key, which merges the far
//! state before its epilogue. Workspace is borrowed from the decode partial buffer, idle during prefill.
use crate::cuda::{Dim, Function, Module, Stream};
use crate::fwd::AttnExt;
use crate::kv::ExtentFormat;
use crate::launch;

pub const FAR_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_far4.cubin"));
pub const PREFILL_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_kernels.cubin"));
pub const ATTN_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_kernels.cubin"));
const FAR_SMEM: i32 = 4 * (64 * 80 + 64 * 8 + 64 * 64 + 64 * 8) + 2 * 128 * 80;
const FAR_SMEM_F8: i32 = 4 * 2 * 64 * 144 + 2 * 128 * 80;
const PREFILL_SMEM: i32 = 2 * 2 * 64 * 136 * 2;
const PART: usize = 24 * 130 * 4; // bytes of one row's partial state
/// Warps per far CTA (FW in far_kernels.cu, default 8 = the v2 shape): 16 query-head rows each. 12 warps was
/// 12% faster per far visit but ran prefill at the card's power cap (results/2026-11-26-xid79-bisect).
const FW: usize = 8;

/// Keep the original floating-point reduction boundaries for the capacity and row count.
fn split_counts(t: usize, segs: &[(ExtentFormat, usize, usize)], total: usize, work_bytes: u64) -> Option<Vec<usize>> {
    if t == 0 || total == 0 { return None; }
    let ctas = (3 * t).div_ceil(16 * FW) * 8;
    let zt = 256usize.div_ceil(ctas).clamp(1, 4).max(segs.len());
    // split counts in proportion to the extents of each segment
    let mut zs: Vec<usize> = segs.iter().map(|s| (zt * s.2).div_ceil(total).clamp(1, s.2)).collect();
    let fixed = t * PART + 2 * t * 24 * 72 + 2 * t * 24 * 132 + 256;
    let need = |zs: &[usize]| { let a: usize = zs.iter().sum(); fixed + if a > 1 { a * t * PART } else { 0 } };
    while need(&zs) > work_bytes as usize {
        let Some((i, _)) = zs.iter().enumerate().filter(|(_, &z)| z > 1).max_by_key(|(_, &z)| z) else { break };
        zs[i] -= 1;
    }
    (need(&zs) <= work_bytes as usize).then_some(zs)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Far4Stats {
    /// Global visits that used the far/near split, and those that fell back to the tiled kernel.
    pub visits: u64,
    pub fallbacks: u64,
    pub rows: u64,
    /// Sum over split visits of query rows x far keys.
    pub far_row_keys: u64,
    /// Sum over split visits of query rows x FP8 keys taken by far_attn_f8 (fp8_mid).
    pub mid_row_keys: u64,
    /// Sum over split visits of query rows x FP8-K/NVFP4-V keys taken by far_attn_f8k (task long-prefill-speed).
    pub f8k_row_keys: u64,
}

pub struct PrefillFar4 {
    quant: Function,
    attn: Function,
    merge: Function,
    near: Function,
    attn_f8: Function,
    attn_f8h: Function,
    attn_q1: Function,
    attn_f8hh: Function,
    attn_f8k: Function,
    quant_mx8: Function,
    _far: Module,
    _attn: Module,
    pub enabled: bool,
    /// Also route the FP8 extents beyond every row's bias window through far_attn_f8 (MXFP8 Q, fp8 PV);
    /// the tiled kernel then only reads the last extent(s) before the rows plus the rows themselves.
    /// Q is one MXFP8 term. The two-term kernel was removed: it dropped the card off the bus (Xid 79).
    pub fp8_mid: bool,
    /// Bit s set: global stream s (visit order 5, 11, 17, 23, 29, 35, 41, 47) computes the FP8 middle with
    /// `far_attn_f8h` (Q bf16 -> f16, K e4m3 -> f16, f16 MMAs for QK; PV as far_attn_f8) instead of the one-term
    /// MXFP8 Q (task prefill-arithmetic-attribution).
    pub mid_exact_q: u8,
    /// Bit s set: stream s uses `far_attn_f8hh` (exact Q as above and P f16 / V f16 for PV on f16 MMAs).
    pub mid_f16_p: u8,
    /// NVFP4 far keys with Q as one NVFP4 term (`far_attn_q1`) instead of two (task prefill-arithmetic-attribution).
    pub far_q1: bool,
    pub stats: Far4Stats,
}

impl PrefillFar4 {
    pub fn new() -> Result<PrefillFar4, String> {
        let far = Module::load(FAR_CUBIN).map_err(|e| format!("prefill far4 module: {e}"))?;
        let am = Module::load(ATTN_CUBIN).map_err(|e| format!("prefill far4 attention module: {e}"))?;
        let f = |m: &Module, n: &str| m.function(n).map_err(|e| e.to_string());
        let attn = f(&far, "far_attn_q2")?;
        attn.set_max_dynamic_smem(FAR_SMEM).map_err(|e| e.to_string())?;
        let attn_q1 = f(&far, "far_attn_q1")?;
        attn_q1.set_max_dynamic_smem(FAR_SMEM).map_err(|e| e.to_string())?;
        let near = f(&am, "attn_prefill_tiled_near")?;
        near.set_max_dynamic_smem(PREFILL_SMEM).map_err(|e| e.to_string())?;
        let attn_f8 = f(&far, "far_attn_f8")?;
        attn_f8.set_max_dynamic_smem(FAR_SMEM_F8).map_err(|e| e.to_string())?;
        let attn_f8h = f(&far, "far_attn_f8h")?;
        attn_f8h.set_max_dynamic_smem(FAR_SMEM_F8).map_err(|e| e.to_string())?;
        let attn_f8hh = f(&far, "far_attn_f8hh")?;
        attn_f8hh.set_max_dynamic_smem(FAR_SMEM_F8).map_err(|e| e.to_string())?;
        let attn_f8k = f(&far, "far_attn_f8k")?;
        attn_f8k.set_max_dynamic_smem(FAR_SMEM_F8).map_err(|e| e.to_string())?;
        Ok(PrefillFar4 { quant: f(&far, "far_q_quant")?, attn, merge: f(&far, "far_merge")?, near, attn_f8, attn_f8h, attn_q1, attn_f8hh, attn_f8k,
            quant_mx8: f(&far, "far_q_mx8")?, _far: far, _attn: am, enabled: true, fp8_mid: false, mid_exact_q: 0, mid_f16_p: 0, far_q1: false, stats: Far4Stats::default() })
    }

    /// One fast global visit of T > 8 rows at positions p0 .. p0 + T - 1 whose bias is already in `bias`.
    /// `runs` = the leading extents of the log as (format, count) runs, oldest first. The far part is the longest
    /// prefix of whole extents that every row sees in full beyond the relative-bias window and whose format has a
    /// far kernel: NVFP4 (far_attn_q2), FP8-K/NVFP4-V (far_attn_f8k), FP8 (far_attn_f8, only with `fp8_mid`).
    /// Returns Ok(false) when the split does not apply (the caller then runs the tiled kernel unchanged).
    #[cfg(feature = "joint-fp8")]
    pub(crate) fn can_read_joint_prefix(&self, rows: usize, n0: u64, e: u64, last_joint: usize, work: u64) -> bool {
        if !self.enabled || !self.fp8_mid || self.mid_exact_q != 0 || self.mid_f16_p != 0 || e != 4096 { return false; }
        let far_count = (n0.saturating_sub(1024) / e) as usize;
        last_joint < far_count && split_counts(rows, &[(ExtentFormat::Fp8, 0, far_count)], far_count, work).is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn visit(&mut self, stream: &Stream, x: AttnExt, joint: Option<Function>, runs: &[(ExtentFormat, usize)], p0: u64, t: usize, q: u64, bias: u64,
                 gate: u64, sink: u64, pscr: u64, core: u64, lse: u64, o: u64, work: u64, work_bytes: u64) -> Result<bool, String> {
        let e = x.e as u64;
        // every row must see every far key in full, and no far key may be inside the relative-bias window
        let fits_total = ((p0.saturating_sub(1024)) / e) as usize;
        let mut segs: Vec<(ExtentFormat, usize, usize)> = Vec::new(); // (format, first extent, count)
        let mut at = 0usize;
        for &(f, n) in runs {
            let ok = match f { ExtentFormat::Nvfp4 | ExtentFormat::Fp8KNv4V => true, ExtentFormat::Fp8 => self.fp8_mid, _ => false };
            if !ok || at >= fits_total { break; }
            let take = n.min(fits_total - at);
            if take > 0 { segs.push((f, at, take)); }
            at += take;
            if take < n { break; }
        }
        let total: usize = segs.iter().map(|s| s.2).sum();
        if !self.enabled || total == 0 || e % 64 != 0 {
            self.stats.fallbacks += u64::from(self.enabled);
            return Ok(false);
        }
        let Some(zs) = split_counts(t, &segs, total, work_bytes) else {
            self.stats.fallbacks += 1;
            return Ok(false);
        };
        let farb = work;
        let qc = work + (t * PART) as u64;
        let qs = qc + (2 * t * 24 * 64) as u64;
        let q8c = qs + (2 * t * 24 * 8) as u64;
        let q8s = q8c + (2 * t * 24 * 128) as u64;
        let part = (q8s + (2 * t * 24 * 4) as u64).div_ceil(256) * 256;
        let single = zs.iter().sum::<usize>() == 1;
        let t_ = t as i32;
        let (mut have_nv, mut have_mx) = (false, false);
        let mut slice = 0usize;
        for (&(f, first, n), &zr) in segs.iter().zip(&zs) {
            let per = n.div_ceil(zr);
            let z = n.div_ceil(per);
            let (ext0, next, per_) = (first as i32, n as i32, per as i32);
            let dst = if single { farb } else { part + (slice * t * PART) as u64 };
            let grid = Dim { grid: ((3 * t).div_ceil(16 * FW) as u32, 8, z as u32), block: (32 * FW as u32, 1, 1), smem: 0 };
            match f {
                ExtentFormat::Nvfp4 => {
                    let nterm = if self.far_q1 { 1i32 } else { 2i32 };
                    if !have_nv {
                        launch!(self.quant, Dim::new(((t * 24 * 8).div_ceil(256) as u32, 1, 1), 256, 0), stream; q, t_, nterm, qc, qs)
                            .map_err(|e| e.to_string())?;
                        have_nv = true;
                    }
                    let fk = if self.far_q1 { self.attn_q1 } else { self.attn };
                    launch!(fk, Dim { smem: FAR_SMEM as u32, ..grid }, stream; x, qc, qs, t_, ext0, next, per_, dst).map_err(|e| e.to_string())?;
                    self.stats.far_row_keys += t as u64 * n as u64 * e;
                }
                ExtentFormat::Fp8KNv4V | ExtentFormat::Fp8 => {
                    let f16p = f == ExtentFormat::Fp8 && (self.mid_f16_p >> (x.stream as u32 & 7)) & 1 == 1;
                    let exact_q = f == ExtentFormat::Fp8 && (f16p || (self.mid_exact_q >> (x.stream as u32 & 7)) & 1 == 1);
                    if !exact_q && !have_mx {
                        let nt8 = 1i32;
                        launch!(self.quant_mx8, Dim::new(((t * 24 * 4).div_ceil(256) as u32, 1, 1), 256, 0), stream; q, t_, nt8, q8c, q8s)
                            .map_err(|e| e.to_string())?;
                        have_mx = true;
                    }
                    let (kern, qa) = if f == ExtentFormat::Fp8KNv4V { (self.attn_f8k, q8c) }
                        else if f16p { (self.attn_f8hh, q) } else if exact_q { (self.attn_f8h, q) } else { (joint.unwrap_or(self.attn_f8), q8c) };
                    launch!(kern, Dim { smem: FAR_SMEM_F8 as u32, ..grid }, stream; x, qa, q8s, t_, ext0, next, per_, dst).map_err(|e| e.to_string())?;
                    if f == ExtentFormat::Fp8 { self.stats.mid_row_keys += t as u64 * n as u64 * e; } else { self.stats.f8k_row_keys += t as u64 * n as u64 * e; }
                }
                _ => unreachable!(),
            }
            slice += z;
        }
        if !single {
            let z_ = slice as i32;
            launch!(self.merge, Dim::new((t as u32, 24, 1), 128, 0), stream; part, z_, t_, farb).map_err(|e| e.to_string())?;
        }
        let (p0_, kb) = (p0 as i32, (total as u64 * e) as i32);
        launch!(self.near, Dim { grid: ((3 * t).div_ceil(128) as u32, 8, 1), block: (256, 1, 1), smem: PREFILL_SMEM as u32 }, stream;
                x, q, bias, p0_, t_, gate, sink, pscr, core, lse, o, kb, farb).map_err(|e| e.to_string())?;
        self.stats.visits += 1;
        self.stats.rows += t as u64;
        Ok(true)
    }
}

/// Prefill-width loop-controller kernels (experiments/long_prefill/prefill_kernels.cu, task long-prefill-speed).
pub struct PrefillBlend {
    pub pair_norm: Function,
    pub up_tc: Function,
    /// Task prefill-constant-part: k_pre_attn for local layers at >= 512 rows, 16 rows per CTA (byte-identical outputs).
    pub pre_attn_wide: Function,
    /// Task prefill-constant-part: NVFP4 wide expert GEMMs with MT 4 (byte-identical to the MT 2 kernels).
    pub nv_w13_mt4: Function,
    pub nv_w2_mt4: Function,
    _m: Module,
}
impl PrefillBlend {
    pub fn new() -> Result<PrefillBlend, String> {
        let m = Module::load(PREFILL_CUBIN).map_err(|e| format!("prefill kernels module: {e}"))?;
        let f = |n: &str| m.function(n).map_err(|e| e.to_string());
        Ok(PrefillBlend { pair_norm: f("f_blend_pair_norm")?, up_tc: f("f_blend_up_tc")?, pre_attn_wide: f("k_pre_attn_wide")?,
            nv_w13_mt4: { let g = f("k_expert_nvfp4_w13_wide_mt4")?; g.set_max_dynamic_smem(83968).map_err(|e| e.to_string())?; g },
            nv_w2_mt4: f("k_expert_nvfp4_w2_wide_mt4")?, _m: m })
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    #[test]
    fn original_fp8_frontiers_preserve_partial_order_and_workspace_limits() {
        let full_arena_work = 1025 * 8 * 24 * 130 * 4;
        for (rows, count, splits, per) in [(32,7,4,2), (122,15,4,4), (512,15,3,5),
            (122,235,4,59), (512,235,3,79), (122,254,4,64), (512,254,3,85)] {
            let result = split_counts(rows, &[(ExtentFormat::Fp8,0,count)], count, full_arena_work).unwrap();
            assert_eq!(result, vec![splits]);
            assert_eq!(count.div_ceil(result[0]), per);
        }
        let rows = 122;
        let minimum = rows * PART + 2 * rows * 24 * 72 + 2 * rows * 24 * 132 + 256;
        let segment = [(ExtentFormat::Fp8,0,15)];
        assert_eq!(split_counts(rows, &segment, 15, minimum as u64), Some(vec![1]));
        assert_eq!(split_counts(rows, &segment, 15, minimum as u64 - 1), None);
    }
}
