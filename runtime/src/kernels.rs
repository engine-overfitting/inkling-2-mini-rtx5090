//! Typed launchers for the slice-1 kernels (names and ABIs from experiments/kernel_bandwidth and
//! experiments/kernel_toolchain), plus their CPU references.

use crate::cuda::{Dim, Function, Module, Result, Stream};
use crate::launch;
use crate::util::{bf16_to_f32, e2m1_to_f64, e4m3_to_f64};

pub struct Kernels {
    pub empty: Function,
    pub gemv_k2304: Function,
    pub rmsnorm_reg: Function,
    pub nvfp4_dequant: Function,
}

impl Kernels {
    pub fn load(m: &Module) -> Result<Kernels> {
        Ok(Kernels {
            empty: m.function("k_empty")?,
            gemv_k2304: m.function("gemv_bf16_b1_k2304")?,
            rmsnorm_reg: m.function("k_rmsnorm_reg")?,
            nvfp4_dequant: m.function("nvfp4_gather_gemv_dequant")?,
        })
    }

    pub fn empty(&self, s: &Stream) -> Result<()> {
        launch!(self.empty, Dim::new((1, 1, 1), 32, 0), s;)
    }

    /// y[n] (f32) = W[n, :] . x  with W bf16 [n_rows, 2304], x bf16 [2304].
    pub fn gemv_k2304(&self, s: &Stream, w: u64, x: u64, y: u64, n_rows: i32) -> Result<()> {
        launch!(self.gemv_k2304, Dim::new(((n_rows as u32) / 8, 1, 1), 256, 2304 * 2), s; w, x, y, n_rows)
    }

    /// One-block RMSNorm of n <= 2304 bf16 values with bf16 gamma, eps 1e-6.
    pub fn rmsnorm(&self, s: &Stream, x: u64, gamma: u64, out: u64, n: i32) -> Result<()> {
        launch!(self.rmsnorm_reg, Dim::new((1, 1, 1), 256, 0), s; x, gamma, out, n)
    }

    /// Weight-only NVFP4 GEMV of ONE expert held in a slot: y[n] = sum_k W[n,k] x[k] * amax/denom.
    /// `experts` must point at an int 0 (the kernel indexes W by experts[s]; a slot holds one expert).
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_expert_gemv(
        &self, s: &Stream, w: u64, wscale: u64, amax_e: u64, denom: u64, experts: u64, x: u64, y: u64, n: i32, k: i32,
    ) -> Result<()> {
        let x_stride: i64 = 0;
        launch!(self.nvfp4_dequant, Dim::new(((n as u32) / 8, 1, 1), 256, 0), s;
                w, wscale, amax_e, denom, experts, x, x_stride, y, n, k)
    }
}

/// CPU reference: bf16 GEMV in f64.
pub fn ref_gemv_bf16(w: &[u8], x: &[u16], n_rows: usize) -> Vec<f64> {
    let k = x.len();
    (0..n_rows)
        .map(|n| {
            (0..k)
                .map(|j| {
                    let b = u16::from_le_bytes([w[(n * k + j) * 2], w[(n * k + j) * 2 + 1]]);
                    bf16_to_f32(b) as f64 * bf16_to_f32(x[j]) as f64
                })
                .sum()
        })
        .collect()
}

/// CPU reference: NVFP4 (e2m1 nibbles, low nibble = even k; e4m3 scale per 16 values) GEMV in f64.
pub fn ref_nvfp4_gemv(w: &[u8], scale: &[u8], x: &[f32], n: usize, amax: f32, denom: f32) -> Vec<f64> {
    let k = x.len();
    (0..n)
        .map(|r| {
            let mut acc = 0f64;
            for blk in 0..k / 16 {
                let sc = e4m3_to_f64(scale[r * (k / 16) + blk]);
                let mut part = 0f64;
                for j in 0..16 {
                    let kk = blk * 16 + j;
                    let byte = w[r * (k / 2) + kk / 2];
                    let nib = if kk % 2 == 0 { byte & 0xf } else { byte >> 4 };
                    part += e2m1_to_f64(nib) * x[kk] as f64;
                }
                acc += part * sc;
            }
            acc * amax as f64 / denom as f64
        })
        .collect()
}

/// max |got - ref| / max |ref|
pub fn rel_err(got: &[f32], r: &[f64]) -> f64 {
    let mx = r.iter().fold(0f64, |a, v| a.max(v.abs()));
    let e = got.iter().zip(r).fold(0f64, |a, (g, v)| a.max((*g as f64 - v).abs()));
    e / mx.max(1e-30)
}
