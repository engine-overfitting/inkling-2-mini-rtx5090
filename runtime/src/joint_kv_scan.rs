//! Lossless packed/global FP8 scan. The caller supplies the geometry chosen by the stock verifier.
use crate::cuda::{Dim, Function, Module, Stream};
use crate::fwd::AttnExt;

// NT, CG=1, KG=4, SK=64, flags=0. N1 uses three stages; N2U..N6U use two.
const ENTRIES: [(&str, u32, u32); 6] = [
    ("joint_fp8_kv2", 51_792, 68_016),
    ("joint_fp8_kv4", 37_456, 49_072),
    ("joint_fp8_kv6", 39_504, 51_120),
    ("joint_fp8_kv10", 41_552, 53_168),
    ("joint_fp8_kv13", 43_600, 55_216),
    ("joint_fp8_kv16", 45_648, 57_264),
];

pub struct JointKvScan {
    kernels: Vec<(Module, Function)>,
}

#[cfg(test)]
mod tests {
    use super::JointKvScan;

    #[test]
    fn match_shipping_scan_shapes_before_selecting_packed_data() {
        for (nt, rows, stock_bytes) in [(1, 1..=2, 51_792), (2, 3..=5, 37_456),
                (3, 6..=8, 39_504), (4, 9..=10, 41_552), (5, 11..=13, 43_600),
                (6, 14..=16, 45_648)] {
            for row in rows {
                assert!(JointKvScan::supports(nt, 64, 128, stock_bytes, row, 8192));
                assert!(!JointKvScan::supports(nt, 32, 128, stock_bytes, row, 8192));
                assert!(!JointKvScan::supports(nt, 64, 128, stock_bytes, row, 8256));
            }
        }
        assert!(!JointKvScan::supports(3, 64, 128, 55_888, 8, 4096)); // Three-stage N3.
        assert!(!JointKvScan::supports(6, 64, 128, 45_648, 17, 4096));
        assert!(!JointKvScan::supports(1, 64, 128, 51_792, 0, 4096));
    }
}

impl JointKvScan {
    /// True for stock kernels whose stage layout, query grouping and chunk size this reader preserves.
    pub fn supports(nt: usize, sk: usize, threads: u32, stock_smem: u32, rows: usize, chunk: usize) -> bool {
        if !(1..=16).contains(&rows) || !(64..=8192).contains(&chunk) || chunk % 64 != 0 {
            return false;
        }
        let expected_nt = (3 * rows).div_ceil(8);
        nt == expected_nt && sk == 64 && threads == 128 && stock_smem == ENTRIES[expected_nt - 1].1
    }

    pub fn load(images: [&[u8]; 6]) -> Result<Self, String> {
        let mut kernels = Vec::with_capacity(ENTRIES.len());
        for (image, (name, _, shared)) in images.into_iter().zip(ENTRIES) {
            let module = Module::load(image).map_err(|e| format!("joint scan {name}: {e}"))?;
            let func = module.function(name).map_err(|e| format!("joint scan {name}: {e}"))?;
            func.set_max_dynamic_smem(shared as i32).map_err(|e| format!("joint scan {name} shared memory: {e}"))?;
            kernels.push((module, func));
        }
        Ok(Self { kernels })
    }

    /// `x` must address only ordinary FP8 and F2C extents. Keep the stock query offsets, chunk,
    /// scan ordering and both downstream partial reductions, including when the verifier splits rows.
    pub fn launch(
        &self, nt: usize, sk: usize, threads: u32, stock_smem: u32, x: AttnExt,
        q: u64, bias: u64, p0: i32, nq: i32, chunk: i32, partials: u64, nchunks: u32, stream: &Stream,
    ) -> Result<(), String> {
        if !(1..=16).contains(&nq) || p0 < 0 || x.e != 4096 || x.s != 8 || !(0..8).contains(&x.stream) {
            return Err(format!("joint scan extent/query geometry E={} S={} stream={} p0={p0} nq={nq}", x.e, x.s, x.stream));
        }
        let keys = p0.checked_add(nq).ok_or("joint scan length overflow")? as u32;
        if !Self::supports(nt, sk, threads, stock_smem, nq as usize, chunk as usize) {
            return Err(format!("joint scan unsupported stock kernel nt={nt} sk={sk} threads={threads} smem={stock_smem} nq={nq} chunk={chunk}"));
        }
        if nchunks != keys.div_ceil(chunk as u32) {
            return Err(format!("joint scan chunk count keys={keys} chunk={chunk} nchunks={nchunks}"));
        }
        let (_, func) = &self.kernels[nt - 1];
        let dim = Dim::new((8, nchunks, 1), threads, ENTRIES[nt - 1].2);
        crate::launch!(*func, dim, stream; x, q, bias, p0, nq, chunk, partials)
            .map_err(|e| format!("{}: {e}", ENTRIES[nt - 1].0))
    }
}
