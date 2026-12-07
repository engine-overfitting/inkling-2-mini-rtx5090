//! Quality-only projection weights. Reconstruct each row from its storage terms in f32,
//! then round once to BF16 before running the unchanged BF16 projection kernels.
use crate::cuda;
use crate::engine::{nv4_quant_row, proj_kind_index, proj_tensor_name, Runtime};
use crate::model::N_LAYERS;
use std::fs::File;
use std::os::unix::fs::FileExt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Format {
    Bf16,
    Copy,
    Fp8,
    Int8Row,
    Int8Per16,
    Nv4x2,
    Fp8Nv4,
    Nv4x3,
}

impl Format {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "copy" => Ok(Self::Copy),
            "fp8" => Ok(Self::Fp8),
            "int8-row" => Ok(Self::Int8Row),
            "int8-per16" => Ok(Self::Int8Per16),
            "nv4x2" => Ok(Self::Nv4x2),
            "fp8nv4" => Ok(Self::Fp8Nv4),
            "nv4x3" => Ok(Self::Nv4x3),
            _ => Err(format!(
                "unknown projection screen format {s:?}; expected bf16/copy/fp8/int8-row/int8-per16/nv4x2/fp8nv4/nv4x3"
            )),
        }
    }
}

fn parse_mix(s: &str) -> Result<[Format; 7], String> {
    if !s.contains('=') {
        return Ok([Format::parse(s)?; 7]);
    }
    let mut formats = [Format::Bf16; 7];
    let mut seen = [false; 7];
    for item in s.split(',') {
        let (kind, fmt) = item
            .split_once('=')
            .ok_or(format!("expected kind=format, got {item:?}"))?;
        let k = proj_kind_index(kind).ok_or(format!("unknown projection kind {kind:?}"))?;
        if seen[k] {
            return Err(format!("duplicate projection kind {kind}"));
        }
        seen[k] = true;
        formats[k] = Format::parse(fmt)?;
    }
    Ok(formats)
}

pub(super) fn from_env(native_packed: bool) -> Result<Option<[Format; 7]>, String> {
    let Some(value) = std::env::var_os("INKLING_PROJ_SCREEN") else {
        return Ok(None);
    };
    if native_packed || std::env::var_os("INKLING_PROJ_FAKEQ").is_some() {
        return Err("INKLING_PROJ_SCREEN requires BF16-resident projections (INKLING_FP8_PROJ=0) and an unset INKLING_PROJ_FAKEQ".into());
    }
    let s = value.to_str().ok_or("non-UTF8 INKLING_PROJ_SCREEN")?;
    parse_mix(s).map(Some)
}

fn bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

// CUDA uses RN-satfinite E4M3, including subnormals of step 2^-9. Match its FP32
// scale = amax / 448 and multiply by the rounded reciprocal before conversion.
fn fp8_row(r: &[f32], out: &mut [f32]) {
    let amax = r.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    let scale = if amax == 0.0 { 1.0 } else { amax / 448.0 };
    let inv = scale.recip();
    for (&x, v) in r.iter().zip(out) {
        let scaled = x * inv;
        let a = scaled.abs();
        let exponent = (((a.to_bits() >> 23) & 255) as i32 - 127).max(-6);
        let step = f32::from_bits(((exponent + 127 - 3) as u32) << 23);
        *v = ((a / step).round_ties_even() * step)
            .min(448.0)
            .copysign(scaled)
            * scale;
    }
}

// Match the frozen CPU precision receipt exactly. The physical surrogate is BF16
// for the stock GEMM; symmetric signed INT8 has a single zero code.
fn int8_row(source: &[f32], dest: &mut [f32], group: usize) {
    for (xs, ys) in source.chunks_exact(group).zip(dest.chunks_exact_mut(group)) {
        let am = xs.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale = if am == 0. { 1. } else { am / 127. };
        for (&x, y) in xs.iter().zip(ys) {
            let q = (x / scale).round_ties_even().clamp(-127., 127.) as i8;
            *y = f32::from(q) * scale;
        }
    }
}

struct Row {
    source: Vec<f32>,
    sum: Vec<f32>,
    residual: Vec<f32>,
    term: Vec<f32>,
    codes: Vec<u8>,
    scales: Vec<u8>,
}
impl Row {
    fn new(k: usize) -> Self {
        Self {
            source: vec![0.0; k],
            sum: vec![0.0; k],
            residual: vec![0.0; k],
            term: vec![0.0; k],
            codes: vec![0; k / 2],
            scales: vec![0; k / 16],
        }
    }
    fn reconstruct(&mut self, bytes: &mut [u8], format: Format) {
        if matches!(format, Format::Bf16 | Format::Copy) {
            return;
        }
        for (v, b) in self.source.iter_mut().zip(bytes.chunks_exact(2)) {
            *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        }
        match format {
            Format::Fp8 | Format::Fp8Nv4 => fp8_row(&self.source, &mut self.sum),
            Format::Int8Row => int8_row(&self.source, &mut self.sum, self.source.len()),
            Format::Int8Per16 => int8_row(&self.source, &mut self.sum, 16),
            _ => {
                nv4_quant_row(
                    &self.source,
                    &mut self.codes,
                    &mut self.scales,
                    &mut self.sum,
                );
            }
        }
        let residuals = match format {
            Format::Nv4x3 => 2,
            Format::Nv4x2 | Format::Fp8Nv4 => 1,
            _ => 0,
        };
        for _ in 0..residuals {
            for ((r, x), s) in self.residual.iter_mut().zip(&self.source).zip(&self.sum) {
                *r = x - s;
            }
            nv4_quant_row(
                &self.residual,
                &mut self.codes,
                &mut self.scales,
                &mut self.term,
            );
            for (s, t) in self.sum.iter_mut().zip(&self.term) {
                *s += t;
            }
        }
        for (b, v) in bytes.chunks_exact_mut(2).zip(&self.sum) {
            b.copy_from_slice(&bf16_rne(*v).to_le_bytes());
        }
    }
}

pub(super) fn apply(rt: &Runtime, formats: [Format; 7]) -> Result<(), String> {
    let file = File::open(&rt.file).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let mut tensors = 0;
    for l in 0..N_LAYERS {
        for (kind, &fmt) in formats.iter().enumerate() {
            if fmt == Format::Bf16 {
                continue;
            }
            let name = proj_tensor_name(l, kind);
            let t = &rt.header.tensors[&name];
            let [n, k] = t.shape[..] else {
                return Err(format!("{name}: expected a matrix"));
            };
            if t.dtype != "BF16" || k == 0 || k % 16 != 0 || t.bytes != n * k * 2 {
                return Err(format!(
                    "{name}: expected a contiguous BF16 matrix of 16-value blocks"
                ));
            }
            let (n, k) = (n as usize, k as usize);
            let mut bytes = vec![0; t.bytes as usize];
            file.read_exact_at(&mut bytes, t.offset)
                .map_err(|e| format!("read {name}: {e}"))?;
            std::thread::scope(|scope| {
                for chunk in bytes.chunks_mut(n.div_ceil(threads) * k * 2) {
                    scope.spawn(move || {
                        let mut row = Row::new(k);
                        for b in chunk.chunks_exact_mut(k * 2) {
                            row.reconstruct(b, fmt);
                        }
                    });
                }
            });
            if matches!(fmt, Format::Int8Row | Format::Int8Per16) {
                let hash = crate::session_image::hash_parts(&[&bytes])?;
                eprintln!("INT8_UPLOAD {name} {}", crate::session_image::hex(&hash));
            }
            cuda::memcpy_htod(rt.tensor_ptr(&name), &bytes)
                .map_err(|e| format!("upload {name}: {e}"))?;
            tensors += 1;
        }
    }
    eprintln!("projection screen: {formats:?} in q/r/gate/sink/k/v/o order; {tensors} reconstructed BF16 tensors");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parser() {
        assert_eq!(parse_mix("fp8nv4").unwrap(), [Format::Fp8Nv4; 7]);
        let m = parse_mix("k=nv4x3,v=fp8").unwrap();
        assert_eq!(&m[4..], &[Format::Nv4x3, Format::Fp8, Format::Bf16]);
        for s in ["", "all=bf16", "k=fp7", "q=fp8,q=nv4x2", "q=fp8,"] {
            assert!(parse_mix(s).is_err());
        }
    }
    #[test]
    fn int8_rounding_and_group_boundary() {
        let mut x = [0f32; 32];
        x[..7].copy_from_slice(&[127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
        x[16] = 0.125;
        let mut y = [0f32; 32];
        int8_row(&x, &mut y, 32);
        assert_eq!(&y[..7], &[127., 0., 0., 2., -2., 2., -2.]);
        assert_eq!(y[2].to_bits(), 0);
        assert_eq!(y[16], 0.);
        int8_row(&x, &mut y, 16);
        assert_eq!(y[16], 0.125);
        int8_row(&[0.; 32], &mut y, 16);
        assert!(y.iter().all(|v| v.to_bits() == 0));
    }
    #[test]
    fn fp8_edges() {
        let x = [
            448.,
            -448.,
            0.,
            2f32.powi(-9),
            2f32.powi(-10),
            1.0625,
            1.1875,
            -1.1875,
        ];
        let mut y = [0.; 8];
        fp8_row(&x, &mut y);
        assert_eq!(y, [448., -448., 0., 2f32.powi(-9), 0., 1., 1.25, -1.25]);
        fp8_row(&[0.; 8], &mut y);
        assert_eq!(y, [0.; 8]);
    }

    // CPU only. Sample sixteen stratified full rows per kind per physical tensor and preserve
    // the true row scales. Visit weights are the actual count for this layer in a forward.
    #[test]
    #[ignore]
    fn checkpoint_screen() {
        use crate::safetensors::Header;
        let filename = std::path::PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").unwrap())
            .join("model-00001-of-00001.safetensors");
        let header = Header::read(&filename).unwrap();
        let file = File::open(filename).unwrap();
        for f in [Format::Fp8, Format::Nv4x2, Format::Fp8Nv4, Format::Nv4x3] {
            let mut norm = [0.; 7];
            let mut err = [0.; 7];
            let mut equal = [0u64; 7];
            let mut seen = [0u64; 7];
            for l in 0..N_LAYERS {
                let visits = if (6..18).contains(&l) { 3 } else { 1 };
                for kind in 0..7 {
                    let t = &header.tensors[&proj_tensor_name(l, kind)];
                    let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
                    let mut row = Row::new(k);
                    for j in 0..16 {
                        let i = (2 * j + 1) * n / 32;
                        let mut src = vec![0u8; k * 2];
                        file.read_exact_at(&mut src, t.offset + (i * k * 2) as u64)
                            .unwrap();
                        let mut out = src.clone();
                        row.reconstruct(&mut out, f);
                        for (s, d) in src.chunks_exact(2).zip(out.chunks_exact(2)) {
                            let bf = |b: &[u8]| {
                                f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
                                    as f64
                            };
                            let (x, y) = (bf(s), bf(d));
                            norm[kind] += x * x * visits as f64;
                            err[kind] += (x - y).powi(2) * visits as f64;
                            if s == d {
                                equal[kind] += visits;
                            }
                            seen[kind] += visits;
                        }
                    }
                }
            }
            for (k, name) in ["q", "r", "gate", "sink", "k", "v", "o"].iter().enumerate() {
                println!("screen {f:?} {name} visits_weighted_sample={} relative_l2={:.8} exact_bf16={:.7}", seen[k], (err[k]/norm[k]).sqrt(), equal[k] as f64/seen[k] as f64);
            }
        }
    }
    #[test]
    #[ignore]
    fn kv_changed_weights() {
        use crate::safetensors::Header;
        let filename = std::path::PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").unwrap())
            .join("model-00001-of-00001.safetensors");
        let header = Header::read(&filename).unwrap();
        let file = File::open(filename).unwrap();
        for l in 0..N_LAYERS {
            for kind in [4, 5] {
                let name = proj_tensor_name(l, kind);
                let t = &header.tensors[&name];
                let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
                let mut source = vec![0; t.bytes as usize];
                file.read_exact_at(&mut source, t.offset).unwrap();
                let mut roundtrip = source.clone();
                std::thread::scope(|scope| {
                    for chunk in roundtrip.chunks_mut(n.div_ceil(12) * k * 2) {
                        scope.spawn(move || {
                            let mut row = Row::new(k);
                            for b in chunk.chunks_exact_mut(2 * k) {
                                row.reconstruct(b, Format::Nv4x3);
                            }
                        });
                    }
                });
                let changed = source
                    .chunks_exact(2)
                    .zip(roundtrip.chunks_exact(2))
                    .filter(|(a, b)| a != b)
                    .count();
                let visits = if (6..18).contains(&l) { 3 } else { 1 };
                println!(
                    "weight_changes layer={l} kind={} visits={visits} changed={changed} total={}",
                    if kind == 4 { "k" } else { "v" },
                    n * k
                );
            }
        }
    }
}
