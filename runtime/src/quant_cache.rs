//! Task engine-start-time: the start-time quantized weights (low-bit attention projections, FP8 unembedding) stored
//! once in the workspace and copied back at every later start, instead of being recomputed (2.3-2.9 s per start,
//! results/2026-12-01-spec-round-split). Bytes only: the file holds exactly the device regions the quantizers wrote.
//!
//! File: `<dir>/q<proj formats>-u<fp8 unembed>.bin`, dir = `$INKLING_QUANT_CACHE` (`0` disables the cache) or
//! `$WS/.cache/quant-cache` (no cache when neither is set). Layout: 4 KiB header (magic, key, the regions' names,
//! file offsets and sizes), then each region at a 4 KiB-aligned offset.
//!
//! Staleness: the key hashes the weight file's identity (canonical path, device, inode, size, mtime, ctime), the
//! source tensors' names / offsets / shapes, the projection formats, the fp8-unembedding switch, the regions' sizes,
//! the quantizers' source text (compiled in) and FORMAT_VERSION. A changed key rewrites the file. Against a changed quantizer (code edits that keep the key) every
//! cached load is spot-checked: the smallest tensor of each quantizer present (host two-term NVFP4, device FP8 rows)
//! is recomputed and compared byte for byte with what was loaded; a mismatch recomputes everything and rewrites.
//! The file is written to a temporary name and renamed, so a reader never sees a partial file.

use crate::cuda::{self, Function};
use crate::engine::{self, Runtime, PROJ_FP8, PROJ_FP8_FMT, PROJ_FP8_SCALE, PROJ_NV4X2_FMT, UNEMBED_FP8, UNEMBED_FP8_SCALE};
use crate::loader::{self, CopyItem, Dst, LoadOptions};
use crate::model::N_LAYERS;
use std::io::Write;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::PathBuf;

const MAGIC: &[u8; 8] = b"INKQC001";
/// Bump when the stored bytes' meaning changes in a way the key does not see.
const FORMAT_VERSION: u64 = 1;
const HEADER_BYTES: u64 = 4096;
const ALIGN: u64 = 4096;
/// Rows recomputed on the device for the FP8 spot check.
const CHECK_ROWS: u64 = 64;

pub struct QuantCache {
    pub path: PathBuf,
    key: [u8; 16],
    regions: Vec<(&'static str, u64)>,
}

/// Two FNV-1a lanes with different offsets: a 128-bit cache key (not a security hash).
fn key128(parts: &[&[u8]]) -> [u8; 16] {
    let mut a = 0xcbf29ce484222325u64;
    let mut b = 0x84222325cbf29ce4u64;
    for p in parts {
        for &x in (p.len() as u64).to_le_bytes().iter().chain(p.iter()) {
            a = (a ^ x as u64).wrapping_mul(0x100000001b3);
            b = (b ^ x as u64).wrapping_mul(0x100000001b3).rotate_left(29);
        }
    }
    let mut k = [0u8; 16];
    k[..8].copy_from_slice(&a.to_le_bytes());
    k[8..].copy_from_slice(&b.to_le_bytes());
    k
}

fn cache_dir() -> Option<PathBuf> {
    match std::env::var("INKLING_QUANT_CACHE") {
        Ok(v) if v == "0" => None,
        Ok(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => std::env::var_os("WS").map(|ws| PathBuf::from(ws).join(".cache/quant-cache")),
    }
}

fn al(x: u64) -> u64 { x.div_ceil(ALIGN) * ALIGN }

/// The quantizers' source text, compiled in: an edit of either rebuilds the cache (beside the spot check at load).
const ENGINE_RS: &str = include_str!("engine.rs");
const ENGINE_FAST_CU: &str = include_str!("../kernels/engine_fast.cu");
/// `text` from the first `start` to the next `end` after it (the whole text when a marker is missing).
fn section<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let Some(a) = text.find(start) else { return text };
    let Some(b) = text[a..].find(end) else { return text };
    &text[a..a + b]
}
fn quantizer_source() -> Vec<u8> {
    let mut v = Vec::new();
    v.extend(section(ENGINE_RS, "pub(crate) fn quant_proj_nv4x2", "/// Copy items for one layer").as_bytes());
    v.extend(section(ENGINE_RS, "/// e4m3 value", "#[cfg(test)]").as_bytes());
    v.extend(section(ENGINE_FAST_CU, "f_quant_bf16_fp8_row(", "\ntemplate").as_bytes());
    v
}

impl QuantCache {
    /// The cache for this runtime's quantized regions, or None (nothing quantized at start, or the cache disabled).
    pub fn for_runtime(rt: &Runtime) -> Result<Option<QuantCache>, String> {
        let Some(dir) = cache_dir() else { return Ok(None) };
        let mut regions: Vec<(&'static str, u64)> = Vec::new();
        if rt.fp8_proj {
            for r in [PROJ_FP8, PROJ_FP8_SCALE] { regions.push((r, rt.layout.region(r).bytes)); }
        }
        if rt.fp8_unembed {
            for r in [UNEMBED_FP8, UNEMBED_FP8_SCALE] { regions.push((r, rt.layout.region(r).bytes)); }
        }
        if regions.is_empty() { return Ok(None); }
        let canon = rt.file.canonicalize().map_err(|e| format!("{}: {e}", rt.file.display()))?;
        let m = std::fs::metadata(&canon).map_err(|e| e.to_string())?;
        let stamp: Vec<u8> = [m.dev(), m.ino(), m.len(), m.mtime() as u64, m.mtime_nsec() as u64, m.ctime() as u64, m.ctime_nsec() as u64]
            .iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut src = Vec::new();
        let mut names: Vec<String> = Vec::new();
        if rt.fp8_proj {
            for l in 0..N_LAYERS {
                for kind in 0..7 {
                    if rt.proj_fmt[kind] != engine::PROJ_BF16_FMT { names.push(engine::proj_tensor_name(l, kind)); }
                }
            }
        }
        if rt.fp8_unembed { names.push("model.llm.unembed.weight".into()); }
        for n in &names {
            let t = rt.header.tensors.get(n).ok_or(format!("checkpoint missing {n}"))?;
            src.extend(n.as_bytes());
            for v in [t.offset, t.bytes].iter().chain(t.shape.iter()) { src.extend(v.to_le_bytes()); }
        }
        let reg: Vec<u8> = regions.iter().flat_map(|(n, b)| n.bytes().chain(b.to_le_bytes())).collect();
        let key = key128(&[MAGIC, &FORMAT_VERSION.to_le_bytes(), canon.as_os_str().as_encoded_bytes(), &stamp, &src,
            &rt.proj_fmt, &[rt.fp8_unembed as u8], &reg, &quantizer_source()]);
        let fmt: String = rt.proj_fmt.iter().map(|f| char::from(b'0' + f)).collect();
        let path = dir.join(format!("q{fmt}-u{}.bin", rt.fp8_unembed as u8));
        Ok(Some(QuantCache { path, key, regions }))
    }

    /// File offsets of the regions (after the header, each 4 KiB-aligned) and the total file size.
    fn plan(&self) -> (Vec<u64>, u64) {
        let mut off = HEADER_BYTES;
        let mut v = Vec::new();
        for (_, b) in &self.regions {
            v.push(off);
            off += al(*b);
        }
        (v, off)
    }

    fn header(&self) -> Vec<u8> {
        let (offs, total) = self.plan();
        let mut h = Vec::with_capacity(HEADER_BYTES as usize);
        h.extend(MAGIC);
        h.extend(self.key);
        h.extend(total.to_le_bytes());
        h.extend((self.regions.len() as u64).to_le_bytes());
        for ((name, bytes), off) in self.regions.iter().zip(&offs) {
            h.extend((name.len() as u64).to_le_bytes());
            h.extend(name.as_bytes());
            h.extend(off.to_le_bytes());
            h.extend(bytes.to_le_bytes());
        }
        assert!(h.len() as u64 <= HEADER_BYTES);
        h.resize(HEADER_BYTES as usize, 0);
        h
    }

    pub fn total_bytes(&self) -> u64 { self.plan().1 }

    /// Copy the cached regions into the arena if the file exists and its header matches this runtime.
    /// Ok(false): missing or stale (the caller recomputes and stores). The read goes through the runtime's pinned
    /// staging ring with `opts` (several positional readers).
    pub fn load(&self, rt: &Runtime, opts: LoadOptions) -> Result<bool, String> {
        let Ok(f) = std::fs::File::open(&self.path) else { return Ok(false) };
        let mut h = vec![0u8; HEADER_BYTES as usize];
        if f.read_exact_at(&mut h, 0).is_err() || h != self.header() { return Ok(false); }
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        if len != self.total_bytes() { return Ok(false); }
        drop(f);
        let (offs, _) = self.plan();
        let mut items: Vec<CopyItem> = self.regions.iter().zip(&offs)
            .map(|((name, bytes), off)| CopyItem { file_off: *off, len: *bytes, dst: Dst::Dev(rt.region_ptr(name)) })
            .collect();
        loader::load(&self.path, &mut items, opts, &rt.staging, &rt.stream)?;
        Ok(true)
    }

    /// Write the regions as they are now on the device (after the quantizers ran). Temporary file + rename.
    pub fn store(&self, rt: &Runtime) -> Result<(), String> {
        let dir = self.path.parent().ok_or("cache path has no directory")?;
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let tmp = dir.join(format!(".{}.tmp.{}", self.path.file_name().unwrap().to_string_lossy(), std::process::id()));
        let r = (|| -> Result<(), String> {
            let mut f = std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
            f.write_all(&self.header()).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; 64 << 20];
            for (name, bytes) in &self.regions {
                let base = rt.region_ptr(name);
                let mut done = 0u64;
                while done < *bytes {
                    let n = (buf.len() as u64).min(bytes - done) as usize;
                    cuda::memcpy_dtoh(&mut buf[..n], base + done).map_err(|e| e.to_string())?;
                    f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                    done += n as u64;
                }
                let pad = (al(*bytes) - bytes) as usize;
                f.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
            }
            f.sync_all().map_err(|e| e.to_string())?;
            std::fs::rename(&tmp, &self.path).map_err(|e| e.to_string())
        })();
        if r.is_err() { let _ = std::fs::remove_file(&tmp); }
        r
    }

    /// Recompute the smallest tensor of each quantizer in use and compare with the loaded device bytes.
    /// `scratch` is device memory of at least `scratch_bytes` the check may overwrite.
    pub fn spot_check(&self, rt: &Runtime, quant_fn: &Function, scratch: u64, scratch_bytes: u64, opts: LoadOptions) -> Result<Result<(), String>, String> {
        let dev = |ptr: u64, n: usize| -> Result<Vec<u8>, String> {
            let mut v = vec![0u8; n];
            cuda::memcpy_dtoh(&mut v, ptr).map_err(|e| e.to_string())?;
            Ok(v)
        };
        let smallest = |fmt: u8| -> Option<(usize, usize)> {
            (0..N_LAYERS).flat_map(|l| (0..7).map(move |k| (l, k))).filter(|&(_, k)| rt.proj_fmt[k] == fmt)
                .min_by_key(|&(l, k)| rt.header.tensors[&engine::proj_tensor_name(l, k)].bytes)
        };
        if rt.fp8_proj {
            if let Some((l, kind)) = smallest(PROJ_NV4X2_FMT) {
                let f = std::fs::File::open(&rt.file).map_err(|e| e.to_string())?;
                let (codes, scales, outer) = rt.quant_proj_nv4x2(&f, l, kind)?;
                let (dw, ds) = rt.proj_fp8_ptr(l, kind);
                if dev(dw, codes.len())? != codes || dev(dw + codes.len() as u64, scales.len())? != scales || dev(ds, outer.len())? != outer {
                    return Ok(Err(format!("two-term NVFP4 of layer {l} kind {kind} differs from the cache")));
                }
            }
            if let Some((l, kind)) = smallest(PROJ_FP8_FMT) {
                let t = &rt.header.tensors[&engine::proj_tensor_name(l, kind)];
                let (dw, ds) = rt.proj_fp8_ptr(l, kind);
                if let Err(e) = self.fp8_rows_match(rt, quant_fn, scratch, scratch_bytes, opts, t.offset, t.shape[0], t.shape[1], dw, ds, &dev)? {
                    return Ok(Err(format!("FP8 projection layer {l} kind {kind}: {e}")));
                }
            }
        }
        if rt.fp8_unembed {
            let t = &rt.header.tensors["model.llm.unembed.weight"];
            if let Err(e) = self.fp8_rows_match(rt, quant_fn, scratch, scratch_bytes, opts, t.offset, t.shape[0], t.shape[1],
                rt.region_ptr(UNEMBED_FP8), rt.region_ptr(UNEMBED_FP8_SCALE), &dev)? {
                return Ok(Err(format!("FP8 unembedding: {e}")));
            }
        }
        Ok(Ok(()))
    }

    /// Quantize the first CHECK_ROWS rows of a BF16 [n, k] tensor into scratch with the start-time kernel and compare.
    #[allow(clippy::too_many_arguments)]
    fn fp8_rows_match(&self, rt: &Runtime, quant_fn: &Function, scratch: u64, scratch_bytes: u64, opts: LoadOptions,
        file_off: u64, n: u64, k: u64, dw: u64, ds: u64, dev: &dyn Fn(u64, usize) -> Result<Vec<u8>, String>) -> Result<Result<(), String>, String> {
        let rows = CHECK_ROWS.min(n);
        let (src, w8, sc) = (scratch, scratch + al(rows * k * 2), scratch + al(rows * k * 2) + al(rows * k));
        if al(rows * k * 2) + al(rows * k) + rows * 4 > scratch_bytes { return Ok(Ok(())); }
        let mut items = vec![CopyItem { file_off, len: rows * k * 2, dst: Dst::Dev(src) }];
        loader::load(&rt.file, &mut items, opts, &rt.staging, &rt.stream)?;
        let (n_i32, k_i32) = (rows as i32, k as i32);
        let mut args: [*mut std::ffi::c_void; 5] = [
            &src as *const u64 as *mut _, &w8 as *const u64 as *mut _, &sc as *const u64 as *mut _,
            &n_i32 as *const i32 as *mut _, &k_i32 as *const i32 as *mut _,
        ];
        unsafe { cuda::launch_raw(*quant_fn, cuda::Dim::new((rows as u32, 1, 1), 256, 0), &rt.stream, &mut args) }.map_err(|e| e.to_string())?;
        rt.stream.synchronize().map_err(|e| e.to_string())?;
        if dev(w8, (rows * k) as usize)? != dev(dw, (rows * k) as usize)? || dev(sc, (rows * 4) as usize)? != dev(ds, (rows * 4) as usize)? {
            return Ok(Err(format!("the first {rows} rows differ from the cache")));
        }
        Ok(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quantizer_source_found() {
        let v = String::from_utf8(quantizer_source()).unwrap();
        assert!(v.starts_with("pub(crate) fn quant_proj_nv4x2") && v.contains("fn nv4_quant_row") && v.contains("cvt.rn.satfinite.e4m3x2"));
        assert!(v.len() < 20_000, "sections, not whole files");
    }
    #[test]
    fn key_separates_parts() {
        assert_ne!(key128(&[b"ab", b"c"]), key128(&[b"a", b"bc"]));
        assert_eq!(key128(&[b"x"]), key128(&[b"x"]));
    }
}
