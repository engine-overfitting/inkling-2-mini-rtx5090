//! Task engine-start-time: byte round-trip test of the engine start. Builds the engine exactly as chat_server does
//! (elastic far NVFP4, FP8 KV, 1M capacity, t-max 2048, all 24 expert layers, Fast modes) and prints one digest per
//! loaded tensor: every always-resident tensor, every expert (each slot's packed parts), each low-bit projection plane
//! (codes, block scales, per-row scales), the FP8 unembedding and its scales, the derived-weights region and the
//! pinned host embedding table. Two starts compare equal iff every line is equal:
//!
//!   INKLING_QUANT_CACHE=0 INKLING_WEIGHT_READ=direct,4,32 start_check --out a.txt   # the start before this task
//!   start_check --out b.txt                                                         # cached / staged start
//!   cmp a.txt b.txt
//!
//!   start_check [--arena MIB (30700)] [--t-max N (2048)] --out FILE
use inkling_rt::cuda;
use inkling_rt::engine::{self, PROJ_FP8_FMT, PROJ_NV4X2_FMT, UNEMBED_FP8, UNEMBED_FP8_SCALE};
use inkling_rt::fwd::{self, Engine};
use inkling_rt::kv::Dtype;
use inkling_rt::model::N_LAYERS;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

/// 128-bit digest of a byte string (two multiply-rotate lanes over 8-byte words, 16 parts hashed in parallel and
/// combined in order). Detects any difference in practice; not a security hash.
fn digest(b: &[u8]) -> [u64; 2] {
    fn lanes(b: &[u8]) -> [u64; 2] {
        let (mut x, mut y) = (0x9e3779b97f4a7c15u64 ^ b.len() as u64, 0xc2b2ae3d27d4eb4fu64);
        let mut it = b.chunks_exact(8);
        for w in &mut it {
            let w = u64::from_le_bytes(w.try_into().unwrap());
            x = (x ^ w).wrapping_mul(0xff51afd7ed558ccd).rotate_left(31);
            y = (y.wrapping_add(w)).wrapping_mul(0xc4ceb9fe1a85ec53) ^ (y >> 29);
        }
        for &t in it.remainder() {
            x = (x ^ t as u64).wrapping_mul(0x100000001b3);
            y = y.rotate_left(7) ^ t as u64;
        }
        [x, y]
    }
    let parts = 16usize;
    let per = b.len().div_ceil(parts).max(1 << 16);
    let hs: Vec<[u64; 2]> = std::thread::scope(|s| {
        let hs: Vec<_> = b.chunks(per).map(|c| s.spawn(move || lanes(c))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut acc = [b.len() as u64, 0x243f6a8885a308d3];
    for h in hs {
        acc[0] = (acc[0] ^ h[0]).wrapping_mul(0x100000001b3).rotate_left(17);
        acc[1] = (acc[1] ^ h[1]).wrapping_mul(0xff51afd7ed558ccd).rotate_left(23);
    }
    acc
}

fn dev_digest(ptr: u64, n: u64, buf: &mut Vec<u8>) -> Result<[u64; 2], String> {
    buf.resize(n as usize, 0);
    // chunked D2H (pageable)
    let mut done = 0usize;
    while done < n as usize {
        let m = (256usize << 20).min(n as usize - done);
        cuda::memcpy_dtoh(&mut buf[done..done + m], ptr + done as u64).map_err(|e| e.to_string())?;
        done += m;
    }
    Ok(digest(buf))
}

fn run() -> Result<(), String> {
    let mut m = BTreeMap::new();
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        m.insert(k.trim_start_matches("--").to_string(), a.next().ok_or("missing value")?);
    }
    let out = PathBuf::from(m.get("out").ok_or("--out FILE")?);
    let arena: u64 = m.get("arena").map_or(Ok(30700), |v| v.parse().map_err(|_| "bad --arena"))?;
    let t_max: u32 = m.get("t-max").map_or(Ok(2048), |v| v.parse().map_err(|_| "bad --t-max"))?;
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source main env.sh")?);
    let t0 = std::time::Instant::now();
    let cfg = fwd::full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, t_max, (0..24).collect(), arena);
    let eng = Engine::new_with_elastic_far_nvfp4(cfg)?;
    let built = t0.elapsed().as_secs_f64();
    let rt = &eng.rt;
    let mut lines: Vec<String> = Vec::new();
    let mut buf = Vec::new();
    let mut total = 0u64;
    let mut put = |name: String, ptr: u64, n: u64, buf: &mut Vec<u8>, lines: &mut Vec<String>| -> Result<(), String> {
        let d = dev_digest(ptr, n, buf)?;
        total += n;
        lines.push(format!("{name} {n} {:016x}{:016x}", d[0], d[1]));
        Ok(())
    };
    for name in rt.layout.tensor_offset.keys() {
        let n = rt.header.tensors[name].bytes;
        put(format!("resident:{name}"), rt.tensor_ptr(name), n, &mut buf, &mut lines)?;
    }
    for l in 0..N_LAYERS {
        let g = &rt.geometry[l];
        for (e, s) in rt.slot_map[l].iter().enumerate() {
            let s = s.ok_or(format!("expert {l}.{e} not resident"))?;
            put(format!("expert:{l}:{e}"), rt.slot_ptr(s), g.bytes, &mut buf, &mut lines)?;
        }
    }
    if rt.fp8_proj {
        for l in 0..N_LAYERS {
            for kind in 0..7 {
                let (_, _, n, k) = rt.proj_fp8[l][kind];
                let (w, s) = rt.proj_fp8_ptr(l, kind);
                match rt.proj_fmt[kind] {
                    PROJ_NV4X2_FMT => {
                        put(format!("proj:{l}:{kind}:codes"), w, n * k, &mut buf, &mut lines)?;
                        put(format!("proj:{l}:{kind}:block_scales"), w + n * k, n * k / 8, &mut buf, &mut lines)?;
                        put(format!("proj:{l}:{kind}:row_scales"), s, n * 8, &mut buf, &mut lines)?;
                    }
                    PROJ_FP8_FMT => {
                        put(format!("proj:{l}:{kind}:fp8"), w, n * k, &mut buf, &mut lines)?;
                        put(format!("proj:{l}:{kind}:row_scales"), s, n * 4, &mut buf, &mut lines)?;
                    }
                    _ => {}
                }
            }
        }
    }
    if rt.fp8_unembed {
        let t = &rt.header.tensors["model.llm.unembed.weight"];
        put("unembed_fp8:weight".into(), rt.region_ptr(UNEMBED_FP8), t.shape[0] * t.shape[1], &mut buf, &mut lines)?;
        put("unembed_fp8:row_scales".into(), rt.region_ptr(UNEMBED_FP8_SCALE), t.shape[0] * 4, &mut buf, &mut lines)?;
    }
    let dr = rt.layout.region("derived weights (scaled queries)");
    put("region:derived weights".into(), rt.arena.ptr + dr.offset, dr.bytes, &mut buf, &mut lines)?;
    let et = eng.embedding_table();
    let d = digest(et);
    lines.push(format!("host:embedding table {} {:016x}{:016x}", et.len(), d[0], d[1]));
    let _ = engine::PROJ_BF16_FMT;
    let mut f = std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    for l in &lines { writeln!(f, "{l}").map_err(|e| e.to_string())?; }
    let all = digest(lines.join("\n").as_bytes());
    println!("start_check: built in {built:.2} s; {} tensors, {:.2} GB device + {:.2} GB host; digest of all {:016x}{:016x} -> {}",
        lines.len(), total as f64 / 1e9, et.len() as f64 / 1e9, all[0], all[1], out.display());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("start_check: {e}");
        std::process::exit(1);
    }
}
