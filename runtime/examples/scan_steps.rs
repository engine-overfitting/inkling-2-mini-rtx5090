//! Task multirow-scan-kernel: whole-step wall time of 1..16-row steps with the old (scanC / tiled) and the new
//! (scanm) global scan in one process, plus an end-to-end output check between the two.
//!
//!   --mode fill    --ctx N                 Engine::new, FP8 KV, zero-filled context (timing only)
//!   --mode prefill --ctx N --ids F.u32     Engine::new, FP8 KV, real prefill of N ids
//!   --mode image   --image DIR             far-NVFP4 window engine (16 near extents), image attached, all experts resident
//!   --rows-ids F.u32 (real text for the step rows)  --rows 1,2,4,8,16  --reps 9  --arms 0,2  --exec eager,graph
//!   --quality      teacher-forced next-token check: KL(old block || new block) and KL(old block || old row-by-row)
//! Output: `RESULT {json}` lines.
use inkling_rt::arena::{NoEviction, MIB};
use inkling_rt::fwd::{self, full_config, Arith, Engine, Modes};
use inkling_rt::kv::Dtype;
use inkling_rt::residency::{ResidencyConfig, ResidencyMode};
use inkling_rt::session::Session;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

fn read_u32(p: &Path) -> Result<Vec<u32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn step(eng: &mut Engine, toks: &[u32]) -> Result<f64, String> {
    let n = eng.kv.n;
    let s = Instant::now();
    eng.forward(toks, toks.len().min(fwd::SCORE_ROWS), &mut None, &mut NoEviction)?;
    let ms = s.elapsed().as_secs_f64() * 1e3;
    eng.kv.truncate(n).map_err(|e| e.to_string())?;
    Ok(ms)
}
fn logp(row: &[f32]) -> Vec<f64> {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = row.iter().map(|&x| ((x as f64) - mx).exp()).sum();
    let lz = z.ln() + mx;
    row.iter().map(|&x| x as f64 - lz).collect()
}
/// KL(p || q) and whether the argmaxes agree
fn kl(p: &[f32], q: &[f32]) -> (f64, bool) {
    let (lp, lq) = (logp(p), logp(q));
    let k = lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum::<f64>();
    let am = |v: &[f64]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    (k.max(0.0), am(&lp) == am(&lq))
}

fn run() -> Result<(), String> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut a = HashMap::new();
    let mut i = 0;
    while i < v.len() {
        let k = v[i].strip_prefix("--").ok_or(format!("bad option {}", v[i]))?.to_string();
        if i + 1 < v.len() && !v[i + 1].starts_with("--") { a.insert(k, v[i + 1].clone()); i += 2; } else { a.insert(k, "1".into()); i += 1; }
    }
    let get = |k: &str| a.get(k).cloned().ok_or(format!("--{k} required"));
    let num = |k: &str, d: u64| -> Result<u64, String> { a.get(k).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad --{k}"))) };
    let list = |k: &str, d: &str| -> Vec<String> { a.get(k).cloned().unwrap_or(d.into()).split(',').map(String::from).collect() };
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source main env.sh")?);
    let rows: Vec<usize> = list("rows", "1,2,4,8,16").iter().map(|x| x.parse().map_err(|_| "bad --rows")).collect::<Result<_, _>>()?;
    let arms: Vec<usize> = list("arms", "0,2").iter().map(|x| x.parse().map_err(|_| "bad --arms")).collect::<Result<_, _>>()?;
    let reps = num("reps", 9)? as usize;
    let rows_ids = read_u32(Path::new(&get("rows-ids")?))?;
    let modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast,
        global_attention: Arith::Fast, local_attention: Arith::Fast, small_ops: Arith::Fast };
    let mode = get("mode")?;
    let t0 = Instant::now();
    let mut eng = match mode.as_str() {
        "fill" | "prefill" => {
            let ctx = num("ctx", 4096)?;
            let cfg = full_config(snapshot, Dtype::Fp8, ctx + 4096, 64, (0..24).collect(), num("arena", 25000)?);
            let mut eng = Engine::new(cfg)?;
            eng.modes = modes;
            if mode == "fill" {
                eng.fake_fill(ctx)?;
            } else {
                let ids = read_u32(Path::new(&get("ids")?))?;
                if ids.len() < ctx as usize { return Err("ids shorter than ctx".into()); }
                for c in ids[..ctx as usize].chunks(64) { eng.forward(c, 1, &mut None, &mut NoEviction)?; }
            }
            eng
        }
        "image" => {
            let cfg = full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, 64, (0..24).collect(), num("arena", 29000)?);
            let mut eng = Engine::new_for_images_with_far_nvfp4_window(cfg, modes, num("near-extents", 16)? as u32)?;
            eng.attach_residency(ResidencyConfig { resident_bytes: num("residency-mib", 6144)? * MIB, max_rows: 64,
                mode: ResidencyMode::RouteDma, verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
            {
                let mut s = Session::new(&mut eng)?;
                let r = s.attach_image(&mut eng, Path::new(&get("image")?))?;
                println!("ATTACHED tokens={}", r.computed_len);
            }
            eng.detach_residency()?;
            eng
        }
        _ => return Err("--mode fill|prefill|image".into()),
    };
    let ctx = eng.kv.n;
    let (free, total) = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
    println!("READY ctx={ctx} load_s={:.1} device_used_mib={} far={:?}", t0.elapsed().as_secs_f64(), (total - free) as u64 / MIB, eng.far_kv_stats());

    for exec in list("exec", "eager") {
        eng.use_graph = exec == "graph";
        for &arm in &arms {
            fwd::MULTIROW_SCAN.store(arm, Ordering::Relaxed);
            for &r in &rows {
                if r > 8 && arm == 0 && ctx > 300_000 && !a.contains_key("old16") { continue; }  // 0.6 s per step: opt-in
                let mut w = Vec::new();
                for j in 0..reps + 2 {
                    let off = 32 * (j % 8);
                    let ms = step(&mut eng, &rows_ids[off..off + r])?;
                    if j >= 2 { w.push(ms); }
                }
                let med = median(&mut w);
                println!("RESULT {{\"what\":\"step\",\"ctx\":{ctx},\"exec\":\"{exec}\",\"arm\":{arm},\"rows\":{r},\"ms\":{med:.4},\"min_ms\":{:.4},\"tok_s_full_accept\":{:.1}}}",
                    w[0], r as f64 * 1e3 / med);
            }
        }
    }
    eng.use_graph = false;
    if a.contains_key("quality") {
        // teacher-forced: the same r real rows at the same context, logits of the last min(r, 8) rows
        let blocks = num("quality-blocks", 4)? as usize;
        for &r in rows.iter().filter(|&&r| r >= 2) {
            let lr = r.min(fwd::SCORE_ROWS);
            let (mut k_new, mut k_seq, mut k_seq_new) = (Vec::new(), Vec::new(), Vec::new());
            let (mut ag_new, mut ag_seq, mut n) = (0usize, 0usize, 0usize);
            for b in 0..blocks {
                let toks = &rows_ids[64 * b..64 * b + r];
                let n0 = eng.kv.n;
                let block = |eng: &mut Engine, arm: usize| -> Result<Vec<f32>, String> {
                    fwd::MULTIROW_SCAN.store(arm, Ordering::Relaxed);
                    eng.forward(toks, lr, &mut None, &mut NoEviction)?;
                    let l = eng.logits_host(lr)?;
                    eng.kv.truncate(n0).map_err(|e| e.to_string())?;
                    Ok(l)
                };
                let old = block(&mut eng, 0)?;
                let new = block(&mut eng, 2)?;
                // row by row with the old one-row scan (scanC q1) and with the new one (scanm)
                let mut seq_rows = |arm: usize| -> Result<Vec<Vec<f32>>, String> {
                    fwd::MULTIROW_SCAN.store(arm, Ordering::Relaxed);
                    let mut out = Vec::new();
                    for (i, &tk) in toks.iter().enumerate() {
                        eng.forward(&[tk], 1, &mut None, &mut NoEviction)?;
                        if i >= r - lr { out.push(eng.logits_host(1)?); }
                    }
                    eng.kv.truncate(n0).map_err(|e| e.to_string())?;
                    Ok(out)
                };
                let seq = seq_rows(0)?;
                let seq_new = seq_rows(2)?;
                let vocab = old.len() / lr;
                for i in 0..lr {
                    let o = &old[i * vocab..(i + 1) * vocab];
                    let (a1, b1) = kl(o, &new[i * vocab..(i + 1) * vocab]);
                    let (a2, b2) = kl(o, &seq[i]);
                    let (a3, _) = kl(&seq[i], &seq_new[i]);
                    k_new.push(a1); k_seq.push(a2); k_seq_new.push(a3);
                    ag_new += b1 as usize; ag_seq += b2 as usize; n += 1;
                }
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let mx = |v: &[f64]| v.iter().cloned().fold(0.0, f64::max);
            println!("RESULT {{\"what\":\"quality\",\"ctx\":{ctx},\"rows\":{r},\"logit_rows\":{n},\
\"kl_old_block_vs_new_block\":{:.3e},\"max\":{:.3e},\"argmax_agree_new\":{},\
\"kl_old_block_vs_old_rowwise\":{:.3e},\"max_rowwise\":{:.3e},\"argmax_agree_rowwise\":{},\
\"kl_old_rowwise_vs_new_rowwise\":{:.3e}}}",
                mean(&k_new), mx(&k_new), ag_new, mean(&k_seq), mx(&k_seq), ag_seq, mean(&k_seq_new));
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
