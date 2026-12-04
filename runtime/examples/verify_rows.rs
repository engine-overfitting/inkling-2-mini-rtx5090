//! Task verify-row-cost (opus-verify2): verify-step cost at 1/2/4/8 rows and one context length, with an output
//! digest per step so two binaries (main, branch) can be compared bit for bit. Built like dram_timeline
//! (task dram-idle-timeline), which it extends with the digest. Needs `--features far-repair` (seal_far_now).
//!
//!   --mode 4k     Engine::new, FP8 KV, real prefill of 4096 doc tokens
//!   --mode 262k   Engine::new, FP8 KV, real prefill of 262,144 doc tokens (t_max 2048)
//!   --engine chat (4k / 262k): Engine::new_with_elastic_far_nvfp4 at full capacity, as chat_server builds it
//!   --mode 950k   far window engine (default far format), session image attached, sealed, compacted, residency
//!                 detached (fused_generate --mode plain); needs INKLING_FAR_GRAPH=1 for graphs
//!   --doc F.u32 --image DIR --rows 1,2,4,8 --steps N (timed graph steps per row count, after 3 warm-up steps)
//!   --rounds K   repeat the whole row sweep K times (alternation inside one process: rows interleave over time)
//!
//!   --sampled 1  (feature dspark; task copy-chain-15) each step is a sampled verify step: the fused device decision
//!                (one-hot q at the step's own tokens 2..rows, as a copy round) runs inside the forward and its 80-byte
//!                decision is read back inside the timed region; STEP lines then also carry "accepted"
//!   --split-check 1 (task copy-chain-15) per-row logits check instead of timing: per j, a 16-row step's logits against
//!                the same rows computed as two consecutive 8-row steps (8 + 8), and, as the engine's own reference, an
//!                8-row step's logits against 4 + 4; SPLIT lines with bit-equal rows, max |diff|, rel l2, argmax, KL
//! Every step runs `rows` document tokens at the context end and truncates back. Output lines:
//!   READY ...; STEP {"rows","round","j","wall_ms","argmax":[..],"digest":"<fnv64 of logits rows and final hidden>"}
use inkling_rt::{
    arena::NoEviction,
    fwd::{self, Arith, Engine, Modes},
    kv::Dtype,
};
#[cfg(feature = "far-repair")]
use inkling_rt::{arena::MIB, residency::{ResidencyConfig, ResidencyMode}, session::Session};
use std::{collections::HashMap, path::{Path, PathBuf}, time::{Duration, Instant}};

fn read_u32(p: &Path) -> Result<Vec<u32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b { *h ^= x as u64; *h = h.wrapping_mul(0x100000001b3); }
}

fn run() -> Result<(), String> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut m = HashMap::new();
    let mut i = 0;
    while i < v.len() {
        let k = v[i].strip_prefix("--").ok_or(format!("bad opt {}", v[i]))?.to_string();
        if i + 1 < v.len() && !v[i + 1].starts_with("--") { m.insert(k, v[i + 1].clone()); i += 2; } else { m.insert(k, "1".into()); i += 1; }
    }
    let mode = m.get("mode").cloned().unwrap_or("4k".into());
    let doc = read_u32(Path::new(m.get("doc").ok_or("--doc required")?))?;
    let steps: usize = m.get("steps").map_or(Ok(8), |s| s.parse().map_err(|_| "bad --steps"))?;
    let rounds: usize = m.get("rounds").map_or(Ok(1), |s| s.parse().map_err(|_| "bad --rounds"))?;
    let rows: Vec<usize> = m.get("rows").cloned().unwrap_or("1,2,4,8".into()).split(',')
        .map(|x| x.parse().map_err(|_| "bad --rows".to_string())).collect::<Result<_, _>>()?;
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source env.sh")?);
    let modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast,
        global_attention: Arith::Fast, local_attention: Arith::Fast, small_ops: Arith::Fast };
    let t0 = Instant::now();
    let (mut eng, row_off) = match mode.as_str() {
        "4k" | "262k" => {
            let n: usize = if mode == "4k" { 4096 } else { 262_144 };
            let t_max = if mode == "4k" { 512 } else { 2048 };
            let arena = if mode == "4k" { 24000 } else { 26000 };
            // --engine chat (task step-bus-gap-4): the chat's constructor (two-term NVFP4 input projections, elastic far
            // KV) at the model's full capacity; default "new" = Engine::new (BF16 projections), unchanged
            let chat = m.get("engine").map(String::as_str) == Some("chat");
            let cap = if chat { fwd::MODEL_CONTEXT_TOKENS } else { (n + 8192) as u64 };
            let cfg = fwd::full_config(snapshot, Dtype::Fp8, cap, t_max, (0..24).collect(), arena);
            let mut e = if chat { Engine::new_with_elastic_far_nvfp4(cfg)? } else { Engine::new(cfg)? };
            if chat { println!("ENGINE chat proj_fmt={:?}", e.rt.proj_fmt); }
            e.modes = modes;
            for c in doc[..n].chunks(t_max as usize) { e.forward(c, 1, &mut None, &mut NoEviction)?; }
            e.rt.ctx.synchronize().map_err(|e| e.to_string())?;
            (e, n)
        }
        #[cfg(feature = "far-repair")]
        "950k" => {
            let near_default = if inkling_rt::kv::FarKvPolicy::format_from_env() == inkling_rt::kv::ExtentFormat::Fp8KNv4V { 2 } else { 16 };
            let cfg = fwd::full_config(snapshot, Dtype::Fp8, 1_048_576, 2048, (0..24).collect(), 30700);
            let mut e = Engine::new_for_images_with_far_nvfp4_window(cfg, modes, near_default)?;
            e.attach_residency(ResidencyConfig { resident_bytes: 2048 * MIB, max_rows: 2048, mode: ResidencyMode::RouteDma,
                verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
            {
                let mut s = Session::new(&mut e)?;
                let r = s.attach_image(&mut e, Path::new(m.get("image").ok_or("--image required")?))?;
                println!("ATTACHED tokens={}", r.computed_len);
            }
            e.seal_far_now()?;
            let (moved, bytes, rel) = e.compact_kv()?;
            e.set_residency_budget(14944 * MIB)?;
            e.detach_residency()?;
            println!("PLAIN_PREP moved={moved} bytes={bytes} released={rel} near={near_default}");
            (e, 100_000)
        }
        _ => return Err(format!("unknown --mode {mode}")),
    };
    let n0 = eng.kv.n;
    let (free, total) = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
    println!("READY mode={mode} n0={n0} load_s={:.1} device_used_mib={} device_free_mib={}",
        t0.elapsed().as_secs_f64(), (total - free) as u64 >> 20, free as u64 >> 20);
    eng.use_graph = true;
    // --settle-ms S: idle S ms after READY (after a long-context fill) before any GPU work
    if let Some(v) = m.get("settle-ms") { std::thread::sleep(Duration::from_millis(v.parse().map_err(|_| "bad --settle-ms")?)); }
    if m.get("split-check").map(String::as_str) == Some("1") {
        split_check(&mut eng, &doc, row_off, m.get("split-steps").map_or(Ok(steps), |s| s.parse().map_err(|_| "bad --split-steps"))?)?;
        // with --rows also the timed sweep in the same process (one context fill for both)
        if !m.contains_key("rows") { return Ok(()); }
        std::thread::sleep(Duration::from_millis(m.get("gap-ms").map_or(Ok(30), |s| s.parse().map_err(|_| "bad --gap-ms"))?));
    }
    #[cfg(feature = "dspark")]
    let sampled = if m.get("sampled").map(String::as_str) == Some("1") {
        Some((inkling_rt::dspark_verify::DeviceVerifier::load()?, inkling_rt::copy_prop::OneHotQ::new(fwd::LOGIT_ROWS - 1)?))
    } else { None };
    #[cfg(feature = "dspark")]
    let mut sampled = sampled;
    #[cfg(not(feature = "dspark"))]
    if m.contains_key("sampled") { return Err("--sampled needs --features dspark".into()); }
    // task copy-chain-15: --gap-ms G idles G ms before each row count (long-context runs in short bursts)
    let gap: u64 = m.get("gap-ms").map_or(Ok(30), |s| s.parse().map_err(|_| "bad --gap-ms"))?;
    for round in 0..rounds {
        for &r in &rows {
            std::thread::sleep(Duration::from_millis(gap));
            for j in 0..steps + 3 {
                let off = row_off + 16 * j;
                let toks = &doc[off..off + r];
                let lr = r.min(fwd::LOGIT_ROWS);
                #[allow(unused_mut)]
                let mut acc_s = String::new();
                #[cfg(feature = "dspark")]
                if let Some((ver, q)) = sampled.as_mut() {
                    let (qp, ip) = q.write(&toks[1..])?;
                    let n0 = eng.kv.n;
                    eng.arm_decision_tail(ver.tail(n0, qp, ip, 1 + j as u64, &[])?);
                }
                let s = Instant::now();
                #[cfg(feature = "dspark")]
                let sampled_step = sampled.is_some();
                #[cfg(not(feature = "dspark"))]
                let sampled_step = false;
                let am = if sampled_step {
                    eng.forward_sampled_verify(toks, false, &mut NoEviction)?
                } else {
                    eng.forward(toks, lr, &mut None, &mut NoEviction)?
                };
                #[cfg(feature = "dspark")]
                if let Some((ver, _)) = sampled.as_ref() {
                    let d = ver.read_done()?;
                    if d.status != 0 { return Err(format!("device decision: {}", d.status_text())); }
                    acc_s = format!(",\"accepted\":{}", d.accepted);
                }
                let ms = s.elapsed().as_secs_f64() * 1e3;
                let mut h = 0xcbf29ce484222325u64;
                let lg = eng.logits_host(lr)?;
                for x in &lg { fnv(&mut h, &x.to_le_bytes()); }
                fnv(&mut h, &eng.final_hidden_host(r)?);
                eng.kv.truncate(n0).map_err(|e| e.to_string())?;
                if j >= 3 {
                    println!("STEP {{\"rows\":{r},\"round\":{round},\"j\":{},\"wall_ms\":{ms:.4},\"argmax\":{am:?},\"digest\":\"{h:016x}\"{acc_s}}}", j - 3);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
    Ok(())
}

/// Compare logits rows a[i] with b[i]: (bit-equal rows, max |diff|, worst rel l2, argmax equal rows, worst KL(a||b)).
fn compare(a: &[f32], b: &[f32], rows: usize) -> (usize, f32, f64, usize, f64) {
    let v = fwd::VOCAB;
    let (mut eq, mut mx, mut rl, mut am, mut kl) = (0usize, 0f32, 0f64, 0usize, 0f64);
    for r in 0..rows {
        let (x, y) = (&a[r * v..(r + 1) * v], &b[r * v..(r + 1) * v]);
        if x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()) { eq += 1; }
        let (mut num, mut den) = (0f64, 0f64);
        for (p, q) in x.iter().zip(y) { mx = mx.max((p - q).abs()); num += ((p - q) as f64).powi(2); den += (*p as f64).powi(2); }
        rl = rl.max((num / den.max(1e-30)).sqrt());
        let arg = |z: &[f32]| z.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |m, (i, &t)| if t > m.1 { (i, t) } else { m }).0;
        if arg(x) == arg(y) { am += 1; }
        let lse = |z: &[f32]| { let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64; m + z.iter().map(|&t| (t as f64 - m).exp()).sum::<f64>().ln() };
        let (la, lb) = (lse(x), lse(y));
        let k: f64 = x.iter().zip(y).map(|(&p, &q)| { let lp = p as f64 - la; lp.exp() * (lp - (q as f64 - lb)) }).sum();
        kl = kl.max(k);
    }
    (eq, mx, rl, am, kl)
}

/// Task copy-chain-15: per-row logits of a 16-row step against 8 + 8, and of an 8-row step against 4 + 4 (reference).
fn split_check(eng: &mut Engine, doc: &[u32], row_off: usize, steps: usize) -> Result<(), String> {
    let n0 = eng.kv.n;
    let step = |eng: &mut Engine, toks: &[u32]| -> Result<Vec<f32>, String> {
        eng.forward_sampled_verify(toks, false, &mut NoEviction)?;
        eng.logits_host(toks.len())
    };
    for j in 0..steps {
        let off = row_off + 16 * j;
        let t16 = &doc[off..off + 16];
        let mut out = Vec::new();
        for (whole, half) in [(16usize, 8usize), (8, 4)] {
            let a = step(eng, &t16[..whole])?;
            eng.kv.truncate(n0).map_err(|e| e.to_string())?;
            let mut b = step(eng, &t16[..half])?;
            b.extend(step(eng, &t16[half..whole])?);
            eng.kv.truncate(n0).map_err(|e| e.to_string())?;
            let (eq_lo, mx_lo, rl_lo, am_lo, kl_lo) = compare(&a[..half * fwd::VOCAB], &b[..half * fwd::VOCAB], half);
            let (eq_hi, mx_hi, rl_hi, am_hi, kl_hi) = compare(&a[half * fwd::VOCAB..], &b[half * fwd::VOCAB..], whole - half);
            out.push(format!("\"{whole}v{half}+{half}\":{{\"lo\":[{eq_lo},{mx_lo:.3e},{rl_lo:.3e},{am_lo},{kl_lo:.3e}],\"hi\":[{eq_hi},{mx_hi:.3e},{rl_hi:.3e},{am_hi},{kl_hi:.3e}]}}"));
        }
        println!("SPLIT {{\"j\":{j},\"n0\":{n0},{}}}", out.join(","));
    }
    println!("SPLIT_FIELDS [bit-equal rows, max |diff|, worst rel l2, argmax-equal rows, worst KL(whole || split)]");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("verify_rows: {e}");
        std::process::exit(1);
    }
}
