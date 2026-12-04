//! Long-context prefill on the production chat engine (task long-prefill-speed).
//!
//! Engine exactly as chat_server: Engine::new_with_elastic_far_nvfp4 at the full 1,048,576-token capacity, FP8 near
//! KV sealed to the FP8-K/NVFP4-V far format under pressure, adaptive t_max (2048, then 512 near the end), all-Fast
//! arithmetic, eager. The document is appended in chunks of `prepare_adaptive_chunk()` rows, as Session::append does.
//!
//!   --tokens FILE (u32) --n N --report-every W (default 32768) --arena MIB (default 30700) --profile on|off
//!   --prefill-noise SEED    +1 bf16 ulp on 10 % of the prefill rows' embedding elements (prefill-side yardstick)
//!   --fast-prefill on|off   the fast far-key prefill attention (default: the engine default)
//!   --policy fixed:N        test only: always-seal far window of N extents instead of the elastic default
//! Prints one WINDOW line per W tokens: wall, tok/s, per-category GPU seconds (CUDA events, --profile on), seal ms.
//!
//! Quality (prefill-side q10): after the prefill the document is snapshotted; for each --ids turn the snapshot is
//! restored, turn-<id>.u32 (--turns DIR) is forwarded and cont-<id>.u32 (--cont DIR) teacher-forced in 8-row forwards.
//!   --record DIR   write the logits of every teacher-forced row as DIR/ref-<id>.f32 (the reference)
//!   --ref DIR      score KL(ref || this run) per row into --out DIR/<arm>-<id>.tsv
//!   --floor-seed S with --record: afterwards score a decode one-ulp arm (noise on the continuation rows) against
//!                  the reference just written (the decode noise floor), and a no-change re-score (must be 0).
use inkling_rt::{
    arena::NoEviction,
    cuda,
    fwd::{self, Arith, DevTensor, Engine, Modes, Probe, SnapshotPolicy, DT},
    kv::Dtype,
};
use std::{collections::BTreeMap, fs, io::Write, path::{Path, PathBuf}, time::Instant};

fn io<T>(r: std::io::Result<T>) -> Result<T, String> { r.map_err(|e| e.to_string()) }
fn read_u32(p: &Path) -> Result<Vec<u32>, String> {
    let b = io(fs::read(p)).map_err(|e| format!("{}: {e}", p.display()))?;
    if b.len() % 4 != 0 { return Err(format!("{}: trailing bytes", p.display())); }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let m = row.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
    let z = row.iter().map(|&v| ((v as f64) - m).exp()).sum::<f64>().ln() + m;
    row.iter().map(|&v| v as f64 - z).collect()
}
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
/// +1 on the bf16 bits of `ppm` / 1e6 of the embedding elements (far_repair.rs's Noise contract).
struct Noise { position: u64, seed: u64, ppm: u64, changed: u64, error: Option<String> }
impl Probe for Noise {
    fn point(&mut self, name: &str, visit: Option<usize>, t: &DevTensor) {
        if name != "embed" || self.error.is_some() { return; }
        let r = (|| {
            if visit.is_some() || t.dt != DT::Bf16 || t.shape.len() != 2 || t.shape[1] != fwd::D { return Err("embed contract".to_string()); }
            let mut raw = vec![0u8; t.bytes()];
            cuda::memcpy_dtoh(&mut raw, t.ptr).map_err(|e| e.to_string())?;
            for (j, b) in raw.chunks_exact_mut(2).enumerate() {
                let old = u16::from_le_bytes([b[0], b[1]]);
                let hit = splitmix(self.seed ^ (self.position * fwd::D as u64 + j as u64)) % 1_000_000 < self.ppm;
                let new = old.wrapping_add(u16::from(hit));
                if old & 0x7f80 == 0x7f80 || new & 0x7f80 == 0x7f80 { return Err("nonfinite embedding".into()); }
                b.copy_from_slice(&new.to_le_bytes());
                self.changed += u64::from(hit);
            }
            cuda::memcpy_htod(t.ptr, &raw).map_err(|e| e.to_string())
        })();
        if let Err(e) = r { self.error = Some(e); }
    }
}
fn forward_maybe_noisy(eng: &mut Engine, ids: &[u32], rows: usize, noise: Option<(u64, u64)>) -> Result<u64, String> {
    match noise {
        None => { eng.forward(ids, rows, &mut None, &mut NoEviction)?; Ok(0) }
        Some((seed, position)) => {
            let mut nz = Noise { position, seed, ppm: 100_000, changed: 0, error: None };
            let r = eng.forward(ids, rows, &mut Some(&mut nz), &mut NoEviction);
            if let Some(e) = nz.error { return Err(e); }
            r?;
            Ok(nz.changed)
        }
    }
}

struct Opts(BTreeMap<String, String>);
impl Opts {
    fn parse() -> Result<Opts, String> {
        let mut m = BTreeMap::new();
        let mut a = std::env::args().skip(1);
        while let Some(k) = a.next() {
            let k = k.strip_prefix("--").ok_or(format!("bad option {k}"))?.to_string();
            m.insert(k, a.next().ok_or("missing value")?);
        }
        Ok(Opts(m))
    }
    fn get(&self, k: &str) -> Result<&str, String> { self.0.get(k).map(String::as_str).ok_or(format!("--{k} required")) }
    fn num(&self, k: &str, d: u64) -> Result<u64, String> { self.0.get(k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("bad --{k}"))) }
}

/// Score (or record) the teacher-forced continuations of every turn from the restored document state.
#[allow(clippy::too_many_arguments)]
fn turns(eng: &mut Engine, doc: &fwd::SnapshotOutcome, n_doc: u64, o: &Opts, arm: &str, record: Option<&Path>, refdir: Option<&Path>,
         out: &Path, decode_noise: Option<u64>) -> Result<(), String> {
    let turns_dir = PathBuf::from(o.get("turns")?);
    let cont_dir = PathBuf::from(o.get("cont")?);
    let (mut kl_all, mut n_all) = (0f64, 0usize);
    for id in o.get("ids")?.split(',') {
        let q = read_u32(&turns_dir.join(format!("turn-{id}.u32")))?;
        let cont = read_u32(&cont_dir.join(format!("cont-{id}.u32")))?;
        let rb = match refdir {
            Some(d) => {
                let b = io(fs::read(d.join(format!("ref-{id}.f32"))))?;
                if b.len() != cont.len() * fwd::VOCAB * 4 { return Err(format!("reference {id}: size")); }
                Some(b)
            }
            None => None,
        };
        let mut rec = match record { Some(d) => Some(io(fs::File::create(d.join(format!("ref-{id}.f32"))))?), None => None };
        eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
        if eng.kv.n != n_doc { return Err("restore frontier".into()); }
        let tq = Instant::now();
        let mut i0 = 0usize;
        while i0 < q.len() {
            let tm = eng.prepare_adaptive_chunk(q.len() - i0)?;
            let c = &q[i0..(i0 + tm).min(q.len())];
            eng.forward(c, 1, &mut None, &mut NoEviction)?;
            i0 += c.len();
        }
        let q_ms = tq.elapsed().as_secs_f64() * 1e3;
        let mut tsv = match rb { Some(_) => Some(io(fs::File::create(out.join(format!("{arm}-{id}.tsv"))))?), None => None };
        if let Some(t) = tsv.as_mut() { io(writeln!(t, "i\ttoken\tnll_ref\tnll_arm\tkl\tacc"))?; }
        let mut rows_logits = eng.logits_host(1)?;
        let mut i = 0usize;
        let (mut kl_sum, mut changed) = (0f64, 0u64);
        loop {
            let rows = rows_logits.len() / fwd::VOCAB;
            for r in 0..rows {
                let row = &rows_logits[r * fwd::VOCAB..(r + 1) * fwd::VOCAB];
                if let Some(f) = rec.as_mut() {
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    io(f.write_all(&bytes))?;
                }
                if let (Some(rb), Some(t)) = (rb.as_ref(), tsv.as_mut()) {
                    let lp = log_softmax(row);
                    let k = i + r;
                    let off = k * fwd::VOCAB * 4;
                    let rf_raw: Vec<f32> = rb[off..off + fwd::VOCAB * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let rf = log_softmax(&rf_raw);
                    let tok = cont[k] as usize;
                    let (mut kl, mut acc) = (0f64, 0f64);
                    for (&a, &b) in rf.iter().zip(&lp) { let pa = a.exp(); kl += pa * (a - b); acc += pa.min(b.exp()); }
                    io(writeln!(t, "{k}\t{tok}\t{:.7}\t{:.7}\t{kl:.8e}\t{acc:.6}", -rf[tok], -lp[tok]))?;
                    kl_sum += kl;
                }
            }
            i += rows;
            if i >= cont.len() { break; }
            let end = (i - 1 + 8).min(cont.len() - 1);
            let chunk = cont[i - 1..end].to_vec();
            let pos = eng.kv.n;
            changed += forward_maybe_noisy(eng, &chunk, chunk.len(), decode_noise.map(|s| (s, pos)))?;
            rows_logits = eng.logits_host(chunk.len())?;
        }
        if rb.is_some() {
            kl_all += kl_sum;
            n_all += cont.len();
            println!("SCORE arm={arm} id={id} q_tokens={} question_ms={q_ms:.1} tokens={} mean_kl={:.6} noise_changed={changed}",
                q.len(), cont.len(), kl_sum / cont.len() as f64);
        } else {
            println!("RECORD id={id} q_tokens={} question_ms={q_ms:.1} tokens={}", q.len(), cont.len());
        }
    }
    if n_all > 0 { println!("SCORE_ALL arm={arm} tokens={n_all} mean_kl={:.6}", kl_all / n_all as f64); }
    Ok(())
}

fn run() -> Result<(), String> {
    let o = Opts::parse()?;
    let out = PathBuf::from(o.get("out")?);
    io(fs::create_dir_all(&out))?;
    let arm = o.0.get("arm").cloned().unwrap_or_else(|| "arm".into());
    let doc = read_u32(Path::new(o.get("tokens")?))?;
    let n = (o.num("n", doc.len() as u64)? as usize).min(doc.len());
    let every = o.num("report-every", 32768)? as usize;
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source main env.sh")?);
    let t0 = Instant::now();
    let mut arena = o.num("arena", 30700)?;
    let mut eng = loop {
        let cfg = fwd::full_config(snapshot.clone(), Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, o.num("t-max", 2048)? as u32, (0..24).collect(), arena);
        let made = match o.0.get("policy").map(String::as_str) {
            None | Some("elastic") => Engine::new_with_elastic_far_nvfp4(cfg),
            // test only: always-seal window of N extents (fp8k far format by default)
            Some(p) => Engine::new_with_far_nvfp4_window(cfg, p.strip_prefix("fixed:").ok_or("--policy elastic|fixed:N")?.parse().map_err(|_| "bad --policy")?),
        };
        match made {
            Ok(e) => break e,
            Err(e) if e.contains("free on the device") => {
                let free: u64 = e.rsplit(": ").next().and_then(|t| t.split_whitespace().next()).and_then(|n| n.parse().ok()).ok_or(e.clone())?;
                let fit = free.saturating_sub(256 + 8);
                if fit >= arena || fit < 20000 { return Err(e); }
                eprintln!("long_prefill: arena {arena} MiB does not fit ({free} MiB free); using {fit} MiB");
                arena = fit;
            }
            Err(e) => return Err(e),
        }
    };
    eng.modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast,
        global_attention: Arith::Fast, local_attention: Arith::Fast, small_ops: Arith::Fast };
    if let Some(v) = o.0.get("fast-prefill") {
        let on = match v.as_str() { "on" => true, "off" => false, _ => return Err("--fast-prefill on|off".into()) };
        eng.set_fast_prefill(on)?;
    }
    println!("READY arm={arm} n={n} arena={arena} fast_prefill={} init_ms={:.0}", eng.fast_prefill_on(), t0.elapsed().as_secs_f64() * 1e3);
    let profile = o.0.get("profile").map(String::as_str) == Some("on");
    if profile { *eng.timer.borrow_mut() = Some(fwd::Timer::new(8192)?); }
    let pnoise: Option<u64> = o.0.get("prefill-noise").map(|v| v.parse().map_err(|_| "bad --prefill-noise")).transpose()?;
    let mut win: Vec<(&'static str, f64)> = Vec::new();
    let mut tot: Vec<(&'static str, f64)> = Vec::new();
    let t0 = Instant::now();
    let (mut last_done, mut last_s, mut last_seal) = (0usize, 0f64, 0f64);
    let (mut done, mut noise_changed, mut chunks) = (0usize, 0u64, 0u64);
    while done < n {
        let tm = eng.prepare_adaptive_chunk(n - done)?;
        let c = &doc[done..(done + tm).min(n)];
        noise_changed += forward_maybe_noisy(&mut eng, c, 1, pnoise.map(|s| (s, done as u64)))?;
        chunks += 1;
        if profile {
            for (k, ms) in eng.timer.borrow_mut().as_mut().unwrap().take() {
                match win.iter_mut().find(|x| x.0 == k) { Some(x) => x.1 += ms, None => win.push((k, ms)) }
            }
        }
        let prev = done;
        done += c.len();
        if done / every != prev / every || done == n {
            eng.rt.ctx.synchronize().map_err(|e| e.to_string())?;
            let s = t0.elapsed().as_secs_f64();
            let fs_ = eng.far_kv_stats();
            let seal = fs_.as_ref().map_or(0.0, |f| f.seal_wall_ms);
            let cats: Vec<String> = win.iter().map(|(k, ms)| format!("{}={:.3}", k.split(' ').next().unwrap_or(k), ms / 1e3)).collect();
            println!("WINDOW from={last_done} to={done} wall_s={:.3} tok_s={:.1} cum_s={s:.3} cum_tok_s={:.1} t_max={} seal_s={:.3} far_rows={} near_rows={} gpu_s={:.3} {}",
                s - last_s, (done - last_done) as f64 / (s - last_s), done as f64 / s, eng.current_t_max(), (seal - last_seal) / 1e3,
                eng.kv.far_rows(), eng.kv.near_rows(), win.iter().map(|x| x.1).sum::<f64>() / 1e3, cats.join(" "));
            for (k, ms) in &win { match tot.iter_mut().find(|x| x.0 == *k) { Some(x) => x.1 += ms, None => tot.push((k, *ms)) } }
            win.clear();
            last_done = done; last_s = s; last_seal = seal;
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    eng.timer.borrow_mut().take();
    for (k, ms) in &tot { println!("PROFILE category=\"{k}\" seconds={:.3} share={:.4}", ms / 1e3, ms / 1e3 / wall); }
    println!("PREFILL_DONE tokens={n} wall_s={wall:.3} tok_s={:.1} chunks={chunks} prefill_noise={pnoise:?} noise_changed={noise_changed} far_kv={:?} fast_prefill_stats={}",
        n as f64 / wall, eng.far_kv_stats(), eng.fast_prefill_stats());
    if let Ok((free, total)) = eng.rt.ctx.mem_info() { println!("MEM device_free_mib={} total_mib={}", free / (1 << 20), total / (1 << 20)); }
    // ---- quality
    let record = o.0.get("record").map(PathBuf::from);
    let refdir = o.0.get("ref").map(PathBuf::from);
    if record.is_none() && refdir.is_none() { return Ok(()); }
    let doc_snap = eng.snapshot_state(SnapshotPolicy::PreferGpu)?;
    let n_doc = eng.kv.n;
    if let Some(r) = record.as_deref() {
        io(fs::create_dir_all(r))?;
        turns(&mut eng, &doc_snap, n_doc, &o, &arm, Some(r), None, &out, None)?;
        // a no-change re-score must give exactly 0, then the decode one-ulp floor
        turns(&mut eng, &doc_snap, n_doc, &o, &format!("{arm}-self"), None, Some(r), &out, None)?;
        if let Some(seed) = o.0.get("floor-seed") {
            let seed: u64 = seed.parse().map_err(|_| "bad --floor-seed")?;
            turns(&mut eng, &doc_snap, n_doc, &o, &format!("ulp{seed}"), None, Some(r), &out, Some(seed))?;
        }
    }
    if let Some(r) = refdir.as_deref() {
        turns(&mut eng, &doc_snap, n_doc, &o, &arm, None, Some(r), &out, None)?;
    }
    println!("DONE");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("long_prefill: {e}");
        std::process::exit(1);
    }
}
