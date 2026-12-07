//! Task exact-kv-mode (opus-prof): GPU self-test of the exact-precision KV mode (test.sh gate; feature far-repair).
//! On the ~950k FP8 session image, one process:
//!   1. reference: all-FP8 KV (near 256, nothing sealed), experts through the RouteDma cache, eager: the question
//!      turn + 8 greedy steps -> argmax tokens and an FNV digest of every step's logits;
//!   2. exact mode (enable_exact_kv + settle_exact_kv: static cold alias): the same, eager and with CUDA graphs ->
//!      must be bit-identical to 1 (aliasing moves bytes only);
//!   2b. the adaptive alias set (task exact-kv-adaptive-alias), swapping at every forward: bit-identical to 1 as well;
//!   3. growth: append --grow rows (default 70,000 > 16 extents of headroom) -> at least one more make-room event,
//!      still nothing sealed, and a decode step after it.
//!   exact_kv_selftest --image DIR --turn F.u32 --doc F.u32 [--grow 70000] [--arena 29900]
//!   exact_kv_selftest --elastic N --doc F.u32 [--arena 21000]: the chat path. An elastic far engine (as chat_server) with
//!      INKLING_EXACT_KV=1 grows from empty by N document rows; the small arena puts the first pressure early. Checks
//!      that the residency manager is attached on the fly, experts get aliased, nothing is sealed, decode still runs.
use inkling_rt::arena::{NoEviction, MIB};
use inkling_rt::fwd::{self, Arith, Engine, Modes};
use inkling_rt::kv::Dtype;
use inkling_rt::residency::{ResidencyConfig, ResidencyMode};
use inkling_rt::session::Session;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn read_u32(p: &Path) -> Result<Vec<u32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn fnv(b: &[f32]) -> u64 {
    b.iter().flat_map(|x| x.to_le_bytes()).fold(0xcbf29ce484222325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}
/// question + 8 greedy steps from the restored document state: (argmax per step, logits digest per step)
fn run_turn(eng: &mut Engine, turn: &[u32]) -> Result<(Vec<u32>, Vec<u64>), String> {
    let (mut toks, mut digs) = (Vec::new(), Vec::new());
    let mut next = 0u32;
    for c in turn.chunks(512) { next = eng.forward(c, 1, &mut None, &mut NoEviction)?[0]; }
    toks.push(next); digs.push(fnv(&eng.logits_host(1)?));
    for _ in 0..8 {
        next = eng.forward(&[next], 1, &mut None, &mut NoEviction)?[0];
        toks.push(next); digs.push(fnv(&eng.logits_host(1)?));
    }
    // verify-shaped steps (2..8 rows, task spec-full-context-alias): the multi-row routing path, every row's logits
    for rows in [2usize, 4, 8] {
        let blk: Vec<u32> = (0..rows).map(|i| toks[(toks.len() - 1 + i) % toks.len()]).collect();
        let out = eng.forward(&blk, rows, &mut None, &mut NoEviction)?;
        toks.extend(&out); digs.push(fnv(&eng.logits_host(rows)?));
    }
    Ok((toks, digs))
}
fn run() -> Result<(), String> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut m = HashMap::new();
    for p in v.chunks(2) { m.insert(p[0].trim_start_matches("--").to_string(), p.get(1).cloned().unwrap_or_default()); }
    let get = |k: &str| m.get(k).cloned().ok_or(format!("--{k} required"));
    let num = |k: &str, d: u64| -> Result<u64, String> { m.get(k).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad --{k}"))) };
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source env.sh")?);
    #[cfg(feature = "placement-bench")]
    if m.contains_key("routing-history") {
        return check_routing_history(snapshot, Path::new(&get("image")?), Path::new(&get("doc")?), num("arena", 27000)?);
    }
    if m.contains_key("auto") { return run_auto(&m, snapshot); }
    if let Some(n) = m.get("auto-elastic") {
        let n: usize = n.parse().map_err(|_| "bad --auto-elastic")?;
        return run_auto_elastic(&m, snapshot, n);
    }
    if let Some(n) = m.get("elastic") {
        let n: usize = n.parse().map_err(|_| "bad --elastic")?;
        std::env::set_var("INKLING_EXACT_KV", "1");
        let cfg = fwd::full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, 2048, (0..24).collect(), num("arena", 21000)?);
        let mut eng = Engine::new_with_elastic_far_nvfp4(cfg)?;
        // the far engines need the fast global attention (chat_server sets the same modes)
        eng.modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast, global_attention: Arith::Fast,
            local_attention: Arith::Fast, small_ops: Arith::Fast };
        if eng.exact_kv_state().is_none() { return Err("INKLING_EXACT_KV=1 did not enable exact KV".into()); }
        // task spec-full-context-alias: the adaptive set is exact mode's default
        if std::env::var("INKLING_EXACT_KV_ADAPT").is_err() && eng.exact_kv_adapt_stats().is_none() {
            return Err("exact mode did not default to the adaptive set".into());
        }
        let docs = read_u32(Path::new(&get("doc")?))?;
        let mut s = Session::new(&mut eng)?;
        let t0 = std::time::Instant::now();
        for c in docs[..n].chunks(16384) { s.append(&mut eng, c)?; }
        let (out, _) = s.generate(&mut eng, 4, inkling_rt::session::Sampling::Greedy, &[])?;
        let (cold, ev, ms) = eng.exact_kv_state().unwrap();
        let far = eng.kv.far_rows();
        println!("ELASTIC n={} s={:.1} cold_experts={cold} events={ev} make_room_ms={ms:.0} far_rows={far} residency={} out={out:?}",
            eng.kv.n, t0.elapsed().as_secs_f64(), eng.residency_stats().is_some());
        if ev == 0 || cold == 0 || far != 0 { return Err(format!("elastic exact path: events={ev} cold={cold} far_rows={far}")); }
        println!("exact_kv_selftest (elastic): PASS");
        return Ok(());
    }
    let modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast, global_attention: Arith::Fast,
        local_attention: Arith::Fast, small_ops: Arith::Fast };
    let cfg = fwd::full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, 2048, (0..24).collect(), num("arena", 29900)?);
    let mut eng = Engine::new_for_images_with_far_nvfp4_window(cfg, modes, 256)?;
    eng.attach_residency(ResidencyConfig { resident_bytes: 2048 * MIB, max_rows: 2048, mode: ResidencyMode::RouteDma,
        verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
    { let mut s = Session::new(&mut eng)?; s.attach_image(&mut eng, Path::new(&get("image")?))?; }
    let n0 = eng.kv.n;
    let doc = eng.snapshot_state(fwd::SnapshotPolicy::PreferGpu)?;
    let turn = read_u32(Path::new(&get("turn")?))?;
    eng.use_graph = false;
    let (rt, rd) = run_turn(&mut eng, &turn)?;
    println!("REF (all-FP8, RouteDma, eager) n0={n0} tokens={rt:?}");
    eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
    // the static set first (since spec-full-context-alias the adaptive set is the default; this switch keeps the static one)
    std::env::set_var("INKLING_EXACT_KV_ADAPT", "0");
    eng.enable_exact_kv()?;
    std::env::remove_var("INKLING_EXACT_KV_ADAPT");
    if eng.exact_kv_adapt_stats().is_some() { return Err("INKLING_EXACT_KV_ADAPT=0 did not keep the static set".into()); }
    let t0 = std::time::Instant::now();
    eng.settle_exact_kv()?;
    let (cold, ev, _) = eng.exact_kv_state().unwrap();
    println!("SETTLED cold_experts={cold} events={ev} ms={:.0}", t0.elapsed().as_secs_f64() * 1e3);
    let mut fail = 0;
    if cold == 0 { println!("FAIL: nothing aliased at ~950k (all-FP8 KV cannot fit next to every expert)"); fail += 1; }
    for graph in [false, true] {
        eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
        eng.use_graph = graph;
        let (t, d) = run_turn(&mut eng, &turn)?;
        let ok = t == rt && d == rd;
        println!("EXACT graph={graph} tokens={t:?} {}", if ok { "bit-identical to the reference" } else { "DIFFERENT" });
        if !ok { fail += 1; }
    }
    // task exact-kv-adaptive-alias: the adaptive set, swapping at every forward with no hysteresis (the most churn a
    // policy can cause), must stay bit-identical to the reference, eager and with graphs
    eng.exact_kv_enable_adapt(1, 0.75, 0.0, 0.0, 32)?;
    for graph in [false, true] {
        eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
        eng.use_graph = graph;
        let (t, d) = run_turn(&mut eng, &turn)?;
        let st = eng.exact_kv_adapt_stats().unwrap();
        let ok = t == rt && d == rd;
        println!("ADAPT graph={graph} swaps={} checks={} tokens={t:?} {}", st.swaps, st.checks, if ok { "bit-identical to the reference" } else { "DIFFERENT" });
        if !ok { fail += 1; }
        if st.swaps == 0 { println!("FAIL: the adaptive set never swapped"); fail += 1; }
    }
    eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
    eng.use_graph = false;
    let grow = num("grow", 70_000)? as usize;
    let docs = read_u32(Path::new(&get("doc")?))?;
    let t0 = std::time::Instant::now();
    let mut next = 0;
    for c in docs[..grow].chunks(2048) { next = eng.forward(c, 1, &mut None, &mut NoEviction)?[0]; }
    eng.use_graph = true;
    let next2 = eng.forward(&[next], 1, &mut None, &mut NoEviction)?[0];
    let (cold2, ev2, ms2) = eng.exact_kv_state().unwrap();
    let far = eng.kv.far_rows();
    println!("GROW rows={grow} n={} s={:.1} cold_experts={cold2} events={ev2} make_room_ms={ms2:.0} far_rows={far} next={next2}",
        eng.kv.n, t0.elapsed().as_secs_f64());
    if ev2 < 2 || cold2 <= cold { println!("FAIL: growth past the headroom did not alias more experts"); fail += 1; }
    let st = eng.exact_kv_adapt_stats().unwrap();
    println!("ADAPT_STATS {st:?}");
    if st.cheap_events == 0 { println!("FAIL: growth did not take the cheap make-room path"); fail += 1; }
    if far != 0 { println!("FAIL: exact mode sealed {far} rows"); fail += 1; }
    if let Ok((free, _)) = eng.rt.ctx.mem_info() { println!("DEVICE_FREE_MIB {}", free >> 20); }
    if fail > 0 { return Err(format!("{fail} check(s) failed")); }
    println!("exact_kv_selftest: PASS");
    Ok(())
}
fn fast_modes() -> Modes {
    Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast, global_attention: Arith::Fast,
        local_attention: Arith::Fast, small_ops: Arith::Fast }
}
/// Pool leases evicted or relocated by a KV allocation would drop the alias placement: must never happen.
fn no_lease_moves(eng: &Engine, what: &str) -> Result<(), String> {
    if let Some(s) = eng.residency_stats() {
        if s.total.evicted_slots != 0 || s.total.relocated_slots != 0 {
            return Err(format!("{what}: a KV allocation moved expert leases ({:?})", s.total));
        }
    }
    Ok(())
}

/// Task spec-full-context-alias, the automatic alias of the default far format (FP8 K + NVFP4 V, near window 2), on the
/// ~950k image mounted as dspark_loop --plain-prep 1 (sealed, every expert resident, no residency manager):
///   1. reference: the question turn + 8 greedy steps with every expert resident; the alias must not engage;
///   2. alias engaged by hand (room for E more extents), adaptive set swapping at every forward with no hysteresis:
///      bit-identical to 1, eager and with CUDA graphs; no lease ever moved by a KV allocation;
///   3. release (every expert back, manager detached);
///   4. growth from the document state with the alias armed: it engages by itself at some n_on;
///   5. growth with it off (INKLING_AUTO_ALIAS=0 semantics): the default fails at the same forward (n_off == n_on), with
///      the same far rows sealed before it: it engaged exactly when the default could not continue, never before.
///   exact_kv_selftest --auto 1 --image DIR --turn F.u32 --doc F.u32 [--arena 29900] [--grow-max 120000]
fn run_auto(m: &HashMap<String, String>, snapshot: PathBuf) -> Result<(), String> {
    let get = |k: &str| m.get(k).cloned().ok_or(format!("--{k} required"));
    let num = |k: &str, d: u64| -> Result<u64, String> { m.get(k).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad --{k}"))) };
    if std::env::var("INKLING_EXACT_KV").is_ok() { return Err("unset INKLING_EXACT_KV for --auto".into()); }
    let cfg = fwd::full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, 2048, (0..24).collect(), num("arena", 29900)?);
    let mut eng = Engine::new_for_images_with_far_nvfp4_window(cfg, fast_modes(), 2)?;
    eng.attach_residency(ResidencyConfig { resident_bytes: 6144 * MIB, max_rows: 2048, mode: ResidencyMode::RouteDma,
        verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
    { let mut s = Session::new(&mut eng)?; s.attach_image(&mut eng, Path::new(&get("image")?))?; }
    // as dspark_loop --plain-prep 1: seal the far tail, compact, shrink the cache, detach (every expert resident)
    #[cfg(feature = "far-repair")]
    eng.seal_far_now()?;
    #[cfg(not(feature = "far-repair"))]
    return Err("--auto needs the far-repair feature (seal_far_now), as test.sh builds it".into());
    #[allow(unreachable_code)]
    eng.compact_kv()?;
    eng.set_residency_budget(14944 * MIB)?;
    eng.detach_residency()?;
    if !eng.auto_alias_on() { return Err("the automatic alias is not armed by default".into()); }
    let n0 = eng.kv.n;
    let doc = eng.snapshot_state(fwd::SnapshotPolicy::PreferGpu)?;
    let turn = read_u32(Path::new(&get("turn")?))?;
    let mut fail = 0;
    eng.use_graph = false;
    let (rt, rd) = run_turn(&mut eng, &turn)?;
    println!("AUTO_REF (default far format, every expert resident, eager) n0={n0} far_rows={} tokens={rt:?}", eng.kv.far_rows());
    if eng.auto_alias_state().is_some() { println!("FAIL: the alias engaged although everything fits"); fail += 1; }
    // 2. engage by hand, with room for at least 32 more extents (2 GiB: a few hundred experts aliased, so the forced swaps
    //    churn), more if 32 still fit; engaged afresh (static start set, zero scores) for each of eager and graph, so both
    //    phases swap
    let ext0 = num("engage-extents", 32)?;
    for graph in [false, true] {
        eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
        if eng.auto_alias_state().is_some() && !eng.auto_alias_release()? { return Err("release at the document state failed".into()); }
        let mut ext = ext0;
        loop {
            match eng.auto_alias_engage_for_test(ext) {
                Ok(()) => break,
                Err(e) if e.contains("still fit") && ext < 4096 => ext *= 2,
                Err(e) => return Err(e),
            }
        }
        let st = eng.auto_alias_state().ok_or("engage did not engage")?;
        println!("AUTO_ENGAGED extents={ext} {st:?}");
        if st.aliased == 0 { println!("FAIL: nothing aliased"); fail += 1; }
        eng.exact_kv_enable_adapt(1, 0.75, 0.0, 0.0, 32)?;
        eng.use_graph = graph;
        let (t, d) = run_turn(&mut eng, &turn)?;
        let st = eng.auto_alias_state().unwrap();
        let ok = t == rt && d == rd;
        println!("AUTO_ADAPT graph={graph} aliased={} swaps={} checks={} tokens={t:?} {}", st.aliased, st.adapt.swaps, st.adapt.checks,
            if ok { "bit-identical to the all-resident reference" } else { "DIFFERENT" });
        if !ok { fail += 1; }
        if st.adapt.swaps == 0 { println!("FAIL: the adaptive set never swapped"); fail += 1; }
        no_lease_moves(&eng, "forced swaps")?;
    }
    // 3. release
    eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
    eng.use_graph = false;
    if !eng.auto_alias_release()? { println!("FAIL: release at the document state did not give the experts back"); fail += 1; }
    if eng.auto_alias_state().is_some() || eng.residency_stats().is_some() { println!("FAIL: release left the alias attached"); fail += 1; }
    let (t, d) = run_turn(&mut eng, &turn)?;
    if !(t == rt && d == rd) { println!("FAIL: after release the turn differs from the reference"); fail += 1; }
    // 4. / 5. growth with the alias armed, then off
    let docs = read_u32(Path::new(&get("doc")?))?;
    let grow = (num("grow-max", 120_000)? as usize).min(docs.len());
    let mut far_before = Vec::new();
    let mut engaged: Option<(usize, u64)> = None;
    eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    for (i, c) in docs[..grow].chunks(512).enumerate() {
        far_before.push((eng.kv.n, eng.kv.far_rows()));
        eng.forward(c, 1, &mut None, &mut NoEviction)?;
        if eng.auto_alias_state().is_some() { engaged = Some((i, far_before[i].0)); break; }
    }
    let Some((i_on, n_on)) = engaged else { return Err(format!("the alias never engaged within {grow} rows; raise --grow-max")); };
    // a few more chunks and a graph decode step on the aliased engine
    for c in docs[(i_on + 1) * 512..(i_on + 9) * 512].chunks(512) { eng.forward(c, 1, &mut None, &mut NoEviction)?; }
    eng.use_graph = true;
    let next = eng.forward(&[1], 1, &mut None, &mut NoEviction)?[0];
    eng.use_graph = false;
    let st = eng.auto_alias_state().unwrap();
    println!("AUTO_GROW engaged in chunk {i_on} at n={n_on} (far_rows {}), then n={} aliased={} events={} engage_ms={:.0} next={next} s={:.1}",
        far_before[i_on].1, eng.kv.n, st.aliased, st.events, st.engage_ms, t0.elapsed().as_secs_f64());
    no_lease_moves(&eng, "growth")?;
    if let Ok((free, _)) = eng.rt.ctx.mem_info() { println!("DEVICE_FREE_MIB {}", free >> 20); }
    eng.kv.restore(&doc.snapshot).map_err(|e| e.to_string())?;
    if !eng.auto_alias_release()? { return Err("release after growth failed".into()); }
    eng.set_auto_alias(false);
    let mut off: Option<(usize, u64, u64, String)> = None;
    for (i, c) in docs[..grow].chunks(512).enumerate() {
        let (n, far) = (eng.kv.n, eng.kv.far_rows());
        if let Err(e) = eng.forward(c, 1, &mut None, &mut NoEviction) { off = Some((i, n, far, e)); break; }
    }
    match off {
        None => { println!("FAIL: without the alias the default did not fail within {grow} rows"); fail += 1; }
        Some((i, n, far, e)) => {
            let same = i == i_on && n == n_on && far == far_before[i_on].1;
            println!("AUTO_OFF the default fails in chunk {i} at n={n} (far_rows {far}): {e}");
            println!("AUTO_POINT {}", if same { "the alias engaged exactly at the default's failing forward, same far rows" } else { "DIFFERENT engagement point" });
            if !same { fail += 1; }
        }
    }
    if fail > 0 { return Err(format!("{fail} check(s) failed")); }
    println!("exact_kv_selftest (auto): PASS");
    Ok(())
}

/// Task spec-full-context-alias, the chat path: an elastic far engine (as chat_server) with the automatic alias armed
/// grows from empty by N document rows; the small arena brings pressure early. Checks: the elastic seal comes first (far
/// rows > 0 when it engages), it engages exactly where the default without it fails, decode runs aliased, and a new
/// session gives every expert back.  exact_kv_selftest --auto-elastic N --doc F.u32 [--arena 19800]
fn run_auto_elastic(m: &HashMap<String, String>, snapshot: PathBuf, n: usize) -> Result<(), String> {
    let num = |k: &str, d: u64| -> Result<u64, String> { m.get(k).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad --{k}"))) };
    if std::env::var("INKLING_EXACT_KV").is_ok() { return Err("unset INKLING_EXACT_KV for --auto-elastic".into()); }
    let cfg = fwd::full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, 2048, (0..24).collect(), num("arena", 19800)?);
    let mut eng = Engine::new_with_elastic_far_nvfp4(cfg)?;
    eng.modes = fast_modes();
    let docs = read_u32(Path::new(&m.get("doc").cloned().ok_or("--doc required")?))?;
    let chunk = 16384;
    let mut fail = 0;
    let mut s = Session::new(&mut eng)?;
    let mut on: Option<(usize, u64, u64)> = None;
    let t0 = std::time::Instant::now();
    for (i, c) in docs[..n].chunks(chunk).enumerate() {
        let (n0, far) = (eng.kv.n, eng.kv.far_rows());
        s.append(&mut eng, c)?;
        if eng.auto_alias_state().is_some() { on = Some((i, n0, far)); break; }
    }
    let Some((i_on, n_on, far_on)) = on else { return Err(format!("the alias never engaged within {n} rows")); };
    let (out, _) = s.generate(&mut eng, 4, inkling_rt::session::Sampling::Greedy, &[])?;
    let st = eng.auto_alias_state().unwrap();
    println!("AUTO_ELASTIC engaged in chunk {i_on} at n={n_on} far_rows_before={far_on} far_rows_now={} aliased={} events={} engage_ms={:.0} out={out:?} s={:.1}",
        eng.kv.far_rows(), st.aliased, st.events, st.engage_ms, t0.elapsed().as_secs_f64());
    if far_on == 0 { println!("FAIL: the elastic seal did not run before the alias engaged"); fail += 1; }
    no_lease_moves(&eng, "elastic growth")?;
    drop(s);
    let mut s = Session::new(&mut eng)?;
    if eng.auto_alias_state().is_some() || eng.residency_stats().is_some() { println!("FAIL: a new session did not give the experts back"); fail += 1; }
    eng.set_auto_alias(false);
    let mut off = None;
    for (i, c) in docs[..n].chunks(chunk).enumerate() {
        let (n0, far) = (eng.kv.n, eng.kv.far_rows());
        if let Err(e) = s.append(&mut eng, c) { off = Some((i, n0, far, e)); break; }
    }
    match off {
        None => { println!("FAIL: without the alias the elastic default did not fail within {n} rows"); fail += 1; }
        Some((i, n0, far, e)) => {
            let same = i == i_on && n0 == n_on && far == far_on;
            println!("AUTO_ELASTIC_OFF the default fails in chunk {i} at n={n0} (far_rows {far}): {e}");
            println!("AUTO_ELASTIC_POINT {}", if same { "same forward, same far rows" } else { "DIFFERENT engagement point" });
            if !same { fail += 1; }
        }
    }
    if fail > 0 { return Err(format!("{fail} check(s) failed")); }
    println!("exact_kv_selftest (auto elastic): PASS");
    Ok(())
}
/// Exercises the production policy on two attachments of the same real FP8 image, separated by New Chat.
#[cfg(feature = "placement-bench")]
fn check_routing_history(snapshot: PathBuf, image: &Path, doc: &Path, arena_mib: u64) -> Result<(), String> {
    let cfg = fwd::full_config(snapshot, Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, 512, (0..24).collect(), arena_mib);
    let mut eng = Engine::new_for_serving(cfg, fast_modes(), false, true, fwd::ServingHead::Fp8, false)?;
    if eng.rt.proj_fmt != [0; 7] { return Err("routing-history check requires BF16 projections".into()); }
    let docs = read_u32(doc)?;
    let prefix = docs.get(..4096).ok_or("routing-history requires 4096 document tokens")?;
    let mut session = Session::new(&mut eng)?;
    let virgin = eng.bench_placement()?;
    for chunk in prefix.chunks(512) { session.append(&mut eng, chunk)?; }
    let short = eng.bench_placement()?;
    println!("ROUTING_4K {}", short.receipt());
    if !short.routing_history_is_empty() || eng.residency_stats().is_some() {
        return Err("fully resident 4k prefill accumulated adaptive routing history".into());
    }
    eng.begin_placement_prompt()?;
    eng.begin_placement_reply()?;
    drop(session);
    for attempt in 0..2 {
        let mut session = Session::new(&mut eng)?;
        // The client may request generation on its restored base before appending another question.
        eng.begin_placement_reply()?;
        let reset = eng.bench_placement()?;
        println!("ROUTING_RESET pass={attempt} {}", reset.receipt());
        if !reset.routing_history_is_empty() || !reset.same_eviction_order(&virgin)
            || eng.exact_kv_state() != Some((0, 0, 0.0)) || eng.residency_stats().is_some() {
            return Err("new chat retained detached placement, eviction order or adaptive history".into());
        }
        eng.attach_residency(ResidencyConfig { resident_bytes: 2048 * MIB, max_rows: 512, mode: ResidencyMode::RouteDma,
            verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
        session.attach_image(&mut eng, image)?;
        eng.settle_serving_image()?;
        let mounted = eng.bench_placement()?;
        println!("ROUTING_MOUNT pass={attempt} {}", mounted.receipt());
        if !mounted.same_eviction_order(&virgin) || !mounted.routing_history_is_empty() ||
            eng.exact_kv_state().map_or(0, |state| state.0) == 0 {
            return Err("image did not engage a cold starting placement with clean history".into());
        }
        // 8 rows exercise every loop visit. Consume the counts and require an actual residency exchange.
        eng.begin_placement_prompt()?;
        let mut swapped = false;
        for tokens in prefix[..256].chunks(8) {
            session.append(&mut eng, tokens)?;
            let pending = eng.bench_placement()?;
            if pending.pending_hits() == 0 { return Err("active alias recorded no routed tokens".into()); }
            println!("ROUTING_ACTIVE pass={attempt} {}", pending.receipt());
            if eng.exact_kv_adapt_check(true)? > 0 {
                let warmed = eng.bench_placement()?;
                println!("ROUTING_WARM pass={attempt} {}", warmed.receipt());
                if warmed.same_eviction_order(&virgin) || warmed.routing_history_is_empty() {
                    return Err("swaps failed to change the adaptive eviction order".into());
                }
                swapped = true;
                break;
            }
        }
        if !swapped { return Err("active history check failed to exercise a real expert swap".into()); }
        eng.begin_placement_reply()?;
    }
    println!("exact_kv_selftest (routing history): PASS");
    Ok(())
}
fn main() { if let Err(e) = run() { eprintln!("exact_kv_selftest: {e}"); std::process::exit(1); } }
