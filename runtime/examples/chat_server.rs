//! Interactive single-session server for the desktop chat window (task chat-window).
//!
//! One resident Session at the full 1,048,576-token capacity. Global and local KV stay FP8, the target
//! output layer uses FP8 weights, and the engine moves cold experts to the host as the session grows. The client
//! tokenizes and renders the chat template; this process only extends the session by token IDs and streams
//! generated IDs back, so a turn computes just the new suffix. Line protocol on stdin / stdout (one line each):
//!
//!   in:  append ID ID ...            forward-extend the session log (the model runs on the next gen or append)
//!        append_turn ID...           first slice of a user question (advertised by INFO append_turn=1)
//!        gen MAX SEED TEMP STOP ...  sample up to MAX tokens; stops at any STOP id
//!        stop                        (during gen) end the current generation after the next token / round
//!        base                        remember the current session state as the "new chat" state
//!        reset                       restore the remembered state (no recompute)
//!        drafter NAME [WIDTH]        (task chat-accept-tracker) speculative drafter for the next gens: none, or a
//!                                    loaded one (dspark, dflash2); WIDTH = drafts per round (default follows the KV frontier), or
//!                                    "auto" (task spec-width-control, opt-in: chosen per round, runtime/src/width_ctl.rs)
//!        copy L                      (task copy-proposer-e2e, needs --copy) copy chains of up to L tokens (0 = off) for
//!                                    the next speculative gens
//!        checkpoint NAME [include-raw] save a target checkpoint under --checkpoint-store; include-raw permits synchronous fallback
//!        evict_target                release a checkpointed target with no live snapshots or loaded drafter
//!        resume_target NAME          restore a checkpoint into an empty target-only session
//!        stats                       memory state
//!        quit
//!   out: READY ms=..                 once the engine is loaded
//!        INFO key=value ...          loaded drafters, arena, resident MiB; notices (fallbacks)
//!        OK <what> len=N ms=..       reply to append / base / reset / drafter
//!        T ID US LEN                 one generated token; US = microseconds on the engine clock when it was sampled,
//!                                    LEN = session log length after it
//!        R d= w= k= v= a= n= ctx= ph= dms= vms= kind=
//!                                    one speculative round (before its T lines): drafter, width, drafts submitted /
//!                                    verified / accepted, tokens committed, context at the anchor, anchor phase
//!                                    (0 template, 1 thinking, 2 answer), draft / verify ms, kind (0 spec, 1 plain
//!                                    verify step, 2 plain token, 3 copy round: then also c=K, the suffix match length)
//!        DONE reason=eos|max|stopped|capacity n=.. ttft_ms=.. rest_ms=.. len=N [rounds=.. spec_rounds=.. sub=.. acc=..
//!             draft_ms=.. verify_ms=.. drafter=.. width=..]   (the bracket only when a drafter ran)
//!        STATS ...
//!        ERR message
//! Drafters live in arena KV units the session does not need yet. When the session needs that room the engine's automatic
//! expert alias (task spec-full-context-alias) puts the coldest experts in host memory and the drafters stay loaded, so
//! speculation runs to the capacity. --keep-until N forces an unload. INKLING_AUTO_ALIAS=0 also permits
//! the speed mode to unload drafters as its room runs out.
//! Usage: chat_server [--arena MIB (30700)] [--t-max N (2048)] [--drafter none|dspark|dflash2|both (dflash2)]
//!        [--width N] (1..7; default: 3 below 700,000 computed KV rows, then 5)
//!        [--fast-kv] (old speed mode: FP8-K/NVFP4-V under pressure, FP8 target output layer)
//!        [--target-head bf16|fp8] (use the original BF16 target output weights or the default FP8 weights)
//!        [--image DIR] (resume a compatible session image; exact mode requires FP8 KV)
//!        [--dspark-window 65536] [--dflash2 PATH (the sha256-checked DFlash 2 weights; required for dflash2 / both)]
//!        [--claim-mib N]    (arena MiB claimed for the drafters; default: measured peak per drafter set)
//!        [--keep-until N]   (test: unload the drafters once the session passes N tokens, earlier than their room requires)
//!        [--copy L (7)] [--copy-k K (8)]   (task copy-proposer-e2e: the copy proposal loaded with the drafters, chains
//!                           <= L (1..=7), match >= K, only when longer than the width; default on (L = 7) since the
//!                           long-context no-loss check of results/2026-12-01-copy-proposer-e2e; --copy 0 = not loaded,
//!                           the engine as before; when loaded DONE also carries copy_l= copy_rounds= copy_sub= copy_acc=)
//!        [--copy-streak S (15)] (task copy-chain-15: S in L+1..=15 = chains of up to S tokens (a 16-row verify) after a
//!                           fully accepted copy round on the same source alignment, else <= L; 0 = off)
//! With --drafter none the process behaves as before this task (same calls, same token stream).
//! stdin EOF ends the process, so the window's death releases the GPU.
use inkling_rt::fwd::{self, Arith, Engine, Modes, ServingHead};
use inkling_rt::kv::Dtype;
use inkling_rt::session::{Sampling, Session};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

#[cfg(feature = "dspark")]
use inkling_rt::spec_loop::{self, Drafter, Drafters};

const MIB: u64 = 1 << 20;

fn ids(parts: &[&str]) -> Result<Vec<u32>, String> {
    parts.iter().map(|p| p.parse::<u32>().map_err(|_| format!("bad id {p}"))).collect()
}

/// Emit once on the first active placement, including an already-offloaded startup image.
fn report_cold_experts(eng: &Engine, seen: &mut bool, say: &impl Fn(String)) {
    let Some(a) = eng.auto_alias_state() else { *seen = false; return };
    if *seen { return; }
    *seen = true;
    say(format!("INFO arena_free_mib={} notice=context_past_the_room_beside_all_experts_at_{}_tokens:_{}_cold_experts_now_read_from_host_memory_(one-time_stall_{:.1}_s;_drafters_kept;_back_after_New_chat)",
                arena_free_mib(eng), a.engaged_at, a.aliased, a.engage_ms / 1e3));
}

/// Free bytes of the arena for KV: room between the expert slots and the KV boundary plus carved, unused KV units.
fn arena_free_mib(eng: &Engine) -> u64 {
    let st = eng.rt.elastic.stats();
    let top = st.highest_used_unit_end.unwrap_or(st.base);
    (st.boundary.saturating_sub(top) + st.kv_carved.saturating_sub(st.kv_used) * st.kv_unit) / MIB
}

/// Derived from measurements (task chat-accept-tracker): with the default arena the session's measured fit is 1,047,978
/// tokens (D-2026-11-27-1m-far-kv-fp8k) and the arena has 12,647 MiB free for KV after the system prompt (INFO
/// arena_free_mib), i.e. 12,654 B per token of context on average (sealed far rows at 12,800 B, the two FP8 near
/// extents, the pack reserve). Rounded up, and the unload point keeps UNLOAD_MARGIN tokens of slack on top.
#[cfg(feature = "dspark")]
const FIT_BYTES_PER_TOKEN: u64 = 12_700;
#[cfg(feature = "dspark")]
const UNLOAD_MARGIN: u64 = 16_384;

/// Speculative drafters of the chat (task chat-accept-tracker). They live inside the arena, in KV units claimed from
/// its free middle (a `DevicePool` over the claim). With exact KV or automatic aliasing, cold experts move to the host
/// as the session grows. When explicit unload is selected, New chat reloads the drafters.
#[cfg(feature = "dspark")]
struct Spec {
    d: Option<Drafters>,
    claim: Option<inkling_rt::arena::KvUnits>,
    want: Vec<&'static str>,
    lc: LoadCfg,
    active: Option<Drafter>,
    fixed_width: Option<usize>,
    /// Explicit opt-in to the acceptance-feedback controller via `drafter NAME auto`.
    auto: Option<inkling_rt::width_ctl::WidthCtl>,
    /// task copy-proposer-e2e: copy chain length in use (0 = off; <= lc.copy.l)
    copy_l: usize,
    /// session length above which the drafters are unloaded (0 while none are loaded)
    keep_until: usize,
}
#[cfg(not(feature = "dspark"))]
struct Spec;

#[cfg(feature = "dspark")]
struct LoadCfg { width: Option<usize>, snapshot: PathBuf, window: usize, t_max: usize, dflash2: Option<PathBuf>, keep_until: Option<usize>, claim_mib: Option<u64>,
    /// task copy-proposer-e2e: the copy rule to load with the drafters (l = 0: none)
    copy: inkling_rt::copy_prop::CopyRule,
    /// task copy-chain-15: the streak rule's maximum chain (0 = off)
    copy_streak: usize }

#[cfg(feature = "dspark")]
impl Spec {
    fn any(&self) -> bool { self.d.as_ref().is_some_and(Drafters::any) }

    fn width_at(&self, kv_n: u64) -> usize {
        if self.active.is_none() { return 0; }
        if let Some(ctl) = &self.auto { return ctl.choose(kv_n); }
        self.fixed_width.unwrap_or_else(|| spec_loop::default_width_for(kv_n))
    }

    /// Claim arena KV units, load the wanted drafters into them. Returns an INFO line.
    fn load(&mut self, eng: &mut Engine, len: usize) -> String {
        use inkling_rt::cuda::DevicePool;
        if self.want.is_empty() { return "INFO drafters=none active=none".into(); }
        let free0 = arena_free_mib(eng);
        // claim sizes: the measured pool peak of each set (INFO pool_peak_mib, 2026-11-30: DSpark with the 65,536 ring 975,
        // DFlash 2 692, both 1,528; the 16,384 ring is derived ~315 MiB smaller), rounded up to whole KV units
        let mib: u64 = if let Some(c) = self.lc.claim_mib { c } else {
            // Mapped DFlash 2 selector tables live in host memory, not in the claimed pool (neon review I3).
            let mapped_mib = |fp8_only: bool| -> Result<u64, String> {
                if fp8_only && inkling_rt::dflash2::WFmt::from_env() != Ok(inkling_rt::dflash2::WFmt::Fp8) { return Ok(0); }
                inkling_rt::dflash2::DFlash2::mapped_selector_bytes_from_env().map(|b| b as u64 / MIB)
            };
            match (self.want.contains(&"dspark"), self.want.contains(&"dflash2")) {
                (true, true) => {
                    let base = if self.lc.window > 16384 { 1536 } else { 1232 };
                    match mapped_mib(true) {
                        Ok(m) => base - m,
                        Err(e) => return format!("INFO drafters=none active=none notice={}", e.replace(' ', "_")),
                    }
                }
                (true, false) => if self.lc.window > 16384 { 1000 } else { 700 },
                (false, true) if inkling_rt::dflash2::WFmt::from_env() == Ok(inkling_rt::dflash2::WFmt::Fp8) => {
                    // DFlash-only serving can return both mapped BF16 tables to the expert/KV arena.
                    let mapped = match inkling_rt::dflash2::DFlash2::mapped_selector_bytes_from_env() {
                        Ok(bytes) => bytes as u64,
                        Err(e) => return format!("INFO drafters=none active=none notice={}", e.replace(' ', "_")),
                    };
                    704 - mapped / MIB
                }
                _ => 704,
            }
        };
        // task copy-proposer-e2e: + the copy proposal's one-hot rows (L x VOCAB f32) when it is loaded
        let rows = self.lc.copy.l.max(self.lc.copy_streak);
        let mib = mib + if self.lc.copy.l > 0 && self.lc.claim_mib.is_none() { ((rows * fwd::VOCAB * 4) as u64).div_ceil(MIB) + 1 } else { 0 };
        let unit = eng.rt.elastic.kv_unit();
        let units = (mib * MIB).div_ceil(unit);
        let claim = match eng.rt.elastic.alloc_kv(units, 1, &mut inkling_rt::arena::NoEviction) {
            Ok((k, _)) => k,
            Err(e) => return format!("INFO drafters=none active=none notice=no_arena_room_for_the_drafters_({})", e.replace(' ', "_")),
        };
        let base = eng.rt.arena.ptr + claim.offset;
        if let Err(e) = DevicePool::install(base, claim.bytes as usize) { return format!("INFO drafters=none notice={}", e.replace(' ', "_")); }
        let mut notice = String::new();
        let t_max = self.lc.t_max;
        let feat = eng.set_dspark_feature_capacity(t_max);
        let mut dspark = None;
        if self.want.contains(&"dspark") {
            let folded = std::env::var_os("DSPARK_READOUT_FOLDED").map(PathBuf::from).or_else(||
                std::env::var_os("WS").map(|ws| PathBuf::from(ws).join(".cache/dspark-readout/folded.safetensors")));
            let hash = std::env::var("DSPARK_READOUT_FOLD_SHA256").unwrap_or_else(|_|
                "739a4a4e28f73a6467b134e2d90791ce285028da18dfa5a2b383d4faacf43f60".to_owned());
            let r = folded.ok_or_else(|| "set DSPARK_READOUT_FOLDED or source env.sh".to_owned())
                .and_then(|f| feat.clone().and_then(|_| spec_loop::DSparkDraft::load(eng, &self.lc.snapshot, &f, &hash, self.lc.window, t_max)));
            match r { Ok(x) => dspark = Some(x), Err(e) => notice = format!("dspark not loaded ({e})") }
        }
        let mut dflash2 = None;
        if self.want.contains(&"dflash2") {
            // third-party weights already on disk, sha256-checked at load; never downloaded by this program
            let r = match &self.lc.dflash2 {
                Some(p) => feat.clone().and_then(|_| inkling_rt::dflash2::DFlash2::load(eng, p, t_max)),
                None => Err("--dflash2 PATH not given".into()),
            };
            match r { Ok(x) => dflash2 = Some(x), Err(e) => notice += &format!("{}dflash2 not loaded ({e})", if notice.is_empty() { "" } else { "; " }) }
        }
        let mut d = Drafters::new(dspark, dflash2);
        // the copy proposal's one-hot rows are carved from the same claim (rule.l x 800 KB)
        if let Ok(x) = d.as_mut() {
            if self.lc.copy.l > 0 && x.any() {
                match spec_loop::Copier::with_streak(self.lc.copy, len + 65536, self.lc.copy_streak) {
                    Ok(c) => x.copy = Some(c),
                    Err(e) => notice += &format!("{}copy not loaded ({e})", if notice.is_empty() { "" } else { "; " }),
                }
            }
        }
        let (used, peak) = DevicePool::uninstall();
        let _ = eng.rt.ctx.synchronize();
        let d = match d { Ok(d) if d.any() => d, Ok(_) | Err(_) => {
            let _ = eng.set_dspark_feature_capacity(0);
            drop(claim);
            return format!("INFO drafters=none active=none notice={}", if notice.is_empty() { "no_drafter_loaded".into() } else { notice.replace(' ', "_") });
        } };
        let loaded: Vec<&str> = [Drafter::DSpark, Drafter::DFlash2].iter().filter(|x| d.has(**x)).map(|x| x.name()).collect();
        // the shipped DSpark is the default whenever it is loaded
        if !self.active.is_some_and(|a| d.has(a)) {
            self.active = [Drafter::DSpark, Drafter::DFlash2].into_iter().find(|x| d.has(*x));
            self.fixed_width = self.lc.width;
        }
        let claim_mib = claim.bytes / MIB;
        // Raw FP8 global extents carry 64 MiB per 4,096 rows; local rings have fixed size.
        let bytes_per_token = if eng.exact_kv_state().is_some() { 16_384 } else { FIT_BYTES_PER_TOKEN };
        let fit = len as u64 + free0 * MIB / bytes_per_token;
        let with = len as u64 + free0.saturating_sub(claim_mib) * MIB / bytes_per_token;
        self.keep_until = (with.saturating_sub(UNLOAD_MARGIN) as usize).min(self.lc.keep_until.unwrap_or(usize::MAX));
        // task spec-full-context-alias: with the engine's automatic expert alias armed the drafters stay loaded; when the
        // KV needs their room the engine aliases the coldest experts instead (--keep-until still forces an unload)
        if eng.auto_alias_on() || eng.exact_kv_state().is_some() { self.keep_until = self.lc.keep_until.unwrap_or(usize::MAX); }
        let mut info = format!("INFO drafters={} active={} claim_mib={claim_mib} pool_used_mib={} pool_peak_mib={} dspark_mib={} dflash2_mib={} \
            arena_free_mib={free0} fit_tokens={fit} keep_until={}", loaded.join(","), self.active.map_or("none", Drafter::name),
            used as u64 / MIB, peak as u64 / MIB, d.device_bytes(Drafter::DSpark) as u64 / MIB, d.device_bytes(Drafter::DFlash2) as u64 / MIB,
            if self.keep_until == usize::MAX { "never".to_string() } else { self.keep_until.to_string() });
        if let Some(f) = &d.dflash2 {
            info += &format!(" selector_device_bytes={} selector_pinned_host_bytes={}", f.selector_device_bytes(), f.selector_host_bytes());
        }
        if !notice.is_empty() { info += &format!(" notice={}", notice.replace(' ', "_")); }
        self.d = Some(d);
        self.claim = Some(claim);
        info
    }

    /// Give the drafters' room back to the KV (all pooled buffers dropped before the claim is released).
    fn unload(&mut self, eng: &mut Engine) -> Result<(), String> {
        eng.rt.ctx.synchronize().map_err(|e| e.to_string())?;
        self.d = None;
        self.active = None;
        self.fixed_width = None;
        eng.set_dspark_feature_capacity(0)?;
        self.claim = None;
        self.keep_until = 0;
        Ok(())
    }

    /// Before the session grows by `incoming` tokens: unload when it would pass the drafters' share of the arena.
    fn make_room(&mut self, eng: &mut Engine, len: usize, incoming: usize) -> Result<Option<String>, String> {
        if self.d.is_none() || len + incoming <= self.keep_until { return Ok(None); }
        self.unload(eng)?;
        Ok(Some(format!("INFO drafters=none active=none width=0 arena_free_mib={} \
            notice=drafters_unloaded_at_{len}_tokens:_the_session_needs_their_room_(full_context_kept;_back_after_New_chat)", arena_free_mib(eng))))
    }
}
#[cfg(not(feature = "dspark"))]
impl Spec {
    fn any(&self) -> bool { false }
    fn width_at(&self, _kv_n: u64) -> usize { 0 }
}

fn mount_target(session: &mut Session, engine: &mut Engine, path: &std::path::Path, max_rows: u32) -> Result<(), String> {
    use inkling_rt::residency::{ResidencyConfig, ResidencyMode};
    if engine.residency_stats().is_none() {
        engine.attach_residency(ResidencyConfig { resident_bytes: 6144 * MIB, max_rows: max_rows as usize,
            mode: ResidencyMode::RouteDma, verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
    }
    session.attach_image(engine, path)?;
    engine.settle_serving_image()
}

fn run() -> Result<(), String> {
    let mut m = BTreeMap::new();
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        if k == "--fast-kv" { m.insert("fast-kv".into(), "1".into()); }
        else { m.insert(k.trim_start_matches("--").to_string(), a.next().ok_or("missing value")?); }
    }
    let num = |k: &str, d: u64| -> Result<u64, String> { m.get(k).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad --{k}"))) };
    #[cfg(feature = "dspark")]
    let default_drafter = Drafter::default().name();
    #[cfg(not(feature = "dspark"))]
    let default_drafter = "dflash2";
    let drafter_arg = m.get("drafter").map_or(default_drafter, String::as_str);
    let want: Vec<&str> = match drafter_arg {
        "none" => vec![], "dspark" => vec!["dspark"], "dflash2" => vec!["dflash2"], "both" | "alternate" => vec!["dspark", "dflash2"],
        o => return Err(format!("--drafter {o}: none, dspark, dflash2 or both")),
    };
    #[cfg(not(feature = "dspark"))]
    if !want.is_empty() {
        return Err("speculative decoding requires the dspark feature; build with cargo build --release --locked --offline --features dspark --example chat_server, or pass --drafter none for plain decoding".into());
    }
    #[cfg(feature = "dspark")]
    let dflash2_path = spec_loop::dflash2_path(m.get("dflash2").map(std::path::Path::new));
    #[cfg(feature = "dspark")]
    if want.contains(&"dflash2") && !dflash2_path.as_deref().is_some_and(std::path::Path::is_file) {
        return Err("DFlash 2 weights are missing: supply --dflash2 PATH or explicitly start with --drafter dspark".into());
    }
    #[cfg(feature = "dspark")]
    let width = m.get("width").map(|v| v.parse::<usize>().map_err(|_| "bad --width")).transpose()?;
    #[cfg(feature = "dspark")]
    if width.is_some_and(|w| !(1..=spec_loop::MAX_WIDTH).contains(&w)) { return Err("--width must be 1..=7".into()); }
    let dspark_window = num("dspark-window", 65536)? as usize;
    let _ = dspark_window;
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source main env.sh")?);
    let fast_kv = m.contains_key("fast-kv");
    let head: ServingHead = m.get("target-head").map(|h| h.parse()).transpose()?.unwrap_or_default();
    let modes = Modes { projections: Arith::Fast, experts: Arith::Fast, unembedding: Arith::Fast,
        global_attention: Arith::Fast, local_attention: Arith::Fast, small_ops: Arith::Fast };
    let image = m.get("image");
    let checkpoint_store = m.get("checkpoint-store").map(PathBuf::from);
    #[cfg(not(feature = "joint-checkpoint"))]
    if checkpoint_store.is_some() { return Err("--checkpoint-store requires the joint-checkpoint feature".into()); }
    let t0 = Instant::now();
    let mut arena = num("arena", 30700)?;
    let t_max = num("t-max", 2048)? as u32;
    let mut eng = loop {
        let cfg = fwd::full_config(snapshot.clone(), Dtype::Fp8, fwd::MODEL_CONTEXT_TOKENS, t_max,
            (0..24).collect(), arena);
        #[cfg(feature = "joint-checkpoint")]
        let built = if checkpoint_store.is_some() {
            Engine::new_checkpoint_serving(cfg, modes, fast_kv, head, !want.is_empty())
        } else {
            Engine::new_for_serving(cfg, modes, fast_kv, image.is_some(), head, !want.is_empty())
        };
        #[cfg(not(feature = "joint-checkpoint"))]
        let built = Engine::new_for_serving(cfg, modes, fast_kv, image.is_some(), head, !want.is_empty());
        match built {
            Ok(e) => break e,
            // The desktop's VRAM use moves (a browser window is enough): shrink the arena to what the device has
            // (the engine needs arena + 256 MiB free) once, instead of failing to start.
            Err(e) if e.contains("free on the device") => {
                let free: u64 = e.rsplit(": ").next().and_then(|t| t.split_whitespace().next()).and_then(|n| n.parse().ok()).ok_or(e.clone())?;
                let fit = free.saturating_sub(256 + 8);
                if fit >= arena || fit < 20000 { return Err(e); }
                eprintln!("chat_server: arena {arena} MiB does not fit ({free} MiB free); using {fit} MiB");
                arena = fit;
            }
            Err(e) => return Err(e),
        }
    };
    #[cfg(feature = "joint-checkpoint")]
    let checkpoint_interrupt = checkpoint_store.as_deref().map(|root| eng.enable_joint_checkpoints(root)).transpose()?;
    let mut s = Session::new(&mut eng)?;
    let clock = Instant::now();
    let out = std::io::stdout();
    let say = |l: String| { let mut o = out.lock(); let _ = writeln!(o, "{l}"); let _ = o.flush(); };
    let free_mib = |eng: &Engine| eng.rt.ctx.mem_info().map(|(f, _)| f as u64 / MIB).unwrap_or(0);

    // ---- drafters (task chat-accept-tracker): inside the arena's free KV room, unloaded when the session needs it
    use inkling_rt::engine::{PROJ_BF16_FMT, PROJ_FP8_FMT, PROJ_NV4X2_FMT};
    let projection_weights = eng.rt.proj_fmt.map(|fmt| match fmt {
        PROJ_BF16_FMT => "bf16", PROJ_FP8_FMT => "fp8", PROJ_NV4X2_FMT => "nv4x2", _ => "unknown",
    }).join(",");
    #[allow(unused_mut)]
    let mut info = format!("INFO kv={} target_unembed={} projections={projection_weights} turn_placement={} append_turn=1 arena_mib={arena} device_free_mib={}",
        if fast_kv { "fp8-k-nvfp4-v-under-pressure" } else { "fp8" },
        if head == ServingHead::Fp8 { "fp8" } else { "bf16" }, u8::from(eng.uses_turn_placement()), free_mib(&eng));
    #[cfg(feature = "dspark")]
    let mut spec = {
        let copy_l = num("copy", 7)? as usize;
        let mut sp = Spec { d: None, claim: None, want: want.clone(), active: None, fixed_width: width, auto: None, keep_until: 0, copy_l: 0,
            lc: LoadCfg { width, snapshot: snapshot.clone(), window: dspark_window, t_max: t_max as usize, dflash2: dflash2_path,
                keep_until: m.get("keep-until").and_then(|v| v.parse().ok()), claim_mib: m.get("claim-mib").and_then(|v| v.parse().ok()),
                copy: inkling_rt::copy_prop::CopyRule { k: num("copy-k", 8)? as usize, l: copy_l },
                copy_streak: num("copy-streak", if copy_l == 0 { 0 } else { 15 })? as usize } };
        if sp.lc.copy_streak != 0 && (sp.lc.copy_streak <= sp.lc.copy.l || sp.lc.copy_streak > spec_loop::MAX_COPY) {
            return Err(format!("--copy-streak {}: {}..={} or 0", sp.lc.copy_streak, sp.lc.copy.l + 1, spec_loop::MAX_COPY));
        }
        if sp.lc.copy.l > spec_loop::MAX_WIDTH { return Err(format!("--copy {}: 1..=7", sp.lc.copy.l)); }
        sp.copy_l = sp.lc.copy.l;
        let l = sp.load(&mut eng, s.tokens.len());
        if want.contains(&"dflash2") && !sp.d.as_ref().is_some_and(|d| d.has(Drafter::DFlash2)) {
            return Err(format!("DFlash 2 could not load: {l}. Supply --dflash2 PATH or explicitly start with --drafter dspark"));
        }
        info = format!("{info} {} device_free_after_mib={}", l.trim_start_matches("INFO "), free_mib(&eng));
        sp
    };
    #[cfg(not(feature = "dspark"))]
    let spec = { info += " drafters=none active=none width=0"; Spec };
    let _ = &spec;
    if let Some(path) = image {
        mount_target(&mut s, &mut eng, std::path::Path::new(path), t_max)?;
        #[cfg(feature = "dspark")]
        if let Some(d) = spec.d.as_mut() { d.reset_empty(eng.kv.n)?; }
        info += &format!(" image_tokens={} frontier={}", s.tokens.len(), eng.kv.n);
    }
    #[cfg(feature = "dspark")]
    { info += &format!(" width={}", spec.width_at(eng.kv.n)); }
    say(format!("READY ms={:.0}", t0.elapsed().as_secs_f64() * 1e3));
    say(info);

    let (tx, rx) = mpsc::channel::<String>();
    #[cfg(feature = "joint-checkpoint")]
    let input_interrupt = checkpoint_interrupt.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() { break; }
            #[cfg(feature = "joint-checkpoint")]
            if let Some(handle) = &input_interrupt { handle.interrupt(); }
        }
        #[cfg(feature = "joint-checkpoint")]
        if let Some(handle) = &input_interrupt { handle.interrupt(); }
    });
    let mut pending: VecDeque<String> = VecDeque::new();
    let mut base: Option<usize> = None;
    let mut alias_seen = false;
    report_cold_experts(&eng, &mut alias_seen, &say);
    let mut next_append_starts_turn = true;
    #[cfg(feature = "joint-checkpoint")]
    let mut after_reply = false;
    loop {
        let line = if let Some(line) = pending.pop_front() {
            line
        } else {
            #[cfg(feature = "joint-checkpoint")]
            let next = match (&checkpoint_interrupt, after_reply) {
                (Some(cancel), true) => read_during_checkpoint_idle(&rx, &mut eng, cancel)?,
                _ => rx.recv().ok(),
            };
            #[cfg(not(feature = "joint-checkpoint"))]
            let next = rx.recv().ok();
            let Some(line) = next else { return Ok(()) };
            line
        };
        #[cfg(feature = "joint-checkpoint")]
        if let Some(handle) = &checkpoint_interrupt { handle.interrupt(); }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let Some((&cmd, rest)) = parts.split_first() else { continue };
        // Drop the drafter, pinned expert backing and GPU arena while the process is still live, just as on EOF.
        if cmd == "quit" { return Ok(()); }
        let t = Instant::now();
        let res: Result<(), String> = (|| match cmd {
            "stop" => Ok(()),
            #[cfg(feature = "joint-checkpoint")]
            "checkpoint" => {
                use inkling_rt::session_image::checkpoint::MissingPolicy;
                let (name, policy) = match rest {
                    [name] => (*name, MissingPolicy::RequireDurable),
                    [name, "include-raw"] => (*name, MissingPolicy::WriteRaw),
                    _ => return Err("checkpoint NAME [include-raw]".into()),
                };
                let receipt = s.save_checkpoint(&mut eng, name, policy)?;
                say(format!("OK checkpoint name={name} len={} ms={:.2} durable={} eligible={} raw_fallback_bytes={} mutable_global_bytes={} ring_bytes={} token_bytes={} metadata_bytes={}",
                    s.tokens.len(), t.elapsed().as_secs_f64()*1e3, receipt.durable_extents, receipt.eligible_extents,
                    receipt.fallback_bytes, receipt.mutable_global_bytes, receipt.ring_bytes, receipt.token_bytes, receipt.metadata_bytes));
                Ok(())
            }
            #[cfg(feature = "joint-checkpoint")]
            "checkpoint_stats" => {
                let stats = eng.checkpoint_worker_stats()?.ok_or("checkpoint store is disabled")?;
                say(format!("CHECKPOINT_STATS {stats}"));
                Ok(())
            }
            #[cfg(feature = "joint-checkpoint")]
            "evict_target" => {
                if !rest.is_empty() { return Err("evict_target takes no arguments".into()); }
                #[cfg(feature = "dspark")]
                if spec.d.is_some() { return Err("target-only eviction requires an unloaded drafter".into()); }
                let before = eng.kv.elastic.stats();
                let generation = s.evict_checkpointed_target(&mut eng)?;
                let after = eng.kv.elastic.stats();
                next_append_starts_turn = true;
                say(format!("OK evict_target generation={} released_kv_bytes={} ms={:.2}", generation.display(),
                    before.kv_used.saturating_sub(after.kv_used) * before.kv_unit, t.elapsed().as_secs_f64()*1e3));
                Ok(())
            }
            #[cfg(feature = "joint-checkpoint")]
            "resume_target" => {
                let [name] = rest else { return Err("resume_target NAME".into()); };
                if !s.tokens.is_empty() || eng.kv.n != 0 || base.is_some() {
                    return Err("resume_target requires an empty session without a saved base".into());
                }
                #[cfg(feature = "dspark")]
                if spec.d.is_some() { return Err("target-only resume requires an unloaded drafter".into()); }
                let store = checkpoint_store.as_deref().ok_or("--checkpoint-store is required")?;
                let generation = inkling_rt::session_image::checkpoint::generation_path(store, name)?;
                mount_target(&mut s, &mut eng, &generation, t_max)?;
                next_append_starts_turn = true;
                say(format!("OK resume_target name={name} len={} ms={:.2}", s.tokens.len(), t.elapsed().as_secs_f64()*1e3));
                Ok(())
            }
            "append" | "append_turn" => {
                eng.use_graph = false; // prefill chunks run eagerly, as in the benchmarks
                let toks = ids(rest)?;
                if !toks.is_empty() && (cmd == "append_turn" || next_append_starts_turn) {
                    eng.begin_placement_prompt()?;
                    next_append_starts_turn = false;
                }
                #[cfg(feature = "dspark")]
                if let Some(l) = spec.make_room(&mut eng, s.tokens.len(), toks.len())? { say(l); }
                let computed = if !spec.any() {
                    s.append(&mut eng, &toks)?.newly_computed_tokens
                } else {
                    #[cfg(feature = "dspark")]
                    { append_tapped(&mut s, &mut eng, spec.d.as_mut().unwrap(), &toks)? }
                    #[cfg(not(feature = "dspark"))]
                    { 0 }
                };
                eng.rt.ctx.synchronize().map_err(|e| e.to_string())?;
                say(format!("OK append len={} ms={:.1} computed={} width={}", s.tokens.len(), t.elapsed().as_secs_f64() * 1e3, computed, spec.width_at(eng.kv.n)));
                Ok(())
            }
            "base" => {
                if let Some(old) = base.take() { s.release(&eng, old)?; }
                let (h, _) = s.snapshot(&mut eng)?;
                base = Some(h);
                say(format!("OK base len={} ms={:.1}", s.tokens.len(), t.elapsed().as_secs_f64() * 1e3));
                Ok(())
            }
            "reset" => {
                let h = base.ok_or("no base state")?;
                s.restore(&mut eng, h)?;
                next_append_starts_turn = true;
                // task spec-full-context-alias: the aliased experts come back for the new chat
                if eng.reset_chat_placement()? {
                    alias_seen = false;
                    say(format!("INFO arena_free_mib={} notice=experts_back_on_the_GPU_for_the_new_chat", arena_free_mib(&eng)));
                }
                // the draft history restarts at the restored frontier (the system prompt's few rows are not replayed)
                // (drafters unloaded for a long session come back here)
                #[cfg(feature = "dspark")]
                {
                    if let Some(d) = spec.d.as_mut() { d.reset_empty(eng.kv.n)?; }
                    else if !spec.want.is_empty() { let l = spec.load(&mut eng, s.tokens.len()); say(format!("{l} width={}", spec.width_at(eng.kv.n))); }
                }
                say(format!("OK reset len={} ms={:.1} width={}", s.tokens.len(), t.elapsed().as_secs_f64() * 1e3, spec.width_at(eng.kv.n)));
                Ok(())
            }
            "drafter" => {
                let name = rest.first().copied().ok_or("drafter NAME [WIDTH]")?;
                #[cfg(feature = "dspark")]
                {
                    let d = if name == "none" { None } else {
                        let d = Drafter::parse(name).ok_or(format!("unknown drafter {name}"))?;
                        if !spec.d.as_ref().is_some_and(|x| x.has(d)) { return Err(format!("drafter {name} is not loaded (start with --drafter {name})")); }
                        Some(d)
                    };
                    // WIDTH "auto" (task spec-width-control, opt-in): chosen per round from this session's acceptance by
                    // depth and the round cost at the current context; the history carries across turns until the next
                    // `drafter` command.
                    let auto = rest.get(1) == Some(&"auto") && d.is_some();
                    let fixed = match rest.get(1) {
                        Some(_) if auto => None,
                        Some(w) => Some(w.parse::<usize>().map_err(|_| "bad WIDTH")?),
                        None => spec.lc.width,
                    };
                    if let Some(w) = fixed {
                        if d.is_some() && !(1..=spec_loop::MAX_WIDTH).contains(&w) { return Err(format!("width {w} outside 1..=7")); }
                    }
                    spec.active = d;
                    spec.fixed_width = fixed;
                    spec.auto = if auto { Some(if d == Some(Drafter::DFlash2) { inkling_rt::width_ctl::WidthCtl::for_dflash2() }
                        else { inkling_rt::width_ctl::WidthCtl::for_dspark() }) } else { None };
                    say(format!("OK drafter name={name} width={} len={}", if auto { "auto".to_string() } else { spec.width_at(eng.kv.n).to_string() }, s.tokens.len()));
                    Ok(())
                }
                #[cfg(not(feature = "dspark"))]
                { if name == "none" { say(format!("OK drafter name=none width=0 len={}", s.tokens.len())); Ok(()) } else { Err("this build has no drafters".into()) } }
            }
            "copy" => {
                // task copy-proposer-e2e: chains of up to L copied tokens in the next speculative gens (0 = off)
                let l: usize = rest.first().ok_or("copy L")?.parse().map_err(|_| "bad L")?;
                #[cfg(feature = "dspark")]
                {
                    if l > spec.lc.copy.l { return Err(format!("copy {l}: this process loaded the copy proposal with L = {} (--copy)", spec.lc.copy.l)); }
                    spec.copy_l = l;
                    say(format!("OK copy l={l} k={} len={}", spec.lc.copy.k, s.tokens.len()));
                    Ok(())
                }
                #[cfg(not(feature = "dspark"))]
                { let _ = l; Err("this build has no drafters".into()) }
            }
            "stats" => {
                #[cfg(feature = "dspark")]
                let dr = format!(" drafters_loaded={} claim_mib={} keep_until={} alias={}", spec.any(), spec.claim.as_ref().map_or(0, |c| c.bytes / MIB),
                    if spec.keep_until == usize::MAX { "never".to_string() } else { spec.keep_until.to_string() },
                    eng.auto_alias_state().map_or("none".to_string(), |a| format!("{}@{}", a.aliased, a.engaged_at)));
                #[cfg(not(feature = "dspark"))]
                let dr = String::new();
                let dr = format!("{dr} cold_experts={} alias_host_mib={} pinned_expert_mib={} packed_kv_bytes={}",
                    eng.exact_kv_state().map_or(0, |s| s.0), eng.auto_alias_host_bytes() / MIB,
                    eng.residency_stats().map_or(0, |r| r.pinned_bytes / MIB), eng.far_kv_stats().map_or(0, |k| k.nvfp4_bytes));
                // task joint-kv-default: lossless joint K+V extents in the live log and slow host-mapped raw-view forwards
                #[cfg(feature = "joint-fp8")]
                let dr = { let (packed, raw_views) = eng.joint_stats(); format!("{dr} joint_packed_extents={packed} joint_raw_views={raw_views}") };
                say(format!("STATS len={} kv_n={} arena_free_mib={} device_free_mib={}{dr}", s.tokens.len(), eng.kv.n, arena_free_mib(&eng), free_mib(&eng)));
                Ok(())
            }
            "gen" => {
                if rest.len() < 3 { return Err("gen MAX SEED TEMP [STOP...]".into()); }
                let max: usize = rest[0].parse().map_err(|_| "bad MAX")?;
                let seed: u64 = rest[1].parse().map_err(|_| "bad SEED")?;
                let temp: f32 = rest[2].parse().map_err(|_| "bad TEMP")?;
                let stop = ids(&rest[3..])?;
                let sampling = Sampling::Temperature { t: temp, seed };
                eng.use_graph = true; // CUDA-graph decode, the path fused_generate / bench-fwd measure
                let room = (eng.cfg.capacity as usize).saturating_sub(s.tokens.len() + 1);
                let max = max.min(room);
                if max > 0 {
                    eng.begin_placement_reply()?;
                    next_append_starts_turn = true;
                }
                let (mut n, mut ttft, mut reason) = (0usize, 0.0f64, if max == 0 { "capacity" } else { "max" });
                let mut rest_start = Instant::now();
                #[cfg(feature = "dspark")]
                {
                    // speculative path: the exact verifier samples at T = 1 only
                    if spec.active.is_some() {
                        if let Some(l) = spec.make_room(&mut eng, s.tokens.len(), max)? { say(l); }
                    }
                    if let (Some(dr), true) = (spec.active, spec.any()) {
                        if temp != 1.0 { say(format!("INFO notice=temperature_{temp}_is_not_1:_plain_decoding_for_this_reply")); }
                        else {
                            let mut tot = SpecTotals::default();
                            let mut width = spec.width_at(eng.kv.n);
                            let mut ph = 0u8;
                            'r: while n < max {
                                if n == 0 {
                                    // the first token as in plain decoding: sampled from the append's last row
                                    let (o, _) = s.generate(&mut eng, 1, sampling, &stop)?;
                                    let us = clock.elapsed().as_micros();
                                    n += o.len();
                                    ttft = t.elapsed().as_secs_f64() * 1e3; rest_start = Instant::now();
                                    for &tok in &o {
                                        say(format!("T {} {} {}", tok, us, s.tokens.len()));
                                        if stop.contains(&tok) { reason = "eos"; break 'r; }
                                    }
                                    ph = spec_loop::phase_after(ph, &o, true);
                                    continue;
                                }
                                let ctx = s.tokens.len();
                                if let Some(c) = spec.d.as_mut().unwrap().copy.as_mut() { c.rule.l = spec.copy_l; }
                                width = spec.width_at(eng.kv.n);
                                let rt0 = Instant::now();
                                let r = spec_loop::round(&mut s, &mut eng, spec.d.as_mut().unwrap(), dr, width, max - n, &stop, seed)?;
                                if let Some(c) = spec.auto.as_mut() {
                                    if r.kind == 0 && r.submitted > 0 { c.observe(r.submitted, r.accepted, Some(rt0.elapsed().as_secs_f64() * 1e3)); }
                                }
                                let us = clock.elapsed().as_micros();
                                tot.add(&r);
                                say(format!("R d={} w={} k={} v={} a={} n={} ctx={ctx} ph={ph} dms={:.3} vms={:.3} kind={}{}",
                                    dr.name(), width, r.submitted, r.verified, r.accepted, r.emitted.len(), r.draft_ms, r.verify_ms, r.kind,
                                    if r.kind == 3 { format!(" c={}", r.copy_k) } else { String::new() }));
                                let len0 = s.tokens.len() - r.emitted.len();
                                for (j, &tok) in r.emitted.iter().enumerate() {
                                    n += 1;
                                    say(format!("T {} {} {}", tok, us, len0 + j + 1));
                                    if stop.contains(&tok) { reason = "eos"; break 'r; }
                                }
                                ph = spec_loop::phase_after(ph, &r.emitted, true);
                                while let Ok(l) = rx.try_recv() {
                                    if l.trim() == "stop" { reason = "stopped"; break 'r; }
                                    pending.push_back(l);
                                }
                            }
                            let rest_ms = if n > 1 { rest_start.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
                            let copy = if spec.lc.copy.l > 0 { format!(" copy_l={} copy_rounds={} copy_sub={} copy_acc={}", spec.copy_l, tot.copy_rounds, tot.copy_sub, tot.copy_acc) } else { String::new() };
                            say(format!("DONE reason={reason} n={n} ttft_ms={ttft:.1} rest_ms={rest_ms:.1} len={} rounds={} spec_rounds={} sub={} acc={} draft_ms={:.2} verify_ms={:.2} drafter={} width={}{copy}",
                                s.tokens.len(), tot.rounds, tot.spec_rounds, tot.sub, tot.acc, tot.draft_ms, tot.verify_ms, dr.name(), width));
                            return Ok(());
                        }
                    }
                }
                // First token alone (time to first token), then small batches: one stream event burst per batch,
                // so per-call host overhead and stdout writes stay off the per-token path.
                let batch: usize = std::env::var("CHAT_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
                'g: while n < max {
                    let k = if n == 0 { 1 } else { batch.min(max - n) };
                    let (o, _) = s.generate(&mut eng, k, sampling, &stop)?;
                    let us = clock.elapsed().as_micros();
                    let len0 = s.tokens.len() - o.len();
                    for (j, &tok) in o.iter().enumerate() {
                        n += 1;
                        if n == 1 { ttft = t.elapsed().as_secs_f64() * 1e3; rest_start = Instant::now(); }
                        say(format!("T {} {} {}", tok, us, len0 + j + 1));
                        if stop.contains(&tok) { reason = "eos"; break 'g; }
                    }
                    while let Ok(l) = rx.try_recv() {
                        if l.trim() == "stop" { reason = "stopped"; break 'g; }
                        pending.push_back(l);
                    }
                }
                let rest_ms = if n > 1 { rest_start.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
                say(format!("DONE reason={reason} n={n} ttft_ms={ttft:.1} rest_ms={rest_ms:.1} len={}", s.tokens.len()));
                Ok(())
            }
            _ => Err(format!("unknown command {cmd}")),
        })();
        #[cfg(feature = "joint-checkpoint")]
        { after_reply = cmd == "gen" && res.is_ok(); }
        if let Err(e) = res { say(format!("ERR {}", e.replace('\n', " "))); }
        report_cold_experts(&eng, &mut alias_seen, &say);
    }
}

#[cfg(feature = "joint-checkpoint")]
fn read_during_checkpoint_idle(rx: &mpsc::Receiver<String>, engine: &mut Engine, signal: &fwd::IdleInterrupt)
    -> Result<Option<String>, String> {
    use fwd::IdleProgress;
    loop {
        let generation = signal.generation();
        match rx.try_recv() {
            Ok(line) => return Ok(Some(line)),
            Err(mpsc::TryRecvError::Disconnected) => return Ok(None),
            Err(mpsc::TryRecvError::Empty) => {}
        }
        match engine.checkpoint_idle_step(generation)? {
            IdleProgress::NoWork => return Ok(rx.recv().ok()),
            IdleProgress::Busy | IdleProgress::Submitted => {
                match rx.recv_timeout(std::time::Duration::from_millis(5)) {
                    Ok(line) => return Ok(Some(line)),
                    Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            IdleProgress::Partial | IdleProgress::Interrupted => {}
        }
    }
}

#[cfg(feature = "dspark")]
#[derive(Default)]
struct SpecTotals { rounds: usize, spec_rounds: usize, sub: usize, acc: usize, draft_ms: f64, verify_ms: f64,
    /// task copy-proposer-e2e: copy rounds (kind 3) counted apart; spec_rounds / sub / acc stay drafter rounds only
    copy_rounds: usize, copy_sub: usize, copy_acc: usize }
#[cfg(feature = "dspark")]
impl SpecTotals {
    fn add(&mut self, r: &spec_loop::Round) {
        self.rounds += 1;
        if r.kind == 3 { self.copy_rounds += 1; self.copy_sub += r.submitted; self.copy_acc += r.accepted; }
        else { if r.kind == 0 { self.spec_rounds += 1; } self.sub += r.submitted; self.acc += r.accepted; }
        self.draft_ms += r.draft_ms; self.verify_ms += r.verify_ms;
    }
}

/// Append with the drafters loaded: rows that cannot reach any draft ring go through the ordinary append, the last
/// `history_rows` through feature appends (one native chunk each), their taps fed to every drafter. Returns the
/// number of computed rows.
#[cfg(feature = "dspark")]
fn append_tapped(s: &mut Session, eng: &mut Engine, d: &mut Drafters, toks: &[u32]) -> Result<u64, String> {
    let keep = d.history_rows();
    let pend = s.tokens.len() - eng.kv.n as usize;
    let mut computed = 0u64;
    let mut i = 0usize;
    if pend + toks.len() > keep {
        i = (pend + toks.len() - keep).min(toks.len());
        computed += s.append(eng, &toks[..i])?.newly_computed_tokens;
    }
    while i < toks.len() {
        let pend = s.tokens.len() - eng.kv.n as usize;
        let c = eng.current_t_max().saturating_sub(pend).max(1).min(toks.len() - i);
        let (r, view) = s.append_with_features(eng, &toks[i..i + c])?;
        computed += r.newly_computed_tokens;
        if let Some(v) = view { d.feed(&v, v.rows())?; }
        i += c;
    }
    Ok(computed)
}

fn main() {
    if let Err(e) = run() {
        let _ = writeln!(std::io::stdout(), "ERR {}", e.replace('\n', " "));
        eprintln!("chat_server: {e}");
        std::process::exit(1);
    }
}

#[cfg(all(test, feature = "dspark"))]
mod width_tests {
    use super::*;

    #[test]
    fn live_width_honors_fixed_and_feedback_modes() {
        let mut spec = Spec {
            d: None, claim: None, want: vec![], active: Some(Drafter::DFlash2), fixed_width: None,
            auto: None, copy_l: 0, keep_until: 0,
            lc: LoadCfg {
                width: None, snapshot: PathBuf::new(), window: 0, t_max: 0,
                dflash2: None, keep_until: None, claim_mib: None,
                copy: inkling_rt::copy_prop::CopyRule { k: 0, l: 0 }, copy_streak: 0,
            },
        };
        // A loaded image, reset, and a new prompt may move the frontier in either direction.
        let frontiers = [966_000, 17, 699_999, 700_000, 1_048_332];
        assert_eq!(frontiers.map(|n| spec.width_at(n)), [5, 3, 3, 5, 5]);
        spec.fixed_width = Some(2);
        assert_eq!(frontiers.map(|n| spec.width_at(n)), [2; 5]);
        let ctl = inkling_rt::width_ctl::WidthCtl::for_dflash2();
        let expected = frontiers.map(|n| ctl.choose(n));
        spec.auto = Some(ctl);
        assert_eq!(frontiers.map(|n| spec.width_at(n)), expected);
        spec.active = None;
        assert_eq!(spec.width_at(966_000), 0);
    }
}
