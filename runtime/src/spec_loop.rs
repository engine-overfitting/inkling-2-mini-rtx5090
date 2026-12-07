//! Task chat-accept-tracker: the speculative decoding round (draft -> one multi-row exact verify -> commit) as a library,
//! so the chat server and the benchmark (examples/dspark_loop.rs) run the same code.
//!
//! One round at the session frontier. The anchor is the last sampled token, logged but not yet forwarded. The drafter
//! proposes up to `width` ids together with the dense q rows they were drawn from. `Session::verify_sampled_block_device`
//! forwards [anchor, drafts] in one target step and decides on the device with exact residual sampling at T = 1. The
//! committed rows' target taps then go to every loaded drafter, so any of them can propose the next round. Nothing
//! here touches the verify step or the target arithmetic: the drafter only proposes.
use crate::dflash2::DFlash2;
use crate::dspark_context::{ContextConfig, DSparkContext};
use crate::dspark_query::{DSparkQuery, WFmt};
use crate::dspark_readout::DSparkReadout;
use crate::dspark_verify::DeviceVerifier;
use crate::fwd::{DSparkFeatureRows, Engine};
use crate::session::{Sampling, Session, VerifiedBlock};
use crate::copy_prop::{CopyRule, OneHotQ, Streak, SuffixIndex};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Template token ids (Inkling 2 chat template): content_thinking, content_text, end_message.
pub const THINK: u32 = 200008;
pub const TEXT: u32 = 200004;
pub const END_MESSAGE: u32 = 200010;
/// Largest drafter block (anchor + 7 drafts = 8 rows). Drafters never propose more.
pub const MAX_WIDTH: usize = 7;
/// Task copy-chain-15: largest copy chain (anchor + 15 copies = 16 rows, the verify transaction's limit
/// session::MAX_DRAFTS). Chains above MAX_WIDTH are only proposed under the streak rule (copy_prop::Streak).
pub const MAX_COPY: usize = crate::session::MAX_DRAFTS;

/// Phase of the next anchor after `ids`: 0 template / other, 1 thinking, 2 answer. Same rule as dspark_loop's
/// `phase_after` (content_thinking -> 1, content_text -> 2), plus end_message -> 0 when `close` is set.
pub fn phase_after(mut ph: u8, ids: &[u32], close: bool) -> u8 {
    for &t in ids {
        if t == THINK { ph = 1 } else if t == TEXT { ph = 2 } else if close && t == END_MESSAGE { ph = 0 }
    }
    ph
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drafter { DSpark, DFlash2 }

/// Resolve an explicit or locally installed DFlash 2 checkpoint; the loader validates its digest.
pub fn dflash2_path(explicit: Option<&Path>) -> Option<PathBuf> {
    explicit.map(Path::to_path_buf).or_else(|| std::env::var_os("CHAT_DFLASH2").map(PathBuf::from))
        .or_else(|| std::env::var_os("WS").map(|ws| PathBuf::from(ws).join("weights/dflash2/model.safetensors")))
}

/// Default neural proposals per round, reevaluated at the live target KV frontier.
pub fn default_width_for(kv_n: u64) -> usize {
    if kv_n < crate::fwd::LONG_KV_FRONTIER { 3 } else { 5 }
}

impl Default for Drafter {
    fn default() -> Self { Self::DFlash2 }
}

impl Drafter {
    pub fn name(self) -> &'static str {
        match self { Drafter::DSpark => "dspark", Drafter::DFlash2 => "dflash2" }
    }
    pub fn parse(s: &str) -> Option<Drafter> {
        match s { "dspark" => Some(Drafter::DSpark), "dflash2" => Some(Drafter::DFlash2), _ => None }
    }
    /// Width for an empty session, retained for callers without a KV frontier.
    pub fn default_width(self) -> usize {
        default_width_for(0)
    }
}

/// The shipped DSpark draft: context (taps -> 3 draft layers' K / V rings), query (one anchor -> 7 query rows), readout
/// (rows -> proposals and their q rows on the device).
pub struct DSparkDraft { pub ctx: DSparkContext, pub query: DSparkQuery, pub readout: DSparkReadout, pub window: usize }

impl DSparkDraft {
    /// `window`: keys of the global draft layer's ring (draft-context-window: 65,536 = whole context up to 64k, the last
    /// 16,384 beyond; 16,384 = the last 16,384 always). `max_rows`: largest feature append (the engine's t_max).
    pub fn load(eng: &Engine, snapshot: &Path, folded: &Path, fold_sha256: &str, window: usize, max_rows: usize) -> Result<Self, String> {
        let mut query = DSparkQuery::load_with_window(eng, WFmt::from_env()?, window)?;
        query.allow_partial_history = true;
        crate::util::start_mark("dspark: query");
        let ctx = DSparkContext::load(snapshot, ContextConfig { global_window: window, max_rows })?;
        crate::util::start_mark("dspark: context");
        let readout = DSparkReadout::load_with_gpu_sampler(snapshot, folded, fold_sha256)?;
        crate::util::start_mark("dspark: readout");
        Ok(DSparkDraft { ctx, query, readout, window })
    }
    /// Device bytes owned by the draft (weights, rings, staging, scratch).
    pub fn device_bytes(&self) -> usize {
        self.ctx.stats().device_buffer_bytes + self.query.weight_bytes() + self.query.scratch_bytes() + self.readout.gpu_buffer_bytes()
    }
}

/// The drafters a process keeps resident plus the shared exact device verifier. Every committed target row is fed
/// to every loaded drafter, so the active one can change between replies without a cold draft context.
pub struct Drafters { pub dspark: Option<DSparkDraft>, pub dflash2: Option<DFlash2>, pub ver: DeviceVerifier,
    /// task copy-proposer-e2e: the copy proposal (None = off, the default; see `Copier`)
    pub copy: Option<Copier> }

/// Task copy-proposer-e2e: the copy proposal of a round. When the session log's longest suffix match (>= rule.k tokens,
/// copy_prop.rs) has a continuation longer than the drafter's chain this round, that continuation (<= rule.l tokens)
/// is verified with one-hot q rows by the same exact verifier and no draft runs. The index follows the session log
/// (appends and rollbacks); a stale index only changes what is proposed, never the output distribution.
pub struct Copier { pub rule: CopyRule, pub idx: SuffixIndex, pub q: OneHotQ, pub cpu_ns: u128,
    /// task copy-chain-15: chains of up to streak.max after a fully accepted copy round on the same source alignment
    /// (None = off, the default: chains <= rule.l as before)
    pub streak: Option<Streak>,
    /// the last proposed chain's (log length, source start, length), for `observe`
    proposed: Option<(usize, usize, usize)> }

impl Copier {
    /// `capacity`: expected log length (sizes the hash head table only). Allocates rule.l one-hot rows on the device
    /// (rule.l x 800 KB), so a chat server creates it while its drafter pool is installed.
    pub fn new(rule: CopyRule, capacity: usize) -> Result<Self, String> {
        Self::with_streak(rule, capacity, 0)
    }
    /// Task copy-chain-15: `streak_max` > rule.l turns the streak rule on (chains of up to streak_max <= MAX_COPY after
    /// a fully accepted copy round on the same alignment, rule.l otherwise); 0 = off. One-hot rows: max(rule.l, streak_max).
    pub fn with_streak(rule: CopyRule, capacity: usize, streak_max: usize) -> Result<Self, String> {
        if rule.l == 0 || rule.l > MAX_WIDTH || rule.k == 0 { return Err(format!("copy rule {rule:?}: need 1 <= L <= {MAX_WIDTH}, K >= 1")); }
        if streak_max != 0 && (streak_max <= rule.l || streak_max > MAX_COPY) {
            return Err(format!("copy streak {streak_max}: need L < streak <= {MAX_COPY} (or 0 = off)"));
        }
        let streak = (streak_max > 0).then(|| Streak::new(rule.l, streak_max));
        Ok(Copier { rule, idx: SuffixIndex::new(rule.k, capacity, 64), q: OneHotQ::new(rule.l.max(streak_max))?, cpu_ns: 0, streak, proposed: None })
    }
    /// The chain to verify this round, if any: sync the index to `log`, match, keep it only if longer than `width`.
    /// rule.l may be lowered after creation (0 = off: no index work at all; it catches up when turned on again).
    pub fn propose(&mut self, log: &[u32], l: usize, width: usize) -> Option<(usize, Vec<u32>)> {
        if self.rule.l == 0 { return None; }
        let t = Instant::now();
        self.idx.sync(log);
        let r = match self.streak {
            None => self.idx.propose(l.min(self.rule.l)).map(|(k, c)| (k, c.to_vec())),
            // the streak's base follows rule.l (lowered at run time by the chat's `copy L`), its maximum stays
            Some(ref mut st) => {
                st.set_base(self.rule.l);
                let st = *st;
                let n = log.len();
                let r = self.idx.propose_src(l.min(st.ask())).map(|(k, s, c)| (k, s, c[..st.cap(n, s, c.len())].to_vec()));
                self.proposed = r.as_ref().map(|(_, s, c)| (n, *s, c.len()));
                r.map(|(k, _, c)| (k, c))
            }
        }.filter(|(_, c)| c.len() > width);
        self.cpu_ns += t.elapsed().as_nanos();
        r
    }
    /// Task copy-chain-15: record a round's outcome for the streak rule (no-op when it is off). `n` = log length at the
    /// round start, `copied` = the round verified the chain `propose` returned at that length (false: drafter / plain).
    pub fn observe(&mut self, n: usize, copied: bool, accepted: usize, emitted: usize) {
        let Some(st) = self.streak.as_mut() else { return };
        let src = match (copied, self.proposed.take()) {
            (true, Some((m, s, len))) if m == n => Some((s, len)),
            _ => None,
        };
        st.observe(n, src, accepted, emitted);
    }
}

impl Drafters {
    pub fn new(dspark: Option<DSparkDraft>, dflash2: Option<DFlash2>) -> Result<Self, String> {
        Ok(Drafters { dspark, dflash2, ver: DeviceVerifier::load()?, copy: None })
    }
    pub fn has(&self, d: Drafter) -> bool {
        match d { Drafter::DSpark => self.dspark.is_some(), Drafter::DFlash2 => self.dflash2.is_some() }
    }
    pub fn any(&self) -> bool { self.dspark.is_some() || self.dflash2.is_some() }
    /// History rows the loaded drafters can use: feeding more than this per append is wasted (rings keep the last
    /// rows only). 0 with nothing loaded.
    pub fn history_rows(&self) -> usize {
        self.dspark.as_ref().map_or(0, |d| d.window).max(if self.dflash2.is_some() { crate::dflash2::WINDOW } else { 0 })
    }
    /// Forget the draft history; the next feed starts it at `position` (a restore or a gap in the taps).
    pub fn reset_empty(&mut self, position: u64) -> Result<(), String> {
        if let Some(d) = self.dspark.as_mut() { d.ctx.reset_empty(position)?; }
        if let Some(d) = self.dflash2.as_mut() { d.reset_empty(position)?; }
        Ok(())
    }
    /// Commit `rows` tapped target rows to every loaded drafter. A drafter whose cursor is not at the rows' start (rows
    /// forwarded without taps in between) restarts its history there: COLD history, never fabricated.
    pub fn feed(&mut self, f: &DSparkFeatureRows<'_>, rows: usize) -> Result<(), String> {
        if rows == 0 { return Ok(()); }
        if let Some(d) = self.dspark.as_mut() {
            if d.ctx.stats().cursor != f.start_position() { d.ctx.reset_empty(f.start_position())?; }
            d.ctx.append(f, rows)?;
        }
        if let Some(d) = self.dflash2.as_mut() {
            if d.cursor() != f.start_position() { d.reset_empty(f.start_position())?; }
            d.append(f, rows)?;
        }
        Ok(())
    }
    /// Whether `d` can propose at the target frontier `n` (loaded, history up to n).
    pub fn ready(&self, d: Drafter, n: u64) -> bool {
        match d {
            Drafter::DSpark => self.dspark.as_ref().is_some_and(|x| x.ctx.stats().cursor == n && x.ctx.view().is_ok()),
            Drafter::DFlash2 => self.dflash2.as_ref().is_some_and(|x| x.cursor() == n),
        }
    }
    pub fn device_bytes(&self, d: Drafter) -> usize {
        match d {
            Drafter::DSpark => self.dspark.as_ref().map_or(0, DSparkDraft::device_bytes),
            Drafter::DFlash2 => self.dflash2.as_ref().map_or(0, |x| x.weight_bytes() + x.state_bytes()),
        }
    }
}

/// What one round did. `submitted` drafts went to the verifier, `verified` of them were compared before a stop,
/// `accepted` were kept; `emitted` = accepted drafts + the bonus / correction token (the new anchor is its last).
#[derive(Clone, Debug, Default)]
pub struct Round {
    pub emitted: Vec<u32>,
    pub submitted: usize,
    pub verified: usize,
    pub accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    /// 0 speculative, 1 plain step through the verify path (k = 0, taps kept), 2 plain Session::generate (no taps),
    /// 3 copy round (task copy-proposer-e2e: one-hot q chain from the session log, no draft)
    pub kind: u8,
    /// copy rounds: the suffix match length that chose the chain (0 otherwise)
    pub copy_k: usize,
}

/// Taps of the committed rows of a verify step, borrowed from the engine until the drafters consumed them.
pub type Verified<'a> = (VerifiedBlock, Option<DSparkFeatureRows<'a>>, f64, f64);

/// One DSpark round on its parts (dspark_loop's default device-verify branch, moved here): context view -> query rows ->
/// readout proposal on the device -> one exact verify step capturing taps. Returns the block, the taps of its
/// committed rows (the caller feeds them to its draft contexts), draft ms (host, until the ids are back) and verify ms.
pub fn dspark_draft_verify<'a>(session: &mut Session, eng: &'a mut Engine, ctx: &DSparkContext, query: &mut DSparkQuery,
    readout: &mut DSparkReadout, ver: &DeviceVerifier, anchor: u32, steps: usize, left: usize, stop: &[u32], seed: u64)
    -> Result<Verified<'a>, String> {
    let t = Instant::now();
    let prop = eng.with_draft_alias_swap(|target| {
        let view = ctx.view()?;
        let qrows = query.run(target, &view, anchor)?;
        readout.propose_device(target, &qrows, &view, seed, steps)
    })?;
    let dms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (block, f) = session.verify_sampled_block_device(eng, ver, &prop.ids, prop.q_rows, prop.ids_ptr, left, stop, seed, true)?;
    Ok((block, f, dms, t.elapsed().as_secs_f64() * 1e3))
}

/// One DFlash 2 round (task dflash2-engine's branch of dspark_loop, moved here): propose, then the shared exact device
/// verifier. Same return as `dspark_draft_verify`.
pub fn dflash2_draft_verify<'a>(session: &mut Session, eng: &'a mut Engine, x: &mut DFlash2, ver: &DeviceVerifier,
    anchor: u32, steps: usize, left: usize, stop: &[u32], seed: u64) -> Result<Verified<'a>, String> {
    let t = Instant::now();
    let prop = eng.with_draft_alias_swap(|target| x.propose(target, anchor, seed, steps))?;
    let dms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (block, f) = session.verify_sampled_block_device(eng, ver, &prop.ids, prop.q_rows, prop.ids_ptr, left, stop, seed, true)?;
    Ok((block, f, dms, t.elapsed().as_secs_f64() * 1e3))
}

/// Draft `steps` ids with `which` at the frontier and verify them in one exact target step; commit the taps to every
/// loaded drafter. The draft must be ready (`Drafters::ready`).
pub fn draft_verify(session: &mut Session, eng: &mut Engine, d: &mut Drafters, which: Drafter, anchor: u32, steps: usize,
    left: usize, stop: &[u32], seed: u64) -> Result<Round, String> {
    let (block, f, dms, vms) = match which {
        Drafter::DSpark => {
            let x = d.dspark.as_mut().ok_or("DSpark is not loaded")?;
            dspark_draft_verify(session, eng, &x.ctx, &mut x.query, &mut x.readout, &d.ver, anchor, steps, left, stop, seed)?
        }
        Drafter::DFlash2 => {
            let x = d.dflash2.as_mut().ok_or("DFlash 2 is not loaded")?;
            dflash2_draft_verify(session, eng, x, &d.ver, anchor, steps, left, stop, seed)?
        }
    };
    let f = f.ok_or("missing committed verification taps")?;
    let rows = block.emitted.len();
    d.feed(&f, rows)?;
    drop(f);
    Ok(Round { submitted: block.submitted_draft_tokens, verified: block.verified_draft_tokens, accepted: block.accepted_draft_tokens,
        emitted: block.emitted, draft_ms: dms, verify_ms: vms, kind: 0, copy_k: 0 })
}

/// One plain step through the verify path (no drafts, the bonus draw on the device), keeping the taps so the drafters
/// stay current. Used while a draft history is COLD.
pub fn plain_verify_step(session: &mut Session, eng: &mut Engine, d: &mut Drafters, left: usize, stop: &[u32], seed: u64) -> Result<Round, String> {
    let t = Instant::now();
    let (block, f) = session.verify_sampled_block_device(eng, &d.ver, &[], 0, 0, left, stop, seed, true)?;
    let vms = t.elapsed().as_secs_f64() * 1e3;
    let f = f.ok_or("missing plain-step taps")?;
    d.feed(&f, block.emitted.len())?;
    drop(f);
    Ok(Round { emitted: block.emitted, verify_ms: vms, kind: 1, ..Default::default() })
}

/// One round of the chat loop at the frontier, `left` >= 1 tokens still allowed:
/// - no room for an 8-row block: one plain sampled token (Session::generate, no taps);
/// - `which` not ready (COLD history) or a single token left: a plain verify-path step (taps kept, so the draft history
///   stays contiguous into the next turn; dspark_loop takes Session::generate for the last token instead);
/// - otherwise draft min(width, left - 1) ids and verify them.
pub fn round(session: &mut Session, eng: &mut Engine, d: &mut Drafters, which: Drafter, width: usize, left: usize,
    stop: &[u32], seed: u64) -> Result<Round, String> {
    let pos = eng.kv.n;
    if left == 0 { return Err("round with no token left".into()); }
    if left < 2 { return plain_verify_step(session, eng, d, left, stop, seed); }
    if pos + 8 > eng.cfg.capacity {
        let t = Instant::now();
        let (rest, _) = session.generate(eng, 1, Sampling::Temperature { t: 1.0, seed }, stop)?;
        return Ok(Round { emitted: rest, verify_ms: t.elapsed().as_secs_f64() * 1e3, kind: 2, ..Default::default() });
    }
    if !d.ready(which, pos) { return plain_verify_step(session, eng, d, left, stop, seed); }
    let anchor = *session.tokens.last().ok_or("empty session")?;
    let steps = width.clamp(1, MAX_WIDTH).min(left - 1);
    let n = session.tokens.len();
    if let Some(mut c) = d.copy.take() {
        let r = match c.propose(&session.tokens, left - 1, steps) {
            Some((k, chain)) => copy_verify(session, eng, d, &mut c, &chain, k, left, stop, seed).map(Some),
            None => Ok(None),
        };
        if let Ok(Some(r)) = &r { c.observe(n, true, r.accepted, r.emitted.len()); }
        d.copy = Some(c);
        if let Some(r) = r? { return Ok(r); }
    }
    let r = draft_verify(session, eng, d, which, anchor, steps, left, stop, seed)?;
    if let Some(c) = d.copy.as_mut() { c.observe(n, false, r.accepted, r.emitted.len()); }
    Ok(r)
}

/// Task copy-proposer-e2e: verify a copied chain with one-hot q rows through the existing exact device verifier (the
/// same transaction as a drafted round); the committed taps go to every loaded drafter.
#[allow(clippy::too_many_arguments)]
pub fn copy_verify(session: &mut Session, eng: &mut Engine, d: &mut Drafters, c: &mut Copier, chain: &[u32], k: usize,
    left: usize, stop: &[u32], seed: u64) -> Result<Round, String> {
    let t = Instant::now();
    let (q, ids) = c.q.write(chain)?;
    let dms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (block, f) = session.verify_sampled_block_device(eng, &d.ver, chain, q, ids, left, stop, seed, true)?;
    let vms = t.elapsed().as_secs_f64() * 1e3;
    let f = f.ok_or("missing committed verification taps")?;
    d.feed(&f, block.emitted.len())?;
    drop(f);
    Ok(Round { submitted: block.submitted_draft_tokens, verified: block.verified_draft_tokens, accepted: block.accepted_draft_tokens,
        emitted: block.emitted, draft_ms: dms, verify_ms: vms, kind: 3, copy_k: k })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_follows_template_tokens() {
        assert_eq!(phase_after(0, &[200001, THINK, 5, 6], true), 1);
        assert_eq!(phase_after(1, &[7, END_MESSAGE], true), 0);
        assert_eq!(phase_after(1, &[7, END_MESSAGE], false), 1); // dspark_loop's rule keeps the phase until text
        assert_eq!(phase_after(0, &[THINK, 1, END_MESSAGE, 200001, TEXT, 9], true), 2);
    }

    #[test]
    fn default_width_tracks_the_live_kv_frontier() {
        let frontiers = [0, 699_999, 700_000, 700_001, 1_048_576, 4096, 966_000];
        assert_eq!(frontiers.map(default_width_for), [3, 3, 5, 5, 5, 3, 5]);
    }

    #[test]
    fn drafter_names_and_widths() {
        for d in [Drafter::DSpark, Drafter::DFlash2] {
            assert_eq!(Drafter::parse(d.name()), Some(d));
            assert!((1..=MAX_WIDTH).contains(&d.default_width()));
        }
        assert_eq!(Drafter::parse("none"), None);
    }
}
