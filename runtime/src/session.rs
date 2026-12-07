//! Session operations of serving-engine/docs/session.md on top of the engine: a token log with an
//! optional pending (emitted, not yet forwarded) token, append / generate / truncate / snapshot /
//! restore, and receipts. Text in and out is the caller's (the engine is token-only).

use crate::arena::NoEviction;
use crate::fwd::{DSparkFeatureRows, Engine, SnapshotPolicy, LOGIT_ROWS, VOCAB};
use crate::kv::{KvError, Placement, Snapshot};
use crate::arena::NoMoveError;
use std::time::Instant;

/// The native model's position limit; arena extents may reserve more physical rows.
const MODEL_CONTEXT_TOKENS: u64 = 1_048_576;

/// Validate the entire requested operation before forwarding even a pending token.
/// The log includes emitted but not yet computed tokens, so pending tokens are counted once.
fn check_capacity(token_log_len: usize, additional: usize, configured: u64) -> Result<(), String> {
    let limit = configured.min(MODEL_CONTEXT_TOKENS);
    let total = token_log_len.checked_add(additional)
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| "CAPACITY_EXCEEDED: token reservation overflow".to_string())?;
    if total > limit {
        return Err(format!("CAPACITY_EXCEEDED: {token_log_len} logged + {additional} reserved exceeds {limit}"));
    }
    Ok(())
}

/// A score request observes only the final real forward. The normal empty append still
/// succeeds without running the output head or changing the selected logits row.
fn append_tail_width(total: usize, chunk: usize, requested: Option<usize>) -> Result<usize, String> {
    if chunk == 0 { return Err("append chunk size must be positive".into()); }
    let Some(rows) = requested else { return Ok(1); };
    let final_chunk = total.checked_sub(1).map_or(0, |last| last % chunk + 1);
    if rows == 0 || rows > LOGIT_ROWS || rows > final_chunk {
        return Err(format!("scored tail requires 1..={LOGIT_ROWS} rows within final append chunk of {final_chunk}"));
    }
    Ok(rows)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    Greedy,
    /// Full-vocabulary Gumbel-max at positive temperature, keyed by seed and position.
    /// A temperature of zero selects the greedy policy.
    Temperature { t: f32, seed: u64 },
}

impl Sampling {
    /// Retain the original explicit-temperature CLI seed when callers omit a seed.
    pub const DEFAULT_SEED: u64 = 1;
    pub const DEFAULT_TEMPERATURE: f32 = 1.0;

    /// Check the policy before any forward or mutation, including a pending-token flush.
    pub fn validated(self) -> Result<Self, String> {
        match self {
            Self::Temperature { t, .. } if !t.is_finite() || t < 0.0 => {
                Err("temperature must be finite and nonnegative".into())
            }
            Self::Temperature { t: 0.0, .. } => Ok(Self::Greedy),
            policy => Ok(policy),
        }
    }
}

impl Default for Sampling {
    fn default() -> Self {
        Self::Temperature { t: Self::DEFAULT_TEMPERATURE, seed: Self::DEFAULT_SEED }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Receipt {
    pub op: &'static str,
    pub revision: u64,
    pub token_log_len: usize,
    pub computed_len: u64,
    pub pending_token_count: usize,
    pub newly_computed_tokens: u64,
    pub restore_source: &'static str,
    pub output_head_recomputations: u64,
    pub state_copy_bytes: u64,
    pub tail_cow_bytes: u64,
    pub wall_ms: f64,
    /// Physical slot allocations relocated at operation boundaries (not allocation units).
    pub slots_moved: u64,
    /// Actual cached expert copies invalidated/evicted by boundary repair. This includes all
    /// cached copies when the current manager invalidates the pool; not synthetic slot owners.
    pub experts_evicted: u64,
    pub snapshot_placement: Option<Placement>,
    pub snapshot_fallback_reason: Option<NoMoveError>,
}

/// A single target verification call. The receipt counts every target input row,
/// including rejected proposals. The last emitted token stays pending.
#[derive(Debug)]
pub struct VerifiedBlock {
    pub emitted: Vec<u32>,
    pub submitted_draft_tokens: usize,
    pub verified_draft_tokens: usize,
    pub accepted_draft_tokens: usize,
    pub receipt: Receipt,
}

fn accepted_prefix(draft: &[u32], targets: &[u32], stop: &[u32]) -> (usize, usize) {
    debug_assert_eq!(targets.len(), draft.len() + 1);
    for (i, (&proposal, &target)) in draft.iter().zip(targets).enumerate() {
        if proposal != target {
            return (i, i + 1);
        }
        if stop.contains(&target) {
            return (i + 1, i + 1);
        }
    }
    (draft.len(), draft.len() + 1)
}

/// Optional research T=1 rejection sampling with the actual proposal distribution.
pub mod sampled_verify;

/// Largest draft block of one verify transaction (anchor + 15 drafts = 16 target rows = fwd::LOGIT_ROWS); task
/// copy-chain-15 (was 7). Drafters still propose at most 7 (spec_loop::MAX_WIDTH); only copy chains use 8..15.
pub const MAX_DRAFTS: usize = 15;
const _: () = assert!(MAX_DRAFTS + 1 <= LOGIT_ROWS);
#[cfg(feature = "dspark")]
const _: () = assert!(MAX_DRAFTS == crate::dspark_verify::MAXK);

enum VerifyKind {
    Greedy,
    TeacherForced,
    Sampled,
    #[cfg(feature = "dspark")]
    SampledWithTail(crate::dspark_verify::DecisionTail),
}

struct VerifyChoice {
    accepted: usize,
    len: usize,
    tokens: [u32; MAX_DRAFTS + 1],
}

pub struct Session {
    pub tokens: Vec<u32>,
    pub revision: u64,
    snaps: Vec<Option<(Snapshot, Vec<u32>)>>,
    #[cfg(feature = "joint-checkpoint")]
    checkpoint_anchor: Option<(std::path::PathBuf, String, u64, u64)>,
    /// argmax of the logits for the next position (valid when `has_logits`)
    next_greedy: u32,
    has_logits: bool,
    /// Row in the last forward buffer that predicts the first uncomputed token.
    next_logit_row: usize,
}

fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

fn sample_logits(row: &[f32], t: f32, seed: u64, pos: usize) -> u32 {
    let key = mix(seed, pos as u64);
    let mut best = (f64::NEG_INFINITY, 0u32);
    for (i, &v) in row.iter().enumerate() {
        let u = ((mix(key, i as u64) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        // The upper midpoint can round to exactly one. Keep both Gumbel logarithms finite.
        let u = u.min(1.0 - f64::EPSILON / 2.0);
        let score = v as f64 / t as f64 - (-u.ln()).ln();
        if score > best.0 {
            best = (score, i as u32);
        }
    }
    best.1
}

impl Session {
    pub fn new(eng: &mut Engine) -> Result<Session, String> {
        eng.check_session_state()?;
        if let Err(e) = eng.kv.reset() { return Err(eng.poison_session_state(e)); }
        if let Err(e) = eng.on_session_reset() { return Err(eng.poison_session_state(e)); }
        crate::util::start_mark("session: new");
        Ok(Session { tokens: vec![], revision: 0, snaps: vec![], #[cfg(feature = "joint-checkpoint")] checkpoint_anchor: None, next_greedy: 0, has_logits: false, next_logit_row: 0 })
    }

    fn check_state(&self, eng: &Engine) -> Result<(),String> {
        eng.check_session_state()?;
        self.revision.checked_add(1).ok_or("session revision exhausted")?;
        eng.kv.epoch.checked_add(1).ok_or("state epoch exhausted")?;
        if self.tokens.len() < eng.kv.n as usize || self.tokens.len() > eng.kv.n as usize + 1 ||
            (eng.kv.n == 0 && !self.tokens.is_empty()) || (eng.kv.n > 0 && !self.has_logits) {
            return Err("INCOMPATIBLE_STATE: Session log/frontier/logits differ".into());
        }
        Ok(())
    }

    /// Persist the current target state, including its optional uncomputed output token.
    pub fn save_image(&mut self, eng: &mut Engine, path: &std::path::Path)
        -> Result<crate::session_image::ImageReceipt,String> {
        self.check_state(eng)?;
        eng.save_session_image(path,&self.tokens,self.revision)
    }

    #[cfg(feature = "joint-checkpoint")]
    pub fn save_checkpoint(&mut self, eng: &mut Engine, name: &str, missing: crate::session_image::checkpoint::MissingPolicy)
        -> Result<crate::session_image::checkpoint::Receipt, String> {
        self.check_state(eng)?;
        let receipt = eng.save_joint_checkpoint(name, &self.tokens, self.revision, missing)?;
        self.checkpoint_anchor = Some((receipt.generation.clone(), receipt.canonical_manifest_sha256.clone(), self.revision, eng.kv.epoch));
        Ok(receipt)
    }

    /// Release the resident target after its current generation has been saved. The returned
    /// path can be passed to attach_image. Speculative state belongs to the caller.
    #[cfg(feature = "joint-checkpoint")]
    pub fn evict_checkpointed_target(&mut self, eng: &mut Engine) -> Result<std::path::PathBuf, String> {
        self.check_state(eng)?;
        let (path, digest, revision, epoch) = self.checkpoint_anchor.as_ref().ok_or("save a checkpoint before eviction")?;
        if self.revision != *revision || eng.kv.epoch != *epoch || self.snaps.iter().any(Option::is_some) {
            return Err("checkpoint eviction requires the saved revision with no live session snapshot".into());
        }
        eng.check_checkpoint_eviction(path, digest, &self.tokens, *revision)?;
        let path = path.clone();
        *self = Session::new(eng)?;
        eng.kv.elastic.release_free_kv();
        Ok(path)
    }

    /// Attach only to an empty session without in-process snapshot handles. No prefix forward.
    pub fn attach_image(&mut self, eng: &mut Engine, path: &std::path::Path)
        -> Result<crate::session_image::ImageReceipt,String> {
        self.check_state(eng)?;
        if !self.tokens.is_empty() || eng.kv.n != 0 || self.snaps.iter().any(Option::is_some) {
            return Err("INCOMPATIBLE_STATE: attach requires empty Session without snapshots".into());
        }
        let (tokens,revision,next,receipt) = eng.attach_session_image(path)?;
        self.tokens = tokens;
        self.revision = revision;
        self.next_greedy = next;
        self.next_logit_row = 0;
        self.has_logits = eng.kv.n > 0;
        Ok(receipt)
    }

    fn preflight_capacity(&self, configured: u64, additional: usize) -> Result<(), String> {
        check_capacity(self.tokens.len(), additional, configured)
    }

    fn receipt(&self, eng: &Engine, op: &'static str, t0: Instant) -> Receipt {
        Receipt {
            op,
            revision: self.revision,
            token_log_len: self.tokens.len(),
            computed_len: eng.kv.n,
            pending_token_count: self.tokens.len() - eng.kv.n as usize,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
            ..Default::default()
        }
    }

    /// Forward tokens after the computed cursor, in chunks of at most the engine's current t_max.
    fn forward(&mut self, eng: &mut Engine, toks: &[u32]) -> Result<(), String> {
        let mut pos = 0usize;
        while pos < toks.len() {
            let tm = eng.prepare_adaptive_chunk(toks.len() - pos)?;
            let end = (pos + tm).min(toks.len());
            let am = eng.forward(&toks[pos..end], 1, &mut None, &mut NoEviction)?;
            self.next_greedy = am[0];
            self.next_logit_row = 0;
            pos = end;
        }
        self.has_logits = !toks.is_empty() || self.has_logits;
        Ok(())
    }

    /// Publish each successful forward to the Session log immediately. The leading pending
    /// token, when present, is already logged. A partial operation advances revision once
    /// even when its only accepted row computed that pending token.
    #[cfg(test)]
    fn append_chunks(
        &mut self, start: usize, inputs: &[u32], chunk_size: usize, tail_rows: usize,
        forward: impl FnMut(&[u32], usize) -> Result<u32, String>,
    ) -> Result<(), (usize, String)> {
        self.append_chunks_dynamic(start, inputs, tail_rows, |_| Ok(chunk_size), forward)
    }

    fn append_chunks_dynamic(
        &mut self, start: usize, inputs: &[u32], tail_rows: usize,
        mut next_chunk_size: impl FnMut(usize) -> Result<usize, String>,
        mut forward: impl FnMut(&[u32], usize) -> Result<u32, String>,
    ) -> Result<(), (usize, String)> {
        let mut frontier = start;
        let mut pos = 0usize;
        while pos < inputs.len() {
            let cs = match next_chunk_size(inputs.len() - pos) {
                Ok(cs) => cs.max(1),
                Err(cause) => {
                    if frontier != start { self.revision += 1; }
                    return Err((frontier, cause));
                }
            };
            let end = (pos + cs).min(inputs.len());
            let chunk = &inputs[pos..end];
            let final_chunk = end == inputs.len();
            let rows = if final_chunk { tail_rows } else { 1 };
            let next = match forward(chunk, rows) {
                Ok(next) => next,
                Err(cause) => {
                    if frontier != start { self.revision += 1; }
                    return Err((frontier, cause));
                }
            };
            let already_logged = self.tokens.len() - frontier;
            self.tokens.extend_from_slice(&chunk[already_logged..]);
            frontier += chunk.len();
            pos = end;
            self.next_greedy = next;
            self.next_logit_row = rows - 1;
            self.has_logits = true;
        }
        self.revision += 1;
        Ok(())
    }

    fn recover_append_logits(
        &mut self, frontier: usize, may_have_overwritten: bool,
        refresh: impl FnOnce() -> Result<u32, String>,
    ) -> Result<(), String> {
        if frontier > 0 && may_have_overwritten {
            self.next_greedy = refresh()?;
            self.next_logit_row = 0;
        }
        Ok(())
    }

    pub fn append(&mut self, eng: &mut Engine, new: &[u32]) -> Result<Receipt, String> {
        self.append_with_tail(eng, new, None)
    }

    /// Append normally, retaining the complete logits of the last `rows` computed inputs
    /// from the final chunk. Read them via Engine::logits_host(rows) before another forward.
    pub fn append_scored_tail(&mut self, eng: &mut Engine, new: &[u32], rows: usize) -> Result<Receipt, String> {
        self.append_with_tail(eng, new, Some(rows))
    }

    /// Append at most one native chunk, capturing its four target features during the
    /// original forward. The chunk includes any already logged pending token. Reserve
    /// feature capacity explicitly first; no allocation is added to ordinary append.
    /// Successful publication returns every newly computed input row, starting at the old
    /// computed cursor. An empty pending+new input returns None and otherwise follows the
    /// ordinary empty append receipt/revision behavior. A failed call exposes no view and
    /// uses the common append recovery/poison path. Cross-stream consumers must complete
    /// before releasing the view, as for verify_sampled_block_with_features.
    pub fn append_with_features<'a>(&mut self, eng: &'a mut Engine, new: &[u32])
        -> Result<(Receipt, Option<DSparkFeatureRows<'a>>), String> {
        self.append_capturing(eng, new, None, true)
    }

    fn append_with_tail(&mut self, eng: &mut Engine, new: &[u32], scored: Option<usize>) -> Result<Receipt, String> {
        self.append_capturing(eng, new, scored, false).map(|(receipt, _)| receipt)
    }

    fn append_capturing<'a>(&mut self, eng: &'a mut Engine, new: &[u32], scored: Option<usize>,
        capture_features: bool) -> Result<(Receipt, Option<DSparkFeatureRows<'a>>), String> {
        self.check_state(eng)?;
        self.preflight_capacity(eng.cfg.capacity, new.len())?;
        let t0 = Instant::now();
        let boundary_before = eng.boundary_stats();
        let n = eng.kv.n as usize;
        let original_len = self.tokens.len();
        let mut todo = self.tokens[n..].to_vec();
        todo.extend_from_slice(new);
        if todo.iter().any(|&id| id as usize >= VOCAB) {
            return Err(format!("token ID outside model vocabulary; append accepted_new_tokens=0 computed_len={n}"));
        }
        let chunk_size = eng.current_t_max();
        let tail_rows = append_tail_width(todo.len(), chunk_size, scored)?;
        if capture_features {
            if todo.len() > chunk_size { return Err("feature append requires pending plus new inputs to fit one native chunk".into()); }
            if !todo.is_empty() { eng.preflight_dspark_features(todo.len())?; }
            // Publication after the single successful forward must not allocate.
            self.tokens.try_reserve(new.len()).map_err(|e| format!("feature append token-log allocation: {e}"))?;
        }
        let eng_cell = std::cell::RefCell::new(eng);
        let result = self.append_chunks_dynamic(n, &todo, tail_rows, |remaining| {
            eng_cell.borrow_mut().prepare_adaptive_chunk(remaining)
        }, |chunk, rows| {
            let mut eng = eng_cell.borrow_mut();
            #[cfg(feature = "placement-bench")]
            if capacity_shape_trace() {
                eprintln!("CAPACITY_APPEND pos={} input_rows={} logit_rows={rows} features={capture_features}", eng.kv.n, chunk.len());
            }
            let output = if capture_features {
                eng.forward_with_dspark_features(chunk, rows, &mut NoEviction).map(|(ids, _)| ids)
            } else {
                eng.forward(chunk, rows, &mut None, &mut NoEviction)
            };
            output.map(|argmax| argmax[rows - 1])
        });
        let eng = eng_cell.into_inner();
        if let Err((frontier, cause)) = result {
            let accepted = self.tokens.len() - original_len;
            let diagnostic = format!("{cause}; append accepted_new_tokens={accepted} computed_len={frontier}");
            if eng.kv.n != frontier as u64 {
                return Err(eng.poison_session_state(format!(
                    "{diagnostic}; failed chunk changed the engine frontier to {}", eng.kv.n)));
            }
            // A cancelled late output-head submission can overwrite the previous row(s).
            // Early seal/allocation failures leave even a nonzero verification row intact.
            let recovered = self.recover_append_logits(frontier, eng.last_forward_may_write_logits,
                || eng.check_session_state().and_then(|_| eng.head_logits()));
            if let Err(e) = recovered {
                return Err(eng.poison_session_state(format!("{diagnostic}; could not restore boundary logits: {e}")));
            }
            return Err(diagnostic);
        }
        let op = if capture_features { "append_with_features" }
            else if scored.is_some() { "append_scored_tail" } else { "append" };
        let mut r = self.receipt(eng, op, t0);
        let boundary = eng.boundary_stats().since(boundary_before);
        r.slots_moved = boundary.slots_moved;
        r.experts_evicted = boundary.experts_evicted;
        r.newly_computed_tokens = todo.len() as u64;
        let features = (capture_features && !todo.is_empty())
            .then(|| eng.retained_dspark_features(n as u64, todo.len()));
        Ok((r, features))
    }

    fn sample(&self, eng: &Engine, s: Sampling, pos: usize) -> Result<u32, String> {
        #[cfg(feature = "placement-bench")]
        if capacity_shape_trace() {
            let logits = eng.logits_host(self.next_logit_row + 1)?;
            let row = &logits[self.next_logit_row * VOCAB..][..VOCAB];
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), std::mem::size_of_val(row))
            };
            let digest = crate::session_image::hash_parts(&[bytes])?;
            eprintln!("PLAIN_TARGET_DIGEST pos={pos} sha256={}", crate::session_image::hex(&digest));
        }
        match s {
            Sampling::Greedy => Ok(self.next_greedy),
            Sampling::Temperature { t, seed } => {
                // device sampler: same formula, one u32 back instead of the 800 KB logit row
                if let Some(tok) = eng.sample_device(self.next_logit_row, t, mix(seed, pos as u64))? {
                    if std::env::var_os("INKLING_CHECK_SAMPLE").is_some() {
                        let l = eng.logits_host(self.next_logit_row + 1)?;
                        let host = sample_logits(&l[self.next_logit_row * VOCAB..], t, seed, pos);
                        eprintln!("SAMPLE_CHECK pos {pos}: device {tok} host {host} {}", if tok == host { "equal" } else { "DIFFERENT" });
                    }
                    return Ok(tok);
                }
                let l = eng.logits_host(self.next_logit_row + 1)?;
                let row = &l[self.next_logit_row * VOCAB..];
                Ok(sample_logits(row, t, seed, pos))
            }
        }
    }

    /// Ordinary generation with the default full-vocabulary temperature and seed.
    pub fn generate_default(&mut self, eng: &mut Engine, max_new: usize, stop: &[u32]) -> Result<(Vec<u32>, Receipt), String> {
        self.generate(eng, max_new, Sampling::default(), stop)
    }

    /// Generate up to `max_new` tokens; the last emitted token stays pending (durable in the log,
    /// not yet forwarded). Reserve the full maximum against the exact configured/model limit,
    /// even when an EOS/stop token could terminate earlier. Rejection does not advance pending state.
    pub fn generate(&mut self, eng: &mut Engine, max_new: usize, sampling: Sampling, stop: &[u32]) -> Result<(Vec<u32>, Receipt), String> {
        let sampling = sampling.validated()?;
        self.check_state(eng)?;
        self.preflight_capacity(eng.cfg.capacity, max_new)?;
        let t0 = Instant::now();
        let boundary_before = eng.boundary_stats();
        let mut computed = 0u64;
        let n = eng.kv.n as usize;
        if self.tokens.len() > n {
            let p = self.tokens[n..].to_vec();
            self.forward(eng, &p)?;
            computed += p.len() as u64;
        }
        if !self.has_logits {
            return Err("empty session: append a prompt first".into());
        }
        let mut out = Vec::new();
        for i in 0..max_new {
            if i > 0 {
                let last = *self.tokens.last().unwrap();
                self.forward(eng, &[last])?;
                computed += 1;
            }
            let tok = self.sample(eng, sampling, self.tokens.len())?;
            out.push(tok);
            self.tokens.push(tok);
            if stop.contains(&tok) {
                break;
            }
        }
        self.revision += 1;
        let mut r = self.receipt(eng, "generate", t0);
        let boundary = eng.boundary_stats().since(boundary_before);
        r.slots_moved = boundary.slots_moved;
        r.experts_evicted = boundary.experts_evicted;
        r.newly_computed_tokens = computed;
        Ok((out, r))
    }

    /// Verify at most fifteen (MAX_DRAFTS) supplied greedy draft IDs after an already emitted pending token.
    /// `max_new` is the remaining output budget. The usable context, target chunk capacity,
    /// and each recurrent ring's rollback allowance can further shorten the block.
    /// Pass the model's EOS IDs in `stop`, as for generate. An already stopped anchor or
    /// a zero budget returns an empty receipt without consuming the pending token.
    pub fn verify_greedy_block(
        &mut self, eng: &mut Engine, draft: &[u32], max_new: usize, stop: &[u32],
    ) -> Result<VerifiedBlock, String> {
        self.verify_block_using(eng, draft, max_new, stop, "verify_greedy_block", VerifyKind::Greedy,
            |_, candidates, targets, _| {
                let (accepted, count) = accepted_prefix(candidates, targets, stop);
                let mut tokens = [0; MAX_DRAFTS + 1];
                tokens[..count].copy_from_slice(&targets[..count]);
                Ok(VerifyChoice { accepted, len: count, tokens })
            })
    }

    /// Shared target-forward / rollback / publication transaction. Sampled decisions may
    /// fail after reading logits, so reserve rollback for *all* input rows in that mode.
    fn verify_block_using<F>(
        &mut self, eng: &mut Engine, draft: &[u32], max_new: usize, stop: &[u32],
        op: &'static str, kind: VerifyKind, decide: F,
    ) -> Result<VerifiedBlock, String>
    where F: FnOnce(&Engine, &[u32], &[u32], usize) -> Result<VerifyChoice, String> {
        self.verify_block_capturing(eng, draft, max_new, stop, op, kind, false, decide)
            .map(|(verified, _)| verified)
    }

    /// Feature capture is opt-in and uses the same target forward and publication point.
    /// A successful view describes retained *input* rows, not the pending output token.
    fn verify_block_capturing<'a, F>(
        &mut self, eng: &'a mut Engine, draft: &[u32], max_new: usize, stop: &[u32],
        op: &'static str, kind: VerifyKind, capture_features: bool, decide: F,
    ) -> Result<(VerifiedBlock, Option<DSparkFeatureRows<'a>>), String>
    where F: FnOnce(&Engine, &[u32], &[u32], usize) -> Result<VerifyChoice, String> {
        let t0 = Instant::now();
        self.check_state(eng)?;
        if draft.len() > MAX_DRAFTS || draft.iter().any(|&id| id as usize >= VOCAB) {
            return Err("invalid draft: expected up to fifteen in-vocabulary tokens".into());
        }
        let n = eng.kv.n as usize;
        let anchor = *self.tokens.get(n).ok_or("verification requires a pending anchor token")?;
        if max_new == 0 || stop.contains(&anchor) {
            return Ok((VerifiedBlock {
                emitted: vec![], submitted_draft_tokens: draft.len(), verified_draft_tokens: 0,
                accepted_draft_tokens: 0, receipt: self.receipt(eng, op, t0),
            }, None));
        }
        let limit = eng.cfg.capacity.min(eng.kv.cfg.capacity).min(MODEL_CONTEXT_TOKENS);
        self.preflight_capacity(limit, 1)?;
        let rollback = eng.kv.kinds.iter().flat_map(|k| &k.rings)
            .map(|ring| ring.spec.extra as usize).min().unwrap_or(0);
        let rollback_width = rollback + usize::from(matches!(kind, VerifyKind::Greedy));
        let width = (1 + draft.len()).min(max_new).min(limit as usize - self.tokens.len())
            .min(eng.cfg.t_max as usize).min(rollback_width);
        if width == 0 {
            return Err("verification requires capacity and rollback for one target row".into());
        }
        if capture_features { eng.preflight_dspark_features(width)?; }
        // Do not grow the token log allocation after target mutation.
        self.tokens.try_reserve(width).map_err(|e| format!("verification token-log allocation: {e}"))?;
        let mut emitted = Vec::new();
        emitted.try_reserve_exact(width).map_err(|e| format!("verification output allocation: {e}"))?;
        let candidates = &draft[..width - 1];
        let mut block = Vec::with_capacity(width);
        block.push(anchor);
        block.extend_from_slice(candidates);
        let before = eng.boundary_stats();
        let forwarded = if !matches!(kind, VerifyKind::Greedy | VerifyKind::TeacherForced) {
            // Arm only after all no-op returns and preflight checks. A stopped or
            // rejected transaction must not leave a decision attached to the next append.
            #[cfg(feature = "dspark")]
            { eng.dspark_tail = match kind { VerifyKind::SampledWithTail(tail) => Some(tail), _ => None }; }
            eng.forward_sampled_verify(&block, capture_features, &mut NoEviction)
        } else if capture_features {
            // Drop the temporary all-input view before readback/truncation. Only this
            // transaction can reborrow the retained prefix after successful publication.
            eng.forward_with_dspark_features(&block, width, &mut NoEviction).map(|(ids, _)| ids)
        } else {
            eng.forward(&block, width, &mut None, &mut NoEviction)
        };
        let targets = match forwarded {
            Ok(targets) => targets,
            Err(cause) => {
                if eng.kv.n != n as u64 {
                    return Err(eng.poison_session_state(format!(
                        "{cause}; verification failed with changed target frontier"
                    )));
                }
                return Err(self.recover_verification_error(eng, n, cause, false));
            }
        };
        let decision = decide(eng, candidates, &targets, self.tokens.len())
            .and_then(|v| {
                if v.accepted > candidates.len() || v.len == 0 || v.len > width || v.len < v.accepted
                    || v.tokens[..v.len].iter().any(|&id| id as usize >= VOCAB)
                    || v.tokens[..v.accepted] != candidates[..v.accepted]
                    || !(v.len == v.accepted + 1 || (v.len == v.accepted
                        && stop.contains(&v.tokens[v.len - 1]))) {
                    return Err("invalid verification decision".into());
                }
                Ok(v)
            });
        let choice = match decision {
            Ok(v) => v,
            Err(e) => return Err(self.recover_verification_error(eng, n, e, true)),
        };
        let accepted = choice.accepted;
        emitted.extend_from_slice(&choice.tokens[..choice.len]);
        let emitted_count = emitted.len();
        // Each emitted token retains its predecessor input row; correction/bonus/EOS stays pending.
        if emitted_count < width {
            if let Err(e) = eng.kv.truncate((n + emitted_count) as u64) {
                return Err(eng.poison_session_state(format!("could not discard verification suffix: {e}")));
            }
        }
        // No fallible device work remains. Borrow only [old_n, new_n): the old anchor
        // plus accepted predecessor inputs; correction/bonus/EOS itself stays pending.
        let features = capture_features.then(|| eng.retained_dspark_features(n as u64, emitted_count));
        self.next_logit_row = emitted_count - 1;
        // A sampled correction is generally NOT the argmax of this retained distribution.
        self.next_greedy = targets[self.next_logit_row];
        self.tokens.extend_from_slice(&emitted);
        self.revision += 1;
        let mut receipt = self.receipt(eng, op, t0);
        receipt.newly_computed_tokens = width as u64;
        let boundary = eng.boundary_stats().since(before);
        receipt.slots_moved = boundary.slots_moved;
        receipt.experts_evicted = boundary.experts_evicted;
        Ok((VerifiedBlock {
            emitted, submitted_draft_tokens: draft.len(), verified_draft_tokens: candidates.len(),
            accepted_draft_tokens: accepted, receipt,
        }, features))
    }

    /// No emitted/log/revision mutation has happened. A successful forward can be undone
    /// within the reserved ring window; restore its old head distribution before returning.
    fn recover_verification_error(&mut self, eng: &mut Engine, n: usize, cause: String, advanced: bool) -> String {
        if advanced {
            if let Err(e) = eng.check_session_state().and_then(|_| eng.kv.truncate(n as u64)
                .map_err(|e| e.to_string())) {
                return eng.poison_session_state(format!("{cause}; verification rollback failed: {e}"));
            }
        }
        if eng.kv.n != n as u64 {
            return eng.poison_session_state(format!("{cause}; verification rollback changed frontier"));
        }
        match eng.check_session_state().and_then(|_| eng.head_logits()) {
            Ok(next) => { self.next_greedy = next; self.next_logit_row = 0; cause }
            Err(e) => eng.poison_session_state(format!("{cause}; could not restore pre-verification logits: {e}")),
        }
    }

    /// Keep tokens[..p]. Within the rings: no transformer work, the output head regenerates the
    /// next logits. Beyond them: NeedsReplay (restore a snapshot or replay instead).
    pub fn truncate(&mut self, eng: &mut Engine, p: usize) -> Result<Receipt, String> {
        self.check_state(eng)?;
        let t0 = Instant::now();
        let n = eng.kv.n as usize;
        let mut heads = 0;
        if p < n {
            let prev_far = eng.kv.far_rows();
            if let Err(e) = eng.kv.truncate(p as u64) {
                return Err(match e {
                    KvError::NeedsReplay { position } => format!("NEEDS_REPLAY at {position}: restore a snapshot or replay"),
                    KvError::Busy => "KV operation is busy".into(),
                    e => eng.poison_session_state(e.to_string()),
                });
            }
            let reset_hot = (p as u64) < prev_far || eng.kv.far_rows() < prev_far;
            if let Err(e) = eng.on_session_rewind(reset_hot) {
                return Err(eng.poison_session_state(e));
            }
            if p > 0 {
                self.next_greedy = eng.head_logits()?;
                self.next_logit_row = 0;
                heads = 1;
            } else {
                self.has_logits = false;
            }
        }
        self.tokens.truncate(p);
        self.revision += 1;
        let mut r = self.receipt(eng, "truncate", t0);
        r.output_head_recomputations = heads;
        r.restore_source = "ring";
        Ok(r)
    }

    /// Default snapshots keep resident expert owners unchanged and report host fallback.
    pub fn snapshot(&mut self, eng: &mut Engine) -> Result<(usize, Receipt), String> {
        self.snapshot_with_policy(eng, SnapshotPolicy::PreferGpu)
    }

    /// GpuReclaim is an explicit opt-in to evicting/moving the attached expert cache.
    pub fn snapshot_with_policy(&mut self, eng: &mut Engine, policy: SnapshotPolicy) -> Result<(usize, Receipt), String> {
        self.check_state(eng)?;
        let t0 = Instant::now();
        let c0 = eng.kv.counters.snapshot_copy_bytes;
        let outcome = eng.snapshot_state(policy)?;
        self.snaps.push(Some((outcome.snapshot, self.tokens.clone())));
        let mut r = self.receipt(eng, "snapshot", t0);
        r.state_copy_bytes = eng.kv.counters.snapshot_copy_bytes - c0;
        r.slots_moved = outcome.slots_moved;
        r.experts_evicted = outcome.experts_evicted;
        r.snapshot_placement = Some(outcome.actual_placement);
        r.snapshot_fallback_reason = outcome.fallback_reason;
        Ok((self.snaps.len() - 1, r))
    }

    pub fn restore(&mut self, eng: &mut Engine, id: usize) -> Result<Receipt, String> {
        self.check_state(eng)?;
        let t0 = Instant::now();
        let (c0, w0) = (eng.kv.counters.restore_copy_bytes, eng.kv.counters.cow_bytes);
        let (s, toks) = self.snaps.get(id).and_then(|x| x.as_ref()).ok_or("SNAPSHOT_NOT_FOUND")?;
        if let Err(e) = eng.kv.restore(s) { return Err(eng.poison_session_state(e.to_string())); }
        if let Err(e) = eng.on_session_rewind(true) { return Err(eng.poison_session_state(e)); }
        let next = if eng.kv.n > 0 { eng.head_logits()? } else { 0 };
        self.tokens = toks.clone();
        self.next_greedy = next;
        self.next_logit_row = 0;
        self.has_logits = eng.kv.n > 0;
        self.revision += 1;
        let mut r = self.receipt(eng, "restore", t0);
        r.restore_source = "snapshot";
        r.output_head_recomputations = (eng.kv.n > 0) as u64;
        r.state_copy_bytes = eng.kv.counters.restore_copy_bytes - c0;
        r.tail_cow_bytes = eng.kv.counters.cow_bytes - w0;
        Ok(r)
    }

    pub fn release(&mut self, eng: &Engine, id: usize) -> Result<(),String> {
        self.check_state(eng)?;
        if let Some(s) = self.snaps.get_mut(id) {
            *s = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_and_temperature_validation() {
        assert_eq!(Sampling::default(), Sampling::Temperature { t: 1.0, seed: 1 });
        for t in [0.0, -0.0] {
            assert_eq!(Sampling::Temperature { t, seed: 42 }.validated(), Ok(Sampling::Greedy));
        }
        for t in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -0.25] {
            assert!(Sampling::Temperature { t, seed: 42 }.validated().is_err());
        }
    }

    #[test]
    fn full_vocabulary_draws_replay_by_position() {
        let logits = [0.0; 128];
        let draw = |seed, pos| sample_logits(&logits, 1.0, seed, pos);
        let first: Vec<_> = (150..182).map(|pos| draw(1, pos)).collect();
        let replay: Vec<_> = (158..182).map(|pos| draw(1, pos)).collect();
        assert_eq!(first[8..], replay);
        assert!(first.iter().any(|&id| id >= 50));
        assert_ne!(first, (150..182).map(|pos| draw(42, pos)).collect::<Vec<_>>());

        // This seed's exact hash at position 0, vocabulary ID 0 hits the upper endpoint.
        let seed = 0x45bc_fa03_7187_caad;
        assert_eq!(mix(mix(seed, 0), 0), u64::MAX);
        assert_eq!(sample_logits(&[-1000.0, 0.0], 1.0, seed, 0), 1);
    }

    fn exceeded(logged: usize, additional: usize, configured: u64) {
        assert!(check_capacity(logged, additional, configured)
            .unwrap_err().starts_with("CAPACITY_EXCEEDED:"));
    }

    #[test]
    fn exact_model_boundary_allows_prompt_plus_full_generation_reserve() {
        assert!(check_capacity(1_048_512, 64, MODEL_CONTEXT_TOKENS).is_ok());
        assert!(check_capacity(0, 1_048_576, MODEL_CONTEXT_TOKENS).is_ok());
        assert!(check_capacity(1_048_576, 0, MODEL_CONTEXT_TOKENS).is_ok());
        exceeded(1_048_512, 65, MODEL_CONTEXT_TOKENS);
        exceeded(1_048_576, 1, MODEL_CONTEXT_TOKENS);
        exceeded(1_048_577, 0, MODEL_CONTEXT_TOKENS);
    }

    #[test]
    fn configured_bound_is_exact_and_never_rounded_to_an_extent() {
        assert!(check_capacity(4096, 1, 4097).is_ok());
        assert!(check_capacity(4097, 0, 4097).is_ok());
        exceeded(4096, 2, 4097);
        exceeded(4098, 0, 4097);
        assert!(check_capacity(0, 0, 0).is_ok());
        exceeded(0, 1, 0);
        assert!(check_capacity(1_048_512, 64, u64::MAX).is_ok());
        exceeded(1_048_576, 1, u64::MAX);
    }

    #[test]
    fn reservation_addition_never_wraps() {
        exceeded(usize::MAX, 1, u64::MAX);
        exceeded(1, usize::MAX, u64::MAX);
        exceeded(usize::MAX, usize::MAX, u64::MAX);
        exceeded(usize::MAX, 0, u64::MAX);
    }

    #[test]
    fn verification_counts_only_matching_drafts_and_keeps_one_pending_target() {
        let draft = [10, 11, 12, 13, 14, 15, 16];
        let all = [10, 11, 12, 13, 14, 15, 16, 17];
        for i in 0..draft.len() {
            let mut miss = all;
            miss[i] = 42;
            assert_eq!(accepted_prefix(&draft, &miss, &[]), (i, i + 1));
            assert_eq!(accepted_prefix(&draft, &miss, &[42]), (i, i + 1));
            assert_eq!(accepted_prefix(&draft, &all, &[all[i]]), (i + 1, i + 1));
        }
        assert_eq!(accepted_prefix(&draft, &all, &[17]), (7, 8));
        assert_eq!(accepted_prefix(&[], &[10], &[10]), (0, 1));
    }

    // Construct just the session metadata; no Engine, CUDA context or model is needed.
    fn pending_session() -> Session {
        Session { tokens: vec![11, 22, 33, 44], revision: 17, snaps: vec![None], #[cfg(feature = "joint-checkpoint")] checkpoint_anchor: None,
                  next_greedy: 55, has_logits: true, next_logit_row: 0 }
    }

    fn metadata(session: &Session) -> (Vec<u32>, u64, u32, bool, Vec<bool>) {
        (session.tokens.clone(), session.revision, session.next_greedy, session.has_logits,
         session.snaps.iter().map(Option::is_some).collect())
    }

    #[test]
    fn append_failure_keeps_exact_successful_input_prefix_and_retries_only_suffix() {
        let mut session = pending_session();
        session.next_logit_row = 5; // a verification frontier
        let mut reads = Vec::new();
        let input = [44, 50, 51, 52, 53, 54, 55];
        let (frontier, error) = session.append_chunks(3, &input, 2, 1, |chunk, _| {
            reads.push(chunk.to_vec());
            if reads.len() == 3 { Err("seal failed".into()) } else { Ok(chunk[1] + 1) }
        }).unwrap_err();
        assert_eq!((frontier, error.as_str()), (7, "seal failed"));
        assert_eq!(reads, [vec![44, 50], vec![51, 52], vec![53, 54]]);
        assert_eq!(session.tokens, [11, 22, 33, 44, 50, 51, 52]);
        assert_eq!((session.revision, session.next_greedy, session.next_logit_row), (18, 53, 0));
        assert!(session.has_logits);
        reads.clear();
        session.append_chunks(frontier, &input[4..], 2, 1, |chunk, _| {
            reads.push(chunk.to_vec());
            Ok(chunk.last().unwrap() + 1)
        }).unwrap();
        assert_eq!(reads, [vec![53, 54], vec![55]]);
        assert_eq!(session.tokens, [11, 22, 33, 44, 50, 51, 52, 53, 54, 55]);
        assert_eq!((session.revision, session.next_greedy), (19, 56));
    }

    #[test]
    fn append_first_failure_preserves_selected_row_and_pending_flush_counts_once() {
        let mut session = pending_session();
        session.next_logit_row = 3;
        let before = metadata(&session);
        let fail = session.append_chunks(3, &[44, 83], 1, 1, |_, _| Err("no allocation".into()));
        assert_eq!(fail, Err((3, "no allocation".into())));
        assert_eq!(metadata(&session), before);
        assert_eq!(session.next_logit_row, 3);

        let fail = session.append_chunks(3, &[44, 83], 1, 1, |chunk, _| match chunk {
            [44] => Ok(77),
            _ => Err("no allocation".into()),
        });
        assert_eq!(fail, Err((4, "no allocation".into())));
        assert_eq!(session.tokens, before.0);
        assert_eq!((session.revision, session.next_greedy, session.next_logit_row), (18, 77, 0));
        session.append_chunks(4, &[83], 1, 1, |chunk, _| {
            assert_eq!(chunk, [83]);
            Ok(84)
        }).unwrap();
        assert_eq!(session.tokens, [11, 22, 33, 44, 83]);
        assert_eq!((session.revision, session.next_greedy), (19, 84));
    }

    #[test]
    fn scored_tail_uses_only_final_chunk_and_preserves_its_last_distribution() {
        let mut session = pending_session();
        let input = [44, 51, 52, 53, 54, 55, 56]; // includes the pending anchor
        let width = append_tail_width(input.len(), 4, Some(3)).unwrap();
        let mut calls = Vec::new();
        session.append_chunks(3, &input, 4, width, |chunk, rows| {
            calls.push((chunk.to_vec(), rows));
            Ok(chunk.last().unwrap() + 1)
        }).unwrap();
        assert_eq!(calls, [(vec![44, 51, 52, 53], 1), (vec![54, 55, 56], 3)]);
        assert_eq!(session.tokens, [11, 22, 33, 44, 51, 52, 53, 54, 55, 56]);
        assert_eq!((session.next_greedy, session.next_logit_row, session.revision), (57, 2, 18));
        // Normal empty append retains the scored row for subsequent temperature sampling.
        session.append_chunks(10, &[], 4, append_tail_width(0, 4, None).unwrap(), |_, _|
            panic!("an empty append must not run the head")).unwrap();
        assert_eq!((session.next_greedy, session.next_logit_row, session.revision), (57, 2, 19));
    }

    #[test]
    fn scored_tail_preflights_exact_width_and_pending_row() {
        assert_eq!(append_tail_width(8, 8, Some(8)), Ok(8));
        assert_eq!(append_tail_width(1, 8, Some(1)), Ok(1)); // one pending, zero new IDs
        for (total, chunk, rows) in [(8, 8, 0), (0, 8, 1), (9, 8, 2),
                                     (16, 16, LOGIT_ROWS + 1), (8, 0, 1)] {
            assert!(append_tail_width(total, chunk, Some(rows)).is_err());
        }
    }

    #[test]
    fn append_repairs_only_an_overwritten_nonempty_frontier() {
        let mut session = pending_session();
        session.next_logit_row = 3;
        session.recover_append_logits(3, false, || panic!("early failure changed no logits")).unwrap();
        session.recover_append_logits(0, true, || panic!("empty state has no head row")).unwrap();
        assert_eq!((session.next_greedy, session.next_logit_row), (55, 3));
        let failed = session.recover_append_logits(3, true, || Err("head read failed".into()));
        assert_eq!(failed.unwrap_err(), "head read failed");
        assert_eq!((session.next_greedy, session.next_logit_row), (55, 3));
        session.recover_append_logits(3, true, || Ok(74)).unwrap();
        assert_eq!((session.next_greedy, session.next_logit_row), (74, 0));
    }

    #[test]
    fn pending_output_counts_against_reservation_without_metadata_changes() {
        let session = pending_session();
        let computed_len = 3u64;
        let before = metadata(&session);
        let sample_key = mix(123, session.tokens.len() as u64);
        assert_eq!(session.tokens.len() as u64 - computed_len, 1);
        // Using computed_len would incorrectly permit this operation. The durable log is full.
        assert!(check_capacity(computed_len as usize, 1, 4).is_ok());
        assert!(session.preflight_capacity(4, 1).unwrap_err().starts_with("CAPACITY_EXCEEDED:"));
        assert_eq!(metadata(&session), before);
        assert_eq!(mix(123, session.tokens.len() as u64), sample_key);
        assert_eq!(computed_len, 3);
        // With one extra slot, a pending token is not charged twice.
        assert!(session.preflight_capacity(5, 1).is_ok());
    }

    #[test]
    fn zero_new_tokens_passes_preflight_without_changing_existing_operation_semantics() {
        let session = pending_session();
        let before = metadata(&session);
        assert!(session.preflight_capacity(4, 0).is_ok());
        assert_eq!(metadata(&session), before);
        // The caller still runs its existing pending-token flush/logits/revision path on success.
        assert!(session.preflight_capacity(3, 0).is_err());
        assert_eq!(metadata(&session), before);
    }

    #[test]
    fn generation_reserves_whole_maximum_even_when_stop_could_arrive_early() {
        let session = pending_session();
        assert!(session.preflight_capacity(5, 1).is_ok());
        assert!(session.preflight_capacity(5, 64).is_err());
        // Stop tokens, sampling temperature and RNG seed do not weaken capacity admission.
        assert_eq!(session.tokens, [11, 22, 33, 44]);
        assert_eq!(session.revision, 17);
    }
}


#[cfg(feature = "placement-bench")]
fn capacity_shape_trace() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("INKLING_CAPACITY_TRACE").as_deref() == Ok("1"))
}
