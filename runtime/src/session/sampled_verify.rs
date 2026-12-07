//! Research-only full-vocabulary T=1 speculative sampling on the native target.
//!
//! Proposal rows must be the actual logits used to sample the supplied tokens, after
//! every proposal transform (including softcap/support masks), with no later temperature
//! or top-k change. The verifier cannot establish that provenance from tokens alone.
//! Arithmetic uses f64 host normalization and residuals, not a GPU throughput path.
//! The target's verification-shaped forward defines p; serial T=1 bit identity is not claimed.
use super::{mix, Session, VerifiedBlock, VerifyChoice, VerifyKind, MAX_DRAFTS};
use crate::fwd::{DSparkFeatureRows, Engine, VOCAB};
use std::fmt;

#[cfg(feature = "placement-bench")]
#[path = "verify_window.rs"]
mod verify_window;

// Disjoint random domains; no mutable proposal-round/draw counters. Keys include the
// absolute predicted-token position, not its index in a variable-width verification call.
const PROPOSE: u64 = 0x6472_6166_742d_7431;
const ACCEPT: u64 = 0x6163_6365_7074_7431;
const RESIDUAL: u64 = 0x7265_7369_642d_7431;
const BONUS: u64 = 0x626f_6e75_732d_7431;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbabilityError {
    Shape,
    InvalidLogit,
    EmptySupport,
    ZeroProposalProbability,
    EmptyResidual,
    PositionOverflow,
}
impl fmt::Display for ProbabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sampled verification probability error: {self:?}")
    }
}
impl std::error::Error for ProbabilityError {}

fn uniform(seed: u64, position: u64, domain: u64, token: u64) -> f64 {
    // 52-bit midpoints are representable and strictly inside (0,1), including extremes.
    let bits = mix(mix(mix(seed, domain), position), token) >> 12;
    (bits as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

fn row_max(row: &[f32]) -> Result<f64, ProbabilityError> {
    if row.is_empty() { return Err(ProbabilityError::Shape); }
    let mut max = f32::NEG_INFINITY;
    for &v in row {
        if v.is_nan() || v == f32::INFINITY { return Err(ProbabilityError::InvalidLogit); }
        max = max.max(v);
    }
    if max == f32::NEG_INFINITY { return Err(ProbabilityError::EmptySupport); }
    Ok(max as f64)
}

#[derive(Clone, Copy)]
struct Distribution<'a> {
    row: &'a [f32],
    max: f64,
    log_sum: f64,
}
impl<'a> Distribution<'a> {
    fn new(row: &'a [f32]) -> Result<Self, ProbabilityError> {
        let max = row_max(row)?;
        Ok(Self::with_max(row, max))
    }
    fn with_max(row: &'a [f32], max: f64) -> Self {
        let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
        // At least one finite maximum contributes 1; sum is bounded by vocabulary size.
        Self { row, max, log_sum: sum.ln() }
    }
    fn log_p(self, token: usize) -> f64 {
        // Do not form max+log_sum: that loses normalization for huge finite equal logits.
        (self.row[token] as f64 - self.max) - self.log_sum
    }
}

fn draw<F>(vocab: usize, seed: u64, position: u64, domain: u64, mut log_weight: F)
    -> Result<u32, ProbabilityError>
where F: FnMut(usize) -> f64 {
    let mut best = f64::NEG_INFINITY;
    let mut selected = None;
    for token in 0..vocab {
        let w = log_weight(token);
        if w == f64::NEG_INFINITY { continue; }
        if !w.is_finite() { return Err(ProbabilityError::InvalidLogit); }
        let u = uniform(seed, position, domain, token as u64);
        let score = w - (-u.ln()).ln();
        if score > best { best = score; selected = Some(token as u32); }
    }
    selected.ok_or(ProbabilityError::EmptyResidual)
}

fn residual_log_p(p: Distribution<'_>, q: Distribution<'_>, token: usize) -> f64 {
    let a = p.log_p(token);
    let b = q.log_p(token);
    if a <= b { return f64::NEG_INFINITY; }
    // log(exp(a)-exp(b)), stable even when p and q are nearly equal. q=0 is valid.
    a + (-(b - a).exp_m1()).ln()
}

/// Sample one proposal from exactly these transformed logits. Position is the absolute
/// index of the token being predicted. This uses a domain separate from verification.
/// Sequential DSpark callers must form each row after its preceding sampled token.
pub fn sample_proposal(logits: &[f32], seed: u64, position: u64) -> Result<u32, ProbabilityError> {
    if logits.len() != VOCAB { return Err(ProbabilityError::Shape); }
    let q = Distribution::new(logits)?;
    draw(VOCAB, seed, position, PROPOSE, |j| q.log_p(j))
}

fn validate_draft(ids: &[u32], logits: &[f32], vocab: usize) -> Result<[f64; MAX_DRAFTS], ProbabilityError> {
    if vocab == 0 || ids.len() > MAX_DRAFTS || ids.len().checked_mul(vocab) != Some(logits.len())
        || ids.iter().any(|&id| id as usize >= vocab) {
        return Err(ProbabilityError::Shape);
    }
    let mut maxima = [0.0; MAX_DRAFTS];
    for (i, (&id, row)) in ids.iter().zip(logits.chunks_exact(vocab)).enumerate() {
        maxima[i] = row_max(row)?;
        if row[id as usize] == f32::NEG_INFINITY { return Err(ProbabilityError::ZeroProposalProbability); }
    }
    Ok(maxima)
}

fn choose(
    proposals: &[u32], q_logits: &[f32], maxima: &[f64; MAX_DRAFTS], target: &[f32],
    vocab: usize, seed: u64, position: u64, stop: &[u32],
) -> Result<VerifyChoice, ProbabilityError> {
    if proposals.len() > MAX_DRAFTS || (proposals.len() + 1).checked_mul(vocab) != Some(target.len()) {
        return Err(ProbabilityError::Shape);
    }
    position.checked_add(proposals.len() as u64).ok_or(ProbabilityError::PositionOverflow)?;
    let mut choice = VerifyChoice { accepted: 0, len: 0, tokens: [0; MAX_DRAFTS + 1] };
    for (i, &id) in proposals.iter().enumerate() {
        let p = Distribution::new(&target[i*vocab..(i+1)*vocab])?;
        let q = Distribution::with_max(&q_logits[i*vocab..(i+1)*vocab], maxima[i]);
        let log_ratio = p.log_p(id as usize) - q.log_p(id as usize);
        if log_ratio >= 0.0 || uniform(seed, position+i as u64, ACCEPT, 0).ln() < log_ratio {
            choice.tokens[i] = id;
            choice.accepted += 1;
            choice.len += 1;
            if stop.contains(&id) { return Ok(choice); }
        } else {
            choice.tokens[i] = draw(vocab, seed, position+i as u64, RESIDUAL,
                                    |j| residual_log_p(p, q, j))?;
            choice.len += 1;
            return Ok(choice);
        }
    }
    let i = proposals.len();
    let p = Distribution::new(&target[i*vocab..(i+1)*vocab])?;
    choice.tokens[i] = draw(vocab, seed, position+i as u64, BONUS, |j| p.log_p(j))?;
    choice.len += 1;
    Ok(choice)
}

/// Task dspark-device-loop parity counters: (rounds compared, decisions that differ).
#[cfg(feature = "dspark")]
pub static DEVICE_PARITY: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
/// Randomized probability-integral transforms of every emitted token under its target row
/// (parity mode only): iid uniform on (0,1) iff the emitted tokens follow p exactly.
#[cfg(feature = "dspark")]
pub static DEVICE_PIT: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());
/// Wall time of the device decisions (enqueue + kernels + 80-byte readback), nanoseconds.
#[cfg(feature = "dspark")]
pub static DECIDE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "dspark")]
impl Session {
    /// Sampled verification decided on the device (task dspark-device-loop): the same rule as
    /// `verify_sampled_block`, with p = the verify forward's logits and q = the proposal rows the
    /// draft sampled from, both left on the device (`q_rows` = [draft.len(), VOCAB] f32 device
    /// pointer, `ids` = the draft ids on the device). Optional feature capture as in
    /// `verify_sampled_block_with_features`. With INKLING_DSPARK_PARITY=1 every decision is also
    /// computed by the host oracle from copied rows and differences are counted in DEVICE_PARITY.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_sampled_block_device<'a>(
        &mut self, eng: &'a mut Engine, verifier: &crate::dspark_verify::DeviceVerifier,
        draft: &[u32], q_rows: u64, ids: u64, max_new: usize, stop: &[u32], seed: u64, capture: bool,
    ) -> Result<(VerifiedBlock, Option<DSparkFeatureRows<'a>>), String> {
        if draft.len() > MAX_DRAFTS || draft.iter().any(|&id| id as usize >= VOCAB) {
            return Err(ProbabilityError::Shape.to_string());
        }
        #[cfg(feature = "placement-bench")]
        let _window = verify_window::Window::begin(eng.kv.n, draft.len() + 1);
        #[cfg(feature = "placement-bench")]
        eng.arm_route_traffic();
        let parity = std::env::var_os("INKLING_DSPARK_PARITY").is_some_and(|v| v == "1");
        // Default: the decision is fused into the verify forward (INKLING_DSPARK_FUSE=0: separate launch + sync).
        let fused = !std::env::var_os("INKLING_DSPARK_FUSE").is_some_and(|v| v == "0");
        let kind = if fused {
            VerifyKind::SampledWithTail(verifier.tail(eng.kv.n, q_rows, ids, seed, stop)?)
        } else { VerifyKind::Sampled };
        self.verify_block_capturing(eng, draft, max_new, stop, "verify_sampled_block_device",
            kind, capture, |engine, candidates, _, first_position| {
                let stream = engine.dspark_readout_head().1;
                let t0 = std::time::Instant::now();
                let d = if fused { verifier.read_done()? } else {
                    verifier.decide(stream, engine.dspark_logits_ptr(), q_rows, ids, candidates.len(), VOCAB,
                                    seed, first_position as u64, stop)?
                };
                DECIDE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if d.status != 0 { return Err(format!("device verification: {}", d.status_text())); }
                let choice = VerifyChoice { accepted: d.accepted, len: d.len, tokens: d.tokens };
                #[cfg(feature = "placement-bench")]
                {
                    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *TRACE.get_or_init(|| std::env::var("INKLING_TARGET_LOGIT_DIGEST").is_ok_and(|s| s == "1")) {
                        let rows = candidates.len()+1;
                        let logits = engine.logits_host(rows)?;
                        let bytes = unsafe {
                            std::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), std::mem::size_of_val(logits.as_slice()))
                        };
                        let digest = crate::session_image::hash_parts(&[bytes])?;
                        eprintln!("TARGET_DIGEST pos={first_position} rows={rows} sha256={} accepted={} emitted={:?}",
                                  crate::session_image::hex(&digest), choice.accepted, &choice.tokens[..choice.len]);
                    }
                }
                if parity {
                    let target = engine.logits_host(candidates.len() + 1)?;
                    let mut q = vec![0u8; candidates.len() * VOCAB * 4];
                    crate::cuda::memcpy_dtoh(&mut q, q_rows).map_err(|e| e.to_string())?;
                    let q: Vec<f32> = q.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let maxima = validate_draft(candidates, &q, VOCAB).map_err(|e| e.to_string())?;
                    let host = choose(candidates, &q, &maxima, &target, VOCAB, seed, first_position as u64, stop)
                        .map_err(|e| e.to_string())?;
                    let same = host.accepted == choice.accepted && host.len == choice.len
                        && host.tokens[..host.len] == choice.tokens[..choice.len];
                    {
                        let mut pit = DEVICE_PIT.lock().unwrap();
                        for (i, &x) in choice.tokens[..choice.len].iter().enumerate() {
                            let row = &target[i * VOCAB..(i + 1) * VOCAB];
                            let p = Distribution::new(row).map_err(|e| e.to_string())?;
                            let below: f64 = (0..x as usize).map(|j| p.log_p(j).exp()).sum();
                            let v = uniform(seed ^ 0x7069_745f_7465_7374, first_position as u64 + i as u64, 0x7069_74, 0);
                            // value + 2 * kind (0 accepted draft, 1 residual, 2 bonus), decoded by stats.py
                            let kind = if i < choice.accepted { 0.0 } else if i < candidates.len() { 1.0 } else { 2.0 };
                            pit.push(below + v * p.log_p(x as usize).exp() + 2.0 * kind);
                        }
                    }
                    let mut c = DEVICE_PARITY.lock().unwrap();
                    c.0 += 1;
                    if !same {
                        c.1 += 1;
                        eprintln!("DSPARK_PARITY mismatch at {first_position}: host {:?} device {:?}",
                                  &host.tokens[..host.len], &choice.tokens[..choice.len]);
                    }
                }
                Ok(choice)
            })
    }
}

impl Session {
    /// Research only (task draft-context-window): teacher-forced verification. Forwards [pending anchor, draft...]
    /// exactly as a verify step, hands the target rows ([draft.len() + 1, VOCAB] f32 on the host) to `score`, and
    /// then commits only the reference token `next`: no draft is accepted, so the Session follows the reference
    /// text and the draft is scored on identical prefixes. Features of the retained anchor row are returned.
    pub fn verify_teacher_forced<'a>(
        &mut self, eng: &'a mut Engine, draft: &[u32], next: u32, score: impl FnOnce(&[f32]) -> Result<(), String>,
    ) -> Result<(VerifiedBlock, Option<DSparkFeatureRows<'a>>), String> {
        if next as usize >= VOCAB { return Err("reference token outside the vocabulary".into()); }
        self.verify_block_capturing(eng, draft, 8, &[], "verify_teacher_forced", VerifyKind::TeacherForced, true,
            |engine, candidates, _, _| {
                score(&engine.logits_host(candidates.len() + 1)?)?;
                let mut tokens = [0u32; MAX_DRAFTS + 1];
                tokens[0] = next;
                Ok(VerifyChoice { accepted: 0, len: 1, tokens })
            })
    }

    /// The same sampled verification transaction, capturing target features in its single
    /// forward. Explicitly reserve Engine feature capacity before calling. On success the
    /// optional view is [old computed_len, new computed_len), including the old pending
    /// anchor and excluding the final pending correction/bonus/EOS. Its row count equals
    /// emitted.len(), not accepted_draft_tokens; a no-op returns None. Rejected suffix
    /// features remain private and are never included in the view.
    ///
    /// Session publication and rollback finish before this view is returned. A failed
    /// call exposes no features and uses the ordinary verifier's recovery/poison rules.
    /// The Engine borrow prevents another target forward or feature-buffer reallocation
    /// while the view lives. Consumers on another stream must finish before releasing it
    /// (or join that stream to features.stream()); a Rust borrow is not a CUDA event.
    /// Proposal transforms and host probability arithmetic are identical to
    /// verify_sampled_block. This method does not maintain draft KV or sample proposals.
    pub fn verify_sampled_block_with_features<'a>(
        &mut self, eng: &'a mut Engine, draft: &[u32], q_logits: &[f32], max_new: usize,
        stop: &[u32], seed: u64,
    ) -> Result<(VerifiedBlock, Option<DSparkFeatureRows<'a>>), String> {
        let maxima = validate_draft(draft, q_logits, VOCAB).map_err(|e| e.to_string())?;
        self.verify_block_capturing(eng, draft, max_new, stop, "verify_sampled_block_with_features",
            VerifyKind::Sampled, true, |engine, candidates, _, first_position| {
                let target = engine.logits_host(candidates.len()+1)?;
                choose(candidates, q_logits, &maxima, &target, VOCAB, seed,
                       first_position as u64, stop).map_err(|e| e.to_string())
            })
    }

    /// Research-only stochastic verification at temperature 1, with no target top-k/top-p
    /// or other target sampling transforms. q_logits is [draft.len(), VOCAB] row-major
    /// f32, containing the actual fully transformed proposal logits (BF16 values may be
    /// represented exactly as f32). Masked -inf is supported; NaN/+inf/all-masked rows or
    /// a proposed ID outside its q support are rejected before any target mutation.
    ///
    /// Accepted drafts retain their IDs; first rejection emits a (p-q)+ residual sample;
    /// all acceptance emits a target bonus. The final emitted token remains pending.
    /// CPU normalization/readback costs belong to this diagnostic, not to a speed claim.
    /// This does not integrate a draft head or update its KV. No ordinary default changes.
    pub fn verify_sampled_block(
        &mut self, eng: &mut Engine, draft: &[u32], q_logits: &[f32], max_new: usize,
        stop: &[u32], seed: u64,
    ) -> Result<VerifiedBlock, String> {
        // Inspect integrity of every submitted row, even when the budget clips the block;
        // normalize/evaluate only the prefix actually reached by the verifier.
        let maxima = validate_draft(draft, q_logits, VOCAB).map_err(|e| e.to_string())?;
        self.verify_block_using(eng, draft, max_new, stop, "verify_sampled_block", VerifyKind::Sampled,
            |engine, candidates, _, first_position| {
                let target = engine.logits_host(candidates.len()+1)?;
                choose(candidates, q_logits, &maxima, &target, VOCAB, seed,
                       first_position as u64, stop).map_err(|e| e.to_string())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logs(p: &[f64]) -> Vec<f32> { p.iter().map(|p| p.ln() as f32).collect() }

    #[test]
    fn exact_accept_plus_residual_mass_is_target() {
        // Independent finite-support identity, including disjoint and masked supports.
        for (p0,q0) in [([0.2,0.3,0.5],[0.7,0.2,0.1]), ([0.,1.,0.],[1.,0.,0.]),
                        ([0.5,0.,0.5],[0.,0.5,0.5]), ([0.2,0.3,0.5],[0.2,0.3,0.5])] {
            let pl=logs(&p0); let ql=logs(&q0);
            let p=Distribution::new(&pl).unwrap(); let q=Distribution::new(&ql).unwrap();
            let accept: f64=(0..3).map(|j| p.log_p(j).exp().min(q.log_p(j).exp())).sum();
            let residual: f64=(0..3).map(|j| residual_log_p(p,q,j).exp()).sum();
            assert!((accept+residual-1.).abs()<1e-14);
            for j in 0..3 {
                let mass=p.log_p(j).exp().min(q.log_p(j).exp())+residual_log_p(p,q,j).exp();
                assert!((mass-p.log_p(j).exp()).abs()<1e-14);
            }
        }
    }

    #[test]
    fn actual_seeded_pipeline_recovers_target_not_proposal() {
        let pl=logs(&[0.2,0.3,0.5]); let ql=logs(&[0.7,0.2,0.1]);
        let q=Distribution::new(&ql).unwrap(); let target=[pl.clone(),pl].concat();
        let mut count=[0usize;3]; let trials=40_000;
        for seed in 0..trials {
            let id=draw(3,seed,123,PROPOSE,|j|q.log_p(j)).unwrap();
            let max=validate_draft(&[id],&ql,3).unwrap();
            let out=choose(&[id],&ql,&max,&target,3,seed,123,&[]).unwrap();
            count[out.tokens[0] as usize]+=1;
        }
        for (n,p) in count.into_iter().zip([0.2,0.3,0.5]) {
            assert!((n as f64/trials as f64-p).abs()<0.012, "{count:?}");
        }
    }

    #[test]
    fn equal_and_one_hot_support_eos_and_bonus() {
        let q=[f32::NEG_INFINITY,0.,f32::NEG_INFINITY];
        let max=validate_draft(&[1],&q,3).unwrap();
        for seed in 0..32 {
            let target=[q,q].concat();
            let all=choose(&[1],&q,&max,&target,3,seed,1,&[]).unwrap();
            assert_eq!((all.accepted,all.len,&all.tokens[..all.len]),(1,2,&[1,1][..]));
            let stop=choose(&[1],&q,&max,&target,3,seed,1,&[1]).unwrap();
            assert_eq!((stop.accepted,stop.len),(1,1));
            let other=[0.,f32::NEG_INFINITY,f32::NEG_INFINITY];
            let reject=choose(&[1],&q,&max,&[other,q].concat(),3,seed,1,&[]).unwrap();
            assert_eq!((reject.accepted,reject.len,reject.tokens[0]),(0,1,0));
        }
        let empty=choose(&[],&[],&[0.;MAX_DRAFTS],&q,3,9,10,&[]).unwrap();
        assert_eq!((empty.accepted,empty.len,empty.tokens[0]),(0,1,1));
    }

    #[test]
    fn one_hot_copy_chain_recovers_target() {
        // task copy-proposer-e2e: a deterministic (copied) chain with one-hot q rows. The emitted tokens must follow p
        // exactly: row 0 marginal = p0; given the first copy accepted, the next token ~ p1, including a copied token
        // with p = 0 (always rejected, residual = p). Accept rate of copy j = p_j(c_j).
        let ninf = f32::NEG_INFINITY;
        let p0 = [0.2, 0.3, 0.5, 0.0]; let p1 = [0.6, 0.4, 0.0, 0.0]; let p2 = [0.1, 0.2, 0.3, 0.4];
        let target = [logs(&p0), logs(&p1), logs(&p2)].concat();
        let drafts = [2u32, 2];                 // c1 has p0 = 0.5, c2 has p1 = 0
        let mut q = vec![ninf; 8];
        q[2] = 0.0; q[4 + 2] = 0.0;
        let max = validate_draft(&drafts, &q, 4).unwrap();
        let trials = 60_000u64;
        let (mut first, mut second, mut acc1) = ([0usize; 4], [0usize; 4], 0usize);
        for seed in 0..trials {
            let out = choose(&drafts, &q, &max, &target, 4, seed, 1000, &[]).unwrap();
            first[out.tokens[0] as usize] += 1;
            assert!(out.accepted <= 1, "c2 has p = 0 and must never be accepted");
            if out.accepted == 1 { acc1 += 1; assert_eq!(out.len, 2); second[out.tokens[1] as usize] += 1; }
        }
        for (n, p) in first.iter().zip(p0) { assert!((*n as f64 / trials as f64 - p).abs() < 0.01, "{first:?}"); }
        assert!((acc1 as f64 / trials as f64 - 0.5).abs() < 0.01);
        for (n, p) in second.iter().zip(p1) { assert!((*n as f64 / acc1 as f64 - p).abs() < 0.012, "{second:?}"); }
    }

    #[test]
    fn one_hot_chain_of_fifteen() {
        // task copy-chain-15: a 15-token copied chain (16 target rows). Rows 0..11 put all mass on the copy, row 12 half;
        // rows 13..14 all mass, row 15 (the bonus row) a spread. The walk must reach row 12, accept it with p = 0.5, then
        // accept 13..14 and draw the bonus from row 15; on a rejection at 12 the correction follows p12 without the copy.
        let ninf = f32::NEG_INFINITY;
        let v = 4usize;
        let drafts: Vec<u32> = (0..15).map(|i| (i % 3) as u32).collect();
        let mut q = vec![ninf; 15 * v];
        let mut target = vec![ninf; 16 * v];
        for (i, &c) in drafts.iter().enumerate() { q[i * v + c as usize] = 0.0; target[i * v + c as usize] = 0.0; }
        let row12 = logs(&[0.25, 0.25, 0.5, 0.0]);   // c12 = 12 % 3 = 0: p12(c) = 0.25
        target[12 * v..13 * v].copy_from_slice(&row12);
        target[15 * v..16 * v].copy_from_slice(&logs(&[0.1, 0.2, 0.3, 0.4]));
        let max = validate_draft(&drafts, &q, v).unwrap();
        let trials = 40_000u64;
        // (the bonus check is conditional on ~10k accepted chains, s.e. ~0.005: tolerance 0.02; at base 5000 the 0.3 cell
        // reads 0.283, 3.7 s.e., while bases 77 / 6000 / 123456 read 0.296-0.300)
        let base = 6000u64;
        let (mut acc, mut corr, mut bonus) = (0usize, [0usize; 4], [0usize; 4]);
        for seed in 0..trials {
            let out = choose(&drafts, &q, &max, &target, v, seed, base, &[]).unwrap();
            assert!(out.accepted == 12 || out.accepted == 15, "{}", out.accepted);
            assert_eq!(&out.tokens[..out.accepted], &drafts[..out.accepted]);
            if out.accepted == 15 { acc += 1; assert_eq!(out.len, 16); bonus[out.tokens[15] as usize] += 1; }
            else { assert_eq!(out.len, 13); corr[out.tokens[12] as usize] += 1; }
        }
        assert!((acc as f64 / trials as f64 - 0.25).abs() < 0.01);
        // the correction at row 12 is p12 without the copied token: [0, 0.25, 0.5, 0] / 0.75
        let rej = (trials as usize - acc) as f64;
        for (n, p) in corr.iter().zip([0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0]) { assert!((*n as f64 / rej - p).abs() < 0.012, "{corr:?}"); }
        for (n, p) in bonus.iter().zip([0.1, 0.2, 0.3, 0.4]) { assert!((*n as f64 / acc as f64 - p).abs() < 0.02, "{bonus:?}"); }
    }

    #[test]
    fn reject_bad_q_including_unused_suffix_and_overflow() {
        for q in [&[f32::NAN,0.][..], &[f32::INFINITY,0.], &[f32::NEG_INFINITY;2]] {
            assert!(validate_draft(&[0],q,2).is_err());
        }
        assert_eq!(validate_draft(&[0],&[f32::NEG_INFINITY,0.],2),Err(ProbabilityError::ZeroProposalProbability));
        assert!(validate_draft(&[0],&[0.],2).is_err());
        assert!(validate_draft(&[2],&[0.,0.],2).is_err());
        assert!(validate_draft(&[0;16],&[0.;32],2).is_err());
        assert!(validate_draft(&[0;15],&[0.;30],2).is_ok());
        assert!(validate_draft(&[0,0],&[],usize::MAX).is_err());
        assert!(validate_draft(&[0,0],&[0.,0.,f32::NAN,0.],2).is_err());
    }

    #[test]
    fn stable_extreme_logits_and_near_equal_residual() {
        let huge=[f32::MAX;3]; let p=Distribution::new(&huge).unwrap();
        assert!((p.log_p(0).exp()-1./3.).abs()<1e-15);
        let pl=[0.0, f32::from_bits(1),0.0]; let ql=[0.0,0.0,0.0];
        let p=Distribution::new(&pl).unwrap();let q=Distribution::new(&ql).unwrap();
        // This sub-f64 difference can round to identical distributions: never invent mass.
        assert!(draw(3,1,1,RESIDUAL,|j|residual_log_p(p,q,j)).is_err());
        let pl=[0.0,1e-6,0.0];let p=Distribution::new(&pl).unwrap();
        assert_eq!(draw(3,1,1,RESIDUAL,|j|residual_log_p(p,q,j)).unwrap(),1);
        let bad=[f32::NAN,0.,0.,0.,0.,0.];
        assert!(choose(&[0],&ql,&[0.;MAX_DRAFTS],&bad,3,1,0,&[]).is_err());
    }

    #[test]
    fn domain_position_keys_are_distinct_and_open_interval() {
        for seed in [0,1,u64::MAX] {
            for pos in [0,1,1_048_575] {
                let draws=[PROPOSE,ACCEPT,RESIDUAL,BONUS].map(|d|uniform(seed,pos,d,0));
                assert!(draws.iter().all(|&u|u>0.&&u<1.));
                for a in 0..4 { for b in a+1..4 { assert_ne!(draws[a],draws[b]); } }
                assert_ne!(draws[0],uniform(seed,pos+1,PROPOSE,0));
            }
        }
    }

    /// A native transaction control, deliberately absent from ordinary CPU test execution.
    /// This injects only a host decision error, not a CUDA/readback/allocator failure.
    #[test]
    #[ignore = "requires complete model, at least 26 GiB GPU admission through gpu-run"]
    fn native_post_forward_decision_error_restores_pending_state() -> Result<(), String> {
        use crate::{arena::NoEviction, fwd::{full_config, Arith, Modes}, kv::Dtype,
                    safetensors::{parse_json, Json}, session::Sampling};
        use std::{env, fs, path::PathBuf};

        let ws = PathBuf::from(env::var_os("WS").ok_or("source MAIN env.sh first")?);
        let input = ws.join(".cache/artifacts/engine-forward/nf/code.json");
        let bytes = fs::read(input).map_err(|e| e.to_string())?;
        let prefix = 1086;
        let ids = match parse_json(&bytes)?.get("ids") {
            Some(Json::Arr(a)) if a.len() >= prefix => a[..prefix].iter().map(|v| match v {
                Json::Int(i) if *i < VOCAB as u64 => Ok(*i as u32),
                _ => Err("invalid input token"),
            }).collect::<Result<Vec<_>, _>>()?,
            _ => return Err("missing or short input.ids".into()),
        };
        let snapshot = PathBuf::from(env::var_os("INKLING_SNAPSHOT").ok_or("source env.sh first")?);
        let mut e = Engine::new(full_config(snapshot, Dtype::Fp8, 1120, 64, (0..24).collect(), 25000))?;
        e.modes = Modes { projections: Arith::Fast, unembedding: Arith::Fast,
            experts: Arith::Fast, global_attention: Arith::Fast,
            local_attention: Arith::Fast, small_ops: Arith::Fast };
        let mut s = Session::new(&mut e)?;
        s.append(&mut e, &ids)?;
        let anchor = s.generate(&mut e, 1, Sampling::Greedy, &[])?.0[0];
        let start = e.kv.n;
        // Construct matching greedy proposals under one fixed T3 shape, so the initial
        // retained head is genuinely row 2 rather than a manually altered Session field.
        let mut draft = [0; 2];
        for j in 0..2 {
            let targets = e.forward(&[anchor, draft[0], draft[1]], 3, &mut None, &mut NoEviction)?;
            draft[j] = targets[j];
            e.kv.truncate(start).map_err(|e| e.to_string())?;
        }
        let initial = s.verify_greedy_block(&mut e, &draft, 3, &[])?;
        assert_eq!((initial.accepted_draft_tokens, initial.emitted.len()), (2, 3));
        assert_eq!(s.next_logit_row, 2);
        let (snap, _) = s.snapshot(&mut e)?;
        e.set_dspark_feature_capacity(3)?;
        for capture in [false, true] {
        // Keep the original row-2 retained head for the ordinary-path failure control.
        // The second iteration begins at the clean snapshot's rebuilt row-0 head.
        if capture { s.restore(&mut e, snap)?; }
        let n = e.kv.n;
        let tokens = s.tokens.clone();
        let revision = s.revision;
        let before = e.state_digest()?;
        let mut decision_reached = false;
        let error = s.verify_block_capturing(&mut e, &draft, 3, &[], "test_decision_failure", VerifyKind::Sampled, capture,
            |engine, candidates, targets, _| {
                decision_reached = true;
                assert_eq!(engine.kv.n, n + 3);
                assert_eq!((candidates.len(), targets.len()), (2, 3));
                Err("injected host decision failure after forward".into())
            }).err().expect("injected decision error must not publish a feature view");
        assert_eq!(error, "injected host decision failure after forward");
        assert!(decision_reached);
        e.check_session_state()?;
        assert_eq!((e.kv.n, &s.tokens, s.revision), (n, &tokens, revision));
        assert!(s.has_logits);
        assert_eq!(s.next_logit_row, 0); // Recovery rebuilt the old head, as restore does.
        assert_eq!(e.state_digest()?, before);
        let head = e.logits_host(1)?;
        assert!(head.iter().all(|x| x.is_finite()));
        let greedy = s.next_greedy;
        let sampled = s.sample(&e, Sampling::Temperature { t: 1., seed: 17 }, s.tokens.len())?;
        let retry = s.verify_sampled_block(&mut e, &[], &[], 1, &[], 19)?.emitted;
        let retry_state = e.state_digest()?;
        let continuation = s.generate(&mut e, 1, Sampling::Greedy, &[])?.0;
        let continuation_state = e.state_digest()?;

        // An independently restored clean boundary has the same rebuilt head, stochastic
        // next decision, sampled target retry, and following ordinary greedy continuation.
        s.restore(&mut e, snap)?;
        assert_eq!((e.kv.n, &s.tokens, s.next_greedy), (n, &tokens, greedy));
        assert!(head.iter().zip(e.logits_host(1)?).all(|(a,b)| a.to_bits() == b.to_bits()));
        assert_eq!(s.sample(&e, Sampling::Temperature { t: 1., seed: 17 }, s.tokens.len())?, sampled);
        assert_eq!(s.verify_sampled_block(&mut e, &[], &[], 1, &[], 19)?.emitted, retry);
        assert_eq!(e.state_digest()?, retry_state);
        assert_eq!(s.generate(&mut e, 1, Sampling::Greedy, &[])?.0, continuation);
        assert_eq!(e.state_digest()?, continuation_state);
        }
        s.release(&e, snap)?;
        e.rt.ctx.synchronize().map_err(|e| e.to_string())?;
        drop(s);
        drop(e);
        println!("PASS post-forward host-error rollback with capture off/on, rebuilt head, sampled retry and greedy continuation; no hardware-failure claim");
        Ok(())
    }
}
