//! Task dspark-device-loop: end-to-end tok/s of DSpark speculative decoding through the Session path
//! with the draft readout and the sampled verification on the device, next to plain T = 1 decode on
//! the same build and engine (both under CUDA graphs unless --graph 0).
//!
//!   --mode prefill --ctx 4096 --doc tokens.u32   fresh Engine; a document prefix of ctx - |prompt| real
//!                                                tokens, then the prompt (all rows feed the draft)
//!   --mode image --image DIR                  attach the all-FP8 document and append the prompt;
//!                                                use --feed for a warm draft history.
//!   --fast-kv                                  allow FP8 K / NVFP4 V under pressure (old speed mode)
//!   --target-head bf16|fp8                    target weight (default FP8, BF16 for the original output weight)
//!   --drafter alternate --dflash2 PATH         both drafts resident, one seeded uniform choice per reply
//!   --mode synth --trials N --k 3                controlled distribution check of the device decision
//!                                                (synthetic p / q rows, no model)
//!   --prompts a.u32,b.u32 --names a,b --seeds 1,2,3 --widths 0,3,5,7 --max-new 512 --window 16384
//!   --verify device|host  --out DIR
//!   Omit --widths to use the live KV-length default; --width N fixes one width.
//!   --widths ...,98                    task spec-width-control: width chosen per round (width_ctl.rs); --ctl-carry 1
//!   --drafter dflash2 --dflash2 PATH   DFlash 2 is the serving default. Its local weights are SHA-256 checked.
//!                                       Use --drafter dspark or --drafter alternate for explicit comparison arms.
//!   --copy-ls 0,7 --copy-k 8 --copy-chain 64   task copy-proposer-e2e: per cell also each copy setting L (0 = off): a round whose session log has a suffix match of length >= K proposes
//!                                       the up-to-L following tokens with a one-hot q (existing exact verifier, no
//!                                       draft that round); otherwise the drafter as configured. Default: L=15 with streak.
//!                                       --copy-longer 1 (default): only when the chain is longer than the width.
//!                                       Task copy-chain-15: L <= 15 (16-row verify). --copy-streak 1: an arm with L > 7
//!                                       uses the streak rule (chains of up to L only after a fully accepted copy round on
//!                                       the same source alignment, else <= 7); --copy-streak 0: chains of up to L
//!                                       in every copy round (L > 7 is then a research arm).
//!   --counterbalance 1                 vary width/copy order by reply to balance warm-up and first-order carryover
//!   --cell-gap-ms G --cell-cool-c C    task copy-chain-15: idle G ms before every cell, then until the card is <= C deg
//!                                       (at most 60 s more): duty cycle for long holds, outside every timed region
//! Width 0 = plain decode (Session::generate). Output: DIR/rounds.tsv, DIR/cells.jsonl (and synth.json).
use inkling_rt::arena::MIB;
use inkling_rt::dspark_context::{ContextConfig, DSparkContext};
use inkling_rt::dspark_query::DSparkQuery;
use inkling_rt::dspark_readout::DSparkReadout;
use inkling_rt::dspark_verify::DeviceVerifier;
use inkling_rt::dflash2::DFlash2;
use inkling_rt::fwd::{full_config, Arith, Engine, Modes, ServingHead, MODEL_CONTEXT_TOKENS, VOCAB};
use inkling_rt::kv::Dtype;
use inkling_rt::residency::{ResidencyConfig, ResidencyMode};
use inkling_rt::session::sampled_verify::{DECIDE_NS, DEVICE_PARITY, DEVICE_PIT};
use inkling_rt::session::{Sampling, Session};
use inkling_rt::spec_loop;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

const EOS: u32 = 200006;
const ADAPTIVE: usize = 99;
/// width 98 = task spec-width-control's controller (runtime/src/width_ctl.rs): per round, the width 1..7 with the most
/// expected tokens per ms from decayed acceptance by depth and the round cost at this context. --ctl-carry 1 keeps its
/// acceptance history across cells (a session that switches kinds); by default each cell starts from the prior.
const WCTL: usize = 98;
const THINK: u32 = 200008;
const TEXT: u32 = 200004;
const END_MESSAGE: u32 = 200010;
const MESSAGE_MODEL: u32 = 200001;
// Inkling's tokenizer.json: base vocabulary ends at 199997, all added tokens are special.
const FIRST_SPECIAL: u32 = 199998;

fn read_u32(p: &Path) -> Result<Vec<u32>, String> {
    let b = fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn list<T: std::str::FromStr>(s: &str) -> Result<Vec<T>, String> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().map_err(|_| format!("bad list item {x}"))).collect()
}
/// 0 prompt/template, 1 thinking, 2 visible
fn phase_after(mut ph: u8, ids: &[u32]) -> u8 {
    for &t in ids {
        if t == THINK { ph = 1 } else if t == TEXT { ph = 2 }
    }
    ph
}

/// A natural reply can spend its thinking allowance before using its visible answer allowance.
/// Count content inside each channel. Template framing and EOS consume context only.
#[derive(Clone, Copy)]
struct NaturalBudget {
    max_answer: usize,
    max_thinking: usize,
    thinking_limit: usize,
    room: usize,
    thinking: usize,
    answer: usize,
    phase: u8,
    answer_started: bool,
}

impl NaturalBudget {
    fn new(max_answer: usize, max_thinking: usize, room: usize) -> Result<Self, String> {
        if room <= max_answer {
            return Err(format!("natural reply needs room for {max_answer} answer tokens and reasoning; {room} available"));
        }
        Ok(Self { max_answer, max_thinking, thinking_limit: max_thinking.min(room - max_answer),
            room, thinking: 0, answer: 0, phase: 0, answer_started: false })
    }

    fn observe(&mut self, ids: &[u32]) {
        for &id in ids {
            match id {
                EOS | END_MESSAGE | MESSAGE_MODEL => self.phase = 0,
                THINK if self.phase == 0 => self.phase = 1,
                TEXT if self.phase == 0 => self.phase = 2,
                _ if id < FIRST_SPECIAL => {
                    // The chat renderer treats headerless ordinary text as an answer.
                    if self.phase == 1 { self.thinking += 1; }
                    else { self.phase = 2; self.answer += 1; }
                }
                _ => {}
            }
            self.answer_started |= self.phase == 2;
        }
    }

    fn round_stops(&self) -> &'static [u32] {
        // Session::verify_block_capturing returns no rows if its pending anchor is
        // itself in the stop list. After a boundary, only the NEXT boundary is a stop.
        if self.phase == 0 { &[EOS, THINK, TEXT] }
        else { &[EOS, END_MESSAGE, MESSAGE_MODEL] }
    }

    fn remaining(&self, generated: usize) -> usize {
        let room = self.room.saturating_sub(generated);
        let thinking = self.thinking_limit.saturating_sub(self.thinking);
        let answer = self.max_answer.saturating_sub(self.answer);
        if self.phase == 2 { return answer.min(room); }
        // At phase 0 one token can open either channel or be the first headerless
        // visible token. Account for it before allowing a multi-row transaction.
        if self.phase == 0 && self.answer_started { return answer.min(room).min(1); }
        let before_answer = thinking.min(room.saturating_sub(answer));
        if self.phase == 0 { before_answer.min(1) } else { before_answer }
    }

    fn stop_reason(&self, eos: bool, generated: usize) -> &'static str {
        if eos { "eos" }
        else if self.answer_started && self.answer == self.max_answer { "answer_cap" }
        else if generated == self.room || (self.phase != 2 && self.room.saturating_sub(generated)
            <= self.max_answer.saturating_sub(self.answer)) { "context_cap" }
        else { "thinking_cap" }
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn verification_resumes_at_each_pending_channel_marker() {
        let mut b = NaturalBudget::new(3, 4, 128).unwrap();
        let stream = [MESSAGE_MODEL, THINK, 16, 17, END_MESSAGE, MESSAGE_MODEL, TEXT, 18, 19, END_MESSAGE, EOS];
        let mut emitted = 1;
        b.observe(&stream[..1]);
        while stream[emitted - 1] != EOS {
            let stops = b.round_stops();
            // This is the pending-anchor guard in Session::verify_block_capturing.
            assert!(!stops.contains(&stream[emitted - 1]));
            let room = b.remaining(emitted).min(stream.len() - emitted).min(16);
            assert!(room > 0);
            let block = &stream[emitted..emitted + room];
            let n = block.iter().position(|id| stops.contains(id)).map_or(room, |i| i + 1);
            b.observe(&block[..n]);
            emitted += n;
        }
        assert_eq!((b.thinking, b.answer, b.stop_reason(true, emitted)), (2, 2, "eos"));
        let mut b = NaturalBudget::new(2, 4, 128).unwrap();
        b.observe(&[TEXT, 18, 19]);
        assert_eq!((b.remaining(3), b.stop_reason(false, 3)), (0, "answer_cap"));
    }

    #[test]
    fn reports_context_limited_thinking_and_charges_first_visible_token() {
        let mut b = NaturalBudget::new(2, 10, 7).unwrap();
        assert_eq!(b.thinking_limit, 5);
        b.observe(&[THINK, 7, 8, 9, 10]);
        assert_eq!((b.remaining(5), b.stop_reason(false, 5)), (0, "context_cap"));
        let mut b = NaturalBudget::new(2, 8, 25).unwrap();
        b.observe(&[THINK, 8, END_MESSAGE, MESSAGE_MODEL, TEXT, 9, 11, END_MESSAGE, EOS]);
        assert_eq!((b.thinking, b.answer), (1, 2));
        assert_eq!(b.phase, 0);
        let mut b = NaturalBudget::new(1, 8, 128).unwrap();
        b.observe(&[9]);
        assert_eq!((b.remaining(1), b.stop_reason(false, 1)), (0, "answer_cap"));
        assert!(NaturalBudget::new(8, 8, 8).is_err());
    }
}
fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}
fn uniform(seed: u64, position: u64, domain: u64, token: u64) -> f64 {
    let bits = mix(mix(mix(seed, domain), position), token) >> 12;
    (bits as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
}
const PROPOSE: u64 = 0x6472_6166_742d_7431;

struct Args(HashMap<String, String>);
impl Args {
    fn widths(&self, drafter: &str) -> Result<(Vec<usize>, bool), String> {
        let requested = self.0.get("width").or_else(|| self.0.get("widths"));
        let length_default = drafter != "none" && requested.is_none();
        let widths = match requested {
            Some(value) => list(value)?,
            None => vec![if length_default { spec_loop::default_width_for(0) } else { 0 }],
        };
        Ok((widths, length_default))
    }
    fn parse() -> Result<Self, String> {
        let v: Vec<String> = std::env::args().skip(1).collect();
        let mut a = HashMap::new();
        let mut i = 0;
        while i < v.len() {
            let k = v[i].strip_prefix("--").ok_or(format!("bad option {}", v[i]))?.to_string();
            if i + 1 < v.len() && !v[i + 1].starts_with("--") { a.insert(k, v[i + 1].clone()); i += 2 } else { a.insert(k, "1".into()); i += 1 }
        }
        Ok(Args(a))
    }
    fn get(&self, k: &str) -> Result<String, String> { self.0.get(k).cloned().ok_or(format!("--{k} required")) }
    fn or<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        self.0.get(k).map_or(Ok(d), |x| x.parse().map_err(|_| format!("bad --{k}")))
    }
}

// ------------------------------------------------------------------ controlled distribution check
/// Synthetic case: four position classes c = pos mod 4, each with a target row P_c and a proposal
/// row Q_c on a small support (the rest of the full vocabulary is -inf). Rows depend on the
/// absolute position only, so plain T = 1 sampling of 4 tokens from position 0 gives independent
/// x_t ~ P_t, and the speculative rounds (k drafts per round, each draft drawn from Q with the
/// PROPOSE keys, the decision on the device) must give the same joint distribution.
fn synth(a: &Args) -> Result<(), String> {
    let trials: usize = a.or("trials", 100_000)?;
    let k: usize = a.or("k", 3)?;
    let seed_base: u64 = a.or("seed-base", 0x5eed_0000_0000u64)?;
    let out = PathBuf::from(a.get("out")?);
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let _ctx = inkling_rt::cuda::Context::new(0).map_err(|e| e.to_string())?;
    let stream = inkling_rt::cuda::Stream::new().map_err(|e| e.to_string())?;
    let ver = DeviceVerifier::load()?;
    // support tokens spread over the vocabulary (incl. the last id)
    let sup: [usize; 4] = [17, 70_001, 150_000, VOCAB - 1];
    // probabilities per class on the 4 support tokens; q differs from p, incl. zeros on both sides
    let p: [[f64; 4]; 4] = [[0.5, 0.3, 0.2, 0.0], [0.1, 0.1, 0.4, 0.4], [0.25, 0.25, 0.25, 0.25], [0.7, 0.0, 0.1, 0.2]];
    let q: [[f64; 4]; 4] = [[0.2, 0.3, 0.1, 0.4], [0.1, 0.1, 0.4, 0.4], [0.6, 0.1, 0.2, 0.1], [0.0, 0.5, 0.3, 0.2]];
    let row = |probs: &[f64; 4], offset: f32| -> Vec<f32> {
        let mut r = vec![f32::NEG_INFINITY; VOCAB];
        for (j, &pj) in probs.iter().enumerate() { if pj > 0.0 { r[sup[j]] = (pj.ln() as f32) + offset; } }
        r
    };
    // device rows for every start class: p rows c..c+k, q rows c..c+k-1 (logit offsets differ to test normalization)
    let mut pdev = Vec::new();
    let mut qdev = Vec::new();
    for c in 0..4 {
        let mut pb = Vec::new();
        for i in 0..=k { pb.extend(row(&p[(c + i) % 4], 3.0 + i as f32).iter().flat_map(|v| v.to_le_bytes())); }
        let mut qb = Vec::new();
        for i in 0..k { qb.extend(row(&q[(c + i) % 4], -5.0 - i as f32).iter().flat_map(|v| v.to_le_bytes())); }
        let pd = inkling_rt::cuda::DeviceBuffer::alloc(pb.len()).map_err(|e| e.to_string())?;
        inkling_rt::cuda::memcpy_htod(pd.ptr, &pb).map_err(|e| e.to_string())?;
        let qd = inkling_rt::cuda::DeviceBuffer::alloc(qb.len()).map_err(|e| e.to_string())?;
        inkling_rt::cuda::memcpy_htod(qd.ptr, &qb).map_err(|e| e.to_string())?;
        pdev.push(pd);
        qdev.push(qd);
    }
    let ids_dev = inkling_rt::cuda::DeviceBuffer::alloc(32).map_err(|e| e.to_string())?;
    // draft draw from Q_c with the proposal keys (Gumbel-max over the support = over the full row)
    let draw_q = |c: usize, seed: u64, pos: u64| -> u32 {
        let (mut best, mut tok) = (f64::NEG_INFINITY, 0u32);
        for (j, &qj) in q[c].iter().enumerate() {
            if qj == 0.0 { continue; }
            let s = qj.ln() - (-uniform(seed, pos, PROPOSE, sup[j] as u64).ln()).ln();
            if s > best { best = s; tok = sup[j] as u32; }
        }
        tok
    };
    let idx = |t: u32| sup.iter().position(|&s| s as u32 == t).unwrap();
    let mut spec = vec![0u64; 256];
    let mut plain = vec![0u64; 256];
    let mut broken = vec![0u64; 256];
    let (mut rounds, mut acc_total) = (0u64, 0u64);
    let t0 = Instant::now();
    for trial in 0..trials {
        let seed = seed_base + trial as u64;
        // speculative: rounds from position 0 until 4 tokens
        let mut seq: Vec<u32> = Vec::new();
        while seq.len() < 4 {
            let pos = seq.len() as u64;
            let c = (pos % 4) as usize;
            let drafts: Vec<u32> = (0..k).map(|i| draw_q((c + i) % 4, seed, pos + i as u64)).collect();
            let b: Vec<u8> = drafts.iter().flat_map(|v| v.to_le_bytes()).collect();
            inkling_rt::cuda::memcpy_htod(ids_dev.ptr, &b).map_err(|e| e.to_string())?;
            let d = ver.decide(&stream, pdev[c].ptr, qdev[c].ptr, ids_dev.ptr, k, VOCAB, seed, pos, &[])?;
            if d.status != 0 { return Err(format!("synthetic decision status {}", d.status_text())); }
            rounds += 1;
            acc_total += d.accepted as u64;
            seq.extend_from_slice(&d.tokens[..d.len]);
        }
        let key = seq[..4].iter().fold(0usize, |a, &t| a * 4 + idx(t));
        spec[key] += 1;
        // negative control (host): the same drafts and accept test, but the correction drawn from p
        // instead of max(p - q, 0) - a known biased rule the test must reject
        let mut bseq: Vec<usize> = Vec::new();
        while bseq.len() < 4 {
            let pos = bseq.len() as u64;
            let mut done = false;
            for i in 0..k {
                let c = ((pos + i as u64) % 4) as usize;
                let dtok = draw_q(c, seed, pos + i as u64);
                let j = idx(dtok);
                let u = uniform(seed, pos + i as u64, 0x6163_6365_7074_7431, 0);
                if p[c][j] >= q[c][j] || u < p[c][j] / q[c][j] { bseq.push(j); }
                else {
                    let (mut best, mut j0) = (f64::NEG_INFINITY, 0usize);
                    for (jj, &pj) in p[c].iter().enumerate() {
                        if pj == 0.0 { continue; }
                        let sc = pj.ln() - (-uniform(seed, pos + i as u64, 0x6261_64, sup[jj] as u64).ln()).ln();
                        if sc > best { best = sc; j0 = jj; }
                    }
                    bseq.push(j0); done = true; break;
                }
            }
            if !done {
                let c = ((pos + k as u64) % 4) as usize;
                let (mut best, mut j0) = (f64::NEG_INFINITY, 0usize);
                for (jj, &pj) in p[c].iter().enumerate() {
                    if pj == 0.0 { continue; }
                    let sc = pj.ln() - (-uniform(seed, pos + k as u64, 0x626f_6e, sup[jj] as u64).ln()).ln();
                    if sc > best { best = sc; j0 = jj; }
                }
                bseq.push(j0);
            }
        }
        broken[bseq[..4].iter().fold(0usize, |a, &j| a * 4 + j)] += 1;
        // plain T = 1 reference: Gumbel-max from P_t with an independent key per token
        let mut key = 0usize;
        for t in 0..4u64 {
            let (mut best, mut j0) = (f64::NEG_INFINITY, 0usize);
            for (j, &pj) in p[t as usize].iter().enumerate() {
                if pj == 0.0 { continue; }
                let s = pj.ln() - (-uniform(seed ^ 0x9a11, t, 0x706c_6169_6e, sup[j] as u64).ln()).ln();
                if s > best { best = s; j0 = j; }
            }
            key = key * 4 + j0;
        }
        plain[key] += 1;
    }
    let secs = t0.elapsed().as_secs_f64();
    let expected: Vec<f64> = (0..256).map(|key| {
        let d = [key / 64, (key / 16) % 4, (key / 4) % 4, key % 4];
        (0..4).map(|t| p[t][d[t]]).product::<f64>()
    }).collect();
    let js = |v: &[u64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let je = expected.iter().map(|x| format!("{x:.6e}")).collect::<Vec<_>>().join(",");
    let line = format!("{{\"trials\":{trials},\"k\":{k},\"rounds\":{rounds},\"accepted\":{acc_total},\"secs\":{secs:.2},\"us_per_round\":{:.1},\"spec\":[{}],\"plain\":[{}],\"broken\":[{}],\"expected\":[{je}]}}",
        secs * 1e6 / rounds as f64, js(&spec), js(&plain), js(&broken));
    fs::write(out.join("synth.json"), &line).map_err(|e| e.to_string())?;
    println!("SYNTH trials={trials} rounds={rounds} accepted/round={:.3} us/round={:.1}", acc_total as f64 / rounds as f64, secs * 1e6 / rounds as f64);
    Ok(())
}

fn parity_env() -> bool { std::env::var_os("INKLING_DSPARK_PARITY").is_some_and(|v| v == "1") }

// ------------------------------------------------------------------ the model runs
struct Draft { ctx: Option<DSparkContext>, query: Option<DSparkQuery>, readout: Option<DSparkReadout>, ver: DeviceVerifier,
    dfl: Option<DFlash2>,
    #[cfg(feature = "placement-bench")]
    host_draft_snapshot: bool,
}

struct CtxSave {
    dspark: Option<inkling_rt::dspark_context::ContextSave>,
    dflash2: Option<inkling_rt::dflash2::DFlash2Save>,
    #[cfg(feature = "placement-bench")]
    dflash2_host: Option<inkling_rt::dflash2::DFlash2HostSave>,
}
impl Draft {
    fn append(&mut self, f: &inkling_rt::fwd::DSparkFeatureRows<'_>, rows: usize) -> Result<(), String> {
        if let Some(d) = &mut self.ctx { d.append(f, rows)?; }
        if let Some(d) = &mut self.dfl { d.append(f, rows)?; }
        Ok(())
    }
    fn reset_empty(&mut self, p: u64) -> Result<(), String> {
        if let Some(d) = &mut self.ctx { d.reset_empty(p)?; }
        if let Some(d) = &mut self.dfl { d.reset_empty(p)?; }
        Ok(())
    }
    fn save(&self) -> Result<CtxSave, String> {
        #[cfg(feature = "placement-bench")]
        if self.host_draft_snapshot {
            let draft = self.dfl.as_ref().ok_or("host draft snapshot requires DFlash 2")?;
            return Ok(CtxSave { dspark: None, dflash2: None, dflash2_host: Some(draft.bench_save_host()?) });
        }
        Ok(CtxSave {
            dspark: self.ctx.as_ref().map(DSparkContext::save).transpose()?,
            dflash2: self.dfl.as_ref().map(DFlash2::save).transpose()?,
            #[cfg(feature = "placement-bench")]
            dflash2_host: None,
        })
    }
    fn restore(&mut self, s: &CtxSave) -> Result<(), String> {
        #[cfg(feature = "placement-bench")]
        if let Some(saved) = &s.dflash2_host {
            return self.dfl.as_mut().ok_or("host draft restore requires DFlash 2")?.bench_restore_host(saved);
        }
        if let (Some(d), Some(saved)) = (&mut self.ctx, &s.dspark) { d.restore(saved)?; }
        if let (Some(d), Some(saved)) = (&mut self.dfl, &s.dflash2) { d.restore(saved)?; }
        Ok(())
    }
}

/// Alternate in chat draws one of the two resident drafters per reply. Key the uniform draw
/// by benchmark prompt and seed so width, copy policy, target head and context have matched assignments.
fn alternate_uses_dflash(prompt: usize, seed: u64) -> bool {
    let mut z = seed.wrapping_add((prompt as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    (z ^ (z >> 31)) & 1 != 0
}

/// Williams order balances both ordinal position and first-order carryover across replies.
/// For an odd number of conditions the second cycle reverses the first.
fn cell_order(conditions: &[(usize, usize)], reply: usize, balanced: bool) -> Vec<(usize, usize)> {
    if !balanced || conditions.len() < 2 { return conditions.to_vec(); }
    let n = conditions.len();
    let mut row: Vec<_> = (0..n).map(|i| {
        let offset = if i % 2 == 0 { n - i / 2 } else { i.div_ceil(2) };
        conditions[(reply % n + offset) % n]
    }).collect();
    if n % 2 == 1 && reply / n % 2 == 1 { row.reverse(); }
    row
}

#[test]
fn four_condition_sweep_balances_period_and_carryover() {
    let conditions = [(3, 7), (3, 15), (5, 7), (5, 15)];
    let rows: Vec<_> = (0..4).map(|i| cell_order(&conditions, i, true)).collect();
    for column in 0..4 {
        let values: std::collections::HashSet<_> = rows.iter().map(|r| r[column]).collect();
        assert_eq!(values.len(), 4);
    }
    let pairs: std::collections::HashSet<_> = rows.iter().flat_map(|r| r.windows(2).map(|p| (p[0], p[1]))).collect();
    assert_eq!(pairs.len(), 12);
}

#[test]
fn only_unset_neural_width_tracks_context() {
    let mut args = Args(HashMap::new());
    assert_eq!(args.widths("none").unwrap(), (vec![0], false));
    assert_eq!(args.widths("dflash2").unwrap(), (vec![3], true));
    args.0.insert("widths".into(), "3,5,98".into());
    assert_eq!(args.widths("dflash2").unwrap(), (vec![3, 5, 98], false));
    args.0.insert("width".into(), "2".into());
    assert_eq!(args.widths("dflash2").unwrap(), (vec![2], false));
}

fn run() -> Result<(), String> {
    let a = Args::parse()?;
    let mode = a.get("mode")?;
    if mode == "natural-budget-info" {
        println!("--max-thinking N sets the pre-answer/hidden allowance; --max-new A sets the visible answer allowance");
        return Ok(());
    }
    if mode == "synth" { return synth(&a); }
    let prompts: Vec<PathBuf> = a.get("prompts")?.split(',').map(PathBuf::from).collect();
    let names: Vec<String> = a.get("names")?.split(',').map(String::from).collect();
    if names.len() != prompts.len() { return Err("--names must match --prompts".into()); }
    let seeds: Vec<u64> = list(&a.get("seeds")?)?;
    let dflash_path = spec_loop::dflash2_path(a.0.get("dflash2").map(Path::new));
    let preferred = spec_loop::Drafter::default();
    let drafter = a.or("drafter", preferred.name().to_owned())?;
    let (widths, length_default) = a.widths(&drafter)?;
    let max_new: usize = a.or("max-new", 512)?;
    if max_new == 0 { return Err("--max-new must be positive".into()); }
    // Opt in with --max-thinking N: --max-new then budgets the answer alone.
    let max_thinking: Option<usize> = a.0.get("max-thinking").map(|v| v.parse::<usize>())
        .transpose().map_err(|_| "bad --max-thinking")?;
    if max_thinking == Some(0) { return Err("--max-thinking must be positive".into()); }
    // task draft-context-window: a 65,536-key draft ring (whole context up to 64k, the last 16,384 keys beyond:
    // DSparkQuery's far window) unless the session can grow past ~270k, where VRAM is short and 16,384 stays
    let mode_image = a.get("mode")? == "image";
    let cap_hint: u64 = if mode_image { MODEL_CONTEXT_TOKENS } else { a.or("capacity", 32768u64)? };
    let window: usize = a.or("window", if cap_hint <= 270_000 { 65536 } else { 16384 })?;
    let arena: u64 = a.or("arena", 26000)?;
    let graph: bool = a.or::<u32>("graph", 1)? == 1;
    let host_verify = a.or("verify", "device".to_string())? == "host";
    let conv: bool = a.or::<u32>("conv", 0)? == 1;
    let (dspark, dflash) = match drafter.as_str() {
        "dspark" => (true, false),
        "dflash2" => (false, true),
        "alternate" => (true, true),
        "none" if widths.iter().all(|&w| w == 0) => (false, false),
        other => return Err(format!("invalid --drafter {other} (dspark, dflash2, alternate, or none with width 0)")),
    };
    if dflash && !dflash_path.as_deref().is_some_and(Path::is_file) {
        return Err("DFlash 2 weights are missing: provide --dflash2 PATH or start with --drafter dspark".into());
    }
    let fast_kv = a.or::<u32>("fast-kv", 0)? == 1;
    let head: ServingHead = a.0.get("target-head").map(|value| value.parse()).transpose()?.unwrap_or_default();
    let far = a.or::<u32>("far", 0)? == 1;
    // --costs c0,c1,..,c7: measured ms per round of width w at this context (c0 = plain step); for width 99
    let costs: Vec<f64> = list(&a.or("costs", String::new())?)?;
    if widths.contains(&ADAPTIVE) && costs.len() != 8 { return Err("width 99 (adaptive) needs --costs c0..c7".into()); }
    let out = PathBuf::from(a.get("out")?);
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    // task copy-proposer-e2e: copy settings alternate inside each (prompt, seed, width); [0] = the default path only
    let copy_ls: Vec<usize> = list(&a.or("copy-ls", "15".to_string())?)?;
    let joint_copy_cap7 = a.or::<u32>("joint-copy-cap7", 0)? == 1;
    if joint_copy_cap7 && !cfg!(feature = "joint-fp8") {
        return Err("--joint-copy-cap7 requires a joint-fp8 comparison build".into());
    }
    let counterbalance = a.or::<u32>("counterbalance", 0)? == 1;
    let conditions: Vec<_> = widths.iter().flat_map(|w| copy_ls.iter().map(move |l| (*w, *l))).collect();
    let copy_k: usize = a.or("copy-k", 8)?;
    let copy_chain: usize = a.or("copy-chain", 64)?;
    // --copy-longer 1 (default): copy only when the chain is longer than the drafter's chain this round (at width 7 with
    // L = 7 this never fires, i.e. copy off); 0 = whenever a match of length >= K exists (the first 4k run)
    let copy_longer: bool = a.or::<u32>("copy-longer", 1)? == 1;
    if copy_ls.iter().any(|&l| l > spec_loop::MAX_COPY) { return Err("--copy-ls: L <= 15 (16-row verify)".into()); }
    // task copy-chain-15: --copy-streak 1 = arms with L > 7 use the streak rule (copy_prop::Streak, base 7)
    let copy_streak_flag = !a.0.contains_key("copy-ls") || a.0.contains_key("copy-streak");
    let copy_streak: bool = a.or::<u32>("copy-streak", u32::from(!a.0.contains_key("copy-ls")))? == 1;
    let cell_gap_ms: u64 = a.or("cell-gap-ms", 0u64)?;
    let cell_cool_c: u32 = a.or("cell-cool-c", 0u32)?;
    let copy_on = copy_ls.iter().any(|&l| l > 0);
    let placement_mode = a.or("placement-mode", String::new())?;
    if !placement_mode.is_empty() {
        if !cfg!(feature = "placement-bench") || !matches!(placement_mode.as_str(), "fresh" | "other") {
            return Err("--placement-mode fresh|other requires the placement-bench feature".into());
        }
        if widths.len() != 1 || seeds.len() != 1 || copy_ls.len() != 1 || drafter != "dflash2" {
            return Err("placement benchmark needs one DFlash2 width, seed and copy policy per process".into());
        }
        if placement_mode == "other" {
            let mut seen = std::collections::HashSet::new();
            for p in &prompts {
                if !seen.insert(read_u32(p)?) { return Err("other-prompt control must use distinct tokenized prompts".into()); }
            }
        }
    }
    // diagnosis: synchronize between the draft phases to time append / query / readout apart
    let prof = std::env::var_os("INKLING_DSPARK_PROF").is_some_and(|v| v == "1");
    let mut prof_ms = [0f64; 3];
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source env")?);
    let folded = || -> Result<(PathBuf, String), String> {
        let path = std::env::var_os("DSPARK_READOUT_FOLDED").map(PathBuf::from).or_else(||
            std::env::var_os("WS").map(|ws| PathBuf::from(ws).join(".cache/artifacts/dspark-native-readout/folded-valid-v1.safetensors"))
        ).ok_or("set DSPARK_READOUT_FOLDED or source env.sh")?;
        let sha = std::env::var("DSPARK_READOUT_FOLD_SHA256").unwrap_or_else(|_|
            "739a4a4e28f73a6467b134e2d90791ce285028da18dfa5a2b383d4faacf43f60".to_owned());
        Ok((path, sha))
    };
    let modes = Modes { projections: Arith::Fast, unembedding: Arith::Fast, experts: Arith::Fast,
        global_attention: Arith::Fast, local_attention: Arith::Fast, small_ops: Arith::Fast };
    let image = mode == "image";
    let tmax: usize = a.or("t-max", if image { 2048 } else { 256 })?;
    // Explicit legacy constructors remain available for historical experiments.
    let engine_name = a.or("engine", if a.0.contains_key("far") { "new" } else { "chat" }.to_owned())?;
    let serving = match engine_name.as_str() {
        "chat" => true, "new" => false, x => return Err(format!("unknown --engine {x}")),
    };
    if !serving && (a.0.contains_key("target-head") || fast_kv) {
        return Err("--target-head and --fast-kv require the serving engine (omit --far and --engine new)".into());
    }
    let capacity = if image || serving { MODEL_CONTEXT_TOKENS } else { a.or("capacity", 32768u64)? };
    let cfg = full_config(snapshot.clone(), Dtype::Fp8, capacity, tmax as u32, (0..24).collect(), arena);
    let t0 = Instant::now();
    let mut eng = if serving { Engine::new_for_serving(cfg, modes, fast_kv, image, head, dspark || dflash)? }
        else if image && far { Engine::new_for_images_with_far_nvfp4_window(cfg, modes, a.or("near-extents", 16u32)?)? }
        else if image { Engine::new_for_images(cfg, modes)? } else { Engine::new(cfg)? };
    if serving {
        println!("ENGINE serving fast_kv={fast_kv} target_head={head:?} draft_fp8_head={} capacity={capacity} proj_fmt={:?}", eng.rt.fp8_unembed, eng.rt.proj_fmt);
    }
    eng.modes = modes;
    let mut session = Session::new(&mut eng)?;
    // the document state every prompt starts from
    if image {
        eng.attach_residency(ResidencyConfig { resident_bytes: a.or("residency-mib", 6144u64)? * MIB, max_rows: tmax, mode: ResidencyMode::RouteDma,
            verify_initial_payload: false, poison_released_slots: false, poison_promotions: false })?;
        // --repair 1 (task exact-kv-mode bench; feature far-repair): fused hot-region repair (FusedRepairConfig::default_1m)
        // as fused_generate --mode repair: enabled before the attach, residency stays attached
        #[cfg(feature = "far-repair")]
        if a.or::<u32>("repair", 0)? == 1 { eng.enable_fused_repair(inkling_rt::far_repair::FusedRepairConfig::default_1m())?; }
        session.attach_image(&mut eng, Path::new(&a.get("image")?))?;
        // --truncate-for-timing N (task exact-kv-mode): cut the attached context to N rows for a speed measurement at a
        // shorter length (rings stay stale: outputs are not meaningful, the step cost is)
        if let Some(n) = a.0.get("truncate-for-timing") {
            let n: u64 = n.parse().map_err(|_| "bad --truncate-for-timing")?;
            eng.kv.truncate_for_timing(n).map_err(|e| e.to_string())?;
            session.tokens.truncate(n as usize);
            println!("TRUNCATED_FOR_TIMING n={}", eng.kv.n);
        }
        // --plain-prep 1 (feature far-repair): seal, compact and shrink the expert cache before the detach, as
        // fused_generate --mode plain (the image's far tail is unsealed; without this the detach can lack arena room)
        if a.or::<u32>("repair", 0)? == 1 {
            println!("REPAIR enabled (residency stays attached)");
        } else if serving {
            eng.settle_serving_image()?;
            println!("SERVING_SETTLED state(cold, events, ms)={:?}", eng.exact_kv_state());
        } else if eng.exact_kv_state().is_some() {
            // task exact-kv-mode (INKLING_EXACT_KV=1): nothing sealed; static cold alias instead of the detach
            eng.settle_exact_kv()?;
            println!("EXACT_SETTLED state(cold, events, ms)={:?}", eng.exact_kv_state());
        } else {
        #[cfg(feature = "far-repair")]
        if a.or::<u32>("plain-prep", 0)? == 1 {
            eng.seal_far_now()?;
            let (moved, bytes, rel) = eng.compact_kv()?;
            eng.set_residency_budget(a.or("prep-budget-mib", 14944u64)? * MIB)?;
            println!("PLAIN_PREP moved={moved} bytes={bytes} released={rel}");
        }
        // --seal-then-exact 1 (task exact-kv-adaptive-alias): the default far format sealed at the mount as above, then
        // instead of detaching (which needs every expert resident) the exact-mode alias keeps the coldest experts on
        // the host: the default configuration with a small (adaptive) alias. Rows appended later stay FP8 (exact mode
        // never seals while aliasing can make room).
        if a.or::<u32>("seal-then-exact", 0)? == 1 {
            eng.enable_exact_kv()?;
            eng.settle_exact_kv()?;
            println!("SEAL_THEN_EXACT state(cold, events, ms)={:?} far={:?}", eng.exact_kv_state(), eng.far_kv_stats());
        } else {
        eng.detach_residency()?;
        }
        }
        if let Ok((free, _)) = eng.rt.ctx.mem_info() { println!("DEVICE_FREE_MIB {}", free as u64 / MIB); }
        println!("IMAGE attached n={} far={:?} load_s={:.1}", eng.kv.n, eng.far_kv_stats(), t0.elapsed().as_secs_f64());
    }
    eng.use_graph = graph;
    eng.set_dspark_feature_capacity(tmax)?;
    // task dspark-lowbit-draft: INKLING_DQ_LOWBIT=fp8|nv4|bf16 loads a second draft query in that weight format; every
    // round both drafts are run on the same state and anchor: total variation per row and depth-1 acceptance
    // sum_x min(p, q) against the target row of the round (printed as DQ_LB lines; the run follows the main draft).
    let lowbit = match std::env::var("INKLING_DQ_LOWBIT").ok().as_deref() {
        None | Some("") => None,
        Some(f) => {
            std::env::set_var("INKLING_DQ_WFMT", f);
            let fmt = inkling_rt::dspark_query::WFmt::from_env()?;
            std::env::remove_var("INKLING_DQ_WFMT");
            let mut q = DSparkQuery::load_fmt(&eng, fmt)?;
            q.allow_partial_history = true;
            Some(q)
        }
    };
    let mut lowbit = lowbit;
    // INKLING_DQ_LOWBIT_FOLD=fp8: the low-bit arm also uses a readout whose fold matrix is e4m3
    let mut lowbit_readout = if std::env::var("INKLING_DQ_LOWBIT_FOLD").ok().as_deref() == Some("fp8") {
        let (folded, sha) = folded()?;
        Some(DSparkReadout::load_with_gpu_sampler_fold(&snapshot, &folded, &sha, true)?)
    } else { None };
    // task dflash2-engine: with --drafter dflash2 the DSpark query / readout are not loaded (resident MiB like for like)
    let mut ds_ctl = inkling_rt::width_ctl::WidthCtl::for_dspark();
    let mut df_ctl = inkling_rt::width_ctl::WidthCtl::for_dflash2();
    let ctl_carry = a.or("ctl-carry", 0u32)? == 1;
    let mut d = Draft {
        ctx: if dspark { Some(DSparkContext::load(&snapshot, ContextConfig { global_window: window, max_rows: tmax })?) } else { None },
        query: if !dspark { None } else { Some(DSparkQuery::load_with_window(&eng, inkling_rt::dspark_query::WFmt::from_env()?, window)?) },
        readout: if dspark {
            let (folded, sha) = folded()?;
            Some(DSparkReadout::load_with_gpu_sampler(&snapshot, &folded, &sha)?)
        } else { None },
        ver: DeviceVerifier::load()?,
        dfl: None,
        #[cfg(feature = "placement-bench")]
        host_draft_snapshot: match a.or::<u32>("placement-host-draft-snapshot", 0)? {
            0 => false,
            1 if !placement_mode.is_empty() && drafter == "dflash2" => true,
            _ => return Err("--placement-host-draft-snapshot requires placement-bench with DFlash 2".into()),
        },
    };
    if dflash {
        let path = dflash_path.as_deref().ok_or("set --dflash2 PATH for DFlash 2 weights")?;
        let f = DFlash2::load(&eng, path, tmax).map_err(|e|
            format!("DFlash 2 at {}: {e}; provide valid --dflash2 PATH or start with --drafter dspark", path.display()))?;
        println!("DFLASH2 fmt={:?} weight_mib={:.1} state_mib={:.1}", f.fmt, f.weight_bytes() as f64 / MIB as f64, f.state_bytes() as f64 / MIB as f64);
        println!("DFLASH2_BUFFERS weight_device_bytes={} state_device_bytes={} selector_device_bytes={} selector_pinned_host_bytes={}",
                 f.weight_bytes(), f.state_bytes(), f.selector_device_bytes(), f.selector_host_bytes());
        d.dfl = Some(f);
    }
    if let Some(q) = d.query.as_mut() { q.allow_partial_history = true; }
    let dspark_bytes = d.ctx.as_ref().map_or(0, |c| c.stats().device_buffer_bytes)
        + d.query.as_ref().map_or(0, |q| q.weight_bytes() + q.scratch_bytes())
        + d.readout.as_ref().map_or(0, DSparkReadout::gpu_buffer_bytes);
    let dflash2_bytes = d.dfl.as_ref().map_or(0, |f| f.weight_bytes() + f.state_bytes());
    println!("DRAFT_BUFFERS dspark_bytes={dspark_bytes} dflash2_bytes={dflash2_bytes}");
    let (free, total) = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
    println!("READY load_s={:.1} device_used_mib={} draft_weights_mib={} graph={graph} verify={} drafter={}", t0.elapsed().as_secs_f64(),
        (total - free) as u64 / MIB, d.query.as_ref().map_or(0, |q| q.weight_bytes() + d.readout.as_ref().map_or(0, |r| r.gpu_buffer_bytes())) as u64 / MIB,
        if host_verify { "host" } else { "device" }, drafter);
    let doc = if mode == "prefill" && a.0.contains_key("doc") { Some(read_u32(Path::new(&a.get("doc")?))?) } else { None };
    let ctx_len: usize = a.or("ctx", 4096)?;
    let doc_snap = if image { Some(session.snapshot(&mut eng)?.0) } else { None };
    #[cfg(feature = "placement-bench")]
    if !placement_mode.is_empty() {
        println!("PLACEMENT stage=prefeed cell=0 prompt=prefix mode={} {}", placement_mode, eng.bench_placement()?.receipt());
    }
    #[cfg(feature = "placement-bench")]
    let hit_probe = a.or::<u32>("placement-hit-probe", 0)? == 1;
    // --bulk FILE --bulk-len L: build the document by prefill (no draft taps); --feed FILE --feed-off O
    // --feed-len F: then teacher-force F more document rows with taps so the draft window is full before
    // the prompts. Both are done once; every prompt starts from that state.
    let mut doc_state = None;
    if a.0.contains_key("bulk") || a.0.contains_key("feed") {
        let b0 = Instant::now();
        if let Some(f) = a.0.get("bulk") {
            let toks = read_u32(Path::new(f))?;
            let len: usize = a.or("bulk-len", toks.len())?;
            for c in toks[..len].chunks(tmax) { session.append(&mut eng, c)?; }
        }
        d.reset_empty(eng.kv.n)?;
        if let Some(f) = a.0.get("feed") {
            let toks = read_u32(Path::new(f))?;
            let off: usize = a.or("feed-off", 0)?;
            let len: usize = a.or("feed-len", toks.len() - off)?;
            for c in toks[off..off + len].chunks(tmax) {
                let (_, view) = session.append_with_features(&mut eng, c)?;
                d.append(&view.ok_or("missing feed taps")?, c.len())?;
            }
        }
        println!("DOC n={} build_s={:.1} auto={:?} far={:?}", eng.kv.n, b0.elapsed().as_secs_f64(), eng.auto_alias_state(), eng.far_kv_stats());
        doc_state = Some((session.snapshot(&mut eng)?.0, d.save()?));
    }

    let mut tsv = BufWriter::new(File::create(out.join("rounds.tsv")).map_err(|e| e.to_string())?);
    writeln!(tsv, "cell\tprompt\tseed\twidth\tround\tposition\tphase\tsubmitted\tverified\taccepted\temitted\tdraft_ms\tverify_ms\tdecide_ms\tround_ms\temitted_ids\tcopy_l\tcopy_k").map_err(|e| e.to_string())?;
    // one-hot rows: 7 as before unless an arm needs more (task copy-chain-15)
    let onehot_rows = copy_ls.iter().copied().max().unwrap_or(0).max(spec_loop::MAX_WIDTH);
    let mut onehot = if copy_on { Some(inkling_rt::copy_prop::OneHotQ::new(onehot_rows)?) } else { None };
    let mut cells = BufWriter::new(File::create(out.join("cells.jsonl")).map_err(|e| e.to_string())?);
    let mut cell = 0usize;
    let mut plain_pit: Vec<f64> = Vec::new();
    #[cfg(feature = "placement-bench")]
    let mut base_placement = None;
    for (pi, p) in prompts.iter().enumerate() {
        let ids = read_u32(p)?;
        // ---- build the prompt state once: target snapshot + draft context copy
        if let Some((id, save)) = &doc_state { session.restore(&mut eng, *id)?; d.restore(save)?; }
        else if let Some(id) = doc_snap { session.restore(&mut eng, id)?; } else { session = Session::new(&mut eng)?; }
        #[cfg(feature = "placement-bench")]
        if !placement_mode.is_empty() {
            if let Some(base) = &base_placement {
                if placement_mode == "fresh" { eng.bench_restore_placement(base)?; }
                else { eng.bench_clear_graphs()?; }
            } else {
                eng.bench_clear_graphs()?;
            }
            let observed = eng.bench_placement()?;
            println!("PLACEMENT stage=document cell={pi} prompt={} mode={} {}", names[pi], placement_mode, observed.receipt());
            if base_placement.is_none() { base_placement = Some(observed); }
        }
        let pre = Instant::now();
        eng.begin_placement_prompt()?;
        let mut fed: Vec<u32> = Vec::new();
        if let Some(doc) = &doc {
            let n_doc = ctx_len.saturating_sub(ids.len()).min(doc.len());
            fed.extend_from_slice(&doc[..n_doc]);
        }
        fed.extend_from_slice(&ids);
        let start = eng.kv.n as usize;
        let first_kept = if conv { fed.len().saturating_sub(window) } else { 0 };
        if first_kept > 0 { for c in fed[..first_kept].chunks(tmax) { session.append(&mut eng, c)?; } }
        if doc_state.is_none() { d.reset_empty((start + first_kept) as u64)?; }
        for c in fed[first_kept..].chunks(tmax) {
            let (_, view) = session.append_with_features(&mut eng, c)?;
            let v = view.ok_or("missing prefill taps")?;
            d.append(&v, c.len())?;
        }
        let prefill_s = pre.elapsed().as_secs_f64();
        let (prompt_snap, _) = session.snapshot(&mut eng)?;
        let ctx_save = d.save()?;
        let context = eng.kv.n;
        // Match chat_core.next_gen's one spare position for closing an interrupted reply.
        let reply_room = capacity.min(MODEL_CONTEXT_TOKENS).min(eng.kv.cfg.capacity)
            .saturating_sub(context).saturating_sub(1) as usize;
        let natural_budget = max_thinking.map(|n| NaturalBudget::new(max_new, n, reply_room)).transpose()?;
        println!("PROMPT {} context={context} fed={} prefill_s={prefill_s:.2}", names[pi], fed.len());
        // copy index over the prompt state's log, built once per prompt; each cell rolls it back to here
        let mut cidx = if copy_on {
            let tb = Instant::now();
            let reserve = natural_budget.map_or(max_new, |b| b.thinking_limit + b.max_answer);
            let mut ix = inkling_rt::copy_prop::SuffixIndex::new(copy_k, session.tokens.len() + reserve + 64, copy_chain);
            ix.sync(&session.tokens);
            println!("COPY_INDEX prompt={} tokens={} build_ms={:.2} host_bytes={}", names[pi], ix.len(), tb.elapsed().as_secs_f64() * 1e3, ix.host_bytes());
            Some(ix)
        } else { None };
        let prompt_log_len = session.tokens.len();
        for (si, &seed0) in seeds.iter().enumerate() {
            // --seed-stride S: prompt i uses seed + i*S (distinct randomness per prompt for the PIT check)
            let seed = seed0 + pi as u64 * a.or("seed-stride", 0u64)?;
            let active_dflash = dflash && (!dspark || alternate_uses_dflash(pi, seed));
            let active_drafter = if active_dflash { "dflash2" } else if dspark { "dspark" } else { "none" };
            let wctl = if active_dflash { &mut df_ctl } else { &mut ds_ctl };
            for (period, (width, copy_l)) in cell_order(&conditions, pi + si, counterbalance).into_iter().enumerate() {
                let width = if length_default { spec_loop::default_width_for(context) } else { width };
                // task copy-chain-15: --cell-gap-ms G idles G ms before every cell (outside the timed region), so a long
                // benchmark hold runs in duty cycles and the card cools between cells
                if cell_gap_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(cell_gap_ms));
                    // --cell-cool-c C: then wait (up to 60 s) until nvidia-smi reads <= C degrees
                    if cell_cool_c > 0 {
                        let mut cooled = false;
                        for _ in 0..60 {
                            let t = std::process::Command::new("nvidia-smi").args(["--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
                                .output().ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u32>().ok());
                            if t.is_some_and(|t| t <= cell_cool_c) { cooled = true; break; }
                            std::thread::sleep(std::time::Duration::from_secs(1));
                        }
                        if !cooled { return Err(format!("cell {cell}: no temperature reading <= {cell_cool_c} C in 60 s")); }
                    }
                }
                session.restore(&mut eng, prompt_snap)?;
                #[cfg(feature = "placement-bench")]
                if !placement_mode.is_empty() {
                    println!("PLACEMENT stage=before cell={cell} prompt={} mode={} {}", names[pi], placement_mode, eng.bench_placement()?.receipt());
                }
                if let Some(ix) = cidx.as_mut() { ix.truncate(prompt_log_len); }
                let (mut copy_rounds, mut copy_sub, mut copy_acc, mut copy_cpu_ns) = (0usize, 0usize, 0usize, 0u128);
                // task copy-chain-15: the streak rule of this arm (None: chains of up to copy_l in every copy round)
                let mut streak = (copy_streak && copy_l > spec_loop::MAX_WIDTH)
                    .then(|| inkling_rt::copy_prop::Streak::new(spec_loop::MAX_WIDTH, copy_l));
                let (mut copy_long_rounds, mut copy_long_acc) = (0usize, 0usize);
                d.restore(&ctx_save)?;
                let policy = Sampling::Temperature { t: 1.0, seed };
                DECIDE_NS.store(0, Ordering::Relaxed);
                let dec = Instant::now();
                eng.begin_placement_reply()?;
                let (mut emitted, _) = session.generate(&mut eng, 1, policy, &[EOS])?;
                let first_token_ms = dec.elapsed().as_secs_f64() * 1e3;
                let mut budget = natural_budget;
                if let Some(b) = &mut budget { b.observe(&emitted); }
                let mut ph = phase_after(0, &emitted);
                let (mut rounds, mut verified, mut accepted) = (0usize, 0usize, 0usize);
                let mut phase_tok = [0usize; 3];
                let mut phase_steps = [0usize; 3];
                let mut phase_ms = [0f64; 3];
                let mut ad_hist: Vec<(usize, usize)> = Vec::new();
                let mut ad_since = 0usize;
                if width == WCTL && !ctl_carry { wctl.reset_acceptance(); }
                let (mut draft_tot, mut verify_tot) = (0f64, 0f64);
                if width == 0 && parity_env() {
                    // distribution control: the plain sampler's PIT under the same construction
                    while budget.map_or_else(|| max_new.saturating_sub(emitted.len()), |b| b.remaining(emitted.len())) > 0 && emitted.last() != Some(&EOS) {
                        // generate(1) forwards the pending token, then samples from the new row and leaves
                        // the sample pending: the row it used is in the logits buffer afterwards
                        let (tok, _) = session.generate(&mut eng, 1, policy, &[EOS])?;
                        let l = eng.logits_host(1)?;
                        let pos = session.tokens.len() as u64 - 1;
                        let x = tok[0] as usize;
                        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                        let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum();
                        let below: f64 = l[..x].iter().map(|&v| (v as f64 - m).exp()).sum::<f64>() / z;
                        let px = (l[x] as f64 - m).exp() / z;
                        let v = uniform(seed ^ 0x7069_745f_7465_7374, pos, 0x7069_74, 0);
                        plain_pit.push(below + v * px);
                        if let Some(b) = &mut budget { b.observe(&tok); }
                        emitted.extend(tok);
                        rounds += 1;
                    }
                } else if width == 0 {
                    // The legacy path generates the remainder in one call. With channel budgets,
                    // end each call at a marker so a long first chunk doesn't span the transition.
                    loop {
                        if budget.is_some() && emitted.last() == Some(&EOS) { break; }
                        let left = budget.map_or_else(|| max_new.saturating_sub(emitted.len()), |b| b.remaining(emitted.len()));
                        if left == 0 { break; }
                        let round_stops = budget.as_ref().map_or(&[EOS][..], NaturalBudget::round_stops);
                        let t = Instant::now();
                        let (rest, _) = session.generate(&mut eng, left, policy, round_stops)?;
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        let per = ms / rest.len().max(1) as f64;
                        for &tok in &rest {
                            phase_tok[ph as usize] += 1; phase_steps[ph as usize] += 1; phase_ms[ph as usize] += per;
                            ph = phase_after(ph, &[tok]);
                        }
                        if let Some(b) = &mut budget { b.observe(&rest); ph = b.phase; }
                        rounds += rest.len(); verify_tot += ms;
                        emitted.extend(rest);
                        if budget.is_none() { break; }
                    }
                }
                while width > 0 && emitted.last() != Some(&EOS) {
                    let left = budget.map_or_else(|| max_new.saturating_sub(emitted.len()), |b| b.remaining(emitted.len()));
                    if left == 0 { break; }
                    let round_stops = budget.as_ref().map_or(&[EOS][..], NaturalBudget::round_stops);
                    let pos = eng.kv.n;
                    let mut copy_k_round = 0usize;
                    let mut copy_src: Option<(usize, usize)> = None;
                    let n_round = session.tokens.len();
                    let r0 = Instant::now();
                    let dn0 = DECIDE_NS.load(Ordering::Relaxed);
                    let (sub, ver, acc, new, dms, vms);
                    // width 99 = adaptive: acceptance over the last 32 attempted drafts picks the width
                    // minimising cost(w) / E_w (E_w = sum_j alpha^j), costs from --costs; plain steps when
                    // that wins, with a width-2 probe every 16 plain tokens
                    let wr = if width == ADAPTIVE {
                        let alpha = (ad_hist.iter().map(|x: &(usize, usize)| x.0).sum::<usize>() as f64 + 2.8)
                            / (ad_hist.iter().map(|x| x.1).sum::<usize>() as f64 + 4.0);
                        let mut best = (f64::INFINITY, 0usize);
                        for (w, c) in costs.iter().enumerate() {
                            if *c <= 0.0 { continue; }
                            let e: f64 = (0..=w).map(|j| alpha.powi(j as i32)).sum();
                            if c / e < best.0 { best = (c / e, w); }
                        }
                        if best.1 == 0 && ad_since >= 16 { 2 } else { best.1 }
                    } else if width == WCTL { wctl.choose(pos) } else if length_default { spec_loop::default_width_for(pos) } else { width };
                    if (wr == 0 && left >= 2) || (budget.is_some() && (left == 1 || pos + 8 > capacity)) {
                        // plain step through the verify path with draft taps (k = 0: the bonus draw on the device)
                        let t = Instant::now();
                        let (block, f) = session.verify_sampled_block_device(&mut eng, &d.ver, &[], 0, 0, left, round_stops, seed, true)?;
                        vms = t.elapsed().as_secs_f64() * 1e3;
                        let f = f.ok_or("missing plain-step taps")?;
                        d.append(&f, block.emitted.len())?;
                        drop(f);
                        sub = 0; ver = 0; acc = 0; dms = 0.0;
                        new = block.emitted;
                        ad_since += 1;
                    } else if left < 2 || pos + 8 > capacity {
                        let t = Instant::now();
                        let (rest, _) = session.generate(&mut eng, 1, policy, &[EOS])?;
                        vms = t.elapsed().as_secs_f64() * 1e3;
                        sub = 0; ver = 0; acc = 0; dms = 0.0;
                        new = rest;
                    } else {
                        let anchor = *emitted.last().unwrap();
                        let steps = wr.min(left - 1);
                        let t = Instant::now();
                        // task chat-accept-tracker: the production rounds live in runtime/src/spec_loop.rs (shared with
                        // chat_server); the inline path below keeps the diagnostics (prof, host verify, low-bit arm, DQ checks)
                        let diag = prof || host_verify || lowbit.is_some() || std::env::var_os("INKLING_DQ_TV").is_some()
                            || (rounds == 0 && std::env::var_os("INKLING_DQ_CHECK").is_some());
                        // task copy-proposer-e2e: suffix match over the session log (incremental), timed as CPU cost
                        let cp = match (copy_l, cidx.as_mut()) {
                            (l, Some(ix)) if l > 0 => {
                                let tc = Instant::now();
                                ix.sync(&session.tokens);
                                let cap = if joint_copy_cap7 && (n_round as u64) >= inkling_rt::fwd::LONG_KV_FRONTIER { 7 } else { l };
                                let r = match streak.as_ref() {
                                    None => ix.propose(l.min(left - 1)).map(|(k, c)| (k, c[..c.len().min(cap)].to_vec())),
                                    Some(st) => ix.propose_src(l.min(left - 1)).map(|(k, s, c)| {
                                        let c = &c[..st.cap(n_round, s, c.len()).min(cap)];
                                        copy_src = Some((s, c.len()));
                                        (k, c.to_vec())
                                    }),
                                }.filter(|(_, c)| !copy_longer || c.len() > steps);
                                if r.is_none() { copy_src = None; }
                                copy_cpu_ns += tc.elapsed().as_nanos();
                                r
                            }
                            _ => None,
                        };
                        if let Some((k, drafts)) = cp {
                            // copy round: one-hot q rows, the existing exact device verifier, no draft this round
                            let (qp, ip) = onehot.as_mut().unwrap().write(&drafts)?;
                            dms = t.elapsed().as_secs_f64() * 1e3;
                            let tv = Instant::now();
                            let (block, fr) = session.verify_sampled_block_device(&mut eng, &d.ver, &drafts, qp, ip, left, round_stops, seed, true)?;
                            vms = tv.elapsed().as_secs_f64() * 1e3;
                            sub = block.submitted_draft_tokens;
                            let fr = fr.ok_or("missing committed verification taps")?;
                            let rows = block.emitted.len();
                            d.append(&fr, rows)?;
                            drop(fr);
                            ver = block.verified_draft_tokens; acc = block.accepted_draft_tokens;
                            new = block.emitted;
                            copy_k_round = k;
                            copy_rounds += 1; copy_sub += sub; copy_acc += acc;
                            if sub > spec_loop::MAX_WIDTH { copy_long_rounds += 1; copy_long_acc += acc; }
                        } else if active_dflash || !diag {
                            // task dflash2-engine: one DFlash 2 round, the shared exact device verifier; or DSpark's default round
                            let (block, fr, dm, vm) = if active_dflash {
                                spec_loop::dflash2_draft_verify(&mut session, &mut eng, d.dfl.as_mut().unwrap(), &d.ver, anchor, steps, left, round_stops, seed)?
                            } else {
                                spec_loop::dspark_draft_verify(&mut session, &mut eng, d.ctx.as_ref().ok_or("missing DSpark context")?, d.query.as_mut().unwrap(),
                                    d.readout.as_mut().unwrap(), &d.ver, anchor, steps, left, round_stops, seed)?
                            };
                            dms = dm; vms = vm;
                            sub = block.submitted_draft_tokens;
                            let fr = fr.ok_or("missing committed verification taps")?;
                            let rows = block.emitted.len();
                            d.append(&fr, rows)?;
                            drop(fr);
                            ver = block.verified_draft_tokens; acc = block.accepted_draft_tokens;
                            new = block.emitted;
                        } else {
                        let view = d.ctx.as_ref().ok_or("missing DSpark context")?.view()?;
                        if prof { view.stream().synchronize().map_err(|e| e.to_string())?; prof_ms[0] += t.elapsed().as_secs_f64() * 1e3; }
                        if rounds == 0 && std::env::var_os("INKLING_DQ_CHECK").is_some() {
                            // draft attention kernel check: old per-(row, head) kernel vs the shared-K/V one
                            std::env::set_var("INKLING_DQ_ATTN1", "1");
                            let a = d.query.as_mut().unwrap().run(&eng, &view, anchor)?.read_bf16_bytes()?;
                            std::env::remove_var("INKLING_DQ_ATTN1");
                            let b = d.query.as_mut().unwrap().run(&eng, &view, anchor)?.read_bf16_bytes()?;
                            let f = |x: &[u8]| -> Vec<f64> { x.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64).collect() };
                            let (fa, fb) = (f(&a), f(&b));
                            let num: f64 = fa.iter().zip(&fb).map(|(x, y)| (x - y) * (x - y)).sum();
                            let den: f64 = fa.iter().map(|x| x * x).sum();
                            let same = a.chunks_exact(2).zip(b.chunks_exact(2)).filter(|(x, y)| x == y).count();
                            println!("DQ_CHECK cell {cell} rel_l2 {:.3e} bit_equal {:.4}", (num / den).sqrt(), same as f64 / (a.len() / 2) as f64);
                        }
                        // INKLING_DQ_TV=1 (task dspark-draft-cost): total variation between the draft distributions of the
                        // reference attention (INKLING_DQ_ATTN1) and the default one, every round, same anchor and seed.
                        // |accept(q1) - accept(q2)| <= TV(q1, q2) for any target row, so this bounds the acceptance change.
                        if std::env::var_os("INKLING_DQ_TV").is_some() {
                            let mut got: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();
                            for attn1 in [true, false] {
                                if attn1 { std::env::set_var("INKLING_DQ_ATTN1", "1"); }
                                let qr = d.query.as_mut().unwrap().run(&eng, &view, anchor)?;
                                if attn1 { std::env::remove_var("INKLING_DQ_ATTN1"); }
                                let prop = d.readout.as_mut().unwrap().propose_device(&eng, &qr, &view, seed, steps)?;
                                drop(qr);
                                let mut b = vec![0u8; prop.ids.len() * VOCAB * 4];
                                inkling_rt::cuda::memcpy_dtoh(&mut b, prop.q_rows).map_err(|e| e.to_string())?;
                                got.push((prop.ids.clone(), b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()));
                            }
                            let ((ia, qa), (ib, qb)) = (got[0].clone(), got[1].clone());
                            let sm = |x: &[f32]| -> Vec<f64> { let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                                let e: Vec<f64> = x.iter().map(|&v| (v as f64 - m).exp()).collect(); let z: f64 = e.iter().sum(); e.iter().map(|v| v / z).collect() };
                            let mut tvs = Vec::new();
                            for j in 0..ia.len().min(ib.len()) {
                                let (pa, pb) = (sm(&qa[j * VOCAB..(j + 1) * VOCAB]), sm(&qb[j * VOCAB..(j + 1) * VOCAB]));
                                tvs.push(0.5 * pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum::<f64>());
                                if ia[j] != ib[j] { break; }  // later rows are conditioned on different draws
                            }
                            println!("DQ_TV cell {cell} round {rounds} tv {:?} same_ids {}", tvs.iter().map(|t| format!("{t:.2e}")).collect::<Vec<_>>(), ia == ib);
                        }
                        let mut lb_q0: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
                        if let Some(ql) = lowbit.as_mut() {
                            let mut got: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();
                            for low in [false, true] {
                                let qr = if low { ql.run(&eng, &view, anchor)? } else { d.query.as_mut().unwrap().run(&eng, &view, anchor)? };
                                let rd = match (low, lowbit_readout.as_mut()) { (true, Some(r)) => r, _ => d.readout.as_mut().unwrap() };
                                let prop = rd.propose_device(&eng, &qr, &view, seed, steps)?;
                                drop(qr);
                                let mut b = vec![0u8; prop.ids.len() * VOCAB * 4];
                                inkling_rt::cuda::memcpy_dtoh(&mut b, prop.q_rows).map_err(|e| e.to_string())?;
                                got.push((prop.ids.clone(), b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()));
                            }
                            let sm = |x: &[f32]| -> Vec<f64> { let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                                let e: Vec<f64> = x.iter().map(|&v| (v as f64 - m).exp()).collect(); let z: f64 = e.iter().sum(); e.iter().map(|v| v / z).collect() };
                            let mut tvs = Vec::new();
                            for j in 0..got[0].0.len().min(got[1].0.len()) {
                                let (pa, pb) = (sm(&got[0].1[j * VOCAB..(j + 1) * VOCAB]), sm(&got[1].1[j * VOCAB..(j + 1) * VOCAB]));
                                tvs.push(0.5 * pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum::<f64>());
                                if j == 0 { lb_q0 = Some((pa, pb, Vec::new())); }
                                if got[0].0[j] != got[1].0[j] { break; }
                            }
                            print!("DQ_LB cell {cell} round {rounds} tv {:?} same_ids {}", tvs.iter().map(|t| format!("{t:.3e}")).collect::<Vec<_>>(), got[0].0 == got[1].0);
                        }
                        let tq = Instant::now();
                        let qrows = d.query.as_mut().unwrap().run(&eng, &view, anchor)?;
                        if prof { view.stream().synchronize().map_err(|e| e.to_string())?; prof_ms[1] += tq.elapsed().as_secs_f64() * 1e3; }
                        let tr = Instant::now();
                        let (block, f) = if host_verify {
                            let prop = d.readout.as_mut().unwrap().propose(&eng, &qrows, &view, seed, steps)?;
                            drop(qrows);
                            dms = t.elapsed().as_secs_f64() * 1e3;
                            let t = Instant::now();
                            let r = session.verify_sampled_block_with_features(&mut eng, &prop.ids, &prop.logits, left, round_stops, seed)?;
                            vms = t.elapsed().as_secs_f64() * 1e3;
                            sub = prop.ids.len();
                            r
                        } else {
                            let prop = d.readout.as_mut().unwrap().propose_device(&eng, &qrows, &view, seed, steps)?;
                            drop(qrows);
                            prof_ms[2] += tr.elapsed().as_secs_f64() * 1e3;
                            dms = t.elapsed().as_secs_f64() * 1e3;
                            let t = Instant::now();
                            let r = session.verify_sampled_block_device(&mut eng, &d.ver, &prop.ids, prop.q_rows, prop.ids_ptr, left, round_stops, seed, true)?;
                            vms = t.elapsed().as_secs_f64() * 1e3;
                            sub = prop.ids.len();
                            r
                        };
                        let f = f.ok_or("missing committed verification taps")?;
                        let rows = block.emitted.len();
                        d.append(&f, rows)?;
                        drop(f);
                        if let Some((qa, qb, _)) = lb_q0.take() {
                            // the verify step's first logits row is the target distribution of the first draft position
                            let l = eng.logits_host(1)?;
                            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                            let e: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
                            let z: f64 = e.iter().sum();
                            let (mut aa, mut ab) = (0f64, 0f64);
                            for i in 0..VOCAB.min(e.len()) { let p = e[i] / z; aa += p.min(qa[i]); ab += p.min(qb[i]); }
                            println!(" alpha1 {aa:.5} {ab:.5}");
                        } else if lowbit.is_some() { println!(); }
                        ver = block.verified_draft_tokens; acc = block.accepted_draft_tokens;
                        new = block.emitted;
                        }
                    }
                    if let Some(st) = streak.as_mut() {
                        st.observe(n_round, if copy_k_round > 0 { copy_src } else { None }, acc, new.len());
                    }
                    if width == ADAPTIVE && sub > 0 {
                        ad_since = 0;
                        ad_hist.push((acc, acc + usize::from(acc < sub)));
                        while ad_hist.iter().map(|x| x.1).sum::<usize>() > 32 { ad_hist.remove(0); }
                    }
                    let decide_ms = (DECIDE_NS.load(Ordering::Relaxed) - dn0) as f64 * 1e-6;
                    let round_ms = r0.elapsed().as_secs_f64() * 1e3;
                    // copy rounds (task copy-proposer-e2e) are not drafter acceptance
                    if width == WCTL && sub > 0 && copy_k_round == 0 { wctl.observe(sub, acc, Some(round_ms)); }
                    draft_tot += dms; verify_tot += vms;
                    let p_now = ph as usize;
                    phase_tok[p_now] += new.len();
                    phase_steps[p_now] += 1;
                    phase_ms[p_now] += round_ms;
                    let reported_width = if length_default { wr } else { width };
                    writeln!(tsv, "{cell}\t{}\t{seed}\t{reported_width}\t{rounds}\t{pos}\t{ph}\t{sub}\t{ver}\t{acc}\t{}\t{dms:.4}\t{vms:.4}\t{decide_ms:.4}\t{round_ms:.4}\t{}\t{copy_l}\t{copy_k_round}",
                        names[pi], new.len(), new.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).map_err(|e| e.to_string())?;
                    ph = phase_after(ph, &new);
                    if let Some(b) = &mut budget { b.observe(&new); ph = b.phase; }
                    rounds += 1; verified += ver; accepted += acc;
                    emitted.extend(new);
                    #[cfg(feature = "placement-bench")]
                    if hit_probe && rounds <= 3 {
                        println!("PLACEMENT_HITS cell={cell} rounds={rounds} rows={} {}", sub+1, eng.bench_placement()?.receipt());
                    }
                }
                let dec_s = dec.elapsed().as_secs_f64();
                if prof { println!("PROF cell {cell} width {width} rounds {rounds} ms/round: append-wait {:.3} query {:.3} readout {:.3}",
                    prof_ms[0] / rounds as f64, prof_ms[1] / rounds as f64, prof_ms[2] / rounds as f64); prof_ms = [0.0; 3]; }
                let (pc, pm) = *DEVICE_PARITY.lock().unwrap();
                let line = format!("{{\"cell\":{cell},\"prompt\":\"{}\",\"seed\":{seed},\"width\":{width},\"verify\":\"{}\",\"graph\":{graph},\"context\":{context},\"prefill_s\":{prefill_s:.3},\"decode_s\":{dec_s:.4},\"emitted\":{},\"eos\":{},\"rounds\":{rounds},\"verified\":{verified},\"accepted\":{accepted},\"tokens_per_step\":{:.4},\"tok_s_after_first\":{:.3},\"draft_ms\":{draft_tot:.2},\"verify_ms\":{verify_tot:.2},\"decide_ms\":{:.2},\"phase_tokens\":{:?},\"phase_steps\":{:?},\"phase_ms\":[{:.2},{:.2},{:.2}],\"parity\":[{pc},{pm}],\"copy_l\":{copy_l},\"copy_k\":{copy_k},\"copy_rounds\":{copy_rounds},\"copy_submitted\":{copy_sub},\"copy_accepted\":{copy_acc},\"copy_cpu_ms\":{:.3},\"copy_index_bytes\":{}}}",
                    names[pi], if host_verify { "host" } else { "device" }, emitted.len(), emitted.last() == Some(&EOS),
                    (emitted.len() - 1) as f64 / rounds.max(1) as f64, (emitted.len() - 1) as f64 / dec_s,
                    DECIDE_NS.load(Ordering::Relaxed) as f64 * 1e-6, phase_tok, phase_steps, phase_ms[0], phase_ms[1], phase_ms[2],
                    copy_cpu_ns as f64 * 1e-6, cidx.as_ref().map_or(0, |x| x.host_bytes()));
                // task copy-chain-15: the streak fields only when the flag was given (cells.jsonl unchanged otherwise)
                let line = if copy_streak_flag {
                    format!("{},\"copy_streak\":{},\"copy_long_rounds\":{copy_long_rounds},\"copy_long_accepted\":{copy_long_acc}}}",
                        &line[..line.len() - 1], streak.is_some())
                } else { line };
                let line = if let Some(b) = budget {
                    format!("{},\"max_thinking\":{},\"effective_max_thinking\":{},\"max_answer\":{},\"thinking_tokens\":{},\"answer_tokens\":{},\"stop_reason\":\"{}\"}}",
                        &line[..line.len() - 1], b.max_thinking, b.thinking_limit, b.max_answer, b.thinking, b.answer,
                        b.stop_reason(emitted.last() == Some(&EOS), emitted.len()))
                } else { line };
                let line = format!("{},\"drafter\":\"{drafter}\",\"active_drafter\":\"{active_drafter}\",\"period\":{period}}}", &line[..line.len() - 1]);
                let line = if !placement_mode.is_empty() {
                    format!("{},\"first_token_ms\":{first_token_ms:.4},\"first_token\":{},\"prefill_ms\":{:.4}}}",
                            &line[..line.len()-1], emitted[0], prefill_s * 1000.0)
                } else { line };
                println!("CELL {line}");
                #[cfg(feature = "placement-bench")]
                if !placement_mode.is_empty() {
                    println!("PLACEMENT stage=after cell={cell} prompt={} mode={} {}", names[pi], placement_mode, eng.bench_placement()?.receipt());
                }
                if let Some(st) = eng.fused_repair_status() { println!("FUSED_CELL cell={} {st}", cell); }
                if let Some(x) = eng.exact_kv_state() { println!("EXACT_CELL cell={} (cold, events, ms)={x:?}", cell); }
                if let Some(x) = eng.exact_kv_adapt_stats() { println!("ADAPT_CELL cell={} {x:?}", cell); }
                // task spec-full-context-alias: the automatic alias (None = not engaged) and device memory after the cell
                if let Ok((free, total)) = eng.rt.ctx.mem_info() {
                    println!("AUTO_CELL cell={} n={} device_used_mib={} auto={:?}", cell, eng.kv.n, (total - free) as u64 / MIB, eng.auto_alias_state());
                }
                writeln!(cells, "{line}").map_err(|e| e.to_string())?;
                cells.flush().map_err(|e| e.to_string())?;
                tsv.flush().map_err(|e| e.to_string())?;
                cell += 1;
            }
        }
        session.release(&eng, prompt_snap)?;
    }
    // --max-fill FILE (task spec-full-context-alias): from the document state, with the drafter loaded, append FILE rows
    // (t-max chunks, then single rows) until the engine refuses or the capacity is reached: the maximum context.
    if let Some(f) = a.0.get("max-fill") {
        if let Some((id, save)) = &doc_state { session.restore(&mut eng, *id)?; d.restore(save)?; }
        else if let Some(id) = doc_snap { session.restore(&mut eng, id)?; }
        let toks = read_u32(Path::new(f))?;
        let t0 = Instant::now();
        let mut i = 0usize;
        let mut why = String::from("capacity");
        while i < toks.len() && eng.kv.n < capacity {
            let room = (capacity - eng.kv.n) as usize;
            let c = tmax.min(room).min(toks.len() - i);
            let c = if room > 2 * tmax { c } else { 1 };
            if let Err(e) = session.append(&mut eng, &toks[i..i + c]) { why = e; break; }
            i += c;
        }
        let n_fill = eng.kv.n;
        let (free, total) = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
        println!("MAXFILL n={n_fill} capacity={capacity} stop={why:?} fill_s={:.1} device_used_mib={} auto={:?}",
            t0.elapsed().as_secs_f64(), (total - free) as u64 / MIB, eng.auto_alias_state());
    }
    if !plain_pit.is_empty() {
        let b: Vec<u8> = plain_pit.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(out.join("pit_plain.f64"), b).map_err(|e| e.to_string())?;
    }
    let pit = DEVICE_PIT.lock().unwrap();
    if !pit.is_empty() {
        let b: Vec<u8> = pit.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(out.join("pit.f64"), b).map_err(|e| e.to_string())?;
        println!("PIT {} values written", pit.len());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
