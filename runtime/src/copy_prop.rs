//! Task copy-proposer-e2e: a context-copy proposal for the speculative loop.
//!
//! When the session token log (prompt + generated so far, ending with the pending anchor) has an earlier occurrence
//! of its last `k >= K` tokens, the tokens that followed that occurrence are proposed as a chain with a one-hot q
//! and verified by the existing exact device verifier instead of running the drafter this round. A one-hot q is a
//! proposal distribution like any other (a deterministic function of the history), so the accept / residual rule
//! keeps the output distribution exactly p; nothing on the verify / target path changes.
//!
//! Match rule (copy-draft-profile's `suffix_copy`, made incremental): the longest earlier occurrence of a suffix of
//! the log, up to `KMAX` = 64 tokens, most recent on ties, among occurrences whose last K tokens equal the log's last
//! K tokens; the proposal is the up-to-L tokens that followed it. The index is an LZ77-style hash chain over K-grams:
//! `head[h]` = most recent end position of a K-gram with hash h, `prev[j]` = the previous end position with the same
//! hash. Host memory: 4 bytes per log token (`prev`) + a power-of-two head table (4 bytes per slot, >= 2x the log) +
//! the log copy itself (4 bytes per token). Appends and truncations are O(1) per token; a lookup walks at most
//! `max_chain` candidates of the chain (bounded work per round at any context).
use crate::cuda::{self, DeviceBuffer};
use crate::fwd::VOCAB;

/// Longest suffix match considered (as copy_stats.rs).
pub const KMAX: usize = 64;
const NONE: u32 = u32::MAX;

fn gram_hash(g: &[u32]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for &t in g {
        h = (h ^ t as u64).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 29;
    }
    h
}

/// Incremental suffix-match index over a token log. Invariant: every K-gram ending at j with K - 1 <= j <= len - 2 is
/// inserted (the gram ending at the last token is not: a candidate needs at least one following token).
pub struct SuffixIndex {
    k: usize,
    max_chain: usize,
    toks: Vec<u32>,
    prev: Vec<u32>,
    head: Vec<u32>,
    mask: u64,
}

impl SuffixIndex {
    /// `k`: minimum match length (the gate K); `capacity`: expected log length (sizes the head table, it is not a limit).
    pub fn new(k: usize, capacity: usize, max_chain: usize) -> Self {
        assert!(k >= 1 && k <= KMAX);
        let slots = (2 * capacity.max(1024)).next_power_of_two();
        SuffixIndex { k, max_chain: max_chain.max(1), toks: Vec::with_capacity(capacity), prev: Vec::with_capacity(capacity),
            head: vec![NONE; slots], mask: slots as u64 - 1 }
    }
    pub fn len(&self) -> usize { self.toks.len() }
    pub fn is_empty(&self) -> bool { self.toks.is_empty() }
    pub fn tokens(&self) -> &[u32] { &self.toks }
    /// Host bytes held (log copy, chain, head table).
    pub fn host_bytes(&self) -> usize { 4 * (self.toks.capacity() + self.prev.capacity() + self.head.len()) }

    fn slot(&self, end: usize) -> usize { (gram_hash(&self.toks[end + 1 - self.k..=end]) & self.mask) as usize }

    pub fn push(&mut self, t: u32) {
        self.toks.push(t);
        self.prev.push(NONE);
        // the gram ending at the previous last token now has a successor: insert it
        let n = self.toks.len();
        if n >= 2 && n - 2 + 1 >= self.k {
            let j = n - 2;
            let s = self.slot(j);
            self.prev[j] = self.head[s];
            self.head[s] = j as u32;
        }
    }
    /// Bring the index to `log`, which is the indexed log plus appended tokens or a truncation of it (the session's
    /// rollback). O(changed tokens): the shared prefix is not re-compared (only the last indexed token is checked; a
    /// mismatch there rebuilds from scratch).
    pub fn sync(&mut self, log: &[u32]) {
        if log.len() < self.toks.len() { self.truncate(log.len()); }
        if let Some(&last) = self.toks.last() {
            if log[self.toks.len() - 1] != last { self.truncate(0); }
        }
        for &t in &log[self.toks.len()..] { self.push(t); }
    }
    /// Keep the first `n` tokens (rollback): undo the insertions in reverse order, so every head is restored exactly.
    pub fn truncate(&mut self, n: usize) {
        while self.toks.len() > n {
            let len = self.toks.len();
            if len >= 2 && len - 2 + 1 >= self.k {
                let j = len - 2;
                let s = self.slot(j);
                debug_assert_eq!(self.head[s], j as u32);
                self.head[s] = self.prev[j];
                self.prev[j] = NONE;
            }
            self.toks.pop();
            self.prev.pop();
        }
    }
    /// The copy proposal at the current end: (match length k, up to `max_len` following tokens), or None when no
    /// earlier occurrence of the last K tokens exists.
    pub fn propose(&self, max_len: usize) -> Option<(usize, &[u32])> {
        self.propose_src(max_len).map(|(k, _, c)| (k, c))
    }
    /// `propose` plus the source start: the chain is log[start .. start + len] (task copy-chain-15's streak rule).
    /// The matched occurrence does not depend on `max_len`, so propose_src(15) cut to 7 tokens equals propose_src(7).
    pub fn propose_src(&self, max_len: usize) -> Option<(usize, usize, &[u32])> {
        let n = self.toks.len();
        if n < self.k + 1 || max_len == 0 { return None; }
        let h = &self.toks;
        let mut j = self.head[(gram_hash(&h[n - self.k..]) & self.mask) as usize];
        let (mut bk, mut bj) = (0usize, 0usize);
        let mut walked = 0;
        while j != NONE && walked < self.max_chain {
            let ju = j as usize;
            walked += 1;
            // exact extension backwards from the candidate end (hash collisions fail here)
            let mut k = 0;
            while k < KMAX && k <= ju && h[ju - k] == h[n - 1 - k] { k += 1; }
            if k >= self.k && k > bk { bk = k; bj = ju; if k == KMAX { break; } }
            j = self.prev[ju];
        }
        if bk == 0 { return None; }
        let end = (bj + 1 + max_len).min(n);
        Some((bk, bj + 1, &h[bj + 1..end]))
    }
}

/// Task copy-chain-15: chains longer than the base cap (up to `max`, <= 15 = a 16-row verify) only on a *streak*:
/// the previous round was a copy round whose whole chain was accepted, and this round's match continues the same
/// source alignment (source start - log length unchanged, i.e. the bonus token of that round equalled the source's
/// next token and the longest match still points there). Otherwise chains are cut to `base` (7) as without the rule.
/// Proposal side only: the state is a function of the committed log and of earlier rounds' outcomes, all fixed
/// before this round's verify draws (see results/2026-12-01-copy-chain-15, "Exactness").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Streak {
    pub base: usize,
    pub max: usize,
    /// after a fully accepted copy round: (log length after it, source start - log length at its start)
    last: Option<(usize, isize)>,
}

impl Streak {
    pub fn new(base: usize, max: usize) -> Self { Streak { base, max: max.max(base), last: None } }
    /// The cap without a streak (the chat lowers rule.l at run time with `copy L`).
    pub fn set_base(&mut self, base: usize) { self.base = base; self.max = self.max.max(base); }
    /// Largest chain to ask the index for this round.
    pub fn ask(&self) -> usize { self.max }
    /// Cut a proposal made at log length `n` (chain = log[start..start + chain.len()]) to the length this rule allows.
    /// A long chain is proposed only whole (len >= max): a 9..15-row verify step costs nearly a 16-row one (the second
    /// 8-row group of the local / global attention launches), so a shorter long chain is cut to `base` instead.
    pub fn cap(&self, n: usize, start: usize, len: usize) -> usize {
        let on = self.last == Some((n, start as isize - n as isize));
        if on && len >= self.max { self.max } else { len.min(self.base) }
    }
    /// After any round that started at log length `n`: `copied` = Some((source start, chain length)) for a copy round,
    /// `accepted` drafts kept, `emitted` tokens appended (accepted + bonus / correction).
    pub fn observe(&mut self, n: usize, copied: Option<(usize, usize)>, accepted: usize, emitted: usize) {
        self.last = match copied {
            Some((start, len)) if len > 0 && accepted == len && emitted == len + 1 => Some((n + emitted, start as isize - n as isize)),
            _ => None,
        };
    }
    /// Forget the streak (rollback / new reply).
    pub fn reset(&mut self) { self.last = None; }
}

/// Brute-force reference of the rule (copy_stats.rs `suffix_copy` restricted to k >= K and the chain bound ignored).
pub fn suffix_copy_ref(h: &[u32], kmin: usize, max_len: usize) -> Option<(usize, Vec<u32>)> {
    let n = h.len();
    if n < 2 { return None; }
    let (mut bk, mut bj) = (0usize, 0usize);
    for j in (0..n - 1).rev() {
        if h[j] != h[n - 1] { continue; }
        let mut k = 1;
        while k < KMAX && k <= j && h[j - k] == h[n - 1 - k] { k += 1; }
        if k > bk { bk = k; bj = j; if k == KMAX { break; } }
    }
    if bk < kmin { return None; }
    let end = (bj + 1 + max_len).min(n);
    Some((bk, h[bj + 1..end].to_vec()))
}

/// One-hot proposal rows on the device for the existing verifier: `rows` x VOCAB f32 logits, -inf except 0.0 at the
/// proposed id of each row, plus the ids. Only the entries that change are written each round (<= 2 x rows 4-byte
/// copies + one ids copy).
pub struct OneHotQ {
    pub q: DeviceBuffer,
    pub ids: DeviceBuffer,
    set: Vec<Option<u32>>,
}

impl OneHotQ {
    pub fn new(rows: usize) -> Result<Self, String> {
        let q = DeviceBuffer::alloc(rows * VOCAB * 4).map_err(|e| e.to_string())?;
        let row: Vec<u8> = (0..VOCAB).flat_map(|_| f32::NEG_INFINITY.to_le_bytes()).collect();
        for r in 0..rows { cuda::memcpy_htod(q.ptr + (r * VOCAB * 4) as u64, &row).map_err(|e| e.to_string())?; }
        let ids = DeviceBuffer::alloc(rows.max(1) * 4).map_err(|e| e.to_string())?;
        Ok(OneHotQ { q, ids, set: vec![None; rows] })
    }
    pub fn device_bytes(&self) -> usize { self.set.len() * VOCAB * 4 + self.set.len() * 4 }
    /// Point rows 0..drafts.len() at `drafts`; returns (q rows ptr, ids ptr).
    pub fn write(&mut self, drafts: &[u32]) -> Result<(u64, u64), String> {
        if drafts.len() > self.set.len() || drafts.iter().any(|&t| t as usize >= VOCAB) { return Err("one-hot q: bad drafts".into()); }
        let at = |r: usize, t: u32| self.q.ptr + ((r * VOCAB + t as usize) * 4) as u64;
        for (r, &t) in drafts.iter().enumerate() {
            if self.set[r] == Some(t) { continue; }
            if let Some(old) = self.set[r] { cuda::memcpy_htod(at(r, old), &f32::NEG_INFINITY.to_le_bytes()).map_err(|e| e.to_string())?; }
            cuda::memcpy_htod(at(r, t), &0f32.to_le_bytes()).map_err(|e| e.to_string())?;
            self.set[r] = Some(t);
        }
        let b: Vec<u8> = drafts.iter().flat_map(|t| t.to_le_bytes()).collect();
        if !b.is_empty() { cuda::memcpy_htod(self.ids.ptr, &b).map_err(|e| e.to_string())?; }
        Ok((self.q.ptr, self.ids.ptr))
    }
}

/// The switch: copy rounds when a suffix match of length >= `k` exists, chains of up to `l` tokens (l = 0: off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyRule { pub k: usize, pub l: usize }

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u32 { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*s >> 33) as u32 }

    #[test]
    fn index_matches_brute_force_and_rolls_back() {
        // small alphabet with planted repeats so long matches, ties and collisions all occur
        let mut s = 7u64;
        let mut log: Vec<u32> = Vec::new();
        for i in 0..3000 {
            if i % 97 == 50 && log.len() > 40 {
                let a = (lcg(&mut s) as usize) % (log.len() - 30);
                let run = 5 + (lcg(&mut s) as usize) % 25;
                let piece: Vec<u32> = log[a..a + run].to_vec();
                log.extend(piece);
            } else { log.push(lcg(&mut s) % 6); }
        }
        for kmin in [3usize, 6, 8] {
            let mut idx = SuffixIndex::new(kmin, 16, usize::MAX);
            for n in 1..log.len() {
                idx.push(log[n - 1]);
                if n % 7 != 0 { continue; }
                let got = idx.propose(15).map(|(k, c)| (k, c.to_vec()));
                let want = suffix_copy_ref(&log[..n], kmin, 15);
                assert_eq!(got, want, "kmin {kmin} n {n}");
            }
            // rollback: truncating and re-pushing restores identical answers
            let full: Vec<u32> = idx.tokens().to_vec();
            let before = idx.propose(7).map(|(k, c)| (k, c.to_vec()));
            let heads = idx.head.clone();
            idx.truncate(1234);
            assert_eq!(idx.propose(7).map(|(k, c)| (k, c.to_vec())), suffix_copy_ref(&full[..1234], kmin, 7));
            idx.sync(&full);
            assert_eq!(idx.head, heads);
            assert_eq!(idx.propose(7).map(|(k, c)| (k, c.to_vec())), before);
        }
    }

    #[test]
    fn streak_rule_cuts_and_extends() {
        // a log that repeats a 40-token source: the match continues the same alignment round after round
        let src: Vec<u32> = (100..140).collect();
        let mut log: Vec<u32> = src.clone();
        log.extend_from_slice(&src[..10]);
        let mut idx = SuffixIndex::new(8, 16, 64);
        idx.sync(&log);
        let mut st = Streak::new(7, 15);
        let (_, start, c) = idx.propose_src(st.ask()).unwrap();
        assert_eq!((start, c.len()), (10, 15));
        // no streak yet: cut to 7, identical to propose(7)
        assert_eq!(st.cap(log.len(), start, c.len()), 7);
        assert_eq!(idx.propose(7).unwrap().1, &c[..7]);
        // the 7 copies accepted + a bonus equal to the source's next token: the next match continues the alignment
        let n = log.len();
        st.observe(n, Some((start, 7)), 7, 8);
        log.extend_from_slice(&src[10..18]);
        idx.sync(&log);
        let (_, start2, c2) = idx.propose_src(st.ask()).unwrap();
        assert_eq!(start2 as isize - log.len() as isize, start as isize - n as isize);
        assert_eq!(st.cap(log.len(), start2, c2.len()), 15);
        // a partially accepted round, or a drafter round, ends the streak
        let mut st2 = st;
        st2.observe(log.len(), Some((start2, 15)), 14, 15);
        assert_eq!(st2.cap(log.len() + 15, start2 + 15, 15), 7);
        st2 = st;
        st2.observe(log.len(), None, 3, 4);
        assert_eq!(st2.cap(log.len() + 4, start2 + 4, 15), 7);
        // a bonus that differs from the source: another alignment (or none), cut to 7
        let n = log.len();
        st.observe(n, Some((start2, 15)), 15, 16);
        log.extend_from_slice(&src[18..33]);
        log.push(7);
        idx.sync(&log);
        if let Some((_, s3, c3)) = idx.propose_src(st.ask()) { assert!(st.cap(log.len(), s3, c3.len()) <= 7); }
        // a long chain that the source cannot fill to 15 is cut to 7
        let mut st3 = Streak::new(7, 15);
        st3.observe(100, Some((40, 7)), 7, 8);
        assert_eq!((st3.cap(108, 48, 15), st3.cap(108, 48, 12)), (15, 7));
        // a stale streak (log moved on without an observed round) does not fire
        assert_eq!(st.cap(log.len() + 1, start2 + 17, 15), 7);
    }

    #[test]
    fn no_match_below_k_and_overlapping_continuation() {
        let mut idx = SuffixIndex::new(4, 16, 64);
        for t in [1, 2, 3, 4, 9, 1, 2, 3] { idx.push(t); }
        assert_eq!(idx.propose(7), None); // only a 3-token match
        idx.push(4);
        assert_eq!(idx.propose(7).map(|(k, c)| (k, c.to_vec())), Some((4, vec![9, 1, 2, 3, 4])));
        // a periodic log copies its own suffix (LZ77 overlap)
        let mut idx = SuffixIndex::new(4, 16, 64);
        for _ in 0..5 { for t in [5, 6] { idx.push(t); } }
        let (k, c) = idx.propose(3).unwrap();
        assert_eq!((k, c.to_vec()), (8, vec![5, 6]));
    }
}
