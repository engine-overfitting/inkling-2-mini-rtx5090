//! Per-round draft width chosen online (task spec-width-control). Draft side only: the verifier is exact for any
//! proposal, so the width changes speed, never the output distribution.
//!
//! Each round picks the width w in 1..=7 maximising expected committed tokens per ms,
//!   E(w) = 1 + sum_{d <= w} prod_{i <= d} a_i,   cost(w) = ms per round of width w at the current context,
//! where a_d = P(draft d accepted | drafts 1..d-1 accepted). a_d is estimated from decayed, censored counts of the
//! rounds already run (depth d is observed only when the round's width was >= d and drafts 1..d-1 were accepted):
//! a shared logit shift of the drafter's prior depth profile is fitted to all observed depths (so unobserved depths move
//! with the observed ones), then each depth gets a Beta estimate centred on that shifted profile ("hybrid" in the
//! offline replay, experiments/width_control). Parameters (decay 0.8 per round, prior strength 8, profiles) were chosen
//! on training seeds of the dflash2-engine logs; results/2026-12-01-spec-width-control.
//!
//! cost(w): a table over context length (ms per round measured at widths 3 / 5 / 7, derived for 1 / 2 / 4 / 6, from the
//! dflash2-engine end-to-end logs at 4k / 32k / 240k / ~966k, linear in context between them), replaced per width by a
//! running mean of this session's own measured round times once a width has been run often enough.

pub const MAX_W: usize = 7;

/// Prior conditional acceptance by depth (training seeds, 4k / 32k, width-7 rounds).
pub const PRIOR_DFLASH2: [f64; MAX_W] = [0.750, 0.697, 0.714, 0.722, 0.715, 0.766, 0.783];
pub const PRIOR_DSPARK: [f64; MAX_W] = [0.697, 0.657, 0.669, 0.670, 0.652, 0.672, 0.634];

/// (context rows, ms per round at widths 1..=7), mean of the two drafters.
const COST_TABLE: [(f64, [f64; MAX_W]); 4] = [
    (4_200.0, [6.45, 7.15, 7.84, 8.44, 9.05, 9.54, 10.03]),
    (33_000.0, [6.81, 7.51, 8.20, 8.82, 9.44, 9.91, 10.39]),
    (240_000.0, [8.83, 9.52, 10.22, 10.84, 11.45, 11.93, 12.41]),
    (966_000.0, [13.50, 14.20, 14.89, 15.53, 16.17, 16.67, 17.16]),
];

pub fn table_cost(context: u64) -> [f64; MAX_W] {
    let n = context as f64;
    let t = &COST_TABLE;
    let (lo, hi) = if n <= t[0].0 { (0, 1) } else if n >= t[3].0 { (2, 3) } else {
        let i = (0..3).find(|&i| n <= t[i + 1].0).unwrap();
        (i, i + 1)
    };
    let f = (n - t[lo].0) / (t[hi].0 - t[lo].0);
    let f = if n <= t[0].0 { 0.0 } else { f };
    std::array::from_fn(|w| t[lo].1[w] + f * (t[hi].1[w] - t[lo].1[w]))
}

#[derive(Clone, Debug)]
pub struct WidthCtl {
    prior: [f64; MAX_W],
    pub gamma: f64,
    pub strength: f64,
    n: [f64; MAX_W],
    s: [f64; MAX_W],
    /// measured round ms per width: (sum, count)
    seen: [(f64, u32); MAX_W],
    pub min_seen: u32,
}

impl WidthCtl {
    pub fn new(prior: [f64; MAX_W]) -> Self {
        WidthCtl { prior: prior.map(|p| p.clamp(0.02, 0.98)), gamma: 0.8, strength: 8.0, n: [0.0; MAX_W], s: [0.0; MAX_W],
                   seen: [(0.0, 0); MAX_W], min_seen: 8 }
    }
    pub fn for_dflash2() -> Self { Self::new(PRIOR_DFLASH2) }
    pub fn for_dspark() -> Self { Self::new(PRIOR_DSPARK) }

    /// Forget the acceptance history (new text); the measured costs are kept.
    pub fn reset_acceptance(&mut self) { self.n = [0.0; MAX_W]; self.s = [0.0; MAX_W]; }

    /// Conditional acceptance estimates a_1..a_7.
    pub fn acceptance(&self) -> [f64; MAX_W] {
        let lp: [f64; MAX_W] = self.prior.map(|p| (p / (1.0 - p)).ln());
        let m = self.strength;
        let mut d = 0.0f64;
        for _ in 0..6 {
            let (mut g, mut h) = (-m * d * 0.25, -m * 0.25);
            for i in 0..MAX_W {
                let a = 1.0 / (1.0 + (-(lp[i] + d)).exp());
                g += self.s[i] - self.n[i] * a;
                h -= self.n[i] * a * (1.0 - a);
            }
            d -= g / h;
        }
        std::array::from_fn(|i| {
            let a = 1.0 / (1.0 + (-(lp[i] + d)).exp());
            (self.s[i] + m * a) / (self.n[i] + m)
        })
    }

    pub fn costs(&self, context: u64) -> [f64; MAX_W] {
        let mut c = table_cost(context);
        for w in 0..MAX_W {
            let (sum, k) = self.seen[w];
            if k >= self.min_seen { c[w] = sum / k as f64; }
        }
        c
    }

    /// Width for the next round at this context (number of target rows already committed).
    pub fn choose(&self, context: u64) -> usize {
        let a = self.acceptance();
        let c = self.costs(context);
        let (mut surv, mut e) = (1.0f64, 1.0f64);
        let (mut best, mut bw) = (f64::NEG_INFINITY, 1usize);
        for w in 1..=MAX_W {
            surv *= a[w - 1];
            e += surv;
            let v = e / c[w - 1];
            if v > best { best = v; bw = w; }
        }
        bw
    }

    /// Record a round: `width` drafts submitted, `accepted` of them accepted, `round_ms` measured (None = not timed).
    /// The cost mean is a recent window: older samples are halved once a width has 64 of them, so costs track context.
    pub fn observe(&mut self, width: usize, accepted: usize, round_ms: Option<f64>) {
        if width == 0 || width > MAX_W { return; }
        for i in 0..MAX_W { self.n[i] *= self.gamma; self.s[i] *= self.gamma; }
        let k = accepted.min(width);
        for d in 0..(k + 1).min(width) {
            self.n[d] += 1.0;
            if d < k { self.s[d] += 1.0; }
        }
        if let Some(ms) = round_ms {
            let e = &mut self.seen[width - 1];
            e.0 += ms; e.1 += 1;
            if e.1 >= 64 { e.0 *= 0.5; e.1 /= 2; }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_interpolates_in_context() {
        assert_eq!(table_cost(1000)[2], COST_TABLE[0].1[2]);
        let m = table_cost(136_500);
        assert!(m[6] > COST_TABLE[1].1[6] && m[6] < COST_TABLE[2].1[6]);
        assert!(table_cost(2_000_000)[0] > COST_TABLE[3].1[0]);
    }

    #[test]
    fn widens_on_easy_text_and_narrows_on_hard_text() {
        let mut c = WidthCtl::for_dflash2();
        for _ in 0..30 { let w = c.choose(4200); c.observe(w, w, None); }
        assert_eq!(c.choose(4200), 7);
        for _ in 0..30 { let w = c.choose(4200); c.observe(w, 0, None); }
        assert!(c.choose(4200) <= 2, "{}", c.choose(4200));
    }

    /// Same sequence as the Python replay controller (experiments/width_control/replay.py, Ctl hybrid, gamma 0.8,
    /// m 8, table costs at 32k): choices must agree.
    #[test]
    fn matches_python_reference() {
        let obs: [usize; 24] = [3, 0, 1, 7, 7, 2, 0, 5, 6, 7, 1, 0, 0, 2, 4, 7, 7, 7, 3, 1, 0, 6, 2, 5];
        let expect: [usize; 24] = include!("width_ctl_ref.txt");
        let mut c = WidthCtl::for_dflash2();
        for (i, &l) in obs.iter().enumerate() {
            let w = c.choose(33_000);
            assert_eq!(w, expect[i], "round {i}");
            c.observe(w, l.min(w), None);
        }
    }
}
