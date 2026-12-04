//! Manager tests on the CPU backend with small dimensions, so every boundary of session.md is cheap
//! to hit: W = 16, R = 4, conv taps 3, E = 8, capacity 64 positions.

use super::*;
use crate::arena::{NoEviction, Owner, SlotId};
use crate::kvtest::{new_cpu, Driver, Synthetic};
use crate::mem::CpuMem;

const E: u64 = 8;
const W: u32 = 16;
const R: u32 = 4;

fn small(draft: bool) -> KvConfig {
    let mut c = KvConfig {
        e: E,
        capacity: 64,
        t_max: 40,
        kinds: vec![KindSpec {
            name: "target".into(),
            global: Some(GlobalSpec { streams: 2, row_elems: 4, dtype_new: Dtype::Bf16 }),
            rings: vec![
                RingSpec { name: "swa".into(), keep: W, extra: R, row_bytes: vec![8; 4], tile: 4 },
                RingSpec { name: "conv".into(), keep: 3, extra: R, row_bytes: vec![6, 6, 12, 12], tile: 1 },
                RingSpec { name: "head".into(), keep: 1, extra: R, row_bytes: vec![10], tile: 1 },
            ],
        }],
    };
    if draft {
        c.kinds.push(KindSpec {
            name: "draft".into(),
            global: Some(GlobalSpec { streams: 1, row_elems: 4, dtype_new: Dtype::Bf16 }),
            rings: vec![RingSpec { name: "draft-swa".into(), keep: W, extra: R, row_bytes: vec![8; 2], tile: 4 }],
        });
    }
    c
}

fn mgr(draft: bool) -> KvManager<CpuMem> {
    new_cpu(small(draft), 4, 4096, 1)
}

fn cows(m: &KvManager<CpuMem>) -> u64 {
    m.counters.cow_copies
}

#[test]
fn append_at_every_boundary_and_wrap() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.check(&mut m).unwrap(); // n = 0: zero rings, empty log
    // sizes chosen to land on 1, K=3, R=4, R+1, E=8, W=16, cap=20, and to wrap the ring in one chunk
    for (t, b) in [(1, 1), (2, 1), (1, 1), (4, 2), (5, 2), (3, 3), (8, 3), (30, 4), (1, 5)] {
        d.append(&mut m, t, b, &mut NoEviction).unwrap();
        d.check(&mut m).unwrap_or_else(|e| panic!("after +{t}: {e}"));
    }
    assert_eq!(m.n, 55);
    assert_eq!(cows(&m), 0, "pure appends never copy");
}

#[test]
fn append_t_equal_r_is_in_place_and_r_plus_one_is_staged() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 20, 1, &mut NoEviction).unwrap();
    let p = m.begin_append(R as u64, &mut NoEviction).unwrap();
    assert!(p.in_place[0].iter().all(|x| *x));
    m.cancel().unwrap();
    let p = m.begin_append(R as u64 + 1, &mut NoEviction).unwrap();
    assert!(p.in_place[0].iter().all(|x| !*x));
    m.cancel().unwrap();
    d.check(&mut m).unwrap();
    d.append(&mut m, R as u64, 2, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
    d.append(&mut m, R as u64 + 1, 3, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
    // both kept the full rollback horizon R
    d.truncate(&mut m, 29 - R as u64).unwrap();
    d.check(&mut m).unwrap();
}

#[test]
fn capacity_is_exact() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 40, 1, &mut NoEviction).unwrap();
    d.append(&mut m, 24, 1, &mut NoEviction).unwrap();
    assert_eq!(m.n, 64);
    assert_eq!(m.begin_append(1, &mut NoEviction).unwrap_err(), KvError::CapacityExceeded);
    d.check(&mut m).unwrap();
}

#[test]
fn non_extent_aligned_capacity_refuses_padding_without_mutating_state() {
    let mut cfg = small(false);
    cfg.capacity = 61;
    let mut m = new_cpu(cfg, 4, 4096, 1);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 40, 1, &mut NoEviction).unwrap();
    d.append(&mut m, 21, 1, &mut NoEviction).unwrap();
    let owners = m.elastic.resident();
    assert_eq!(m.n, 61);
    assert_eq!(m.begin_append(1, &mut NoEviction).unwrap_err(), KvError::CapacityExceeded);
    assert!(m.plan.is_none());
    assert_eq!(m.elastic.resident(), owners);
    d.check(&mut m).unwrap();
}

#[test]
fn append_position_overflow_is_rejected_before_allocation() {
    let mut m = mgr(false);
    m.n = u64::MAX;
    let owners = m.elastic.resident();
    assert_eq!(m.begin_append(1, &mut NoEviction).unwrap_err(), KvError::CapacityExceeded);
    assert_eq!(m.n, u64::MAX);
    assert!(m.plan.is_none());
    assert_eq!(m.elastic.resident(), owners);
}

#[test]
fn truncate_within_horizon_and_refuse_beyond() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 30, 1, &mut NoEviction).unwrap();
    assert_eq!(m.truncate(30 - R as u64 - 1), Err(KvError::NeedsReplay { position: 25 }));
    d.truncate(&mut m, 26).unwrap();
    d.check(&mut m).unwrap();
    // the horizon does not reach back further after a truncate (no data was resurrected)
    assert!(matches!(m.truncate(25), Err(KvError::NeedsReplay { .. })));
    // a divergent append, then rollback within the new horizon
    d.append(&mut m, 3, 2, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
    d.truncate(&mut m, 27).unwrap();
    d.check(&mut m).unwrap();
    d.truncate(&mut m, 26).unwrap();
    d.check(&mut m).unwrap();
    // truncate to the current length and to 0 positions beyond (no-ops)
    d.truncate(&mut m, 26).unwrap();
    assert!(m.truncate(27).is_err());
}

#[test]
fn truncate_exactly_at_an_extent_edge_and_across() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 3 * E - 2, 1, &mut NoEviction).unwrap(); // 22, 3 extents
    d.append(&mut m, 3, 1, &mut NoEviction).unwrap(); // 25, 4 extents
    assert_eq!(m.kinds[0].log.len(), 4);
    d.truncate(&mut m, 3 * E).unwrap(); // exactly at the edge: the 4th extent is dropped
    assert_eq!(m.kinds[0].log.len(), 3);
    assert_eq!(m.elastic.stats().kv_used, 3 * units_per_extent(&m));
    d.check(&mut m).unwrap();
    d.append(&mut m, 2, 2, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
    d.truncate(&mut m, 3 * E - 1).unwrap(); // across the edge back into extent 2
    assert_eq!(m.kinds[0].log.len(), 3);
    d.append(&mut m, 4, 3, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
    assert_eq!(cows(&m), 0, "nobody else held the tail");
}

fn units_per_extent(m: &KvManager<CpuMem>) -> u64 {
    m.cfg.kinds[0].global.as_ref().unwrap().extent_bytes(E, Dtype::Bf16).div_ceil(m.elastic.kv_unit())
}

#[test]
fn append_crossing_two_extent_boundaries() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 5, 1, &mut NoEviction).unwrap();
    d.append(&mut m, 2 * E + 2, 2, &mut NoEviction).unwrap(); // 5 -> 23: rows in extents 0, 1, 2
    assert_eq!(m.kinds[0].log.len(), 3);
    d.check(&mut m).unwrap();
}

#[test]
fn cancel_after_extents_were_opened() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 6, 1, &mut NoEviction).unwrap();
    let used = m.elastic.stats().kv_used;
    d.write_planned(&mut m, 2 * E, 9, &mut NoEviction).unwrap(); // opens 2 extents, staged rings
    assert_eq!(m.kinds[0].log.len(), 3);
    m.cancel().unwrap();
    assert_eq!(m.kinds[0].log.len(), 1);
    assert_eq!(m.elastic.stats().kv_used, used);
    d.check(&mut m).unwrap();
    // an in-place append that is cancelled leaves the state at n readable, and the next append works
    d.write_planned(&mut m, 3, 9, &mut NoEviction).unwrap();
    m.cancel().unwrap();
    d.check(&mut m).unwrap();
    d.append(&mut m, 3, 2, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
}

#[test]
fn snapshot_restore_both_placements_and_fast_path() {
    for placement in [Placement::Gpu, Placement::Host] {
        let mut m = mgr(false);
        let mut d = Driver::new(&Synthetic, &m.cfg);
        d.append(&mut m, 21, 1, &mut NoEviction).unwrap();
        let s = m.snapshot(placement).unwrap();
        let hs = d.hist.clone();
        // a short continuation, then restore: the rings still hold the window -> no copy
        d.append(&mut m, 2, 2, &mut NoEviction).unwrap();
        assert!(!d.restore(&mut m, &s, &hs).unwrap(), "fast path expected");
        d.check(&mut m).unwrap();
        // a long continuation overwrites the window -> restore copies it back
        d.append(&mut m, 30, 3, &mut NoEviction).unwrap();
        assert!(d.restore(&mut m, &s, &hs).unwrap());
        d.check(&mut m).unwrap();
        d.append(&mut m, 5, 7, &mut NoEviction).unwrap();
        d.check(&mut m).unwrap();
        // a divergent rewrite inside the window, then restore: copy (the epochs say rewritten)
        let mut m = mgr(false);
        let mut d = Driver::new(&Synthetic, &m.cfg);
        d.append(&mut m, 21, 1, &mut NoEviction).unwrap();
        let s = m.snapshot(placement).unwrap();
        let hs = d.hist.clone();
        d.truncate(&mut m, 19).unwrap();
        d.append(&mut m, 3, 6, &mut NoEviction).unwrap(); // positions 19, 20 rewritten by branch 6
        assert!(d.restore(&mut m, &s, &hs).unwrap());
        d.check(&mut m).unwrap();
        assert_eq!(m.counters.restores_without_copy, 0);
    }
}

#[test]
fn restore_inside_the_tail_then_append_copies_one_bounded_tail() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 2 * E + 3, 1, &mut NoEviction).unwrap(); // tail = extent 2, 3 rows
    let s = m.snapshot(Placement::Gpu).unwrap();
    let hs = d.hist.clone();
    d.append(&mut m, 4, 2, &mut NoEviction).unwrap(); // extends the shared tail at the frontier: no copy
    assert_eq!(cows(&m), 0);
    let later = m.snapshot(Placement::Host).unwrap(); // claims 7 rows of the tail
    let hl = d.hist.clone();
    d.restore(&mut m, &s, &hs).unwrap();
    d.append(&mut m, 1, 3, &mut NoEviction).unwrap(); // `later` claims rows 3..7: copy the tail
    assert_eq!(cows(&m), 1);
    assert_eq!(m.counters.cow_bytes, 3 * 8 * 2 * 2, "only the 3 valid rows of each plane");
    d.check(&mut m).unwrap();
    d.restore(&mut m, &later, &hl).unwrap();
    d.check(&mut m).unwrap();
    // with `later` released, restoring `s` and appending copies nothing more
    drop(later);
    d.restore(&mut m, &s, &hs).unwrap();
    d.append(&mut m, 2, 4, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 1);
    d.check(&mut m).unwrap();
}

#[test]
fn fork_both_sides_append_at_the_same_frontier() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 10, 1, &mut NoEviction).unwrap();
    let base = m.snapshot(Placement::Gpu).unwrap();
    let hb = d.hist.clone();
    let child = m.fork(&base);
    assert_eq!(m.counters.snapshot_copy_bytes, m.snapshot_bytes(), "fork copied nothing");
    // first writer (the parent, resident): appends at the frontier, no copy
    d.append(&mut m, 3, 2, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 0);
    let parent = m.snapshot(Placement::Host).unwrap();
    let hp = d.hist.clone();
    // second writer (the child, activated): same frontier, must copy
    d.restore(&mut m, &child, &hb).unwrap();
    d.append(&mut m, 3, 3, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 1);
    d.check(&mut m).unwrap();
    d.restore(&mut m, &parent, &hp).unwrap();
    d.check(&mut m).unwrap();
    drop((base, child));
}

#[test]
fn released_state_returns_all_units() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 30, 1, &mut NoEviction).unwrap();
    let s = m.snapshot(Placement::Gpu).unwrap();
    let f = m.fork(&s);
    m.reset().unwrap();
    assert!(m.elastic.stats().kv_used > 0, "parked: still referenced");
    drop(s);
    assert!(m.elastic.stats().kv_used > 0, "the fork still references the extents and the ring copy");
    drop(f);
    assert_eq!(m.elastic.stats().kv_used, 0);
    assert!(m.elastic.release_free_kv() > 0);
    assert_eq!(m.elastic.stats().kv_carved, 0);
}

#[test]
fn background_reader_is_not_disturbed_by_foreground_appends() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, E + 2, 1, &mut NoEviction).unwrap();
    assert!(m.read_full_extent(0, 1).is_none(), "the tail is open");
    let rd = m.read_full_extent(0, 0).unwrap();
    let mut before = vec![0u8; rd.bytes() as usize];
    m.mem.read(rd.loc(), &mut before).unwrap();
    d.append(&mut m, 3 * E, 2, &mut NoEviction).unwrap(); // the foreground keeps appending elsewhere
    let n = m.n;
    d.truncate(&mut m, n - 1).unwrap();
    d.append(&mut m, 1, 3, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 0, "the reader does not cause copies of other extents");
    d.check(&mut m).unwrap();
    let mut after = vec![0u8; rd.bytes() as usize];
    m.mem.read(rd.loc(), &mut after).unwrap();
    assert_eq!(before, after);
}

#[test]
fn rewrite_inside_a_held_full_extent_copies() {
    // E = 8, R = 4: truncating back into a full extent is possible when the window reaches it
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, E, 1, &mut NoEviction).unwrap(); // extent 0 full
    let rd = m.read_full_extent(0, 0).unwrap();
    let mut before = vec![0u8; rd.bytes() as usize];
    m.mem.read(rd.loc(), &mut before).unwrap();
    d.truncate(&mut m, E - 2).unwrap(); // back inside extent 0
    d.append(&mut m, 3, 2, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 1, "the reader claims all rows: copy");
    d.check(&mut m).unwrap();
    let mut after = vec![0u8; rd.bytes() as usize];
    m.mem.read(rd.loc(), &mut after).unwrap();
    assert_eq!(before, after);
    // without a reader, the same rewrite happens in place
    drop(rd);
    d.truncate(&mut m, E - 2).unwrap();
    d.append(&mut m, 3, 3, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 1);
    d.check(&mut m).unwrap();
}

#[test]
fn durable_extents_are_never_written_in_place() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, E, 1, &mut NoEviction).unwrap();
    *m.kinds[0].log[0].ext.state.lock().unwrap() = ExtentState::Durable; // as session-swap would
    let id = m.kinds[0].log[0].ext.id;
    d.truncate(&mut m, E - 1).unwrap();
    d.append(&mut m, 1, 2, &mut NoEviction).unwrap();
    assert_eq!(cows(&m), 1);
    assert_eq!(m.kinds[0].log[0].ext.supersedes, Some(id));
    d.check(&mut m).unwrap();
}

#[test]
fn draft_kind_is_just_data() {
    let mut m = mgr(true);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    for t in [1, 7, 20, 3] {
        d.append(&mut m, t, t as u32, &mut NoEviction).unwrap();
        d.check(&mut m).unwrap();
    }
    let s = m.snapshot(Placement::Gpu).unwrap();
    let hs = d.hist.clone();
    d.append(&mut m, 30, 9, &mut NoEviction).unwrap();
    d.restore(&mut m, &s, &hs).unwrap();
    d.check(&mut m).unwrap();
    // the draft's extents are a quarter of the target's (1 stream vs 2 here), and both use one unit size
    let b = m.extent_bytes();
    assert_eq!(b[0], 2 * b[1]);
}

/// Evicts the lowest owners first (a stand-in for the measured ranking).
struct Lowest(u64);
impl EvictionPolicy for Lowest {
    fn choose_victims(&mut self, units: u64, resident: &[(SlotId, Owner)]) -> Vec<SlotId> {
        let mut r = resident.to_vec();
        r.sort_by_key(|x| x.1);
        let mut got = 0;
        let mut v = Vec::new();
        for (id, _) in r {
            if got >= units {
                break;
            }
            got += id.units as u64;
            v.push(id);
        }
        self.0 += v.len() as u64;
        v
    }
}

#[test]
fn extents_claim_expert_slots_through_the_policy_and_give_them_back() {
    // 1 MiB arena, slots of 4 KiB filling the whole elastic region: extents must evict
    let mut m = new_cpu(small(false), 1, 4096, 1);
    let cap0 = m.elastic.stats().units_capacity;
    assert!(cap0 > 4);
    for i in 0..cap0 {
        m.elastic.alloc_slot(1, i as u32).unwrap();
    }
    let mut d = Driver::new(&Synthetic, &m.cfg);
    let mut pol = Lowest(0);
    // without a policy the append fails cleanly and changes nothing
    assert!(matches!(m.begin_append(4, &mut NoEviction), Err(KvError::Resource(_))));
    assert_eq!(m.kinds[0].log.len(), 0);
    assert!(m.plan.is_none());
    d.append(&mut m, 30, 1, &mut pol).unwrap();
    d.check(&mut m).unwrap();
    assert_eq!(pol.0, 1, "one 4 KiB slot makes room for all four 128 B extents");
    assert_eq!(m.elastic.stats().units_used, cap0 - 1);
    // releasing the session's extents gives the space back to the slot side
    m.reset().unwrap();
    assert!(m.elastic.release_free_kv() > 0);
    assert_eq!(m.elastic.stats().units_capacity, cap0);
    assert!(m.elastic.alloc_slot(1, 999).is_some());
}

/// Random sequences of every operation against the oracle; checks after each step that every byte a
/// kernel would read is right, and at the end that all units come back.
#[test]
fn random_operation_sequences_match_the_oracle() {
    for seed in 1..=6u64 {
        let mut rng = crate::util::Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut m = mgr(seed % 2 == 0);
        let mut d = Driver::new(&Synthetic, &m.cfg);
        let mut snaps: Vec<(Snapshot, Vec<u32>)> = Vec::new();
        let mut branch = 1;
        let mut stats = [0u32; 6];
        // oracle of the rollback horizon: per ring, every position in [lo, n) is still in the ring
        let rings: Vec<(u64, u64)> = m.cfg.kinds.iter().flat_map(|k| k.rings.iter().map(|r| (r.keep as u64, r.cap() as u64))).collect();
        let mut lo = vec![0u64; rings.len()];
        let mut snap_lo: Vec<Vec<u64>> = Vec::new();
        for _step in 0..1500 {
            let op = rng.next_u32() % 100;
            if op < 45 {
                let t = match rng.next_u32() % 4 {
                    0 => 1,
                    1 => 1 + (rng.next_u32() % R) as u64,
                    2 => R as u64 + 1,
                    _ => 1 + (rng.next_u32() % 40) as u64,
                };
                branch += 1;
                match d.append(&mut m, t, branch, &mut NoEviction) {
                    Ok(()) => {
                        stats[0] += 1;
                        for (i, &(_, cap)) in rings.iter().enumerate() {
                            lo[i] = lo[i].max(m.n.saturating_sub(cap));
                        }
                    }
                    Err(KvError::CapacityExceeded) => {
                        let s = m.snapshot(if rng.next_u32() % 2 == 0 { Placement::Gpu } else { Placement::Host });
                        drop(s);
                        m.reset().unwrap();
                        d.hist.clear();
                        lo.fill(0);
                    }
                    Err(e) => panic!("append: {e}"),
                }
            } else if op < 65 {
                let back = (rng.next_u32() % (2 * R + 2)) as u64;
                let p = m.n.saturating_sub(back);
                match d.truncate(&mut m, p) {
                    Ok(()) => stats[1] += 1,
                    Err(KvError::NeedsReplay { .. }) => {
                        let must = rings.iter().zip(&lo).all(|(&(keep, _), &l)| p.saturating_sub(keep) >= l);
                        assert!(!must, "refused a truncate the ring can serve (p {p}, lo {lo:?})");
                    }
                    Err(e) => panic!("truncate: {e}"),
                }
            } else if op < 75 && snaps.len() < 6 {
                let pl = if rng.next_u32() % 2 == 0 { Placement::Gpu } else { Placement::Host };
                if let Ok(s) = m.snapshot(pl) {
                    snaps.push((s, d.hist.clone()));
                    snap_lo.push(lo.clone());
                    stats[2] += 1;
                }
            } else if op < 87 && !snaps.is_empty() {
                let i = (rng.next_u32() as usize) % snaps.len();
                let h = snaps[i].1.clone();
                let copied = d.restore(&mut m, &snaps[i].0, &h).unwrap();
                for (j, &(keep, _)) in rings.iter().enumerate() {
                    // a copy brings back exactly `keep` rows; the fast path keeps at least those
                    lo[j] = if copied { m.n.saturating_sub(keep) } else { m.n.saturating_sub(keep).max(snap_lo[i][j]).min(m.n.saturating_sub(keep)) };
                }
                stats[3] += 1;
            } else if op < 92 && !snaps.is_empty() {
                let i = (rng.next_u32() as usize) % snaps.len();
                let f = m.fork(&snaps[i].0);
                let h = snaps[i].1.clone();
                let l = snap_lo[i].clone();
                snaps.push((f, h));
                snap_lo.push(l);
                stats[4] += 1;
            } else if op < 97 && !snaps.is_empty() {
                let i = (rng.next_u32() as usize) % snaps.len();
                snaps.swap_remove(i);
                snap_lo.swap_remove(i);
            } else {
                let t = 1 + (rng.next_u32() % 20) as u64;
                let n0 = m.n;
                if d.write_planned(&mut m, t, 777, &mut NoEviction).is_ok() {
                    m.cancel().unwrap();
                    for (i, &(keep, cap)) in rings.iter().enumerate() {
                        let extra = cap - keep;
                        if t <= extra {
                            lo[i] = lo[i].max((n0 + t).saturating_sub(cap)); // in-place rows overwrote these
                        }
                    }
                    stats[5] += 1;
                }
            }
            d.check(&mut m).unwrap_or_else(|e| panic!("seed {seed} step {_step}: {e}"));
        }
        assert!(stats.iter().all(|s| *s > 0), "every op exercised: {stats:?}");
        drop(snaps);
        m.reset().unwrap();
        assert_eq!(m.elastic.stats().kv_used, 0, "seed {seed}: units leaked");
    }
}

#[test]
fn slot_runs_cover_and_wrap() {
    assert_eq!(slot_runs(10, 3, 4), vec![(3, 0, 4)]);
    assert_eq!(slot_runs(10, 8, 5), vec![(8, 0, 2), (0, 2, 3)]);
    assert_eq!(slot_runs(10, 20, 10), vec![(0, 0, 10)]);
    assert_eq!(slot_runs(10, 25, 10), vec![(5, 0, 5), (0, 5, 5)]);
    assert!(slot_runs(10, 4, 0).is_empty());
}

/// Fill external owners up to the current boundary, leaving a lower relocation hole.
/// Consume the sub-slot slack so the next snapshot must cross an occupied allocation.
fn fragmented_snapshot_owners<M: Mem>(m: &KvManager<M>) -> Option<KvUnits> {
    let mut slots = Vec::new();
    while let Some(slot) = m.elastic.alloc_slot(1, slots.len() as Owner) { slots.push(slot); }
    assert!(slots.len() >= 3);
    m.elastic.free_slot(slots[0]);
    let stats = m.elastic.stats();
    let gap = (stats.boundary - stats.highest_used_unit_end.unwrap()) / stats.kv_unit;
    (gap > 0).then(|| m.elastic.alloc_kv_no_moves(gap, 1).unwrap().0)
}

#[test]
fn strict_snapshot_preserves_fragmented_owners_and_explicit_path_reports_moves() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 20, 1, &mut NoEviction).unwrap();
    let _slack = fragmented_snapshot_owners(&m);
    let owners = m.elastic.resident();
    let (used, carved) = (m.elastic.stats().kv_used, m.elastic.stats().kv_carved);
    assert!(matches!(m.snapshot(Placement::Gpu), Err(KvError::SnapshotAllocation(NoMoveError::WouldMoveSlots))));
    assert_eq!(m.elastic.resident(), owners);
    assert_eq!((m.elastic.stats().kv_used, m.elastic.stats().kv_carved), (used, carved));
    let host = m.snapshot(Placement::Host).unwrap();
    assert_eq!(host.copy.loc.space, crate::mem::Space::Host);
    assert_eq!(m.elastic.resident(), owners);
    let (gpu, moves) = m.snapshot_with_policy(Placement::Gpu, &mut NoEviction).unwrap();
    assert_eq!(gpu.copy.loc.space, crate::mem::Space::Dev);
    assert_eq!(moves.iter().map(|m| m.relocated.len()).sum::<usize>(), 1);
    assert!(moves.iter().all(|m| m.evicted.is_empty()));
    assert_ne!(m.elastic.resident(), owners);
    d.check(&mut m).unwrap();
    // Both private ring copies hold the same state; no expert payload is modeled in this test.
    let mut gpu_bytes = vec![0; gpu.copy.bytes as usize];
    let mut host_bytes = vec![0; host.copy.bytes as usize];
    m.mem.read(gpu.copy.loc, &mut gpu_bytes).unwrap();
    m.mem.read(host.copy.loc, &mut host_bytes).unwrap();
    assert_eq!(gpu_bytes, host_bytes);
}

#[test]
fn strict_snapshot_capacity_failure_is_typed_and_host_still_works() {
    let mut m = mgr(false);
    let stats = m.elastic.stats();
    let all_units = (stats.end - stats.base) / stats.kv_unit;
    let (_all, _) = m.elastic.alloc_kv_no_moves(all_units, 1).unwrap();
    assert!(matches!(m.snapshot(Placement::Gpu), Err(KvError::SnapshotAllocation(NoMoveError::NoCapacity))));
    assert_eq!(m.snapshot(Placement::Host).unwrap().copy.loc.space, crate::mem::Space::Host);
}

struct FailingSnapshotMem {
    cpu: CpuMem,
    fail_copy: bool,
}
impl Mem for FailingSnapshotMem {
    fn dev_base(&self) -> u64 { 0 }
    fn copy(&mut self, ops: &[crate::mem::CopyOp]) -> Result<(), String> {
        if self.fail_copy {
            self.fail_copy = false;
            // Simulate a failure after some private destination bytes were already written.
            self.cpu.copy(&ops[..ops.len().min(1)])?;
            Err("injected snapshot copy failure".into())
        } else { self.cpu.copy(ops) }
    }
    fn write(&mut self, dst: Loc, data: &[u8]) -> Result<(), String> { self.cpu.write(dst, data) }
    fn read(&mut self, src: Loc, out: &mut [u8]) -> Result<(), String> { self.cpu.read(src, out) }
    fn zero(&mut self, dst: Loc, bytes: u64) -> Result<(), String> { self.cpu.zero(dst, bytes) }
}

#[test]
fn snapshot_copy_failure_retains_backing_until_drain_and_keeps_logical_state() {
    let cfg = small(false);
    let (layout, offs) = crate::kvtest::layout_for(&cfg, 4 * crate::arena::MIB, 4096, &[]).unwrap();
    let (_, stage_bytes) = crate::kvtest::staging_layout(&cfg);
    let mem = FailingSnapshotMem { cpu: CpuMem::new(layout.arena_bytes as usize, (stage_bytes + crate::arena::MIB) as usize), fail_copy: false };
    let mut m = KvManager::new(cfg, mem, Elastic::new(&layout), &offs, HostPool::new(stage_bytes, crate::arena::MIB)).unwrap();
    let mut d = Driver::new(&Synthetic, &m.cfg);
    d.append(&mut m, 20, 7, &mut NoEviction).unwrap();
    let _slack = fragmented_snapshot_owners(&m);
    let owners = m.elastic.resident();
    let used = m.elastic.stats().kv_used;
    let holder_count = m.kinds[0].log[0].ext.holders();
    m.mem.fail_copy = true;
    assert!(matches!(m.snapshot_with_policy(Placement::Gpu, &mut NoEviction), Err(KvError::Resource(_))));
    assert!(m.failed_snapshot_backing.is_some());
    assert!(m.elastic.stats().kv_used > used, "queued-copy destination must not be recycled");
    assert!(matches!(m.snapshot(Placement::Host), Err(KvError::Busy)));
    assert_eq!(m.n, 20);
    assert_eq!(m.counters.snapshot_copy_bytes, 0);
    assert_eq!(m.kinds[0].log[0].ext.holders(), holder_count);
    assert!(m.plan.is_none());
    assert_ne!(m.elastic.resident(), owners, "explicit moving allocation already changed owners; caller must reconcile");
    // CPU copy has synchronously finished, modeling Engine's successful context drain.
    m.release_failed_snapshot_after_drain();
    assert_eq!(m.elastic.stats().kv_used, used);
    d.check(&mut m).unwrap();
    assert!(m.snapshot(Placement::Host).is_ok());
}

#[test]
fn compaction_moves_extents_into_upper_holes_and_releases_the_carve() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    let u = units_per_extent(&m);
    // occupy the top two extents' worth of units, so the session's extents land below them
    let (blocker, _) = m.elastic.alloc_kv_no_moves(2 * u, u).unwrap();
    d.append(&mut m, 30, 1, &mut NoEviction).unwrap(); // 4 extents, the last one open
    d.check(&mut m).unwrap();
    let carved = m.elastic.stats().kv_carved;
    assert_eq!(carved, 6 * u);
    drop(blocker);
    assert_eq!(m.elastic.release_free_kv(), 0, "the hole is not at the edge");
    let (moved, bytes) = m.compact_extents().unwrap();
    assert!(moved >= 2, "the extents below the hole move up (packing from the top moves all four)");
    assert!(bytes > 0);
    d.check(&mut m).unwrap();
    assert_eq!(m.elastic.release_free_kv(), 2 * u);
    assert_eq!(m.elastic.stats().kv_carved, 4 * u);
    // appends, truncation and a second compaction (nothing to move) still work
    d.append(&mut m, 9, 2, &mut NoEviction).unwrap();
    d.check(&mut m).unwrap();
    assert_eq!(m.compact_extents().unwrap().0, 0);
    d.truncate(&mut m, 36).unwrap();
    d.check(&mut m).unwrap();
}

#[test]
fn compaction_skips_extents_shared_with_a_snapshot() {
    let mut m = mgr(false);
    let mut d = Driver::new(&Synthetic, &m.cfg);
    let u = units_per_extent(&m);
    let (blocker, _) = m.elastic.alloc_kv_no_moves(2 * u, u).unwrap();
    d.append(&mut m, 30, 1, &mut NoEviction).unwrap();
    let snap = m.snapshot(Placement::Host).unwrap();
    drop(blocker);
    assert_eq!(m.compact_extents().unwrap().0, 0, "every extent is held by the snapshot too");
    d.check(&mut m).unwrap();
    drop(snap);
}
