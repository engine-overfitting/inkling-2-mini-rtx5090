//! Exact expert placement, owned privately by Engine. This is not session/model state.
//!
//! Engine must keep this field before Runtime, destroy graphs and drain all streams before field
//! destruction, and retain the manager after an activation/prepare error. Load does not publish
//! aliases; install the returned manager into Engine before calling activate. Detaching is legal
//! only after restore_all_resident succeeds. Never call Runtime::publish_slot_table while attached.
//! The route-DMA mode is eager-only. AliasOnly.prepare is a strict no-op and is graph-safe.
//!
//! Integration sequence (the fwd.rs owner applies this seam):
//! - Require all 24 Engine.loaded flags; load host backing, store RefCell<Option<...>> before rt,
//!   then activate. Load/activate/set_budget/restore are idle operations, never inside capture.
//! - Before begin_append, obtain the manager's owned eviction_policy snapshot. On success clone
//!   AppendPlan.moves and apply_boundary_moves before any target kernel or graph launch. On failure,
//!   first cancel any pending KV plan (begin_append can fail during table publication after setting
//!   plan=Some), then reconcile_after_failed_append even though no AppendPlan was returned. Elastic
//!   may retain earlier relocations/evictions. If cancel fails call poison; no pool/alias repair can
//!   clear that owner-state latch. Reject retry if cancellation or reconciliation fails.
//! - After the "experts" probe (which may overwrite router IDs), borrow the manager for exactly one
//!   prepare(&rt, layer, ids, T) call; release that RefCell borrow before any further probe/kernel.
//! - A prepare error is reported, even when exact aliases were successfully restored. Use the usual
//!   KV cancel path, calling poison if cancellation fails. No host/D2H callback is permitted in graph capture: gate graph execution with
//!   supports_graph_capture; check is_ready separately before every forward.
//! - At detach, restore_all_resident must succeed before taking the Option. At final Engine Drop,
//!   destroy graph executables and drain all streams before the manager's field drops; rt remains
//!   alive during mapped-buffer destruction. On unrecoverable CUDA errors buffers are retained until
//!   process exit, rather than freeing memory a device may still read.
//!
//! Accounting and semantics:
//! - All 24 native expert payloads are pinned/mapped once, unchanged (about 14.594 GiB for this model).
//!   Budget counts actual Elastic slot units: NVFP4 uses one, MXFP8 two adjacent units. Padding counts.
//!   AliasOnly reserves no cache. The CUDA arena allocation is never freed/resized by this module.
//! - The pool is reserved outside forward. prepare performs no GPU allocation or Elastic allocation;
//!   its fixed CPU buffers/arrays are also reused. No expert is dropped on overflow: its pointer stays
//!   an exact host alias. Current-route hits and newly promoted current keys cannot be evicted.
//! - LRU age is a deterministic route counter; ties use (layer, expert), misses use first occurrence.
//!   No RNG is read or changed. Cache ages, pool placement and hit counters are residency metadata,
//!   not token/KV/conv state, and may be discarded after boundary changes without changing arithmetic.
//! - On pool movement the implementation intentionally invalidates all cached copies and republishes
//!   aliases. It does not claim to preserve cache warmth or copy overlapping relocation sources.
//! - CPU tests cover policy, publication eligibility, owner reconciliation and real Elastic growth.
//!   GPU payload equality, injected CUDA failures, graph teardown, full-model parity and performance
//!   remain integration gates; this module alone establishes none of those measured results.

use crate::arena::{align_up, BoundaryMove, EvictionPolicy, Owner, SlotId, ALIGN};
use crate::cuda::{self, Stream};
use crate::engine::{Runtime, SLOT_TABLES};
use crate::loader::{self, CopyItem, Dst, LoadOptions};
use crate::model::{ExpertGeometry, N_EXPERTS, N_LAYERS};
use std::ffi::c_void;

const KEYS: usize = N_EXPERTS * N_LAYERS;

/// Existing static placement leases the lowest available one-unit addresses, then binds all
/// two-unit experts first. Holes between leases cannot hold a two-unit expert. Testing each
/// cold prefix also covers nonmonotone changes in pair capacity when the leased prefix shrinks.
fn static_prefix_for_slots(slots: &[u32], costs: &[usize], min_cold: usize) -> usize {
    let mut pairs_by_prefix = Vec::with_capacity(slots.len()+1);
    let mut pairs = 0;
    let mut unmatched: Option<u32> = None;
    pairs_by_prefix.push(pairs);
    for &slot in slots {
        if unmatched.and_then(|last| last.checked_add(1)) == Some(slot) {
            pairs += 1;
            unmatched = None;
        } else {
            unmatched = Some(slot);
        }
        pairs_by_prefix.push(pairs);
    }
    let mut units: usize = costs[min_cold..].iter().sum();
    let mut doubles = costs[min_cold..].iter().filter(|&&c| c == 2).count();
    for (i,&cost) in costs.iter().enumerate().skip(min_cold) {
        if pairs_by_prefix.get(units).is_some_and(|&capacity| capacity >= doubles) { return i; }
        units -= cost;
        doubles -= usize::from(cost == 2);
    }
    costs.len()
}

#[cfg(test)]
#[test]
fn static_cold_forecast_matches_physical_first_fit_with_holes() {
    for mask in 0..32 {
        let slots: Vec<u32> = (0..5).filter(|i| (1 << i) & mask != 0).collect();
        for widths in 0..8 {
            let costs: Vec<usize> = (0..3).map(|i| 1 + ((widths >> i) & 1)).collect();
            for start in 0..=3 {
                let expected = (start..=3).find(|&k| {
                    let units = costs[k..].iter().sum::<usize>();
                    if units > slots.len() { return false; }
                    let leases = slots[..units].iter().map(|&unit| Some(SlotId { unit, units:1 })).collect();
                    let mut policy = Policy::new([1;N_LAYERS], leases);
                    for &width in &[2,1] {
                        for (expert,&cost) in costs[k..].iter().enumerate() {
                            if cost != width { continue; }
                            let Some(run) = policy.run(cost,None) else { return false };
                            for &i in &run[..cost] { policy.occupied[i] = Some(expert); }
                        }
                    }
                    true
                }).unwrap();
                assert_eq!(static_prefix_for_slots(&slots,&costs,start),expected, "{slots:?} {costs:?}");
            }
        }
    }
}
const POOL_OWNER: Owner = 0x8000_0000;
const POISON: u8 = 0xa5;
#[cfg(feature = "placement-bench")]
#[path = "placement_bench_residency.rs"]
pub(crate) mod placement_bench;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyMode {
    AliasOnly,
    RouteDma,
}

#[derive(Clone, Debug)]
pub struct ResidencyConfig {
    /// Physical Elastic slot bytes, including padding, not quantized payload bytes.
    pub resident_bytes: u64,
    pub max_rows: usize,
    pub mode: ResidencyMode,
    /// Expensive correctness controls, disabled for timing.
    pub verify_initial_payload: bool,
    pub poison_released_slots: bool,
    pub poison_promotions: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PrepareStats {
    pub distinct: usize,
    pub hits: usize,
    pub promotions: usize,
    pub fallback: usize,
    pub evictions: usize,
    pub promotion_payload_bytes: u64,
    pub reserved_slot_bytes: u64,
    pub resident_payload_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cached {
    leases: [usize; 2],
    units: usize,
    stamp: u64,
    valid: bool,
}

/// Minimal undo record for an alias exchange. Slot ownership in Elastic stays fixed.
struct AliasChange { promoted: usize, victim: Option<(usize, Cached)> }

struct Plan {
    unique: [usize; N_EXPERTS],
    n: usize,
    promote: [usize; N_EXPERTS],
    np: usize,
    evict: [usize; KEYS],
    ne: usize,
    hits: usize,
    fallback: usize,
}
impl Plan {
    fn new() -> Self {
        Self {
            unique: [0; N_EXPERTS],
            n: 0,
            promote: [0; N_EXPERTS],
            np: 0,
            evict: [0; KEYS],
            ne: 0,
            hits: 0,
            fallback: 0,
        }
    }
}

/// Pure CPU policy. All route-time storage is allocated in new/reset_pool, not prepare.
#[derive(Clone)]
struct Policy {
    costs: [usize; N_LAYERS],
    leases: Vec<Option<SlotId>>,
    order: Vec<usize>,
    occupied: Vec<Option<usize>>,
    entries: [Option<Cached>; KEYS],
    clock: u64,
}
impl Policy {
    fn new(costs: [usize; N_LAYERS], leases: Vec<Option<SlotId>>) -> Self {
        let mut out = Self {
            costs,
            leases: vec![],
            order: vec![],
            occupied: vec![],
            entries: [None; KEYS],
            clock: 0,
        };
        out.reset_pool(leases);
        out
    }
    fn reset_pool(&mut self, leases: Vec<Option<SlotId>>) {
        self.leases = leases;
        self.order = (0..self.leases.len())
            .filter(|&i| self.leases[i].is_some())
            .collect();
        self.order.sort_by_key(|&i| self.leases[i].unwrap().unit);
        self.occupied = vec![None; self.leases.len()];
        self.entries.fill(None);
    }
    fn clear(&mut self) {
        self.entries.fill(None);
        self.occupied.fill(None);
    }
    fn remove(&mut self, key: usize) {
        if let Some(c) = self.entries[key].take() {
            for &i in &c.leases[..c.units] {
                self.occupied[i] = None;
            }
        }
    }
    /// Reserve each promotion's matching slot and submit its copy. On error a prefix may be in
    /// flight. The owner keeps readiness closed until all slots are recovered or published.
    fn stage_swaps(&mut self, promote: &[usize], demote: &[Option<usize>], changes: &mut Vec<AliasChange>,
                   mut submit: impl FnMut(usize, SlotId) -> Result<u64, String>) -> Result<(usize, u64), String> {
        let mut n = 0;
        let mut bytes = 0;
        for (&p, &victim) in promote.iter().zip(demote) {
            if self.entries[p].is_some() { continue; }
            let units = self.costs[p / N_EXPERTS];
            let (leases, previous) = if let Some(d) = victim {
                let c = self.entries[d].ok_or("alias swap victim is not resident")?;
                if c.units != units { return Err("alias swap slot units differ".into()); }
                self.remove(d);
                (c.leases, Some((d, c)))
            } else {
                let Some(free) = self.run(units, None) else { continue };
                (free, None)
            };
            changes.push(AliasChange { promoted: p, victim: previous });
            for &i in &leases[..units] { self.occupied[i] = Some(p); }
            self.entries[p] = Some(Cached { leases, units, stamp: 1, valid: true });
            bytes += submit(p, self.leases[leases[0]].unwrap())?;
            n += 1;
        }
        Ok((n, bytes))
    }
    fn undo_swaps(&mut self, changes: &[AliasChange],
                  mut restore: impl FnMut(usize, SlotId) -> Result<(), String>) -> Result<(), String> {
        for change in changes.iter().rev() {
            self.remove(change.promoted);
            if let Some((key, old)) = change.victim {
                let slot = self.leases[old.leases[0]].ok_or("alias rollback lost a slot lease")?;
                restore(key, slot)?;
                for &i in &old.leases[..old.units] { self.occupied[i] = Some(key); }
                self.entries[key] = Some(old);
            }
        }
        Ok(())
    }
    fn run(&self, units: usize, protected: Option<&[bool; KEYS]>) -> Option<[usize; 2]> {
        for (p, &a) in self.order.iter().enumerate() {
            let free = |i: usize| match self.occupied[i] {
                None => true,
                Some(k) => protected.map(|v| !v[k]).unwrap_or(false),
            };
            if !free(a) {
                continue;
            }
            if units == 1 {
                return Some([a, a]);
            }
            let Some(&b) = self.order.get(p + 1) else {
                continue;
            };
            if free(b)
                && self.leases[a].unwrap().unit.checked_add(1) == Some(self.leases[b].unwrap().unit)
            {
                return Some([a, b]);
            }
        }
        None
    }
    /// Task exact-kv-adaptive-alias: a free run of `units` leases wholly below slot unit `limit`.
    fn run_below(&self, units: usize, limit: u32) -> Option<[usize; 2]> {
        let below = |i: usize| self.leases[i].is_some_and(|id| id.unit + 1 <= limit);
        for (p, &a) in self.order.iter().enumerate() {
            if self.occupied[a].is_some() || !below(a) { continue; }
            if units == 1 { return Some([a, a]); }
            let Some(&b) = self.order.get(p + 1) else { continue };
            if self.occupied[b].is_none() && below(b)
                && self.leases[a].unwrap().unit.checked_add(1) == Some(self.leases[b].unwrap().unit) {
                return Some([a, b]);
            }
        }
        None
    }
    fn plan(&mut self, layer: usize, ids: &[i32]) -> Result<Plan, String> {
        if layer >= N_LAYERS
            || ids.is_empty()
            || ids.iter().any(|&i| !(0..N_EXPERTS as i32).contains(&i))
        {
            return Err("invalid layer/route IDs".into());
        }
        if self.entries.iter().flatten().any(|e| !e.valid) {
            return Err("unfinished previous cache publication".into());
        }
        let next = self.clock.checked_add(1).ok_or("cache clock overflow")?;
        let mut p = Plan::new();
        let mut seen = [false; N_EXPERTS];
        let mut protected = [false; KEYS];
        for &id in ids {
            let e = id as usize;
            if !seen[e] {
                seen[e] = true;
                p.unique[p.n] = layer * N_EXPERTS + e;
                p.n += 1;
            }
        }
        // Protect every current hit before handling any early miss, independent of route order.
        for &key in &p.unique[..p.n] {
            if let Some(c) = self.entries[key].as_mut() {
                c.stamp = next;
                protected[key] = true;
                p.hits += 1;
            }
        }
        self.clock = next;
        for j in 0..p.n {
            let key = p.unique[j];
            if self.entries[key].is_some() {
                continue;
            }
            let units = self.costs[layer];
            // Do not evict anything if even removing every non-current key cannot create a run.
            if self.run(units, Some(&protected)).is_none() {
                p.fallback += 1;
                continue;
            }
            while self.run(units, None).is_none() {
                let victim = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter_map(|(k, c)| c.filter(|_| !protected[k]).map(|v| (v.stamp, k)))
                    .min()
                    .ok_or("no eligible cache victim")?
                    .1;
                self.remove(victim);
                p.evict[p.ne] = victim;
                p.ne += 1;
            }
            let leases = self.run(units, None).unwrap();
            for &i in &leases[..units] {
                self.occupied[i] = Some(key);
            }
            self.entries[key] = Some(Cached {
                leases,
                units,
                stamp: next,
                valid: false,
            });
            protected[key] = true;
            p.promote[p.np] = key;
            p.np += 1;
        }
        Ok(p)
    }
    fn publish_promotions(&mut self, p: &Plan) {
        for &key in &p.promote[..p.np] {
            self.entries[key].as_mut().unwrap().valid = true;
        }
    }
    fn active_units(&self) -> u64 {
        self.leases.iter().filter(|x| x.is_some()).count() as u64
    }
    fn cached_unit(&self, key: usize) -> Option<u32> {
        self.entries[key]
            .filter(|c| c.valid)
            .map(|c| self.leases[c.leases[0]].unwrap().unit)
    }
}

/// Snapshot outside forward/capture; matches stable pool owners to current SlotIds supplied by Elastic.
pub(crate) struct ResidencyEviction {
    order: Vec<Owner>,
}
impl EvictionPolicy for ResidencyEviction {
    fn choose_victims(&mut self, units: u64, resident: &[(SlotId, Owner)]) -> Vec<SlotId> {
        if units == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut n = 0;
        for &owner in &self.order {
            if let Some(&(id, _)) = resident.iter().find(|(_, o)| *o == owner) {
                out.push(id);
                n += id.units as u64;
                if n >= units {
                    break;
                }
            }
        }
        out
    }
}

#[link(name = "cuda")]
extern "C" {
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cuMemHostGetDevicePointer_v2(p: *mut u64, host: *mut c_void, flags: u32) -> i32;
    fn cuMemFreeHost(p: *mut c_void) -> i32;
    fn cuCtxSynchronize() -> i32;
    fn cuCtxGetCurrent(ctx: *mut *mut c_void) -> i32;
    fn cuCtxSetCurrent(ctx: *mut c_void) -> i32;
}
fn check(code: i32, call: &'static str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(cuda::CuError { code, call }.to_string())
    }
}
pub(crate) struct Mapped {
    host: *mut u8,
    alias: u64,
    bytes: usize,
}
impl Mapped {
    /// An immutable file section directly addressable by the GPU. Initialization completes
    /// before the pointer is published; Drop drains the CUDA context before freeing its backing.
    #[cfg(feature = "dspark")]
    pub(crate) fn from_file(file: &std::fs::File, offset: u64, bytes: usize) -> Result<Self, String> {
        use std::os::unix::fs::FileExt;
        let mapped = Self::new(bytes)?;
        // FileExt accepts initialized memory. No pageable copy of either codebook is needed.
        let dst = unsafe {
            std::ptr::write_bytes(mapped.host, 0, bytes);
            std::slice::from_raw_parts_mut(mapped.host, bytes)
        };
        file.read_exact_at(dst, offset).map_err(|err| format!("read mapped weight at {offset}: {err}"))?;
        Ok(mapped)
    }

    #[cfg(any(feature = "dspark", feature = "joint-fp8"))]
    pub(crate) fn device_ptr(&self) -> u64 { self.alias }

    #[cfg(feature = "dspark")]
    pub(crate) fn len(&self) -> usize { self.bytes }

    #[cfg(feature = "joint-fp8")]
    pub(crate) fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut mapped = Self::new(data.len())?;
        mapped.replace(data)?;
        Ok(mapped)
    }

    /// Caller must have synchronized previous GPU readers before replacing a published table.
    #[cfg(feature = "joint-fp8")]
    pub(crate) fn replace(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() != self.bytes { return Err("mapped buffer size changed".into()); }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.host, data.len()); }
        Ok(())
    }

    fn new(bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Err("empty mapped allocation".into());
        }
        let mut host = std::ptr::null_mut();
        check(
            unsafe { cuMemHostAlloc(&mut host, bytes, 1 | 2) },
            "cuMemHostAlloc(mapped)",
        )?;
        let mut b = Self {
            host: host.cast(),
            alias: 0,
            bytes,
        };
        check(
            unsafe { cuMemHostGetDevicePointer_v2(&mut b.alias, host, 0) },
            "cuMemHostGetDevicePointer_v2",
        )?;
        if b.alias == 0 {
            return Err("null mapped alias".into());
        }
        Ok(b)
    }
}
impl Drop for Mapped {
    fn drop(&mut self) {
        // On a fatal CUDA error retain memory until process exit rather than free a possible reader.
        if let Err((stage, code)) = release_after_drain(
            || unsafe { cuCtxSynchronize() },
            || unsafe { cuMemFreeHost(self.host.cast()) },
        ) {
            eprintln!("residency: {stage} failed ({code}); retaining allocation until process exit if not released");
        }
    }
}
fn release_after_drain(
    drain: impl FnOnce() -> i32,
    release: impl FnOnce() -> i32,
) -> Result<(), (&'static str, i32)> {
    let code = drain();
    if code != 0 {
        return Err(("context drain", code));
    }
    let code = release();
    if code != 0 {
        return Err(("mapped release", code));
    }
    Ok(())
}
struct Backing {
    buf: Mapped,
    stride: u64,
    geometry: ExpertGeometry,
}

/// Task spec-full-context-alias: the pinned host copy of every expert (the manager's backing), built on a background thread
/// before the automatic alias needs it, so its engagement does not stall the session on it.
pub(crate) struct HostBacking { layers: Vec<Backing>, pub alloc_ms: f64, pub read_ms: f64 }
// Mapped holds a pinned host pointer and its device alias; ownership moves to the manager on the engine thread.
unsafe impl Send for HostBacking {}

pub(crate) struct Preload {
    h: Option<std::thread::JoinHandle<Result<HostBacking, String>>>,
    pub started: std::time::Instant,
    /// pinned bytes this backing takes once built (all layers, 128 experts each)
    bytes: u64,
}
impl Preload {
    /// Start building the backing of `rt`'s experts on a background thread (the CUDA context of the caller is bound there
    /// for the pinned allocations; the payload is read from the checkpoint with plain positional reads, no GPU work).
    pub(crate) fn start(rt: &Runtime) -> Result<Self, String> {
        let mut ctx = std::ptr::null_mut();
        check(unsafe { cuCtxGetCurrent(&mut ctx) }, "cuCtxGetCurrent")?;
        let ctx = ctx as usize;
        let (path, geom) = (rt.file.clone(), rt.geometry.clone());
        let bytes = geom.iter().map(|g| align_up(g.bytes, ALIGN) * N_EXPERTS as u64).sum();
        let h = std::thread::Builder::new().name("expert-backing".into()).spawn(move || {
            check(unsafe { cuCtxSetCurrent(ctx as *mut c_void) }, "cuCtxSetCurrent")?;
            host_backing(&path, &geom)
        }).map_err(|e| e.to_string())?;
        Ok(Self { h: Some(h), started: std::time::Instant::now(), bytes })
    }
    pub(crate) fn bytes(&self) -> u64 { self.bytes }
    pub(crate) fn is_done(&self) -> bool { self.h.as_ref().is_none_or(|h| h.is_finished()) }
    /// Wait for the backing (Err if the thread failed; the caller then loads it the ordinary way).
    pub(crate) fn finish(mut self) -> Result<HostBacking, String> {
        self.h.take().unwrap().join().map_err(|_| "expert backing thread panicked".to_string())?
    }
}
impl Drop for Preload {
    fn drop(&mut self) {
        // never leave the thread writing into memory whose owner is gone: join, then free its result here
        if let Some(h) = self.h.take() { let _ = h.join(); }
    }
}
fn host_backing(path: &std::path::Path, geom: &[ExpertGeometry]) -> Result<HostBacking, String> {
    use std::os::unix::fs::FileExt;
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (mut alloc_ms, mut read_ms) = (0f64, 0f64);
    let mut layers = Vec::with_capacity(geom.len());
    for g in geom {
        let stride = align_up(g.bytes, ALIGN);
        let t0 = std::time::Instant::now();
        let buf = Mapped::new((stride * N_EXPERTS as u64) as usize)?;
        alloc_ms += t0.elapsed().as_secs_f64() * 1e3;
        let t0 = std::time::Instant::now();
        let list: Vec<(u64, u64, usize)> = items(g, buf.host, stride)?.into_iter()
            .map(|it| (it.file_off, it.len, match it.dst { Dst::Host(p) => p as usize, Dst::Dev(_) => 0 })).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(off, len, p)) = list.get(i) else { break };
                    // SAFETY: each item is a disjoint range inside the pinned buffer allocated above
                    let dst = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, len as usize) };
                    if let Err(e) = file.read_exact_at(dst, off) { *err.lock().unwrap() = Some(e.to_string()); break; }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(format!("expert backing read: {e}")); }
        read_ms += t0.elapsed().as_secs_f64() * 1e3;
        layers.push(Backing { buf, stride, geometry: g.clone() });
    }
    Ok(HostBacking { layers, alloc_ms, read_ms })
}

/// Alias publication and pool ownership are separate facts. Publishing safe aliases never opens
/// this gate. A failed Engine cancellation is a permanent owner poison, which pool repair cannot
/// clear. Only a complete verified ownership transition may make an unpoisoned manager ready.
#[derive(Default, Debug)]
struct Readiness {
    pool_valid: bool,
    tables_valid: bool,
    owner_poisoned: bool,
}
impl Readiness {
    fn invalidate_pool(&mut self) {
        self.pool_valid = false;
    }
    fn invalidate_tables(&mut self) {
        self.tables_valid = false;
    }
    fn tables_published(&mut self) {
        self.tables_valid = true;
    }
    fn poison(&mut self) {
        self.pool_valid = false;
        self.tables_valid = false;
        self.owner_poisoned = true;
    }
    fn ready(&self) -> bool {
        self.pool_valid && self.tables_valid && !self.owner_poisoned
    }
    fn verified(&mut self, validation: Result<(), String>) -> Result<(), String> {
        self.pool_valid = false;
        validation?;
        if self.owner_poisoned {
            return Err("Engine state is poisoned; pool repair cannot authorize execution".into());
        }
        if !self.tables_valid {
            return Err("pointer tables are not validated; publish safe aliases first".into());
        }
        self.pool_valid = true;
        Ok(())
    }
}
fn items(g: &ExpertGeometry, base: *mut u8, stride: u64) -> Result<Vec<CopyItem>, String> {
    if stride < g.bytes || stride % ALIGN != 0 {
        return Err("invalid expert stride".into());
    }
    let mut out = Vec::with_capacity(N_EXPERTS * 4);
    for e in 0..N_EXPERTS {
        for p in 0..4 {
            let (file_off, len) = g.file_range(p, e);
            out.push(CopyItem {
                file_off,
                len,
                dst: Dst::Host(
                    base.wrapping_add((e as u64 * stride + g.part_offset_in_slot(p)) as usize),
                ),
            });
        }
    }
    Ok(out)
}

#[cfg(feature = "placement-bench")]
#[path = "alias_swap_trace.rs"]
mod alias_swap_trace;

pub(crate) struct ResidencyManager {
    backing: Vec<Backing>,
    copy: Stream,
    pending_alias_swap: bool,
    alias_changes: Vec<AliasChange>,
    #[cfg(feature = "placement-bench")]
    swap_trace: Option<alias_swap_trace::Trace>,
    cfg: ResidencyConfig,
    policy: Policy,
    unit: u64,
    route_bytes: Vec<u8>,
    route_ids: Vec<i32>,
    /// Feature `offload-drop`: host ms in prepare [waiting for the GPU at the seam, readback + policy +
    /// publish (excluding copies), issuing + waiting for promotion copies].
    #[cfg(feature = "offload-drop")]
    pub(crate) timing: [f64; 3],
    attached: bool,
    readiness: Readiness,
    initial_experts_released: bool,
}
impl Drop for ResidencyManager {
    fn drop(&mut self) {
        // Engine owns this object and must destroy graphs before fields are dropped. Runtime/context
        // remains alive. No normal-path leak: per-buffer Drop drains before releasing backing.
        let _ = self.copy.synchronize();
        let _ = unsafe { cuCtxSynchronize() };
    }
}

impl ResidencyManager {
    /// Setup only. Caller installs Some(manager) in Engine before activate; load never publishes.
    pub(crate) fn load(rt: &Runtime, cfg: ResidencyConfig) -> Result<Self, String> {
        Self::load_with(rt, cfg, None)
    }
    /// As `load`, with a backing built beforehand (Preload) instead of reading it now.
    pub(crate) fn load_with(rt: &Runtime, cfg: ResidencyConfig, pre: Option<HostBacking>) -> Result<Self, String> {
        if cfg.max_rows == 0 || cfg.max_rows > 65536 {
            return Err("residency max_rows must be 1..65536".into());
        }
        if rt.geometry.len() != N_LAYERS
            || rt.slot_map.iter().any(|r| r.iter().any(Option::is_none))
        {
            return Err("residency load requires all 24 expert layers resident".into());
        }
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let unit = rt.elastic.stats().unit;
        let mut costs = [0; N_LAYERS];
        let mut backing = Vec::with_capacity(N_LAYERS);
        let (mut t_alloc, mut t_read) = (0f64, 0f64);
        let pre = match pre {
            Some(p) if p.layers.len() == N_LAYERS && p.layers.iter().zip(&rt.geometry).all(|(b, g)| b.geometry.bytes == g.bytes) => Some(p),
            Some(_) => return Err("preloaded expert backing does not match the runtime geometry".into()),
            None => None,
        };
        if let Some(p) = pre {
            for g in &rt.geometry {
                let units = g.bytes.div_ceil(unit) as usize;
                if !(1..=2).contains(&units) { return Err("unsupported native expert slot geometry".into()); }
            }
            for (layer, g) in rt.geometry.iter().enumerate() { costs[layer] = g.bytes.div_ceil(unit) as usize; }
            backing = p.layers;
        } else {
        for (layer, g) in rt.geometry.iter().enumerate() {
            let units = g.bytes.div_ceil(unit) as usize;
            if !(1..=2).contains(&units) {
                return Err("unsupported native expert slot geometry".into());
            }
            costs[layer] = units;
            let stride = align_up(g.bytes, ALIGN);
            let t0 = std::time::Instant::now();
            let buf = Mapped::new((stride * N_EXPERTS as u64) as usize)?;
            t_alloc += t0.elapsed().as_secs_f64() * 1e3;
            let t0 = std::time::Instant::now();
            let mut load_items = items(g, buf.host, stride)?;
            let stats = loader::load(
                &rt.file,
                &mut load_items,
                LoadOptions::default(),
                &rt.staging,
                &rt.stream,
            )?;
            if stats.payload_bytes != g.bytes * N_EXPERTS as u64 {
                return Err("incomplete mapped expert load".into());
            }
            rt.ctx.synchronize().map_err(|e| e.to_string())?;
            t_read += t0.elapsed().as_secs_f64() * 1e3;
            if cfg.verify_initial_payload {
                let mut bytes = vec![0; g.bytes as usize];
                for e in 0..N_EXPERTS {
                    cuda::memcpy_dtoh(&mut bytes, rt.slot_ptr(rt.slot_map[layer][e].unwrap()))
                        .map_err(|e| e.to_string())?;
                    let host = unsafe {
                        std::slice::from_raw_parts(
                            buf.host.add(e * stride as usize),
                            g.bytes as usize,
                        )
                    };
                    if bytes != host {
                        return Err(format!(
                            "mapped payload differs from resident: layer {layer}, expert {e}"
                        ));
                    }
                }
            }
            backing.push(Backing {
                buf,
                stride,
                geometry: g.clone(),
            });
        }
        }
        let route_count = cfg.max_rows * 8;
        if std::env::var_os("INKLING_RESIDENCY_TIMING").is_some() {
            eprintln!("residency: host backing pinned alloc {t_alloc:.0} ms, payload read {t_read:.0} ms");
        }
        Ok(Self {
            backing,
            copy: Stream::new().map_err(|e| e.to_string())?,
            pending_alias_swap: false,
            alias_changes: Vec::new(),
            #[cfg(feature = "placement-bench")]
            swap_trace: alias_swap_trace::Trace::configured()?,
            cfg,
            policy: Policy::new(costs, vec![]),
            unit,
            route_bytes: vec![0; route_count * 4],
            route_ids: vec![0; route_count],
            #[cfg(feature = "offload-drop")]
            timing: [0.0; 3],
            attached: false,
            readiness: Readiness::default(),
            initial_experts_released: false,
        })
    }

    fn alias(&self, key: usize) -> u64 {
        let b = &self.backing[key / N_EXPERTS];
        b.buf.alias + (key % N_EXPERTS) as u64 * b.stride
    }
    fn cached_ptr(&self, rt: &Runtime, key: usize) -> Option<u64> {
        self.policy.entries[key]
            .filter(|c| c.valid)
            .map(|c| rt.slot_ptr(self.policy.leases[c.leases[0]].unwrap()))
    }
    fn publish_layer(&self, rt: &Runtime, layer: usize, aliases_only: bool) -> Result<(), String> {
        let mut row = [0u8; N_EXPERTS * 8];
        for e in 0..N_EXPERTS {
            let key = layer * N_EXPERTS + e;
            let ptr = if aliases_only {
                None
            } else {
                self.cached_ptr(rt, key)
            }
            .unwrap_or_else(|| self.alias(key));
            row[e * 8..e * 8 + 8].copy_from_slice(&ptr.to_le_bytes());
        }
        cuda::memcpy_htod(
            rt.region_ptr(SLOT_TABLES) + (layer * N_EXPERTS * 8) as u64,
            &row,
        )
        .map_err(|e| e.to_string())
    }
    fn publish_aliases(&self, rt: &Runtime) -> Result<(), String> {
        for l in 0..N_LAYERS {
            self.publish_layer(rt, l, true)?;
        }
        Ok(())
    }
    /// Publish exact aliases and invalidate cached placements, but NEVER authorize execution.
    /// Pool ownership still requires validation/reconciliation. This cannot clear owner poison.
    pub(crate) fn recover_aliases(&mut self, rt: &Runtime) -> Result<(), String> {
        if !self.attached {
            return Err("manager is not attached".into());
        }
        self.readiness.invalidate_pool();
        self.readiness.invalidate_tables();
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        self.publish_aliases(rt)?;
        self.policy.clear();
        self.readiness.tables_published();
        Ok(())
    }
    fn validate_and_enable(&mut self, rt: &Runtime) -> Result<(), String> {
        self.readiness.invalidate_pool();
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let validation = self.check_pool(rt);
        self.readiness.verified(validation)
    }
    /// Engine calls this if KV cancellation/recovery fails. No alias or ownership repair can undo
    /// this latch; retain the manager/backing and destroy or explicitly rebuild the whole Engine.
    pub(crate) fn poison(&mut self) {
        self.readiness.poison();
    }
    /// Idle setup only; invoke after Engine owns the manager. Original resident payload is released
    /// only after every exact alias is published. An error must leave this manager attached/alive.
    pub(crate) fn activate(&mut self, rt: &mut Runtime) -> Result<(), String> {
        if self.initial_experts_released {
            return Err("residency already activated".into());
        }
        self.readiness.invalidate_pool();
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let owners = rt.elastic.resident();
        let before = rt.elastic.stats();
        let mut originals = Vec::with_capacity(KEYS);
        for l in 0..N_LAYERS {
            for e in 0..N_EXPERTS {
                let id = rt.slot_map[l][e].ok_or("missing original expert slot")?;
                if !owners.contains(&(id, (l * N_EXPERTS + e) as Owner)) {
                    return Err("original expert ownership mismatch".into());
                }
                let off = rt.elastic.slot_offset(id);
                let bytes = id.units as u64 * self.unit;
                if off < before.base || off + bytes > before.boundary {
                    return Err("original slot crosses fixed/KV boundary".into());
                }
                originals.push((l, e, id, rt.slot_ptr(id), bytes));
            }
        }
        self.attached = true;
        self.readiness.invalidate_pool();
        self.readiness.invalidate_tables();
        self.publish_aliases(rt)?;
        self.readiness.tables_published();
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        for &(l, e, id, _, _) in &originals {
            rt.elastic.free_slot(id);
            rt.slot_map[l][e] = None;
        }
        self.initial_experts_released = true;
        if self.cfg.poison_released_slots {
            for &(_, _, _, ptr, bytes) in &originals {
                cuda::memset_d8_async(ptr, POISON, bytes as usize, &self.copy)
                    .map_err(|e| e.to_string())?;
            }
            self.copy.synchronize().map_err(|e| e.to_string())?;
        }
        self.reserve_pool(rt, self.cfg.resident_bytes);
        self.validate_and_enable(rt)
    }
    fn reserve_pool(&mut self, rt: &Runtime, budget: u64) {
        // Idle only. One-unit owners let the internal policy pack both native expert geometries.
        let requested = pool_unit_budget(
            self.cfg.mode,
            budget,
            self.unit,
            rt.elastic.stats().units_capacity,
        );
        let mut leases = Vec::with_capacity(requested as usize);
        for i in 0..requested {
            match rt.elastic.alloc_slot(1, POOL_OWNER + i as Owner) {
                Some(id) => leases.push(Some(id)),
                None => break,
            }
        }
        self.policy.reset_pool(leases);
    }
    fn release_pool(&mut self, rt: &Runtime) -> Result<(), String> {
        self.readiness.invalidate_pool();
        self.check_pool(rt)?;
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        for id in self.policy.leases.iter().flatten() {
            rt.elastic.free_slot(*id);
        }
        self.policy.reset_pool(vec![]);
        Ok(())
    }
    /// Idle only. Host backing remains unchanged; changing placement never changes RNG/model state.
    pub(crate) fn set_budget(&mut self, rt: &Runtime, bytes: u64) -> Result<(), String> {
        self.require_ready()?;
        self.recover_aliases(rt)?;
        self.release_pool(rt)?;
        self.cfg.resident_bytes = bytes;
        self.reserve_pool(rt, bytes);
        self.validate_and_enable(rt)
    }
    /// Idle only. Switch between AliasOnly and RouteDma without reloading host backing.
    pub(crate) fn set_mode(&mut self, rt: &Runtime, mode: ResidencyMode, bytes: u64) -> Result<(), String> {
        self.require_ready()?;
        self.recover_aliases(rt)?;
        self.release_pool(rt)?;
        self.cfg.mode = mode;
        self.cfg.resident_bytes = bytes;
        self.reserve_pool(rt, bytes);
        self.validate_and_enable(rt)
    }
    /// Decide the entire static placement without publishing pointers or copying any weights.
    pub(crate) fn static_cold_prefix(&self, rt: &Runtime, limit: u64, order: &[usize], min_cold: usize) -> Result<usize,String> {
        self.require_ready()?;
        let leases = self.policy.leases.iter().enumerate()
            .filter_map(|(i,id)| id.map(|id|(id,POOL_OWNER+i as Owner)));
        let slots = rt.elastic.slots_after_release(limit,leases)?;
        let costs: Vec<_> = order.iter().map(|&k| self.policy.costs[k/N_EXPERTS]).collect();
        Ok(static_prefix_for_slots(&slots,&costs,min_cold))
    }

    /// Idle only. Pin all non-cold experts in GPU elastic slots and point cold experts to zero-copy
    /// mapped host aliases under AliasOnly mode (preserving CUDA graph capture and zero prepare sync).
    /// Returns (resident_experts, reserved_slot_bytes).
    pub(crate) fn apply_static_cold_offload(
        &mut self,
        rt: &Runtime,
        cold_mask: &[bool; KEYS],
    ) -> Result<(usize, u64), String> {
        self.require_ready()?;
        self.recover_aliases(rt)?;
        self.release_pool(rt)?;
        self.cfg.mode = ResidencyMode::AliasOnly;
        let units_needed: usize = (0..KEYS)
            .filter(|&k| !cold_mask[k])
            .map(|k| self.policy.costs[k / N_EXPERTS])
            .sum();
        let mut leases = Vec::with_capacity(units_needed);
        for i in 0..units_needed {
            match rt.elastic.alloc_slot(1, POOL_OWNER + i as Owner) {
                Some(id) => leases.push(Some(id)),
                None => {
                    for id in leases.into_iter().flatten() {
                        rt.elastic.free_slot(id);
                    }
                    self.policy.reset_pool(vec![]);
                    self.validate_and_enable(rt)?;
                    return Err(format!(
                        "static cold offload: out of elastic slot units at {i}/{units_needed}"
                    ));
                }
            }
        }
        self.policy.reset_pool(leases);
        let mut resident = 0usize;
        // Place 2-unit (MXFP8) experts first so contiguous pairs are never fragmented by 1-unit slots.
        for target_units in [2usize, 1usize] {
            for key in 0..KEYS {
                if cold_mask[key] || self.policy.costs[key / N_EXPERTS] != target_units {
                    continue;
                }
                let run = self.policy.run(target_units, None).ok_or_else(|| {
                    format!("static cold offload: no contiguous {target_units}-unit run for key {key}")
                })?;
                for &li in &run[..target_units] {
                    self.policy.occupied[li] = Some(key);
                }
                self.policy.entries[key] = Some(Cached {
                    leases: run,
                    units: target_units,
                    stamp: 1,
                    valid: true,
                });
                let b = &self.backing[key / N_EXPERTS];
                let dst = rt.slot_ptr(self.policy.leases[run[0]].unwrap());
                unsafe {
                    cuda::memcpy_htod_async(
                        dst,
                        b.buf.host.add((key % N_EXPERTS) * b.stride as usize),
                        b.geometry.bytes as usize,
                        &self.copy,
                    )
                }
                .map_err(|e| e.to_string())?;
                resident += 1;
            }
        }
        self.copy.synchronize().map_err(|e| e.to_string())?;
        self.readiness.invalidate_tables();
        for l in 0..N_LAYERS {
            self.publish_layer(rt, l, false)?;
        }
        self.readiness.tables_published();
        let reserved = units_needed as u64 * self.unit;
        self.cfg.resident_bytes = reserved;
        self.validate_and_enable(rt)?;
        Ok((resident, reserved))
    }
    /// Blocking form for target-only calls. The staged form below lets a learned drafter use its own
    /// stream and weights while the pinned expert bytes are copied.
    pub(crate) fn alias_swap(&mut self, rt: &Runtime, promote: &[usize], demote: &[Option<usize>]) -> Result<(usize, u64), String> {
        let result = self.begin_alias_swap(rt, promote, demote)?;
        self.finish_alias_swap(rt)?;
        Ok(result)
    }
    /// The last target must be finished before its old slots can be reused. Once DMA begins, the
    /// manager is unready: target execution, graph replay and pool changes cannot use its tables.
    pub(crate) fn begin_alias_swap(&mut self, rt: &Runtime, promote: &[usize], demote: &[Option<usize>]) -> Result<(usize, u64), String> {
        self.require_ready()?;
        if self.cfg.mode != ResidencyMode::AliasOnly || promote.len() != demote.len()
            || promote.iter().chain(demote.iter().flatten()).any(|&k| k >= KEYS) {
            return Err("alias swap requires AliasOnly and paired, valid expert keys".into());
        }
        if promote.is_empty() { return Ok((0, 0)); }
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        #[cfg(feature = "placement-bench")]
        if let Some(trace) = &self.swap_trace { trace.before(&self.copy)?; }
        self.readiness.invalidate_tables();
        self.pending_alias_swap = true;
        let backing = &self.backing;
        let copy = &self.copy;
        self.alias_changes.clear();
        let result = self.policy.stage_swaps(promote, demote, &mut self.alias_changes, |key, slot| {
            let b = &backing[key / N_EXPERTS];
            let src = unsafe { b.buf.host.add((key % N_EXPERTS) * b.stride as usize) };
            unsafe { cuda::memcpy_htod_async(rt.slot_ptr(slot), src, b.geometry.bytes as usize, copy) }
                .map_err(|e| e.to_string())?;
            Ok(b.geometry.bytes)
        });
        match result {
            Ok((0, 0)) => {
                self.pending_alias_swap = false;
                self.readiness.tables_published();
                Ok((0, 0))
            }
            Ok(copied) => {
                #[cfg(feature = "placement-bench")]
                if let Some(trace) = &self.swap_trace {
                    if let Err(e) = trace.submitted(&self.copy,copied.1) { return Err(self.recover_failed_swap(rt,e)); }
                }
                Ok(copied)
            }
            Err(e) => Err(self.recover_failed_swap(rt, e)),
        }
    }
    #[cfg(feature = "placement-bench")]
    pub(crate) fn mark_alias_draft(&self, stream:&Stream, start:bool) -> Result<(),String> {
        if self.pending_alias_swap {
            if let Some(trace)=&self.swap_trace { trace.mark_draft(stream,start)?; }
        }
        Ok(())
    }
    /// Called on proposal success or failure, before any target/checkpoint. Publish both sides of
    /// every exchange together with one contiguous H2D write, only after every payload arrived.
    pub(crate) fn finish_alias_swap(&mut self, rt: &Runtime) -> Result<(), String> {
        if !self.pending_alias_swap { return self.require_ready(); }
        if let Err(e) = self.publish_swaps(rt, true) { return Err(self.recover_failed_swap(rt, e)); }
        self.pending_alias_swap = false;
        self.alias_changes.clear();
        self.readiness.tables_published();
        Ok(())
    }
    fn publish_swaps(&self, rt: &Runtime, _trace: bool) -> Result<(), String> {
        let mut table = vec![0u8; KEYS * 8];
        for (k, word) in table.chunks_exact_mut(8).enumerate() {
            let ptr = self.cached_ptr(rt, k).unwrap_or_else(|| self.alias(k));
            word.copy_from_slice(&ptr.to_le_bytes());
        }
        #[cfg(feature = "placement-bench")]
        let timer = (_trace && self.swap_trace.is_some()).then(std::time::Instant::now);
        self.copy.synchronize().map_err(|e| e.to_string())?;
        #[cfg(feature = "placement-bench")]
        let wait = timer.map(|t| t.elapsed().as_secs_f64()*1e3);
        cuda::memcpy_htod(rt.region_ptr(SLOT_TABLES), &table).map_err(|e| e.to_string())?;
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        #[cfg(feature = "placement-bench")]
        if let (Some(t),Some(wait),Some(trace))=(timer,wait,&self.swap_trace) {
            trace.report(wait,t.elapsed().as_secs_f64()*1e3)?;
        }
        Ok(())
    }
    fn recover_failed_swap(&mut self, rt: &Runtime, error: String) -> String {
        // A successfully submitted prefix may already have overwritten victims. Drain it before
        // reloading their original bytes in reverse exchange order and republishing the old table.
        let rollback = (|| -> Result<(), String> {
            self.copy.synchronize().map_err(|e| e.to_string())?;
            let (backing, copy) = (&self.backing, &self.copy);
            self.policy.undo_swaps(&self.alias_changes, |key, slot| {
                let b = &backing[key / N_EXPERTS];
                let src = unsafe { b.buf.host.add((key % N_EXPERTS) * b.stride as usize) };
                unsafe { cuda::memcpy_htod_async(rt.slot_ptr(slot), src, b.geometry.bytes as usize, copy) }
                    .map_err(|e| e.to_string())
            })?;
            self.publish_swaps(rt,false)
        })();
        self.pending_alias_swap = false;
        self.alias_changes.clear();
        match rollback {
            Ok(()) => {
                self.readiness.tables_published();
                format!("{error}; previous expert placement restored")
            }
            Err(e) => {
                let fallback = self.recover_aliases(rt).and_then(|_| self.validate_and_enable(rt));
                format!("{error}; expert rollback failed: {e}; exact alias fallback restored={fallback:?}")
            }
        }
    }
    /// Task exact-kv-adaptive-alias: the cheap make-room event. Idle only, AliasOnly with a populated static placement.
    /// Experts in `cold_mask` become exact host aliases; every other expert stays resident; resident experts in leases
    /// at or above slot unit `limit` move (device-to-device) into free leases below it; leases at or above `limit` are
    /// returned to Elastic. Copies only the experts that move. Err without any change if it does not fit (the caller
    /// then uses apply_static_cold_offload). Returns (experts moved, slot units freed).
    pub(crate) fn shrink_static(&mut self, rt: &Runtime, cold_mask: &[bool; KEYS], limit: u32) -> Result<(usize, u64), String> {
        self.require_ready()?;
        if self.cfg.mode != ResidencyMode::AliasOnly { return Err("shrink_static needs AliasOnly".into()); }
        if (0..KEYS).any(|k| !cold_mask[k] && self.policy.entries[k].is_none()) {
            return Err("shrink_static: a non-cold expert is not resident (no static placement)".into());
        }
        // plan on a copy: nothing changes unless every mover finds room
        let mut pl = self.policy.clone();
        for k in 0..KEYS { if cold_mask[k] { pl.remove(k); } }
        let high = |pl: &Policy, c: &Cached| c.leases[..c.units].iter().any(|&i| pl.leases[i].unwrap().unit >= limit);
        let mut movers: Vec<usize> = (0..KEYS).filter(|&k| pl.entries[k].is_some_and(|c| high(&pl, &c))).collect();
        movers.sort_by_key(|&k| std::cmp::Reverse(pl.costs[k / N_EXPERTS]));
        let mut moves = Vec::with_capacity(movers.len());
        for &k in &movers {
            let old = pl.entries[k].unwrap();
            let to = pl.run_below(old.units, limit).ok_or("shrink_static: no free run below the new boundary")?;
            pl.remove(k);
            for &i in &to[..old.units] { pl.occupied[i] = Some(k); }
            pl.entries[k] = Some(Cached { leases: to, units: old.units, stamp: 1, valid: true });
            moves.push((k, old.leases[0], to[0]));
        }
        // apply: the device copies (sources are above `limit`, destinations below: no overlap), then tables, then leases
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        self.readiness.invalidate_pool();
        for &(k, from, to) in &moves {
            let b = &self.backing[k / N_EXPERTS];
            cuda::memcpy_dtod_async(rt.slot_ptr(pl.leases[to].unwrap()), rt.slot_ptr(pl.leases[from].unwrap()), b.geometry.bytes as usize, &self.copy)
                .map_err(|e| e.to_string())?;
        }
        self.copy.synchronize().map_err(|e| e.to_string())?;
        self.policy = pl;
        self.readiness.invalidate_tables();
        for l in 0..N_LAYERS { self.publish_layer(rt, l, false)?; }
        self.readiness.tables_published();
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let mut freed = 0u64;
        for i in 0..self.policy.leases.len() {
            if let Some(id) = self.policy.leases[i] {
                if id.unit >= limit {
                    if self.policy.occupied[i].is_some() { return Err("shrink_static: occupied lease above the boundary".into()); }
                    rt.elastic.free_slot(id);
                    self.policy.leases[i] = None;
                    freed += id.units as u64;
                }
            }
        }
        let leases = &self.policy.leases;
        self.policy.order.retain(|&i| leases[i].is_some());
        self.validate_and_enable(rt)?;
        Ok((moves.len(), freed))
    }
    /// Task exact-kv-adaptive-alias: is `key` resident (not an alias)?
    pub(crate) fn is_resident(&self, key: usize) -> bool { self.policy.entries[key].is_some_and(|c| c.valid) }
    pub(crate) fn spare_leases(&self) -> usize { (0..self.policy.leases.len()).filter(|&i| self.policy.leases[i].is_some() && self.policy.occupied[i].is_none()).count() }
    pub(crate) fn supports_graph_capture(&self) -> bool {
        self.is_ready() && self.cfg.mode == ResidencyMode::AliasOnly
    }
    pub(crate) fn is_ready(&self) -> bool {
        self.attached && self.readiness.ready() && self.initial_experts_released
    }
    fn require_ready(&self) -> Result<(), String> {
        if self.is_ready() {
            Ok(())
        } else {
            Err("residency not ready; retain backing and recover/finish activation".into())
        }
    }
    pub(crate) fn pinned_bytes(&self) -> u64 {
        self.backing.iter().map(|b| b.buf.bytes as u64).sum()
    }
    pub(crate) fn resident_budget_bytes(&self) -> u64 {
        self.cfg.resident_bytes
    }
    pub(crate) fn reserved_slot_bytes(&self) -> u64 {
        self.policy.active_units() * self.unit
    }
    /// Actual valid expert copies, distinct from synthetic pool-owner slot allocations.
    pub(crate) fn cached_expert_count(&self) -> usize {
        self.policy.entries.iter().filter(|c| c.is_some_and(|v| v.valid)).count()
    }
    pub(crate) fn resident_payload_bytes(&self) -> u64 {
        self.policy
            .entries
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_some_and(|v| v.valid))
            .map(|(k, _)| self.backing[k / N_EXPERTS].geometry.bytes)
            .sum()
    }
    /// Construct at a call boundary, before KvManager.begin_append. Apply returned moves before any
    /// model kernel or graph launch. NoEviction alone cannot shrink this pool for KV growth.
    pub(crate) fn eviction_policy(&self) -> ResidencyEviction {
        let mut ranks: Vec<_> = self
            .policy
            .leases
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_some())
            .map(|(i, _)| {
                let stamp = self.policy.occupied[i]
                    .and_then(|k| self.policy.entries[k])
                    .map(|c| c.stamp)
                    .unwrap_or(0);
                (stamp, POOL_OWNER + i as Owner)
            })
            .collect();
        ranks.sort_unstable();
        ResidencyEviction {
            order: ranks.into_iter().map(|(_, o)| o).collect(),
        }
    }
    /// Expensive diagnostic, outside the timed router callback. Attached Runtime.slot_map must stay
    /// empty: its ordinary per-expert ownership model does not describe this reserved cache pool.
    pub(crate) fn validate_pool(&mut self, rt: &Runtime) -> Result<(), String> {
        self.validate_and_enable(rt)
    }
    fn check_pool(&self, rt: &Runtime) -> Result<(), String> {
        let owners = rt.elastic.resident();
        if rt.slot_map.iter().any(|r| r.iter().any(Option::is_some)) {
            return Err("ordinary slot_map populated while residency attached".into());
        }
        for (i, id) in self.policy.leases.iter().enumerate() {
            if let Some(id) = id {
                if !owners.contains(&(*id, POOL_OWNER + i as Owner)) {
                    return Err("unapplied boundary move or cache ownership mismatch".into());
                }
            }
        }
        if owners.iter().any(|(id, o)| {
            *o < POOL_OWNER
                || self.policy.leases.get((*o - POOL_OWNER) as usize) != Some(&Some(*id))
        }) {
            return Err("unmanaged Elastic expert owner while attached".into());
        }
        Ok(())
    }
    /// Router seam. RouteDma synchronizes/readbacks and must never run under capture. AliasOnly is a
    /// strict no-op (including no validation, synchronization or D2H); graph gate checks readiness.
    pub(crate) fn prepare(
        &mut self,
        rt: &Runtime,
        layer: usize,
        device_ids: u64,
        rowcount: usize,
    ) -> Result<PrepareStats, String> {
        if self.cfg.mode == ResidencyMode::AliasOnly {
            return Ok(PrepareStats::default());
        }
        self.require_ready()?;
        if rowcount == 0 || rowcount > self.cfg.max_rows || layer >= N_LAYERS {
            return Err("route shape outside residency capacity".into());
        }
        let result = self.prepare_inner(rt, layer, device_ids, rowcount);
        match result {
            Ok(s) => Ok(s),
            Err(e) => {
                let recovery = self
                    .recover_aliases(rt)
                    .and_then(|_| self.validate_and_enable(rt));
                Err(match recovery {
                    Ok(()) => format!("{e}; exact alias fallback restored"),
                    Err(r) => format!("{e}; alias recovery failed: {r}; do not execute forward"),
                })
            }
        }
    }
    /// Experiment (feature `offload-drop`, task offload-precise-kv-1m): before `prepare`, a selection of
    /// router rank >= `min_rank` (0-based, by gamma, descending) whose expert is not resident is
    /// dropped instead of fetched: its gamma becomes 0 (the others are rescaled by sum/sum_kept when
    /// `renorm`), and its id is replaced by a resident expert that this token did not select
    /// (preferring one another row of the step already selected, so it adds no expert bytes), which
    /// keeps the grouping invariant "an expert appears at most once per token". Returns the number
    /// of dropped selections. Synchronizes, like `prepare`.
    #[cfg(feature = "offload-drop")]
    pub(crate) fn drop_nonresident(
        &mut self,
        rt: &Runtime,
        layer: usize,
        device_ids: u64,
        device_gammas: u64,
        rows: usize,
        min_rank: usize,
        renorm: bool,
    ) -> Result<usize, String> {
        if self.cfg.mode != ResidencyMode::RouteDma { return Ok(0); }
        if rows == 0 || rows > self.cfg.max_rows || layer >= N_LAYERS { return Err("drop: route shape".into()); }
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        let n = rows * 8;
        let mut ib = vec![0u8; n * 4];
        let mut gb = vec![0u8; n * 4];
        cuda::memcpy_dtoh(&mut ib, device_ids).map_err(|e| e.to_string())?;
        cuda::memcpy_dtoh(&mut gb, device_gammas).map_err(|e| e.to_string())?;
        let mut ids: Vec<i32> = ib.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut g: Vec<f32> = gb.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        if ids.iter().any(|&i| !(0..N_EXPERTS as i32).contains(&i)) { return Err("drop: invalid route ids".into()); }
        let base = layer * N_EXPERTS;
        let resident = |e: i32| self.policy.entries[base + e as usize].is_some();
        let mut dropped = 0;
        for r in 0..rows {
            let row = r * 8..r * 8 + 8;
            let mut order: Vec<usize> = row.clone().collect();
            order.sort_by(|&a, &b| g[b].partial_cmp(&g[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let victims: Vec<usize> = order[min_rank.min(8)..].iter().copied().filter(|&j| !resident(ids[j])).collect();
            if victims.is_empty() { continue; }
            let total: f32 = g[row.clone()].iter().sum();
            for &j in &victims {
                let mine: Vec<i32> = ids[row.clone()].to_vec();
                // Substitute: resident, not selected by this token; prefer one selected elsewhere in the step.
                let elsewhere = ids.iter().copied().enumerate()
                    .find(|&(k, e)| !row.contains(&k) && resident(e) && !mine.contains(&e)).map(|(_, e)| e);
                let any = (0..N_EXPERTS as i32).filter(|&e| resident(e) && !mine.contains(&e))
                    .max_by_key(|&e| self.policy.entries[base + e as usize].map(|c| c.stamp).unwrap_or(0));
                let sub = elsewhere.or(any).ok_or("drop: no resident substitute")?;
                ids[j] = sub;
                g[j] = 0.0;
                dropped += 1;
            }
            if renorm {
                let kept: f32 = g[row.clone()].iter().sum();
                if kept > 0.0 { for j in row.clone() { g[j] *= total / kept; } }
            }
        }
        if dropped > 0 {
            let ib: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
            let gb: Vec<u8> = g.iter().flat_map(|x| x.to_le_bytes()).collect();
            cuda::memcpy_htod(device_ids, &ib).map_err(|e| e.to_string())?;
            cuda::memcpy_htod(device_gammas, &gb).map_err(|e| e.to_string())?;
        }
        Ok(dropped)
    }
    fn prepare_inner(
        &mut self,
        rt: &Runtime,
        layer: usize,
        device_ids: u64,
        rows: usize,
    ) -> Result<PrepareStats, String> {
        #[cfg(feature = "offload-drop")]
        let t0 = std::time::Instant::now();
        self.readiness.invalidate_tables();
        // Covers Runtime, KV and side streams. The caller must have applied all boundary moves first.
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        #[cfg(feature = "offload-drop")]
        let t1 = std::time::Instant::now();
        let n = rows * 8;
        cuda::memcpy_dtoh(&mut self.route_bytes[..n * 4], device_ids).map_err(|e| e.to_string())?;
        for (i, b) in self.route_bytes[..n * 4].chunks_exact(4).enumerate() {
            self.route_ids[i] = i32::from_le_bytes(b.try_into().unwrap());
        }
        let plan = self.policy.plan(layer, &self.route_ids[..n])?;
        let mut changed = [false; N_LAYERS];
        for &k in &plan.evict[..plan.ne] {
            changed[k / N_EXPERTS] = true;
        }
        // Every victim's table entry must become an alias BEFORE its old bytes can be overwritten.
        // New entries have valid=false until all copies finish, so no uninitialized pointer is exposed.
        for (l, &yes) in changed.iter().enumerate() {
            if yes {
                self.publish_layer(rt, l, false)?;
            }
        }
        #[cfg(feature = "offload-drop")]
        let t2 = std::time::Instant::now();
        for &key in &plan.promote[..plan.np] {
            let c = self.policy.entries[key].unwrap();
            let b = &self.backing[key / N_EXPERTS];
            let dst = rt.slot_ptr(self.policy.leases[c.leases[0]].unwrap());
            if self.cfg.poison_promotions {
                cuda::memset_d8_async(dst, POISON, c.units * self.unit as usize, &self.copy)
                    .map_err(|e| e.to_string())?;
            }
            unsafe {
                cuda::memcpy_htod_async(
                    dst,
                    b.buf.host.add((key % N_EXPERTS) * b.stride as usize),
                    b.geometry.bytes as usize,
                    &self.copy,
                )
            }
            .map_err(|e| e.to_string())?;
        }
        self.copy.synchronize().map_err(|e| e.to_string())?;
        #[cfg(feature = "offload-drop")]
        let t3 = std::time::Instant::now();
        self.policy.publish_promotions(&plan);
        if plan.np > 0 {
            self.publish_layer(rt, layer, false)?;
        }
        self.readiness.tables_published();
        #[cfg(feature = "offload-drop")]
        {
            let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
            let t4 = std::time::Instant::now();
            self.timing[0] += ms(t0, t1);
            self.timing[1] += ms(t1, t2) + ms(t3, t4);
            self.timing[2] += ms(t2, t3);
        }
        Ok(PrepareStats {
            distinct: plan.n,
            hits: plan.hits,
            promotions: plan.np,
            fallback: plan.fallback,
            evictions: plan.ne,
            promotion_payload_bytes: plan.np as u64 * self.backing[layer].geometry.bytes,
            reserved_slot_bytes: self.reserved_slot_bytes(),
            resident_payload_bytes: self.resident_payload_bytes(),
        })
    }
    /// Elastic has already moved/freed logical owners. All old cache bytes are discarded, and every
    /// expert uses immutable mapped backing. This avoids D2D overlap/order hazards between moves.
    /// Rebuild residency lazily on future prepare calls; no model/session state is modified here.
    pub(crate) fn apply_boundary_moves(
        &mut self,
        rt: &Runtime,
        moves: &[BoundaryMove],
    ) -> Result<(), String> {
        self.require_ready()?;
        if moves
            .iter()
            .all(|m| m.evicted.is_empty() && m.relocated.is_empty())
        {
            return Ok(());
        }
        let result = self.apply_boundary_inner(rt, moves);
        if let Err(e) = result {
            // Elastic may already differ from our map. Restore safe aliases, then block execution:
            // silently continuing with stale leases could overwrite a newly allocated KV extent.
            let recovery = self.recover_aliases(rt);
            self.readiness.invalidate_pool();
            return Err(format!("{e}; boundary ownership unresolved; alias recovery={recovery:?}; do not execute forward"));
        }
        Ok(())
    }
    fn apply_boundary_inner(&mut self, rt: &Runtime, moves: &[BoundaryMove]) -> Result<(), String> {
        self.readiness.invalidate_pool();
        let next = apply_moves(&self.policy.leases, moves)?;
        let owners = rt.elastic.resident();
        for (i, id) in next.iter().enumerate() {
            if let Some(id) = id {
                if !owners.contains(&(*id, POOL_OWNER + i as Owner)) {
                    return Err("boundary move does not match final Elastic owner".into());
                }
            }
        }
        if owners.iter().any(|(id, o)| {
            *o < POOL_OWNER || next.get((*o - POOL_OWNER) as usize) != Some(&Some(*id))
        }) {
            return Err("boundary moves contain unmanaged/missing ownership".into());
        }
        self.recover_aliases(rt)?;
        self.policy.reset_pool(next);
        self.validate_and_enable(rt)
    }
    /// A failed append can lose its local move records after earlier allocations changed Elastic.
    /// Reconcile stable pool owners before retry; previous cache addresses may now overlap KV.
    pub(crate) fn reconcile_after_failed_append(&mut self, rt: &Runtime) -> Result<(), String> {
        self.readiness.invalidate_pool();
        if !self.attached || !self.initial_experts_released {
            return Err("cannot reconcile an inactive residency manager".into());
        }
        match reconcile_leases(self.policy.leases.len(), &rt.elastic.resident()) {
            Ok(next) => {
                self.recover_aliases(rt)?;
                self.policy.reset_pool(next);
                self.validate_and_enable(rt)
            }
            Err(e) => {
                let recovery = self.recover_aliases(rt);
                self.readiness.invalidate_pool();
                Err(format!(
                    "{e}; alias recovery={recovery:?}; cannot retry append"
                ))
            }
        }
    }
    pub(crate) fn finish(&mut self, rt: &Runtime) -> Result<(), String> {
        self.require_ready()?;
        self.readiness.invalidate_pool();
        self.copy.synchronize().map_err(|e| e.to_string())?;
        rt.ctx.synchronize().map_err(|e| e.to_string())?;
        self.validate_and_enable(rt)
    }
    /// Idle detach. On insufficient capacity, return with valid aliases and an empty cache pool.
    /// The Engine must keep this manager attached on error. On success ordinary ownership/tables are
    /// restored and Engine may take/drop the manager. This may not fit while a long KV session exists.
    pub(crate) fn restore_all_resident(&mut self, rt: &mut Runtime) -> Result<(), String> {
        self.require_ready()?;
        self.recover_aliases(rt)?;
        self.release_pool(rt)?;
        let mut allocated: Vec<(usize, SlotId)> = Vec::with_capacity(KEYS);
        for key in 0..KEYS {
            let units = self.policy.costs[key / N_EXPERTS] as u32;
            match rt.elastic.alloc_slot(units, key as Owner) {
                Some(id) => allocated.push((key, id)),
                None => {
                    for &(_, id) in &allocated {
                        rt.elastic.free_slot(id);
                    }
                    self.validate_and_enable(rt)?;
                    return Err("not enough free arena space to detach; exact alias fallback remains attached".into());
                }
            }
        }
        let copied = (|| -> Result<(), String> {
            for &(key, id) in &allocated {
                let b = &self.backing[key / N_EXPERTS];
                unsafe {
                    cuda::memcpy_htod_async(
                        rt.slot_ptr(id),
                        b.buf.host.add((key % N_EXPERTS) * b.stride as usize),
                        b.geometry.bytes as usize,
                        &self.copy,
                    )
                }
                .map_err(|e| e.to_string())?;
            }
            self.copy.synchronize().map_err(|e| e.to_string())?;
            for &(key, id) in &allocated {
                rt.slot_map[key / N_EXPERTS][key % N_EXPERTS] = Some(id);
            }
            for l in 0..N_LAYERS {
                rt.publish_slot_table(l)?;
            }
            rt.ctx.synchronize().map_err(|e| e.to_string())?;
            Ok(())
        })();
        if let Err(e) = copied {
            self.readiness.invalidate_pool();
            // Published entries either refer to fully copied resident bytes or exact host aliases.
            // Do not release destination slots until both pending copies and aliases are settled.
            if let Err(r) = self.recover_aliases(rt) {
                return Err(format!("detach failed: {e}; recovery failed: {r}; destroy Engine without further execution"));
            }
            for &(key, id) in &allocated {
                rt.slot_map[key / N_EXPERTS][key % N_EXPERTS] = None;
                rt.elastic.free_slot(id);
            }
            self.validate_and_enable(rt)?;
            return Err(format!("detach failed: {e}; exact aliases retained"));
        }
        self.attached = false;
        self.readiness.invalidate_pool();
        Ok(())
    }
}

fn apply_moves(
    leases: &[Option<SlotId>],
    moves: &[BoundaryMove],
) -> Result<Vec<Option<SlotId>>, String> {
    let mut next = leases.to_vec();
    let index = |owner: Owner| {
        owner
            .checked_sub(POOL_OWNER)
            .map(|i| i as usize)
            .filter(|&i| i < leases.len())
            .ok_or("unmanaged boundary-move owner")
    };
    for m in moves {
        for &(id, owner) in &m.evicted {
            let i = index(owner)?;
            if next[i] != Some(id) {
                return Err("stale/duplicate pool eviction".into());
            }
            next[i] = None;
        }
        for &(owner, from, to) in &m.relocated {
            let i = index(owner)?;
            if next[i] != Some(from) || from.units != 1 || to.units != 1 {
                return Err("stale/invalid pool relocation".into());
            }
            next[i] = Some(to);
        }
    }
    let mut ids = next.iter().flatten().copied().collect::<Vec<_>>();
    ids.sort();
    if ids.windows(2).any(|w| w[0].unit + w[0].units > w[1].unit) {
        return Err("overlapping relocated pool units".into());
    }
    Ok(next)
}

fn pool_unit_budget(mode: ResidencyMode, bytes: u64, unit: u64, capacity: u64) -> u64 {
    if mode == ResidencyMode::AliasOnly {
        0
    } else {
        (bytes / unit)
            .min(capacity)
            .min((Owner::MAX - POOL_OWNER) as u64)
    }
}

fn reconcile_leases(n: usize, owners: &[(SlotId, Owner)]) -> Result<Vec<Option<SlotId>>, String> {
    let mut leases = vec![None; n];
    for &(id, owner) in owners {
        let i = owner
            .checked_sub(POOL_OWNER)
            .map(|i| i as usize)
            .filter(|&i| i < n)
            .ok_or("unmanaged owner after failed append")?;
        if id.units != 1 || leases[i].replace(id).is_some() {
            return Err("invalid or duplicate pool owner after failed append".into());
        }
    }
    let mut sorted = leases.iter().flatten().copied().collect::<Vec<_>>();
    sorted.sort();
    if sorted.windows(2).any(|w| w[0].unit == w[1].unit) {
        return Err("overlapping pool owners after failed append".into());
    }
    Ok(leases)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn slot(unit: u32) -> SlotId {
        SlotId { unit, units: 1 }
    }
    fn policy(n: u32) -> Policy {
        let mut costs = [1; N_LAYERS];
        costs[20..].fill(2);
        Policy::new(costs, (0..n).map(|i| Some(slot(i))).collect())
    }
    fn step(p: &mut Policy, layer: usize, ids: &[i32]) -> Plan {
        let plan = p.plan(layer, ids).unwrap();
        p.publish_promotions(&plan);
        plan
    }
    fn assert_consistent(p: &Policy) {
        let mut claimed = vec![None; p.leases.len()];
        for (key, c) in p.entries.iter().enumerate() {
            if let Some(c) = c {
                assert_eq!(c.units, p.costs[key / N_EXPERTS]);
                for &i in &c.leases[..c.units] {
                    assert!(claimed[i].replace(key).is_none());
                    assert!(p.leases[i].is_some());
                }
                if c.units == 2 {
                    assert_eq!(
                        p.leases[c.leases[0]].unwrap().unit + 1,
                        p.leases[c.leases[1]].unwrap().unit
                    );
                }
            }
        }
        assert_eq!(claimed, p.occupied);
    }
    #[test]
    fn failed_async_submission_restores_victims_and_spare_ownership() {
        let mut p = policy(4);
        step(&mut p, 0, &[1,2]);
        let original = p.entries;
        let original_occupants = p.occupied.clone();
        let mut slot_values = original_occupants.clone();
        let mut changes = Vec::new();
        let mut submissions = 0;
        let error = p.stage_swaps(&[4,5,6], &[Some(1),None,Some(2)], &mut changes, |key,slot| {
            submissions += 1;
            // Two submissions reached their slots, the last fails. The driver may also have
            // accepted a failed request, so rollback restores its victim unconditionally.
            if submissions == 3 { return Err("injected submission failure".into()); }
            slot_values[slot.unit as usize] = Some(key);
            Ok(64)
        });
        assert_eq!(error.unwrap_err(), "injected submission failure");
        assert_eq!(submissions,3);
        p.undo_swaps(&changes, |key,slot| { slot_values[slot.unit as usize] = Some(key); Ok(()) }).unwrap();
        assert_eq!(p.entries,original);
        assert_eq!(p.occupied,original_occupants);
        for (i, key) in p.occupied.iter().enumerate() {
            if key.is_some() { assert_eq!(*key,slot_values[i]); }
        }
        assert_consistent(&p);
    }
    #[test]
    fn later_current_hit_is_protected_before_first_miss() {
        let mut p = policy(2);
        step(&mut p, 0, &[1, 2]);
        let old = p.entries[2];
        let plan = step(&mut p, 0, &[3, 2, 3, 2]);
        assert_eq!((plan.n, plan.hits, plan.np, plan.fallback), (2, 1, 1, 0));
        assert_eq!(p.entries[2].unwrap().leases, old.unwrap().leases);
        assert_eq!(&plan.evict[..plan.ne], &[1]);
        assert_consistent(&p);
        let plan = step(&mut p, 0, &[4, 3, 2]);
        assert_eq!((plan.hits, plan.np, plan.fallback), (2, 0, 1));
        assert!(p.entries[4].is_none());
        assert_consistent(&p);
    }
    #[test]
    fn mixed_native_sizes_charge_physical_units_and_preserve_hits() {
        let mut p = policy(3);
        step(&mut p, 0, &[0]);
        step(&mut p, 20, &[1]);
        assert_eq!(p.entries[20 * 128 + 1].unwrap().units, 2);
        assert_eq!(p.occupied.iter().filter(|x| x.is_some()).count(), 3);
        let old = p.entries[20 * 128 + 1].unwrap();
        step(&mut p, 0, &[2]);
        assert_eq!(p.entries[20 * 128 + 1].unwrap(), old);
        assert_consistent(&p);
        let mut small = policy(1);
        let q = step(&mut small, 20, &[1, 2]);
        assert_eq!((q.np, q.fallback), (0, 2));
        assert_eq!(small.active_units(), 1);
    }
    #[test]
    fn impossible_fragmented_pair_does_not_evict_or_publish() {
        let mut p = policy(2);
        p.reset_pool(vec![Some(slot(0)), Some(slot(2))]);
        step(&mut p, 0, &[1, 2]);
        let before = p.entries;
        let q = step(&mut p, 20, &[5]);
        assert_eq!((q.ne, q.np, q.fallback), (0, 0, 1));
        assert_eq!(p.entries, before);
    }
    #[test]
    fn uncompleted_promotions_never_get_resident_pointers() {
        let mut p = policy(1);
        let q = p.plan(0, &[3]).unwrap();
        assert_eq!(p.cached_unit(3), None);
        assert!(p.plan(0, &[3]).is_err());
        // Models publication/copy failure recovery: discard metadata, keep host aliases.
        p.clear();
        assert_eq!(p.cached_unit(3), None);
        assert_consistent(&p);
        let q2 = p.plan(0, &[3]).unwrap();
        p.publish_promotions(&q2);
        assert_eq!(p.cached_unit(3), Some(0));
        assert_eq!(q.np, 1);
    }
    #[test]
    fn malformed_route_has_no_state_or_clock_effect() {
        let mut p = policy(3);
        step(&mut p, 0, &[1, 2]);
        let entries = p.entries;
        let clock = p.clock;
        for ids in [&[-1][..], &[128][..], &[1, 2, 128][..], &[][..]] {
            assert!(p.plan(0, ids).is_err());
        }
        assert!(p.plan(24, &[1]).is_err());
        assert_eq!(p.entries, entries);
        assert_eq!(p.clock, clock);
    }
    #[test]
    fn lru_ties_use_expert_identity_and_routes_use_first_occurrence() {
        let mut p = policy(2);
        let q = step(&mut p, 0, &[8, 4, 8]);
        assert_eq!(&q.unique[..q.n], &[8, 4]);
        let q = step(&mut p, 0, &[7]);
        assert_eq!(&q.evict[..q.ne], &[4]);
        let mut zero = policy(0);
        let q = step(&mut zero, 0, &[5, 5, 2]);
        assert_eq!((q.n, q.hits, q.np, q.fallback), (2, 0, 0, 2));
    }
    #[test]
    fn relocation_chains_and_half_expert_eviction_discard_old_cache() {
        let leases = vec![Some(slot(0)), Some(slot(1)), Some(slot(2)), Some(slot(3))];
        let moves = vec![
            BoundaryMove {
                evicted: vec![(slot(0), POOL_OWNER)],
                relocated: vec![(POOL_OWNER + 3, slot(3), slot(0))],
                units_carved: 1,
            },
            BoundaryMove {
                evicted: vec![(slot(1), POOL_OWNER + 1)],
                relocated: vec![(POOL_OWNER + 3, slot(0), slot(1))],
                units_carved: 1,
            },
        ];
        let next = apply_moves(&leases, &moves).unwrap();
        assert_eq!(next, vec![None, None, Some(slot(2)), Some(slot(1))]);
        let mut p = policy(4);
        step(&mut p, 20, &[1, 2]);
        p.reset_pool(next);
        assert!(p.entries.iter().all(Option::is_none));
        let q = step(&mut p, 20, &[3]);
        assert_eq!(q.np, 1);
        assert_consistent(&p);
    }
    #[test]
    fn stale_foreign_duplicate_and_overlapping_moves_are_rejected() {
        let leases = vec![Some(slot(0)), Some(slot(1))];
        for m in [
            BoundaryMove {
                evicted: vec![(slot(0), 7)],
                ..Default::default()
            },
            BoundaryMove {
                evicted: vec![(slot(1), POOL_OWNER)],
                ..Default::default()
            },
            BoundaryMove {
                evicted: vec![(slot(0), POOL_OWNER), (slot(0), POOL_OWNER)],
                ..Default::default()
            },
            BoundaryMove {
                relocated: vec![(POOL_OWNER, slot(0), slot(1))],
                ..Default::default()
            },
        ] {
            assert!(apply_moves(&leases, &[m]).is_err());
        }
    }
    #[test]
    fn eviction_policy_matches_current_slots_not_stale_locations() {
        let mut e = ResidencyEviction {
            order: vec![POOL_OWNER + 1, POOL_OWNER],
        };
        assert_eq!(
            e.choose_victims(
                1,
                &[
                    (slot(8), POOL_OWNER),
                    (slot(6), 17),
                    (slot(7), POOL_OWNER + 1)
                ]
            ),
            vec![slot(7)]
        );
        assert_eq!(
            e.choose_victims(3, &[(slot(8), POOL_OWNER), (slot(6), 17)]),
            vec![slot(8)]
        );
    }
    #[test]
    fn failed_append_reconciles_without_returned_move_records() {
        let next =
            reconcile_leases(4, &[(slot(8), POOL_OWNER + 2), (slot(1), POOL_OWNER)]).unwrap();
        assert_eq!(next, vec![Some(slot(1)), None, Some(slot(8)), None]);
        assert!(reconcile_leases(4, &[(slot(1), 17)]).is_err());
        assert!(reconcile_leases(4, &[(slot(1), POOL_OWNER), (slot(2), POOL_OWNER)]).is_err());
        assert!(reconcile_leases(4, &[(slot(1), POOL_OWNER), (slot(1), POOL_OWNER + 1)]).is_err());
    }
    #[test]
    fn mapped_release_waits_for_readers_and_retains_on_failed_drain() {
        let events = std::cell::RefCell::new(Vec::new());
        release_after_drain(
            || {
                events.borrow_mut().push("drain");
                0
            },
            || {
                events.borrow_mut().push("free");
                0
            },
        )
        .unwrap();
        assert_eq!(*events.borrow(), vec!["drain", "free"]);
        assert_eq!(
            release_after_drain(|| 700, || panic!("must not free a possible device reader")),
            Err(("context drain", 700))
        );
        assert_eq!(release_after_drain(|| 0, || 1), Err(("mapped release", 1)));
    }
    #[test]
    fn alias_repair_and_failed_idle_transitions_cannot_reenable_stale_pool() {
        for fault in [
            "release ownership",
            "release drain",
            "post-reserve ownership",
            "restore cleanup",
        ] {
            let mut gate = Readiness::default();
            gate.tables_published();
            gate.verified(Ok(())).unwrap();
            assert!(gate.ready());
            // set_budget/restore publish safe pointers before later fallible idle operations.
            gate.invalidate_pool();
            gate.invalidate_tables();
            gate.tables_published();
            assert!(!gate.ready());
            assert!(gate.verified(Err(fault.into())).is_err());
            assert!(!gate.ready());
            gate.tables_published();
            assert!(!gate.ready());
            // A successful ownership reconciliation is required before retry.
            gate.verified(Ok(())).unwrap();
            assert!(gate.ready());
        }
    }
    #[test]
    fn ownership_validation_alone_cannot_reenable_failed_table_publication() {
        let mut gate = Readiness::default();
        gate.tables_published();
        gate.verified(Ok(())).unwrap();
        gate.invalidate_tables();
        assert!(gate.verified(Ok(())).is_err());
        assert!(!gate.ready());
        gate.tables_published();
        gate.verified(Ok(())).unwrap();
        assert!(gate.ready());
    }
    #[test]
    fn failed_engine_cancel_is_poisoned_across_all_alias_and_pool_repairs() {
        let mut gate = Readiness::default();
        gate.tables_published();
        gate.verified(Ok(())).unwrap();
        gate.poison();
        for _ in 0..3 {
            gate.invalidate_pool();
            gate.tables_published();
            assert!(gate.verified(Ok(())).is_err());
            assert!(!gate.ready());
        }
    }
    #[test]
    fn elastic_growth_shrinks_budget_and_moves_only_known_pool_owners() {
        use crate::arena::{Elastic, Layout, LayoutSpec, MIB};
        let layout = Layout::plan(&LayoutSpec {
            arena_bytes: 24 * MIB,
            resident: vec![],
            fixed: vec![],
            slot_unit: MIB,
            min_slot_units: 0,
            kv_unit: 4 * MIB,
            min_kv_units: 0,
            fixed_align: MIB,
        })
        .unwrap();
        let pool = Elastic::new(&layout);
        let leases = (0..20)
            .map(|i| Some(pool.alloc_slot(1, POOL_OWNER + i).unwrap()))
            .collect::<Vec<_>>();
        let mut evict = ResidencyEviction {
            order: (0..20).map(|i| POOL_OWNER + i).collect(),
        };
        let (kv0, m0) = pool.alloc_kv(2, 1, &mut evict).unwrap();
        assert_eq!((m0.evicted.len(), m0.relocated.len()), (4, 4));
        let next = apply_moves(&leases, &[m0]).unwrap();
        assert_eq!(next, reconcile_leases(20, &pool.resident()).unwrap());
        assert_eq!(next.iter().flatten().count(), 16);
        let (kv1, m1) = pool.alloc_kv(2, 1, &mut evict).unwrap();
        let next = apply_moves(&next, &[m1]).unwrap();
        assert_eq!(next, reconcile_leases(20, &pool.resident()).unwrap());
        assert_eq!(next.iter().flatten().count(), 8);
        for id in next.iter().flatten() {
            assert!(pool.slot_offset(*id) + MIB <= pool.stats().boundary);
        }
        assert_eq!(kv0.bytes + kv1.bytes, 16 * MIB);
        assert_eq!(
            pool_unit_budget(ResidencyMode::RouteDma, 19 * MIB + 100, MIB, 24),
            19
        );
        assert_eq!(
            pool_unit_budget(ResidencyMode::AliasOnly, 19 * MIB, MIB, 24),
            0
        );
        assert_eq!(
            pool_unit_budget(ResidencyMode::RouteDma, 100 * MIB, MIB, 24),
            24
        );
    }
    #[test]
    fn native_copy_geometry_never_reencodes_or_copies_padding() {
        use crate::model::ExpertFormat;
        let g = ExpertGeometry {
            layer: 20,
            format: ExpertFormat::Mxfp8,
            parts: [(1000, 256), (50000, 32), (60000, 128), (80000, 16)],
            bytes: 432,
        };
        let base = 0x10000usize as *mut u8;
        let stride = align_up(g.bytes, ALIGN);
        let copy = items(&g, base, stride).unwrap();
        assert_eq!(copy.iter().map(|c| c.len).sum::<u64>(), 128 * 432);
        for e in 0..128 {
            for p in 0..4 {
                let c = &copy[e * 4 + p];
                assert_eq!((c.file_off, c.len), g.file_range(p, e));
                assert_eq!(
                    c.dst,
                    Dst::Host(
                        base.wrapping_add((e as u64 * stride + g.part_offset_in_slot(p)) as usize)
                    )
                );
            }
        }
        assert!(items(&g, base, 256).is_err());
    }
    #[test]
    fn randomized_policy_keeps_every_current_hit_and_conserves_routes() {
        let mut rng = crate::util::Rng(12345);
        for n in [0, 1, 2, 7, 16, 31] {
            let mut p = policy(n);
            for _ in 0..250 {
                let layer = (rng.next_u32() % 24) as usize;
                let ids = (0..32)
                    .map(|_| (rng.next_u32() % 128) as i32)
                    .collect::<Vec<_>>();
                let before = p.entries;
                let q = step(&mut p, layer, &ids);
                assert_eq!(q.n, q.hits + q.np + q.fallback);
                for &key in &q.unique[..q.n] {
                    if let Some(old) = before[key] {
                        assert_eq!(p.entries[key].unwrap().leases, old.leases);
                    }
                }
                assert_consistent(&p);
                assert_eq!(p.active_units(), n as u64);
            }
        }
    }
}
