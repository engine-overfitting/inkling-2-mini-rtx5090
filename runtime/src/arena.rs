//! The device arena (architecture.md §3): one allocation made at start-up, laid out as
//!
//! ```text
//! | resident weights | slot tables | rings | scratch | expert slots ->   free   <- global KV extents |
//! 0                                                   ^ elastic base                               end
//! ```
//!
//! Everything left of the elastic base is fixed for the life of the process. The elastic part is
//! shared by two allocators that grow toward each other: expert slots from the bottom (fixed-size
//! units; an MXFP8 expert takes two adjacent units) and KV extents from the top. Nothing is ever
//! allocated from the driver after start; these are offsets into the one arena.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
#[cfg(feature = "placement-bench")]
#[path = "placement_bench_arena.rs"]
pub(crate) mod placement_bench;

#[path = "joint_kv_store/lease.rs"]
pub(crate) mod joint_lease;

pub const ALIGN: u64 = 256;
pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

pub fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
}

/// What the fixed part of the arena must hold.
#[derive(Debug, Clone)]
pub struct LayoutSpec {
    pub arena_bytes: u64,
    /// (name, bytes) of every always-resident tensor, in the order they are placed.
    pub resident: Vec<(String, u64)>,
    /// Fixed regions after the weights (rings, scratch, tables): (name, bytes).
    pub fixed: Vec<(String, u64)>,
    /// Expert slot unit (one NVFP4 expert).
    pub slot_unit: u64,
    /// Slot units that must fit at start (the rest of the elastic region is shared with KV).
    pub min_slot_units: u64,
    /// One KV allocation unit (the smallest extent of any state kind; see kv.rs).
    pub kv_unit: u64,
    /// KV units carved at start.
    pub min_kv_units: u64,
    /// Alignment of the fixed regions and of the elastic base (2 MiB in the engine).
    pub fixed_align: u64,
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub arena_bytes: u64,
    /// Fixed regions in address order: "weights", then the `fixed` list.
    pub regions: Vec<Region>,
    /// Offset of each resident tensor (absolute, inside the arena).
    pub tensor_offset: BTreeMap<String, u64>,
    pub elastic_base: u64,
    pub slot_unit: u64,
    pub kv_unit: u64,
    pub min_slot_units: u64,
    pub min_kv_units: u64,
}

impl Layout {
    pub fn plan(spec: &LayoutSpec) -> Result<Layout, String> {
        let mut off = 0u64;
        let mut tensor_offset = BTreeMap::new();
        for (name, bytes) in &spec.resident {
            off = align_up(off, ALIGN);
            tensor_offset.insert(name.clone(), off);
            off += bytes;
        }
        let mut regions = vec![Region { name: "weights (always resident)".into(), offset: 0, bytes: off }];
        for (name, bytes) in &spec.fixed {
            off = align_up(off, spec.fixed_align);
            regions.push(Region { name: name.clone(), offset: off, bytes: *bytes });
            off += bytes;
        }
        let elastic_base = align_up(off, spec.fixed_align);
        let l = Layout {
            arena_bytes: spec.arena_bytes,
            regions,
            tensor_offset,
            elastic_base,
            slot_unit: spec.slot_unit,
            kv_unit: spec.kv_unit,
            min_slot_units: spec.min_slot_units,
            min_kv_units: spec.min_kv_units,
        };
        let need = elastic_base + spec.min_slot_units * spec.slot_unit + spec.min_kv_units * spec.kv_unit;
        if need > spec.arena_bytes {
            return Err(format!(
                "arena too small: need {:.1} MiB (fixed {:.1} + {} slots + {} KV units), have {:.1} MiB",
                need as f64 / MIB as f64,
                elastic_base as f64 / MIB as f64,
                spec.min_slot_units,
                spec.min_kv_units,
                spec.arena_bytes as f64 / MIB as f64
            ));
        }
        Ok(l)
    }

    pub fn region(&self, name: &str) -> &Region {
        self.regions.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("no region {name}"))
    }
}

// ------------------------------------------------------------------------------------------------
// Elastic part: expert slots (bottom up) and KV units (top down) with a movable boundary.
// ------------------------------------------------------------------------------------------------

/// Owner tag of a slot allocation: `layer * 128 + expert` for expert weights.
pub type Owner = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId {
    pub unit: u32,
    pub units: u32,
}

/// Picks resident experts to evict when the KV side needs their space (architecture.md §3: by
/// measured stall saved per byte; the ranking comes from unknown-expert-skew). It may name any
/// resident allocation, not only the ones physically in the way: those are relocated.
pub trait EvictionPolicy {
    /// Return allocations whose total units are at least `units` (fewer means "cannot").
    fn choose_victims(&mut self, units: u64, resident: &[(SlotId, Owner)]) -> Vec<SlotId>;
}

/// Refuses to evict anything (the default when no expert slots are in use).
pub struct NoEviction;
impl EvictionPolicy for NoEviction {
    fn choose_victims(&mut self, _units: u64, _resident: &[(SlotId, Owner)]) -> Vec<SlotId> {
        Vec::new()
    }
}

/// What moving the boundary did to the expert slots. The caller must, stream-ordered before the
/// next step that reads them: copy each relocated slot's bytes (from -> to) and rewrite the slot
/// table entries of relocated and evicted owners.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct BoundaryMove {
    pub evicted: Vec<(SlotId, Owner)>,
    pub relocated: Vec<(Owner, SlotId, SlotId)>,
    pub units_carved: u64,
}

/// Atomic no-move allocation failures. Every error leaves all Elastic state unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoMoveError {
    InvalidRequest,
    NoCapacity,
    WouldMoveSlots,
}

#[derive(Debug, Clone)]
struct ElasticState {
    base: u64,
    end: u64,
    slot_unit: u64,
    kv_unit: u64,
    /// slot_used[i]: slot unit i is occupied; allocations are recorded in `allocs`.
    slot_used: Vec<bool>,
    allocs: BTreeMap<u32, (u32, Owner)>,
    /// KV units carved from the top; unit k occupies [end-(k+1)*kv_unit, end-k*kv_unit).
    carved: u64,
    kv_used: Vec<bool>,
}

impl ElasticState {
    fn boundary(&self) -> u64 {
        self.end - self.carved * self.kv_unit
    }
    /// First slot unit that is (even partly) at or above byte offset `b`.
    fn first_unit_at(&self, b: u64) -> usize {
        (((b.max(self.base)) - self.base) / self.slot_unit) as usize
    }
    fn units_below(&self, b: u64) -> usize {
        self.first_unit_at(b).min(self.slot_used.len())
    }
    fn find_free_slot(&self, units: u32, limit: usize) -> Option<u32> {
        let u = units as usize;
        let mut i = 0;
        while i + u <= limit {
            if self.slot_used[i..i + u].iter().all(|x| !x) {
                return Some(i as u32);
            }
            i += u;
        }
        None
    }
    fn mark_slot(&mut self, unit: u32, units: u32, used: bool) {
        self.slot_used[unit as usize..(unit + units) as usize].iter_mut().for_each(|x| *x = used);
    }
    fn kv_run_free(&self, start: u64, n: u64) -> bool {
        (start..start + n).all(|k| k >= self.carved || !self.kv_used[k as usize])
    }
}

/// A run of KV units (an extent, or a snapshot's ring copy). Returns its units on drop.
#[derive(Debug)]
pub struct KvUnits {
    pub first: u64,
    pub units: u64,
    /// Arena offset of the lowest byte.
    pub offset: u64,
    pub bytes: u64,
    pool: Arc<Mutex<ElasticState>>,
}
impl Drop for KvUnits {
    fn drop(&mut self) {
        let mut s = self.pool.lock().unwrap();
        for k in self.first..self.first + self.units {
            s.kv_used[k as usize] = false;
        }
    }
}

#[derive(Clone)]
pub struct Elastic {
    st: Arc<Mutex<ElasticState>>,
}

impl Elastic {
    pub fn new(layout: &Layout) -> Elastic {
        let base = layout.elastic_base;
        let u = layout.kv_unit.max(1);
        // KV units are indexed down from the arena end; only whole units above `base` exist
        let end = (layout.arena_bytes / ALIGN * ALIGN).max(base);
        let n_slots = ((end - base) / layout.slot_unit) as usize;
        let n_kv = ((end - base) / u) as usize;
        let e = Elastic {
            st: Arc::new(Mutex::new(ElasticState {
                base,
                end,
                slot_unit: layout.slot_unit,
                kv_unit: u,
                slot_used: vec![false; n_slots],
                allocs: BTreeMap::new(),
                carved: 0,
                kv_used: vec![false; n_kv],
            })),
        };
        if layout.min_kv_units > 0 {
            let mut s = e.st.lock().unwrap();
            s.carved = layout.min_kv_units; // layout guarantees they fit
        }
        e
    }

    pub fn kv_unit(&self) -> u64 {
        self.st.lock().unwrap().kv_unit
    }

    /// Allocate `units` (1 NVFP4, 2 MXFP8) adjacent slot units, aligned to `units`, below the boundary.
    pub fn alloc_slot(&self, units: u32, owner: Owner) -> Option<SlotId> {
        let mut s = self.st.lock().unwrap();
        let lim = s.units_below(s.boundary());
        let u = s.find_free_slot(units, lim)?;
        s.mark_slot(u, units, true);
        s.allocs.insert(u, (units, owner));
        Some(SlotId { unit: u, units })
    }
    pub fn free_slot(&self, id: SlotId) {
        let mut s = self.st.lock().unwrap();
        assert_eq!(s.allocs.remove(&id.unit).map(|a| a.0), Some(id.units), "free of unknown slot {id:?}");
        s.mark_slot(id.unit, id.units, false);
    }
    pub fn slot_offset(&self, id: SlotId) -> u64 {
        let s = self.st.lock().unwrap();
        s.base + id.unit as u64 * s.slot_unit
    }
    pub fn resident(&self) -> Vec<(SlotId, Owner)> {
        let s = self.st.lock().unwrap();
        s.allocs.iter().map(|(&u, &(n, o))| (SlotId { unit: u, units: n }, o)).collect()
    }

    /// Physical one-unit slots that first-fit can lease below a planned KV boundary after
    /// the caller returns its own pool. Other owners and live KV reservations stay in place.
    pub(crate) fn slots_after_release(&self, limit: u64, leases: impl Iterator<Item=(SlotId, Owner)>) -> Result<Vec<u32>,String> {
        let s = self.st.lock().unwrap();
        let mut occupied = s.slot_used.clone();
        for (id, owner) in leases {
            if s.allocs.get(&id.unit) != Some(&(id.units,owner)) {
                return Err("static placement forecast: slot owner changed".into());
            }
            occupied[id.unit as usize..(id.unit+id.units) as usize].fill(false);
        }
        let below = s.units_below(s.boundary()).min(limit as usize);
        Ok((0..below).filter(|&i| !occupied[i]).map(|i| i as u32).collect())
    }

    /// Pure first-fit forecast, including fragmentation and the current physical boundary.
    /// `requests` follow actual allocation order; no owner, lease, or KV bit is changed.
    /// Reserve counts all native expert slots, independently of cache warmth/budget.
    pub fn kv_requests_fit(&self, requests: &[(u64, u64)], reserve_slots: u64) -> bool {
        let s = self.st.lock().unwrap();
        let mut used = s.kv_used.clone();
        let mut carved = s.carved;
        for &(units, align) in requests {
            if units == 0 || align == 0 { return false; }
            let Some(limit) = (used.len() as u64).checked_sub(units) else { return false; };
            let mut start = 0;
            while used[start as usize..(start + units) as usize].iter().any(|x| *x) {
                let Some(next) = start.checked_add(align).filter(|&v| v <= limit) else { return false; };
                start = next;
            }
            used[start as usize..(start + units) as usize].fill(true);
            carved = carved.max(start + units);
        }
        s.units_below(s.end - carved * s.kv_unit) as u64 >= reserve_slots
    }

    /// Task spec-full-context-alias: would `requests` succeed one after another through `alloc_kv` with NoEviction (the
    /// default's allocation: in-the-way slots may be relocated into lower holes, nothing is evicted)? Exact simulation
    /// on a copy of the state; nothing changes. None: does not fit; Some(moved): fits, `moved` if a slot had to move.
    pub fn kv_requests_sim(&self, requests: &[(u64, u64)]) -> Option<bool> {
        let copy = self.st.lock().unwrap().clone();
        let sim = Elastic { st: Arc::new(Mutex::new(copy)) };
        let mut held = Vec::with_capacity(requests.len());
        let mut moved = false;
        for &(units, align) in requests {
            let (k, mv) = sim.alloc_kv(units, align, &mut NoEviction).ok()?;
            moved |= !mv.relocated.is_empty() || !mv.evicted.is_empty();
            held.push(k);
        }
        Some(moved)
    }

    /// Task exact-kv-adaptive-alias: the slot unit at which the boundary would stand after `requests` (the forecast of
    /// kv_requests_fit), or None if they do not fit on the KV side at all. No state changes.
    pub fn kv_requests_boundary_unit(&self, requests: &[(u64, u64)]) -> Option<u64> {
        let s = self.st.lock().unwrap();
        let mut used = s.kv_used.clone();
        let mut carved = s.carved;
        for &(units, align) in requests {
            if units == 0 || align == 0 { return None; }
            let limit = (used.len() as u64).checked_sub(units)?;
            let mut start = 0;
            while used[start as usize..(start + units) as usize].iter().any(|x| *x) {
                start = start.checked_add(align).filter(|&v| v <= limit)?;
            }
            used[start as usize..(start + units) as usize].fill(true);
            carved = carved.max(start + units);
        }
        let b = s.end.checked_sub(carved * s.kv_unit).filter(|&b| b >= s.base)?;
        Some(s.units_below(b) as u64)
    }

    /// Allocate without moving or evicting any expert allocation. Planning and publication use
    /// one lock; unlike alloc_kv + NoEviction, lower free holes never authorize relocation.
    /// Fragmented allocations wholly below the new boundary are permitted.
    pub fn alloc_kv_no_moves(&self, units: u64, align: u64) -> Result<(KvUnits, BoundaryMove), NoMoveError> {
        if units == 0 || align == 0 {
            return Err(NoMoveError::InvalidRequest);
        }
        let mut s = self.st.lock().unwrap();
        let n_kv = s.kv_used.len() as u64;
        let limit = n_kv.checked_sub(units).ok_or(NoMoveError::NoCapacity)?;
        let mut start = 0u64;
        while !s.kv_run_free(start, units) {
            start = start.checked_add(align).filter(|&x| x <= limit).ok_or(NoMoveError::NoCapacity)?;
        }
        let end = start + units; // bounded by n_kv
        let new_carved = s.carved.max(end);
        let nb = s.end - new_carved * s.kv_unit;
        let first = s.first_unit_at(nb) as u64;
        if s.allocs.iter().any(|(&u, &(n, _))| u as u64 + n as u64 > first) {
            return Err(NoMoveError::WouldMoveSlots);
        }
        let mv = BoundaryMove { units_carved: new_carved - s.carved, ..Default::default() };
        s.carved = new_carved;
        for k in start..end {
            s.kv_used[k as usize] = true;
        }
        Ok((KvUnits { first: start, units, offset: s.end - end * s.kv_unit,
            bytes: units * s.kv_unit, pool: self.st.clone() }, mv))
    }

    /// Allocate `units` adjacent KV units aligned to `align` (the closest such run to the top).
    /// If the carved space has no such run, the boundary moves down; expert slots in the way are
    /// relocated below it, after `policy` has evicted enough experts to make room.
    pub fn alloc_kv(&self, units: u64, align: u64, policy: &mut dyn EvictionPolicy) -> Result<(KvUnits, BoundaryMove), String> {
        let mut s = self.st.lock().unwrap();
        let align = align.max(1);
        let n_kv = s.kv_used.len() as u64;
        let mut start = 0;
        while start + units <= n_kv && !s.kv_run_free(start, units) {
            start += align;
        }
        if start + units > n_kv {
            return Err("KV side full: no room for another extent".into());
        }
        let mut mv = BoundaryMove::default();
        let new_carved = s.carved.max(start + units);
        if new_carved > s.carved {
            let nb = s.end - new_carved * s.kv_unit;
            if nb < s.base {
                return Err("KV side full: boundary would cross the fixed regions".into());
            }
            let first = s.first_unit_at(nb) as u32;
            // occupied allocations in the way, in address order
            let in_way: Vec<(u32, u32, Owner)> =
                s.allocs.range(first.saturating_sub(1)..).filter(|(&u, &(n, _))| u + n > first).map(|(&u, &(n, o))| (u, n, o)).collect();
            if !in_way.is_empty() {
                // try to place them below `first`; ask the policy for victims while it does not fit
                let mut evicted: Vec<(SlotId, Owner)> = Vec::new();
                let mut fits = false;
                for _attempt in 0..4 {
                    let mut sim = s.slot_used.clone();
                    for (u, n, _) in &in_way {
                        sim[*u as usize..(*u + *n) as usize].iter_mut().for_each(|x| *x = false);
                    }
                    for (id, _) in &evicted {
                        sim[id.unit as usize..(id.unit + id.units) as usize].iter_mut().for_each(|x| *x = false);
                    }
                    let mut deficit = 0u64;
                    for (u, n, _) in &in_way {
                        if evicted.iter().any(|(id, _)| id.unit == *u) {
                            continue;
                        }
                        let un = *n as usize;
                        let mut i = 0;
                        let mut placed = false;
                        while i + un <= first as usize {
                            if sim[i..i + un].iter().all(|x| !x) {
                                sim[i..i + un].iter_mut().for_each(|x| *x = true);
                                placed = true;
                                break;
                            }
                            i += un;
                        }
                        if !placed {
                            deficit += *n as u64;
                        }
                    }
                    if deficit == 0 {
                        fits = true;
                        break;
                    }
                    let resident: Vec<(SlotId, Owner)> = s
                        .allocs
                        .iter()
                        .filter(|(&u, _)| !evicted.iter().any(|(id, _)| id.unit == u))
                        .map(|(&u, &(n, o))| (SlotId { unit: u, units: n }, o))
                        .collect();
                    let v = policy.choose_victims(deficit, &resident);
                    if v.is_empty() {
                        return Err(format!("expert slots in the way and the policy evicted nothing ({deficit} units needed)"));
                    }
                    for id in v {
                        let o = s.allocs.get(&id.unit).ok_or_else(|| format!("policy named a free slot {id:?}"))?.1;
                        evicted.push((id, o));
                    }
                }
                if !fits {
                    return Err("expert slots in the way: the policy did not free enough room".into());
                }
                // apply (nothing above has changed state): free the victims, then move what is in the way
                for (id, _) in &evicted {
                    s.allocs.remove(&id.unit);
                    s.mark_slot(id.unit, id.units, false);
                }
                for (u, n, o) in in_way {
                    if evicted.iter().any(|(id, _)| id.unit == u) {
                        continue;
                    }
                    s.allocs.remove(&u);
                    s.mark_slot(u, n, false);
                    let to = s.find_free_slot(n, first as usize).ok_or("slot relocation failed after eviction")?;
                    s.mark_slot(to, n, true);
                    s.allocs.insert(to, (n, o));
                    mv.relocated.push((o, SlotId { unit: u, units: n }, SlotId { unit: to, units: n }));
                }
                mv.evicted = evicted;
            }
            mv.units_carved = new_carved - s.carved;
            s.carved = new_carved;
        }
        for k in start..start + units {
            s.kv_used[k as usize] = true;
        }
        let offset = s.end - (start + units) * s.kv_unit;
        let bytes = units * s.kv_unit;
        Ok((KvUnits { first: start, units, offset, bytes, pool: self.st.clone() }, mv))
    }

    /// Compaction support (task fused-repair-default): the lowest unit index s < `own_first` such that units
    /// [s, s + units) are all free or inside the caller's own run [own_first, own_first + units), within the
    /// current carve. None if no such shallower place exists.
    pub fn find_kv_run_above(&self, units: u64, own_first: u64) -> Option<u64> {
        let s = self.st.lock().unwrap();
        let own = own_first..own_first + units;
        (0..own_first).find(|&st| st + units <= s.carved
            && (st..st + units).all(|k| !s.kv_used[k as usize] || own.contains(&k)))
    }
    /// Claim [first, first + units) for a move of the run at `own_first` (units inside the old run may be used).
    pub fn claim_kv_range(&self, first: u64, units: u64, own_first: u64) -> Option<KvUnits> {
        let mut s = self.st.lock().unwrap();
        let own = own_first..own_first + units;
        if first + units > s.carved || !(first..first + units).all(|k| !s.kv_used[k as usize] || own.contains(&k)) { return None; }
        for k in first..first + units { s.kv_used[k as usize] = true; }
        Some(KvUnits { first, units, offset: s.end - (first + units) * s.kv_unit, bytes: units * s.kv_unit, pool: self.st.clone() })
    }
    /// After the old run of an overlapping move was dropped: mark the units the new run still owns.
    pub fn remark_kv_used(&self, first: u64, units: u64) {
        let mut s = self.st.lock().unwrap();
        for k in first..first + units { s.kv_used[k as usize] = true; }
    }

    /// Move the boundary back up over free KV units at its edge; returns the units released.
    pub fn release_free_kv(&self) -> u64 {
        let mut s = self.st.lock().unwrap();
        let mut n = 0;
        while s.carved > 0 && !s.kv_used[(s.carved - 1) as usize] {
            s.carved -= 1;
            n += 1;
        }
        n
    }

    pub fn stats(&self) -> ElasticStats {
        let s = self.st.lock().unwrap();
        ElasticStats {
            base: s.base,
            end: s.end,
            boundary: s.boundary(),
            unit: s.slot_unit,
            units_used: s.slot_used.iter().filter(|x| **x).count() as u64,
            units_capacity: s.units_below(s.boundary()) as u64,
            highest_used_unit_end: s.slot_used.iter().rposition(|x| *x).map(|i| s.base + (i as u64 + 1) * s.slot_unit),
            kv_carved: s.carved,
            kv_used: s.kv_used.iter().filter(|x| **x).count() as u64,
            kv_unit: s.kv_unit,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ElasticStats {
    pub base: u64,
    pub end: u64,
    pub boundary: u64,
    pub unit: u64,
    pub units_used: u64,
    pub units_capacity: u64,
    pub highest_used_unit_end: Option<u64>,
    pub kv_carved: u64,
    pub kv_used: u64,
    pub kv_unit: u64,
}

/// Human-readable layout dump (offsets relative to the arena base, plus absolute device addresses).
pub fn dump(layout: &Layout, el: &ElasticStats, base_addr: u64) -> String {
    let mut s = String::new();
    let mib = |x: u64| x as f64 / MIB as f64;
    let _ = writeln!(s, "arena: {:.1} MiB at 0x{base_addr:x}", mib(layout.arena_bytes));
    let _ = writeln!(s, "  {:>12} {:>12} {:>10}  region", "start", "end", "MiB");
    let mut row = |name: &str, a: u64, b: u64| {
        let _ = writeln!(s, "  0x{a:010x} 0x{b:010x} {:>10.2}  {name}", mib(b.saturating_sub(a)));
    };
    for r in &layout.regions {
        row(&r.name, r.offset, r.offset + r.bytes);
    }
    let slot_top = el.highest_used_unit_end.unwrap_or(el.base);
    row(
        &format!("expert slots: {} of {} units used ({:.2} MiB/unit)", el.units_used, el.units_capacity, mib(el.unit)),
        el.base,
        slot_top,
    );
    row("free (slots grow up, KV grows down)", slot_top, el.boundary);
    row(
        &format!("KV: {} units carved, {} in use ({:.1} MiB/unit)", el.kv_carved, el.kv_used, mib(el.kv_unit)),
        el.boundary,
        el.end,
    );
    if el.end < layout.arena_bytes {
        row("tail (below unit alignment)", el.end, layout.arena_bytes);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> LayoutSpec {
        LayoutSpec {
            arena_bytes: 64 * MIB,
            resident: vec![("a".into(), 1000), ("b".into(), 10), ("c".into(), 3 * MIB)],
            fixed: vec![("rings".into(), 5 * MIB), ("scratch".into(), MIB)],
            slot_unit: 4 * MIB,
            min_slot_units: 4,
            kv_unit: 8 * MIB,
            min_kv_units: 2,
            fixed_align: 2 * MIB,
        }
    }

    fn pressure_arena() -> Elastic {
        Elastic::new(&Layout::plan(&LayoutSpec { arena_bytes: 128*MIB, resident: vec![], fixed: vec![],
            slot_unit: MIB, min_slot_units: 0, kv_unit: MIB, min_kv_units: 0, fixed_align: MIB }).unwrap())
    }

    #[test]
    fn forecast_reserves_transition_workspace_without_mutating_owners() {
        let e = pressure_arena();
        let slot = e.alloc_slot(32, 7).unwrap();
        let (raw, _) = e.alloc_kv(64, 1, &mut NoEviction).unwrap();
        let before = (e.stats().kv_carved, e.stats().kv_used, e.resident());
        assert!(e.kv_requests_fit(&[(16, 1)], 32));
        assert!(!e.kv_requests_fit(&[(16, 1), (36, 1)], 32));
        assert!(!e.kv_requests_fit(&[(u64::MAX, 1)], 32));
        assert!(!e.kv_requests_fit(&[(1, 0)], 32));
        assert_eq!(before, (e.stats().kv_carved, e.stats().kv_used, e.resident()));
        drop(raw);
        e.free_slot(slot);
    }

    #[test]
    fn forecast_observes_holes_alignment_and_real_allocation_order() {
        let e = pressure_arena();
        let a = e.alloc_kv(16, 1, &mut NoEviction).unwrap().0;
        let b = e.alloc_kv(9, 1, &mut NoEviction).unwrap().0;
        let c = e.alloc_kv(16, 1, &mut NoEviction).unwrap().0;
        drop(a); // 16 free units at the top, then an occupied 9-unit packed page.
        // A 17-unit request cannot use that hole; total-free arithmetic would miss this.
        assert!(!e.kv_requests_fit(&[(17, 1)], 72));
        assert!(e.kv_requests_fit(&[(16, 1), (9, 1)], 72));
        let d = e.alloc_kv(16, 1, &mut NoEviction).unwrap().0;
        let f = e.alloc_kv(9, 1, &mut NoEviction).unwrap().0;
        assert_eq!((d.first, f.first), (0, 41));
        assert!(e.stats().units_capacity >= 72);
        drop((b,c,d,f));
    }

    #[test]
    fn full_pressure_batches_preserve_native_29gib_expert_capacity() {
        // Native allocation replay, not a CUDA/performance or snapshot-capacity claim.
        // Geometry is the measured 1M/T2048 fixed layout; KV uses real first-fit allocations.
        for arena_mib in [28_000, 29_000] {
            let e = Elastic::new(&Layout::plan(&LayoutSpec {
                arena_bytes: arena_mib*MIB, resident: vec![], fixed: vec![("fixed".into(),3716*MIB)],
                slot_unit: 4_478_976, min_slot_units: 0, kv_unit: 4*MIB,
                min_kv_units: 0, fixed_align: 2*MIB,
            }).unwrap());
            let mut pages: Vec<KvUnits> = vec![];
            let mut n = 0_u64;
            let mut first = None;
            let mut min_slots = u64::MAX;
            let mut events = 0;
            while n < 1_048_512 {
                let t = (1_048_512-n).min(2048);
                if (n+t).div_ceil(4096) > pages.len() as u64 {
                    if !e.kv_requests_fit(&[(16,1),(9,1)], 3584) {
                        events += 1;
                        let eligible = n.saturating_sub(16*4096+64)/4096;
                        for page in pages.iter_mut().take(eligible as usize).filter(|p| p.units == 16) {
                            let packed = e.alloc_kv(9,1,&mut NoEviction).unwrap().0;
                            min_slots = min_slots.min(e.stats().units_capacity);
                            *page = packed;
                            e.release_free_kv();
                            first.get_or_insert(n);
                        }
                    }
                    pages.push(e.alloc_kv(16,1,&mut NoEviction).unwrap().0);
                    min_slots = min_slots.min(e.stats().units_capacity);
                }
                n += t;
            }
            assert_eq!(first, Some(if arena_mib == 28_000 { 569_344 } else { 634_880 }));
            assert!(events > 0);
            let far = pages.iter().filter(|p| p.units == 9).count() as u64 * 4096;
            assert!(far <= n-16*4096-64);
            if arena_mib == 29_000 {
                assert_eq!((events, min_slots, e.stats().kv_carved*4, e.stats().kv_used*4), (4,3588,9956,9804));
                assert_eq!(pages.iter().filter(|p| p.units == 9).count(), 235);
            } else {
                assert_eq!(e.stats().units_capacity, 3400, "avoid the single-page fragmentation regression");
            }
        }
    }

    #[test]
    fn first_fit_forecast_matches_real_sequence_under_fragmentation() {
        // Deterministic allocation/free history, including alignment and empty runs.
        let e = pressure_arena();
        let mut held = Vec::new();
        let mut seed = 0x1827_u64;
        for _ in 0..500 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if seed & 3 == 0 && !held.is_empty() { drop(held.remove((seed as usize >> 8) % held.len())); }
            let request = (1 + (seed >> 24) % 12, 1 + (seed >> 36) % 4);
            let predicted = e.kv_requests_fit(&[request], 0);
            let actual = e.alloc_kv(request.0, request.1, &mut NoEviction);
            assert_eq!(predicted, actual.is_ok());
            if let Ok((run, _)) = actual { held.push(run); }
            e.release_free_kv();
        }
    }

    #[test]
    fn plan_aligns_and_orders() {
        let l = Layout::plan(&spec()).unwrap();
        assert_eq!(l.tensor_offset["a"], 0);
        assert_eq!(l.tensor_offset["b"], 1024);
        assert_eq!(l.tensor_offset["c"], 1280);
        assert_eq!(l.region("rings").offset, 4 * MIB);
        assert_eq!(l.region("scratch").offset, 10 * MIB);
        assert_eq!(l.elastic_base, 12 * MIB);
        for w in l.regions.windows(2) {
            assert!(w[0].offset + w[0].bytes <= w[1].offset, "regions overlap");
        }
    }

    #[test]
    fn plan_rejects_too_small() {
        let mut s = spec();
        s.arena_bytes = 30 * MIB;
        assert!(Layout::plan(&s).is_err());
    }

    /// Evicts the lowest-owner allocations first (stand-in for a measured ranking).
    struct LowestOwnerFirst(Vec<Owner>);
    impl EvictionPolicy for LowestOwnerFirst {
        fn choose_victims(&mut self, units: u64, resident: &[(SlotId, Owner)]) -> Vec<SlotId> {
            let mut r = resident.to_vec();
            r.sort_by_key(|x| x.1);
            let mut got = 0;
            let mut v = vec![];
            for (id, o) in r {
                if got >= units {
                    break;
                }
                got += id.units as u64;
                self.0.push(o);
                v.push(id);
            }
            v
        }
    }

    #[test]
    fn kv_units_come_from_the_top_and_return() {
        let l = Layout::plan(&spec()).unwrap();
        let e = Elastic::new(&l);
        // elastic = [12, 64) MiB, 2 units pre-carved -> boundary 48 MiB
        assert_eq!(e.stats().boundary, 48 * MIB);
        let (a, mv) = e.alloc_kv(1, 1, &mut NoEviction).unwrap();
        assert_eq!((a.offset, mv), (56 * MIB, BoundaryMove::default()));
        let (b, _) = e.alloc_kv(2, 2, &mut NoEviction).unwrap(); // aligned pair: units 2,3 -> carve 2
        assert_eq!(b.first, 2);
        assert_eq!(b.offset, 32 * MIB);
        assert_eq!(e.stats().boundary, 32 * MIB);
        drop(b);
        assert_eq!(e.release_free_kv(), 3); // units 3, 2 and the pre-carved, unused 1
        assert_eq!(e.stats().boundary, 56 * MIB);
        drop(a);
        assert_eq!(e.release_free_kv(), 1);
        assert_eq!(e.stats().boundary, 64 * MIB);
    }

    #[test]
    fn boundary_relocates_and_evicts_slots_through_the_policy() {
        let l = Layout::plan(&spec()).unwrap();
        let e = Elastic::new(&l);
        // capacity below 48 MiB: 9 units (12..48). Fill them: one MXFP8 pair + 7 singles
        let mx = e.alloc_slot(2, 1000).unwrap();
        assert_eq!(mx.unit, 0);
        let singles: Vec<_> = (0..7).map(|i| e.alloc_slot(1, i).unwrap()).collect();
        assert!(e.alloc_slot(1, 99).is_none());
        // free one single low down: room for one relocation
        e.free_slot(singles[0]); // unit 2
        let (u0, _) = e.alloc_kv(2, 1, &mut NoEviction).unwrap(); // pre-carved units 0,1: no move
        assert_eq!(u0.first, 0);
        // the next unit (index 2) sits at [40, 48): slot units 7 and 8 are in the way
        let mut pol = LowestOwnerFirst(vec![]);
        let (u2, mv) = e.alloc_kv(1, 1, &mut pol).unwrap();
        assert_eq!(u2.offset, 40 * MIB);
        assert_eq!(mv.units_carved, 1);
        // two in the way, one free hole below -> the policy evicts one (lowest owner = 1)
        assert_eq!(pol.0, vec![1]);
        assert_eq!(mv.evicted.len(), 1);
        assert_eq!(mv.relocated.len(), 2, "{mv:?}"); // both slots in the way move into the two holes
        for (_, from, to) in &mv.relocated {
            assert!(from.unit >= 7 && to.unit < 7, "{mv:?}");
        }
        let st = e.stats();
        assert_eq!(st.boundary, 40 * MIB);
        assert_eq!(st.units_capacity, 7);
        assert_eq!(st.units_used, 7);
        assert!(st.highest_used_unit_end.unwrap() <= 40 * MIB);
        // every remaining owner is still resident exactly once
        let mut owners: Vec<_> = e.resident().iter().map(|x| x.1).collect();
        owners.sort();
        assert_eq!(owners, vec![2, 3, 4, 5, 6, 1000]);
        drop((u0, u2));
    }

    #[test]
    fn no_eviction_policy_fails_cleanly() {
        let l = Layout::plan(&spec()).unwrap();
        let e = Elastic::new(&l);
        for i in 0..9 {
            e.alloc_slot(1, i).unwrap();
        }
        let (_a, _) = e.alloc_kv(2, 1, &mut NoEviction).unwrap();
        let before = e.stats();
        assert!(e.alloc_kv(1, 1, &mut NoEviction).is_err());
        let after = e.stats();
        assert_eq!((before.boundary, before.units_used), (after.boundary, after.units_used), "failed call changed nothing");
    }

    #[test]
    fn kv_units_shared_across_threads() {
        let l = Layout::plan(&spec()).unwrap();
        let e = Elastic::new(&l);
        let x = Arc::new(e.alloc_kv(1, 1, &mut NoEviction).unwrap().0);
        let hs: Vec<_> = (0..4).map(|_| {
            let y = x.clone();
            std::thread::spawn(move || y.offset)
        }).collect();
        for h in hs {
            assert_eq!(h.join().unwrap(), x.offset);
        }
        drop(x);
        assert_eq!(e.stats().kv_used, 0);
    }
    fn allocator_image(e: &Elastic) -> (u64, Vec<bool>, Vec<bool>, BTreeMap<u32, (u32, Owner)>) {
        let s = e.st.lock().unwrap();
        (s.carved, s.kv_used.clone(), s.slot_used.clone(), s.allocs.clone())
    }

    #[test]
    fn no_move_rejects_relocatable_owners_atomically() {
        let e = Elastic::new(&Layout::plan(&spec()).unwrap());
        let slots: Vec<_> = (0..9).map(|i| e.alloc_slot(1, i).unwrap()).collect();
        e.free_slot(slots[1]);
        e.free_slot(slots[3]); // Enough lower holes for both crossing allocations.
        let (_precarved, _) = e.alloc_kv_no_moves(2, 1).unwrap();
        let before = allocator_image(&e);
        assert_eq!(e.alloc_kv_no_moves(1, 1).unwrap_err(), NoMoveError::WouldMoveSlots);
        assert_eq!(allocator_image(&e), before);
        let (_reclaim, moves) = e.alloc_kv(1, 1, &mut NoEviction).unwrap();
        assert_eq!(moves.relocated.len(), 2);
        assert!(moves.evicted.is_empty()); // NoEviction is weaker than no-move.
    }

    #[test]
    fn no_move_accepts_safe_fragmentation_and_carved_holes() {
        let e = Elastic::new(&Layout::plan(&spec()).unwrap());
        let slots: Vec<_> = (0..6).map(|i| e.alloc_slot(1, i).unwrap()).collect();
        e.free_slot(slots[1]);
        e.free_slot(slots[3]);
        let owners = e.resident();
        let (old, _) = e.alloc_kv_no_moves(2, 1).unwrap();
        let (new, mv) = e.alloc_kv_no_moves(1, 1).unwrap();
        assert_eq!(new.offset, 40 * MIB);
        assert_eq!(mv, BoundaryMove { units_carved: 1, ..Default::default() });
        assert_eq!(e.resident(), owners);
        drop(old);
        let (hole, mv) = e.alloc_kv_no_moves(1, 2).unwrap();
        assert_eq!(hole.first, 0);
        assert_eq!(mv, BoundaryMove::default());
        assert_eq!(e.resident(), owners);
    }

    #[test]
    fn no_move_rejects_partial_pair_overlap() {
        let e = Elastic::new(&Layout::plan(&spec()).unwrap());
        for i in 0..4 { e.alloc_slot(2, i).unwrap(); }
        let (_precarved, _) = e.alloc_kv_no_moves(2, 1).unwrap();
        // New boundary starts at unit 7, inside the allocation [6,8).
        let before = allocator_image(&e);
        assert_eq!(e.alloc_kv_no_moves(1, 1).unwrap_err(), NoMoveError::WouldMoveSlots);
        assert_eq!(allocator_image(&e), before);
    }

    #[test]
    fn no_move_bad_requests_and_alignment_leave_state_unchanged() {
        let e = Elastic::new(&Layout::plan(&spec()).unwrap());
        let before = allocator_image(&e);
        for (n, a, expected) in [(0, 1, NoMoveError::InvalidRequest), (1, 0, NoMoveError::InvalidRequest),
            (u64::MAX, 1, NoMoveError::NoCapacity)] {
            assert_eq!(e.alloc_kv_no_moves(n, a).unwrap_err(), expected);
            assert_eq!(allocator_image(&e), before);
        }
        let (_first, _) = e.alloc_kv_no_moves(1, 1).unwrap();
        let before = allocator_image(&e);
        assert_eq!(e.alloc_kv_no_moves(1, u64::MAX).unwrap_err(), NoMoveError::NoCapacity);
        assert_eq!(allocator_image(&e), before);
    }

}
