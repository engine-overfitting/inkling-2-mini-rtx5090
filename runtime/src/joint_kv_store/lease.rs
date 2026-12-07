//! Lease reservation for an idle, upper-address move/shrink inside the existing
//! KV carve. New-only units are reserved now; intersecting units stay with the
//! old lease until publication. No expert unit can move during this operation.
use super::{ElasticState, KvUnits};
use std::ops::Range;
use std::sync::{Arc, Mutex};

pub(crate) struct JointReservation {
    pool: Arc<Mutex<ElasticState>>,
    old: Range<u64>,
    dest: Range<u64>,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    committed: bool,
}

impl KvUnits {
    /// Read-only probe for relocating this complete lease to a disjoint earlier
    /// run in the KV carve, before the serving loop invalidates CUDA graphs.
    pub(crate) fn joint_disjoint_hole(&self) -> bool {
        let s = self.pool.lock().unwrap();
        let mut free = 0;
        for &used in &s.kv_used[..self.first as usize] {
            free = if used { 0 } else { free + 1 };
            if free == self.units {
                return true;
            }
        }
        false
    }

    pub(crate) fn reserve_joint_move(
        &self,
        units: u64,
    ) -> Result<Option<JointReservation>, String> {
        if units == 0 {
            return Err("invalid joint lease size".into());
        }
        let mut s = self.pool.lock().unwrap();
        let old = self.first..self.first + self.units;
        if old.end > s.carved
            || !s.kv_used[old.start as usize..old.end as usize]
                .iter()
                .all(|v| *v)
        {
            return Err("KV move source is unowned".into());
        }
        // Find the first free run, allowing this lease's own bytes. Scan once.
        let mut free = 0;
        let mut first = None;
        let end = if units <= self.units {
            old.end
        } else {
            s.carved
        };
        for k in 0..end {
            if old.contains(&k) || !s.kv_used[k as usize] {
                free += 1;
                if free == units {
                    first = Some(k + 1 - units);
                    break;
                }
            } else {
                free = 0;
            }
        }
        let Some(first) = first else {
            return Ok(None);
        };
        let dest = first..first + units;
        if dest == old {
            return Ok(None);
        }
        for k in dest.clone() {
            s.kv_used[k as usize] = true;
        }
        Ok(Some(JointReservation {
            pool: self.pool.clone(),
            old,
            offset: s.end - dest.end * s.kv_unit,
            bytes: units * s.kv_unit,
            dest,
            committed: false,
        }))
    }
}

impl JointReservation {
    pub(crate) fn overlaps_source(&self) -> bool {
        self.old.start < self.dest.end && self.dest.start < self.old.end
    }
    /// No allocation, device work or callbacks once the table has published.
    pub(crate) fn commit(mut self, lease: &mut KvUnits) {
        assert!(Arc::ptr_eq(&self.pool, &lease.pool));
        assert_eq!(self.old, lease.first..lease.first + lease.units);
        let mut s = self.pool.lock().unwrap();
        for k in self.old.clone() {
            if !self.dest.contains(&k) {
                s.kv_used[k as usize] = false;
            }
        }
        lease.first = self.dest.start;
        lease.units = self.dest.end - self.dest.start;
        lease.bytes = self.bytes;
        lease.offset = self.offset;
        self.committed = true;
    }
}

impl Drop for JointReservation {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut s = self.pool.lock().unwrap();
        for k in self.dest.clone() {
            if !self.old.contains(&k) {
                s.kv_used[k as usize] = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Elastic, Layout, LayoutSpec, MIB};

    /// Exercise the complete 966k and near-full allocation sequences including
    /// all three raw near extents and the common, unavailable 128 MiB floor.
    /// This is an allocator test; no model, payload copy or GPU is involved.
    #[test]
    fn full_native_extent_populations_return_a_contiguous_expert_frontier() {
        for (total, packed) in [(236, 233), (256, 253)] {
            let layout = Layout::plan(&LayoutSpec {
                arena_bytes: (total + 2) * 64 * MIB + 1024 * MIB,
                resident: Vec::new(),
                fixed: Vec::new(),
                slot_unit: 4_478_976,
                min_slot_units: 0,
                kv_unit: 2 * MIB,
                min_kv_units: 0,
                fixed_align: 4096,
            })
            .unwrap();
            let pool = Elastic::new(&layout);
            let (floor, _) = pool.alloc_kv_no_moves(64, 1).unwrap();
            let mut leases: Vec<_> = (0..total)
                .map(|_| pool.alloc_kv_no_moves(32, 1).unwrap().0)
                .collect();
            let mut owner = 0;
            while pool.alloc_slot(1, owner).is_some() {
                owner += 1;
            }
            let before = pool.stats();
            for (i, lease) in leases.iter_mut().enumerate() {
                let units = if i < packed { 29 } else { 32 };
                if let Some(m) = lease.reserve_joint_move(units).unwrap() {
                    m.commit(lease);
                }
            }
            let released = pool.release_free_kv() * 2 * MIB;
            assert_eq!(released, packed as u64 * 6 * MIB);
            let after = pool.stats();
            assert_eq!(after.boundary - before.boundary, released);
            assert_eq!(after.kv_carved, after.kv_used);
            assert_eq!(floor.bytes, 128 * MIB);
            let capacity = after.units_capacity - before.units_capacity;
            // Force both legal residency classes; consume any final odd unit.
            let (mut nv, mut mx) = (0u64, 0u64);
            loop {
                let want = if nv == mx { 2 } else { 1 };
                if pool.alloc_slot(want, owner).is_some() {
                    if want == 2 {
                        mx += 1;
                    } else {
                        nv += 1;
                    }
                } else if want == 2 && pool.alloc_slot(1, owner).is_some() {
                    nv += 1;
                } else {
                    break;
                }
                owner += 1;
            }
            assert!(nv > 0 && mx > 0);
            assert_eq!(nv + 2 * mx, capacity);
            eprintln!("raw_extents={} encoded={} freed_mib={} new_slot_units={} allocated_nv={} allocated_mx={} held_floor_mib=128",
                total-packed as u64, packed, released/MIB, capacity, nv, mx);
        }
    }
}
