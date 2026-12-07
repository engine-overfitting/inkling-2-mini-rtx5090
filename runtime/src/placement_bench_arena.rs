//! Benchmark-only expert allocator checkpoint. KV allocations are owned by Session.
use super::*;

pub(crate) struct SlotLayout(ElasticState, Arc<Mutex<ElasticState>>);

impl SlotLayout {
    pub(crate) fn identity(&self) -> String {
        let s = &self.0;
        format!("{:?}", (s.base, s.end, s.slot_unit, s.kv_unit, &s.slot_used, &s.allocs,
                         s.carved, &s.kv_used[..s.carved as usize]))
    }
}

impl Elastic {
    pub(crate) fn bench_slot_layout(&self) -> SlotLayout {
        SlotLayout(self.st.lock().unwrap().clone(), self.st.clone())
    }

    /// A Session must have restored the exact physical KV leases before any slots are rebound.
    /// Extra units carved during the previous reply may remain free; no live KV is moved or freed.
    pub(crate) fn bench_restore_slots(&self, snapshot: &SlotLayout) -> Result<(), String> {
        if !Arc::ptr_eq(&self.st, &snapshot.1) { return Err("placement benchmark: checkpoint belongs to another engine".into()); }
        let mut s = self.st.lock().unwrap();
        let saved = &snapshot.0;
        if (s.base, s.end, s.slot_unit, s.kv_unit) != (saved.base, saved.end, saved.slot_unit, saved.kv_unit) {
            return Err("placement benchmark: saved arena geometry differs".into());
        }
        let occupied = |state: &ElasticState| state.kv_used.iter().enumerate()
            .filter_map(|(i, used)| (*used).then_some(i)).collect::<Vec<_>>();
        if occupied(&s) != occupied(saved) {
            return Err("placement benchmark: live KV leases differ from the document checkpoint".into());
        }
        s.slot_used.clone_from(&saved.slot_used);
        s.allocs.clone_from(&saved.allocs);
        s.carved = saved.carved;
        s.kv_used.clone_from(&saved.kv_used);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restoration_recovers_slot_owners_only_after_document_kv_is_back() {
        let layout = Layout::plan(&LayoutSpec { arena_bytes: 128*MIB, resident: vec![], fixed: vec![],
            slot_unit: MIB, min_slot_units: 0, kv_unit: MIB, min_kv_units: 0, fixed_align: MIB }).unwrap();
        let e = Elastic::new(&layout);
        let first = e.alloc_slot(2, 7).unwrap();
        let (_document, _) = e.alloc_kv_no_moves(2, 1).unwrap();
        let saved = e.bench_slot_layout();
        e.free_slot(first);
        let shifted = e.alloc_slot(1, 19).unwrap();
        let (later, _) = e.alloc_kv_no_moves(2, 1).unwrap();
        assert!(e.bench_restore_slots(&saved).is_err());
        assert_eq!(e.resident(), vec![(shifted, 19)]);
        drop(later);
        e.bench_restore_slots(&saved).unwrap();
        assert_eq!(e.resident(), vec![(first, 7)]);
        assert_eq!(saved.identity(), e.bench_slot_layout().identity());
        assert!(Elastic::new(&layout).bench_restore_slots(&saved).is_err());
    }
}
