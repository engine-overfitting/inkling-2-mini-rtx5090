use super::*;
use crate::arena::{Layout, LayoutSpec, NoEviction, MIB};
use crate::mem::CpuMem;
use std::collections::BTreeSet;

struct FailMem {
    mem: CpuMem,
    writes: usize,
    fail: BTreeSet<usize>,
    fail_read: Option<Loc>,
}
impl Mem for FailMem {
    fn dev_base(&self) -> u64 {
        0
    }
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        self.mem.copy(ops)
    }
    fn read(&mut self, l: Loc, b: &mut [u8]) -> Result<(), String> {
        if self.fail_read == Some(l) {
            return Err("injected joint image read".into());
        }
        self.mem.read(l, b)
    }
    fn zero(&mut self, l: Loc, n: u64) -> Result<(), String> {
        self.mem.zero(l, n)
    }
    fn write(&mut self, l: Loc, b: &[u8]) -> Result<(), String> {
        self.writes += 1;
        if self.fail.remove(&self.writes) {
            self.mem.write(l, &b[..b.len().div_ceil(2)])?;
            return Err("injected partial joint write".into());
        }
        self.mem.write(l, b)
    }
}

fn manager(count: usize) -> KvManager<FailMem> {
    // Exact real extent dimensions. A small tagged control ring exercises
    // ordinary truncate/COW without allocating the unrelated model SWA rings.
    let e = codec::ROWS as u64;
    let n = (count - 1) as u64 * e + 70;
    let cfg = KvConfig {
        e,
        capacity: n + 2 * e,
        t_max: 64,
        kinds: vec![KindSpec {
            name: "target".into(),
            global: Some(GlobalSpec {
                streams: 8,
                row_elems: 1024,
                dtype_new: Dtype::Fp8,
            }),
            rings: ["swa", "conv", "head"]
                .map(|name| RingSpec {
                    name: name.into(),
                    keep: 2,
                    extra: 64,
                    row_bytes: vec![1],
                    tile: 1,
                })
                .to_vec(),
        }],
    };
    let layout = Layout::plan(&LayoutSpec {
        arena_bytes: (count as u64 + 2) * codec::RAW_BYTES as u64 + 2 * MIB,
        resident: Vec::new(),
        fixed: cfg.fixed_regions(),
        slot_unit: 4_478_976,
        min_slot_units: 0,
        kv_unit: 2 * MIB,
        min_kv_units: 0,
        fixed_align: 4096,
    })
    .unwrap();
    let mem = FailMem {
        mem: CpuMem::new(layout.arena_bytes as usize, 4096),
        writes: 0,
        fail: BTreeSet::new(),
        fail_read: None,
    };
    let offsets: Vec<_> = layout.regions.iter().skip(1).map(|r| r.offset).collect();
    let mut m = KvManager::new(
        cfg,
        mem,
        Elastic::new(&layout),
        &offsets,
        HostPool::new(0, 4096),
    )
    .unwrap();
    for i in 0..count {
        let (ext, _) = m.open_extent(0, Dtype::Fp8, None, &mut NoEviction).unwrap();
        let rows = (n - i as u64 * e).min(e);
        *ext.state.lock().unwrap() = if rows == e {
            ExtentState::Full
        } else {
            ExtentState::Open
        };
        let off = ext.units.offset as usize;
        m.mem.mem.dev[off..off + codec::RAW_BYTES].fill(0x38 + i as u8);
        m.kinds[0].log.push(Held::new(ext, m.holder, rows));
    }
    m.n = n;
    for ring in &mut m.kinds[0].rings {
        for p in n - ring.cap()..n {
            let slot = (p % ring.cap()) as usize;
            ring.tags[slot] = Tag {
                pos: p as i64,
                epoch: m.epoch,
            };
        }
    }
    m.write_table(0).unwrap();
    m
}

fn device_table(m: &mut KvManager<FailMem>) -> Vec<u8> {
    let mut bytes = vec![0; m.cfg.table_bytes(0) as usize];
    m.mem.read(m.table_loc(0), &mut bytes).unwrap();
    bytes
}

#[test]
fn mixed_fallback_and_raw_tail_repay_real_slot_capacity() {
    let mut m = manager(5);
    let before = m.elastic.stats();
    // Saturate every available native expert unit. Reclamation has to grow
    // actual capacity before another owner can acquire a physical slot.
    let mut expert = 1;
    while m.elastic.alloc_slot(1, expert).is_some() {
        expert += 1;
    }
    // The second eligible extent has one concentrated outlier stage in plane 0.
    let bad = m.kinds[0].log[1].ext.units.offset as usize;
    for row in 0..64 {
        m.mem.mem.dev[bad + row * 1024..bad + row * 1024 + 128].fill(0x78);
    }
    let r = m.joint_compact(2).unwrap();
    assert_eq!(
        (r.raw_extents, r.packed_extents, r.fallback_extents),
        (4, 1, 1)
    );
    assert_eq!(r.released_bytes, 6 * MIB);
    assert_eq!(r.released_bytes, r.boundary_after - r.boundary_before);
    assert_eq!(r.released_bytes, r.logical_raw_bytes - r.allocated_bytes);
    assert_eq!(
        r.slot_capacity_after - r.slot_capacity_before,
        m.elastic.stats().units_capacity - before.units_capacity
    );
    assert!(r.host_scratch_peak <= 126 * MIB);
    let mut gained = 0;
    while m.elastic.alloc_slot(1, expert).is_some() {
        expert += 1;
        gained += 1;
    }
    assert!(gained > 0);
    assert_eq!(gained, r.slot_capacity_after - r.slot_capacity_before);
    let t = device_table(&mut m);
    let d = 16 + 16 * m.kinds[0].rings.len();
    for (i, h) in m.kinds[0].log.iter().enumerate() {
        assert_eq!(
            u64::from_le_bytes(t[d + 8 * i..d + 8 * i + 8].try_into().unwrap()),
            h.ext.units.offset
        );
        assert_eq!(
            t[d + 8 * m.cfg.max_extents() as usize + i],
            if i == 0 { 0x4a } else { 0 }
        );
        assert_eq!(h.ext.units.bytes, if i == 0 { 58 * MIB } else { 64 * MIB });
    }
    assert!(m.joint_raw_extent(0).unwrap().iter().all(|&b| b == 0x38));
    let raw = m.joint_raw_extent(1).unwrap();
    assert_eq!((raw[0], raw[128], raw[1024]), (0x78, 0x39, 0x78));
    drop(raw);
    let again = m.joint_compact(2).unwrap();
    assert_eq!(
        (
            again.encoded_extents,
            again.released_units,
            again.host_scratch_peak
        ),
        (0, 0, 0)
    );
    // The raw near tail still supports ordinary in-place rollback and append.
    m.truncate(m.n - 1).unwrap();
    m.begin_append(1, &mut NoEviction).unwrap();
    m.commit(&|_, _, _, _| unreachable!()).unwrap();
}

#[test]
fn pin_shared_views_and_private_thaw_preserve_original_bytes() {
    let mut m = manager(4);
    let snap = m.snapshot(Placement::Host).unwrap();
    let held = m.joint_compact(2).unwrap();
    assert_eq!(
        (
            held.shared_skipped,
            held.encoded_extents,
            held.released_units
        ),
        (4, 0, 0)
    );
    drop(snap);
    m.joint_compact(2).unwrap();
    let snap = m.snapshot(Placement::Host).unwrap();
    let ext = &snap.logs[0][0].ext;
    let packed_id = ext.id;
    let packed_loc = ext.units.offset;
    let original_used = m.elastic.stats().kv_used;
    m.joint_thaw(0).unwrap();
    assert_eq!(m.kinds[0].log[0].ext.supersedes, Some(packed_id));
    assert_eq!(m.kinds[0].log[0].ext.dtype, ExtentFormat::Fp8);
    assert_eq!(ext.units.offset, packed_loc);
    assert_eq!(
        m.elastic.stats().kv_used - original_used,
        32,
        "old shared lease must remain live"
    );
    assert!(m.joint_raw_extent(0).unwrap().iter().all(|&b| b == 0x38));
    m.restore(&snap).unwrap();
    assert_eq!(m.kinds[0].log[0].ext.id, packed_id);
    assert_eq!(m.elastic.stats().kv_used, original_used);
    assert!(m.joint_raw_extent(0).unwrap().iter().all(|&b| b == 0x38));
}

#[test]
fn partial_write_and_failed_recovery_keep_lease_and_block_execution() {
    let mut m = manager(4);
    let table = device_table(&mut m);
    let before = m.elastic.stats();
    let off = m.kinds[0].log[0].ext.units.offset as usize;
    // Upload succeeds; publication fails mid-table; the first restoration fails
    // mid-source and must not free the reservation or unblock session mutation.
    m.mem.fail.extend([m.mem.writes + 2, m.mem.writes + 3]);
    assert!(m.joint_compact(2).unwrap_err().contains("injected"));
    assert!(m.far_seal_pending());
    assert!(m.begin_append(1, &mut NoEviction).is_err());
    assert!(m.reset().is_err());
    assert!(m.joint_recover_after_drain().is_err());
    assert!(m.far_seal_pending());
    m.joint_recover_after_drain().unwrap();
    assert!(!m.far_seal_pending());
    assert_eq!(device_table(&mut m), table);
    assert_eq!(m.elastic.stats().kv_used, before.kv_used);
    assert_eq!(m.elastic.stats().boundary, before.boundary);
    assert!(m.mem.mem.dev[off..off + codec::RAW_BYTES]
        .iter()
        .all(|&b| b == 0x38));
    assert_eq!(m.joint_compact(2).unwrap().released_bytes, 6 * MIB);
}

#[test]
fn unshared_thaw_can_expand_into_the_old_carve_without_a_second_full_lease() {
    let mut m = manager(4);
    m.joint_compact(2).unwrap();
    let first = m.kinds[0].log[0].ext.units.first;
    m.kinds[0].log.truncate(1);
    m.n = m.cfg.e;
    m.write_table(0).unwrap();
    let before = m.elastic.stats().kv_used;
    m.joint_thaw(0).unwrap();
    let result = &m.kinds[0].log[0].ext;
    assert_eq!(result.units.first, first);
    assert_eq!(result.units.units, 32);
    assert_eq!(m.elastic.stats().kv_used - before, 3);
    assert_eq!(m.elastic.stats().kv_carved, 32);
    assert!(m.joint_raw_extent(0).unwrap().iter().all(|&b| b == 0x38));
}

#[path = "image_tests.rs"]
mod image_tests;

#[path = "idle_tests.rs"]
mod idle_tests;
