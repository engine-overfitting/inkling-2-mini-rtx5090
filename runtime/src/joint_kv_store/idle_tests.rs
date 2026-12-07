use super::super::idle::{IdleProgress, IdleStore};
use super::*;
use crate::session_image::immutable;
use std::path::PathBuf;
use std::time::{Duration, Instant};
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let root = PathBuf::from(std::env::var_os("WS").unwrap()).join(".cache/tmp");
        let p = root.join(format!("idle-kv-test-{}-{}", std::process::id(), next_id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn capture(s: &mut IdleStore, m: &mut KvManager<FailMem>) {
    let generation = s.interrupt_handle().generation();
    for _ in 0..31 {
        assert_eq!(
            s.capture_next(m, 2, generation).unwrap(),
            IdleProgress::Partial
        );
    }
    assert_eq!(
        s.capture_next(m, 2, generation).unwrap(),
        IdleProgress::Submitted
    );
}
fn until(
    s: &mut IdleStore,
    m: &mut KvManager<FailMem>,
    f: impl Fn(&super::super::idle::IdleStats) -> bool,
) {
    let start = Instant::now();
    while !f(&s.poll(m).unwrap()) {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(1));
    }
}
#[test]
fn capture_input_cancels_without_stale_publish_and_resumes() {
    let d = Dir::new();
    let mut s = IdleStore::new(d.0.clone()).unwrap();
    let mut m = manager(4);
    let wake = s.interrupt_handle();
    assert_eq!(
        s.capture_next(&mut m, 2, wake.generation()).unwrap(),
        IdleProgress::Partial
    );
    assert_eq!(m.kinds[0].log[0].ext.holders(), 2);
    wake.interrupt();
    assert_eq!(
        s.capture_next(&mut m, 2, 0).unwrap(),
        IdleProgress::Interrupted
    );
    assert_eq!(m.kinds[0].log[0].ext.holders(), 1);
    capture(&mut s, &mut m);
    wake.interrupt();
    until(&mut s, &mut m, |r| r.aborted == 2);
    assert!(s.descriptor(&m, 0).is_none());
    assert_eq!(m.kinds[0].log[0].ext.holders(), 1);
    capture(&mut s, &mut m);
    let orig = m.snapshot(Placement::Host).unwrap();
    m.reset().unwrap();
    until(&mut s, &mut m, |r| r.stale == 1);
    assert!(s.descriptor(&m, 0).is_none());
    m.restore(&orig).unwrap();
    drop(orig);
    capture(&mut s, &mut m);
    until(&mut s, &mut m, |r| r.completed == 2);
    assert_eq!(m.kinds[0].log[0].ext.dtype, ExtentFormat::Fp8);
    assert_eq!(
        *m.kinds[0].log[0].ext.state.lock().unwrap(),
        ExtentState::Durable
    );
    assert_eq!(m.kinds[0].log[0].ext.holders(), 1);
    let n = s.interrupt_handle().generation();
    assert_eq!(s.capture_next(&mut m, 2, n).unwrap(), IdleProgress::NoWork);
    let b = s.descriptor(&m, 0).unwrap();
    assert!(immutable::read(s.root(), b, true)
        .unwrap()
        .iter()
        .all(|&v| v == 0x38));
    let snap = m.snapshot(Placement::Host).unwrap();
    let need = m.elastic.stats().units_capacity + 1;
    assert!(!s.may_swap(&m, 2));
    let blocked = s.swap_oldest(&mut m, 2, &[], need, 1).unwrap();
    assert_eq!((blocked.packed, blocked.shared_skipped), (0, 1));
    drop(snap);
    assert!(s.may_swap(&m, 2));
    let quiet = s.swap_oldest(&mut m, 2, &[], 0, 1).unwrap();
    assert!(!quiet.pressure_before);
    assert_eq!(quiet.packed, 0);
    let st = s.poll(&mut m).unwrap();
    eprintln!("idle capture interruption/result {st:?}");
}
#[test]
fn cached_swap_recovers_partial_upload_and_table_then_repays_boundary() {
    let d = Dir::new();
    let mut s = IdleStore::new(d.0.clone()).unwrap();
    let mut m = manager(15);
    let raw = vec![0x38; codec::RAW_BYTES];
    let blob = immutable::persist(s.root(), &raw, &|| false).unwrap();
    assert!(blob.packed);
    for i in 0..12 {
        let ext = &m.kinds[0].log[i].ext;
        let off = ext.units.offset as usize;
        m.mem.mem.dev[off..off + codec::RAW_BYTES].fill(0x38);
        s.adopt_imported(&m, i, blob.clone()).unwrap();
    }
    let need = m.elastic.stats().units_capacity + 1;
    for delta in [1, 2] {
        let before = m.elastic.stats();
        let original_id = m.kinds[0].log[0].ext.id;
        let table = device_table(&mut m);
        m.mem.fail.insert(m.mem.writes + delta);
        assert!(s
            .swap_oldest(&mut m, 2, &[], need, 1)
            .unwrap_err()
            .contains("injected"));
        assert!(m.joint_pending.is_some());
        m.joint_recover_after_drain().unwrap();
        assert_eq!(m.kinds[0].log[0].ext.id, original_id);
        assert_eq!(device_table(&mut m), table);
        assert_eq!(m.elastic.stats().kv_used, before.kv_used);
        assert!(m.joint_raw_extent(0).unwrap() == raw);
    }
    let a = s.swap_oldest(&mut m, 2, &[], need, 1).unwrap();
    assert_eq!(
        (
            a.packed,
            a.relocated,
            a.saved_lease_bytes,
            a.released_boundary_bytes
        ),
        (1, 0, 6 * MIB, 0)
    );
    assert_eq!(a.uploaded_bytes, 58 * MIB);
    assert!(a.pressure_after);
    assert!(s.descriptor(&m, 0).unwrap().packed);
    let b = s.swap_oldest(&mut m, 2, &[], need, 10).unwrap();
    assert_eq!(b.packed, 10);
    assert_eq!(b.released_boundary_bytes, 0);
    let c = s.swap_oldest(&mut m, 2, &[], need, 1).unwrap();
    assert_eq!((c.packed, c.relocated), (0, 1));
    assert_eq!(c.device_copy_bytes, 64 * MIB);
    assert_eq!(c.released_boundary_bytes, 64 * MIB);
    assert!(c.gained_slot_units > 0);
    assert!(!c.pressure_after);
    assert!(m.joint_raw_extent(0).unwrap() == raw);
    for h in &m.kinds[0].log[11..] {
        assert_eq!(h.ext.dtype, ExtentFormat::Fp8);
    }
    eprintln!("oldest-first one={a:?} next-ten={b:?} boundary={c:?}");
}

#[test]
fn at_rest_corruption_after_attestation_rejects_and_whole_raw_fallback_recovers() {
    use std::os::unix::fs::FileExt;
    let d = Dir::new();
    let mut m = manager(4);
    let mut s = IdleStore::new(d.0.clone()).unwrap();
    let mut raw = m.joint_raw_extent(0).unwrap();
    let b = immutable::persist(s.root(), &raw, &|| false).unwrap();
    let name = b
        .stored
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
        + ".f2c";
    let path = s.root().join("blobs").join(name);
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let time = file.metadata().unwrap().modified().unwrap();
    let mut one = [0];
    file.read_exact_at(&mut one, 8192).unwrap();
    file.write_all_at(&[one[0] ^ 1], 8192).unwrap();
    file.set_times(std::fs::FileTimes::new().set_modified(time))
        .unwrap();
    s.adopt_imported(&m, 0, b.clone()).unwrap();
    let need = m.elastic.stats().units_capacity + 1;
    let r = s.swap_oldest(&mut m, 2, &[], need, 1).unwrap();
    assert_eq!((r.packed, r.store_misses), (0, 1));
    assert!(s.descriptor(&m, 0).is_none());
    assert_eq!(immutable::persist(s.root(), &raw, &|| false).unwrap(), b);
    assert!(immutable::read(s.root(), &b, true).unwrap() == raw);
    for r in 0..64 {
        raw[r * 1024..r * 1024 + 128].fill(0x78);
    }
    let whole = immutable::persist(s.root(), &raw, &|| false).unwrap();
    assert!(!whole.packed);
    assert_eq!(whole.raw, whole.stored);
    assert_eq!(whole.used, 64 * MIB);
    assert!(immutable::read(s.root(), &whole, false).unwrap() == raw);
}

#[test]
fn packed_state_imported_from_another_store_is_checkpointed_without_reencoding() {
    let d = Dir::new();
    let mut s = IdleStore::new(d.0.clone()).unwrap();
    let mut m = manager(4);
    m.joint_compact(2).unwrap();
    let root_id = m.kinds[0].log[0].ext.id;
    let generation = s.interrupt_handle().generation();
    for _ in 0..28 {
        assert_eq!(
            s.capture_next(&mut m, 2, generation).unwrap(),
            IdleProgress::Partial
        );
    }
    assert_eq!(
        s.capture_next(&mut m, 2, generation).unwrap(),
        IdleProgress::Submitted
    );
    until(&mut s, &mut m, |r| r.completed == 1);
    assert_eq!(m.kinds[0].log[0].ext.id, root_id);
    let b = s.descriptor(&m, 0).unwrap();
    assert!(b.packed);
    assert!(immutable::read(s.root(), b, true)
        .unwrap()
        .iter()
        .all(|&v| v == 0x38));
    assert_eq!(s.poll(&mut m).unwrap().captured_bytes, 58 * MIB);
}
