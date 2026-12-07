//! The same state must serialize to the original raw image schema regardless
//! of its current resident representation. Exercise the production save/load APIs.
use super::*;
use crate::session_image::{self, Identity, ImageReceipt};
use std::fs;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = PathBuf::from(std::env::var_os("WS").expect("source scripts/env.sh"))
            .join(".cache/artifacts/session-images/cpu-tests")
            .join(format!(
                "joint-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(dir.parent().unwrap()).unwrap();
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn id() -> Identity {
    Identity {
        weights: [7; 32],
        config: [11; 32],
        computation: [13; 32],
        modes: 1,
    }
}

// Distinct plane/row/channel bytes, nonzero raw tail padding, nonzero ring rows.
fn fixture() -> KvManager<FailMem> {
    let mut m = manager(4);
    for (i, h) in m.kinds[0].log.iter().enumerate() {
        for p in 0..16 {
            let first = h.ext.units.offset as usize + p * codec::ROWS * codec::WIDTH;
            for row in 0..codec::ROWS {
                let b = first + row * codec::WIDTH;
                let c = (row * 13 + p * 19) % codec::WIDTH;
                m.mem.mem.dev[b + c] = (row as u8).wrapping_add((p + i * 16) as u8);
            }
        }
    }
    for (i, r) in m.kinds[0].rings.iter().enumerate() {
        for p in m.n - r.cap()..m.n {
            let offset = r.slot_off(0, p) as usize;
            m.mem.mem.dev[offset] = (p as u8).wrapping_add(17 * i as u8);
        }
    }
    m
}

fn save(
    m: &mut KvManager<FailMem>,
    path: &Path,
    tokens: &[u32],
    joint: bool,
    failed: &mut bool,
) -> Result<ImageReceipt, String> {
    let state = m.image_descriptor()?;
    let mut buffer = vec![0; 2 * 1024 * 1024];
    if joint {
        session_image::save_joint(path, id(), tokens, 42, state, m, failed, &mut buffer)
    } else {
        let spans = (0..state.records())
            .map(|i| m.image_export_spans(&state, i))
            .collect::<Result<Vec<_>, _>>()?;
        session_image::save(
            path,
            id(),
            tokens,
            42,
            state,
            &spans,
            &mut m.mem,
            failed,
            &mut buffer,
        )
    }
}

fn assert_identical_files(first: &Path, second: &Path) {
    let list = |p: &Path| {
        fs::read_dir(p)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<BTreeSet<_>>()
    };
    let names = list(first);
    assert_eq!(names, list(second));
    let mut a = vec![0; 1024 * 1024];
    let mut b = vec![0; a.len()];
    for name in names {
        let mut x = BufReader::new(fs::File::open(first.join(&name)).unwrap());
        let mut y = BufReader::new(fs::File::open(second.join(&name)).unwrap());
        let len = x.get_ref().metadata().unwrap().len();
        assert_eq!(len, y.get_ref().metadata().unwrap().len());
        let mut left = len;
        while left > 0 {
            let n = left.min(a.len() as u64) as usize;
            x.read_exact(&mut a[..n]).unwrap();
            y.read_exact(&mut b[..n]).unwrap();
            assert!(a[..n] == b[..n], "canonical bytes differ in {:?}", name);
            left -= n as u64;
        }
    }
}

fn import(m: &mut KvManager<FailMem>, path: &Path, tokens: &[u32]) -> ImageReceipt {
    let mut image = session_image::validate(path, &id(), &m.cfg).unwrap();
    assert_eq!(image.tokens, tokens);
    assert_eq!(image.revision(), 42);
    assert!(image
        .state()
        .extents
        .iter()
        .all(|x| x.dtype == ExtentFormat::Fp8));
    let mut owner = m.image_import_begin(image.state().clone()).unwrap();
    while owner.allocated() < owner.desc.extents.len() {
        let movement = m.image_allocate_next(&mut owner, &mut NoEviction).unwrap();
        assert!(movement.evicted.is_empty() && movement.relocated.is_empty());
    }
    m.image_zero_unwritten(&mut owner).unwrap();
    let mut buffer = vec![0; 2 * 1024 * 1024];
    for i in 0..owner.desc.records() {
        let spans = m.image_import_spans(&owner, i).unwrap();
        image
            .load_record(i, &spans, &mut m.mem, &mut buffer)
            .unwrap();
        image
            .verify_record(i, &spans, &mut m.mem, &mut buffer)
            .unwrap();
    }
    m.image_publish(&mut owner).unwrap();
    image.receipt()
}

#[test]
fn canonical_image_files_and_old_raw_restore_are_interchangeable() {
    let dir = Temp::new();
    let raw = dir.0.join("stock");
    let joint = dir.0.join("joint");
    let mut m = fixture();
    let tokens: Vec<_> = (0..m.n as u32 + 1).map(|p| p % 8192).collect();
    let original_state = m.image_descriptor().unwrap();
    let mut failed = false;
    let stock = save(&mut m, &raw, &tokens, false, &mut failed).unwrap();
    assert!(!failed);
    assert_eq!(m.joint_compact(2).unwrap().packed_extents, 1);
    let compressed = save(&mut m, &joint, &tokens, true, &mut failed).unwrap();
    assert!(!failed);
    assert_eq!(m.image_descriptor().unwrap(), original_state);
    assert_eq!(compressed.manifest_sha256, stock.manifest_sha256);
    assert_eq!(compressed.state_bytes, stock.state_bytes);
    assert_eq!(compressed.token_bytes, stock.token_bytes);
    assert_eq!(compressed.weights_sha256, stock.weights_sha256);
    assert_eq!(compressed.config_sha256, stock.config_sha256);
    assert_eq!(compressed.computation_sha256, stock.computation_sha256);
    assert_eq!(compressed.arithmetic_modes, stock.arithmetic_modes);
    assert_eq!(compressed.pending_token_count, 1);
    assert_identical_files(&raw, &joint);
    // The ordinary reader accepts either origin and verifies every uploaded
    // record against original file digests on host and independently by readback.
    for path in [&raw, &joint] {
        m.reset().unwrap();
        let receipt = import(&mut m, path, &tokens);
        assert_eq!(m.image_descriptor().unwrap(), original_state);
        assert_eq!(receipt.payload_bytes_read, stock.state_bytes);
        assert_eq!(receipt.host_source_bytes_verified, stock.state_bytes);
        assert_eq!(receipt.manifest_sha256, stock.manifest_sha256);
        let last = &m.kinds[0].log.last().unwrap().ext;
        for p in 0..16 {
            let off = last.row_off(p / 2, p % 2, 70) as usize;
            assert!(m.mem.mem.dev[off..off + (codec::ROWS - 70) * codec::WIDTH]
                .iter()
                .all(|&b| b == 0));
        }
        assert_eq!(m.joint_compact(2).unwrap().packed_extents, 1);
    }
    eprintln!("canonical stock and joint image: digest={}, state_bytes={}, token_bytes={}, all 9 files identical",
        stock.manifest_sha256,stock.state_bytes,stock.token_bytes);
}

#[test]
fn image_read_failure_preserves_pinned_fork_tail_and_rollback_horizon() {
    let dir = Temp::new();
    let mut m = fixture();
    let n = m.n;
    let tokens = vec![2; n as usize];
    m.joint_compact(2).unwrap();
    let parent = m.snapshot(Placement::Host).unwrap();
    let fork = m.fork(&parent);
    let pinned = &fork.logs[0][0].ext;
    let pinned_id = pinned.id;
    let off = pinned.units.offset;
    let before = device_table(&mut m);
    let used = m.elastic.stats().kv_used;
    let original_tail = m.kinds[0].log.last().unwrap().ext.id;
    let p = n - 64;
    let old = m.mem.mem.dev[m.global_loc(0, 0, 0, p).off as usize];
    m.mem.fail_read = Some(Loc::dev(off));
    let output = dir.0.join("interrupted");
    let mut failed = false;
    assert!(save(&mut m, &output, &tokens, true, &mut failed)
        .unwrap_err()
        .contains("injected"));
    assert!(failed);
    assert!(!output.join("manifest.bin").exists());
    m.mem.fail_read = None;
    assert_eq!(m.n, n);
    assert_eq!(device_table(&mut m), before);
    assert_eq!(m.elastic.stats().kv_used, used);
    assert_eq!(pinned.dtype, ExtentFormat::JointFp8);
    assert_eq!(pinned.units.offset, off);
    assert!(matches!(
        m.truncate(p - 1),
        Err(KvError::NeedsReplay { .. })
    ));
    m.truncate(p).unwrap();
    m.begin_append(1, &mut NoEviction).unwrap();
    let at = m.global_loc(0, 0, 0, p);
    m.mem.write(at, &[old ^ 255]).unwrap();
    m.commit(&|_, _, _, _| unreachable!()).unwrap();
    assert_ne!(m.kinds[0].log.last().unwrap().ext.id, original_tail);
    assert_eq!(m.mem.mem.dev[at.off as usize], old ^ 255);
    m.restore(&fork).unwrap();
    assert_eq!(m.n, n);
    assert_eq!(m.kinds[0].log[0].ext.id, pinned_id);
    assert_eq!(m.kinds[0].log.last().unwrap().ext.id, original_tail);
    assert_eq!(m.mem.mem.dev[m.global_loc(0, 0, 0, p).off as usize], old);
    assert_eq!(m.elastic.stats().kv_used, used);
}

#[path = "sidecar_tests.rs"]
mod sidecar_tests;
