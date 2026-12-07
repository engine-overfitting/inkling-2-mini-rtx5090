//! Use the complete native image and physical lease paths without GPU hardware.
use super::*;
use crate::session_image::joint_sidecar;
use std::os::unix::fs::{FileExt, MetadataExt};

fn mount(m: &mut KvManager<FailMem>, raw: &Path, store: &Path) -> Result<ImageReceipt, String> {
    let mut image = session_image::validate(raw, &id(), &m.cfg)?;
    image.open_joint_sidecar(store, 2);
    let mut owner = m.image_import_begin(image.state().clone())?;
    while owner.allocated() < owner.desc.extents.len() {
        let i = owner.allocated();
        let p = image.joint_payload(i);
        let mv = m.image_allocate_next_with_joint(&mut owner, p.as_ref(), &mut NoEviction)?;
        assert!(mv.evicted.is_empty() && mv.relocated.is_empty());
        if let Some(p) = p {
            image.upload_joint(m, &owner, p)?;
        }
    }
    m.image_zero_unwritten(&owner)?;
    let mut b = vec![0; 2 * MIB as usize];
    for i in 0..owner.desc.records() {
        image.load_import_record(m, &owner, i, &mut b)?;
    }
    m.image_publish(&mut owner)?;
    m.joint_skip_imported_raw(2);
    Ok(image.receipt())
}

#[test]
fn precomputed_sidecar_direct_leases_reexport_and_seed_reuse() {
    let dir = Temp::new();
    let (raw, store) = (dir.0.join("raw"), dir.0.join("store"));
    let mut m = fixture();
    let state = m.image_descriptor().unwrap();
    let original = m.joint_raw_extent(0).unwrap();
    let tokens: Vec<_> = (0..=m.n as u32).map(|p| p % 8192).collect();
    let saved = save(&mut m, &raw, &tokens, false, &mut false).unwrap();
    let b = joint_sidecar::build(&raw, &store, None).unwrap();
    assert_eq!((b.packed, b.eligible, b.encoded, b.fallback), (1, 1, 1, 0));
    assert_eq!(b.image_sha256, saved.manifest_sha256);
    let meta = fs::read_to_string(store.join(format!("{}.jf2c-v1", b.image_sha256))).unwrap();
    let row: Vec<_> = meta
        .lines()
        .nth(1)
        .unwrap()
        .split_ascii_whitespace()
        .collect();
    let seed = dir.0.join("seed");
    fs::create_dir(&seed).unwrap();
    let blob = store.join("blobs").join(format!("{}.f2c", row[3]));
    let seed_path = seed.join(format!("{}.f2c", row[2]));
    fs::hard_link(&blob, &seed_path).unwrap();
    let rebuilt = dir.0.join("rebuilt");
    let b2 = joint_sidecar::build(&raw, &rebuilt, Some(&seed)).unwrap();
    assert_eq!(
        (b2.hardlinks, b2.encoded, b2.unique_written_bytes),
        (1, 0, 0)
    );
    assert_eq!(b2.metadata_sha256, b.metadata_sha256);
    assert_eq!(
        fs::metadata(&blob).unwrap().ino(),
        fs::metadata(rebuilt.join("blobs").join(blob.file_name().unwrap()))
            .unwrap()
            .ino()
    );
    assert_eq!(
        joint_sidecar::build(&raw, &rebuilt, None)
            .unwrap()
            .existing_blobs,
        1
    );
    m.reset().unwrap();
    let receipt = mount(&mut m, &raw, &rebuilt).unwrap();
    assert_eq!(receipt.joint_sidecar_extents, 1);
    assert_eq!(receipt.joint_sidecar_misses, 0);
    assert_eq!(receipt.joint_sidecar_encoded_bytes, b.used_bytes);
    assert_eq!(receipt.joint_sidecar_allocated_bytes, b.allocated_bytes);
    assert_eq!(receipt.joint_sidecar_raw_equivalent_bytes, 64 * MIB);
    assert!(b.allocated_bytes <= 62 * MIB && b.allocated_bytes % (2 * MIB) == 0);
    assert_eq!(
        receipt.payload_bytes_read,
        receipt.state_bytes - 64 * MIB + b.used_bytes
    );
    assert_eq!(
        receipt.host_source_bytes_verified,
        receipt.payload_bytes_read
    );
    assert_eq!(m.kinds[0].log[0].ext.units.bytes, b.allocated_bytes);
    assert_eq!(m.kinds[0].log[0].ext.dtype, ExtentFormat::JointFp8);
    assert!(m.kinds[0].log[1..]
        .iter()
        .all(|h| h.ext.dtype == ExtentFormat::Fp8));
    assert_eq!(
        m.elastic.stats().kv_used,
        3 * 32 + b.allocated_bytes / (2 * MIB)
    );
    assert_eq!(m.image_descriptor().unwrap(), state);
    assert!(m.joint_raw_extent(0).unwrap() == original);
    let output = dir.0.join("roundtripped");
    let restored = save(&mut m, &output, &tokens, true, &mut false).unwrap();
    assert_eq!(restored.manifest_sha256, saved.manifest_sha256);
    assert_identical_files(&raw, &output);

    // Truncate and restore advance the lineage epoch and may discard older ring
    // rollback tags. Compare both histories with exactly the same operations.
    fn mutate_then_restore(m: &mut KvManager<FailMem>) {
        let id = m.kinds[0].log[0].ext.id;
        let epoch = m.epoch;
        let snapshot = m.snapshot(Placement::Host).unwrap();
        let fork = m.fork(&snapshot);
        assert!(matches!(
            m.truncate(m.n - 65),
            Err(KvError::NeedsReplay { .. })
        ));
        m.truncate(m.n - 1).unwrap();
        m.begin_append(1, &mut NoEviction).unwrap();
        m.commit(&|_, _, _, _| unreachable!()).unwrap();
        m.restore(&fork).unwrap();
        assert_eq!(m.epoch, epoch + 2);
        assert_eq!(m.kinds[0].log[0].ext.id, id);
    }
    mutate_then_restore(&mut m);
    let after_joint = dir.0.join("post-fork-joint");
    let joint_post = save(&mut m, &after_joint, &tokens, true, &mut false).unwrap();
    m.reset().unwrap();
    import(&mut m, &raw, &tokens);
    mutate_then_restore(&mut m);
    let after_raw = dir.0.join("post-fork-raw");
    let raw_post = save(&mut m, &after_raw, &tokens, false, &mut false).unwrap();
    assert_ne!(raw_post.manifest_sha256, saved.manifest_sha256);
    assert_eq!(raw_post.manifest_sha256, joint_post.manifest_sha256);
    assert_identical_files(&after_raw, &after_joint);
    eprintln!(
        "native direct mount original={} post-fork raw/joint={} encoded={} lease={}",
        saved.manifest_sha256, joint_post.manifest_sha256, b.used_bytes, b.allocated_bytes
    );
}

#[test]
fn stale_corrupt_sidecars_fall_back_and_changed_original_fails_private_import() {
    let dir = Temp::new();
    let (raw, store) = (dir.0.join("raw"), dir.0.join("store"));
    let mut m = fixture();
    let desc = m.image_descriptor().unwrap();
    let tokens = vec![123; m.n as usize];
    let saved = save(&mut m, &raw, &tokens, false, &mut false).unwrap();
    let b = joint_sidecar::build(&raw, &store, None).unwrap();
    m.reset().unwrap();
    let path = store.join(format!("{}.jf2c-v1", b.image_sha256));
    let initial = fs::read_to_string(&path).unwrap();
    let row: Vec<_> = initial
        .lines()
        .nth(1)
        .unwrap()
        .split_ascii_whitespace()
        .collect();
    let blob = store.join("blobs").join(format!("{}.f2c", row[3]));
    let mut check = session_image::validate(&raw, &id(), &m.cfg).unwrap();
    assert!(check.open_joint_sidecar(&store, 3));
    assert!(check.joint_payload(0).is_none()); // Required raw near horizon expanded.
    assert!(!check.open_joint_sidecar(&dir.0.join("missing"), 2));
    let body = initial.split_once("SHA256 ").unwrap().0;
    for invalid in [
        body.replacen("JF2C1", "JF2C2", 1),
        body.replacen(row[2], &"ff".repeat(32), 1),
        body.replacen(&b.image_sha256, &"00".repeat(32), 1),
        format!("{body}{}\n", initial.lines().nth(1).unwrap()),
    ] {
        let to_hash = dir.0.join("candidate-metadata");
        fs::write(&to_hash, invalid.as_bytes()).unwrap();
        let digest = session_image::hash_file(&to_hash).unwrap();
        let hex = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        fs::write(&path, format!("{invalid}SHA256 {hex}\n")).unwrap();
        assert!(!check.open_joint_sidecar(&store, 2));
    }
    fs::write(&path, format!("{initial}x")).unwrap();
    assert!(!check.open_joint_sidecar(&store, 2));
    fs::write(&path, &initial).unwrap();
    let hidden = dir.0.join("removed-blob");
    fs::rename(&blob, &hidden).unwrap();
    assert!(check.open_joint_sidecar(&store, 2));
    assert!(check.joint_payload(0).is_none());
    fs::rename(&hidden, &blob).unwrap();
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&blob)
        .unwrap();
    let mut old = [0u8];
    file.read_exact_at(&mut old, 256 + 333).unwrap();
    file.write_all_at(&[old[0] ^ 1], 256 + 333).unwrap();
    assert!(check.joint_payload(0).is_none()); // Structurally valid but a different SHA.
    let receipt = mount(&mut m, &raw, &store).unwrap();
    assert_eq!(
        (receipt.joint_sidecar_extents, receipt.joint_sidecar_misses),
        (0, 1)
    );
    assert_eq!(receipt.payload_bytes_read, saved.state_bytes);
    assert_eq!(m.joint_fallback, BTreeSet::from([m.kinds[0].log[0].ext.id]));
    // task joint-kv-default: settle's compaction may relocate the extent under a new id; the marking follows it
    // (this fixture has no room to move it, so the relocation itself is covered by the chat_server mount check).
    m.compact_extents().unwrap();
    assert_eq!(m.joint_fallback, BTreeSet::from([m.kinds[0].log[0].ext.id]));
    let skipped = m.joint_compact(2).unwrap();
    assert_eq!((skipped.encoded_extents, skipped.host_scratch_peak), (0, 0));
    let original_id = m.kinds[0].log[0].ext.id;
    for _ in 0..64 {
        m.begin_append(64, &mut NoEviction).unwrap();
        m.commit(&|_, _, _, _| unreachable!()).unwrap();
    }
    assert_eq!(m.joint_compact(2).unwrap().packed_extents, 1);
    assert_eq!(m.kinds[0].log[0].ext.id, original_id);
    assert_eq!(m.kinds[0].log[1].ext.dtype, ExtentFormat::JointFp8);
    m.reset().unwrap();
    file.write_all_at(&old, 256 + 333).unwrap();
    assert!(check.joint_payload(0).is_some());
    let source = raw.join(desc.record_name(0));
    let input = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&source)
        .unwrap();
    let mtime = input.metadata().unwrap().modified().unwrap();
    let mut v = [0];
    input.read_exact_at(&mut v, 1984).unwrap();
    input.write_all_at(&[v[0] ^ 2], 1984).unwrap();
    input
        .set_times(fs::FileTimes::new().set_modified(mtime))
        .unwrap();
    let mut stale = session_image::validate(&raw, &id(), &m.cfg).unwrap();
    assert!(stale.open_joint_sidecar(&store, 2));
    assert!(stale.joint_payload(0).is_none());
    assert!(mount(&mut m, &raw, &store)
        .unwrap_err()
        .contains("checksum"));
    assert_eq!(m.n, 0);
    assert!(m.kinds[0].log.is_empty());
    assert_eq!(m.elastic.stats().kv_used, 0);
    fs::rename(&source, dir.0.join("missing-original")).unwrap();
    assert!(session_image::validate(&raw, &id(), &m.cfg).is_err());
}
