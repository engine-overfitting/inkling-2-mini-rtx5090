use super::*;
use crate::kv::image::tests::{config, filled};
use crate::mem::{CpuMem, Loc};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp() -> Staging {
    let p = PathBuf::from(std::env::var("WS").unwrap())
        .join(".cache/artifacts/session-images/checkpoint-tests")
        .join(format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&p).unwrap();
    Staging(p)
}
fn identity() -> Identity {
    Identity {
        weights: [1; 32],
        config: [2; 32],
        computation: [3; 32],
        modes: 1,
    }
}

#[test]
fn forks_rewind_pending_tokens_and_failed_publish_are_independent() {
    let store = temp();
    let mut kv = filled(43);
    let mut failed = false;
    let mut buffer = vec![0; 128];
    let original = generation_path(&store.0, "base").unwrap();
    let tokens = vec![7; 44];
    let r = save_live(
        &original,
        identity(),
        &tokens,
        3,
        &mut kv,
        |_, _| None,
        MissingPolicy::WriteRaw,
        &mut failed,
        &mut buffer,
    )
    .unwrap();
    assert!(!failed);
    assert_eq!(r.token_bytes, 176);
    let raw = store.0.join("independent");
    let state = kv.image_descriptor().unwrap();
    let spans = (0..state.records())
        .map(|i| kv.image_export_spans(&state, i).unwrap())
        .collect::<Vec<_>>();
    save_with_buffer(
        &raw,
        identity(),
        &tokens,
        3,
        state.clone(),
        &spans,
        &mut kv.mem,
        &mut failed,
        &mut buffer,
    )
    .unwrap();
    for file in ["manifest.bin".to_string(), "tokens.u32".to_string()]
        .into_iter()
        .chain((0..state.records()).map(|i| state.record_name(i)))
    {
        assert_eq!(
            fs::read(raw.join(&file)).unwrap(),
            fs::read(original.join(file)).unwrap()
        );
    }
    let fork = generation_path(&store.0, "fork").unwrap();
    let snap = kv.snapshot(crate::kv::Placement::Host).unwrap();
    let historical = kv.fork(&snap);
    kv.truncate(40).unwrap();
    let mut writer = crate::kvtest::Driver::new(&crate::kvtest::Synthetic, &kv.cfg);
    writer.hist = vec![7; 40];
    writer
        .append(&mut kv, 1, 11, &mut crate::arena::NoEviction)
        .unwrap();
    let mut other = vec![7; 40];
    other.push(11);
    save_live(
        &fork,
        identity(),
        &other,
        4,
        &mut kv,
        |_, _| None,
        MissingPolicy::WriteRaw,
        &mut failed,
        &mut buffer,
    )
    .unwrap();
    for (path, log, n) in [(&original, &tokens, 43), (&fork, &other, 41)] {
        let mut v = validate(path, &identity(), &config()).unwrap();
        assert_eq!(&v.tokens, log);
        assert_eq!(v.state().n, n);
        let mut mem = CpuMem::new(65536, 0);
        for i in 0..v.state().records() {
            let bytes = v.state().record_bytes(i).unwrap();
            v.load_record(
                i,
                &[Span {
                    bytes,
                    loc: Loc::dev(0),
                }],
                &mut mem,
                &mut buffer,
            )
            .unwrap();
        }
    }
    assert!(save_live(
        &fork,
        identity(),
        &other,
        5,
        &mut kv,
        |_, _| None,
        MissingPolicy::WriteRaw,
        &mut failed,
        &mut buffer
    )
    .is_err());
    kv.restore(&historical).unwrap();
    assert_eq!(kv.n, 43);
    let restored = generation_path(&store.0, "restored-parent").unwrap();
    save_live(
        &restored,
        identity(),
        &tokens,
        3,
        &mut kv,
        |_, _| None,
        MissingPolicy::WriteRaw,
        &mut failed,
        &mut buffer,
    )
    .unwrap();
    // Canonical snapshot restore records a new epoch and may restore only its valid
    // ring window. Repeat the same operation history on an independent manager.
    let mut control = filled(43);
    let control_snap = control.snapshot(crate::kv::Placement::Host).unwrap();
    let control_parent = control.fork(&control_snap);
    control.truncate(40).unwrap();
    let mut control_writer = crate::kvtest::Driver::new(&crate::kvtest::Synthetic, &control.cfg);
    control_writer.hist = vec![7; 40];
    control_writer
        .append(&mut control, 1, 11, &mut crate::arena::NoEviction)
        .unwrap();
    for (name, generation, toks, revision) in [
        ("after-edit", &fork, &other, 4),
        ("after-restore", &restored, &tokens, 3),
    ] {
        if name == "after-restore" {
            control.restore(&control_parent).unwrap();
        }
        let desc = control.image_descriptor().unwrap();
        let records = (0..desc.records())
            .map(|i| control.image_export_spans(&desc, i).unwrap())
            .collect::<Vec<_>>();
        let canonical = store.0.join(name);
        save_with_buffer(
            &canonical,
            identity(),
            toks,
            revision,
            desc.clone(),
            &records,
            &mut control.mem,
            &mut failed,
            &mut buffer,
        )
        .unwrap();
        for file in ["manifest.bin".to_string(), "tokens.u32".to_string()]
            .into_iter()
            .chain((0..desc.records()).map(|i| desc.record_name(i)))
        {
            assert_eq!(
                fs::read(generation.join(&file)).unwrap(),
                fs::read(canonical.join(&file)).unwrap(),
                "{name}/{file}"
            );
        }
    }
    publish_head(&store.0, "main", None, "base").unwrap();
    publish_head(&store.0, "other", None, "fork").unwrap();
    assert_eq!(
        latest_generation(&store.0, "main").unwrap(),
        Some(original.clone())
    );
    assert!(publish_head(&store.0, "main", None, "fork").is_err());
    publish_head(&store.0, "main", Some("base"), "restored-parent").unwrap();
    assert_eq!(latest_generation(&store.0, "main").unwrap(), Some(restored));
    assert_eq!(
        latest_generation(&store.0, "other").unwrap(),
        Some(fork.clone())
    );
    let bad = generation_path(&store.0, "failure").unwrap();
    assert!(save_records(
        &bad,
        identity(),
        &tokens,
        5,
        state,
        BTreeMap::new(),
        MissingPolicy::WriteRaw,
        |_, _| Err("injected read failure".into())
    )
    .is_err());
    assert!(!bad.exists());
    assert!(validate(&original, &identity(), &config()).is_ok());
    assert!(generation_path(&store.0, "../escape").is_err());
}

#[test]
fn first_short_session_creates_its_own_empty_store() {
    let parent = temp();
    let store = parent.0.join("new-store");
    let path = generation_path(&store, "early").unwrap();
    assert!(store.join("generations").is_dir());
    assert!(latest_generation(&store, "main").unwrap().is_none());
    let mut kv = filled(3);
    let mut failed = false;
    let mut buffer = vec![0; 64];
    let r = save_live(
        &path,
        identity(),
        &[7, 7, 7],
        1,
        &mut kv,
        |_, _| None,
        MissingPolicy::RequireDurable,
        &mut failed,
        &mut buffer,
    )
    .unwrap();
    assert_eq!((r.durable_extents, r.synchronous_fallback_extents), (0, 0));
    publish_head(&store, "main", None, "early").unwrap();
    assert_eq!(latest_generation(&store, "main").unwrap(), Some(path));
}
