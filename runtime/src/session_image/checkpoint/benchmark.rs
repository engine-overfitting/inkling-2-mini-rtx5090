//! CPU-only corpus benchmark. Limits the resident staging oracle to one record.
use super::*;
use crate::kv::{GlobalSpec, KindSpec, RingSpec};
use crate::mem::{CpuMem, Loc};
use std::time::Instant;

fn config(m: &Manifest) -> KvConfig {
    let s = &m.state;
    KvConfig {
        e: s.e,
        capacity: crate::kv::image::LIMIT,
        t_max: 512,
        kinds: vec![KindSpec {
            name: "target".into(),
            global: Some(GlobalSpec {
                streams: s.streams,
                row_elems: s.row_elems,
                dtype_new: s.dtype_new,
            }),
            rings: s
                .rings
                .iter()
                .map(|r| RingSpec {
                    name: r.name.clone(),
                    keep: r.keep,
                    extra: r.extra,
                    tile: r.tile,
                    row_bytes: r.row_bytes.clone(),
                })
                .collect(),
        }],
    }
}

pub fn benchmark_image(
    image: &Path,
    store: &Path,
    name: &str,
    require_durable: bool,
) -> Result<(), String> {
    let src = bounded_read(
        &mut regular_file(&image.join("manifest.bin"))?,
        MAX_MANIFEST as u64,
    )?;
    let m = Manifest::decode(&src)?;
    let cfg = config(&m);
    let mut original = validate(image, &m.identity, &cfg)?;
    let mut refs = BTreeMap::new();
    if original.open_joint_sidecar(store, 2) {
        refs = original.checked_catalog_refs()?;
    }
    let path = generation_path(store, name)?;
    if require_durable && !refs.is_empty() {
        let mut absent = refs.clone();
        absent.remove(&0);
        let never = generation_path(store, &format!("{name}-incomplete"))?;
        let rejected = save_records(
            &never,
            m.identity.clone(),
            &original.tokens,
            m.revision,
            m.state.clone(),
            absent,
            MissingPolicy::RequireDurable,
            |_, _| panic!("incomplete checkpoint read a live payload"),
        );
        if !rejected.unwrap_err().contains("CHECKPOINT_INCOMPLETE") || never.exists() {
            return Err("missing immutable extent unexpectedly published".into());
        }
    }
    let start = Instant::now();
    let mut buffer = vec![0u8; 2 << 20];
    let receipt = save_records(
        &path,
        m.identity.clone(),
        &original.tokens,
        m.revision,
        m.state.clone(),
        refs,
        if require_durable {
            MissingPolicy::RequireDurable
        } else {
            MissingPolicy::WriteRaw
        },
        |i, emit| {
            let mut f = regular_file(&image.join(m.state.record_name(i)))?;
            loop {
                let n = io(f.read(&mut buffer))?;
                if n == 0 {
                    break;
                }
                emit(&buffer[..n])?;
            }
            Ok(())
        },
    )?;
    let save_seconds = start.elapsed().as_secs_f64();
    if fs::read(path.join("manifest.bin")).map_err(|e| e.to_string())? != src {
        return Err("saved canonical descriptor differs from independent image".into());
    }
    println!("CHECKPOINT_SAVE n={} refs={} eligible={} fallback_extents={} fallback_bytes={} global_bytes={} ring_bytes={} token_bytes={} metadata_bytes={} seconds={:.6} canonical={} index={}",
        m.state.n,receipt.durable_extents,receipt.eligible_extents,receipt.synchronous_fallback_extents,
        receipt.fallback_bytes,receipt.mutable_global_bytes,receipt.ring_bytes,receipt.token_bytes,receipt.metadata_bytes,
        save_seconds,receipt.canonical_manifest_sha256,receipt.metadata_sha256);
    for (i, ring) in m.state.rings.iter().enumerate() {
        println!(
            "CHECKPOINT_RING name={} bytes={} valid_slots={}",
            ring.name,
            m.records[m.state.extents.len() + i].bytes,
            ring.tags.len()
        );
    }
    let max = m.records.iter().map(|r| r.bytes).max().unwrap_or(0) as usize;
    let mut mem = CpuMem::new(max.max(RAW), 0);
    for mode in ["stock", "packed", "expanded", "oracle"] {
        let start = Instant::now();
        let mut reader = validate(
            if mode == "stock" { image } else { &path },
            &m.identity,
            &cfg,
        )?;
        if reader.tokens != original.tokens || reader.manifest != m {
            return Err("target descriptor or token mismatch".into());
        }
        let mut file_bytes = 0;
        let mut host_dest = 0;
        for (i, record) in m.records.iter().enumerate() {
            if mode == "packed" {
                if let Some(objects) = reader.checkpoint.as_ref() {
                    if let Some(b) = objects.refs.get(&i) {
                        let data = immutable::read(&objects.store, b, false)?;
                        mem.write(Loc::dev(0), &data)?;
                        host_dest += data.len() as u64;
                        file_bytes += b.used;
                        continue;
                    }
                }
            }
            reader.load_record(
                i,
                &[Span {
                    loc: Loc::dev(0),
                    bytes: record.bytes,
                }],
                &mut mem,
                &mut buffer,
            )?;
            host_dest += record.bytes;
            if mode == "oracle" {
                let mut f = regular_file(&image.join(m.state.record_name(i)))?;
                let mut pos = 0;
                loop {
                    let n = io(f.read(&mut buffer))?;
                    if n == 0 {
                        break;
                    }
                    if mem.dev.get(pos..pos + n) != Some(&buffer[..n]) {
                        return Err(format!("original record {i} differs at {pos}"));
                    }
                    pos += n;
                }
                if pos as u64 != record.bytes {
                    return Err("original oracle short".into());
                }
            }
        }
        file_bytes += reader.payload_bytes_read;
        println!("CHECKPOINT_RESTORE n={} mode={} records={} payload_read_bytes={} host_dest_bytes={} token_bytes={} seconds={:.6}",
            m.state.n,mode,m.records.len(),file_bytes,host_dest,m.token_count*4,start.elapsed().as_secs_f64());
    }
    Ok(())
}
