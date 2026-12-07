//! Immutable target checkpoint generations. The canonical target descriptor and its raw digests
//! bind all records. Durable older extents refer to CAS objects; the remainder belongs to this generation.
use super::immutable::Blob;
use super::*;
use crate::kv::{Extent, KvManager};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &str = "INKLCP1";
const INDEX: &str = "refs.ck1";
const RAW: usize = crate::kv::joint_kv_store::codec::RAW_BYTES;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MissingPolicy {
    RequireDurable,
    WriteRaw,
}

#[derive(Debug, Default)]
pub struct Receipt {
    pub generation: PathBuf,
    pub canonical_manifest_sha256: String,
    pub metadata_sha256: String,
    pub durable_extents: usize,
    pub eligible_extents: usize,
    pub synchronous_fallback_extents: usize,
    pub fallback_bytes: u64,
    pub mutable_global_bytes: u64,
    pub ring_bytes: u64,
    pub token_bytes: u64,
    pub metadata_bytes: u64,
}

#[derive(Debug)]
pub(super) struct Objects {
    pub store: PathBuf,
    pub refs: BTreeMap<usize, Blob>,
}

fn validate_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 180
        || name.starts_with('.')
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
    {
        return Err("invalid checkpoint generation name".into());
    }
    Ok(())
}

pub fn generation_path(store: &Path, name: &str) -> Result<PathBuf, String> {
    validate_name(name)?;
    if !store.exists() {
        // A short session can reach its first checkpoint before any CAS worker runs.
        match image_path(store, true) {
            Ok(path) => match fs::create_dir(&path) {
                Ok(()) => {
                    io(io(File::open(path.parent().ok_or("store parent missing")?))?.sync_all())?
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.to_string()),
            },
            Err(_) if store.exists() => {}
            Err(e) => return Err(e),
        }
    }
    let store = image_path(store, false)?;
    let generations = store.join("generations");
    fs::create_dir_all(&generations).map_err(|e| e.to_string())?;
    if !io(fs::symlink_metadata(&generations))?.is_dir() {
        return Err("invalid generations directory".into());
    }
    io(File::open(&store))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    Ok(generations.join(name))
}

/// Read the last atomically committed generation of a session branch.
pub fn latest_generation(store: &Path, branch: &str) -> Result<Option<PathBuf>, String> {
    validate_name(branch)?;
    let head = store.join("heads").join(branch);
    match fs::symlink_metadata(&head) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        Ok(_) => {}
    }
    let bytes = bounded_read(&mut regular_file(&head)?, 1024)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "invalid head encoding")?;
    let (body, tail) = text.rsplit_once("SHA256 ").ok_or("missing head checksum")?;
    if tail != format!("{}\n", hex(&hash_bytes(body.as_bytes())?)) {
        return Err("head checksum mismatch".into());
    }
    let f: Vec<_> = body.split_ascii_whitespace().collect();
    if f.len() != 3 || f[0] != "INKLHEAD1" {
        return Err("invalid checkpoint head".into());
    }
    validate_name(f[1])?;
    let path = store.join("generations").join(f[1]);
    let data = bounded_read(&mut regular_file(&path.join(INDEX))?, MAX_MANIFEST as u64)?;
    if hex(&hash_bytes(&data)?) != f[2] {
        return Err("checkpoint head no longer matches generation".into());
    }
    Ok(Some(path))
}

/// Compare-and-publish a durable branch head; independent branch names may advance concurrently.
pub fn publish_head(
    store: &Path,
    branch: &str,
    expected_previous: Option<&str>,
    generation: &str,
) -> Result<(), String> {
    validate_name(branch)?;
    validate_name(generation)?;
    if let Some(name) = expected_previous {
        validate_name(name)?;
    }
    let p = store.join("generations").join(generation);
    let raw = bounded_read(
        &mut regular_file(&p.join("manifest.bin"))?,
        MAX_MANIFEST as u64,
    )?;
    let m = Manifest::decode(&raw)?;
    open(&p, &raw, &m)?.ok_or("target is not a checkpoint generation")?;
    let bytes = bounded_read(&mut regular_file(&p.join(INDEX))?, MAX_MANIFEST as u64)?;
    let heads = store.join("heads");
    io(fs::create_dir_all(&heads))?;
    if !io(fs::symlink_metadata(&heads))?.is_dir() {
        return Err("invalid head directory".into());
    }
    io(File::open(store))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    use std::os::unix::fs::OpenOptionsExt;
    let lock = io(OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(0x20000)
        .open(heads.join(format!(".{branch}.lock"))))?;
    io(lock.lock())?;
    let current = latest_generation(store, branch)?;
    if current
        .as_deref()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        != expected_previous
    {
        return Err("checkpoint branch advanced since caller's previous generation".into());
    }
    let body = format!("INKLHEAD1 {generation} {}\n", hex(&hash_bytes(&bytes)?));
    let record = format!("{body}SHA256 {}\n", hex(&hash_bytes(body.as_bytes())?));
    static HEAD_SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = heads.join(format!(
        ".head-{}-{}",
        std::process::id(),
        HEAD_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let publish = (|| {
        write_file(&tmp, record.as_bytes())?;
        io(fs::rename(&tmp, heads.join(branch)))?;
        io(io(File::open(&heads))?.sync_all())
    })();
    if publish.is_err() {
        let _ = fs::remove_file(tmp);
    }
    publish
}

fn store_for(path: &Path) -> Result<PathBuf, String> {
    let parent = path.parent().ok_or("missing generations directory")?;
    if parent.file_name().and_then(|n| n.to_str()) != Some("generations") {
        return Err("expected STORE/generations/NAME".into());
    }
    parent
        .parent()
        .map(Path::to_owned)
        .ok_or_else(|| "missing immutable store".into())
}

fn eligible(state: &StateDesc) -> usize {
    if state.e != 4096
        || state.streams != 8
        || state.row_elems != 1024
        || state.dtype_new != Dtype::Fp8
        || state.extents.iter().any(|e| e.dtype != ExtentFormat::Fp8)
    {
        return 0;
    }
    let Some(rollback) = state.rings.iter().map(|r| u64::from(r.extra)).min() else {
        return 0;
    };
    (state.n.saturating_sub(2 * state.e + rollback) / state.e) as usize
}

fn object_path(root: &Path, b: &Blob) -> PathBuf {
    let extension = if b.packed { "f2c" } else { "fp8" };
    root.join("blobs")
        .join(format!("{}.{extension}", hex(&b.stored)))
}

fn object_shape(b: &Blob) -> bool {
    if b.packed {
        b.used >= 256 && b.used <= (RAW - crate::kv::joint_kv_store::codec::QUANTUM) as u64
    } else {
        b.used == RAW as u64 && b.stored == b.raw
    }
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = new_file(path)?;
    io(file.write_all(bytes))?;
    io(file.sync_all())
}

fn index_bytes(manifest: &[u8], refs: &BTreeMap<usize, Blob>) -> Result<Vec<u8>, String> {
    let mut text = format!("{MAGIC} {}\n", hex(&hash_bytes(manifest)?));
    for (i, b) in refs {
        text.push_str(&format!(
            "{} {} {} {} {}\n",
            i,
            if b.packed { "P" } else { "R" },
            hex(&b.raw),
            hex(&b.stored),
            b.used
        ));
    }
    let checksum = hex(&hash_bytes(text.as_bytes())?);
    text.push_str(&format!("SHA256 {checksum}\n"));
    Ok(text.into_bytes())
}

pub(super) fn open(
    path: &Path,
    canonical: &[u8],
    manifest: &Manifest,
) -> Result<Option<Objects>, String> {
    let idx = path.join(INDEX);
    match fs::symlink_metadata(&idx) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        Ok(_) => {}
    }
    let data = bounded_read(&mut regular_file(&idx)?, MAX_MANIFEST as u64)?;
    let text = std::str::from_utf8(&data).map_err(|_| "invalid checkpoint index encoding")?;
    let (body, tail) = text
        .rsplit_once("SHA256 ")
        .ok_or("checkpoint index checksum missing")?;
    if tail != format!("{}\n", hex(&hash_bytes(body.as_bytes())?)) {
        return Err("checkpoint index checksum mismatch".into());
    }
    let mut lines = body.lines();
    if lines.next() != Some(format!("{MAGIC} {}", hex(&hash_bytes(canonical)?)).as_str()) {
        return Err("checkpoint index refers to another canonical manifest".into());
    }
    let mut refs = BTreeMap::new();
    for line in lines {
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        if fields.len() != 5 {
            return Err("invalid checkpoint object reference".into());
        }
        let i = fields[0]
            .parse::<usize>()
            .map_err(|_| "invalid checkpoint ordinal")?;
        let packed = match fields[1] {
            "P" => true,
            "R" => false,
            _ => return Err("invalid checkpoint encoding".into()),
        };
        let b = Blob {
            raw: parse_digest(fields[2])?,
            stored: parse_digest(fields[3])?,
            used: fields[4]
                .parse()
                .map_err(|_| "invalid checkpoint object length")?,
            packed,
        };
        if i >= eligible(&manifest.state)
            || manifest.state.extents[i].dtype != ExtentFormat::Fp8
            || manifest.records[i].sha != b.raw
            || manifest.records[i].bytes != RAW as u64
            || !object_shape(&b)
            || refs.insert(i, b).is_some()
        {
            return Err("invalid or duplicate immutable reference".into());
        }
    }
    Ok(Some(Objects {
        store: store_for(path)?,
        refs,
    }))
}

impl Objects {
    pub(super) fn path(&self, i: usize) -> Option<(PathBuf, u64)> {
        self.refs
            .get(&i)
            .map(|b| (object_path(&self.store, b), b.used))
    }
}

struct Staging(PathBuf);
impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn save_records(
    path: &Path,
    identity: Identity,
    tokens: &[u32],
    revision: u64,
    state: StateDesc,
    refs: BTreeMap<usize, Blob>,
    missing: MissingPolicy,
    mut read: impl FnMut(usize, &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String>,
) -> Result<Receipt, String> {
    state.validate()?;
    let frontier = eligible(&state);
    if tokens.iter().any(|&t| t as usize >= crate::fwd::VOCAB) {
        return Err("invalid token ID".into());
    }
    let store = store_for(path)?;
    let mut records = Vec::new();
    for i in 0..state.records() {
        records.push(Record {
            bytes: state.record_bytes(i)?,
            sha: [0; 32],
        });
    }
    for (i, b) in &refs {
        if *i >= frontier
            || state.extents[*i].dtype != ExtentFormat::Fp8
            || records[*i].bytes != RAW as u64
            || !object_shape(b)
            || io(regular_file(&object_path(&store, b))?.metadata())?.len() != b.used
        {
            return Err("missing/invalid durable extent binding".into());
        }
        records[*i].sha = b.raw;
    }
    let absent = frontier - refs.len();
    if missing == MissingPolicy::RequireDurable && absent > 0 {
        return Err(format!(
            "CHECKPOINT_INCOMPLETE: {absent} of {frontier} eligible extents await persistence"
        ));
    }
    let mut m = Manifest {
        state,
        identity,
        revision,
        token_count: tokens.len() as u64,
        tokens_sha: [0; 32],
        records,
    };
    m.validate()?;
    let path = image_path(path, true)?;
    let parent = path.parent().ok_or("missing publication parent")?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = parent.join(format!(
        ".partial-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    io(fs::create_dir(&tmp))?;
    let guard = Staging(tmp);
    let mut receipt = Receipt {
        generation: path.clone(),
        durable_extents: refs.len(),
        eligible_extents: frontier,
        synchronous_fallback_extents: absent,
        ..Receipt::default()
    };
    let tb: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    m.tokens_sha = hash_bytes(&tb)?;
    write_file(&guard.0.join("tokens.u32"), &tb)?;
    receipt.token_bytes = tb.len() as u64;
    for i in 0..m.records.len() {
        if refs.contains_key(&i) {
            continue;
        }
        let mut file = new_file(&guard.0.join(m.state.record_name(i)))?;
        let mut digest = HashSink::new()?;
        let mut left = m.records[i].bytes;
        read(i, &mut |chunk| {
            left = left
                .checked_sub(chunk.len() as u64)
                .ok_or("checkpoint record too long")?;
            io(file.write_all(chunk))?;
            digest.update(chunk)
        })?;
        if left != 0 {
            return Err("short checkpoint record".into());
        }
        m.records[i].sha = digest.finish()?;
        io(file.sync_all())?;
        if i < frontier {
            receipt.fallback_bytes += m.records[i].bytes;
        } else if i < m.state.extents.len() {
            receipt.mutable_global_bytes += m.records[i].bytes;
        } else {
            receipt.ring_bytes += m.records[i].bytes;
        }
    }
    let raw = m.encode()?;
    let index = index_bytes(&raw, &refs)?;
    write_file(&guard.0.join("manifest.bin"), &raw)?;
    write_file(&guard.0.join(INDEX), &index)?;
    io(File::open(&guard.0))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    io(fs::rename(&guard.0, &path))?;
    io(File::open(parent))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    receipt.canonical_manifest_sha256 = hex(&hash_bytes(&raw)?);
    receipt.metadata_sha256 = hex(&hash_bytes(&index)?);
    receipt.metadata_bytes = (raw.len() + index.len()) as u64;
    Ok(receipt)
}

/// The caller holds the quiescent engine and supplies records bound to the *current* immutable
/// extent incarnation. A stale ordinal alone never enters this interface.
pub(crate) fn save_live<M: Mem>(
    path: &Path,
    identity: Identity,
    tokens: &[u32],
    revision: u64,
    kv: &mut KvManager<M>,
    mut durable: impl FnMut(usize, &Extent) -> Option<Blob>,
    missing: MissingPolicy,
    read_failed: &mut bool,
    buffer: &mut [u8],
) -> Result<Receipt, String> {
    if buffer.is_empty() || buffer.len() > STREAM_BUFFER_BYTES {
        return Err("invalid checkpoint I/O buffer".into());
    }
    let state = kv.image_descriptor()?;
    let mut refs = BTreeMap::new();
    for (i, h) in kv.kinds[0].log.iter().take(eligible(&state)).enumerate() {
        if let Some(blob) = durable(i, &h.ext) {
            refs.insert(i, blob);
        }
    }
    save_records(
        path,
        identity,
        tokens,
        revision,
        state.clone(),
        refs,
        missing,
        |i, emit| {
            if kv.kinds[0]
                .log
                .get(i)
                .is_some_and(|h| h.ext.dtype == ExtentFormat::JointFp8)
            {
                let raw = kv
                    .joint_raw_extent(i)
                    .inspect_err(|_| *read_failed = true)?;
                emit(&raw)
            } else {
                let spans = kv.image_export_spans(&state, i)?;
                validate_spans(&spans, state.record_bytes(i)?)?;
                stream_spans(&mut kv.mem, &spans, buffer, read_failed, emit)
            }
        },
    )
}

impl ValidatedImage {
    pub(crate) fn is_checkpoint(&self) -> bool {
        self.checkpoint.is_some()
    }
    pub(super) fn checkpoint_joint_payload(
        &self,
        i: usize,
    ) -> Result<Option<joint_sidecar::JointPayload>, String> {
        let Some(objects) = self.checkpoint.as_ref() else {
            return Ok(None);
        };
        let Some(b) = objects.refs.get(&i) else {
            return Ok(None);
        };
        if !b.packed || self.attempted.get(i) != Some(&false) {
            return Ok(None);
        }
        let data = immutable::read(&objects.store, b, false)?;
        Ok(Some(joint_sidecar::JointPayload::from_checkpoint(
            i,
            parse_digest(&self.hash)?,
            b.raw,
            b.used as usize,
            data,
        )))
    }
}

#[cfg(feature = "placement-bench")]
mod benchmark;
#[cfg(feature = "placement-bench")]
pub use benchmark::benchmark_image;
#[cfg(test)]
mod tests;
