//! Immutable 64 MiB original-FP8 checkpoint records shared across session generations.
//! A packed blob is exactly the sidecar's unpadded JF2C v1 payload. Lossless
//! whole-extent fallback records carry their original FP8 bytes. Files become
//! visible by atomic rename after authentication and data sync.
use super::*;
use crate::kv::joint_kv_store::codec;
use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

// A process-local memo of payloads this process has authenticated. An inode
// rewrite or replacement invalidates it. No timestamps cross a process restart.
#[derive(Eq, PartialEq, Clone, Debug)]
struct Version {
    dev: u64,
    ino: u64,
    len: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}
impl Version {
    fn of(f: &File) -> Result<Self, String> {
        let m = io(f.metadata())?;
        Ok(Self {
            dev: m.dev(),
            ino: m.ino(),
            len: m.len(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        })
    }
}
fn versions() -> &'static Mutex<BTreeMap<Digest, Version>> {
    static VERIFIED: OnceLock<Mutex<BTreeMap<Digest, Version>>> = OnceLock::new();
    VERIFIED.get_or_init(Default::default)
}
fn remember(digest: Digest, version: Version) {
    let mut cache = versions().lock().unwrap();
    if cache.len() >= 4096 && !cache.contains_key(&digest) {
        cache.pop_first();
    }
    cache.insert(digest, version);
}

pub const INTERRUPTED: &str = "immutable capture interrupted";
const STEP: usize = 256 << 10;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Blob {
    pub raw: [u8; 32],
    pub stored: [u8; 32],
    pub used: u64,
    pub packed: bool,
}
impl Blob {
    pub fn allocated(&self) -> Result<usize, String> {
        if self.packed && (256..=(codec::RAW_BYTES - codec::QUANTUM) as u64).contains(&self.used) {
            return Ok((self.used as usize).next_multiple_of(codec::QUANTUM));
        }
        if !self.packed && self.raw == self.stored && self.used == codec::RAW_BYTES as u64 {
            return Ok(codec::RAW_BYTES);
        }
        Err("invalid immutable blob geometry".into())
    }
    fn path(&self, store: &Path) -> PathBuf {
        store.join("blobs").join(format!(
            "{}.{}",
            hex(&self.stored),
            if self.packed { "f2c" } else { "fp8" }
        ))
    }
    fn line(&self) -> String {
        format!(
            "JF2C-CAS1 {} {} {} {}\n",
            hex(&self.raw),
            hex(&self.stored),
            self.used,
            if self.packed { "packed" } else { "raw" }
        )
    }
}
fn check(stop: &dyn Fn() -> bool) -> Result<(), String> {
    if stop() {
        Err(INTERRUPTED.into())
    } else {
        Ok(())
    }
}
fn hash(data: &[u8], stop: &dyn Fn() -> bool) -> Result<Digest, String> {
    let mut h = HashSink::new()?;
    for chunk in data.chunks(STEP) {
        check(stop)?;
        h.update(chunk)?;
    }
    check(stop)?;
    h.finish()
}
fn read_checked(store: &Path, b: &Blob, stop: &dyn Fn() -> bool) -> Result<Vec<u8>, String> {
    let mut f = regular_file(&b.path(store))?;
    let before = Version::of(&f)?;
    if before.len != b.used {
        return Err("immutable record length changed".into());
    }
    let mut data = vec![0; b.allocated()?];
    for chunk in data[..b.used as usize].chunks_mut(STEP) {
        check(stop)?;
        io(f.read_exact(chunk))?;
    }
    if Version::of(&f)? != before {
        return Err("immutable record changed while reading".into());
    }
    let authenticated = versions().lock().unwrap().get(&b.stored) == Some(&before);
    if !authenticated && hash(&data[..b.used as usize], stop)? != b.stored {
        return Err("immutable stored digest mismatch".into());
    }
    if b.packed && codec::validate(&data)? != b.used as usize {
        return Err("immutable wire size mismatch".into());
    }
    if !authenticated {
        remember(b.stored, before);
    }
    Ok(data)
}
/// Read verified storage or expand to the verified raw source for an uncompressed restore.
pub fn read(store: &Path, b: &Blob, expand: bool) -> Result<Vec<u8>, String> {
    let data = read_checked(store, b, &|| false)?;
    if b.packed && expand {
        let raw = codec::unpack(&data)?;
        if hash_bytes(&raw)? != b.raw {
            return Err("immutable reconstructed digest mismatch".into());
        }
        Ok(raw)
    } else {
        Ok(data)
    }
}
fn index(store: &Path, raw: &Digest) -> PathBuf {
    store.join("immutable").join(format!("{}.v1", hex(raw)))
}
fn lookup(store: &Path, raw: &Digest) -> Result<Blob, String> {
    let bytes = bounded_read(&mut regular_file(&index(store, raw))?, 1024)?;
    let txt = std::str::from_utf8(&bytes).map_err(|_| "invalid immutable index")?;
    let (prefix, footer) = txt
        .split_once("\nSHA256 ")
        .ok_or("incomplete immutable index")?;
    let line = format!("{prefix}\n");
    if footer.strip_suffix('\n') != Some(hex(&hash_bytes(line.as_bytes())?).as_str()) {
        return Err("immutable index checksum mismatch".into());
    }
    let cols: Vec<_> = prefix.split_ascii_whitespace().collect();
    if cols.len() != 5 || cols[0] != "JF2C-CAS1" || parse_digest(cols[1])? != *raw {
        return Err("immutable index source mismatch".into());
    }
    let b = Blob {
        raw: *raw,
        stored: parse_digest(cols[2])?,
        used: cols[3].parse().map_err(|_| "bad immutable size")?,
        packed: match cols[4] {
            "packed" => true,
            "raw" => false,
            _ => return Err("unknown immutable type".into()),
        },
    };
    b.allocated()?;
    Ok(b)
}
struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn publish(path: &Path, data: &[u8], stop: &dyn Fn() -> bool) -> Result<(), String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = TempFile(path.with_extension(format!(
        "idle-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    let mut f = new_file(&tmp.0)?;
    for chunk in data.chunks(STEP) {
        check(stop)?;
        io(f.write_all(chunk))?;
    }
    check(stop)?;
    io(f.sync_all())?;
    check(stop)?;
    io(fs::rename(&tmp.0, path))?;
    io(io(File::open(path.parent().ok_or("missing immutable parent")?))?.sync_all())?;
    Ok(())
}
/// Directory entries must survive a restart before another generation relies
/// on the new CAS object. The generation writer separately syncs its own head.
fn prepare_store(store: &Path) -> Result<(), String> {
    io(fs::create_dir_all(store.join("blobs")))?;
    io(fs::create_dir_all(store.join("immutable")))?;
    io(io(File::open(store))?.sync_all())
}
/// Verify the original digest and the byte-exact reconstruction before publishing.
/// Cancellation drops the incomplete file and never changes a session manifest.
pub fn persist(store: &Path, raw: &[u8], stop: &dyn Fn() -> bool) -> Result<Blob, String> {
    if raw.len() != codec::RAW_BYTES {
        return Err("immutable checkpoint requires one complete raw extent".into());
    }
    check(stop)?;
    prepare_store(store)?;
    let source = hash(raw, stop)?;
    if let Ok(b) = lookup(store, &source) {
        if let Ok(data) = read_checked(store, &b, stop) {
            if !b.packed || codec::verify_against(&data, raw, stop).is_ok() {
                return Ok(b);
            }
        }
        check(stop)?;
    }
    let p = match codec::pack_stoppable(raw, stop)? {
        Ok(p) => Some(p),
        Err(codec::Fallback::Interrupted) => return Err(INTERRUPTED.into()),
        Err(_) => None,
    };
    let data = if let Some(ref p) = p {
        check(stop)?;
        if codec::verify_against(&p.bytes, raw, stop)? != p.used {
            return Err("immutable encoder returned wrong size".into());
        }
        &p.bytes[..p.used]
    } else {
        raw
    };
    let b = Blob {
        raw: source,
        stored: if p.is_none() {
            source
        } else {
            hash(data, stop)?
        },
        used: data.len() as u64,
        packed: p.is_some(),
    };
    commit_blob(store, b, data, stop)
}

/// A resident JF2C extent may originate from a different trusted store. Capture
/// its exact wire bytes, reconstruct the canonical identity once, and publish
/// locally without re-encoding or borrowing a foreign store path.
pub(crate) fn persist_wire(
    store: &Path,
    padded: &[u8],
    stop: &dyn Fn() -> bool,
) -> Result<Blob, String> {
    check(stop)?;
    prepare_store(store)?;
    let (raw, used) = codec::unpack_stoppable(padded, stop)?;
    let digest = hash(&raw, stop)?;
    drop(raw);
    let data = &padded[..used];
    let b = Blob {
        raw: digest,
        stored: hash(data, stop)?,
        used: used as u64,
        packed: true,
    };
    commit_blob(store, b, data, stop)
}

fn commit_blob(
    store: &Path,
    b: Blob,
    data: &[u8],
    stop: &dyn Fn() -> bool,
) -> Result<Blob, String> {
    let path = b.path(store);
    // Existing sidecar blobs use this same content address. No rewrite or new
    // inode for verified content. Verify an existing file in bounded chunks.
    let same = || -> Result<bool, String> {
        let mut f = regular_file(&path)?;
        let before = Version::of(&f)?;
        if before.len != b.used {
            return Ok(false);
        }
        let mut scratch = vec![0; STEP];
        for chunk in data.chunks(STEP) {
            check(stop)?;
            io(f.read_exact(&mut scratch[..chunk.len()]))?;
            if scratch[..chunk.len()] != *chunk {
                return Ok(false);
            }
        }
        if Version::of(&f)? != before {
            return Ok(false);
        }
        remember(b.stored, before);
        Ok(true)
    };
    if !same().unwrap_or(false) {
        check(stop)?;
        publish(&path, data, stop)?;
        if !same()? {
            return Err("published immutable blob changed before commit".into());
        }
    }
    let mut body = b.line();
    body.push_str(&format!("SHA256 {}\n", hex(&hash_bytes(body.as_bytes())?)));
    publish(&index(store, &b.raw), body.as_bytes(), stop)?;
    Ok(b)
}
