//! Target-only context images. Fixed framed metadata, exact bytes, bounded I/O.
//! No device pointers, allocator IDs, or live Rust objects are persisted.
use crate::{
    kv::{
        image::{ExtentDesc, RingDesc, Span, StateDesc},
        Dtype, ExtentFormat, KvConfig,
    },
    mem::Mem,
};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
};

pub mod joint_sidecar;
pub mod checkpoint;
pub mod immutable;

pub const STREAM_BUFFER_BYTES: usize = 64 << 20;
const MAGIC: &[u8; 8] = b"INKLIMG1";
const RAW_SCHEMA: u32 = 1;
const PACKED_SCHEMA: u32 = 2;
const MAX_MANIFEST: usize = 8 << 20;
pub(crate) type Digest = [u8; 32];
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Identity {
    pub weights: Digest,
    pub config: Digest,
    pub computation: Digest,
    pub modes: u8,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Record {
    bytes: u64,
    sha: Digest,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Manifest {
    identity: Identity,
    state: StateDesc,
    revision: u64,
    token_count: u64,
    tokens_sha: Digest,
    records: Vec<Record>,
}
#[derive(Clone, Debug)]
pub struct ImageReceipt {
    pub image_path: PathBuf,
    pub manifest_sha256: String,
    pub token_log_len: usize,
    pub computed_len: u64,
    pub pending_token_count: usize,
    pub state_bytes: u64,
    pub token_bytes: u64,
    pub transformer_tokens: u64,
    pub head_recomputations: u64,
    pub slots_moved: u64,
    pub experts_evicted: u64,
    /// Bytes read from image payload files during this successful attach.
    pub payload_bytes_read: u64,
    /// Actual source buffers delivered to Mem::write and checked against the image digest.
    pub host_source_bytes_verified: u64,
    /// Device readback is not performed by normal image attach.
    pub device_bytes_verified: u64,
    pub joint_sidecar_extents: u64,
    pub joint_sidecar_encoded_bytes: u64,
    pub joint_sidecar_allocated_bytes: u64,
    pub joint_sidecar_raw_equivalent_bytes: u64,
    pub joint_sidecar_misses: u64,
    pub weights_sha256: String,
    pub config_sha256: String,
    pub computation_sha256: String,
    pub arithmetic_modes: u8,
}
pub(crate) struct ValidatedImage {
    manifest: Manifest,
    pub tokens: Vec<u32>,
    files: Vec<File>,
    checkpoint: Option<checkpoint::Objects>,
    path: PathBuf,
    hash: String,
    attempted: Vec<bool>,
    joint: joint_sidecar::Import,
    payload_bytes_read: u64,
    host_source_bytes_verified: u64,
}
impl ValidatedImage {
    pub fn state(&self) -> &StateDesc {
        &self.manifest.state
    }
    pub fn revision(&self) -> u64 {
        self.manifest.revision
    }
    pub fn receipt(&self) -> ImageReceipt {
        ImageReceipt {
            image_path: self.path.clone(),
            manifest_sha256: self.hash.clone(),
            token_log_len: self.tokens.len(),
            computed_len: self.state().n,
            pending_token_count: self.tokens.len() - self.state().n as usize,
            state_bytes: self.manifest.records.iter().map(|r| r.bytes).sum(),
            token_bytes: self.tokens.len() as u64 * 4,
            transformer_tokens: 0,
            head_recomputations: 0,
            slots_moved: 0,
            experts_evicted: 0,
            payload_bytes_read: self.payload_bytes_read,
            host_source_bytes_verified: self.host_source_bytes_verified,
            device_bytes_verified: 0,
            joint_sidecar_extents: self.joint.hits,
            joint_sidecar_encoded_bytes: self.joint.encoded,
            joint_sidecar_allocated_bytes: self.joint.allocated,
            joint_sidecar_raw_equivalent_bytes: self.joint.hits
                * crate::kv::joint_kv_store::codec::RAW_BYTES as u64,
            joint_sidecar_misses: self.joint.misses,
            weights_sha256: hex(&self.manifest.identity.weights),
            config_sha256: hex(&self.manifest.identity.config),
            computation_sha256: hex(&self.manifest.identity.computation),
            arithmetic_modes: self.manifest.identity.modes,
        }
    }
    /// CPU-test oracle only. Production attach checks its upload source, not device readback.
    #[cfg(test)]
    pub fn verify_record<M: Mem>(
        &self,
        i: usize,
        spans: &[Span],
        mem: &mut M,
        buffer: &mut [u8],
    ) -> Result<(), String> {
        let r = self
            .manifest
            .records
            .get(i)
            .ok_or("invalid payload record")?;
        validate_spans(spans, r.bytes)?;
        if buffer.is_empty() {
            return Err("empty I/O buffer".into());
        }
        let mut hash = HashSink::new()?;
        for span in spans {
            let mut done = 0;
            while done < span.bytes {
                let n = (span.bytes - done).min(buffer.len() as u64) as usize;
                mem.read(span.loc.add(done), &mut buffer[..n])?;
                hash.update(&buffer[..n])?;
                done += n as u64;
            }
        }
        if hash.finish()? != r.sha {
            return Err("CORRUPT_CHECKPOINT: imported device bytes differ".into());
        }
        Ok(())
    }
    /// Checks the bytes actually delivered to Mem, not a later reread of the file.
    pub fn load_record<M: Mem>(
        &mut self,
        i: usize,
        spans: &[Span],
        mem: &mut M,
        buffer: &mut [u8],
    ) -> Result<(), String> {
        let r = self
            .manifest
            .records
            .get(i)
            .ok_or("invalid payload record")?;
        validate_spans(spans, r.bytes)?;
        if buffer.is_empty() {
            return Err("empty I/O buffer".into());
        }
        let attempted = self.attempted.get_mut(i).ok_or("missing payload attempt state")?;
        if *attempted {
            return Err("payload load already attempted; reopen the image to retry".into());
        }
        *attempted = true;
        if let Some(objects) = &self.checkpoint {
            if let Some(blob) = objects.refs.get(&i) {
                let raw = immutable::read(&objects.store, blob, true)?;
                if raw.len() as u64 != r.bytes || blob.raw != r.sha {
                    return Err("checkpoint source mismatch".into());
                }
                let mut start = 0;
                for span in spans {
                    let mut done = 0;
                    while done < span.bytes {
                        let n = (span.bytes - done).min(buffer.len() as u64) as usize;
                        mem.write(span.loc.add(done), &raw[start..start + n])?;
                        start += n;
                        done += n as u64;
                    }
                }
                self.payload_bytes_read += blob.used;
                self.host_source_bytes_verified += r.bytes;
                return Ok(());
            }
        }
        let f = self.files.get_mut(i).ok_or("missing payload file")?;
        let mut hash = HashSink::new()?;
        for span in spans {
            let mut done = 0;
            while done < span.bytes {
                let n = (span.bytes - done).min(buffer.len() as u64) as usize;
                if n == 0 {
                    return Err("empty I/O buffer".into());
                }
                io(f.read_exact(&mut buffer[..n]))?;
                self.payload_bytes_read += n as u64;
                mem.write(span.loc.add(done), &buffer[..n])?;
                hash.update(&buffer[..n])?;
                done += n as u64;
            }
        }
        let mut extra = [0u8; 1];
        if io(f.read(&mut extra))? != 0 || hash.finish()? != r.sha {
            return Err("CORRUPT_CHECKPOINT: loaded payload checksum/length mismatch".into());
        }
        self.host_source_bytes_verified += r.bytes;
        Ok(())
    }
}
fn io<T>(r: std::io::Result<T>) -> Result<T, String> {
    r.map_err(|e| e.to_string())
}
pub(crate) fn hex(d: &Digest) -> String {
    d.iter().map(|v| format!("{v:02x}")).collect()
}
fn parse_digest(s: &str) -> Result<Digest, String> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid SHA256 result".into());
    }
    let mut d = [0u8; 32];
    for (i, v) in d.iter_mut().enumerate() {
        *v = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|e| e.to_string())?;
    }
    Ok(d)
}
struct HashSink {
    child: Option<Child>,
    input: Option<ChildStdin>,
}
impl HashSink {
    fn new() -> Result<Self, String> {
        let mut child = io(Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn())?;
        let input = child.stdin.take();
        Ok(Self {
            child: Some(child),
            input,
        })
    }
    fn update(&mut self, b: &[u8]) -> Result<(), String> {
        io(self.input.as_mut().ok_or("hash input closed")?.write_all(b))
    }
    fn finish(mut self) -> Result<Digest, String> {
        self.input.take();
        let out = io(self
            .child
            .take()
            .ok_or("hash child missing")?
            .wait_with_output())?;
        if !out.status.success() {
            return Err("sha256sum failed".into());
        }
        parse_digest(
            String::from_utf8_lossy(&out.stdout)
                .split_whitespace()
                .next()
                .unwrap_or(""),
        )
    }
}
impl Drop for HashSink {
    fn drop(&mut self) {
        self.input.take();
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}
pub(crate) fn hash_parts(parts: &[&[u8]]) -> Result<Digest, String> {
    let mut h = HashSink::new()?;
    for b in parts {
        h.update(&(b.len() as u64).to_le_bytes())?;
        h.update(b)?;
    }
    h.finish()
}
fn hash_bytes(b: &[u8]) -> Result<Digest, String> {
    let mut h = HashSink::new()?;
    h.update(b)?;
    h.finish()
}
/// Task engine-start-time: sha256 of a file through the stamp-keyed digest cache of the weight identity
/// ($WS/.cache/weight-digests-v1): the full hash runs only when the file's (path, device, inode, size, mtime, ctime)
/// has not been hashed before. Used for the drafters' weight checks at every start.
pub(crate) fn cached_file_sha256(path: &Path) -> Result<Digest, String> {
    weight_digest_cache::hash(path)
}
pub(crate) fn hash_file(path: &Path) -> Result<Digest, String> {
    let mut f = io(File::open(path))?;
    hash_reader(&mut f)
}
fn bounded_read(r: &mut impl Read, limit: u64) -> Result<Vec<u8>, String> {
    let mut b = Vec::new();
    io(r.take(limit.checked_add(1).ok_or("read limit overflow")?)
        .read_to_end(&mut b))?;
    if b.len() as u64 > limit {
        return Err("CORRUPT_CHECKPOINT: file grew beyond bounded length".into());
    }
    Ok(b)
}
fn hash_reader(r: &mut impl Read) -> Result<Digest, String> {
    let mut h = HashSink::new()?;
    let mut b = vec![0u8; 1 << 20];
    loop {
        let n = io(r.read(&mut b))?;
        if n == 0 {
            break;
        }
        h.update(&b[..n])?;
    }
    h.finish()
}

pub(crate) fn mode_bits(m: crate::fwd::Modes) -> u8 {
    [
        m.projections,
        m.experts,
        m.unembedding,
        m.global_attention,
        m.local_attention,
        m.small_ops,
    ]
    .iter()
    .enumerate()
    .fold(0, |b, (i, m)| {
        b | ((*m == crate::fwd::Arith::Fast) as u8) << i
    })
}
// Exact content digests, memoized only for this user's stable, read-only local checkpoint.
// Metadata is a cache-validity token, not a substitute content hash. A hit trusts the
// workspace cache and filesystem change timestamps; it cannot detect privileged
// timestamp/inode forgery, malicious same-user cache edits or silent disk corruption.
// The image identity still stores the actual full-file SHA256 obtained on a miss.
mod weight_digest_cache {
    use super::{hash_bytes, hash_parts, hash_reader, hex, io, Digest};
    use std::{
        fs::{self, DirBuilder, File, OpenOptions},
        io::{Read, Write},
        os::unix::{ffi::OsStrExt, fs::{DirBuilderExt, MetadataExt, OpenOptionsExt}},
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };
    const MAGIC: &[u8; 8] = b"INKWDC01";
    const RECORD_BYTES: usize = 104; // magic + key + full-file digest + record checksum
    static NEXT: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Stamp([u64; 10]);
    impl Stamp {
        fn read(m: &fs::Metadata) -> Result<Self, String> {
            if !m.is_file() { return Err("checkpoint weights are not a regular file".into()); }
            Ok(Self([m.dev(), m.ino(), m.len(), m.mtime() as u64, m.mtime_nsec() as u64,
                m.ctime() as u64, m.ctime_nsec() as u64, m.mode() as u64,
                m.uid() as u64, m.gid() as u64]))
        }
        fn bytes(&self) -> Vec<u8> { self.0.iter().flat_map(|v| v.to_le_bytes()).collect() }
    }
    fn unchanged(path: &Path, resolved: &Path, file: &File, before: &Stamp) -> Result<(), String> {
        if Stamp::read(&io(file.metadata())?)? != *before
            || Stamp::read(&io(fs::metadata(path))?)? != *before
            || io(path.canonicalize())? != resolved {
            return Err("WEIGHTS_CHANGED: checkpoint changed during digest lookup/hash".into());
        }
        Ok(())
    }
    fn read_record(path: &Path, key: &Digest) -> Option<Digest> {
        // Do not follow a cache symlink or block on a FIFO, even in a damaged cache.
        let f = OpenOptions::new().read(true).custom_flags(0x20000 | 0x800).open(path).ok()?;
        let m = f.metadata().ok()?;
        if !m.is_file() || m.len() != RECORD_BYTES as u64 { return None; }
        let mut b = Vec::with_capacity(RECORD_BYTES + 1);
        f.take((RECORD_BYTES + 1) as u64).read_to_end(&mut b).ok()?;
        if b.len() != RECORD_BYTES || &b[..8] != MAGIC || &b[8..40] != key
            || hash_bytes(&b[..72]).ok()?.as_slice() != &b[72..] { return None; }
        b[40..72].try_into().ok()
    }
    fn write_record(root: &Path, target: &Path, key: &Digest, digest: &Digest) -> Result<(), String> {
        let mut b = Vec::with_capacity(RECORD_BYTES);
        b.extend(MAGIC); b.extend(key); b.extend(digest);
        b.extend(hash_bytes(&b)?);
        let tmp = root.join(format!(".{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let result = (|| {
            let mut f = io(OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp))?;
            io(f.write_all(&b))?;
            drop(f);
            // Same-directory rename publishes a complete record. No cache durability
            // guarantee: corruption or loss after a crash merely causes a cold hash.
            io(fs::rename(&tmp, target))
        })();
        let _ = fs::remove_file(&tmp);
        result
    }
    fn usable_root(root: &Path) -> bool {
        if !root.is_absolute() { return false; }
        if !root.exists() && DirBuilder::new().mode(0o700).create(root).is_err() && !root.exists() { return false; }
        // Refuse symlinked or group/world-writable cache directories. Parent .cache
        // and the WS variable are trusted workspace configuration, not remote inputs.
        fs::symlink_metadata(root).is_ok_and(|m| m.is_dir() && m.mode() & 0o022 == 0)
    }
    fn hash_with(path: &Path, root: Option<&Path>, full_hash: impl FnOnce(&mut File) -> Result<Digest, String>) -> Result<Digest, String> {
        let resolved = io(path.canonicalize())?;
        let mut f = io(OpenOptions::new().read(true).custom_flags(0x800).open(path))?;
        let stamp = Stamp::read(&io(f.metadata())?)?;
        unchanged(path, &resolved, &f, &stamp)?;
        let cache = root.filter(|r| usable_root(r)).map(|r| {
            hash_parts(&[MAGIC, resolved.as_os_str().as_bytes(), &stamp.bytes()])
                .map(|key| (r, r.join(format!("{}.sha256", hex(&key))), key))
        }).transpose()?;
        if let Some((_, record, key)) = &cache {
            if let Some(digest) = read_record(record, key) {
                unchanged(path, &resolved, &f, &stamp)?;
                return Ok(digest);
            }
        }
        let digest = full_hash(&mut f)?;
        // Never publish a digest of an unstable stream, or of an unlinked/replaced
        // file that the model loader would no longer open under this snapshot path.
        unchanged(path, &resolved, &f, &stamp)?;
        if let Some((root, record, key)) = cache {
            let _ = write_record(root, &record, &key, &digest); // opportunistic cache
        }
        Ok(digest)
    }
    pub(super) fn hash(path: &Path) -> Result<Digest, String> {
        let root = std::env::var_os("WS").map(PathBuf::from)
            .filter(|p| p.is_absolute()).map(|p| p.join(".cache/weight-digests-v1"));
        hash_with(path, root.as_deref(), hash_reader)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        struct Temp(PathBuf);
        impl Temp {
            fn new() -> Self {
                let base = PathBuf::from(std::env::var_os("TMPDIR").expect("source main env.sh"));
                let p = base.join(format!("weight-digest-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
                fs::create_dir(&p).unwrap(); Self(p)
            }
            fn weights(&self) -> PathBuf { self.0.join("weights") }
            fn cache(&self) -> PathBuf { self.0.join("cache") }
            fn record(&self) -> PathBuf { fs::read_dir(self.cache()).unwrap().next().unwrap().unwrap().path() }
        }
        impl Drop for Temp { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }
        #[test]
        fn cold_hash_is_strong_and_hit_does_not_read_contents() {
            let t = Temp::new(); fs::write(t.weights(), b"abc").unwrap();
            let expected = hash_bytes(b"abc").unwrap();
            assert_eq!(hex(&expected), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
            assert_eq!(hash_with(&t.weights(), Some(&t.cache()), hash_reader).unwrap(), expected);
            assert_eq!(hash_with(&t.weights(), Some(&t.cache()), |_| panic!("warm cache read content")).unwrap(), expected);
        }
        #[test]
        fn same_length_edit_with_restored_mtime_and_replacement_miss() {
            let t = Temp::new(); fs::write(t.weights(), b"abc").unwrap();
            let old = hash_with(&t.weights(), Some(&t.cache()), hash_reader).unwrap();
            let mtime = fs::metadata(t.weights()).unwrap().modified().unwrap();
            // Restoring mtime cannot restore ctime on the supported Linux filesystem.
            fs::write(t.weights(), b"xyz").unwrap();
            File::options().write(true).open(t.weights()).unwrap().set_times(std::fs::FileTimes::new().set_modified(mtime)).unwrap();
            let new = hash_with(&t.weights(), Some(&t.cache()), hash_reader).unwrap();
            assert_ne!(old, new); assert_eq!(new, hash_bytes(b"xyz").unwrap());
            fs::write(t.0.join("replacement"), b"def").unwrap();
            fs::rename(t.0.join("replacement"), t.weights()).unwrap();
            assert_eq!(hash_with(&t.weights(), Some(&t.cache()), hash_reader).unwrap(), hash_bytes(b"def").unwrap());
        }
        #[test]
        fn corrupt_or_truncated_record_falls_back_and_repairs() {
            let t = Temp::new(); fs::write(t.weights(), b"abc").unwrap();
            let expected = hash_with(&t.weights(), Some(&t.cache()), hash_reader).unwrap();
            let record = t.record(); let good = fs::read(&record).unwrap();
            for bad in [vec![], good[..80].to_vec(), vec![0; 1000], {
                let mut b=good.clone(); b[45] ^= 1; b
            }] {
                fs::write(&record, bad).unwrap();
                let mut called = false;
                assert_eq!(hash_with(&t.weights(), Some(&t.cache()), |f| { called=true; hash_reader(f) }).unwrap(), expected);
                assert!(called); assert_eq!(fs::read(&record).unwrap(), good);
            }
        }
        #[test]
        fn mutation_or_replacement_during_hash_never_publishes() {
            let t = Temp::new(); fs::write(t.weights(), b"abc").unwrap();
            let result=hash_with(&t.weights(), Some(&t.cache()), |f| {
                let d=hash_reader(f)?; fs::write(t.weights(), b"changed").unwrap(); Ok(d)
            });
            assert!(result.unwrap_err().contains("WEIGHTS_CHANGED"));
            assert_eq!(fs::read_dir(t.cache()).unwrap().count(), 0);
            let result=hash_with(&t.weights(), Some(&t.cache()), |f| {
                let d=hash_reader(f)?; fs::write(t.0.join("new"), b"changed").unwrap();
                fs::rename(t.0.join("new"),t.weights()).unwrap(); Ok(d)
            });
            assert!(result.unwrap_err().contains("WEIGHTS_CHANGED"));
            assert_eq!(fs::read_dir(t.cache()).unwrap().count(), 0);
        }
        #[test]
        fn concurrent_publishers_leave_one_complete_record() {
            let t=Temp::new();fs::write(t.weights(),b"concurrent").unwrap();
            let barrier=std::sync::Arc::new(std::sync::Barrier::new(4));
            let threads:Vec<_>=(0..4).map(|_| { let p=t.weights();let c=t.cache();let b=barrier.clone();
                std::thread::spawn(move || hash_with(&p,Some(&c),|f| { b.wait();hash_reader(f) }).unwrap()) }).collect();
            let expected=hash_bytes(b"concurrent").unwrap();
            for thread in threads {assert_eq!(thread.join().unwrap(),expected);}
            assert_eq!(fs::read_dir(t.cache()).unwrap().count(),1);
            assert_eq!(hash_with(&t.weights(),Some(&t.cache()),|_|panic!("no published hit")).unwrap(),expected);
        }
        #[test]
        fn unavailable_or_symlinked_cache_is_optional() {
            let t=Temp::new();fs::write(t.weights(),b"abc").unwrap();fs::write(t.cache(),b"not directory").unwrap();
            let expected=hash_bytes(b"abc").unwrap();
            assert_eq!(hash_with(&t.weights(),Some(&t.cache()),hash_reader).unwrap(),expected);
            fs::remove_file(t.cache()).unwrap();fs::create_dir(t.0.join("other")).unwrap();
            std::os::unix::fs::symlink(t.0.join("other"),t.cache()).unwrap();
            assert_eq!(hash_with(&t.weights(),Some(&t.cache()),hash_reader).unwrap(),expected);
            assert_eq!(fs::read_dir(t.0.join("other")).unwrap().count(),0);
            assert_eq!(hash_with(&t.weights(),None,hash_reader).unwrap(),expected);
        }
    }
}

pub(crate) fn computation_identity(
    snapshot: &Path,
    modes: crate::fwd::Modes,
) -> Result<Identity, String> {
    Ok(Identity {
        weights: weight_digest_cache::hash(&snapshot.join("model-00001-of-00001.safetensors"))?,
        config: hash_file(&snapshot.join("config.json"))?,
        modes: mode_bits(modes),
        computation: hash_parts(&[
            b"inkling-target-image-computation-v1",
            crate::engine::CUBIN,
            crate::engine::DECODE_CUBIN,
            crate::engine::ATTN_CUBIN,
            include_bytes!("fwd.rs"),
            include_bytes!("model.rs"),
            include_bytes!("engine.rs"),
            include_bytes!("kv.rs"),
            include_bytes!("kv/image.rs"),
            include_bytes!("session.rs"),
            include_bytes!("residency.rs"),
            include_bytes!("session_image.rs"),
            include_bytes!("loader.rs"),
            include_bytes!("mem.rs"),
            include_bytes!("cuda.rs"),
            include_bytes!("arena.rs"),
            include_bytes!("safetensors.rs"),
            include_bytes!("lib.rs"),
        ])?,
    })
}

struct Encoder(Vec<u8>);
impl Encoder {
    fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    fn u32(&mut self, x: u32) {
        self.0.extend(x.to_le_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.0.extend(x.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0.extend(b);
    }
    fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.bytes(s.as_bytes());
    }
}
struct Decoder<'a> {
    b: &'a [u8],
    off: usize,
}
impl<'a> Decoder<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.off.checked_add(n).ok_or("metadata offset overflow")?;
        let b = self
            .b
            .get(self.off..end)
            .ok_or("CORRUPT_CHECKPOINT: short manifest")?;
        self.off = end;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn count(&mut self, max: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > max {
            return Err("CORRUPT_CHECKPOINT: metadata count exceeds bound".into());
        }
        Ok(n)
    }
    fn digest(&mut self) -> Result<Digest, String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.count(64)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "bad metadata string".into())
    }
    fn dtype(&mut self) -> Result<Dtype, String> {
        match self.u8()? {
            0 => Ok(Dtype::Fp8),
            1 => Ok(Dtype::Bf16),
            _ => Err("unknown image dtype".into()),
        }
    }
    fn extent_format(&mut self, schema: u32) -> Result<ExtentFormat, String> {
        match self.u8()? {
            0 => Ok(ExtentFormat::Fp8),
            1 => Ok(ExtentFormat::Bf16),
            2 if schema == PACKED_SCHEMA => Ok(ExtentFormat::Nvfp4),
            _ => Err("CORRUPT_CHECKPOINT: unsupported image extent format".into()),
        }
    }
}
impl Manifest {
    fn validate(&self) -> Result<(), String> {
        self.state.validate()?;
        let n = self.state.n;
        if self.identity.modes > 63
            || self.revision == u64::MAX
            || self.token_count > crate::kv::image::LIMIT
            || self.token_count < n
            || self.token_count > n + 1
            || (n == 0 && self.token_count != 0)
            || self.records.len() != self.state.records()
        {
            return Err("CORRUPT_CHECKPOINT: session metadata mismatch".into());
        }
        for (i, r) in self.records.iter().enumerate() {
            if r.bytes != self.state.record_bytes(i)? {
                return Err("CORRUPT_CHECKPOINT: payload byte count mismatch".into());
            }
        }
        Ok(())
    }
    fn encode(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let mut e = Encoder(Vec::new());
        e.bytes(MAGIC);
        // Raw-only manifests preserve the original wire format byte-for-byte.
        // Identity checks remain strict: wire compatibility never bypasses a
        // different computation/configuration digest.
        let schema = if self.state.has_packed() {
            PACKED_SCHEMA
        } else {
            RAW_SCHEMA
        };
        e.u32(schema);
        for h in [
            &self.identity.weights,
            &self.identity.config,
            &self.identity.computation,
        ] {
            e.bytes(h);
        }
        e.u8(self.identity.modes);
        for n in [
            self.revision,
            self.token_count,
            self.state.n,
            self.state.epoch,
            self.state.e,
        ] {
            e.u64(n);
        }
        e.bytes(&self.tokens_sha);
        e.u32(self.state.streams);
        e.u64(self.state.row_elems);
        e.u8(self.state.dtype_new.code());
        e.u32(self.state.extents.len() as u32);
        for x in &self.state.extents {
            e.u8(x.dtype.code());
            e.u64(x.rows);
            if schema == PACKED_SCHEMA {
                e.u64(x.row_bytes);
            }
        }
        e.u32(self.state.rings.len() as u32);
        for r in &self.state.rings {
            e.string(&r.name);
            e.u32(r.keep);
            e.u32(r.extra);
            e.u32(r.tile);
            e.u32(r.row_bytes.len() as u32);
            for &n in &r.row_bytes {
                e.u64(n);
            }
            e.u32(r.tags.len() as u32);
            for &(pos, ep) in &r.tags {
                e.u64(pos);
                e.u64(ep);
            }
        }
        e.u32(self.records.len() as u32);
        for r in &self.records {
            e.u64(r.bytes);
            e.bytes(&r.sha);
        }
        if e.0.len() + 32 > MAX_MANIFEST {
            return Err("manifest too large".into());
        }
        let h = hash_bytes(&e.0)?;
        e.bytes(&h);
        Ok(e.0)
    }
    fn decode(b: &[u8]) -> Result<Self, String> {
        if b.len() < 32 || b.len() > MAX_MANIFEST {
            return Err("CORRUPT_CHECKPOINT: manifest size".into());
        }
        let (body, checksum) = b.split_at(b.len() - 32);
        if hash_bytes(body)?.as_slice() != checksum {
            return Err("CORRUPT_CHECKPOINT: manifest checksum".into());
        }
        let mut d = Decoder { b: body, off: 0 };
        if d.take(8)? != MAGIC {
            return Err("INCOMPATIBLE_STATE: image schema".into());
        }
        let schema = d.u32()?;
        if schema != RAW_SCHEMA && schema != PACKED_SCHEMA {
            return Err("INCOMPATIBLE_STATE: image schema".into());
        }
        let identity = Identity {
            weights: d.digest()?,
            config: d.digest()?,
            computation: d.digest()?,
            modes: d.u8()?,
        };
        let revision = d.u64()?;
        let token_count = d.u64()?;
        let n = d.u64()?;
        let epoch = d.u64()?;
        let e = d.u64()?;
        let tokens_sha = d.digest()?;
        let streams = d.u32()?;
        let row_elems = d.u64()?;
        let dtype_new = d.dtype()?;
        let mut extents = Vec::new();
        for _ in 0..d.count(4096)? {
            let dtype = d.extent_format(schema)?;
            let rows = d.u64()?;
            let row_bytes = if schema == PACKED_SCHEMA {
                d.u64()?
            } else {
                // v1 has no row-byte field, and rejects dtype code2 above.
                row_elems
                    .checked_mul(match dtype {
                        ExtentFormat::Fp8 => 1,
                        ExtentFormat::Bf16 => 2,
                        ExtentFormat::Nvfp4 | ExtentFormat::Fp8KNv4V | ExtentFormat::Fp8KS0 | ExtentFormat::JointFp8 => unreachable!("v1 decoder refuses packed"),
                    })
                    .ok_or("CORRUPT_CHECKPOINT: legacy row byte overflow")?
            };
            extents.push(ExtentDesc {
                dtype,
                rows,
                row_bytes,
            });
        }
        let mut rings = Vec::new();
        for _ in 0..d.count(3)? {
            let name = d.string()?;
            let keep = d.u32()?;
            let extra = d.u32()?;
            let tile = d.u32()?;
            let mut row_bytes = Vec::new();
            for _ in 0..d.count(256)? {
                row_bytes.push(d.u64()?);
            }
            let mut tags = Vec::new();
            for _ in 0..d.count(65536)? {
                tags.push((d.u64()?, d.u64()?));
            }
            rings.push(RingDesc {
                name,
                keep,
                extra,
                tile,
                row_bytes,
                tags,
            });
        }
        let mut records = Vec::new();
        for _ in 0..d.count(4099)? {
            records.push(Record {
                bytes: d.u64()?,
                sha: d.digest()?,
            });
        }
        if d.off != body.len() {
            return Err("CORRUPT_CHECKPOINT: trailing manifest bytes".into());
        }
        let m = Self {
            identity,
            state: StateDesc {
                n,
                epoch,
                e,
                streams,
                row_elems,
                dtype_new,
                extents,
                rings,
            },
            revision,
            token_count,
            tokens_sha,
            records,
        };
        m.validate()?;
        Ok(m)
    }
}
fn validate_spans(spans: &[Span], expected: u64) -> Result<(), String> {
    let mut total = 0u64;
    for s in spans {
        s.loc
            .off
            .checked_add(s.bytes)
            .ok_or("payload address overflow")?;
        total = total
            .checked_add(s.bytes)
            .ok_or("payload length overflow")?;
    }
    if total != expected {
        return Err("payload spans do not cover declared record".into());
    }
    Ok(())
}
fn new_file(path: &Path) -> Result<File, String> {
    io(OpenOptions::new().write(true).create_new(true).open(path))
}
fn regular_file(path: &Path) -> Result<File, String> {
    // Linux: O_NOFOLLOW rejects symlinks; O_NONBLOCK prevents a FIFO open from blocking before fstat.
    use std::os::unix::fs::OpenOptionsExt;
    let f = io(OpenOptions::new()
        .read(true)
        .custom_flags(0x20000 | 0x800)
        .open(path))?;
    if !io(f.metadata())?.is_file() {
        return Err("image payload is not a regular file".into());
    }
    Ok(f)
}
pub(crate) fn image_path(path: &Path, fresh: bool) -> Result<PathBuf, String> {
    let ws =
        io(PathBuf::from(std::env::var("WS").map_err(|_| "source main env.sh")?).canonicalize())?;
    let root = ws.join(".cache/artifacts");
    let parent = io(path.parent().ok_or("image parent missing")?.canonicalize())?;
    if !parent.starts_with(&root) {
        return Err("image must be under workspace .cache/artifacts".into());
    }
    let name = path.file_name().ok_or("image name missing")?;
    let p = parent.join(name);
    if fresh {
        if p.exists() {
            return Err("image output must be fresh".into());
        }
    } else {
        if io(fs::symlink_metadata(&p))?.file_type().is_symlink() {
            return Err("image directory cannot be a symlink".into());
        }
        if !io(p.metadata())?.is_dir() {
            return Err("image path is not a directory".into());
        }
    }
    Ok(p)
}

/// Caller holds a quiescent Engine for the entire operation. read_failed marks device errors.
pub(crate) fn save<M: Mem>(
    path: &Path,
    identity: Identity,
    tokens: &[u32],
    revision: u64,
    state: StateDesc,
    spans: &[Vec<Span>],
    mem: &mut M,
    read_failed: &mut bool,
    buffer: &mut [u8],
) -> Result<ImageReceipt, String> {
    save_with_buffer(
        path,
        identity,
        tokens,
        revision,
        state,
        spans,
        mem,
        read_failed,
        buffer,
    )
}
#[cfg(test)]
fn save_buffered<M: Mem>(
    path: &Path,
    identity: Identity,
    tokens: &[u32],
    revision: u64,
    state: StateDesc,
    spans: &[Vec<Span>],
    mem: &mut M,
    read_failed: &mut bool,
    buffer_bytes: usize,
) -> Result<ImageReceipt, String> {
    let mut buffer = vec![0; buffer_bytes];
    save_with_buffer(
        path,
        identity,
        tokens,
        revision,
        state,
        spans,
        mem,
        read_failed,
        &mut buffer,
    )
}
fn save_with_buffer<M: Mem>(
    path: &Path,
    identity: Identity,
    tokens: &[u32],
    revision: u64,
    state: StateDesc,
    spans: &[Vec<Span>],
    mem: &mut M,
    read_failed: &mut bool,
    buffer: &mut [u8],
) -> Result<ImageReceipt, String> {
    if spans.len() != state.records() { return Err("payload count mismatch".into()); }
    for (i, record) in spans.iter().enumerate() {
        validate_spans(record, state.record_bytes(i)?)?;
    }
    save_records(path, identity, tokens, revision, state, buffer.len(), |i, emit| {
        stream_spans(mem, &spans[i], buffer, read_failed, emit)
    })
}

fn stream_spans<M: Mem>(
    mem: &mut M, regions: &[Span], buffer: &mut [u8], read_failed: &mut bool,
    emit: &mut dyn FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    for span in regions {
        let mut done = 0;
        while done < span.bytes {
            let n = (span.bytes - done).min(buffer.len() as u64) as usize;
            if let Err(e) = mem.read(span.loc.add(done), &mut buffer[..n]) {
                *read_failed = true;
                return Err(e);
            }
            emit(&buffer[..n])?;
            done += n as u64;
        }
    }
    Ok(())
}

pub(crate) fn save_joint<M: Mem>(
    path: &Path, identity: Identity, tokens: &[u32], revision: u64, state: StateDesc,
    kv: &mut crate::kv::KvManager<M>, read_failed: &mut bool, buffer: &mut [u8],
) -> Result<ImageReceipt, String> {
    let records = (0..state.records()).map(|i| {
        if kv.kinds[0].log.get(i).is_some_and(|h| h.ext.dtype == ExtentFormat::JointFp8) {
            Ok(None)
        } else {
            let spans = kv.image_export_spans(&state, i)?;
            validate_spans(&spans, state.record_bytes(i)?)?;
            Ok(Some(spans))
        }
    }).collect::<Result<Vec<_>, String>>()?;
    save_records(path, identity, tokens, revision, state, buffer.len(), |i, emit| {
        if let Some(regions) = &records[i] {
            stream_spans(&mut kv.mem, regions, buffer, read_failed, emit)
        } else {
            let raw = kv.joint_raw_extent(i).inspect_err(|_| *read_failed = true)?;
            emit(&raw)
        }
    })
}

fn save_records(
    path: &Path, identity: Identity, tokens: &[u32], revision: u64, state: StateDesc,
    buffer_bytes: usize,
    mut read: impl FnMut(usize, &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String>,
) -> Result<ImageReceipt, String> {
    if tokens.iter().any(|&t| t as usize >= crate::fwd::VOCAB)
        || buffer_bytes == 0
        || buffer_bytes > STREAM_BUFFER_BYTES
    {
        return Err("invalid tokens/I/O buffer".into());
    }
    let mut manifest = Manifest {
        identity,
        state,
        revision,
        token_count: tokens.len() as u64,
        tokens_sha: [0; 32],
        records: Vec::new(),
    };
    for i in 0..manifest.state.records() {
        manifest.records.push(Record {
            bytes: manifest.state.record_bytes(i)?,
            sha: [0; 32],
        });
    }
    manifest.validate()?;
    let path = image_path(path, true)?;
    io(fs::create_dir(&path))?;
    let mut tf = new_file(&path.join("tokens.u32"))?;
    let mut th = HashSink::new()?;
    for group in tokens.chunks(16384) {
        let bytes: Vec<u8> = group.iter().flat_map(|x| x.to_le_bytes()).collect();
        io(tf.write_all(&bytes))?;
        th.update(&bytes)?;
    }
    io(tf.sync_all())?;
    manifest.tokens_sha = th.finish()?;
    for i in 0..manifest.records.len() {
        let mut f = new_file(&path.join(manifest.state.record_name(i)))?;
        let mut hash = HashSink::new()?;
        let mut remaining = manifest.records[i].bytes;
        read(i, &mut |chunk| {
            remaining = remaining.checked_sub(chunk.len() as u64).ok_or("image payload too long")?;
            io(f.write_all(chunk))?;
            hash.update(chunk)
        })?;
        if remaining != 0 { return Err("image payload too short".into()); }
        io(f.sync_all())?;
        manifest.records[i].sha = hash.finish()?;
    }
    let raw = manifest.encode()?;
    let mut f = new_file(&path.join("manifest.partial"))?;
    io(f.write_all(&raw))?;
    io(f.sync_all())?;
    io(fs::rename(
        path.join("manifest.partial"),
        path.join("manifest.bin"),
    ))?;
    io(File::open(&path))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    io(File::open(path.parent().unwrap()))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    Ok(ImageReceipt {
        image_path: path,
        manifest_sha256: hex(&hash_bytes(&raw)?),
        token_log_len: tokens.len(),
        computed_len: manifest.state.n,
        pending_token_count: tokens.len() - manifest.state.n as usize,
        state_bytes: manifest.records.iter().map(|r| r.bytes).sum(),
        token_bytes: tokens.len() as u64 * 4,
        transformer_tokens: 0,
        head_recomputations: 0,
        slots_moved: 0,
        experts_evicted: 0,
        payload_bytes_read: 0,
        host_source_bytes_verified: 0,
        device_bytes_verified: 0,
        joint_sidecar_extents: 0,
        joint_sidecar_encoded_bytes: 0,
        joint_sidecar_allocated_bytes: 0,
        joint_sidecar_raw_equivalent_bytes: 0,
        joint_sidecar_misses: 0,
        weights_sha256: hex(&manifest.identity.weights),
        config_sha256: hex(&manifest.identity.config),
        computation_sha256: hex(&manifest.identity.computation),
        arithmetic_modes: manifest.identity.modes,
    })
}
pub(crate) fn validate(
    path: &Path,
    identity: &Identity,
    cfg: &KvConfig,
) -> Result<ValidatedImage, String> {
    let path = image_path(path, false)?;
    let mut f = regular_file(&path.join("manifest.bin"))?;
    if io(f.metadata())?.len() > MAX_MANIFEST as u64 {
        return Err("manifest size exceeds bound".into());
    }
    let raw = bounded_read(&mut f, MAX_MANIFEST as u64)?;
    let m = Manifest::decode(&raw)?;
    // Kernel/source hashes and arithmetic modes describe how the saved bytes
    // were produced; they are provenance, not a state ABI compatibility key.
    if m.identity.weights != identity.weights || m.identity.config != identity.config {
        return Err("INCOMPATIBLE_STATE: checkpoint/model configuration identity differs".into());
    }
    m.state.validate_for(cfg)?;
    if m.token_count > cfg.capacity {
        return Err("CAPACITY_EXCEEDED: pending log exceeds destination".into());
    }
    let mut tf = regular_file(&path.join("tokens.u32"))?;
    if io(tf.metadata())?.len() != m.token_count * 4 {
        return Err("token file length mismatch".into());
    }
    let b = bounded_read(&mut tf, m.token_count * 4)?;
    if b.len() as u64 != m.token_count * 4 || hash_bytes(&b)? != m.tokens_sha {
        return Err("token checksum mismatch".into());
    }
    let tokens = b
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect::<Vec<_>>();
    if tokens.iter().any(|&t| t as usize >= crate::fwd::VOCAB) {
        return Err("token outside vocabulary".into());
    }
    let checkpoint = checkpoint::open(&path, &raw, &m)?;
    let mut files = Vec::new();
    for (i, r) in m.records.iter().enumerate() {
        let (record_path, bytes) = checkpoint.as_ref()
            .and_then(|objects| objects.path(i))
            .unwrap_or_else(|| (path.join(m.state.record_name(i)), r.bytes));
        let f = regular_file(&record_path)?;
        if io(f.metadata())?.len() != bytes {
            return Err("CORRUPT_CHECKPOINT: payload length mismatch".into());
        }
        // No payload read here: load_record checks the exact buffers uploaded
        // to the still-private import allocation, before frontier publication.
        files.push(f);
    }
    let attempted = vec![false; files.len()];
    Ok(ValidatedImage {
        manifest: m,
        tokens,
        files,
        checkpoint,
        path,
        hash: hex(&hash_bytes(&raw)?),
        joint: joint_sidecar::Import::default(),
        attempted,
        payload_bytes_read: 0,
        host_source_bytes_verified: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::NoEviction,
        kv::image::tests::{config, filled, packed_desc, payloads},
        kvtest::new_cpu,
        mem::{CopyOp, CpuMem, Loc},
    };
    use std::{io::Seek, sync::atomic::{AtomicU64, Ordering}};
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static ID: AtomicU64 = AtomicU64::new(0);
            let root = PathBuf::from(std::env::var("WS").expect("source main env.sh"))
                .join(".cache/artifacts/session-images/cpu-tests");
            fs::create_dir_all(&root).unwrap();
            Self(root.join(format!(
                "{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            )))
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            if self.0.exists() {
                fs::remove_dir_all(&self.0).unwrap();
            }
        }
    }
    fn identity() -> Identity {
        Identity {
            weights: [1; 32],
            config: [2; 32],
            computation: [3; 32],
            modes: 63,
        }
    }
    fn metadata_fixture(state: StateDesc) -> Manifest {
        let records = (0..state.records())
            .map(|i| Record {
                bytes: state.record_bytes(i).unwrap(),
                sha: [5; 32],
            })
            .collect();
        Manifest {
            identity: identity(),
            revision: 31,
            token_count: state.n,
            state,
            tokens_sha: [4; 32],
            records,
        }
    }
    #[test]
    fn legacy_raw_manifest_wire_bytes_are_unchanged() {
        let m = metadata_fixture(filled(0).image_descriptor().unwrap());
        let raw = m.encode().unwrap();
        // Golden schema-1 encoding: revision31, empty target E8/2x4 BF16,
        // epoch1, the three small test rings, identity1/2/3 and hashes4/5.
        // This pins the wire layout independently of a new-writer round trip.
        assert_eq!(raw.len(), 513);
        assert_eq!(
            hex(&hash_bytes(&raw).unwrap()),
            "bd63ca35a699e91167af03aee1c9e64ff1cdd4a075a4ccec72048311632032cd"
        );
        assert_eq!(Manifest::decode(&raw).unwrap(), m);
        let nonempty = metadata_fixture(filled(9).image_descriptor().unwrap())
            .encode()
            .unwrap();
        assert_eq!(
            u32::from_le_bytes(nonempty[8..12].try_into().unwrap()),
            RAW_SCHEMA
        );
        let mut bad = nonempty;
        bad[198] = 2; // v1 first extent dtype cannot encode packed rows.
        let end = bad.len() - 32;
        let checksum = hash_bytes(&bad[..end]).unwrap();
        bad[end..].copy_from_slice(&checksum);
        assert!(Manifest::decode(&bad)
            .unwrap_err()
            .contains("extent format"));
    }
    #[test]
    fn packed_manifest_preserves_format_valid_rows_and_rejects_malformed_wire() {
        let m = metadata_fixture(packed_desc(8193));
        let raw = m.encode().unwrap();
        assert_eq!(
            u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            PACKED_SCHEMA
        );
        let decoded = Manifest::decode(&raw).unwrap();
        assert_eq!(decoded, m);
        assert_eq!(
            decoded
                .state
                .extents
                .iter()
                .map(|x| (x.dtype, x.rows, x.row_bytes))
                .collect::<Vec<_>>(),
            vec![
                (ExtentFormat::Nvfp4, 4096, 576),
                (ExtentFormat::Fp8, 4096, 1024),
                (ExtentFormat::Fp8, 1, 1024)
            ]
        );
        assert_eq!(
            decoded
                .records
                .iter()
                .take(3)
                .map(|x| x.bytes)
                .collect::<Vec<_>>(),
            vec![36 << 20, 64 << 20, 16 * 1024]
        );
        // Mutate authenticated metadata, then recompute its checksum: each must
        // fail semantic validation, not merely the outer SHA check.
        for (offset, bytes) in [
            (8, 3u32.to_le_bytes().to_vec()),      // unsupported schema
            (193, vec![2]),                        // packed is not a scalar append dtype
            (198, vec![3]),                        // unknown extent format
            (199, 4095u64.to_le_bytes().to_vec()), // short packed extent
            (207, 512u64.to_le_bytes().to_vec()),  // codes without scale bytes
            (224, 576u64.to_le_bytes().to_vec()),  // raw row mis-sized as packed
        ] {
            let mut bad = raw.clone();
            bad[offset..offset + bytes.len()].copy_from_slice(&bytes);
            let end = bad.len() - 32;
            let checksum = hash_bytes(&bad[..end]).unwrap();
            bad[end..].copy_from_slice(&checksum);
            assert!(
                Manifest::decode(&bad).is_err(),
                "accepted mutation at {offset}"
            );
        }
    }
    fn saved(n: u64, pending: bool) -> (Temp, crate::kv::KvManager<CpuMem>, Vec<u32>) {
        let p = Temp::new();
        let mut m = filled(n);
        let d = m.image_descriptor().unwrap();
        let spans = (0..d.records())
            .map(|i| m.image_export_spans(&d, i).unwrap())
            .collect::<Vec<_>>();
        let tokens = (0..n + u64::from(pending))
            .map(|x| x as u32)
            .collect::<Vec<_>>();
        let mut failed = false;
        let r = save_buffered(
            &p.0,
            identity(),
            &tokens,
            31,
            d,
            &spans,
            &mut m.mem,
            &mut failed,
            17,
        )
        .unwrap();
        assert!(!failed);
        assert_eq!(r.pending_token_count, usize::from(pending));
        assert_eq!(r.transformer_tokens, 0);
        (p, m, tokens)
    }
    #[test]
    fn framed_image_roundtrip_rebuilds_pending_and_displaced_state() {
        for (n, pending) in [
            (0, false),
            (1, false),
            (7, true),
            (8, false),
            (37, true),
            (64, false),
        ] {
            let (p, mut source, tokens) = saved(n, pending);
            let mut image = validate(&p.0, &identity(), &config()).unwrap();
            assert_eq!(image.tokens, tokens);
            assert_eq!(image.revision(), 31);
            let desc = source.image_descriptor().unwrap();
            assert_eq!(image.state(), &desc);
            let original = payloads(&mut source, &desc);
            let mut dst = new_cpu(config(), 4, 4096, 1);
            let _obstacle = dst.elastic.alloc_kv_no_moves(3, 1).unwrap().0;
            let mut owner = dst.image_import_begin(image.state().clone()).unwrap();
            while owner.allocated() < desc.extents.len() {
                dst.image_allocate_next(&mut owner, &mut NoEviction)
                    .unwrap();
            }
            dst.image_zero_unwritten(&owner).unwrap();
            let mut buffer = vec![0; 19];
            for i in 0..desc.records() {
                let spans = dst.image_import_spans(&owner, i).unwrap();
                image
                    .load_record(i, &spans, &mut dst.mem, &mut buffer)
                    .unwrap();
                image
                    .verify_record(i, &spans, &mut dst.mem, &mut buffer)
                    .unwrap();
            }
            assert_eq!(dst.n, 0);
            dst.image_publish(&mut owner).unwrap();
            assert_eq!(payloads(&mut dst, &desc), original);
            assert_eq!(dst.image_descriptor().unwrap(), desc);
        }
    }
    #[test]
    fn readback_detects_corrupted_import_before_frontier_publication() {
        let (p, _, _) = saved(9, false);
        let mut image = validate(&p.0, &identity(), &config()).unwrap();
        let mut dst = new_cpu(config(), 4, 4096, 1);
        let mut owner = dst.image_import_begin(image.state().clone()).unwrap();
        while owner.allocated() < owner.desc.extents.len() {
            dst.image_allocate_next(&mut owner, &mut NoEviction)
                .unwrap();
        }
        let spans = dst.image_import_spans(&owner, 0).unwrap();
        let mut b = vec![0; 13];
        image.load_record(0, &spans, &mut dst.mem, &mut b).unwrap();
        image
            .verify_record(0, &spans, &mut dst.mem, &mut b)
            .unwrap();
        dst.mem.dev[spans[0].loc.off as usize] ^= 1;
        assert!(image
            .verify_record(0, &spans, &mut dst.mem, &mut b)
            .is_err());
        assert_eq!(dst.n, 0);
    }
    #[test]
    fn single_pass_upload_checks_actual_source_without_device_reads() {
        let (p, mut source, _) = saved(37, true);
        let desc = source.image_descriptor().unwrap();
        let original = payloads(&mut source, &desc);
        let mut image = validate(&p.0, &identity(), &config()).unwrap();
        for file in &mut image.files {
            assert_eq!(file.stream_position().unwrap(), 0);
        }
        assert_eq!(image.receipt().payload_bytes_read, 0);
        let mut dst = new_cpu(config(), 4, 4096, 1);
        let mut owner = dst.image_import_begin(image.state().clone()).unwrap();
        while owner.allocated() < desc.extents.len() {
            dst.image_allocate_next(&mut owner, &mut NoEviction).unwrap();
        }
        dst.image_zero_unwritten(&owner).unwrap();
        let mut mem = ReadFailure {
            inner: std::mem::replace(&mut dst.mem, CpuMem::new(0, 0)),
            reads: 0,
            fail_at: 1,
        };
        for i in 0..desc.records() {
            let spans = dst.image_import_spans(&owner, i).unwrap();
            image.load_record(i, &spans, &mut mem, &mut [0; 19]).unwrap();
        }
        assert_eq!(mem.reads, 0);
        let receipt = image.receipt();
        assert_eq!(receipt.payload_bytes_read, receipt.state_bytes);
        assert_eq!(receipt.host_source_bytes_verified, receipt.state_bytes);
        assert_eq!(receipt.device_bytes_verified, 0);
        let spans = dst.image_import_spans(&owner, 0).unwrap();
        assert!(image.load_record(0, &spans, &mut mem, &mut [0; 19]).unwrap_err().contains("already attempted"));
        assert_eq!(image.receipt().payload_bytes_read, receipt.state_bytes);
        dst.mem = mem.inner;
        assert_eq!(dst.n, 0);
        dst.image_publish(&mut owner).unwrap();
        assert_eq!(payloads(&mut dst, &desc), original);
    }
    #[test]
    fn saved_arithmetic_is_provenance_but_weights_config_and_geometry_are_identity() {
        let (p, _, _) = saved(9, false);
        let mut destination = identity();
        destination.computation = [17; 32];
        destination.modes = 0;
        let image = validate(&p.0, &destination, &config()).unwrap();
        assert_eq!(image.receipt().computation_sha256, hex(&identity().computation));
        assert_eq!(image.receipt().arithmetic_modes, identity().modes);
        destination.weights[0] ^= 1;
        assert!(validate(&p.0, &destination, &config()).is_err());
        destination = identity();
        destination.config[0] ^= 1;
        assert!(validate(&p.0, &destination, &config()).is_err());
        let mut cfg = config();
        cfg.kinds[0].global.as_mut().unwrap().row_elems += 1;
        assert!(validate(&p.0, &identity(), &cfg).is_err());
    }
    #[test]
    fn corrupt_identity_payload_and_changed_validated_files_are_rejected() {
        let (p, _, _) = saved(37, true);
        let mut wrong = identity();
        wrong.weights[0] ^= 1;
        assert!(validate(&p.0, &wrong, &config()).is_err());
        wrong = identity();
        wrong.computation[0] ^= 1;
        assert!(validate(&p.0, &wrong, &config()).is_ok());
        let mut too_small = config();
        too_small.capacity = 37;
        assert!(validate(&p.0, &identity(), &too_small).is_err());
        let mut image = validate(&p.0, &identity(), &config()).unwrap();
        let file = p.0.join("extent-000000.bin");
        let mut bytes = fs::read(&file).unwrap();
        bytes[3] ^= 1;
        fs::write(&file, &bytes).unwrap();
        // Payload contents are intentionally not read before allocation. Both
        // an already-open image and a fresh validation reject them on upload.
        assert!(validate(&p.0, &identity(), &config()).is_ok());
        let mut dst = new_cpu(config(), 4, 4096, 1);
        let mut owner = dst.image_import_begin(image.state().clone()).unwrap();
        while owner.allocated() < image.state().extents.len() {
            dst.image_allocate_next(&mut owner, &mut NoEviction)
                .unwrap();
        }
        dst.image_zero_unwritten(&owner).unwrap();
        let spans = dst.image_import_spans(&owner, 0).unwrap();
        assert!(image
            .load_record(0, &spans, &mut dst.mem, &mut [0; 13])
            .is_err());
        assert_eq!(dst.n, 0);
        assert!(!owner.publication_started);
        assert_eq!(image.receipt().host_source_bytes_verified, 0);
        assert!(image.receipt().payload_bytes_read > 0);
        dst.image_abort_empty().unwrap();
        drop(owner);
        assert_eq!(dst.elastic.stats().kv_used, 0);
    }
    #[test]
    fn manifest_framing_has_no_ambiguous_counts_or_trailing_fields() {
        let (p, _, _) = saved(9, false);
        let raw = fs::read(p.0.join("manifest.bin")).unwrap();
        let m = Manifest::decode(&raw).unwrap();
        assert_eq!(Manifest::decode(&m.encode().unwrap()).unwrap(), m);
        for n in [0, 1, 8, 32, raw.len() - 1] {
            assert!(Manifest::decode(&raw[..n]).is_err());
        }
        let mut bad = raw.clone();
        bad[20] ^= 1;
        assert!(Manifest::decode(&bad).is_err());
        let mut body = raw[..raw.len() - 32].to_vec();
        body.push(0);
        let digest = hash_bytes(&body).unwrap();
        body.extend(digest);
        assert!(Manifest::decode(&body).is_err());
        let mut bad = m.clone();
        bad.token_count = bad.state.n + 2;
        assert!(bad.encode().is_err());
        let mut bad = m.clone();
        bad.records[0].bytes += 1;
        assert!(bad.encode().is_err());
        let mut bad = m;
        bad.state.rings[0].row_bytes[0] = u64::MAX;
        assert!(bad.encode().is_err());
        assert_eq!(
            hex(&hash_bytes(b"abc").unwrap()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
    struct ReadFailure {
        inner: CpuMem,
        reads: usize,
        fail_at: usize,
    }
    impl Mem for ReadFailure {
        fn dev_base(&self) -> u64 {
            0
        }
        fn copy(&mut self, o: &[CopyOp]) -> Result<(), String> {
            self.inner.copy(o)
        }
        fn write(&mut self, l: Loc, b: &[u8]) -> Result<(), String> {
            self.inner.write(l, b)
        }
        fn zero(&mut self, l: Loc, n: u64) -> Result<(), String> {
            self.inner.zero(l, n)
        }
        fn read(&mut self, l: Loc, b: &mut [u8]) -> Result<(), String> {
            self.reads += 1;
            if self.reads == self.fail_at {
                Err("injected device read failure".into())
            } else {
                self.inner.read(l, b)
            }
        }
    }
    #[test]
    fn failed_save_never_publishes_manifest_and_preserves_source() {
        let m = filled(37);
        let d = m.image_descriptor().unwrap();
        let spans = (0..d.records())
            .map(|i| m.image_export_spans(&d, i).unwrap())
            .collect::<Vec<_>>();
        let before = m.mem.dev.clone();
        let mut mem = ReadFailure {
            inner: m.mem,
            reads: 0,
            fail_at: 3,
        };
        let p = Temp::new();
        let mut failed = false;
        assert!(save_buffered(
            &p.0,
            identity(),
            &(0..37).collect::<Vec<_>>(),
            1,
            d,
            &spans,
            &mut mem,
            &mut failed,
            17
        )
        .is_err());
        assert!(failed);
        assert!(!p.0.join("manifest.bin").exists());
        assert_eq!(mem.inner.dev, before);
        assert!(validate(&p.0, &identity(), &config()).is_err());
    }
    #[test]
    fn growing_stream_is_bounded_and_fifo_is_rejected_without_a_writer() {
        struct Endless(usize);
        impl Read for Endless {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                self.0 += b.len();
                b.fill(0);
                Ok(b.len())
            }
        }
        let mut stream = Endless(0);
        assert!(bounded_read(&mut stream, 17).is_err());
        assert_eq!(stream.0, 18);
        let p = Temp::new();
        fs::create_dir(&p.0).unwrap();
        let fifo = p.0.join("payload");
        assert!(Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(regular_file(&fifo).is_err());
    }
    #[test]
    fn payload_symlinks_and_uncommitted_directories_are_not_images() {
        use std::os::unix::fs::symlink;
        let (p, _, _) = saved(9, false);
        let original = p.0.join("extent-000000.bin");
        let renamed = p.0.join("saved-owned-payload");
        fs::rename(&original, &renamed).unwrap();
        symlink(&renamed, &original).unwrap();
        assert!(validate(&p.0, &identity(), &config()).is_err());
        let empty = Temp::new();
        fs::create_dir(&empty.0).unwrap();
        assert!(validate(&empty.0, &identity(), &config()).is_err());
    }
}
