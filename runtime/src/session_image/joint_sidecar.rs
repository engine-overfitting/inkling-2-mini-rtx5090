//! Optional store for canonical raw images. A trusted builder authenticates the
//! original raw record and its lossless round trip. At mount, the raw FD and path
//! must still match that version, and the actual uploaded blob is hashed again.
//! The raw image format, path and failure semantics remain available on every miss.
use super::*;
use crate::kv::{image::ImportOwner, joint_kv_store::codec, KvManager};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicU64, Ordering};

const GEOMETRY: &str = "JSC1 JF2C1 4096 16 1024 2097152 2304";
const MAX_INDEX: u64 = 2 << 20;
const EXT: &str = "jf2c-v1";

#[derive(Clone, Debug, PartialEq, Eq)]
struct Stamp([i128; 7]);

impl Stamp {
    fn from(meta: fs::Metadata) -> Self {
        Self([
            meta.dev().into(),
            meta.ino().into(),
            meta.len().into(),
            meta.mtime().into(),
            meta.mtime_nsec().into(),
            meta.ctime().into(),
            meta.ctime_nsec().into(),
        ])
    }
    fn current(file: &File, path: &Path) -> Result<Self, String> {
        let a = Self::from(io(file.metadata())?);
        let named = io(fs::symlink_metadata(path))?;
        if !named.is_file() || a != Self::from(named) {
            return Err("canonical file was replaced".into());
        }
        Ok(a)
    }
}

#[derive(Clone)]
struct Entry {
    raw: Digest,
    packed: Digest,
    used: usize,
    stamp: Stamp,
}
struct Catalog {
    blobs: PathBuf,
    entries: BTreeMap<usize, Entry>,
    eligible: usize,
}
#[derive(Default)]
pub(super) struct Import {
    catalog: Option<Catalog>,
    uploaded: BTreeSet<usize>,
    pub(super) hits: u64,
    pub(super) encoded: u64,
    pub(super) allocated: u64,
    pub(super) misses: u64,
}

/// A verified, bounded buffer, privately owned until the Engine applies its
/// boundary move and asks to upload it. Construction is restricted to this module.
pub(crate) struct JointPayload {
    pub(crate) index: usize,
    raw: Digest,
    image: Digest,
    used: usize,
    data: Vec<u8>,
}
impl JointPayload {
    pub(super) fn from_checkpoint(
        index: usize,
        image: Digest,
        raw: Digest,
        used: usize,
        data: Vec<u8>,
    ) -> Self {
        Self {
            index,
            raw,
            image,
            used,
            data,
        }
    }
    pub(crate) fn allocated(&self) -> usize {
        self.data.len()
    }
}

fn eligible(d: &StateDesc, near: u32) -> Result<usize, String> {
    if near < 2
        || d.e != 4096
        || d.streams != 8
        || d.row_elems != 1024
        || d.dtype_new != Dtype::Fp8
        || d.extents.iter().any(|x| x.dtype != ExtentFormat::Fp8)
    {
        return Err("unsupported canonical joint geometry".into());
    }
    let rollback = d
        .rings
        .iter()
        .map(|r| u64::from(r.extra))
        .min()
        .ok_or("no target rollback rings")?;
    Ok((d.n.saturating_sub(d.e * u64::from(near) + rollback) / d.e) as usize)
}

fn read_padded(path: &Path, expected: Option<usize>) -> Result<(Vec<u8>, usize), String> {
    let mut f = regular_file(path)?;
    let used = io(f.metadata())?.len();
    if used < 256
        || used > (codec::RAW_BYTES - codec::QUANTUM) as u64
        || expected.is_some_and(|n| n as u64 != used)
    {
        return Err("invalid sidecar blob length".into());
    }
    let used = used as usize;
    let mut data = vec![0; used.next_multiple_of(codec::QUANTUM)];
    io(f.read_exact(&mut data[..used]))?;
    let mut extra = [0; 1];
    if io(f.read(&mut extra))? != 0 || codec::validate(&data)? != used {
        return Err("invalid joint wire length".into());
    }
    Ok((data, used))
}

fn catalog(root: &Path, image_hash: &str, m: &Manifest, near: u32) -> Result<Catalog, String> {
    let eligible = eligible(&m.state, near)?;
    let mut file = regular_file(&root.join(format!("{image_hash}.{EXT}")))?;
    let bytes = bounded_read(&mut file, MAX_INDEX)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "invalid sidecar index text")?;
    let (body, tail) = text
        .rsplit_once("SHA256 ")
        .ok_or("sidecar metadata missing checksum")?;
    if tail.strip_suffix('\n').ok_or("incomplete sidecar")? != hex(&hash_bytes(body.as_bytes())?) {
        return Err("sidecar metadata checksum mismatch".into());
    }
    let mut lines = body.lines();
    if lines.next() != Some(format!("{GEOMETRY} {image_hash}").as_str()) {
        return Err("sidecar codec, geometry or image mismatch".into());
    }
    let mut entries = BTreeMap::new();
    for line in lines {
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        if fields.len() != 12 || fields[0] != "P" {
            return Err("invalid sidecar record".into());
        }
        let index: usize = fields[1].parse().map_err(|_| "invalid sidecar index")?;
        let e = m
            .state
            .extents
            .get(index)
            .ok_or("sidecar index outside canonical image")?;
        let raw = parse_digest(fields[2])?;
        let packed = parse_digest(fields[3])?;
        let used: usize = fields[4]
            .parse()
            .map_err(|_| "invalid sidecar byte count")?;
        if raw != m.records[index].sha
            || e.rows != 4096
            || e.dtype != ExtentFormat::Fp8
            || e.row_bytes != 1024
            || m.records[index].bytes != codec::RAW_BYTES as u64
            || !(256..=codec::RAW_BYTES - codec::QUANTUM).contains(&used)
        {
            return Err("sidecar record does not identify a complete original FP8 extent".into());
        }
        let mut stamp = [0; 7];
        for (v, s) in stamp.iter_mut().zip(&fields[5..]) {
            *v = s.parse().map_err(|_| "invalid sidecar source stamp")?;
        }
        if stamp[2] != codec::RAW_BYTES as i128
            || entries
                .insert(
                    index,
                    Entry {
                        raw,
                        packed,
                        used,
                        stamp: Stamp(stamp),
                    },
                )
                .is_some()
        {
            return Err("invalid/duplicate sidecar record".into());
        }
    }
    Ok(Catalog {
        blobs: root.join("blobs"),
        entries,
        eligible,
    })
}

impl ValidatedImage {
    pub(crate) fn open_joint_sidecar(&mut self, root: &Path, near_extents: u32) -> bool {
        if self.attempted.iter().any(|&a| a) {
            return false;
        }
        if self.is_checkpoint() {
            return true;
        }
        self.joint.catalog = catalog(root, &self.hash, &self.manifest, near_extents).ok();
        self.joint.catalog.is_some()
    }
    pub(crate) fn joint_payload(&mut self, index: usize) -> Option<JointPayload> {
        if self.is_checkpoint() {
            return self.checkpoint_joint_payload(index).ok().flatten();
        }
        let catalog = self.joint.catalog.as_ref()?;
        if index >= catalog.eligible || self.attempted.get(index) != Some(&false) {
            return None;
        }
        let loaded = (|| -> Result<JointPayload, String> {
            let e = catalog.entries.get(&index).ok_or("raw extent")?;
            let path = self.path.join(self.manifest.state.record_name(index));
            let raw = &self.files[index];
            if Stamp::current(raw, &path)? != e.stamp {
                return Err("raw source stamp changed".into());
            }
            let (data, used) = read_padded(
                &catalog.blobs.join(format!("{}.f2c", hex(&e.packed))),
                Some(e.used),
            )?;
            if hash_bytes(&data[..used])? != e.packed || Stamp::current(raw, &path)? != e.stamp {
                return Err("packed digest or original file changed".into());
            }
            Ok(JointPayload {
                index,
                image: parse_digest(&self.hash)?,
                raw: e.raw,
                used,
                data,
            })
        })();
        match loaded {
            Ok(p) => Some(p),
            Err(_) => {
                self.joint.misses += 1;
                None
            }
        }
    }
    #[cfg(feature = "placement-bench")]
    pub(super) fn checked_catalog_refs(
        &self,
    ) -> Result<std::collections::BTreeMap<usize, immutable::Blob>, String> {
        let c = self
            .joint
            .catalog
            .as_ref()
            .ok_or("missing authenticated native sidecar")?;
        c.entries
            .iter()
            .map(|(&i, e)| {
                let path = self.path.join(self.manifest.state.record_name(i));
                if Stamp::current(&self.files[i], &path)? != e.stamp {
                    return Err("stale canonical source".into());
                }
                Ok((
                    i,
                    immutable::Blob {
                        raw: e.raw,
                        stored: e.packed,
                        used: e.used as u64,
                        packed: true,
                    },
                ))
            })
            .collect()
    }
    pub(crate) fn immutable_store_root(&self) -> Option<&Path> {
        self.checkpoint
            .as_ref()
            .map(|o| o.store.as_path())
            .or_else(|| self.joint.catalog.as_ref().and_then(|c| c.blobs.parent()))
    }
    /// Call only after the complete target import and private owner publish succeeded.
    pub(crate) fn imported_immutable(&self) -> Vec<(usize, immutable::Blob)> {
        if let Some(objects) = self.checkpoint.as_ref() {
            return objects
                .refs
                .iter()
                .filter(|(i, _)| self.attempted.get(**i) == Some(&true))
                .map(|(i, b)| (*i, b.clone()))
                .collect();
        }
        let Some(catalog) = self.joint.catalog.as_ref() else {
            return Vec::new();
        };
        self.joint
            .uploaded
            .iter()
            .filter_map(|i| {
                catalog.entries.get(i).map(|e| {
                    (
                        *i,
                        immutable::Blob {
                            raw: e.raw,
                            stored: e.packed,
                            used: e.used as u64,
                            packed: true,
                        },
                    )
                })
            })
            .collect()
    }
    pub(crate) fn upload_joint<M: Mem>(
        &mut self,
        kv: &mut KvManager<M>,
        owner: &ImportOwner,
        p: JointPayload,
    ) -> Result<(), String> {
        if self.attempted.get(p.index) != Some(&false)
            || self.manifest.records[p.index].sha != p.raw
            || p.image != parse_digest(&self.hash)?
        {
            return Err("joint upload does not belong to this pending image record".into());
        }
        let (dst, bytes) = kv.image_joint_dest(owner, p.index)?;
        if bytes != p.data.len() as u64 {
            return Err("joint private allocation size mismatch".into());
        }
        self.attempted[p.index] = true;
        kv.mem.write(dst, &p.data)?;
        self.payload_bytes_read += p.used as u64;
        self.host_source_bytes_verified += p.used as u64;
        self.joint.hits += 1;
        self.joint.encoded += p.used as u64;
        self.joint.allocated += bytes;
        self.joint.uploaded.insert(p.index);
        Ok(())
    }
    pub(crate) fn load_import_record<M: Mem>(
        &mut self,
        kv: &mut KvManager<M>,
        owner: &ImportOwner,
        index: usize,
        buffer: &mut [u8],
    ) -> Result<(), String> {
        if self.joint.uploaded.contains(&index) {
            kv.image_joint_dest(owner, index)?;
            return Ok(());
        }
        let spans = kv.image_import_spans(owner, index)?;
        self.load_record(index, &spans, &mut kv.mem, buffer)
    }
}

struct Temp(PathBuf);
impl Temp {
    fn for_target(p: &Path) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(p.with_extension(format!(
            "tmp-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn publish(path: &Path, bytes: &[u8], seed: Option<&Path>) -> Result<bool, String> {
    let tmp = Temp::for_target(path);
    let linked = seed.is_some_and(|p| fs::hard_link(p, &tmp.0).is_ok());
    if !linked {
        let mut out = new_file(&tmp.0)?;
        io(out.write_all(bytes))?;
        io(out.sync_all())?;
    } else {
        // The source may have been renamed/replaced between verification and link.
        let mut file = regular_file(&tmp.0)?;
        if io(file.metadata())?.len() != bytes.len() as u64
            || hash_reader(&mut file)? != hash_bytes(bytes)?
        {
            return Err("seed changed before hard-link publication".into());
        }
        io(file.sync_all())?;
    }
    io(fs::rename(&tmp.0, path))?;
    Ok(linked)
}

#[derive(Debug, Default)]
pub struct BuildReport {
    pub image_sha256: String,
    pub metadata_sha256: String,
    pub original_rows: u64,
    pub eligible: usize,
    pub packed: usize,
    pub fallback: usize,
    pub hardlinks: usize,
    pub existing_blobs: usize,
    pub encoded: usize,
    pub unique_written_bytes: u64,
    pub used_bytes: u64,
    pub allocated_bytes: u64,
}

/// Publish a complete per-image acceleration index only after every referenced
/// CAS object is durable. The canonical manifest and original payloads are read-only.
/// Optional seed files use the qualified unpadded JF2C wire format, named by raw SHA.
pub fn build(image: &Path, root: &Path, reuse: Option<&Path>) -> Result<BuildReport, String> {
    let image = image_path(image, false)?;
    let bytes = bounded_read(
        &mut regular_file(&image.join("manifest.bin"))?,
        MAX_MANIFEST as u64,
    )?;
    let m = Manifest::decode(&bytes)?;
    let h = hex(&hash_bytes(&bytes)?);
    let eligible = eligible(&m.state, 2)?;
    let blobs = root.join("blobs");
    io(fs::create_dir_all(&blobs))?;
    let prior = catalog(root, &h, &m, 2).ok();
    let mut body = format!("{GEOMETRY} {h}\n");
    let mut rpt = BuildReport {
        image_sha256: h.clone(),
        original_rows: m.state.n,
        eligible,
        ..BuildReport::default()
    };
    for index in 0..eligible {
        let record = &m.records[index];
        let path = image.join(m.state.record_name(index));
        let mut raw = regular_file(&path)?;
        let stamp = Stamp::current(&raw, &path)?;
        if stamp.0[2] != codec::RAW_BYTES as i128 || hash_reader(&mut raw)? != record.sha {
            return Err(format!("canonical extent {index} digest mismatch"));
        }
        let cached = prior
            .as_ref()
            .and_then(|c| c.entries.get(&index))
            .map(|e| blobs.join(format!("{}.f2c", hex(&e.packed))));
        let seed = reuse.map(|r| r.join(format!("{}.f2c", hex(&record.sha))));
        let mut verified = None;
        for p in [cached, seed].into_iter().flatten() {
            let candidate = (|| -> Result<_, String> {
                let (buf, used) = read_padded(&p, None)?;
                let decoded = codec::unpack(&buf)?;
                if hash_bytes(&decoded)? != record.sha {
                    return Err("seed round-trip mismatch".into());
                }
                Ok((buf, used))
            })();
            if let Ok((buf, used)) = candidate {
                verified = Some((buf, used, Some(p)));
                break;
            }
        }
        let (data, used, seed) = if let Some(v) = verified {
            v
        } else {
            io(raw.seek(SeekFrom::Start(0)))?;
            let mut bytes = vec![0; codec::RAW_BYTES];
            io(raw.read_exact(&mut bytes))?;
            if hash_bytes(&bytes)? != record.sha {
                return Err(format!("canonical extent {index} changed during build"));
            }
            let encoded = codec::pack(&bytes)?;
            drop(bytes);
            let Ok(p) = encoded else {
                rpt.fallback += 1;
                continue;
            };
            if hash_bytes(&codec::unpack(&p.bytes)?)? != record.sha {
                return Err("native encoder failed its canonical digest".into());
            }
            rpt.encoded += 1;
            (p.bytes, p.used, None)
        };
        if Stamp::current(&raw, &path)? != stamp {
            return Err(format!("canonical extent {index} changed during build"));
        }
        let sha = hash_bytes(&data[..used])?;
        let dst = blobs.join(format!("{}.f2c", hex(&sha)));
        let already = regular_file(&dst).ok().is_some_and(|mut f| {
            f.metadata().ok().is_some_and(|m| m.len() == used as u64)
                && hash_reader(&mut f).ok() == Some(sha)
        });
        if already {
            rpt.existing_blobs += 1;
        } else if publish(&dst, &data[..used], seed.as_deref())? {
            rpt.hardlinks += 1;
        } else {
            rpt.unique_written_bytes += used as u64;
        }
        body.push_str(&format!(
            "P {index} {} {} {used}",
            hex(&record.sha),
            hex(&sha)
        ));
        for field in stamp.0 {
            body.push_str(&format!(" {field}"));
        }
        body.push('\n');
        rpt.packed += 1;
        rpt.used_bytes += used as u64;
        rpt.allocated_bytes += data.len() as u64;
    }
    io(File::open(&blobs))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    body.push_str(&format!("SHA256 {}\n", hex(&hash_bytes(body.as_bytes())?)));
    rpt.metadata_sha256 = hex(&hash_bytes(body.as_bytes())?);
    publish(&root.join(format!("{h}.{EXT}")), body.as_bytes(), None)?;
    io(File::open(root))?
        .sync_all()
        .map_err(|e| e.to_string())?;
    Ok(rpt)
}
