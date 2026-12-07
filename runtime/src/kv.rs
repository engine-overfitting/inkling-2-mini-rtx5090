//! The resident state manager (serving-engine/docs/kv.md). One resident session; its computed state
//! is described by *state kinds* (the target model; later the DSpark draft) so that a new kind is
//! data, not code. Each kind has:
//!
//! - an optional **global log**: append-only fixed-size extents of E positions, plane-major
//!   (`[stream][K|V][E][row]`), dtype per extent, reference-counted, copied only on a divergent
//!   write into a tail another holder still claims;
//! - any number of **rings** (sliding-window K/V, conv inputs, head input): `keep + extra` slots per
//!   stream, position p in slot `p % cap`, per-slot (position, epoch) tags.
//!
//! All bytes live in one arena (`Space::Dev`) or the pinned host region (`Space::Host`), moved by
//! a `Mem` backend. Nothing allocates device memory after start.

use crate::arena::{BoundaryMove, Elastic, EvictionPolicy, KvUnits, NoMoveError};
use crate::mem::{CopyOp, Loc, Mem};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) mod image;
#[path = "joint_kv_store.rs"]
pub(crate) mod joint_kv_store;

// ------------------------------------------------------------------------------------------------
// configuration
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Fp8,
    Bf16,
}
impl Dtype {
    pub fn bytes(self) -> u64 {
        match self {
            Dtype::Fp8 => 1,
            Dtype::Bf16 => 2,
        }
    }
    pub fn code(self) -> u8 {
        match self {
            Dtype::Fp8 => 0,
            Dtype::Bf16 => 1,
        }
    }
}

/// Global-extent storage, deliberately separate from the scalar ring/append dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtentFormat {
    Fp8,
    Bf16,
    /// Per 16 channels: eight E2M1 code bytes and one E4M3 scale byte.
    Nvfp4,
    /// Task fp8k-1m: all 8 global streams store FP8 K (1024 B/row) + NVFP4 V (576 B/row) = 50 MiB/extent.
    Fp8KNv4V,
    /// Task fp8k-1m: stream 0 stores FP8 K + NVFP4 V; streams 1..7 store NVFP4 K + NVFP4 V = 37.75 MiB/extent.
    Fp8KS0,
    /// Lossless, variable-length encoding of a full original-FP8 extent.
    JointFp8,
}
impl From<Dtype> for ExtentFormat {
    fn from(dtype: Dtype) -> Self {
        match dtype { Dtype::Fp8 => Self::Fp8, Dtype::Bf16 => Self::Bf16 }
    }
}
impl PartialEq<Dtype> for ExtentFormat {
    fn eq(&self, other: &Dtype) -> bool { *self == Self::from(*other) }
}
impl PartialEq<ExtentFormat> for Dtype {
    fn eq(&self, other: &ExtentFormat) -> bool { ExtentFormat::from(*self) == *other }
}
impl ExtentFormat {
    pub fn code(self) -> u8 {
        match self { Self::Fp8 => 0, Self::Bf16 => 1, Self::Nvfp4 => 2, Self::Fp8KNv4V => 3, Self::Fp8KS0 => 4, Self::JointFp8 => 0x4a }
    }
    pub fn is_packed(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Fp8KNv4V | Self::Fp8KS0 | Self::JointFp8)
    }
    pub(crate) fn is_lossy(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Fp8KNv4V | Self::Fp8KS0)
    }
    pub fn row_bytes(self, elements: u64) -> u64 {
        match self {
            Self::Fp8 | Self::JointFp8 => elements,
            Self::Bf16 => elements * 2,
            Self::Nvfp4 | Self::Fp8KNv4V | Self::Fp8KS0 => {
                assert!(elements > 0 && elements % 16 == 0, "NVFP4 rows require complete channel groups of 16");
                elements / 16 * 9
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct GlobalSpec {
    /// Streams (visits) stored per extent; each has a K and a V plane.
    pub streams: u32,
    /// Elements per position row of one plane (8 KV heads x 128 = 1024).
    pub row_elems: u64,
    /// dtype given to newly opened extents (copies keep their source's dtype).
    pub dtype_new: Dtype,
}
impl GlobalSpec {
    pub fn row_bytes(&self, d: impl Into<ExtentFormat>) -> u64 {
        d.into().row_bytes(self.row_elems)
    }
    pub fn extent_bytes(&self, e: u64, d: impl Into<ExtentFormat>) -> u64 {
        let fmt = d.into();
        match fmt {
            ExtentFormat::Fp8KNv4V => {
                let rk = ExtentFormat::Fp8.row_bytes(self.row_elems);
                let rv = ExtentFormat::Nvfp4.row_bytes(self.row_elems);
                self.streams as u64 * e * (rk + rv)
            }
            ExtentFormat::Fp8KS0 => {
                let rk = ExtentFormat::Fp8.row_bytes(self.row_elems);
                let rv = ExtentFormat::Nvfp4.row_bytes(self.row_elems);
                e * (rk + rv) + self.streams.saturating_sub(1) as u64 * 2 * e * rv
            }
            _ => self.streams as u64 * 2 * e * self.row_bytes(fmt),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RingSpec {
    pub name: String,
    /// Positions needed to continue from a boundary (W = 1024, conv taps 3, head 1).
    pub keep: u32,
    /// Extra positions kept for rollback (R).
    pub extra: u32,
    /// Bytes of one position row, per ring stream.
    pub row_bytes: Vec<u64>,
    /// Canonical tile of reductions over this ring (1 if none). cap must be a multiple.
    pub tile: u32,
}
impl RingSpec {
    pub fn cap(&self) -> u32 {
        self.keep + self.extra
    }
    pub fn bytes(&self) -> u64 {
        self.row_bytes.iter().sum::<u64>() * self.cap() as u64
    }
    pub fn snapshot_bytes(&self) -> u64 {
        self.row_bytes.iter().sum::<u64>() * self.keep as u64
    }
}

#[derive(Debug, Clone)]
pub struct KindSpec {
    pub name: String,
    pub global: Option<GlobalSpec>,
    pub rings: Vec<RingSpec>,
}

#[derive(Debug, Clone)]
pub struct KvConfig {
    /// Positions per extent (all kinds).
    pub e: u64,
    /// Logical session limit in positions; allocation rounds to whole extents.
    pub capacity: u64,
    /// Largest chunk an append may carry.
    pub t_max: u32,
    pub kinds: Vec<KindSpec>,
}

/// Model constants (00-model-facts.md): 8 global visits, 40 local visits, 48 visits x 4 conv streams.
pub const GLOBAL_VISITS: [u32; 8] = [5, 11, 17, 23, 29, 35, 41, 47];
pub const KV_ROW: u64 = 8 * 128;
pub const HIDDEN: u64 = 2304;

/// Opt-in target-only policy. Keep the near window at every supported direct
/// rollback boundary, not merely at the current frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FarKvPolicy {
    pub near_rows: u64,
    pub rollback_rows: u64,
    pub format: ExtentFormat,
}
impl FarKvPolicy {
    pub fn format_from_env() -> ExtentFormat {
        match std::env::var("INKLING_FAR_FORMAT").ok().as_deref() {
            Some("nvfp4") | Some("nv4") => ExtentFormat::Nvfp4,
            Some("fp8k_s0") | Some("s0") => ExtentFormat::Fp8KS0,
            Some("fp8k") | Some("fp8k_nv4v") | None | Some("") => ExtentFormat::Fp8KNv4V,
            _ => ExtentFormat::Fp8KNv4V,
        }
    }
    pub fn target(cfg: &KvConfig) -> Result<Self, String> {
        Self::with_near_extents(cfg, 1)
    }
    pub fn with_near_extents(cfg: &KvConfig, near_extents: u32) -> Result<Self, String> {
        Self::with_near_extents_and_format(cfg, near_extents, Self::format_from_env())
    }
    pub fn with_near_extents_and_format(cfg: &KvConfig, near_extents: u32, format: ExtentFormat) -> Result<Self, String> {
        cfg.validate()?;
        if near_extents == 0 { return Err("far NVFP4 needs at least one near FP8 extent".into()); }
        if !format.is_lossy() { return Err("far policy format must be a packed format".into()); }
        if cfg.e != 4096 || cfg.kinds.len() != 1 {
            return Err("far NVFP4 requires the target-only 4096-row layout".into());
        }
        let kind = &cfg.kinds[0];
        let global = kind.global.as_ref().ok_or("far NVFP4 requires a global log")?;
        if kind.name != "target" || (global.streams, global.row_elems, global.dtype_new) != (8, KV_ROW, Dtype::Fp8)
            || kind.rings.len() != 3 || kind.rings[0].name != "swa" || kind.rings[0].keep != 1024
            || kind.rings[0].row_bytes != vec![KV_ROW; 80]
        {
            return Err("far NVFP4 requires eight target FP8 global streams, FP8 SWA and rollback rings".into());
        }
        let rollback_rows = kind.rings.iter().map(|r| r.extra as u64).min().unwrap();
        Ok(Self { near_rows: cfg.e * u64::from(near_extents), rollback_rows, format })
    }
    pub fn retain_rows(self) -> u64 { self.near_rows + self.rollback_rows }
    pub fn eligible_end(self, frontier: u64) -> u64 { frontier.saturating_sub(self.retain_rows()) }
    pub fn kv_unit(self) -> u64 {
        match self.format {
            ExtentFormat::Fp8KNv4V | ExtentFormat::Fp8KS0 => 2 * crate::arena::MIB,
            _ => 4 * crate::arena::MIB,
        }
    }
    pub fn packed_units(self) -> u64 {
        let bytes: u64 = match self.format {
            ExtentFormat::Fp8KNv4V => 8 * 4096 * (1024 + 576),
            ExtentFormat::Fp8KS0 => 4096 * (1024 + 576) + 7 * 2 * 4096 * 576,
            _ => 8 * 2 * 4096 * 576,
        };
        bytes.div_ceil(self.kv_unit())
    }
}

impl KvConfig {
    /// The target model's state: global log, SWA ring, conv ring, head ring.
    pub fn target(e: u64, capacity: u64, kv: Dtype, ring: Dtype, r_swa: u32, r_conv: u32, t_max: u32, local_tile: u32) -> KvConfig {
        let swa_rows = vec![KV_ROW * ring.bytes(); 80]; // 40 local visits x (K, V)
        let mut conv_rows = Vec::new();
        for _ in 0..48 {
            conv_rows.extend([KV_ROW * 2, KV_ROW * 2, HIDDEN * 2, HIDDEN * 2]); // k, v, attn, mlp (bf16)
        }
        let r_head = r_swa.min(r_conv);
        KvConfig {
            e,
            capacity,
            t_max,
            kinds: vec![KindSpec {
                name: "target".into(),
                global: Some(GlobalSpec { streams: 8, row_elems: KV_ROW, dtype_new: kv }),
                rings: vec![
                    RingSpec { name: "swa".into(), keep: 1024, extra: r_swa, row_bytes: swa_rows, tile: local_tile },
                    RingSpec { name: "conv".into(), keep: 3, extra: r_conv, row_bytes: conv_rows, tile: 1 },
                    RingSpec { name: "head".into(), keep: 1, extra: r_head, row_bytes: vec![HIDDEN * 2], tile: 1 },
                ],
            }],
        }
    }

    /// The DSpark draft's state as a second kind (layout provisional, dspark-spec-decode owns it):
    /// one global stream in bf16, two local layers with the same window and R, a recurrent state.
    pub fn with_draft(mut self, r_swa: u32) -> KvConfig {
        let local_tile = self.kinds[0].rings[0].tile;
        self.kinds.push(KindSpec {
            name: "draft".into(),
            global: Some(GlobalSpec { streams: 1, row_elems: KV_ROW, dtype_new: Dtype::Bf16 }),
            rings: vec![
                RingSpec { name: "draft-swa".into(), keep: 1024, extra: r_swa, row_bytes: vec![KV_ROW * 2; 4], tile: local_tile },
                RingSpec { name: "draft-state".into(), keep: 1, extra: r_swa, row_bytes: vec![256 * 2], tile: 1 },
            ],
        });
        self
    }

    pub fn max_extents(&self) -> u64 {
        self.capacity.div_ceil(self.e)
    }

    /// The allocation unit of the KV side: the smallest extent any kind can open.
    pub fn kv_unit(&self) -> u64 {
        self.kinds
            .iter()
            .filter_map(|k| k.global.as_ref())
            .flat_map(|g| [g.extent_bytes(self.e, Dtype::Fp8), g.extent_bytes(self.e, g.dtype_new)])
            .min()
            .unwrap_or(1 << 20)
    }

    /// Bytes of one kind's device table (header, ring descriptors, extent pointers and dtypes).
    pub fn table_bytes(&self, k: usize) -> u64 {
        let rings = self.kinds[k].rings.len() as u64;
        crate::arena::align_up(16 + rings * 16 + self.max_extents() * 9, 256)
    }

    /// Fixed regions this config needs in the arena: per kind, its table and each ring.
    pub fn fixed_regions(&self) -> Vec<(String, u64)> {
        let mut v = Vec::new();
        for (k, kind) in self.kinds.iter().enumerate() {
            v.push((format!("kv table [{}]", kind.name), self.table_bytes(k)));
            for r in &kind.rings {
                v.push((format!("ring {} [{}] ({} slots)", r.name, kind.name, r.cap()), r.bytes()));
            }
        }
        v
    }

    pub fn validate(&self) -> Result<(), String> {
        for k in &self.kinds {
            for r in &k.rings {
                if r.cap() % r.tile != 0 || r.keep % r.tile != 0 {
                    return Err(format!("ring {}: keep {} and cap {} must be multiples of the tile {}", r.name, r.keep, r.cap(), r.tile));
                }
                if r.extra < 1 {
                    return Err(format!("ring {}: needs at least one extra slot", r.name));
                }
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------
// extents
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtentState {
    /// Rows still being appended (the tail).
    Open,
    /// All E rows written; immutable while shared.
    Full,
    /// Full and its bytes plus manifest entry are synced to NVMe (session-swap sets this).
    Durable,
}

pub struct Extent {
    pub id: u64,
    /// The extent this one is a new version of (copy-on-write; later: demotion).
    pub supersedes: Option<u64>,
    pub kind: usize,
    pub dtype: ExtentFormat,
    pub streams: u32,
    pub e: u64,
    pub row_bytes: u64,
    pub units: KvUnits,
    pub state: Mutex<ExtentState>,
    /// Rows each holder relies on: (holder, rows). A write at row a is in place iff no *other*
    /// holder claims more than a rows.
    claims: Mutex<Vec<(u64, u64)>>,
}
impl Extent {
    pub fn plane_bytes(&self) -> u64 {
        self.e * self.row_bytes
    }
    pub fn total_bytes(&self) -> u64 {
        match self.dtype {
            ExtentFormat::JointFp8 => self.units.bytes,
            ExtentFormat::Fp8KNv4V => self.streams as u64 * self.e * (1024 + 576),
            ExtentFormat::Fp8KS0 => self.e * (1024 + 576) + self.streams.saturating_sub(1) as u64 * 2 * self.e * 576,
            _ => self.streams as u64 * 2 * self.plane_bytes(),
        }
    }
    /// Arena offset of row `row` of stream `s`, plane `kv` (0 = K, 1 = V).
    pub fn row_off(&self, s: u32, kv: u32, row: u64) -> u64 {
        assert_ne!(self.dtype, ExtentFormat::JointFp8, "joint FP8 rows need the lossless decoder");
        self.units.offset + (2 * s as u64 + kv as u64) * self.plane_bytes() + row * self.row_bytes
    }
    pub fn others_claim(&self, holder: u64) -> u64 {
        self.claims.lock().unwrap().iter().filter(|c| c.0 != holder).map(|c| c.1).max().unwrap_or(0)
    }
    pub fn holders(&self) -> usize {
        self.claims.lock().unwrap().len()
    }
}

/// One holder's reference to an extent, with the rows it relies on. Dropping it withdraws the claim
/// (and, with the last reference, frees the extent's units).
pub struct Held {
    pub ext: Arc<Extent>,
    pub holder: u64,
}
impl Held {
    fn new(ext: Arc<Extent>, holder: u64, rows: u64) -> Held {
        ext.claims.lock().unwrap().push((holder, rows));
        Held { ext, holder }
    }
    fn set_claim(&self, rows: u64) {
        for c in self.ext.claims.lock().unwrap().iter_mut() {
            if c.0 == self.holder {
                c.1 = rows;
            }
        }
    }
    fn share(&self, holder: u64, rows: u64) -> Held {
        Held::new(self.ext.clone(), holder, rows)
    }
}
impl Drop for Held {
    fn drop(&mut self) {
        let mut c = self.ext.claims.lock().unwrap();
        if let Some(i) = c.iter().position(|x| x.0 == self.holder) {
            c.swap_remove(i);
        }
    }
}

/// A full extent opened for reading by a background task (NVMe write-back, later). It holds a
/// reference with a full claim, so the foreground can never write those rows in place while it is
/// alive (a divergent write copies instead).
pub struct ExtentReader {
    held: Held,
}
impl ExtentReader {
    pub fn loc(&self) -> Loc {
        Loc::dev(self.held.ext.units.offset)
    }
    pub fn bytes(&self) -> u64 {
        let ext = &self.held.ext;
        if ext.dtype == ExtentFormat::JointFp8 { ext.units.bytes }
        else { ext.streams as u64 * 2 * ext.plane_bytes() }
    }
    pub fn id(&self) -> u64 {
        self.held.ext.id
    }
}

/// A pending seal owns both allocations until the caller has drained the pack
/// stream. The manager holds an independent clone, so dropping a caller handle
/// cannot recycle an in-flight destination. Constructed only by prepare_far_seal.
#[derive(Clone)]
pub struct FarSeal {
    pub index: usize,
    source: Arc<Extent>,
    destination: Arc<Extent>,
}
impl FarSeal {
    pub fn src_offset(&self) -> u64 { self.source.units.offset }
    pub fn dst_offset(&self) -> u64 { self.destination.units.offset }
    pub fn rows(&self) -> u64 { self.source.e }
    pub fn streams(&self) -> u32 { self.source.streams }
    pub fn src_row_bytes(&self) -> u64 { self.source.row_bytes }
    pub fn dst_row_bytes(&self) -> u64 { self.destination.row_bytes }
    pub fn dst_format(&self) -> ExtentFormat { self.destination.dtype }
    pub fn src_id(&self) -> u64 { self.source.id }
    pub fn dst_id(&self) -> u64 { self.destination.id }
}

// ------------------------------------------------------------------------------------------------
// snapshots
// ------------------------------------------------------------------------------------------------

/// Pinned-host space for snapshot ring copies: first-fit over one region fixed at start.
#[derive(Clone)]
pub struct HostPool {
    st: Arc<Mutex<BTreeMap<u64, u64>>>, // free blocks: offset -> bytes
}
pub struct HostBlock {
    pub off: u64,
    pub bytes: u64,
    pool: HostPool,
}
impl HostPool {
    pub fn new(off: u64, bytes: u64) -> HostPool {
        let mut m = BTreeMap::new();
        if bytes > 0 {
            m.insert(off, bytes);
        }
        HostPool { st: Arc::new(Mutex::new(m)) }
    }
    pub fn alloc(&self, bytes: u64) -> Option<HostBlock> {
        let bytes = crate::arena::align_up(bytes, 4096);
        let mut m = self.st.lock().unwrap();
        let (&off, &len) = m.iter().find(|(_, &l)| l >= bytes)?;
        m.remove(&off);
        if len > bytes {
            m.insert(off + bytes, len - bytes);
        }
        Some(HostBlock { off, bytes, pool: self.clone() })
    }
}
impl Drop for HostBlock {
    fn drop(&mut self) {
        let mut m = self.pool.st.lock().unwrap();
        let (mut off, mut len) = (self.off, self.bytes);
        if let Some((&po, &pl)) = m.range(..off).next_back() {
            if po + pl == off {
                m.remove(&po);
                off = po;
                len += pl;
            }
        }
        if let Some(&nl) = m.get(&(self.off + self.bytes)) {
            m.remove(&(self.off + self.bytes));
            len += nl;
        }
        m.insert(off, len);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Gpu,
    Host,
}

/// Bytes backing a snapshot's ring copy.
pub enum Backing {
    Gpu(KvUnits),
    Host(HostBlock),
}
pub struct RingCopy {
    pub loc: Loc,
    pub bytes: u64,
    _backing: Backing,
}

pub struct Snapshot {
    pub holder: u64,
    pub n: u64,
    pub epoch: u64,
    /// Per kind: references to the extents covering [0, n).
    pub logs: Vec<Vec<Held>>,
    /// Ring rows of positions [n - keep, n) of every ring, in snapshot layout.
    pub copy: Arc<RingCopy>,
}

// ------------------------------------------------------------------------------------------------
// the manager
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tag {
    pub pos: i64,
    pub epoch: u64,
}
const NO_TAG: Tag = Tag { pos: -1, epoch: 0 };

pub struct Ring {
    pub spec: RingSpec,
    pub base: u64,
    pub stream_off: Vec<u64>,
    pub tags: Vec<Tag>,
}
impl Ring {
    fn new(spec: RingSpec, base: u64) -> Ring {
        let cap = spec.cap() as u64;
        let mut off = 0;
        let mut stream_off = Vec::with_capacity(spec.row_bytes.len());
        for rb in &spec.row_bytes {
            stream_off.push(off);
            off += rb * cap;
        }
        Ring { tags: vec![NO_TAG; spec.cap() as usize], spec, base, stream_off }
    }
    pub fn cap(&self) -> u64 {
        self.spec.cap() as u64
    }
    pub fn slot_off(&self, stream: usize, pos: u64) -> u64 {
        self.base + self.stream_off[stream] + (pos % self.cap()) * self.spec.row_bytes[stream]
    }
    /// Whether the state at boundary `q` is present: positions [q - keep, q) clamped at 0.
    fn holds_boundary(&self, q: u64, max_epoch: Option<u64>) -> bool {
        let lo = q.saturating_sub(self.spec.keep as u64);
        (lo..q).all(|x| {
            let t = self.tags[(x % self.cap()) as usize];
            t.pos == x as i64 && max_epoch.is_none_or(|m| t.epoch <= m)
        })
    }
}

/// Positions [a, a + len) (len <= cap) of a ring as at most two runs of slots:
/// (first slot, offset of the run inside [a, a + len), rows).
pub fn slot_runs(cap: u64, a: u64, len: u64) -> Vec<(u64, u64, u64)> {
    debug_assert!(len <= cap);
    let s0 = a % cap;
    let first = len.min(cap - s0);
    let mut v = Vec::with_capacity(2);
    if first > 0 {
        v.push((s0, 0, first));
    }
    if len > first {
        v.push((0, first, len - first));
    }
    v
}

pub struct KindState {
    pub spec: KindSpec,
    pub table_off: u64,
    pub log: Vec<Held>,
    pub rings: Vec<Ring>,
}

/// What an append was planned with (returned by `begin_append`).
#[derive(Debug, Default)]
pub struct AppendPlan {
    pub n0: u64,
    pub t: u64,
    /// Per kind: extents opened for this append (cancel drops them).
    pub opened: Vec<usize>,
    /// Per kind: whether the tail was copied (bytes copied).
    pub cow_bytes: u64,
    /// Per kind, per ring: rows are written in place (T <= extra) or staged.
    pub in_place: Vec<Vec<bool>>,
    pub moves: Vec<BoundaryMove>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum KvError {
    CapacityExceeded,
    NeedsReplay { position: u64 },
    Busy,
    TooLong { t: u64, t_max: u32 },
    Resource(String),
    SnapshotAllocation(NoMoveError),
}
impl std::fmt::Display for KvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
fn res<T>(r: Result<T, String>) -> Result<T, KvError> {
    r.map_err(KvError::Resource)
}

/// Counters for receipts and measurements.
#[derive(Debug, Default, Clone)]
pub struct Counters {
    pub cow_copies: u64,
    pub cow_bytes: u64,
    pub ring_copy_bytes: u64,
    pub snapshot_copy_bytes: u64,
    pub restore_copy_bytes: u64,
    pub restores_without_copy: u64,
    pub sealed_extents: u64,
    pub sealed_source_bytes: u64,
    pub sealed_destination_bytes: u64,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub struct KvManager<M: Mem> {
    pub cfg: KvConfig,
    pub mem: M,
    pub elastic: Elastic,
    pub host_pool: HostPool,
    pub kinds: Vec<KindState>,
    /// Computed length: every kind's state is valid for [0, n).
    pub n: u64,
    pub epoch: u64,
    /// The resident session's holder id.
    pub holder: u64,
    pub plan: Option<AppendPlan>,
    pub counters: Counters,
    // Copy failure may leave queued device work. Release only after the caller drains it.
    failed_snapshot_backing: Option<Backing>,
    far_policy: Option<FarKvPolicy>,
    far_cursor: usize,
    far_rows: u64,
    pending_far_seal: Option<FarSeal>,
    joint_pending: Option<joint_kv_store::PendingMove>,
    joint_fallback: std::collections::BTreeSet<u64>,
    keep_fp8_extents: Vec<usize>,
}

fn parse_keep_fp8_extents() -> Vec<usize> {
    std::env::var("INKLING_FP8_KEEP_EXTENTS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_default()
}

impl<M: Mem> KvManager<M> {
    /// `regions`: arena offset of each region named by `cfg.fixed_regions()`, in that order.
    pub fn new(cfg: KvConfig, mem: M, elastic: Elastic, regions: &[u64], host_pool: HostPool) -> Result<KvManager<M>, String> {
        cfg.validate()?;
        let mut it = regions.iter();
        let mut kinds = Vec::new();
        for spec in &cfg.kinds {
            let table_off = *it.next().ok_or("missing table region")?;
            let rings = spec.rings.iter().map(|r| Ring::new(r.clone(), *it.next().unwrap())).collect();
            kinds.push(KindState { spec: spec.clone(), table_off, log: Vec::with_capacity(cfg.max_extents() as usize), rings });
        }
        let mut m = KvManager { cfg, mem, elastic, host_pool, kinds, n: 0, epoch: 0, holder: next_id(), plan: None, counters: Counters::default(), failed_snapshot_backing: None,
            far_policy: None, far_cursor: 0, far_rows: 0, pending_far_seal: None, joint_pending: None, joint_fallback: Default::default(), keep_fp8_extents: parse_keep_fp8_extents() };
        m.reset()?;
        Ok(m)
    }

    /// Empty session: no extents, zeroed rings (positions before 0 read as zeros), no tags.
    pub fn reset(&mut self) -> Result<(), String> {
        if self.far_seal_pending() { return Err("far extent seal is pending; drain and cancel first".into()); }
        let epoch = self.epoch.checked_add(1).ok_or("state epoch exhausted")?;
        self.plan = None;
        self.joint_fallback.clear();
        self.n = 0;
        self.epoch = epoch;
        for k in 0..self.kinds.len() {
            self.kinds[k].log.clear();
            for r in 0..self.kinds[k].rings.len() {
                let ring = &mut self.kinds[k].rings[r];
                ring.tags.fill(NO_TAG);
                let (b, n) = (ring.base, ring.spec.bytes());
                self.mem.zero(Loc::dev(b), n)?;
            }
            self.write_table(k)?;
        }
        self.reset_far_seal_cursor();
        Ok(())
    }

    // ---------------------------------------------------------------- addressing (kernel view)

    #[cfg(feature = "joint-fp8")]
    pub(crate) fn joint_has_encodable(&self, eligible: usize) -> bool {
        self.kinds[0].log.iter().take(eligible).any(|h| h.ext.dtype == ExtentFormat::Fp8
            && Arc::strong_count(&h.ext) == 1 && Arc::weak_count(&h.ext) == 0
            && !self.joint_fallback.contains(&h.ext.id))
    }

    pub fn global_spec(&self, k: usize) -> &GlobalSpec {
        self.kinds[k].spec.global.as_ref().expect("kind has no global log")
    }
    /// Where row `pos` of global stream `s`, plane `kv` lives (valid for pos < n, or inside a plan).
    pub fn global_loc(&self, k: usize, s: u32, kv: u32, pos: u64) -> Loc {
        let e = self.cfg.e;
        let ext = &self.kinds[k].log[(pos / e) as usize].ext;
        Loc::dev(ext.row_off(s, kv, pos % e))
    }
    pub fn ring_loc(&self, k: usize, r: usize, stream: usize, pos: u64) -> Loc {
        Loc::dev(self.kinds[k].rings[r].slot_off(stream, pos))
    }
    /// Where a kernel writes ring rows of the current append: the ring slot (in place) or None
    /// (staged: the step keeps the rows in its own buffer and passes them to `commit`).
    pub fn ring_write_loc(&self, k: usize, r: usize, stream: usize, pos: u64) -> Option<Loc> {
        let p = self.plan.as_ref()?;
        p.in_place[k][r].then(|| self.ring_loc(k, r, stream, pos))
    }
    pub fn extent_ptrs(&self, k: usize) -> Vec<u64> {
        self.kinds[k].log.iter().map(|h| self.mem.dev_base() + h.ext.units.offset).collect()
    }
    pub fn table_loc(&self, k: usize) -> Loc {
        Loc::dev(self.kinds[k].table_off)
    }

    /// Device table of kind k (layout in kv.md §2): u32 len, E, n_extents, streams; per ring
    /// {u64 base, u32 cap, u32 keep}; then u64 extent[MAX]; then u8 dtype[MAX].
    fn write_table(&mut self, k: usize) -> Result<(), String> {
        self.write_table_replacing(k, None)
    }

    /// Serialize a candidate descriptor before changing any resident handle.
    /// On a backend write error both old and new allocations stay quarantined.
    fn write_table_replacing(&mut self, k: usize, replacement: Option<(usize, &Extent)>) -> Result<(), String> {
        self.write_table_with_entry(k, replacement.map(|(index, ext)| (index, ext.units.offset, ext.dtype)))
    }

    fn write_table_with_entry(&mut self, k: usize, replacement: Option<(usize, u64, ExtentFormat)>) -> Result<(), String> {
        let kind = &self.kinds[k];
        let maxe = self.cfg.max_extents() as usize;
        let mut t = vec![0u8; self.cfg.table_bytes(k) as usize];
        let len = self.plan.as_ref().map(|p| p.n0 + p.t).unwrap_or(self.n);
        let streams = kind.spec.global.as_ref().map(|g| g.streams).unwrap_or(0);
        for (i, v) in [len as u32, self.cfg.e as u32, kind.log.len() as u32, streams].iter().enumerate() {
            t[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut o = 16;
        for r in &kind.rings {
            t[o..o + 8].copy_from_slice(&(self.mem.dev_base() + r.base).to_le_bytes());
            t[o + 8..o + 12].copy_from_slice(&(r.cap() as u32).to_le_bytes());
            t[o + 12..o + 16].copy_from_slice(&r.spec.keep.to_le_bytes());
            o += 16;
        }
        for (i, h) in kind.log.iter().enumerate() {
            let (_, offset, format) = replacement.filter(|&(index, _, _)| index == i)
                .unwrap_or((i, h.ext.units.offset, h.ext.dtype));
            t[o + 8 * i..o + 8 * i + 8].copy_from_slice(&(self.mem.dev_base() + offset).to_le_bytes());
            t[o + 8 * maxe + i] = format.code();
        }
        let loc = Loc::dev(kind.table_off);
        self.mem.write(loc, &t)
    }

    // ---------------------------------------------------------------- extents

    fn open_extent(&mut self, k: usize, dtype: impl Into<ExtentFormat>, supersedes: Option<u64>, policy: &mut dyn EvictionPolicy) -> Result<(Arc<Extent>, BoundaryMove), String> {
        let dtype = dtype.into();
        if dtype == ExtentFormat::JointFp8 {
            return Err("joint FP8 needs an encoded allocation size".into());
        }
        if dtype.is_packed() && (self.far_policy.is_none() || k != 0) {
            return Err("packed extents require the explicit target far-NVFP4 policy".into());
        }
        let g = self.global_spec(k).clone();
        let bytes = g.extent_bytes(self.cfg.e, dtype);
        let unit = self.elastic.kv_unit();
        let units = bytes.div_ceil(unit);
        let align = if self.far_policy.is_some() { 1 } else { units };
        let (u, mv) = self.elastic.alloc_kv(units, align, policy)?;
        Ok((
            Arc::new(Extent {
                id: next_id(),
                supersedes,
                kind: k,
                dtype,
                streams: g.streams,
                e: self.cfg.e,
                row_bytes: g.row_bytes(dtype),
                units: u,
                state: Mutex::new(ExtentState::Open),
                claims: Mutex::new(Vec::new()),
            }),
            mv,
        ))
    }

    /// Copy rows [0, rows) of `old` into a fresh extent (all planes); returns it.
    fn copy_extent(&mut self, old: &Arc<Extent>, rows: u64, policy: &mut dyn EvictionPolicy) -> Result<(Arc<Extent>, BoundaryMove, u64), String> {
        let (new, mv) = self.open_extent(old.kind, old.dtype, Some(old.id), policy)?;
        let mut ops = Vec::with_capacity(2 * old.streams as usize);
        for s in 0..old.streams {
            for kv in 0..2 {
                ops.push(CopyOp { dst: Loc::dev(new.row_off(s, kv, 0)), src: Loc::dev(old.row_off(s, kv, 0)), bytes: rows * old.row_bytes });
            }
        }
        self.mem.copy(&ops)?;
        let bytes = rows * old.row_bytes * 2 * old.streams as u64;
        Ok((new, mv, bytes))
    }

    /// For the session's tail in kind k: make row `a` writable (copy-on-write if another holder
    /// claims rows beyond a). Returns the bytes copied.
    fn make_tail_writable(&mut self, k: usize, policy: &mut dyn EvictionPolicy, moves: &mut Vec<BoundaryMove>) -> Result<u64, String> {
        let e = self.cfg.e;
        let a = self.n % e;
        if a == 0 || self.kinds[k].log.len() as u64 <= self.n / e {
            return Ok(0);
        }
        let idx = (self.n / e) as usize;
        let tail = self.kinds[k].log[idx].ext.clone();
        if tail.dtype.is_packed() {
            return Err("packed extent cannot be a writable tail; restore an FP8 boundary or replay".into());
        }
        let durable = *tail.state.lock().unwrap() == ExtentState::Durable;
        if !durable && tail.others_claim(self.holder) <= a {
            return Ok(0);
        }
        let (new, mv, bytes) = self.copy_extent(&tail, a, policy)?;
        moves.push(mv);
        self.kinds[k].log[idx] = Held::new(new, self.holder, a);
        self.counters.cow_copies += 1;
        self.counters.cow_bytes += bytes;
        Ok(bytes)
    }

    // ---------------------------------------------------------------- committed-boundary demotion

    /// Enable only before allocating/restoring the session. The Engine must use
    /// FarKvPolicy::kv_unit() when constructing this manager's Elastic arena.
    pub fn enable_far_nvfp4(&mut self) -> Result<(), String> {
        self.enable_far_nvfp4_window(1)
    }
    pub fn enable_far_nvfp4_window(&mut self, near_extents: u32) -> Result<(), String> {
        let policy = FarKvPolicy::with_near_extents(&self.cfg, near_extents)?;
        self.enable_far_policy(policy)
    }
    pub fn enable_far_policy(&mut self, policy: FarKvPolicy) -> Result<(), String> {
        self.bind_far_policy(policy, policy.kv_unit())
    }
    pub(crate) fn bind_far_policy(&mut self, policy: FarKvPolicy, unit: u64) -> Result<(), String> {
        if self.far_policy.is_some_and(|current| current != policy) {
            return Err("far NVFP4 window is part of the session computation identity".into());
        }
        if self.n != 0 || self.plan.is_some() || self.far_seal_pending()
            || self.kinds.iter().any(|k| !k.log.is_empty())
        {
            return Err("far NVFP4 must be enabled before allocating session extents".into());
        }
        if self.elastic.kv_unit() != unit {
            return Err(format!("far KV policy requires a {} MiB arena KV quantum", unit / crate::arena::MIB));
        }
        self.far_policy = Some(policy);
        self.reset_far_seal_cursor();
        Ok(())
    }
    /// Feature `prefill-far4` (task quality-1m-default): change the near window of a far-NVFP4
    /// session that has not packed anything yet. Its computation so far read only FP8 extents, which
    /// is what any window larger than its length gives, so a smaller window from here on is the same
    /// state as attaching its FP8 image to an engine with that window.
    #[cfg(feature = "prefill-far4")]
    pub fn retarget_far_window_unpacked(&mut self, near_extents: u32) -> Result<FarKvPolicy, String> {
        if self.far_policy.is_none() { return Err("not a far-NVFP4 session".into()); }
        if self.far_rows != 0 || self.plan.is_some() || self.far_seal_pending() {
            return Err("the far window can change only before the first seal, while idle".into());
        }
        let policy = FarKvPolicy::with_near_extents(&self.cfg, near_extents)?;
        self.far_policy = Some(policy);
        self.reset_far_seal_cursor();
        Ok(policy)
    }
    pub fn far_policy(&self) -> Option<FarKvPolicy> { self.far_policy }
    pub fn far_seal_pending(&self) -> bool { self.pending_far_seal.is_some() || self.joint_pending.is_some() }
    pub fn far_rows(&self) -> u64 { self.far_rows }
    pub fn near_rows(&self) -> u64 { self.n.saturating_sub(self.far_rows) }

    /// Recompute only after reset, rollback, restore or image installation. The
    /// steady append path advances a cursor and never rescans the whole log.
    pub fn reset_far_seal_cursor(&mut self) {
        self.far_cursor = 0;
        self.far_rows = self.kinds.first().map(|k| k.log.iter().enumerate()
            .filter(|(_, h)| h.ext.dtype.is_lossy())
            .map(|(i, _)| self.n.saturating_sub(i as u64 * self.cfg.e).min(self.cfg.e)).sum()).unwrap_or(0);
    }

    /// Called before the next valid forward, never inside an append or capture.
    /// At the hard cap no subsequent reader can amortize another conversion.
    pub fn next_far_seal_index(&mut self) -> Option<usize> {
        let policy = self.far_policy?;
        if self.plan.is_some() || self.far_seal_pending() || self.failed_snapshot_backing.is_some()
            || self.n >= self.cfg.capacity { return None; }
        let log = &self.kinds[0].log;
        while self.far_cursor < log.len()
            && (log[self.far_cursor].ext.dtype.is_packed()
                || self.keep_fp8_extents.contains(&self.far_cursor))
        {
            self.far_cursor += 1;
        }
        let ext = &log.get(self.far_cursor)?.ext;
        let end = (self.far_cursor as u64 + 1) * self.cfg.e;
        (end <= policy.eligible_end(self.n) && ext.dtype == ExtentFormat::Fp8
            && *ext.state.lock().unwrap() != ExtentState::Open).then_some(self.far_cursor)
    }

    /// Exact new-allocation demand of the next append, including snapshot-driven tail COW.
    /// No simulation on ordinary decode inside a writable open tail is necessary.
    pub(crate) fn far_append_requests(&self, t: u64) -> Vec<(u64, u64)> {
        let e = self.cfg.e;
        let kind = &self.kinds[0];
        let g = kind.spec.global.as_ref().unwrap();
        let units = g.extent_bytes(e, Dtype::Fp8).div_ceil(self.elastic.kv_unit());
        let mut count = (self.n + t).div_ceil(e).saturating_sub(kind.log.len() as u64);
        let a = self.n % e;
        if a != 0 {
            if let Some(h) = kind.log.get((self.n / e) as usize) {
                if *h.ext.state.lock().unwrap() == ExtentState::Durable || h.ext.others_claim(self.holder) > a {
                    count += 1;
                }
            }
        }
        vec![(units, 1); count as usize]
    }

    fn far_index_eligible(&self, index: usize) -> bool {
        let Some(p) = self.far_policy else { return false; };
        if self.plan.is_some() || self.far_seal_pending() || self.failed_snapshot_backing.is_some()
            || self.n >= self.cfg.capacity { return false; }
        let Some(ext) = self.kinds[0].log.get(index).map(|h| &h.ext) else { return false; };
        if self.keep_fp8_extents.contains(&index) { return false; }
        (index as u64 + 1) * self.cfg.e <= p.eligible_end(self.n)
            && ext.dtype == ExtentFormat::Fp8 && *ext.state.lock().unwrap() != ExtentState::Open
    }

    /// Oldest reclaimable page, skipping snapshots AND unclaimed Arc readers. A seal of a
    /// shared page would allocate more bytes without freeing its source. Rescan only on an
    /// allocation-demanding append, so dropping a holder makes the page eligible again.
    pub(crate) fn next_elastic_far_seal_index(&self) -> Option<usize> {
        self.kinds[0].log.iter().enumerate().find_map(|(i, h)|
            (self.far_index_eligible(i) && Arc::strong_count(&h.ext) == 1).then_some(i))
    }

    pub(crate) fn prepare_elastic_far_seal(&mut self, index: usize, policy: &mut dyn EvictionPolicy)
        -> Result<(FarSeal, BoundaryMove), String>
    {
        if self.next_elastic_far_seal_index() != Some(index) {
            return Err("extent is not the oldest unshared eligible FP8 seal".into());
        }
        self.allocate_far_seal(index, policy)
    }

    /// Allocate privately and return owner moves BEFORE any pack or table write.
    /// Apply the BoundaryMove before touching the destination. Allocation errors
    /// have the underlying Elastic contract; callers must reconcile ownership on
    /// an error just as they do for append/image allocations.
    pub fn prepare_far_seal(&mut self, index: usize, policy: &mut dyn EvictionPolicy)
        -> Result<(FarSeal, BoundaryMove), String>
    {
        if self.next_far_seal_index() != Some(index) {
            return Err("extent is not the next eligible committed FP8 seal".into());
        }
        self.allocate_far_seal(index, policy)
    }

    fn allocate_far_seal(&mut self, index: usize, policy: &mut dyn EvictionPolicy) -> Result<(FarSeal, BoundaryMove), String> {
        let source = self.kinds[0].log[index].ext.clone();
        let fmt = self.far_policy.map_or(ExtentFormat::Nvfp4, |p| p.format);
        let (destination, movement) = self.open_extent(0, fmt, Some(source.id), policy)?;
        let seal = FarSeal { index, source, destination };
        self.pending_far_seal = Some(seal.clone());
        Ok((seal, movement))
    }

    fn check_far_seal(&self, seal: &FarSeal) -> Result<(), String> {
        let pending = self.pending_far_seal.as_ref().ok_or("no pending far extent seal")?;
        if pending.index != seal.index || !Arc::ptr_eq(&pending.source, &seal.source)
            || !Arc::ptr_eq(&pending.destination, &seal.destination)
            || self.kinds[0].log.get(seal.index).is_none_or(|h| !Arc::ptr_eq(&h.ext, &seal.source))
        {
            return Err("far extent seal does not match resident pending state".into());
        }
        Ok(())
    }

    /// The caller must successfully drain the pack stream first. Publish the
    /// descriptor before replacing the logical handle. A failed table write
    /// quarantines both allocations and blocks all session mutation until cancel.
    pub fn publish_far_seal(&mut self, seal: &FarSeal) -> Result<(), String> {
        self.check_far_seal(seal)?;
        self.write_table_replacing(0, Some((seal.index, &seal.destination)))?;
        *seal.destination.state.lock().unwrap() = ExtentState::Full;
        self.kinds[0].log[seal.index] = Held::new(seal.destination.clone(), self.holder, self.cfg.e);
        self.far_cursor = seal.index + 1;
        self.far_rows += self.cfg.e;
        self.counters.sealed_extents += 1;
        self.counters.sealed_source_bytes += seal.source.total_bytes();
        self.counters.sealed_destination_bytes += seal.destination.total_bytes();
        self.pending_far_seal.take();
        Ok(())
    }

    /// Only after a successful device/context drain: restore the old descriptor
    /// even if publication partially wrote it. On another write error keep both
    /// refs quarantined. The caller still owns `seal` and drops it after success.
    pub fn cancel_far_seal_after_drain(&mut self, seal: &FarSeal) -> Result<(), String> {
        self.check_far_seal(seal)?;
        self.write_table(0)?;
        self.pending_far_seal.take();
        Ok(())
    }

    /// Move unshared extents of kind 0 into the topmost free KV runs, deepest first, so that
    /// `Elastic::release_free_kv` can hand the freed units back to the expert side (task
    /// quality-1m-default: after an image attach + far seal, the 36 MiB packed extents land below
    /// the 64 MiB FP8 sources they replace and strand ~1,500 free units inside the carve).
    /// Only runs strictly shallower than an extent's current place and inside the current carve are
    /// used, so no expert slot moves. Each move is a synchronous device copy of the extent followed by
    /// a table rewrite. Returns (extents moved, bytes copied). The caller must be idle (no queued work
    /// reads the old addresses) and calls `release_free_kv` afterwards.
    pub fn compact_extents(&mut self) -> Result<(u64, u64), String> {
        if self.plan.is_some() || self.far_seal_pending() { return Err("compaction while an append or seal is pending".into()); }
        // top (lowest unit index) first, so that space opens ahead of the extents below it; a move may overlap
        // the extent's own old units (the 7-unit holes a seal leaves are smaller than a 9-unit packed extent),
        // so bytes are copied from the highest address down in chunks no longer than the shift
        let mut order: Vec<usize> = (0..self.kinds[0].log.len()).collect();
        order.sort_by_key(|&i| self.kinds[0].log[i].ext.units.first);
        let (mut moved, mut bytes) = (0u64, 0u64);
        for i in order {
            let old = self.kinds[0].log[i].ext.clone();
            if Arc::strong_count(&old) != 2 || old.holders() != 1 { continue; }
            let state = *old.state.lock().unwrap();
            let claim = old.claims.lock().unwrap().iter().find(|c| c.0 == self.holder).map(|c| c.1);
            let Some(claim) = claim else { continue; };
            let (of, nu) = (old.units.first, old.units.units);
            let Some(target) = self.elastic.find_kv_run_above(nu, of) else { continue; };
            let Some(u) = self.elastic.claim_kv_range(target, nu, of) else { continue; };
            let n = old.total_bytes();
            let verify = std::env::var_os("INKLING_COMPACT_VERIFY").is_some();
            let before = if verify { let mut b = vec![0u8; n as usize]; self.mem.read(Loc::dev(old.units.offset), &mut b)?; Some(b) } else { None };
            let shift = u.offset - old.units.offset; // > 0: the new run is at higher addresses
            let chunk = shift.min(n).max(1);
            let mut end = n;
            while end > 0 {
                let c = chunk.min(end);
                let a = end - c;
                self.mem.copy(&[CopyOp { dst: Loc::dev(u.offset + a), src: Loc::dev(old.units.offset + a), bytes: c }])?;
                end = a;
            }
            if let Some(b) = before {
                let mut a = vec![0u8; n as usize];
                self.mem.read(Loc::dev(u.offset), &mut a)?;
                if a != b { return Err(format!("compaction verify: extent {i} bytes changed in the move")); }
            }
            let new = Arc::new(Extent { id: next_id(), supersedes: Some(old.id), kind: old.kind, dtype: old.dtype, streams: old.streams,
                e: old.e, row_bytes: old.row_bytes, units: u, state: Mutex::new(state), claims: Mutex::new(Vec::new()) });
            self.write_table_replacing(0, Some((i, &new)))?;
            // task joint-kv-default: a relocated extent keeps its raw-fallback marking (a pressured image mount
            // without a sidecar pins its imported extents raw; settle's compaction must not undo that and leave a
            // synchronous bulk seal for the first reply).
            if self.joint_fallback.remove(&old.id) { self.joint_fallback.insert(new.id); }
            self.kinds[0].log[i] = Held::new(new, self.holder, claim);
            drop(old); // frees the old run, including the units the new run overlaps
            if target + nu > of { self.elastic.remark_kv_used(of, target + nu - of); }
            moved += 1;
            bytes += n;
        }
        Ok((moved, bytes))
    }

    // ---------------------------------------------------------------- append

    /// Plan an append of `t` positions at n: make the tail writable, open the extents the rows
    /// need, decide in-place vs staged per ring, publish the table. Kernels then write global
    /// rows at `global_loc` and ring rows at `ring_write_loc` (or into their own staging).
    pub fn begin_append(&mut self, t: u64, policy: &mut dyn EvictionPolicy) -> Result<&AppendPlan, KvError> {
        if self.plan.is_some() || self.far_seal_pending() {
            return Err(KvError::Busy);
        }
        if t > self.cfg.t_max as u64 {
            return Err(KvError::TooLong { t, t_max: self.cfg.t_max });
        }
        // Extent allocation rounds up, but those spare rows are not logical context capacity.
        if self.n.checked_add(t).is_none_or(|end| end > self.cfg.capacity) {
            return Err(KvError::CapacityExceeded);
        }
        let e = self.cfg.e;
        let mut plan = AppendPlan { n0: self.n, t, ..Default::default() };
        for k in 0..self.kinds.len() {
            let mut opened = 0;
            if self.kinds[k].spec.global.is_some() {
                let r = self.make_tail_writable(k, policy, &mut plan.moves);
                plan.cow_bytes += res(r).inspect_err(|_| self.rollback_opened(&plan))?;
                let dtype = self.global_spec(k).dtype_new;
                while (self.kinds[k].log.len() as u64) * e < self.n + t {
                    match self.open_extent(k, dtype, None, policy) {
                        Ok((ext, mv)) => {
                            plan.moves.push(mv);
                            let h = Held::new(ext, self.holder, 0);
                            self.kinds[k].log.push(h);
                            opened += 1;
                        }
                        Err(er) => {
                            plan.opened.push(opened);
                            self.rollback_opened(&plan);
                            return Err(KvError::Resource(er));
                        }
                    }
                }
            }
            plan.opened.push(opened);
            plan.in_place.push(self.kinds[k].rings.iter().map(|r| t <= r.spec.extra as u64).collect());
            // in-place rows overwrite positions x - cap: those are no longer held, even if cancelled
            let n0 = self.n;
            for ring in self.kinds[k].rings.iter_mut() {
                if t <= ring.spec.extra as u64 {
                    let cap = ring.cap();
                    for x in n0..n0 + t {
                        ring.tags[(x % cap) as usize] = NO_TAG;
                    }
                }
            }
        }
        self.plan = Some(plan);
        for k in 0..self.kinds.len() {
            res(self.write_table(k))?;
        }
        Ok(self.plan.as_ref().unwrap())
    }

    fn rollback_opened(&mut self, plan: &AppendPlan) {
        for (k, &o) in plan.opened.iter().enumerate() {
            for _ in 0..o {
                self.kinds[k].log.pop();
            }
        }
    }

    /// Abandon the planned append: extents it opened are released; ring slots were not written
    /// beyond what the state at n needs (in-place only when T <= extra), so nothing else changes.
    pub fn cancel(&mut self) -> Result<(), String> {
        let plan = self.plan.take().ok_or("no append in progress")?;
        self.rollback_opened(&plan);
        for k in 0..self.kinds.len() {
            self.write_table(k)?;
        }
        Ok(())
    }

    /// Commit the planned append. `staged(k, r, stream, j)` gives where the step keeps ring row j
    /// (0..T) of a staged ring; only the last `min(T, cap)` rows are copied into the ring.
    pub fn commit(&mut self, staged: &dyn Fn(usize, usize, usize, u64) -> Loc) -> Result<(), String> {
        let plan = self.plan.take().ok_or("no append in progress")?;
        let (n0, t) = (plan.n0, plan.t);
        let mut ops = Vec::new();
        for k in 0..self.kinds.len() {
            for (r, ring) in self.kinds[k].rings.iter().enumerate() {
                if plan.in_place[k][r] {
                    continue;
                }
                let keep_rows = t.min(ring.cap());
                let j0 = t - keep_rows;
                for s in 0..ring.spec.row_bytes.len() {
                    let rb = ring.spec.row_bytes[s];
                    for (slot, off, rows) in slot_runs(ring.cap(), n0 + j0, keep_rows) {
                        // staged rows of one stream are contiguous for consecutive j (the step's layout)
                        let src = staged(k, r, s, j0 + off);
                        debug_assert!(rows == 1 || staged(k, r, s, j0 + off + 1).off == src.off + rb, "staged rows must be contiguous");
                        ops.push(CopyOp { dst: Loc::dev(ring.base + ring.stream_off[s] + slot * rb), src, bytes: rows * rb });
                    }
                }
            }
        }
        let bytes: u64 = ops.iter().map(|o| o.bytes).sum();
        self.mem.copy(&ops)?;
        self.counters.ring_copy_bytes += bytes;
        let e = self.cfg.e;
        self.n = n0 + t;
        for k in 0..self.kinds.len() {
            for ring in self.kinds[k].rings.iter_mut() {
                let cap = ring.cap();
                for x in (n0 + t).saturating_sub(cap).max(n0)..n0 + t {
                    ring.tags[(x % cap) as usize] = Tag { pos: x as i64, epoch: self.epoch };
                }
            }
            // claims: full extents E rows, the tail n % E
            for (i, h) in self.kinds[k].log.iter().enumerate().skip((n0 / e) as usize) {
                let start = i as u64 * e;
                if start + e > n0 || i as u64 == n0 / e {
                    let rows = (self.n - start).min(e);
                    h.set_claim(rows);
                    if rows == e {
                        let mut st = h.ext.state.lock().unwrap();
                        if *st == ExtentState::Open {
                            *st = ExtentState::Full;
                        }
                    }
                }
            }
            // the table already says len = n0 + T and lists every extent (written by begin_append)
        }
        Ok(())
    }

    // ---------------------------------------------------------------- truncate

    /// Keep positions [0, p). Allowed directly iff every ring still holds the state at p
    /// (p >= n - R on an uninterrupted lineage); otherwise `NeedsReplay`.
    pub fn truncate(&mut self, p: u64) -> Result<(), KvError> {
        if self.plan.is_some() || self.far_seal_pending() {
            return Err(KvError::Busy);
        }
        if p > self.n {
            return Err(KvError::Resource(format!("truncate to {p} beyond computed length {}", self.n)));
        }
        if p == self.n {
            return Ok(());
        }
        if p % self.cfg.e != 0 && self.kinds.iter().any(|k| k.log.get((p / self.cfg.e) as usize)
            .is_some_and(|h| h.ext.dtype.is_packed()))
        {
            return Err(KvError::NeedsReplay { position: p });
        }
        for kind in &self.kinds {
            for ring in &kind.rings {
                if !ring.holds_boundary(p, None) {
                    return Err(KvError::NeedsReplay { position: p });
                }
            }
        }
        self.epoch = self.epoch.checked_add(1).ok_or_else(||KvError::Resource("state epoch exhausted".into()))?;
        for kind in self.kinds.iter_mut() {
            for ring in kind.rings.iter_mut() {
                for t in ring.tags.iter_mut() {
                    if t.pos >= p as i64 {
                        *t = NO_TAG;
                    }
                }
            }
        }
        res(self.set_global_len(p))?;
        Ok(())
    }

    /// Benchmark-only (task exact-kv-mode): drop the KV at and beyond p (a multiple of E) without the ring-horizon
    /// check. The sliding-window and conv rings keep their state for the old frontier, so the model output after
    /// this is not meaningful; the cost of a step (kernels, KV bytes, expert placement) is that of a context of p.
    pub fn truncate_for_timing(&mut self, p: u64) -> Result<(), KvError> {
        if self.plan.is_some() || self.far_seal_pending() { return Err(KvError::Busy); }
        if p >= self.n || p % self.cfg.e != 0 { return Err(KvError::Resource(format!("timing truncate to {p}: needs p < n and p % E == 0"))); }
        self.epoch = self.epoch.checked_add(1).ok_or_else(|| KvError::Resource("state epoch exhausted".into()))?;
        res(self.set_global_len(p))?;
        Ok(())
    }

    /// Drop extents wholly at or beyond p (parked if another holder keeps them) and claim the tail.
    fn set_global_len(&mut self, p: u64) -> Result<(),String> {
        let e = self.cfg.e;
        self.n = p;
        for k in 0..self.kinds.len() {
            let keep = p.div_ceil(e) as usize;
            if k == 0 {
                // Only inspect extents being removed. Speculative rollback must
                // not introduce a fresh whole-log policy scan on every step.
                let removed = self.kinds[k].log.iter().skip(keep)
                    .filter(|h| h.ext.dtype.is_lossy()).count() as u64 * e;
                self.far_rows = self.far_rows.saturating_sub(removed);
                self.far_cursor = self.far_cursor.min(keep);
            }
            self.kinds[k].log.truncate(keep);
            if p % e != 0 {
                let h = &self.kinds[k].log[keep - 1];
                h.set_claim(p % e);
                // a full extent becomes the tail again; a durable one stays durable (it is copied
                // before any write, so the bytes on disk stay valid)
                let mut st = h.ext.state.lock().unwrap();
                if *st == ExtentState::Full && h.ext.holders() == 1 {
                    *st = ExtentState::Open;
                }
            }
            self.write_table(k)?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------- snapshot / restore / fork

    pub fn snapshot_bytes(&self) -> u64 {
        self.kinds.iter().flat_map(|k| k.rings.iter()).map(|r| r.spec.snapshot_bytes()).sum()
    }

    /// Capture extents and each ring's last `keep` positions. GPU placement is strictly
    /// no-move: no expert owner/table can be invalidated, even if lower free holes exist.
    /// Callers wanting reclamation must use snapshot_with_policy and apply/reconcile its moves.
    pub fn snapshot(&mut self, placement: Placement) -> Result<Snapshot, KvError> {
        if self.plan.is_some() || self.far_seal_pending() || self.failed_snapshot_backing.is_some() {
            return Err(KvError::Busy);
        }
        let bytes = self.snapshot_bytes();
        let (loc, backing) = match placement {
            Placement::Gpu => {
                let unit = self.elastic.kv_unit();
                let (u, _) = self.elastic.alloc_kv_no_moves(bytes.div_ceil(unit), 1)
                    .map_err(KvError::SnapshotAllocation)?;
                (Loc::dev(u.offset), Backing::Gpu(u))
            }
            Placement::Host => self.snapshot_host_backing(bytes)?,
        };
        self.snapshot_copy(loc, backing, bytes)
    }

    /// Explicitly permit GPU boundary moves. The caller owns all external slot-table repair:
    /// apply returned moves before any reader; on ANY error reconcile final Elastic ownership
    /// (allocation/copy can fail after owners changed). Host placement never invokes the policy.
    pub fn snapshot_with_policy(&mut self, placement: Placement, policy: &mut dyn EvictionPolicy)
        -> Result<(Snapshot, Vec<BoundaryMove>), KvError>
    {
        if self.plan.is_some() || self.far_seal_pending() || self.failed_snapshot_backing.is_some() {
            return Err(KvError::Busy);
        }
        let bytes = self.snapshot_bytes();
        let (loc, backing, moves) = match placement {
            Placement::Gpu => {
                let unit = self.elastic.kv_unit();
                let (u, mv) = res(self.elastic.alloc_kv(bytes.div_ceil(unit), 1, policy))?;
                (Loc::dev(u.offset), Backing::Gpu(u), vec![mv])
            }
            Placement::Host => {
                let (loc, backing) = self.snapshot_host_backing(bytes)?;
                (loc, backing, Vec::new())
            }
        };
        self.snapshot_copy(loc, backing, bytes).map(|snapshot| (snapshot, moves))
    }

    fn snapshot_host_backing(&self, bytes: u64) -> Result<(Loc, Backing), KvError> {
        let b = self.host_pool.alloc(bytes).ok_or(KvError::Resource("snapshot host pool full".into()))?;
        Ok((Loc::host(b.off), Backing::Host(b)))
    }

    fn snapshot_copy(&mut self, loc: Loc, backing: Backing, bytes: u64) -> Result<Snapshot, KvError> {
        let ops = self.ring_copy_ops(loc, self.n, true);
        if let Err(e) = self.mem.copy(&ops) {
            self.failed_snapshot_backing = Some(backing);
            return Err(KvError::Resource(e));
        }
        self.counters.snapshot_copy_bytes += bytes;
        let holder = next_id();
        let logs = self.kinds.iter().map(|k| self.share_log(&k.log, holder, self.n)).collect();
        Ok(Snapshot { holder, n: self.n, epoch: self.epoch, logs, copy: Arc::new(RingCopy { loc, bytes, _backing: backing }) })
    }

    /// A failed snapshot copy may have queued writes into its private backing. The caller
    /// must successfully drain the Mem backend/device context before calling this method.
    pub fn release_failed_snapshot_after_drain(&mut self) {
        self.failed_snapshot_backing.take();
    }

    fn share_log(&self, log: &[Held], holder: u64, n: u64) -> Vec<Held> {
        let e = self.cfg.e;
        log.iter().take(n.div_ceil(e) as usize).enumerate().map(|(i, h)| h.share(holder, (n - i as u64 * e).min(e))).collect()
    }

    /// Copies between the rings (positions [n - keep, n)) and a snapshot buffer at `buf`.
    /// Snapshot layout: kind, ring, stream, then `keep` rows indexed by x - (n - keep).
    fn ring_copy_ops(&self, buf: Loc, n: u64, to_buf: bool) -> Vec<CopyOp> {
        let mut ops = Vec::new();
        let mut off = 0;
        for kind in &self.kinds {
            for ring in &kind.rings {
                let keep = ring.spec.keep as u64;
                let a = n.saturating_sub(keep);
                for (s, &rb) in ring.spec.row_bytes.iter().enumerate() {
                    for (slot, o, rows) in slot_runs(ring.cap(), a, n - a) {
                        let b = buf.add(off + (a + o + keep - n) * rb);
                        let sl = Loc::dev(ring.base + ring.stream_off[s] + slot * rb);
                        let bytes = rows * rb;
                        ops.push(if to_buf { CopyOp { dst: b, src: sl, bytes } } else { CopyOp { dst: sl, src: b, bytes } });
                    }
                    off += keep * rb;
                }
            }
        }
        ops
    }

    /// Make the resident state equal to the snapshot's. Ring rows are copied back unless the tags
    /// prove the rings still hold exactly those rows (nothing rewritten since the snapshot).
    pub fn restore(&mut self, s: &Snapshot) -> Result<bool, KvError> {
        if self.plan.is_some() || self.far_seal_pending() {
            return Err(KvError::Busy);
        }
        let fast = self.kinds.iter().all(|k| k.rings.iter().all(|r| r.holds_boundary(s.n, Some(s.epoch))));
        self.epoch = self.epoch.checked_add(1).ok_or_else(||KvError::Resource("state epoch exhausted".into()))?;
        if fast {
            for kind in self.kinds.iter_mut() {
                for ring in kind.rings.iter_mut() {
                    for t in ring.tags.iter_mut() {
                        if t.pos >= s.n as i64 || t.epoch > s.epoch {
                            *t = NO_TAG;
                        }
                    }
                }
            }
            self.counters.restores_without_copy += 1;
        } else {
            let ops = self.ring_copy_ops(s.copy.loc, s.n, false);
            res(self.mem.copy(&ops))?;
            self.counters.restore_copy_bytes += s.copy.bytes;
            let ep = self.epoch;
            for kind in self.kinds.iter_mut() {
                for ring in kind.rings.iter_mut() {
                    ring.tags.fill(NO_TAG);
                    let cap = ring.cap();
                    for x in s.n.saturating_sub(ring.spec.keep as u64)..s.n {
                        ring.tags[(x % cap) as usize] = Tag { pos: x as i64, epoch: ep };
                    }
                }
            }
        }
        // global: the snapshot's extents, claimed by the session
        self.n = s.n;
        for k in 0..self.kinds.len() {
            let log = self.share_log(&s.logs[k], self.holder, s.n);
            self.kinds[k].log = log;
            res(self.write_table(k))?;
        }
        self.reset_far_seal_cursor();
        Ok(!fast)
    }

    /// A logical child of a snapshot: shares every extent and the ring copy, copies nothing.
    pub fn fork(&self, s: &Snapshot) -> Snapshot {
        let holder = next_id();
        Snapshot {
            holder,
            n: s.n,
            epoch: s.epoch,
            logs: s.logs.iter().map(|l| self.share_log(l, holder, s.n)).collect(),
            copy: s.copy.clone(),
        }
    }

    /// Background-read hook: a reference to full extent `i` of kind k (None if it is not full).
    pub fn read_full_extent(&self, k: usize, i: usize) -> Option<ExtentReader> {
        let h = self.kinds[k].log.get(i)?;
        let st = *h.ext.state.lock().unwrap();
        (st != ExtentState::Open).then(|| ExtentReader { held: h.share(next_id(), self.cfg.e) })
    }

    // ---------------------------------------------------------------- accounting

    /// Device bytes the session's extents occupy (units, so including alignment), per kind.
    pub fn extent_bytes(&self) -> Vec<u64> {
        self.kinds.iter().map(|k| k.log.iter().map(|h| h.ext.units.bytes).sum()).collect()
    }
    pub fn fixed_bytes(&self) -> u64 {
        self.cfg.fixed_regions().iter().map(|r| r.1).sum()
    }
}

// ------------------------------------------------------------------------------------------------
// tests (CPU backend, small synthetic dimensions; the real dimensions run in `inkling-rt kv-*`)
// ------------------------------------------------------------------------------------------------
#[cfg(test)]
mod tests;

#[cfg(test)]
mod far_tests {
    use super::*;
    use crate::arena::{Layout, LayoutSpec, NoEviction, Owner, SlotId, MIB};
    use crate::mem::Space;

    // Sparse CPU backend: exercise real target geometry and arena ownership
    // without allocating hundreds of MiB or pretending to quantize payloads.
    #[derive(Default)]
    struct MockMem {
        bytes: BTreeMap<(u8, u64), u8>,
        writes: usize,
        fail_write: bool,
    }
    fn key(loc: Loc) -> (u8, u64) { (if loc.space == Space::Dev { 0 } else { 1 }, loc.off) }
    impl Mem for MockMem {
        fn dev_base(&self) -> u64 { 0 }
        fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
            for op in ops {
                let (space, start) = key(op.src);
                let values: Vec<_> = self.bytes.range((space, start)..(space, start+op.bytes))
                    .map(|(&(_, off), &value)| (off-start, value)).collect();
                self.zero(op.dst, op.bytes)?;
                let (space, start) = key(op.dst);
                for (off, value) in values { self.bytes.insert((space, start+off), value); }
            }
            Ok(())
        }
        fn write(&mut self, dst: Loc, data: &[u8]) -> Result<(), String> {
            self.writes += 1;
            let (space, start) = key(dst);
            for (i, &value) in data.iter().enumerate() { self.bytes.insert((space, start+i as u64), value); }
            if std::mem::take(&mut self.fail_write) { Err("injected error after descriptor bytes were written".into()) }
            else { Ok(()) }
        }
        fn read(&mut self, src: Loc, out: &mut [u8]) -> Result<(), String> {
            let (space, start) = key(src);
            for (i, value) in out.iter_mut().enumerate() { *value = *self.bytes.get(&(space, start+i as u64)).unwrap_or(&0); }
            Ok(())
        }
        fn zero(&mut self, dst: Loc, bytes: u64) -> Result<(), String> {
            let (space, start) = key(dst);
            let keys: Vec<_> = self.bytes.range((space, start)..(space, start+bytes)).map(|(&k, _)| k).collect();
            for k in keys { self.bytes.remove(&k); }
            Ok(())
        }
    }
    fn config(capacity: u64) -> KvConfig {
        KvConfig::target(4096, capacity, Dtype::Fp8, Dtype::Fp8, 64, 64, 64, 64)
    }
    fn manager(capacity: u64) -> KvManager<MockMem> {
        let cfg = config(capacity);
        let policy = FarKvPolicy::with_near_extents_and_format(&cfg, 1, ExtentFormat::Nvfp4).unwrap();
        let layout = Layout::plan(&LayoutSpec { arena_bytes: 512*MIB, resident: vec![], fixed: cfg.fixed_regions(),
            slot_unit: 4*MIB, min_slot_units: 0, kv_unit: 4*MIB, min_kv_units: 0, fixed_align: 4*MIB }).unwrap();
        let offsets: Vec<_> = layout.regions.iter().skip(1).map(|r| r.offset).collect();
        let mut m = KvManager::new(cfg, MockMem::default(), Elastic::new(&layout), &offsets, HostPool::new(0, 256*MIB)).unwrap();
        m.enable_far_policy(policy).unwrap();
        m
    }
    fn advance(m: &mut KvManager<MockMem>, end: u64) {
        while m.n < end {
            m.begin_append((end-m.n).min(64), &mut NoEviction).unwrap();
            m.commit(&|_, _, _, _| panic!("all 64-row appends are in place")).unwrap();
        }
    }
    fn table(m: &mut KvManager<MockMem>) -> Vec<u8> {
        let mut out = vec![0; m.cfg.table_bytes(0) as usize];
        m.mem.read(m.table_loc(0), &mut out).unwrap();
        out
    }
    fn packed_code_offset(m: &KvManager<MockMem>, index: usize) -> usize {
        16 + 16*m.kinds[0].rings.len() + 8*m.cfg.max_extents() as usize + index
    }

    #[test]
    fn far_policy_geometry_and_single_quantum_alignment() {
        let cfg = config(32768);
        let p = FarKvPolicy::with_near_extents_and_format(&cfg, 1, ExtentFormat::Nvfp4).unwrap();
        assert_eq!((p.near_rows, p.rollback_rows, p.retain_rows(), p.kv_unit()), (4096, 64, 4160, 4*MIB));
        let wide = FarKvPolicy::with_near_extents_and_format(&cfg, 16, ExtentFormat::Nvfp4).unwrap();
        assert_eq!(wide.retain_rows(), 65_600);
        assert_eq!(wide.eligible_end(69_696), 4096);
        assert_eq!(wide.eligible_end(69_695), 4095);
        assert!(FarKvPolicy::with_near_extents(&cfg, 0).is_err());
        let g = cfg.kinds[0].global.as_ref().unwrap();
        assert_eq!(g.row_bytes(ExtentFormat::Nvfp4), 576);
        assert_eq!(g.extent_bytes(cfg.e, ExtentFormat::Nvfp4), 36*MIB);
        assert_eq!(g.extent_bytes(cfg.e, Dtype::Fp8), 64*MIB);
        assert_eq!(ExtentFormat::Nvfp4.code(), 2);
        let mut bad = cfg.clone(); bad.e = 512;
        assert!(FarKvPolicy::target(&bad).is_err());
        bad = cfg.clone(); bad.kinds[0].global.as_mut().unwrap().dtype_new = Dtype::Bf16;
        assert!(FarKvPolicy::target(&bad).is_err());
        bad = KvConfig::target(4096, 32768, Dtype::Fp8, Dtype::Bf16, 64, 64, 64, 64);
        assert!(FarKvPolicy::target(&bad).is_err());
        assert!(FarKvPolicy::target(&cfg.clone().with_draft(64)).is_err());
        let mut m = manager(32768);
        m.enable_far_policy(p).unwrap();
        assert!(m.enable_far_policy(wide).is_err());
        assert_eq!(m.far_policy(), Some(p));
        let (raw, _) = m.open_extent(0, Dtype::Fp8, None, &mut NoEviction).unwrap();
        let (packed, _) = m.open_extent(0, ExtentFormat::Nvfp4, None, &mut NoEviction).unwrap();
        assert_eq!((raw.units.first, raw.units.units), (0, 16));
        assert_eq!((packed.units.first, packed.units.units), (16, 9), "do not round compact allocation to nine-unit alignment");
        drop((raw, packed));
        assert_eq!(m.elastic.stats().kv_used, 0);
    }

    #[test]
    fn elastic_skips_snapshot_and_reader_owners_and_retries_after_drop() {
        let mut m = manager(32768);
        advance(&mut m, 3*4096+64);
        assert_eq!(m.far_append_requests(1), vec![]);
        let snapshot = m.snapshot(Placement::Host).unwrap();
        assert_eq!(m.next_elastic_far_seal_index(), None);
        drop(snapshot);
        let reader = m.kinds[0].log[0].ext.clone();
        assert_eq!(m.next_elastic_far_seal_index(), Some(1));
        let (seal, _) = m.prepare_elastic_far_seal(1, &mut NoEviction).unwrap();
        m.publish_far_seal(&seal).unwrap();
        drop(seal);
        assert_eq!(m.far_rows(), 4096);
        assert_eq!(m.next_elastic_far_seal_index(), None);
        drop(reader);
        assert_eq!(m.next_elastic_far_seal_index(), Some(0));
        let (seal, _) = m.prepare_elastic_far_seal(0, &mut NoEviction).unwrap();
        m.cancel_far_seal_after_drain(&seal).unwrap();
        drop(seal);
        assert_eq!(m.next_elastic_far_seal_index(), Some(0));
    }

    #[test]
    fn append_forecast_matches_snapshot_tail_cow_and_boundary_demand() {
        let mut m = manager(32768);
        advance(&mut m, 4096+64);
        let snapshot = m.snapshot(Placement::Host).unwrap();
        // Same-prefix snapshot permits appending beyond its claim without COW.
        assert!(m.far_append_requests(1).is_empty());
        advance(&mut m, 4096+128);
        let later = m.snapshot(Placement::Host).unwrap();
        m.truncate(4096+64).unwrap();
        assert_eq!(m.far_append_requests(1), vec![(16,1)]);
        drop(later);
        assert!(m.far_append_requests(1).is_empty());
        drop(snapshot);
        advance(&mut m, 8192);
        assert_eq!(m.far_append_requests(1), vec![(16,1)]);
        assert_eq!(m.next_elastic_far_seal_index(), None, "near + rollback still retained");
    }

    #[test]
    fn far_age_includes_rollback_and_skips_hard_cap() {
        let mut m = manager(32768);
        advance(&mut m, 8192);
        assert_eq!(m.next_far_seal_index(), None);
        advance(&mut m, 8255);
        assert_eq!(m.next_far_seal_index(), None);
        advance(&mut m, 8256);
        assert_eq!(m.next_far_seal_index(), Some(0));
        m.begin_append(1, &mut NoEviction).unwrap();
        assert_eq!(m.next_far_seal_index(), None);
        m.cancel().unwrap();
        let mut cap = manager(8256);
        advance(&mut cap, 8256);
        assert_eq!(cap.next_far_seal_index(), None, "no future reader at the hard capacity");
    }

    #[test]
    fn far_failed_pack_and_publication_keep_both_allocations_until_cancel() {
        let mut m = manager(32768);
        advance(&mut m, 8256);
        let before = table(&mut m);
        let old = m.kinds[0].log[0].ext.id;
        let used = m.elastic.stats().kv_used;
        let writes = m.mem.writes;
        let (seal, _) = m.prepare_far_seal(0, &mut NoEviction).unwrap();
        assert_eq!(m.mem.writes, writes, "allocation must expose BoundaryMove before any device/table write");
        assert_eq!(m.kinds[0].log[0].ext.id, old);
        assert_eq!(m.elastic.stats().kv_used, used+9);
        let retained = seal.clone();
        drop(seal);
        assert!(m.far_seal_pending());
        assert!(matches!(m.begin_append(1, &mut NoEviction), Err(KvError::Busy)));
        assert!(matches!(m.truncate(8192), Err(KvError::Busy)));
        assert!(matches!(m.snapshot(Placement::Host), Err(KvError::Busy)));
        assert!(m.reset().is_err());
        // A failed/partial pack has not changed the old table or logical handle.
        m.mem.write(Loc::dev(retained.dst_offset()), &[0xa5]).unwrap();
        assert_eq!(table(&mut m), before);
        m.cancel_far_seal_after_drain(&retained).unwrap();
        assert_eq!(m.elastic.stats().kv_used, used+9, "caller still owns destination");
        drop(retained);
        assert_eq!(m.elastic.stats().kv_used, used);

        let (seal, _) = m.prepare_far_seal(0, &mut NoEviction).unwrap();
        m.mem.fail_write = true;
        assert!(m.publish_far_seal(&seal).is_err());
        assert_eq!(m.kinds[0].log[0].ext.id, old);
        let code_offset = packed_code_offset(&m, 0);
        assert_eq!(table(&mut m)[code_offset], 2, "simulate descriptor write before reported failure");
        m.mem.fail_write = true;
        assert!(m.cancel_far_seal_after_drain(&seal).is_err());
        assert!(m.far_seal_pending());
        m.cancel_far_seal_after_drain(&seal).unwrap();
        assert_eq!(table(&mut m), before);
        drop(seal);
        assert_eq!(m.elastic.stats().kv_used, used);
        assert_eq!(m.counters.sealed_extents, 0);
    }

    #[test]
    fn far_snapshots_pin_original_bytes_and_direct_rollback_keeps_fp8_tail() {
        let mut m = manager(32768);
        advance(&mut m, 8256);
        let original_id = m.kinds[0].log[0].ext.id;
        let original_loc = m.global_loc(0, 0, 0, 0);
        m.mem.write(original_loc, &[0x31]).unwrap();
        let old_snapshot = m.snapshot(Placement::Host).unwrap();
        let before = m.elastic.stats().kv_used;
        let (seal, _) = m.prepare_far_seal(0, &mut NoEviction).unwrap();
        assert_eq!((seal.rows(), seal.streams(), seal.src_row_bytes(), seal.dst_row_bytes()), (4096, 8, 1024, 576));
        m.mem.write(Loc::dev(seal.dst_offset()), &[0x72]).unwrap();
        m.publish_far_seal(&seal).unwrap();
        let packed_id = seal.dst_id();
        drop(seal);
        assert_eq!(m.elastic.stats().kv_used, before+9, "old snapshot pins all sixteen original units");
        assert_eq!(old_snapshot.logs[0][0].ext.id, original_id);
        assert_eq!(old_snapshot.logs[0][0].ext.dtype, ExtentFormat::Fp8);
        let mut byte = [0]; m.mem.read(original_loc, &mut byte).unwrap(); assert_eq!(byte, [0x31]);
        assert_eq!((m.far_rows(), m.near_rows()), (4096, 4160));
        let packed_snapshot = m.snapshot(Placement::Host).unwrap();
        m.truncate(8192).unwrap();
        assert_eq!((m.far_rows(), m.near_rows()), (4096, 4096));
        m.begin_append(1, &mut NoEviction).unwrap();
        assert_eq!(m.kinds[0].log.last().unwrap().ext.dtype, ExtentFormat::Fp8);
        assert_eq!(m.kinds[0].log.last().unwrap().ext.row_bytes, 1024);
        m.cancel().unwrap();
        m.restore(&old_snapshot).unwrap();
        assert_eq!(m.kinds[0].log[0].ext.id, original_id);
        assert_eq!(m.far_rows(), 0);
        m.restore(&packed_snapshot).unwrap();
        assert_eq!(m.kinds[0].log[0].ext.id, packed_id);
        assert_eq!(m.far_rows(), 4096);
        assert_eq!(m.next_far_seal_index(), None);
        assert_eq!(m.truncate(4095), Err(KvError::NeedsReplay { position: 4095 }));
        drop(old_snapshot);
        assert_eq!(m.elastic.stats().kv_used, before+9-16);
    }

    struct PickFirst { calls: usize }
    impl EvictionPolicy for PickFirst {
        fn choose_victims(&mut self, units: u64, resident: &[(SlotId, Owner)]) -> Vec<SlotId> {
            self.calls += 1;
            resident.iter().take(units as usize).map(|(id, _)| *id).collect()
        }
    }
    #[test]
    fn far_prepare_returns_boundary_moves_and_failed_allocation_keeps_old_state() {
        let mut m = manager(32768);
        advance(&mut m, 8256);
        let mut count = 0;
        while m.elastic.alloc_slot(1, count).is_some() { count += 1; }
        let owners = m.elastic.resident();
        let used = m.elastic.stats().kv_used;
        assert!(m.prepare_far_seal(0, &mut NoEviction).is_err());
        assert_eq!(m.elastic.resident(), owners);
        assert_eq!(m.elastic.stats().kv_used, used);
        assert!(!m.far_seal_pending());
        let writes = m.mem.writes;
        let mut policy = PickFirst { calls: 0 };
        let (seal, movement) = m.prepare_far_seal(0, &mut policy).unwrap();
        assert!(policy.calls > 0);
        assert_eq!(movement.units_carved, 9);
        assert_eq!(movement.evicted.len(), 9);
        assert_eq!(movement.relocated.len(), 9);
        assert_eq!(m.mem.writes, writes);
        let moved_owners = m.elastic.resident();
        m.cancel_far_seal_after_drain(&seal).unwrap();
        drop(seal);
        assert_eq!(m.elastic.stats().kv_used, used);
        assert_eq!(m.elastic.resident(), moved_owners, "cancel does not silently undo returned owner moves");
        assert_eq!(m.next_far_seal_index(), Some(0));
    }

    #[test]
    fn fp8k_extent_formats_have_exact_geometry_and_seal_units() {
        let kvc = KvConfig::target(4096, 1_048_576, Dtype::Fp8, Dtype::Fp8, 64, 64, 2048, 64);
        let g = kvc.kinds[0].global.as_ref().unwrap();
        assert_eq!(ExtentFormat::Fp8KNv4V.code(), 3);
        assert_eq!(ExtentFormat::Fp8KS0.code(), 4);
        assert!(ExtentFormat::Fp8KNv4V.is_packed());
        assert!(ExtentFormat::Fp8KS0.is_packed());
        assert!(!ExtentFormat::Fp8.is_packed());
        // 8 streams * 4096 * (1024 + 576) = 52,428,800 B = 50 MiB = 25 * 2 MiB
        assert_eq!(g.extent_bytes(4096, ExtentFormat::Fp8KNv4V), 50 * MIB);
        // 1 * 4096 * 1600 + 7 * 2 * 4096 * 576 = 39,583,744 B = 37.75 MiB -> 19 * 2 MiB
        assert_eq!(g.extent_bytes(4096, ExtentFormat::Fp8KS0), 39_583_744);
        let p_all = FarKvPolicy::with_near_extents_and_format(&kvc, 2, ExtentFormat::Fp8KNv4V).unwrap();
        assert_eq!(p_all.kv_unit(), 2 * MIB);
        assert_eq!(p_all.packed_units(), 25);
        assert_eq!(p_all.near_rows, 8192);
        let p_s0 = FarKvPolicy::with_near_extents_and_format(&kvc, 16, ExtentFormat::Fp8KS0).unwrap();
        assert_eq!(p_s0.kv_unit(), 2 * MIB);
        assert_eq!(p_s0.packed_units(), 19);

        // Seal lifecycle with Fp8KNv4V: 32 units (64 MiB FP8) -> 25 units (50 MiB FP8 K + NVFP4 V)
        let cfg = config(32768);
        let p_test = FarKvPolicy::with_near_extents_and_format(&cfg, 2, ExtentFormat::Fp8KNv4V).unwrap();
        let layout = Layout::plan(&LayoutSpec { arena_bytes: 512*MIB, resident: vec![], fixed: cfg.fixed_regions(),
            slot_unit: 4*MIB, min_slot_units: 0, kv_unit: p_test.kv_unit(), min_kv_units: 0, fixed_align: 2*MIB }).unwrap();
        let offsets: Vec<_> = layout.regions.iter().skip(1).map(|r| r.offset).collect();
        let mut m = KvManager::new(cfg, MockMem::default(), Elastic::new(&layout), &offsets, HostPool::new(0, 256*MIB)).unwrap();
        m.enable_far_policy(p_test).unwrap();
        advance(&mut m, 12_352); // 3 extents + 64 rollback -> extent 0 eligible
        let before = m.elastic.stats().kv_used;
        let (seal, _) = m.prepare_far_seal(0, &mut NoEviction).unwrap();
        assert_eq!(seal.dst_format(), ExtentFormat::Fp8KNv4V);
        m.publish_far_seal(&seal).unwrap();
        drop(seal);
        assert_eq!(m.elastic.stats().kv_used, before + 25 - 32);
        assert_eq!(m.kinds[0].log[0].ext.dtype, ExtentFormat::Fp8KNv4V);
        assert_eq!(m.kinds[0].log[0].ext.total_bytes(), 50 * MIB);
        assert_eq!(table(&mut m)[packed_code_offset(&m, 0)], 3);
    }
}
