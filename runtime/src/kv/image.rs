//! Portable state descriptors and private, allocator-owned image imports.
//! Every allocation returns its BoundaryMove to the Engine before payload writes.
use super::*;

pub(crate) const LIMIT: u64 = 1_048_576;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExtentDesc {
    pub dtype: ExtentFormat,
    pub rows: u64,
    /// Bytes in one stream/plane row, not a scalar dtype width. Never trusted
    /// until checked against the format and logical row geometry.
    pub row_bytes: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RingDesc {
    pub name: String,
    pub keep: u32,
    pub extra: u32,
    pub tile: u32,
    pub row_bytes: Vec<u64>,
    pub tags: Vec<(u64, u64)>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateDesc {
    pub n: u64,
    pub epoch: u64,
    pub e: u64,
    pub streams: u32,
    pub row_elems: u64,
    pub dtype_new: Dtype,
    pub extents: Vec<ExtentDesc>,
    pub rings: Vec<RingDesc>,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Span {
    pub loc: Loc,
    pub bytes: u64,
}

fn mul(a: u64, b: u64) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| "CORRUPT_CHECKPOINT: byte count overflow".into())
}
impl StateDesc {
    pub fn has_packed(&self) -> bool {
        self.extents.iter().any(|x| x.dtype == ExtentFormat::Nvfp4)
    }
    fn expected_row_bytes(&self, format: ExtentFormat) -> Result<u64, String> {
        match format {
            ExtentFormat::Fp8 => Ok(self.row_elems),
            ExtentFormat::Bf16 => mul(self.row_elems, 2),
            ExtentFormat::Nvfp4 => {
                // This image version describes the accepted target-only native
                // row:512 code bytes followed by64 scale bytes, eight heads.
                if self.row_elems != 1024
                    || self.streams != 8
                    || self.e != 4096
                    || self.dtype_new != Dtype::Fp8
                {
                    return Err("CORRUPT_CHECKPOINT: unsupported packed extent geometry".into());
                }
                Ok(576)
            }
            ExtentFormat::JointFp8 => Err("CORRUPT_CHECKPOINT: joint FP8 is a resident format".into()),
            ExtentFormat::Fp8KNv4V | ExtentFormat::Fp8KS0 => {
                Err("CORRUPT_CHECKPOINT: fp8k packed image persistence not yet supported".into())
            }
        }
    }
    /// Existing packed rows may survive a supported rewind into the seal
    /// rollback margin, so use the required near window here, not the stricter
    /// fresh-demotion cutoff. Engine computation identity separately binds the
    /// complete policy and quantization kernel.
    pub fn validate_far_policy(&self, policy: Option<FarKvPolicy>) -> Result<(), String> {
        if self.has_packed() && policy.is_none() {
            return Err("INCOMPATIBLE_STATE: packed image requires far-NVFP4 policy".into());
        }
        if let Some(policy) = policy {
            if self.dtype_new != Dtype::Fp8
                || self.extents.iter().any(|x| x.dtype == ExtentFormat::Bf16)
            {
                return Err("INCOMPATIBLE_STATE: far-NVFP4 image requires an FP8 raw tail".into());
            }
            let far_end = self.n.saturating_sub(policy.near_rows);
            for (i, x) in self.extents.iter().enumerate() {
                if x.dtype == ExtentFormat::Nvfp4 && mul(i as u64 + 1, self.e)? > far_end {
                    return Err("INCOMPATIBLE_STATE: packed extent enters the near window".into());
                }
            }
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.n > LIMIT
            || self.e == 0
            || self.e > LIMIT
            || self.epoch == u64::MAX
            || self.streams == 0
            || self.streams > 256
            || self.row_elems == 0
            || self.row_elems > 16384
            || self.extents.len() > 4096
            || self.extents.len() as u64 != self.n.div_ceil(self.e)
            || self.rings.len() != 3
        {
            return Err("CORRUPT_CHECKPOINT: invalid target state geometry".into());
        }
        for (i, x) in self.extents.iter().enumerate() {
            if x.rows != (self.n - i as u64 * self.e).min(self.e) {
                return Err("CORRUPT_CHECKPOINT: extent coverage differs from frontier".into());
            }
            if x.row_bytes != self.expected_row_bytes(x.dtype)? {
                return Err("CORRUPT_CHECKPOINT: extent format/row byte mismatch".into());
            }
            if x.dtype == ExtentFormat::Nvfp4 && x.rows != self.e {
                return Err(
                    "CORRUPT_CHECKPOINT: packed extent cannot be an open append tail".into(),
                );
            }
        }
        for (ri, r) in self.rings.iter().enumerate() {
            let cap = r
                .keep
                .checked_add(r.extra)
                .ok_or("CORRUPT_CHECKPOINT: ring overflow")?;
            if r.name != ["swa", "conv", "head"][ri]
                || r.keep == 0
                || r.extra == 0
                || cap > 65536
                || r.tile == 0
                || cap % r.tile != 0
                || r.keep % r.tile != 0
                || r.row_bytes.is_empty()
                || r.row_bytes.len() > 256
                || r.row_bytes.iter().any(|&n| n == 0 || n > 1 << 20)
                || r.tags.len() > cap as usize
            {
                return Err("CORRUPT_CHECKPOINT: invalid ring geometry".into());
            }
            let mut previous = None;
            for &(pos, epoch) in &r.tags {
                if pos < self.n.saturating_sub(cap as u64)
                    || pos >= self.n
                    || epoch > self.epoch
                    || previous.is_some_and(|p| p >= pos)
                {
                    return Err("CORRUPT_CHECKPOINT: invalid/duplicate ring tag".into());
                }
                previous = Some(pos);
            }
            for pos in self.n.saturating_sub(r.keep as u64)..self.n {
                if r.tags.binary_search_by_key(&pos, |x| x.0).is_err() {
                    return Err("CORRUPT_CHECKPOINT: required boundary row missing".into());
                }
            }
        }
        let mut total = 0u64;
        for i in 0..self.records() {
            total = total
                .checked_add(self.record_bytes(i)?)
                .ok_or("image size overflow")?;
        }
        if total > 128 << 30 {
            return Err("CORRUPT_CHECKPOINT: image payload exceeds bound".into());
        }
        Ok(())
    }
    pub fn validate_for(&self, cfg: &KvConfig) -> Result<(), String> {
        self.validate()?;
        if cfg.kinds.len() != 1
            || cfg.kinds[0].name != "target"
            || cfg.e != self.e
            || self.n > cfg.capacity
        {
            return Err("INCOMPATIBLE_STATE: target/extent/capacity mismatch".into());
        }
        let g = cfg.kinds[0]
            .global
            .as_ref()
            .ok_or("INCOMPATIBLE_STATE: no global kind")?;
        if (g.streams, g.row_elems, g.dtype_new) != (self.streams, self.row_elems, self.dtype_new)
            || cfg.kinds[0].rings.len() != self.rings.len()
        {
            return Err("INCOMPATIBLE_STATE: global/ring layout mismatch".into());
        }
        for (a, b) in self.rings.iter().zip(&cfg.kinds[0].rings) {
            if (a.name.as_str(), a.keep, a.extra, a.tile, &a.row_bytes)
                != (b.name.as_str(), b.keep, b.extra, b.tile, &b.row_bytes)
            {
                return Err("INCOMPATIBLE_STATE: ring layout mismatch".into());
            }
        }
        Ok(())
    }
    pub fn records(&self) -> usize {
        self.extents.len() + self.rings.len()
    }
    pub fn record_name(&self, i: usize) -> String {
        if i < self.extents.len() {
            format!("extent-{i:06}.bin")
        } else {
            format!("ring-{:03}.bin", i - self.extents.len())
        }
    }
    pub fn record_bytes(&self, i: usize) -> Result<u64, String> {
        if let Some(e) = self.extents.get(i) {
            mul(mul(mul(self.streams as u64, 2)?, e.rows)?, e.row_bytes)
        } else {
            let r = self
                .rings
                .get(i - self.extents.len())
                .ok_or("bad image record index")?;
            let sum = r
                .row_bytes
                .iter()
                .try_fold(0u64, |a, &b| a.checked_add(b).ok_or("ring byte overflow"))?;
            mul(sum, r.tags.len() as u64)
        }
    }
}

/// Local ownership must be moved into Engine quarantine if queued work cannot be drained.
pub(crate) struct ImportOwner {
    pub desc: StateDesc,
    pub publication_started: bool,
    holder: u64,
    logs: Vec<Held>,
}
impl ImportOwner {
    pub fn allocated(&self) -> usize {
        self.logs.len()
    }
}

fn join_spans(spans: Vec<Span>) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::new();
    for x in spans.into_iter().filter(|x| x.bytes != 0) {
        if let Some(p) = out.last_mut() {
            if p.loc.space == x.loc.space && p.loc.off.checked_add(p.bytes) == Some(x.loc.off) {
                p.bytes += x.bytes;
                continue;
            }
        }
        out.push(x);
    }
    out
}
impl<M: Mem> KvManager<M> {
    pub(crate) fn image_descriptor(&self) -> Result<StateDesc, String> {
        if self.plan.is_some() || self.failed_snapshot_backing.is_some() || self.far_seal_pending()
        {
            return Err("BUSY: state transfer/append pending".into());
        }
        if self.cfg.kinds.len() != 1 || self.kinds.len() != 1 {
            return Err("INCOMPATIBLE_STATE: images support target only".into());
        }
        let kind = &self.kinds[0];
        let g = kind.spec.global.as_ref().ok_or("missing global state")?;
        if kind.log.len() as u64 != self.n.div_ceil(self.cfg.e) {
            return Err("invalid resident extent count".into());
        }
        let mut extents = Vec::new();
        for (i, h) in kind.log.iter().enumerate() {
            let e = &h.ext;
            let rows = (self.n - i as u64 * self.cfg.e).min(self.cfg.e);
            if e.kind != 0
                || e.e != self.cfg.e
                || e.streams != g.streams
                || e.row_bytes != g.row_bytes(e.dtype)
                || (e.dtype == ExtentFormat::JointFp8 && rows != e.e)
                || (e.dtype.is_packed() && *e.state.lock().unwrap() == ExtentState::Open)
                || !e
                    .claims
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|&(owner, n)| owner == h.holder && n >= rows)
            {
                return Err("invalid resident extent ownership/geometry".into());
            }
            extents.push(ExtentDesc {
                dtype: if e.dtype == ExtentFormat::JointFp8 { ExtentFormat::Fp8 } else { e.dtype },
                rows,
                row_bytes: e.row_bytes,
            });
        }
        let rings = kind
            .rings
            .iter()
            .map(|r| {
                let mut tags = r
                    .tags
                    .iter()
                    .filter(|t| t.pos >= 0)
                    .map(|t| (t.pos as u64, t.epoch))
                    .collect::<Vec<_>>();
                tags.sort_unstable();
                RingDesc {
                    name: r.spec.name.clone(),
                    keep: r.spec.keep,
                    extra: r.spec.extra,
                    tile: r.spec.tile,
                    row_bytes: r.spec.row_bytes.clone(),
                    tags,
                }
            })
            .collect();
        let d = StateDesc {
            n: self.n,
            epoch: self.epoch,
            e: self.cfg.e,
            streams: g.streams,
            row_elems: g.row_elems,
            dtype_new: g.dtype_new,
            extents,
            rings,
        };
        d.validate_for(&self.cfg)?;
        d.validate_far_policy(self.far_policy())?;
        Ok(d)
    }
    fn image_record_spans(
        &self,
        d: &StateDesc,
        logs: &[Held],
        i: usize,
    ) -> Result<Vec<Span>, String> {
        let mut out = Vec::new();
        if i < d.extents.len() {
            let h = logs.get(i).ok_or("unallocated image extent")?;
            if h.ext.dtype == ExtentFormat::JointFp8 {
                return Err("joint image export needs the original FP8 payload".into());
            }
            for s in 0..d.streams {
                for kv in 0..2 {
                    out.push(Span {
                        loc: Loc::dev(h.ext.row_off(s, kv, 0)),
                        bytes: d.extents[i].rows * h.ext.row_bytes,
                    });
                }
            }
        } else {
            let ri = i - d.extents.len();
            let r = self.kinds[0].rings.get(ri).ok_or("invalid ring record")?;
            for (s, &rb) in r.spec.row_bytes.iter().enumerate() {
                for &(pos, _) in &d.rings[ri].tags {
                    out.push(Span {
                        loc: Loc::dev(r.slot_off(s, pos)),
                        bytes: rb,
                    });
                }
            }
        }
        Ok(join_spans(out))
    }
    pub(crate) fn image_export_spans(&self, d: &StateDesc, i: usize) -> Result<Vec<Span>, String> {
        self.image_record_spans(d, &self.kinds[0].log, i)
    }
    pub(crate) fn image_import_begin(&self, d: StateDesc) -> Result<ImportOwner, String> {
        d.validate_for(&self.cfg)?;
        d.validate_far_policy(self.far_policy())?;
        if self.n != 0
            || self.plan.is_some()
            || self.far_seal_pending()
            || self.failed_snapshot_backing.is_some()
            || self.kinds.iter().any(|k| {
                !k.log.is_empty() || k.rings.iter().any(|r| r.tags.iter().any(|t| t.pos >= 0))
            })
        {
            return Err("INCOMPATIBLE_STATE: image attach requires empty KV".into());
        }
        Ok(ImportOwner {
            desc: d,
            publication_started: false,
            holder: next_id(),
            logs: Vec::new(),
        })
    }
    pub(crate) fn image_allocate_next(
        &mut self,
        owner: &mut ImportOwner,
        policy: &mut dyn EvictionPolicy,
    ) -> Result<BoundaryMove, String> {
        owner.desc.validate_for(&self.cfg)?;
        owner.desc.validate_far_policy(self.far_policy())?;
        if self.far_seal_pending() {
            return Err("BUSY: far extent publication pending".into());
        }
        let x = owner
            .desc
            .extents
            .get(owner.logs.len())
            .ok_or("all image extents allocated")?;
        let (ext, mv) = self.open_extent(0, x.dtype, None, policy)?;
        *ext.state.lock().unwrap() = if x.rows == self.cfg.e {
            ExtentState::Full
        } else {
            ExtentState::Open
        };
        owner.logs.push(Held::new(ext, owner.holder, x.rows));
        Ok(mv)
    }
    pub(crate) fn image_allocate_next_with_joint(
        &mut self,
        owner: &mut ImportOwner,
        packed: Option<&crate::session_image::joint_sidecar::JointPayload>,
        policy: &mut dyn EvictionPolicy,
    ) -> Result<BoundaryMove, String> {
        let Some(p) = packed else {
            return self.image_allocate_next(owner, policy);
        };
        let index = owner.allocated();
        if p.index != index
            || self.elastic.kv_unit() != super::joint_kv_store::codec::QUANTUM as u64
            || self.far_seal_pending()
            || owner.publication_started
            || owner.desc.extents.get(index).is_none_or(|e| {
                e.dtype != ExtentFormat::Fp8 || e.rows != 4096 || e.row_bytes != 1024
            })
            || (owner.desc.e, owner.desc.streams) != (4096, 8)
        {
            return Err("joint private import geometry/ownership mismatch".into());
        }
        let bytes = p.allocated() as u64;
        let (units, movement) = self
            .elastic
            .alloc_kv(bytes / self.elastic.kv_unit(), 1, policy)?;
        let ext = Arc::new(Extent {
            id: next_id(),
            supersedes: None,
            kind: 0,
            dtype: ExtentFormat::JointFp8,
            streams: 8,
            e: 4096,
            row_bytes: 1024,
            units,
            state: Mutex::new(ExtentState::Full),
            claims: Mutex::new(Vec::new()),
        });
        owner.logs.push(Held::new(ext, owner.holder, 4096));
        Ok(movement)
    }

    pub(crate) fn image_joint_dest(
        &self,
        owner: &ImportOwner,
        index: usize,
    ) -> Result<(Loc, u64), String> {
        let h = owner
            .logs
            .get(index)
            .ok_or("missing private import allocation")?;
        if owner.publication_started || h.ext.dtype != ExtentFormat::JointFp8 {
            return Err("unexpected destination for joint image upload".into());
        }
        Ok((Loc::dev(h.ext.units.offset), h.ext.units.bytes))
    }

    pub(crate) fn image_import_spans(
        &self,
        owner: &ImportOwner,
        i: usize,
    ) -> Result<Vec<Span>, String> {
        self.image_record_spans(&owner.desc, &owner.logs, i)
    }
    pub(crate) fn image_zero_unwritten(&mut self, owner: &ImportOwner) -> Result<(), String> {
        if owner.logs.len() != owner.desc.extents.len() {
            return Err("image allocations incomplete".into());
        }
        for (h, x) in owner.logs.iter().zip(&owner.desc.extents) {
            // A full record has no unwritten suffix, including joint storage.
            if x.rows == h.ext.e {
                continue;
            }
            for s in 0..h.ext.streams {
                for kv in 0..2 {
                    self.mem.zero(
                        Loc::dev(h.ext.row_off(s, kv, x.rows)),
                        (h.ext.e - x.rows) * h.ext.row_bytes,
                    )?;
                }
            }
        }
        for r in &self.kinds[0].rings {
            self.mem.zero(Loc::dev(r.base), r.spec.bytes())?;
        }
        Ok(())
    }
    /// Final publication is a fallible device write followed by infallible host moves.
    /// On write failure the caller must poison execution and retain owner until drain.
    pub(crate) fn image_publish(&mut self, owner: &mut ImportOwner) -> Result<(), String> {
        owner.desc.validate_for(&self.cfg)?;
        owner.desc.validate_far_policy(self.far_policy())?;
        if self.n != 0
            || self.far_seal_pending()
            || !self.kinds[0].log.is_empty()
            || owner.logs.len() != owner.desc.extents.len()
            || owner.publication_started
        {
            return Err("image publication precondition failed".into());
        }
        let table = self.image_table(&owner.desc, &owner.logs);
        owner.publication_started = true;
        self.mem.write(self.table_loc(0), &table)?;
        self.kinds[0].log = std::mem::take(&mut owner.logs);
        for (r, d) in self.kinds[0].rings.iter_mut().zip(&owner.desc.rings) {
            r.tags.fill(NO_TAG);
            let cap = r.cap();
            for &(pos, epoch) in &d.tags {
                r.tags[(pos % cap) as usize] = Tag {
                    pos: pos as i64,
                    epoch,
                };
            }
        }
        self.holder = owner.holder;
        self.n = owner.desc.n;
        self.epoch = owner.desc.epoch;
        self.reset_far_seal_cursor();
        Ok(())
    }
    fn image_table(&self, d: &StateDesc, logs: &[Held]) -> Vec<u8> {
        let mut t = vec![0u8; self.cfg.table_bytes(0) as usize];
        let maxe = self.cfg.max_extents() as usize;
        for (i, v) in [d.n as u32, d.e as u32, logs.len() as u32, d.streams]
            .iter()
            .enumerate()
        {
            t[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut off = 16;
        for r in &self.kinds[0].rings {
            t[off..off + 8].copy_from_slice(&(self.mem.dev_base() + r.base).to_le_bytes());
            t[off + 8..off + 12].copy_from_slice(&(r.cap() as u32).to_le_bytes());
            t[off + 12..off + 16].copy_from_slice(&r.spec.keep.to_le_bytes());
            off += 16;
        }
        for (i, h) in logs.iter().enumerate() {
            t[off + 8 * i..off + 8 * i + 8]
                .copy_from_slice(&(self.mem.dev_base() + h.ext.units.offset).to_le_bytes());
            t[off + 8 * maxe + i] = h.ext.dtype.code();
        }
        t
    }
    /// Empty destination cleanup after all transfers have successfully drained.
    pub(crate) fn image_abort_empty(&mut self) -> Result<(), String> {
        if self.n != 0 || !self.kinds[0].log.is_empty() {
            return Err("published import cannot be rolled back as empty".into());
        }
        for r in &self.kinds[0].rings {
            self.mem.zero(Loc::dev(r.base), r.spec.bytes())?;
        }
        self.write_table(0)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        arena::NoEviction,
        kvtest::{new_cpu, Driver, Synthetic},
        mem::{CopyOp, CpuMem},
    };
    pub fn config() -> KvConfig {
        KvConfig {
            e: 8,
            capacity: 64,
            t_max: 40,
            kinds: vec![KindSpec {
                name: "target".into(),
                global: Some(GlobalSpec {
                    streams: 2,
                    row_elems: 4,
                    dtype_new: Dtype::Bf16,
                }),
                rings: vec![
                    RingSpec {
                        name: "swa".into(),
                        keep: 16,
                        extra: 4,
                        row_bytes: vec![8; 4],
                        tile: 4,
                    },
                    RingSpec {
                        name: "conv".into(),
                        keep: 3,
                        extra: 4,
                        row_bytes: vec![6, 6, 12, 12],
                        tile: 1,
                    },
                    RingSpec {
                        name: "head".into(),
                        keep: 1,
                        extra: 4,
                        row_bytes: vec![10],
                        tile: 1,
                    },
                ],
            }],
        }
    }
    pub fn filled(n: u64) -> KvManager<CpuMem> {
        let mut m = new_cpu(config(), 4, 4096, 1);
        let mut d = Driver::new(&Synthetic, &m.cfg);
        while m.n < n {
            let take = (n - m.n).min(m.cfg.t_max as u64);
            d.append(&mut m, take, 7, &mut NoEviction).unwrap();
        }
        m
    }
    /// Actual target storage geometry, with a four-row direct rollback reserve.
    /// Payload values are synthetic CPU bytes, not model attention fixtures.
    pub fn packed_config() -> KvConfig {
        KvConfig::target(4096, 16384, Dtype::Fp8, Dtype::Fp8, 4, 4, 9, 4)
    }
    pub fn packed_desc(n: u64) -> StateDesc {
        let cfg = packed_config();
        StateDesc {
            n,
            epoch: 3,
            e: cfg.e,
            streams: 8,
            row_elems: 1024,
            dtype_new: Dtype::Fp8,
            extents: (0..n.div_ceil(cfg.e))
                .map(|i| ExtentDesc {
                    dtype: if i == 0 {
                        ExtentFormat::Nvfp4
                    } else {
                        ExtentFormat::Fp8
                    },
                    rows: (n - i * cfg.e).min(cfg.e),
                    row_bytes: if i == 0 { 576 } else { 1024 },
                })
                .collect(),
            rings: cfg.kinds[0]
                .rings
                .iter()
                .map(|r| RingDesc {
                    name: r.name.clone(),
                    keep: r.keep,
                    extra: r.extra,
                    tile: r.tile,
                    row_bytes: r.row_bytes.clone(),
                    tags: (n.saturating_sub(r.cap() as u64)..n)
                        .map(|p| (p, 3))
                        .collect(),
                })
                .collect(),
        }
    }
    #[test]
    fn packed_geometry_policy_and_rewind_margin_are_checked() {
        let d = packed_desc(8193);
        let cfg = packed_config();
        let policy = FarKvPolicy::target(&cfg).unwrap();
        d.validate_for(&cfg).unwrap();
        // This is a possible committed rewind: inside the original rollback
        // reserve but still fully outside the mandatory 4096-row near window.
        assert!(policy.eligible_end(d.n) < 4096);
        d.validate_far_policy(Some(policy)).unwrap();
        assert!(d.validate_far_policy(None).is_err());
        assert!(packed_desc(8191).validate_far_policy(Some(policy)).is_err());
        assert!(packed_desc(4095).validate().is_err());
        let mut bad = d.clone();
        bad.extents[0].row_bytes = 512;
        assert!(bad.validate().is_err());
        let mut bad = d.clone();
        bad.extents[1].row_bytes = 576;
        assert!(bad.validate().is_err());
        let mut bad = d.clone();
        bad.row_elems = 512;
        assert!(bad.validate().is_err());
        let mut bad = d;
        bad.extents[1].dtype = ExtentFormat::Bf16;
        bad.extents[1].row_bytes = 2048;
        bad.validate().unwrap();
        assert!(bad.validate_far_policy(Some(policy)).is_err());
    }
    #[test]
    fn packed_import_preserves_payload_claims_and_opens_only_raw_tail() {
        use crate::arena::{Elastic, MIB};
        // Allocate the accepted 4 MiB quantum. Extents consume 36 + 64 + 64
        // MiB; only one row of the final raw extent is valid or serialized.
        let cfg = packed_config();
        let (mut layout, offsets) = crate::kvtest::layout_for(&cfg, 288 * MIB, 4096, &[]).unwrap();
        layout.kv_unit = 4 * MIB;
        let mem = CpuMem::new(layout.arena_bytes as usize, 0);
        let mut dst = KvManager::new(
            cfg,
            mem,
            Elastic::new(&layout),
            &offsets,
            HostPool::new(0, 0),
        )
        .unwrap();
        let d = packed_desc(8193);
        assert!(dst.image_import_begin(d.clone()).is_err());
        assert_eq!(dst.elastic.stats().kv_used, 0);
        let p_nv4 = crate::kv::FarKvPolicy::with_near_extents_and_format(&dst.cfg, 1, ExtentFormat::Nvfp4).unwrap();
        dst.enable_far_policy(p_nv4).unwrap();
        let mut owner = dst.image_import_begin(d.clone()).unwrap();
        while owner.allocated() < d.extents.len() {
            dst.image_allocate_next(&mut owner, &mut NoEviction)
                .unwrap();
        }
        dst.image_zero_unwritten(&owner).unwrap();
        for i in 0..d.records() {
            let spans = dst.image_import_spans(&owner, i).unwrap();
            assert_eq!(
                spans.iter().map(|s| s.bytes).sum::<u64>(),
                d.record_bytes(i).unwrap()
            );
            for (j, s) in spans.iter().enumerate() {
                let bytes: Vec<_> = (0..s.bytes)
                    .map(|k| (k as u8).wrapping_mul(17).wrapping_add((31 * i + j) as u8))
                    .collect();
                dst.mem.write(s.loc, &bytes).unwrap();
            }
        }
        assert_eq!(dst.n, 0);
        assert!(dst.kinds[0].log.is_empty());
        dst.image_publish(&mut owner).unwrap();
        assert_eq!(dst.image_descriptor().unwrap(), d);
        assert_eq!(
            dst.elastic.stats().kv_used * dst.elastic.kv_unit(),
            164 * MIB
        );
        for (i, h) in dst.kinds[0].log.iter().enumerate() {
            assert_eq!(
                *h.ext.state.lock().unwrap(),
                if i < 2 {
                    ExtentState::Full
                } else {
                    ExtentState::Open
                }
            );
            assert!(h
                .ext
                .claims
                .lock()
                .unwrap()
                .contains(&(dst.holder, d.extents[i].rows)));
        }
        for i in 0..d.records() {
            for (j, s) in dst.image_export_spans(&d, i).unwrap().iter().enumerate() {
                let mut bytes = vec![0; s.bytes as usize];
                dst.mem.read(s.loc, &mut bytes).unwrap();
                assert!(bytes.iter().enumerate().all(
                    |(k, &v)| v == (k as u8).wrapping_mul(17).wrapping_add((31 * i + j) as u8)
                ));
            }
        }
        let tail = &dst.kinds[0].log[2].ext;
        for s in 0..8 {
            for kv in 0..2 {
                let off = tail.row_off(s, kv, 1) as usize;
                assert!(dst.mem.dev[off..off + 4095 * 1024].iter().all(|&x| x == 0));
            }
        }
        // The restored partial raw tail remains writable; packed history never
        // becomes an append destination, even after a supported rewind.
        dst.truncate(8192).unwrap();
        dst.begin_append(1, &mut NoEviction).unwrap();
        assert_eq!(
            dst.kinds[0].log.last().unwrap().ext.dtype,
            ExtentFormat::Fp8
        );
        assert_eq!(dst.kinds[0].log[0].ext.dtype, ExtentFormat::Nvfp4);
        dst.cancel().unwrap();
    }
    pub fn payloads<M: Mem>(m: &mut KvManager<M>, d: &StateDesc) -> Vec<Vec<u8>> {
        (0..d.records())
            .map(|i| {
                let mut b = Vec::new();
                for s in m.image_export_spans(d, i).unwrap() {
                    let mut x = vec![0; s.bytes as usize];
                    m.mem.read(s.loc, &mut x).unwrap();
                    b.extend(x);
                }
                b
            })
            .collect()
    }
    fn import<M: Mem>(
        m: &mut KvManager<M>,
        d: StateDesc,
        bytes: &[Vec<u8>],
    ) -> Result<ImportOwner, String> {
        let mut o = m.image_import_begin(d)?;
        while o.allocated() < o.desc.extents.len() {
            m.image_allocate_next(&mut o, &mut NoEviction)?;
        }
        m.image_zero_unwritten(&o)?;
        for (i, b) in bytes.iter().enumerate() {
            let mut off = 0;
            for s in m.image_import_spans(&o, i)? {
                m.mem.write(s.loc, &b[off..off + s.bytes as usize])?;
                off += s.bytes as usize;
            }
        }
        Ok(o)
    }
    #[test]
    fn image_relocates_every_byte_and_retains_rollback_rows() {
        for n in [0, 1, 7, 8, 9, 20, 37, 64] {
            let mut src = filled(n);
            let d = src.image_descriptor().unwrap();
            let b = payloads(&mut src, &d);
            let mut dst = new_cpu(config(), 4, 4096, 1);
            let held = dst.elastic.alloc_kv_no_moves(2, 1).unwrap().0;
            let mut o = import(&mut dst, d.clone(), &b).unwrap();
            assert_eq!(dst.n, 0);
            assert!(dst.kinds[0].log.is_empty());
            if n > 0 {
                assert_ne!(
                    src.kinds[0].log[0].ext.units.offset,
                    o.logs[0].ext.units.offset
                );
            }
            dst.image_publish(&mut o).unwrap();
            assert_eq!(dst.image_descriptor().unwrap(), d);
            assert_eq!(payloads(&mut dst, &d), b);
            assert_eq!(
                dst.elastic.stats().kv_used,
                held.units + dst.extent_bytes()[0] / dst.elastic.kv_unit()
            );
            for ring in &dst.kinds[0].rings {
                for (pos, t) in ring.tags.iter().enumerate() {
                    if t.pos < 0 {
                        for (s, &rb) in ring.spec.row_bytes.iter().enumerate() {
                            let a = ring.base + ring.stream_off[s] + pos as u64 * rb;
                            assert!(dst.mem.dev[a as usize..(a + rb) as usize]
                                .iter()
                                .all(|&v| v == 0));
                        }
                    }
                }
            }
            if n > 0 && n % 8 != 0 {
                let e = &dst.kinds[0].log.last().unwrap().ext;
                for s in 0..e.streams {
                    for kv in 0..2 {
                        let a = e.row_off(s, kv, n % 8);
                        let z = (8 - n % 8) * e.row_bytes;
                        assert!(dst.mem.dev[a as usize..(a + z) as usize]
                            .iter()
                            .all(|&v| v == 0));
                    }
                }
            }
            // Direct rollback survives: compare exact state at the retained earliest boundary.
            if n >= 4 {
                src.truncate(n - 4).unwrap();
                dst.truncate(n - 4).unwrap();
                let dd = src.image_descriptor().unwrap();
                assert_eq!(dst.image_descriptor().unwrap(), dd);
                assert_eq!(payloads(&mut dst, &dd), payloads(&mut src, &dd));
            }
        }
    }
    #[test]
    fn image_descriptors_reject_missing_tags_and_ambiguous_geometry() {
        let m = filled(37);
        let d = m.image_descriptor().unwrap();
        let mut bad = d.clone();
        bad.rings[0].tags.pop();
        assert!(bad.validate().is_err());
        let mut bad = d.clone();
        let duplicate = bad.rings[0].tags[0];
        bad.rings[0].tags.push(duplicate);
        assert!(bad.validate().is_err());
        let mut bad = d.clone();
        bad.extents[0].rows -= 1;
        assert!(bad.validate().is_err());
        let mut bad = d.clone();
        bad.rings[1].row_bytes[0] = u64::MAX;
        assert!(bad.validate().is_err());
        let mut bad = d.clone();
        bad.epoch = u64::MAX;
        assert!(bad.validate().is_err());
        let mut cfg = config();
        cfg.e = 16;
        assert!(d.validate_for(&cfg).is_err());
        let mut cfg = config();
        cfg.kinds.push(cfg.kinds[0].clone());
        assert!(d.validate_for(&cfg).is_err());
    }
    #[test]
    fn allocation_exhaustion_retains_prior_import_units_and_frontier() {
        let desc = filled(37).image_descriptor().unwrap();
        let mut dst = new_cpu(config(), 4, 4096, 1);
        let total =
            dst.elastic.stats().units_capacity * dst.elastic.stats().unit / dst.elastic.kv_unit();
        let obstacle = dst.elastic.alloc_kv_no_moves(total - 4, 1).unwrap().0;
        let before = dst.elastic.stats().kv_used;
        let epoch = dst.epoch;
        let mut owner = dst.image_import_begin(desc).unwrap();
        let mut allocated = 0;
        while dst.image_allocate_next(&mut owner, &mut NoEviction).is_ok() {
            allocated += 1;
        }
        assert!(allocated > 0 && allocated < 5);
        assert_eq!(owner.allocated(), allocated);
        assert!(dst.elastic.stats().kv_used > before);
        assert_eq!(dst.n, 0);
        assert_eq!(dst.epoch, epoch);
        drop(owner);
        assert_eq!(dst.elastic.stats().kv_used, before);
        drop(obstacle);
        assert_eq!(dst.elastic.stats().kv_used, 0);
    }
    #[test]
    fn mixed_native_extent_dtypes_preserve_plane_bytes_without_conversion() {
        let mut src = filled(8);
        src.cfg.kinds[0].global.as_mut().unwrap().dtype_new = Dtype::Fp8;
        src.kinds[0].spec.global.as_mut().unwrap().dtype_new = Dtype::Fp8;
        let mut driver = Driver::new(&Synthetic, &src.cfg);
        driver.hist = vec![7; 8];
        driver.append(&mut src, 9, 8, &mut NoEviction).unwrap();
        let desc = src.image_descriptor().unwrap();
        assert_eq!(
            desc.extents.iter().map(|e| e.dtype).collect::<Vec<_>>(),
            vec![ExtentFormat::Bf16, ExtentFormat::Fp8, ExtentFormat::Fp8]
        );
        let data = payloads(&mut src, &desc);
        let mut dst = new_cpu(src.cfg.clone(), 4, 4096, 1);
        let _obstacle = dst.elastic.alloc_kv_no_moves(3, 1).unwrap().0;
        let mut owner = dst.image_import_begin(desc.clone()).unwrap();
        while owner.allocated() < desc.extents.len() {
            dst.image_allocate_next(&mut owner, &mut NoEviction)
                .unwrap();
        }
        dst.image_zero_unwritten(&owner).unwrap();
        for (i, b) in data.iter().enumerate() {
            let mut off = 0;
            for span in dst.image_import_spans(&owner, i).unwrap() {
                dst.mem
                    .write(span.loc, &b[off..off + span.bytes as usize])
                    .unwrap();
                off += span.bytes as usize;
            }
        }
        dst.image_publish(&mut owner).unwrap();
        assert_eq!(dst.image_descriptor().unwrap(), desc);
        assert_eq!(payloads(&mut dst, &desc), data);
    }
    #[test]
    fn imported_near_limit_epoch_never_wraps_or_mutates_on_rejection() {
        let mut m = filled(17);
        m.epoch = u64::MAX - 1;
        let snapshot = m.snapshot(Placement::Host).unwrap();
        m.truncate(16).unwrap();
        assert_eq!(m.epoch, u64::MAX);
        let n = m.n;
        let state = m.mem.dev.clone();
        assert!(m.truncate(15).is_err());
        assert!(m.restore(&snapshot).is_err());
        assert!(m.reset().is_err());
        assert_eq!((m.n, m.epoch), (n, u64::MAX));
        assert_eq!(m.mem.dev, state);
    }
    struct Failing {
        inner: CpuMem,
        writes: usize,
        fail_at: usize,
    }
    impl Mem for Failing {
        fn dev_base(&self) -> u64 {
            0
        }
        fn copy(&mut self, o: &[CopyOp]) -> Result<(), String> {
            self.inner.copy(o)
        }
        fn read(&mut self, l: Loc, b: &mut [u8]) -> Result<(), String> {
            self.inner.read(l, b)
        }
        fn write(&mut self, l: Loc, b: &[u8]) -> Result<(), String> {
            self.writes += 1;
            if self.writes == self.fail_at {
                if !b.is_empty() {
                    self.inner.write(l, &b[..b.len().div_ceil(2)])?;
                }
                return Err("injected partial write".into());
            }
            self.inner.write(l, b)
        }
        fn zero(&mut self, l: Loc, n: u64) -> Result<(), String> {
            self.writes += 1;
            if self.writes == self.fail_at {
                return Err("injected zero".into());
            }
            self.inner.zero(l, n)
        }
    }
    #[test]
    fn packed_failed_table_publish_keeps_owner_until_empty_repair() {
        use crate::arena::{Elastic, MIB};
        let cfg = packed_config();
        let (mut layout, offsets) = crate::kvtest::layout_for(&cfg, 224 * MIB, 4096, &[]).unwrap();
        layout.kv_unit = 4 * MIB;
        let mut dst = KvManager::new(
            cfg,
            Failing {
                inner: CpuMem::new(layout.arena_bytes as usize, 0),
                writes: 0,
                fail_at: usize::MAX,
            },
            Elastic::new(&layout),
            &offsets,
            HostPool::new(0, 0),
        )
        .unwrap();
        let p_nv4 = crate::kv::FarKvPolicy::with_near_extents_and_format(&dst.cfg, 1, ExtentFormat::Nvfp4).unwrap();
        dst.enable_far_policy(p_nv4).unwrap();
        let d = packed_desc(8192);
        let mut owner = dst.image_import_begin(d.clone()).unwrap();
        while owner.allocated() < d.extents.len() {
            dst.image_allocate_next(&mut owner, &mut NoEviction)
                .unwrap();
        }
        dst.mem.fail_at = dst.mem.writes + 1;
        assert!(dst
            .image_publish(&mut owner)
            .unwrap_err()
            .contains("injected partial write"));
        assert!(owner.publication_started);
        assert_eq!(dst.n, 0);
        assert!(dst.kinds[0].log.is_empty());
        assert!(dst.kinds[0]
            .rings
            .iter()
            .all(|r| r.tags.iter().all(|t| t.pos < 0)));
        assert_eq!(
            dst.elastic.stats().kv_used * dst.elastic.kv_unit(),
            100 * MIB
        );
        assert!(dst.image_publish(&mut owner).is_err());
        // CpuMem is synchronous. A GPU caller must first drain and quarantine
        // this owner on an unproven drain, as required by the Engine API.
        dst.image_abort_empty().unwrap();
        drop(owner);
        assert_eq!(dst.elastic.stats().kv_used, 0);
        let mut retry = dst.image_import_begin(d).unwrap();
        while retry.allocated() < retry.desc.extents.len() {
            dst.image_allocate_next(&mut retry, &mut NoEviction)
                .unwrap();
        }
        dst.image_publish(&mut retry).unwrap();
        assert_eq!(dst.n, 8192);
        dst.image_descriptor().unwrap();
    }
    #[test]
    fn truncate_and_restore_report_failed_device_table_publication() {
        let base = new_cpu(config(), 4, 4096, 1);
        let regions = base
            .kinds
            .iter()
            .flat_map(|k| std::iter::once(k.table_off).chain(k.rings.iter().map(|r| r.base)))
            .collect::<Vec<_>>();
        let mut m = KvManager::new(
            config(),
            Failing {
                inner: base.mem,
                writes: 0,
                fail_at: usize::MAX,
            },
            base.elastic,
            &regions,
            base.host_pool,
        )
        .unwrap();
        let mut d = Driver::new(&Synthetic, &m.cfg);
        d.append(&mut m, 17, 7, &mut NoEviction).unwrap();
        let snapshot = m.snapshot(Placement::Host).unwrap();
        d.append(&mut m, 1, 7, &mut NoEviction).unwrap();
        m.mem.fail_at = m.mem.writes + 1;
        assert!(
            matches!(m.truncate(17), Err(KvError::Resource(_))),
            "must not swallow table write error"
        );
        m.mem.fail_at = m.mem.writes + 1;
        assert!(matches!(m.restore(&snapshot), Err(KvError::Resource(_))));
    }

    #[test]
    fn unpublished_import_and_failed_table_keep_owner_until_explicit_drop() {
        let mut src = filled(37);
        let desc = src.image_descriptor().unwrap();
        let data = payloads(&mut src, &desc);
        let mut saw_table_failure = false;
        let mut saw_success = false;
        for fail in 1..200 {
            let base = new_cpu(config(), 4, 4096, 1);
            let regions = base
                .kinds
                .iter()
                .flat_map(|k| std::iter::once(k.table_off).chain(k.rings.iter().map(|r| r.base)))
                .collect::<Vec<_>>();
            let mut dst = KvManager::new(
                config(),
                Failing {
                    inner: base.mem,
                    writes: 0,
                    fail_at: usize::MAX,
                },
                base.elastic,
                &regions,
                base.host_pool,
            )
            .unwrap();
            let epoch = dst.epoch;
            dst.mem.writes = 0;
            dst.mem.fail_at = fail;
            let mut owner = dst.image_import_begin(desc.clone()).unwrap();
            while owner.allocated() < desc.extents.len() {
                dst.image_allocate_next(&mut owner, &mut NoEviction)
                    .unwrap();
            }
            let units = dst.elastic.stats().kv_used;
            assert!(units > 0);
            let result = (|| {
                dst.image_zero_unwritten(&owner)?;
                for (i, b) in data.iter().enumerate() {
                    let mut off = 0;
                    for s in dst.image_import_spans(&owner, i)? {
                        dst.mem.write(s.loc, &b[off..off + s.bytes as usize])?;
                        off += s.bytes as usize;
                    }
                }
                dst.image_publish(&mut owner)
            })();
            if result.is_ok() {
                saw_success = true;
                break;
            }
            assert_eq!(dst.n, 0);
            assert_eq!(dst.epoch, epoch);
            assert!(dst.kinds[0].log.is_empty());
            assert_eq!(
                dst.elastic.stats().kv_used,
                units,
                "failed owner must retain all units"
            );
            saw_table_failure |= owner.publication_started;
            // CPU backend is already drained. GPU caller must prove this before cleanup/drop.
            dst.mem.fail_at = usize::MAX;
            dst.image_abort_empty().unwrap();
            drop(owner);
            dst.elastic.release_free_kv();
            assert_eq!(dst.elastic.stats().kv_used, 0);
            assert_eq!(dst.image_descriptor().unwrap().n, 0);
        }
        assert!(saw_table_failure && saw_success);
    }
}
