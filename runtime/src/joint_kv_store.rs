//! Idle, lossless compaction of the strict target FP8 global log. The stock
//! table stores an arena pointer and a format byte per extent. Snapshots and
//! external readers pin leases; no mutation of a pinned source is permitted.
use super::*;
use crate::arena::joint_lease::JointReservation;
#[path = "joint_kv_store/codec.rs"]
pub(crate) mod codec;
#[path = "joint_kv_store/idle.rs"]
pub(crate) mod idle;

#[derive(Default, Debug)]
pub(crate) struct JointReport {
    pub raw_extents: u64,
    pub packed_extents: u64,
    pub packed_rows: u64,
    pub logical_raw_bytes: u64,
    pub allocated_bytes: u64,
    /// Includes snapshot-only extents and GPU ring snapshots, across state kinds.
    pub elastic_live_kv_bytes: u64,
    /// Active target leases also held by snapshots/readers (subset of allocated_bytes).
    pub pinned_active_bytes: u64,
    pub read_bytes: u64,
    pub written_bytes: u64,
    pub encode_ns: u64,
    pub released_units: u64,
    pub released_bytes: u64,
    pub boundary_before: u64,
    pub boundary_after: u64,
    pub slot_capacity_before: u64,
    pub slot_capacity_after: u64,
    pub moved_extents: u64,
    pub encoded_extents: u64,
    pub fallback_extents: u64,
    pub shared_skipped: u64,
    /// Upper bound on simultaneously live extent-sized host buffers, including
    /// capacities rather than lengths. The encoder also uses a 32 KiB histogram.
    pub host_scratch_peak: u64,
}

enum Target {
    Move(JointReservation),
    Private(Arc<Extent>),
}
impl Target {
    fn offset(&self) -> u64 {
        match self {
            Self::Move(m) => m.offset,
            Self::Private(e) => e.units.offset,
        }
    }
    fn overwrites_source(&self) -> bool {
        matches!(self, Self::Move(m) if m.overlaps_source())
    }
}

/// No previous lease/table/type is discarded before both device writes have
/// completed. A second failure during recovery retains this entire transaction.
pub(crate) struct PendingMove {
    index: usize,
    old_id: u64,
    format: ExtentFormat,
    target: Target,
    original: Vec<u8>,
    // With host original bytes a relocation writes those same bytes. With both
    // buffers empty it is a disjoint device copy. A packed upload may itself
    // supply exact raw rollback bytes after a failed overlapping write.
    upload: Option<Vec<u8>>,
}

impl<M: Mem> KvManager<M> {
    fn joint_idle(&self) -> Result<(), String> {
        if self.plan.is_some() || self.far_seal_pending() || self.failed_snapshot_backing.is_some()
        {
            return Err("joint storage requires a drained, idle KV manager".into());
        }
        let g = self
            .kinds
            .first()
            .and_then(|k| k.spec.global.as_ref())
            .ok_or("no target global log")?;
        if self.kinds[0].spec.name != "target"
            || self.cfg.e != codec::ROWS as u64
            || (g.streams, g.row_elems, g.dtype_new) != (8, codec::WIDTH as u64, Dtype::Fp8)
            || self.elastic.kv_unit() != codec::QUANTUM as u64
        {
            return Err(
                "joint storage requires the original target FP8 geometry and a 2 MiB KV quantum"
                    .into(),
            );
        }
        Ok(())
    }

    fn joint_read_storage(&mut self, index: usize) -> Result<Vec<u8>, String> {
        let ext = &self.kinds[0]
            .log
            .get(index)
            .ok_or("joint extent outside current log")?
            .ext;
        if !matches!(ext.dtype, ExtentFormat::Fp8 | ExtentFormat::JointFp8)
            || ext.units.bytes > codec::RAW_BYTES as u64
            || (ext.dtype == ExtentFormat::Fp8 && ext.units.bytes != codec::RAW_BYTES as u64)
        {
            return Err("unexpected native extent for joint FP8 storage".into());
        }
        let mut data = vec![0; ext.units.bytes as usize];
        self.mem.read(Loc::dev(ext.units.offset), &mut data)?;
        Ok(data)
    }

    /// Canonical raw, full extent (the image writer clips each partial plane).
    pub(crate) fn joint_raw_extent(&mut self, index: usize) -> Result<Vec<u8>, String> {
        self.joint_idle()?;
        let data = self.joint_read_storage(index)?;
        if self.kinds[0].log[index].ext.dtype == ExtentFormat::JointFp8 {
            codec::unpack(&data)
        } else {
            Ok(data)
        }
    }

    fn joint_publish(&mut self, tx: PendingMove) -> Result<(), String> {
        let index = tx.index;
        let offset = tx.target.offset();
        let format = tx.format;
        self.joint_pending = Some(tx);
        // Leave all backing, buffers and the original logical descriptor owned on
        // either failure. The Engine must drain before trying to restore bytes.
        let p = self.joint_pending.as_ref().unwrap();
        if p.upload.is_none() && p.original.is_empty() {
            if p.target.overwrites_source() || format != self.kinds[0].log[index].ext.dtype {
                return Err(
                    "device relocation requires disjoint backing and an unchanged format".into(),
                );
            }
            let old = &self.kinds[0].log[index].ext;
            self.mem.copy(&[CopyOp {
                src: Loc::dev(old.units.offset),
                dst: Loc::dev(offset),
                bytes: old.units.bytes,
            }])?;
        } else {
            self.mem
                .write(Loc::dev(offset), p.upload.as_ref().unwrap_or(&p.original))?;
        }
        self.write_table_with_entry(0, Some((index, offset, format)))?;
        let tx = self.joint_pending.take().unwrap();
        let held = &mut self.kinds[0].log[index];
        match tx.target {
            Target::Move(movement) => {
                let ext =
                    Arc::get_mut(&mut held.ext).expect("unshared joint move retained exclusivity");
                movement.commit(&mut ext.units);
                // Lossless relocation alone does not change the extent identity.
                if ext.dtype != format {
                    ext.supersedes = Some(ext.id);
                    ext.id = next_id();
                    ext.dtype = format;
                    *ext.state.lock().unwrap() = ExtentState::Full;
                }
            }
            Target::Private(ext) => {
                let claim = self
                    .n
                    .saturating_sub(index as u64 * self.cfg.e)
                    .min(self.cfg.e);
                *held = Held::new(ext, self.holder, claim);
            }
        }
        Ok(())
    }

    pub(crate) fn joint_recover_after_drain(&mut self) -> Result<(), String> {
        let Some(p) = &self.joint_pending else {
            return Ok(());
        };
        let old = &self.kinds[0]
            .log
            .get(p.index)
            .ok_or("lost joint source during quarantine")?
            .ext;
        if old.id != p.old_id {
            return Err("joint recovery source changed".into());
        }
        if p.target.overwrites_source() {
            if p.original.is_empty()
                && old.dtype == ExtentFormat::Fp8
                && p.format == ExtentFormat::JointFp8
            {
                let packed = p
                    .upload
                    .as_deref()
                    .ok_or("lost immutable rollback source")?;
                let original = codec::unpack(packed)?;
                self.mem.write(Loc::dev(old.units.offset), &original)?;
            } else {
                self.mem.write(Loc::dev(old.units.offset), &p.original)?;
            }
        }
        self.write_table(0)?;
        self.joint_pending.take();
        Ok(())
    }

    /// The Engine supplies fresh-raw headroom (32 units) before this operation.
    /// Private COW also supports shared/snapshotted packed history. Existing
    /// readers retain their packed bytes, type and address until their last drop.
    pub(crate) fn joint_thaw(&mut self, index: usize) -> Result<(), String> {
        self.joint_idle()?;
        let old = &self.kinds[0]
            .log
            .get(index)
            .ok_or("missing joint thaw source")?
            .ext;
        if old.dtype == ExtentFormat::Fp8 {
            return Ok(());
        }
        if old.dtype != ExtentFormat::JointFp8 {
            return Err("thaw requires lossless joint storage".into());
        }
        let old_id = old.id;
        let raw_units = (codec::RAW_BYTES / codec::QUANTUM) as u64;
        let movement =
            if Arc::strong_count(old) == 1 && Arc::weak_count(old) == 0 && old.holders() == 1 {
                old.units.reserve_joint_move(raw_units)?
            } else {
                None
            };
        let packed = self.joint_read_storage(index)?;
        let raw = codec::unpack(&packed)?;
        if let Some(movement) = movement {
            self.joint_publish(PendingMove {
                index,
                old_id,
                format: ExtentFormat::Fp8,
                target: Target::Move(movement),
                original: packed,
                upload: Some(raw),
            })?;
            self.elastic.release_free_kv();
            return Ok(());
        }
        drop(packed);
        let (units, _) = self
            .elastic
            .alloc_kv_no_moves(raw_units, 1)
            .map_err(|e| format!("joint private thaw needs a 64 MiB raw run: {e:?}"))?;
        // This is a distinct logical raw version even when the source is Durable.
        let ext = Arc::new(Extent {
            id: next_id(),
            supersedes: Some(old_id),
            kind: 0,
            dtype: ExtentFormat::Fp8,
            streams: 8,
            e: self.cfg.e,
            row_bytes: codec::WIDTH as u64,
            units,
            state: Mutex::new(ExtentState::Full),
            claims: Mutex::new(Vec::new()),
        });
        self.joint_publish(PendingMove {
            index,
            old_id,
            format: ExtentFormat::Fp8,
            target: Target::Private(ext),
            original: Vec::new(),
            upload: Some(raw),
        })?;
        self.elastic.release_free_kv();
        Ok(())
    }

    /// After a threshold-mode canonical mount, eligible raw pages missed or failed a
    /// sidecar. Keep precisely those physical versions raw. Near/open pages remain
    /// eligible later and snapshots that reference other versions are unaffected.
    pub(crate) fn joint_skip_imported_raw(&mut self, near_extents: u32) {
        let rollback = self.kinds[0]
            .rings
            .iter()
            .map(|r| u64::from(r.spec.extra))
            .min()
            .unwrap_or(0);
        let end = self
            .n
            .saturating_sub(u64::from(near_extents) * self.cfg.e + rollback);
        for (i, held) in self.kinds[0].log.iter().enumerate() {
            if (i as u64 + 1) * self.cfg.e > end {
                break;
            }
            if held.ext.dtype == ExtentFormat::Fp8
                && *held.ext.state.lock().unwrap() != ExtentState::Open
            {
                self.joint_fallback.insert(held.ext.id);
            }
        }
    }

    /// Process in physical top-to-bottom order. A move can reclaim a suffix
    /// smaller than a whole extent even when there is no free full extent.
    /// Stage/no-gain failures leave the entire original extent in raw format.
    pub(crate) fn joint_compact(&mut self, near_extents: u32) -> Result<JointReport, String> {
        self.joint_idle()?;
        if near_extents < 2 {
            return Err("joint KV requires two raw near extents".into());
        }
        let rings = &self.kinds[0].rings;
        let rollback = rings
            .iter()
            .map(|r| u64::from(r.spec.extra))
            .min()
            .ok_or("joint target has no rollback rings")?;
        let eligible_end = self
            .n
            .saturating_sub(u64::from(near_extents) * self.cfg.e + rollback);
        let before = self.elastic.stats();
        let mut report = JointReport {
            boundary_before: before.boundary,
            slot_capacity_before: before.units_capacity,
            ..JointReport::default()
        };
        let kind = &self.kinds[0];
        // Retain raw fallback history only while that exact immutable extent is live.
        let live: std::collections::BTreeSet<_> = kind.log.iter().map(|h| h.ext.id).collect();
        self.joint_fallback.retain(|id| live.contains(id));
        let mut order: Vec<_> = (0..kind.log.len()).collect();
        order.sort_unstable_by_key(|&i| kind.log[i].ext.units.first);
        for i in order {
            let ext = &self.kinds[0].log[i].ext;
            let old_id = ext.id;
            let old_format = ext.dtype;
            if !matches!(old_format, ExtentFormat::Fp8 | ExtentFormat::JointFp8) {
                return Err("lossless joint sweep found a different storage format".into());
            }
            if Arc::strong_count(ext) != 1 || Arc::weak_count(ext) != 0 || ext.holders() != 1 {
                report.shared_skipped += 1;
                continue;
            }
            let eligible = old_format == ExtentFormat::Fp8
                && (i as u64 + 1) * self.cfg.e <= eligible_end
                && *ext.state.lock().unwrap() != ExtentState::Open
                && !self.joint_fallback.contains(&old_id);
            let mut format = old_format;
            let mut original = Vec::new();
            let mut upload = None;
            if eligible {
                original = self.joint_read_storage(i)?;
                report.read_bytes += original.len() as u64;
                report.host_scratch_peak = report
                    .host_scratch_peak
                    .max((original.capacity() + codec::RAW_BYTES - codec::QUANTUM) as u64);
                let start = std::time::Instant::now();
                let encoded = codec::pack(&original)?;
                report.encode_ns += start.elapsed().as_nanos() as u64;
                match encoded {
                    Ok(p) => {
                        debug_assert_eq!(p.used.next_multiple_of(codec::QUANTUM), p.bytes.len());
                        format = ExtentFormat::JointFp8;
                        upload = Some(p.bytes);
                    }
                    Err(_) => {
                        self.joint_fallback.insert(old_id);
                    }
                }
            }
            let ext = &self.kinds[0].log[i].ext;
            let units = upload
                .as_ref()
                .map_or(ext.units.units, |v| (v.len() / codec::QUANTUM) as u64);
            let Some(movement) = ext.units.reserve_joint_move(units)? else {
                continue;
            };
            let relocated = movement.offset != ext.units.offset;
            if original.is_empty() {
                original = self.joint_read_storage(i)?;
                report.read_bytes += original.len() as u64;
                report.host_scratch_peak = report.host_scratch_peak.max(original.capacity() as u64);
            }
            report.written_bytes += movement.bytes;
            self.joint_publish(PendingMove {
                index: i,
                old_id,
                format,
                target: Target::Move(movement),
                original,
                upload,
            })?;
            report.encoded_extents += u64::from(format != old_format);
            report.moved_extents += u64::from(relocated);
        }
        report.released_units = self.elastic.release_free_kv();
        let after = self.elastic.stats();
        report.released_bytes = report.released_units * after.kv_unit;
        report.elastic_live_kv_bytes = after.kv_used * after.kv_unit;
        report.boundary_after = after.boundary;
        report.slot_capacity_after = after.units_capacity;
        for h in &self.kinds[0].log {
            if h.ext.dtype == ExtentFormat::JointFp8 {
                report.packed_extents += 1;
                report.packed_rows += self.cfg.e;
            } else {
                report.raw_extents += 1;
            }
            report.allocated_bytes += h.ext.units.bytes;
            if h.ext.holders() > 1 || Arc::strong_count(&h.ext) > 1 {
                report.pinned_active_bytes += h.ext.units.bytes;
            }
            report.logical_raw_bytes += codec::RAW_BYTES as u64;
            report.fallback_extents += u64::from(self.joint_fallback.contains(&h.ext.id));
        }
        Ok(report)
    }
}

#[cfg(test)]
#[path = "joint_kv_store/tests.rs"]
mod tests;
