//! Continuous immutable checkpointing. Only the owner thread touches KV/GPU. At
//! most one immutable extent is captured or encoded, with no pending-job queue.
use super::*;
use crate::session_image::immutable::{self, Blob};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Instant;
const CAPTURE: usize = 2 << 20;
const MAX_RECORDS: usize = 8192;

#[derive(Clone)]
pub struct IdleInterrupt(Arc<InterruptState>);
struct InterruptState {
    generation: AtomicU64,
    when: Mutex<Option<Instant>>,
}
impl IdleInterrupt {
    pub fn generation(&self) -> u64 {
        self.0.generation.load(Ordering::Acquire)
    }
    pub fn interrupt(&self) {
        *self.0.when.lock().unwrap() = Some(Instant::now());
        self.0.generation.fetch_add(1, Ordering::Release);
    }
}
#[derive(Default, Debug, Clone)]
pub(crate) struct IdleStats {
    pub captured_bytes: u64,
    pub capture_calls: u64,
    pub max_capture_ns: u64,
    pub completed: u64,
    pub aborted: u64,
    pub stale: u64,
    pub failed: u64,
    pub last_error: Option<String>,
    pub committed_worker_wall_ns: u64,
    pub committed_worker_user_ns: u64,
    pub committed_worker_sys_ns: u64,
    pub aborted_worker_wall_ns: u64,
    pub aborted_worker_user_ns: u64,
    pub aborted_worker_sys_ns: u64,
    pub max_interrupt_to_worker_stop_ns: u64,
    pub packed_file_bytes: u64,
    pub raw_file_bytes: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleProgress {
    NoWork,
    Busy,
    Partial,
    Submitted,
    Interrupted,
}
#[derive(Default, Debug)]
pub(crate) struct SwapStats {
    pub packed: u64,
    pub relocated: u64,
    pub shared_skipped: u64,
    pub store_misses: u64,
    pub read_file_bytes: u64,
    pub uploaded_bytes: u64,
    pub device_copy_bytes: u64,
    pub saved_lease_bytes: u64,
    pub released_boundary_bytes: u64,
    pub gained_slot_units: u64,
    pub pressure_before: bool,
    pub pressure_after: bool,
    pub elapsed_ns: u64,
}
struct Capture {
    index: usize,
    pin: ExtentReader,
    bytes: Vec<u8>,
    cursor: usize,
    generation: u64,
}
struct InFlight {
    index: usize,
    pin: ExtentReader,
    done: Receiver<Completion>,
}
struct Completion {
    result: Result<Blob, String>,
    wall: u64,
    user: u64,
    sys: u64,
    stop_latency: u64,
}
pub(crate) struct IdleStore {
    root: PathBuf,
    signal: IdleInterrupt,
    records: BTreeMap<u64, Blob>,
    capture: Option<Capture>,
    worker: Option<InFlight>,
    stats: IdleStats,
    retry_after_input: Option<u64>,
}
fn elapsed(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}
/// Linux per-thread CPU accounting excludes sha256sum subprocesses. The standalone
/// experiment separately measures their user/system times with RUSAGE_CHILDREN.
pub(crate) fn thread_cpu() -> (u64, u64) {
    #[repr(C)]
    struct Usage {
        user: [std::ffi::c_long; 2],
        sys: [std::ffi::c_long; 2],
        other: [std::ffi::c_long; 14],
    }
    unsafe extern "C" {
        fn getrusage(who: std::ffi::c_int, out: *mut Usage) -> std::ffi::c_int;
    }
    let mut u = Usage {
        user: [0; 2],
        sys: [0; 2],
        other: [0; 14],
    };
    if unsafe { getrusage(1, &mut u) } != 0 {
        return (0, 0);
    }
    let ns = |v: [std::ffi::c_long; 2]| v[0] as u64 * 1_000_000_000 + v[1] as u64 * 1000;
    (ns(u.user), ns(u.sys))
}
fn eligible<M: Mem>(kv: &KvManager<M>, near: u32) -> Result<usize, String> {
    if near < 2
        || kv.plan.is_some()
        || kv.far_seal_pending()
        || kv.failed_snapshot_backing.is_some()
    {
        return Err("idle checkpoint requires quiescent KV and the raw rollback horizon".into());
    }
    let k = kv.kinds.first().ok_or("missing target")?;
    let spec = k.spec.global.as_ref().ok_or("missing target global log")?;
    if k.spec.name != "target"
        || (kv.cfg.e, spec.streams, spec.row_elems, spec.dtype_new) != (4096, 8, 1024, Dtype::Fp8)
    {
        return Err("idle checkpoint requires original native FP8 target geometry".into());
    }
    let rollback = k
        .rings
        .iter()
        .map(|r| r.spec.extra as u64)
        .min()
        .ok_or("missing rollback rings")?;
    Ok((kv.n.saturating_sub(kv.cfg.e * u64::from(near) + rollback) / kv.cfg.e) as usize)
}
impl IdleStore {
    pub(crate) fn new(root: PathBuf) -> Result<Self, String> {
        std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        Ok(Self {
            root,
            signal: IdleInterrupt(Arc::new(InterruptState {
                generation: AtomicU64::new(0),
                when: Mutex::new(None),
            })),
            records: BTreeMap::new(),
            capture: None,
            worker: None,
            stats: IdleStats::default(),
            retry_after_input: None,
        })
    }
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }
    pub(crate) fn interrupt_handle(&self) -> IdleInterrupt {
        self.signal.clone()
    }
    pub(crate) fn descriptor<M: Mem>(&self, kv: &KvManager<M>, index: usize) -> Option<&Blob> {
        let h = kv.kinds.first()?.log.get(index)?;
        self.descriptor_for(index, &h.ext)
    }
    pub(crate) fn descriptor_for(&self, _index: usize, ext: &Extent) -> Option<&Blob> {
        if *ext.state.lock().unwrap() != ExtentState::Durable {
            return None;
        }
        self.records.get(&ext.id)
    }
    /// Only for an already authenticated, successfully published canonical/packed
    /// import, or the version pinned by this worker. A durable raw lease will COW
    /// on truncate+append even without a second session holder.
    pub(crate) fn adopt_imported<M: Mem>(
        &mut self,
        kv: &KvManager<M>,
        index: usize,
        b: Blob,
    ) -> Result<(), String> {
        let h = kv.kinds[0]
            .log
            .get(index)
            .ok_or("missing immutable import source")?;
        if (index as u64 + 1) * kv.cfg.e > kv.n
            || !matches!(h.ext.dtype, ExtentFormat::Fp8 | ExtentFormat::JointFp8)
            || *h.ext.state.lock().unwrap() == ExtentState::Open
            || (h.ext.dtype == ExtentFormat::JointFp8
                && (!b.packed || b.allocated()? as u64 != h.ext.units.bytes))
        {
            return Err("invalid materialization for immutable import".into());
        }
        b.allocated()?;
        *h.ext.state.lock().unwrap() = ExtentState::Durable;
        self.records.insert(h.ext.id, b);
        if self.records.len() > MAX_RECORDS {
            let live: std::collections::BTreeSet<_> =
                kv.kinds[0].log.iter().map(|h| h.ext.id).collect();
            self.records.retain(|id, _| live.contains(id));
        }
        Ok(())
    }
    pub(crate) fn poll<M: Mem>(&mut self, kv: &mut KvManager<M>) -> Result<IdleStats, String> {
        if self
            .capture
            .as_ref()
            .is_some_and(|c| c.generation != self.signal.generation())
        {
            self.capture.take();
            self.stats.aborted += 1;
        }
        let Some(work) = self.worker.as_ref() else {
            return Ok(self.stats.clone());
        };
        let done = match work.done.try_recv() {
            Ok(x) => x,
            Err(TryRecvError::Empty) => return Ok(self.stats.clone()),
            Err(TryRecvError::Disconnected) => {
                self.worker.take();
                self.stats.failed += 1;
                self.stats.last_error =
                    Some("immutable worker terminated without a receipt".into());
                self.retry_after_input = Some(self.signal.generation());
                return Ok(self.stats.clone());
            }
        };
        let work = self.worker.take().unwrap();
        match done.result {
            Ok(b) => {
                self.stats.completed += 1;
                self.stats.committed_worker_wall_ns += done.wall;
                self.stats.committed_worker_user_ns += done.user;
                self.stats.committed_worker_sys_ns += done.sys;
                if b.packed {
                    self.stats.packed_file_bytes += b.used;
                } else {
                    self.stats.raw_file_bytes += b.used;
                }
                if kv.kinds[0]
                    .log
                    .get(work.index)
                    .is_some_and(|h| h.ext.id == work.pin.id())
                    && (work.index as u64 + 1) * kv.cfg.e <= kv.n
                {
                    self.adopt_imported(kv, work.index, b)?;
                } else {
                    self.stats.stale += 1;
                }
            }
            Err(e) if e == immutable::INTERRUPTED => {
                self.stats.aborted += 1;
                self.stats.aborted_worker_wall_ns += done.wall;
                self.stats.aborted_worker_user_ns += done.user;
                self.stats.aborted_worker_sys_ns += done.sys;
                self.stats.max_interrupt_to_worker_stop_ns = self
                    .stats
                    .max_interrupt_to_worker_stop_ns
                    .max(done.stop_latency);
            }
            Err(e) => {
                self.stats.failed += 1;
                self.stats.last_error = Some(e);
                self.retry_after_input = Some(self.signal.generation());
            }
        }
        Ok(self.stats.clone())
    }
    /// One call copies <=2 MiB. Caller samples generation before checking its
    /// input queue and returns to it after Partial. Busy/NoWork require no spin.
    pub(crate) fn capture_next<M: Mem>(
        &mut self,
        kv: &mut KvManager<M>,
        near: u32,
        generation: u64,
    ) -> Result<IdleProgress, String> {
        self.poll(kv)?;
        if self.signal.generation() != generation {
            self.capture.take();
            return Ok(IdleProgress::Interrupted);
        }
        if self.retry_after_input == Some(generation) {
            return Ok(IdleProgress::NoWork);
        }
        if self.worker.is_some() {
            return Ok(IdleProgress::Busy);
        }
        let end = eligible(kv, near)?;
        if self.capture.as_ref().is_some_and(|c| {
            c.index >= end
                || kv.kinds[0]
                    .log
                    .get(c.index)
                    .is_none_or(|h| h.ext.id != c.pin.id())
        }) {
            self.capture.take();
            self.stats.stale += 1;
        }
        if self.capture.is_none() {
            let Some(index) = (0..end).find(|&i| {
                let h = &kv.kinds[0].log[i];
                matches!(h.ext.dtype, ExtentFormat::Fp8 | ExtentFormat::JointFp8)
                    && !self.records.contains_key(&h.ext.id)
            }) else {
                return Ok(IdleProgress::NoWork);
            };
            let pin = kv
                .read_full_extent(0, index)
                .ok_or("idle capture selected an open extent")?;
            let bytes = pin.bytes() as usize;
            if bytes > codec::RAW_BYTES || bytes == 0 || bytes % codec::QUANTUM != 0 {
                return Err("unexpected immutable capture geometry".into());
            }
            self.capture = Some(Capture {
                index,
                pin,
                bytes: vec![0; bytes],
                cursor: 0,
                generation,
            });
        }
        let c = self.capture.as_mut().unwrap();
        let n = (c.bytes.len() - c.cursor).min(CAPTURE);
        let start = Instant::now();
        if let Err(e) = kv.mem.read(
            c.pin.loc().add(c.cursor as u64),
            &mut c.bytes[c.cursor..c.cursor + n],
        ) {
            self.capture.take();
            return Err(e);
        }
        self.stats.max_capture_ns = self.stats.max_capture_ns.max(elapsed(start));
        self.stats.capture_calls += 1;
        self.stats.captured_bytes += n as u64;
        c.cursor += n;
        if self.signal.generation() != generation {
            self.capture.take();
            self.stats.aborted += 1;
            return Ok(IdleProgress::Interrupted);
        }
        if c.cursor < c.bytes.len() {
            return Ok(IdleProgress::Partial);
        }
        let Capture {
            index, pin, bytes, ..
        } = self.capture.take().unwrap();
        let packed = pin.held.ext.dtype == ExtentFormat::JointFp8;
        let signal = self.signal.clone();
        let root = self.root.clone();
        let (tx, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("kv-checkpoint".into())
            .spawn(move || {
                let t = Instant::now();
                let (u, s) = thread_cpu();
                let stopped = || signal.generation() != generation;
                let result = if packed {
                    immutable::persist_wire(&root, &bytes, &stopped)
                } else {
                    immutable::persist(&root, &bytes, &stopped)
                };
                let (end_u, end_s) = thread_cpu();
                let stop_latency = if stopped() {
                    signal.0.when.lock().unwrap().map_or(0, elapsed)
                } else {
                    0
                };
                let _ = tx.send(Completion {
                    result,
                    wall: elapsed(t),
                    user: end_u.saturating_sub(u),
                    sys: end_s.saturating_sub(s),
                    stop_latency,
                });
            })
            .map_err(|e| e.to_string())?;
        self.worker = Some(InFlight {
            index,
            pin,
            done: rx,
        });
        Ok(IdleProgress::Submitted)
    }
    /// Pure test for actual ready pressure work. A cached descriptor whose file
    /// changed will still be checked against its digest by the eventual swap.
    pub(crate) fn may_swap<M: Mem>(&self, kv: &KvManager<M>, near: u32) -> bool {
        let Ok(end) = eligible(kv, near) else {
            return false;
        };
        let stats = kv.elastic.stats();
        kv.kinds[0].log.iter().enumerate().any(|(i, h)| {
            let old = &h.ext;
            if Arc::strong_count(old) != 1 || Arc::weak_count(old) != 0 || old.holders() != 1 {
                return false;
            }
            (i < end
                && old.dtype == ExtentFormat::Fp8
                && self.descriptor_for(i, old).is_some_and(|b| b.packed))
                || (stats.kv_carved - stats.kv_used >= old.units.units
                    && old.units.offset == stats.boundary
                    && old.units.joint_disjoint_hole())
        })
    }
    /// No CPU encode, no raw D2H. Overlap recovery reconstructs the original
    /// only if the checked packed upload or the subsequent table write fails.
    pub(crate) fn swap_oldest<M: Mem>(
        &mut self,
        kv: &mut KvManager<M>,
        near: u32,
        requests: &[(u64, u64)],
        reserve_slots: u64,
        max_moves: usize,
    ) -> Result<SwapStats, String> {
        let start = Instant::now();
        self.poll(kv)?;
        let pressure = |kv: &KvManager<M>| !kv.elastic.kv_requests_fit(requests, reserve_slots);
        let before = kv.elastic.stats();
        let mut r = SwapStats {
            pressure_before: pressure(kv),
            ..Default::default()
        };
        if !r.pressure_before || max_moves == 0 {
            r.pressure_after = r.pressure_before;
            return Ok(r);
        }
        kv.joint_idle()?;
        let end = eligible(kv, near)?;
        let mut visited = 0;
        while (r.packed + r.relocated) < max_moves as u64 && pressure(kv) {
            // Once old interior savings form a full hole, a disjoint copy of the
            // frontier lease can immediately give physical units back to experts.
            let frontier = kv.kinds[0]
                .log
                .iter()
                .enumerate()
                .find(|(_, h)| h.ext.units.offset == kv.elastic.stats().boundary)
                .map(|(i, _)| i);
            if let Some(i) = frontier {
                let old = &kv.kinds[0].log[i].ext;
                if Arc::strong_count(old) == 1 && Arc::weak_count(old) == 0 && old.holders() == 1 {
                    if let Some(mv) = old.units.reserve_joint_move(old.units.units)? {
                        if !mv.overlaps_source() {
                            let bytes = mv.bytes;
                            kv.joint_publish(PendingMove {
                                index: i,
                                old_id: old.id,
                                format: old.dtype,
                                target: Target::Move(mv),
                                original: Vec::new(),
                                upload: None,
                            })?;
                            r.relocated += 1;
                            r.device_copy_bytes += bytes;
                            kv.elastic.release_free_kv();
                            continue;
                        }
                    }
                }
            }
            let mut moved = false;
            while visited < end {
                let i = visited;
                visited += 1;
                let old = &kv.kinds[0].log[i].ext;
                if old.dtype != ExtentFormat::Fp8 {
                    continue;
                }
                let Some(b) = self.descriptor(kv, i).filter(|b| b.packed).cloned() else {
                    continue;
                };
                if Arc::strong_count(old) != 1 || Arc::weak_count(old) != 0 || old.holders() != 1 {
                    r.shared_skipped += 1;
                    continue;
                }
                let old_id = old.id;
                let bytes = match immutable::read(&self.root, &b, false) {
                    Ok(v) => v,
                    Err(_) => {
                        // Keep the intact GPU original and recapture it next idle.
                        self.records.remove(&old_id);
                        r.store_misses += 1;
                        continue;
                    }
                };
                r.read_file_bytes += b.used;
                let Some(mv) = old
                    .units
                    .reserve_joint_move(bytes.len() as u64 / codec::QUANTUM as u64)?
                else {
                    continue;
                };
                r.uploaded_bytes += mv.bytes;
                kv.joint_publish(PendingMove {
                    index: i,
                    old_id,
                    format: ExtentFormat::JointFp8,
                    target: Target::Move(mv),
                    original: Vec::new(),
                    upload: Some(bytes),
                })?;
                self.adopt_imported(kv, i, b)?;
                r.packed += 1;
                kv.elastic.release_free_kv();
                moved = true;
                break;
            }
            if !moved {
                break;
            }
        }
        let after = kv.elastic.stats();
        r.pressure_after = pressure(kv);
        r.saved_lease_bytes = (before.kv_used - after.kv_used) * before.kv_unit;
        r.released_boundary_bytes = after.boundary - before.boundary;
        r.gained_slot_units = after.units_capacity - before.units_capacity;
        r.elapsed_ns = elapsed(start);
        Ok(r)
    }
}
impl Drop for IdleStore {
    fn drop(&mut self) {
        self.signal.interrupt();
    }
}
