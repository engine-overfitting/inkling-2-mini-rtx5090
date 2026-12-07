//! Branch-only original-FP8 storage policy. The stock append descriptor stays in the GPU arena.
use super::*;
use crate::joint_kv_scan::JointKvScan;
use crate::residency::Mapped;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const NEAR_EXTENTS: u32 = 2;
pub(super) const RAW_EXTENT: u64 = 64 * MIB;

pub(super) struct Serving {
    pub(super) scan: JointKvScan,
    pub(super) use_packed: bool,
    pub(super) wide_active: bool,
    pub(super) direct_active: bool,
    direct: Option<(cuda::Module, Function)>,
    // Original bytes for immutable pages referenced by a stock-only reader. Key by physical
    // version ID: a fork at the same token position may have entirely different payloads.
    mirrors: BTreeMap<u64, Mapped>,
    table: Option<Mapped>,
    last_sweep: Option<(u64, u64, u64)>,
    /// Forwards that needed the host-mapped raw view (slow path; benchmarks and tests assert zero).
    raw_views: u64,
}

impl Serving {
    pub(super) fn load(threshold: bool) -> Result<Self, String> {
        let prefill = std::env::var("INKLING_JOINT_PREFILL");
        let mode = if threshold && matches!(prefill.as_deref(), Err(std::env::VarError::NotPresent) | Ok("")) { Ok("direct") } else { prefill.as_deref() };
        let direct = match mode {
            Err(std::env::VarError::NotPresent) | Ok("") | Ok("mapped") => None,
            #[cfg(feature = "joint-fp8-prefill")]
            Ok("direct") => {
                let m = cuda::Module::load(include_bytes!(concat!(env!("OUT_DIR"), "/joint_far_attn_fp8.cubin")))
                    .map_err(|e| e.to_string())?;
                let f = m.function("joint_far_attn_fp8").map_err(|e| e.to_string())?;
                f.set_max_dynamic_smem(94_208).map_err(|e| e.to_string())?;
                Some((m, f))
            }
            #[cfg(not(feature = "joint-fp8-prefill"))]
            Ok("direct") => return Err("direct FP8 prefill requires joint-fp8-prefill".into()),
            _ => return Err("INKLING_JOINT_PREFILL must be mapped or direct".into()),
        };
        macro_rules! module {
            ($name:literal) => { include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cubin")).as_slice() };
        }
        Ok(Self {
            scan: JointKvScan::load([module!("joint_fp8_kv2"), module!("joint_fp8_kv4"), module!("joint_fp8_kv6"),
                module!("joint_fp8_kv10"), module!("joint_fp8_kv13"), module!("joint_fp8_kv16")])?,
            use_packed: false, wide_active: false, direct_active: false, direct, mirrors: BTreeMap::new(), table: None, last_sweep: None,
            raw_views: 0,
        })
    }

    pub(super) fn reset_views(&mut self) {
        self.mirrors.clear();
        self.table = None;
        self.wide_active = false;
        self.use_packed = false;
        self.direct_active = false;
        self.last_sweep = None;
    }

    pub(super) fn retain_active_mirrors(&mut self, kind: &crate::kv::KindState) {
        if self.mirrors.is_empty() { return; }
        let live: BTreeSet<_> = kind.log.iter().filter(|h| h.ext.dtype == ExtentFormat::JointFp8)
            .map(|h| h.ext.id).collect();
        self.mirrors.retain(|id,_| live.contains(id));
    }

    pub(super) fn direct_fn(&self) -> Option<Function> {
        self.direct.as_ref().filter(|_| self.direct_active).map(|(_, f)| *f)
    }

    pub(super) fn table_ptr(&self) -> u64 {
        self.table.as_ref().expect("raw view published before forward").device_ptr()
    }
}

impl Engine {
    /// (packed joint extents in the live log, forwards that took the host-mapped raw view so far).
    pub fn joint_stats(&self) -> (usize, u64) {
        let packed = self.kv.kinds[0].log.iter().filter(|h| h.ext.dtype == ExtentFormat::JointFp8).count();
        (packed, self.joint.as_ref().map_or(0, |j| j.raw_views))
    }

    // An already packed snapshot keeps its reader even if a later repayment brings cold to zero.
    pub(super) fn arm_joint_live_if_needed(&mut self) -> Result<(), String> {
        if self.joint_threshold && self.joint.is_none() && self.kv.n >= LONG_KV_FRONTIER
            && self.exact_kv.as_ref().is_some_and(|e| e.cold > 0) {
            self.joint = Some(Serving::load(true)?);
        }
        Ok(())
    }

    pub(super) fn joint_image_has_pressure(&self, state: &crate::kv::image::StateDesc) -> bool {
        if !self.joint_threshold { return false; }
        #[cfg(feature = "joint-checkpoint")]
        let continuous = self.joint_idle.is_some();
        #[cfg(not(feature = "joint-checkpoint"))]
        let continuous = false;
        if !continuous && state.n < LONG_KV_FRONTIER { return false; }
        // Each original extent reserves the full raw allocation, including the partial last one.
        // This is the same all-expert reserve settle_serving_image uses after attachment.
        let units = RAW_EXTENT / self.kv.elastic.kv_unit();
        let requests = vec![(units, 1); state.extents.len()];
        !self.kv.elastic.kv_requests_fit(&requests, self.exact_kv_reserve(0))
    }

    pub(super) fn open_joint_image(
        &mut self, image: &mut crate::session_image::ValidatedImage, path: &std::path::Path,
        pressure: bool,
    ) -> Result<bool, String> {
        if !pressure { return Ok(false); }
        let store = self.joint_sidecar_root(path);
        if !image.is_checkpoint() && !image.open_joint_sidecar(&store, NEAR_EXTENTS) { return Ok(false); }
        if self.joint.is_none() { self.joint = Some(Serving::load(true)?); }
        Ok(true)
    }

    pub(super) fn joint_sidecar_root(&self, path: &std::path::Path) -> std::path::PathBuf {
        let store = std::env::var_os("INKLING_JOINT_SIDECAR_DIR").map(std::path::PathBuf::from);
        #[cfg(feature = "joint-checkpoint")]
        let store = store.or_else(|| self.joint_idle.as_ref().map(|s| s.root().to_owned()));
        store.unwrap_or_else(|| path.with_file_name("joint-fp8-sidecars"))
    }

    /// task joint-kv-default: a pressured mount without a valid sidecar serves its imported extents raw
    /// (they stay in the joint fallback set; no synchronous bulk seal). Build the verified sidecar on a
    /// low-priority host thread so the next mount of this image starts packed. CPU and disk only: the
    /// builder re-reads the canonical image, encodes, round-trips every record and publishes atomically.
    /// INKLING_JOINT_SIDECAR_WRITE=0 disables it. Skipped when the filesystem lacks room for the raw size
    /// of the eligible extents plus 4 GiB.
    pub(super) fn spawn_joint_sidecar_build(&self, path: &std::path::Path, eligible_extents: usize) {
        if std::env::var("INKLING_JOINT_SIDECAR_WRITE").as_deref() == Ok("0") {
            eprintln!("JOINT_SIDECAR_BUILD skipped=disabled");
            return;
        }
        let store = self.joint_sidecar_root(path);
        let need = eligible_extents as u64 * RAW_EXTENT + 4 * 1024 * MIB;
        let probe = store.ancestors().find(|p| p.exists()).map(std::path::Path::to_path_buf);
        let free = probe.as_deref().and_then(fs_free_bytes);
        if free.is_none_or(|f| f < need) {
            eprintln!("JOINT_SIDECAR_BUILD skipped=disk store={} free_bytes={free:?} need_bytes={need}", store.display());
            return;
        }
        let image = path.to_path_buf();
        let spawned = std::thread::Builder::new().name("joint-sidecar".into()).spawn(move || {
            // SAFETY: plain libc call; on Linux it lowers the priority of the calling thread only.
            unsafe { nice(19); }
            let t = std::time::Instant::now();
            match crate::session_image::joint_sidecar::build(&image, &store, None) {
                Ok(r) => eprintln!("JOINT_SIDECAR_BUILD store={} packed={} fallback={} encoded={} existing_blobs={} unique_written_bytes={} wall_s={:.2}",
                    store.display(), r.packed, r.fallback, r.encoded, r.existing_blobs, r.unique_written_bytes, t.elapsed().as_secs_f64()),
                Err(e) => eprintln!("JOINT_SIDECAR_BUILD failed store={} error={e} wall_s={:.2}", store.display(), t.elapsed().as_secs_f64()),
            }
        });
        if let Err(e) = spawned { eprintln!("JOINT_SIDECAR_BUILD failed spawn={e}"); }
    }

    fn joint_accepts_scan(&self, km: ScanMK, rows: usize, chunk: usize) -> bool {
        JointKvScan::supports(km.nt, km.sk, km.threads, km.smem, rows, chunk)
    }

    fn joint_covers_forward(&self, t: usize) -> bool {
        let mode = MULTIROW_SCAN.load(std::sync::atomic::Ordering::Relaxed);
        if t == 0 || t > SCANM_MAX_ROWS || !(mode == 2 || mode == 1 && t > 1) { return false; }
        let p = self.kv.n;
        let wide = crate::fwd::wide_scan_rows(t);
        if let Some((km, ch)) = self.single_wide_scan(p, t, wide) {
            return self.joint_accepts_scan(km, t, ch);
        }
        if wide && scanm_split8() {
            return (0..t).step_by(8).all(|r| {
                let rows = (t-r).min(8);
                let keys = p as usize + r + rows;
                self.k.a_scanm.iter().find(|k| 8 * k.nt >= 3 * rows).is_some_and(|&km|
                    self.joint_accepts_scan(km, rows, self.scanm_chunk(keys, rows, km.sk)))
            });
        }
        let keys = p as usize + t;
        let short = keys <= 524_288 && (9..=13).contains(&t);
        self.ordinary_verify_scan(t, short).is_some_and(|km|
            self.joint_accepts_scan(km, t, self.scanm_chunk(keys, t, km.sk)))
    }

    fn joint_sweep_key(&self) -> (u64, u64, u64) {
        let kind = &self.kv.kinds[0];
        let keep = self.kv.cfg.e * u64::from(NEAR_EXTENTS)
            + kind.rings.iter().map(|r| u64::from(r.spec.extra)).min().unwrap_or(0);
        let eligible = self.kv.n.saturating_sub(keep) / self.kv.cfg.e;
        let last = eligible.checked_sub(1).and_then(|i| kind.log.get(i as usize));
        (kind.log.first().map_or(0, |h| h.ext.id), eligible, last.map_or(0, |h| h.ext.id))
    }

    pub(super) fn repay_joint_experts(&mut self, cold_before: usize) -> Result<(), String> {
        if cold_before > 0 {
            let headroom = (self.kv.cfg.capacity.saturating_sub(self.kv.n)).div_ceil(self.kv.cfg.e)
                .min(self.exact_kv_headroom_now());
            let requests = vec![(RAW_EXTENT / self.kv.elastic.kv_unit(), 1); headroom as usize];
            let limit = self.kv.elastic.kv_requests_boundary_unit(&requests).ok_or("joint expert repayment headroom does not fit")?;
            let ek = self.exact_kv.as_ref().unwrap();
            let count = self.residency.borrow().as_ref().ok_or("joint repayment needs attached residency")?
                .static_cold_prefix(&self.rt, limit, &ek.order, 0)?;
            if count < cold_before {
                let mut mask = [false; N_LAYERS * N_EXPERTS];
                for &id in &ek.order[..count] { mask[id] = true; }
                self.apply_static_cold_offload(&mask)?;
                self.exact_kv.as_mut().unwrap().cold = count;
            }
        }
        Ok(())
    }

    pub(super) fn seal_joint_document(&mut self) -> Result<(), String> {
        #[cfg(feature = "joint-checkpoint")]
        if self.joint_idle.is_some() { return Ok(()); }
        if self.joint_threshold && (self.kv.n < LONG_KV_FRONTIER || self.exact_kv.as_ref().is_none_or(|e| e.cold == 0)) { return Ok(()); }
        let key = self.joint_sweep_key();
        if key.1 == 0 { return Ok(()); }
        if self.joint.as_ref().is_some_and(|j| j.last_sweep == Some(key))
            && !self.kv.joint_has_encodable(key.1 as usize) { return Ok(()); }
        self.ensure_idle()?;
        self.drain_and_destroy_graphs()?;
        let start = std::time::Instant::now();
        let report = match self.kv.joint_compact(NEAR_EXTENTS) {
            Ok(report) => report,
            Err(e) => {
                self.drain_and_destroy_graphs()?;
                if let Err(rollback) = self.kv.joint_recover_after_drain() {
                    self.poison_execution();
                    return Err(format!("joint seal failed: {e}; rollback failed: {rollback}"));
                }
                return Err(e);
            }
        };
        let cold_before = self.exact_kv.as_ref().map_or(0, |e| e.cold);
        let placement = |e: &Engine| e.residency.borrow().as_ref().map_or((0,0), |m|
            (m.resident_payload_bytes(), m.reserved_slot_bytes()));
        let before = placement(self);
        self.repay_joint_experts(cold_before)?;
        let after = placement(self);
        let key = self.joint_sweep_key();
        self.joint.as_mut().unwrap().last_sweep = Some(key);
        eprintln!("JOINT_SEAL n={} cold_before={} cold_after={} expert_payload_before={} expert_payload_after={} slot_bytes_before={} slot_bytes_after={} wall_ms={:.3} {:?}",
            self.kv.n, cold_before, self.exact_kv.as_ref().map_or(0,|e| e.cold), before.0, after.0, before.1, after.1,
            start.elapsed().as_secs_f64()*1e3, report);
        Ok(())
    }

    pub(super) fn prepare_joint_forward(&mut self, rows: usize) -> Result<(), String> {
        let covers = self.joint_covers_forward(rows);
        if covers { self.seal_joint_document()?; }
        let pages: Vec<_> = self.kv.kinds[0].log.iter().enumerate()
            .filter(|(_, h)| h.ext.dtype == ExtentFormat::JointFp8).map(|(i,h)| (i,h.ext.id)).collect();
        let packed = !pages.is_empty() && covers;
        let state = self.joint.as_ref().unwrap();
        let direct = rows > SCANM_MAX_ROWS && state.direct.is_some() && pages.last().is_some_and(|&(last, _)|
            self.prefill_far4.borrow().as_ref().is_some_and(|p| p.can_read_joint_prefix(
                rows, self.kv.n, self.kv.cfg.e, last, self.prefill_far_work_bytes())));
        let wide = !pages.is_empty() && !covers && !direct;
        if state.use_packed != packed || state.wide_active != wide || state.direct_active != direct { self.drain_and_destroy_graphs()?; }
        let state = self.joint.as_mut().unwrap();
        state.use_packed = packed;
        state.wide_active = wide;
        state.direct_active = direct;
        if direct {
            eprintln!("JOINT_PREFILL n={} rows={} packed_extents={}", self.kv.n, rows, pages.len());
        }
        if !wide { return Ok(()); }
        state.raw_views += 1;
        // A live snapshot can pin every packed lease. Expanding a second full GPU log can exhaust
        // the entire arena. Only the stock-only reader uses this immutable mapped raw view; the
        // graph-free call retains the exact stock shape, chunk, query and device-resident raw tail.
        let live: BTreeSet<_> = pages.iter().map(|&(_,id)| id).collect();
        state.mirrors.retain(|id,_| live.contains(id));
        let start = std::time::Instant::now();
        let mut created = 0;
        for (index, id) in pages {
            if let std::collections::btree_map::Entry::Vacant(entry) = state.mirrors.entry(id) {
                let bytes = self.kv.joint_raw_extent(index)?;
                entry.insert(Mapped::from_bytes(&bytes)?);
                created += 1;
            }
        }
        eprintln!("JOINT_RAW_VIEW slow_path=host_mapped_raw n={} rows={} new_bytes={} mapped_bytes={} materialize_ms={:.2}",
            self.kv.n, rows, created * RAW_EXTENT, state.mirrors.len() as u64 * RAW_EXTENT,
            start.elapsed().as_secs_f64()*1e3);
        Ok(())
    }

    pub(super) fn publish_joint_wide_table(&mut self) -> Result<(), String> {
        let state = self.joint.as_mut().unwrap();
        let max = self.kv.cfg.max_extents() as usize;
        let mut table = vec![0u8; 9 * max];
        for (i, h) in self.kv.kinds[0].log.iter().enumerate() {
            let ptr = match h.ext.dtype {
                ExtentFormat::Fp8 => self.rt.arena.ptr + h.ext.units.offset,
                ExtentFormat::JointFp8 => state.mirrors.get(&h.ext.id).ok_or("missing raw-view extent")?.device_ptr(),
                _ => return Err("joint raw view found incompatible KV".into()),
            };
            table[8*i..8*i+8].copy_from_slice(&ptr.to_le_bytes());
        }
        match state.table.as_mut() {
            Some(t) => t.replace(&table)?,
            None => state.table = Some(Mapped::from_bytes(&table)?),
        }
        Ok(())
    }
}

#[repr(C)]
struct StatVfs {
    f_bsize: u64, f_frsize: u64, f_blocks: u64, f_bfree: u64, f_bavail: u64,
    f_files: u64, f_ffree: u64, f_favail: u64, f_fsid: u64, f_flag: u64, f_namemax: u64, spare: [i32; 6],
}

unsafe extern "C" {
    fn statvfs(path: *const std::ffi::c_char, buf: *mut StatVfs) -> i32;
    fn nice(inc: i32) -> i32;
}

/// Bytes available to an unprivileged writer on the filesystem holding `path` (x86_64 glibc layout).
fn fs_free_bytes(path: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut s = std::mem::MaybeUninit::<StatVfs>::zeroed();
    // SAFETY: valid NUL-terminated path and a buffer of the platform struct's size.
    if unsafe { statvfs(c.as_ptr(), s.as_mut_ptr()) } != 0 { return None; }
    let s = unsafe { s.assume_init() };
    Some(s.f_bavail.saturating_mul(s.f_frsize))
}
