//! Idle checkpoint work for the serving engine. Only the serving thread accesses device state.
use super::*;
use crate::kv::joint_kv_store::idle::IdleStore;
use crate::session_image::checkpoint::{self, MissingPolicy};
use std::path::Path;

impl Engine {
    pub fn enable_joint_checkpoints(&mut self, root: &Path) -> Result<IdleInterrupt, String> {
        self.check_session_state()?;
        if self.joint_idle.is_some() || !self.joint_threshold || self.image_identity.is_none() {
            return Err("checkpoint store requires a new original-FP8 checkpoint engine".into());
        }
        std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
        let store = IdleStore::new(std::fs::canonicalize(root).map_err(|e| e.to_string())?)?;
        let handle = store.interrupt_handle();
        self.joint_idle = Some(store);
        Ok(handle)
    }

    pub fn checkpoint_idle_step(&mut self, generation: u64) -> Result<IdleProgress, String> {
        self.ensure_idle()?;
        let signal = self.joint_idle.as_ref().ok_or("checkpoint store is disabled")?.interrupt_handle();
        if signal.generation() != generation { return Ok(IdleProgress::Interrupted); }
        if self.joint_idle_generation != Some(generation) {
            // Reply kernels can still be finishing on a nondefault CUDA stream.
            // Read-only capture needs their completion but does not invalidate graphs.
            self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
            self.joint_idle_generation = Some(generation);
        }
        let stats = self.joint_idle.as_mut().unwrap().poll(&mut self.kv)?;
        if stats.completed > self.joint_idle_completions {
            self.joint_idle_completions = stats.completed;
            eprintln!("JOINT_IDLE n={} {stats:?}", self.kv.n);
            if self.exact_kv.as_ref().is_some_and(|e| e.cold > 0)
                && signal.generation() == generation {
                self.checkpoint_swap(&[], self.exact_kv_reserve(0))?;
            }
        }
        let progress = self.joint_idle.as_mut().unwrap().capture_next(&mut self.kv, joint_serving::NEAR_EXTENTS, generation)?;
        if progress == IdleProgress::Submitted && std::env::var_os("INKLING_CHECKPOINT_TRACE").is_some() {
            eprintln!("JOINT_IDLE_SUBMITTED n={} generation={generation}", self.kv.n);
        }
        Ok(progress)
    }

    pub fn checkpoint_worker_stats(&mut self) -> Result<Option<String>, String> {
        let Some(store) = self.joint_idle.as_mut() else { return Ok(None); };
        let stats = store.poll(&mut self.kv)?;
        Ok(Some(format!("completed={} aborted={} rejected={} stop_ns={} max_capture_ns={} captured_bytes={}",
            stats.completed, stats.aborted, stats.failed, stats.max_interrupt_to_worker_stop_ns,
            stats.max_capture_ns, stats.captured_bytes)))
    }

    pub(super) fn checkpoint_append_pressure(&mut self, rows: u64) -> Result<(), String> {
        if self.joint_idle.is_none() { return Ok(()); }
        let requests = self.kv.far_append_requests(rows);
        if requests.is_empty() { return Ok(()); }
        let cold = self.exact_kv.as_ref().map_or(0, |s| s.cold);
        let reserve = self.exact_kv_reserve(cold);
        self.checkpoint_swap(&requests, reserve)
    }

    fn checkpoint_swap(&mut self, requests: &[(u64, u64)], reserve: u64) -> Result<(), String> {
        if self.kv.elastic.kv_requests_fit(requests, reserve) { return Ok(()); }
        let store = self.joint_idle.as_mut().unwrap();
        store.poll(&mut self.kv)?;
        if !store.may_swap(&self.kv, joint_serving::NEAR_EXTENTS) { return Ok(()); }
        self.drain_and_destroy_graphs()?;
        // Reader setup must succeed before changing a GPU descriptor.
        if self.joint.is_none() { self.joint = Some(joint_serving::Serving::load(true)?); }
        let store = self.joint_idle.as_mut().unwrap();
        // Limit the amount of layout work charged to a single foreground allocation.
        let result = store.swap_oldest(&mut self.kv, joint_serving::NEAR_EXTENTS, requests, reserve, 1);
        let stats = match result {
            Ok(stats) => stats,
            Err(cause) => {
                self.drain_and_destroy_graphs()?;
                if let Err(recovery) = self.kv.joint_recover_after_drain() {
                    self.poison_execution();
                    return Err(format!("checkpoint swap failed: {cause}; rollback failed: {recovery}"));
                }
                return Err(cause);
            }
        };
        let cold = self.exact_kv.as_ref().map_or(0, |s| s.cold);
        if stats.gained_slot_units > 0 && cold > 0 { self.repay_joint_experts(cold)?; }
        eprintln!("JOINT_PRESSURE n={} requested_extents={} {stats:?}", self.kv.n, requests.len());
        Ok(())
    }

    pub(crate) fn check_checkpoint_eviction(&mut self, path: &Path, digest: &str, tokens: &[u32], revision: u64)
        -> Result<(), String> {
        self.check_session_state()?;
        let store = self.joint_idle.as_mut().ok_or("checkpoint store is disabled")?;
        store.interrupt_handle().interrupt();
        store.poll(&mut self.kv)?;
        if self.kv.kinds[0].log.iter().any(|h| h.ext.holders() != 1 || std::sync::Arc::strong_count(&h.ext) != 1) {
            return Err("BUSY: target KV is pinned by another holder".into());
        }
        let identity = self.image_identity.as_ref().ok_or("checkpoint engine has no image identity")?;
        let image = crate::session_image::validate(path, identity, &self.kv.cfg)?;
        if !image.is_checkpoint() || image.receipt().manifest_sha256 != digest || image.tokens != tokens
            || image.revision() != revision || *image.state() != self.kv.image_descriptor()? {
            return Err("checkpoint generation differs from the resident target".into());
        }
        self.drain_and_destroy_graphs()
    }

    pub(crate) fn save_joint_checkpoint(&mut self, name: &str, tokens: &[u32], revision: u64, missing: MissingPolicy)
        -> Result<checkpoint::Receipt, String> {
        self.check_session_state()?;
        let identity = self.image_identity.clone().ok_or("checkpoint engine has no image identity")?;
        self.drain_and_destroy_graphs()?;
        let store = self.joint_idle.as_mut().ok_or("checkpoint store is disabled")?;
        store.poll(&mut self.kv)?;
        let path = checkpoint::generation_path(store.root(), name)?;
        let mut buffer = vec![0; crate::session_image::STREAM_BUFFER_BYTES];
        let mut read_failed = false;
        let result = checkpoint::save_live(&path, identity, tokens, revision, &mut self.kv,
            |i, extent| store.descriptor_for(i, extent).cloned(), missing, &mut read_failed, &mut buffer);
        if read_failed {
            self.poison_execution();
            if self.rt.ctx.synchronize().is_err() { self.image_quarantine = Some((None, buffer)); }
        }
        result
    }
}
