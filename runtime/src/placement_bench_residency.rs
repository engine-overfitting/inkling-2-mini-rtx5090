//! Benchmark-only exact restoration of expert-to-slot bindings, including idle spare leases.
use super::*;

pub(crate) struct SlotPlacement {
    policy: Policy,
    budget: u64,
}

impl SlotPlacement {
    pub(crate) fn identity(&self) -> String {
        let p = &self.policy;
        format!("{:?}", (self.budget, &p.costs, &p.leases, &p.order, &p.occupied, &p.entries, p.clock))
    }
}

impl ResidencyManager {
    pub(crate) fn bench_capture(&self, rt: &Runtime) -> Result<SlotPlacement, String> {
        self.require_ready()?;
        if self.cfg.mode != ResidencyMode::AliasOnly { return Err("placement benchmark needs exact alias mode".into()); }
        self.check_pool(rt)?;
        let mut table = vec![0u8; KEYS * 8];
        cuda::memcpy_dtoh(&mut table, rt.region_ptr(SLOT_TABLES)).map_err(|e| e.to_string())?;
        for (key, bytes) in table.chunks_exact(8).enumerate() {
            let expected = self.cached_ptr(rt, key).unwrap_or_else(|| self.alias(key));
            if u64::from_le_bytes(bytes.try_into().unwrap()) != expected {
                return Err(format!("placement benchmark: device table does not match expert {key}"));
            }
        }
        Ok(SlotPlacement { policy: self.policy.clone(), budget: self.cfg.resident_bytes })
    }

    /// The caller synchronized all launches, published host aliases, and restored this run's slot owners.
    /// Copy from authoritative pinned weights, including experts which moved during the previous reply.
    pub(crate) fn bench_restore(&mut self, rt: &Runtime, saved: &SlotPlacement) -> Result<(), String> {
        self.policy.clone_from(&saved.policy);
        self.cfg.resident_bytes = saved.budget;
        self.check_pool(rt)?;
        for key in 0..KEYS {
            if let Some(dst) = self.cached_ptr(rt, key) {
                let b = &self.backing[key / N_EXPERTS];
                let source = unsafe { b.buf.host.add(key % N_EXPERTS * b.stride as usize) };
                unsafe { cuda::memcpy_htod_async(dst, source, b.geometry.bytes as usize, &self.copy) }
                    .map_err(|e| e.to_string())?;
            }
        }
        self.copy.synchronize().map_err(|e| e.to_string())?;
        self.readiness.invalidate_tables();
        for layer in 0..N_LAYERS { self.publish_layer(rt, layer, false)?; }
        self.readiness.tables_published();
        self.validate_and_enable(rt)
    }
}
