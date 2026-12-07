//! Diagnostic checkpoint for a fixed document frontier, excluded from normal serving builds.
use super::*;
use crate::arena::placement_bench::SlotLayout;
use crate::residency::placement_bench::SlotPlacement;
use crate::session_image::{hash_parts, hex};

pub struct PlacementCheckpoint {
    n: u64,
    layout: SlotLayout,
    slots: Option<SlotPlacement>,
    order: Vec<usize>,
    cold: usize,
    events: u64,
    make_room_ms: f64,
    ema: Vec<f64>,
    rank: Vec<usize>,
    hits: Vec<u8>,
    forwards: u64,
    interval: u64,
    turn: TurnPlacement,
    stats: ExactAdaptStats,
    host_experts: usize,
    // Exact slot-backed expert inventory, sampled outside timed decode.
    resident_by_format: [usize; 2],
    resident_weight_bytes: u64,
    resident_slot_bytes: u64,
    leased_slot_bytes: u64,
    far_rows: u64,
    nvfp4_bytes: u64,
    graph_stats: (u64, u64),
    pub digest: String,
    pub physical_digest: String,
}

impl PlacementCheckpoint {
    pub fn pending_hits(&self) -> u64 {
        self.hits.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as u64).sum()
    }

    pub fn routing_history_is_empty(&self) -> bool {
        matches!(self.turn, TurnPlacement::Disabled | TurnPlacement::BetweenTurns) &&
            self.pending_hits() == 0 && self.forwards == 0 && self.ema.iter().all(|&x| x == 0.0) &&
            self.stats.checks == 0 && self.stats.swaps == 0 && self.stats.swap_bytes == 0
    }

    pub fn same_eviction_order(&self, other: &Self) -> bool { self.order == other.order }

    pub fn receipt(&self) -> String {
        let pending = self.pending_hits();
        format!("digest={} n={} cold={} events={} checks={} swaps={} swap_bytes={} ema_sum={:.12e} pending_hits={} forwards={} interval={} remainder={} host_experts={} graph_updates={} graph_insts={} far_rows={} nvfp4_bytes={} physical_digest={} resident_nv={} resident_mx={} resident_weight_bytes={} resident_slot_bytes={} leased_slot_bytes={}",
                self.digest, self.n, self.cold, self.events, self.stats.checks, self.stats.swaps,
                self.stats.swap_bytes, self.ema.iter().sum::<f64>(), pending, self.forwards, self.interval,
                self.forwards % self.interval.max(1), self.host_experts, self.graph_stats.0, self.graph_stats.1,
                self.far_rows, self.nvfp4_bytes, self.physical_digest, self.resident_by_format[0],
                self.resident_by_format[1], self.resident_weight_bytes, self.resident_slot_bytes, self.leased_slot_bytes)
    }
}

impl Engine {
    /// Synchronize and authenticate both the published device bindings and pending device hit counts.
    /// Timing totals are restored but excluded from the digest so that independent processes can agree.
    pub fn bench_placement(&mut self) -> Result<PlacementCheckpoint, String> {
        self.ensure_idle()?;
        self.rt.ctx.synchronize().map_err(|e| e.to_string())?;
        if !self.strict_fp8_kv { return Err("placement benchmark requires strict FP8 KV".into()); }
        let far_rows = self.kv.far_rows();
        let nvfp4_bytes = self.far_kv_stats().map_or(0, |s| s.nvfp4_bytes);
        if far_rows != 0 || nvfp4_bytes != 0 { return Err("strict FP8 benchmark found packed KV".into()); }
        let exact = self.exact_kv.as_ref().ok_or("missing exact KV placement")?;
        let a = exact.adapt.as_ref().ok_or("missing adaptive expert policy")?;
        let manager = self.residency.get_mut().as_ref();
        let host_experts = manager.map_or(0, |m| N_EXPERTS * N_LAYERS - m.cached_expert_count());
        let layout = self.rt.elastic.bench_slot_layout();
        let slots = manager.map(|m| m.bench_capture(&self.rt)).transpose()?;
        let mut resident_by_format = [0usize; 2];
        let mut resident_weight_bytes = 0u64;
        for (layer, g) in self.rt.geometry.iter().enumerate() {
            let resident = (0..N_EXPERTS).filter(|&e| manager.map_or(true, |m| m.is_resident(layer*N_EXPERTS+e))).count();
            resident_by_format[usize::from(g.format == ExpertFormat::Mxfp8)] += resident;
            resident_weight_bytes += resident as u64 * g.bytes;
        }
        let unit = self.rt.layout.slot_unit;
        let resident_slot_bytes = (resident_by_format[0] + 2*resident_by_format[1]) as u64 * unit;
        let leased_slot_bytes = self.rt.elastic.stats().units_used * unit;

        if manager.is_none() {
            let mut table = vec![0u8; N_EXPERTS * N_LAYERS * 8];
            cuda::memcpy_dtoh(&mut table, self.rt.region_ptr(crate::engine::SLOT_TABLES)).map_err(|e| e.to_string())?;
            for (key, bytes) in table.chunks_exact(8).enumerate() {
                let id = self.rt.slot_map[key / N_EXPERTS][key % N_EXPERTS].ok_or("missing full-resident slot")?;
                if self.rt.slot_ptr(id) != u64::from_le_bytes(bytes.try_into().unwrap()) {
                    return Err(format!("placement benchmark: detached expert table mismatch at {key}"));
                }
            }
        }
        let mut hits = vec![0; a.hits.bytes];
        cuda::memcpy_dtoh(&mut hits, a.hits.ptr).map_err(|e| e.to_string())?;
        let graph_independent = format!("{:?}", (self.kv.n, &exact.order, exact.cold, exact.events,
            &a.rank, a.forwards, a.interval, (a.decay.to_bits(), a.ratio.to_bits(), a.margin.to_bits(), a.max_swaps, a.turn, a.draft_swaps, a.balance_batch),
            (a.stats.checks, a.stats.swaps, a.stats.swap_bytes, a.stats.cheap_events, a.stats.cheap_moved, a.stats.full_events)));
        let ema_bits: Vec<u8> = a.ema.iter().flat_map(|v| v.to_le_bytes()).collect();
        let layout_id = layout.identity();
        let slots_id = slots.as_ref().map_or_else(|| "direct".into(), SlotPlacement::identity);
        let digest = hex(&hash_parts(&[b"exact-projections-placement-v1", layout_id.as_bytes(),
            slots_id.as_bytes(), graph_independent.as_bytes(), &ema_bits, &hits])?);
        // Compare placement across policies without removing their controls from the full restart digest.
        let physical_state = format!("{:?}", (self.kv.n, &exact.order, exact.cold, exact.events, &a.rank, a.forwards,
            a.stats.checks, a.stats.swaps, a.stats.swap_bytes, a.stats.cheap_events, a.stats.cheap_moved, a.stats.full_events));
        let physical_digest = hex(&hash_parts(&[b"exact-projections-physical-placement-v1", layout_id.as_bytes(),
            slots_id.as_bytes(), physical_state.as_bytes(), &ema_bits, &hits])?);
        Ok(PlacementCheckpoint { n: self.kv.n, layout, slots, order: exact.order.clone(), cold: exact.cold,
            events: exact.events, make_room_ms: exact.make_room_ms, ema: a.ema.clone(), rank: a.rank.clone(),
            hits, forwards: a.forwards, interval: a.interval, turn: a.turn, stats: a.stats, host_experts, resident_by_format, resident_weight_bytes, resident_slot_bytes, leased_slot_bytes, far_rows, nvfp4_bytes, graph_stats: self.graph_stats.get(), digest, physical_digest })
    }

    /// The caller first restores the Session to this document, including all physical KV leases.
    /// Drop captured graphs for the same initial graph state on fresh and restored measurements.
    pub fn bench_restore_placement(&mut self, saved: &PlacementCheckpoint) -> Result<String, String> {
        self.ensure_idle()?;
        if self.kv.n != saved.n || self.residency.get_mut().is_some() != saved.slots.is_some() {
            return Err("placement benchmark: restore document Session before expert placement".into());
        }
        self.drain_and_destroy_graphs()?;
        if let Some(m) = self.residency.get_mut().as_mut() { m.recover_aliases(&self.rt)?; }
        self.rt.elastic.bench_restore_slots(&saved.layout)?;
        if let (Some(m), Some(slots)) = (self.residency.get_mut().as_mut(), &saved.slots) {
            m.bench_restore(&self.rt, slots)?;
        }
        let ek = self.exact_kv.as_mut().ok_or("missing exact KV placement")?;
        ek.order.clone_from(&saved.order);
        ek.cold = saved.cold;
        ek.events = saved.events;
        ek.make_room_ms = saved.make_room_ms;
        let a = ek.adapt.as_mut().ok_or("missing adaptive expert policy")?;
        a.ema.clone_from(&saved.ema);
        a.rank.clone_from(&saved.rank);
        a.forwards = saved.forwards;
        a.turn = saved.turn;
        a.stats = saved.stats;
        cuda::memcpy_htod(a.hits.ptr, &saved.hits).map_err(|e| e.to_string())?;
        let restored = self.bench_placement()?;
        if restored.digest != saved.digest { return Err("placement benchmark: restored state digest differs".into()); }
        Ok(restored.digest)
    }

    /// For the independent first process and cross-prompt control, discard only target graph history.
    pub fn bench_clear_graphs(&mut self) -> Result<(), String> { self.drain_and_destroy_graphs() }
}
