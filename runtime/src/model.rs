//! What the checkpoint holds, sorted into the residency groups of architecture.md §3:
//! always-resident tensors, per-layer expert stacks (sliced into one slot per expert), and tensors
//! that never go to the device in text-only serving (embedding: host row lookup; vision tower).

use crate::safetensors::{Header, TensorInfo};

pub const N_LAYERS: usize = 24;
pub const N_EXPERTS: usize = 128;

/// The four stacked tensors of one layer's experts, in slot order. Their leading dim is 128.
pub const EXPERT_PARTS: [&str; 4] = ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    /// Copied into the arena's weight region at start-up.
    Resident,
    /// Part of a stacked expert tensor: lives in expert slots / the host tier.
    Expert,
    /// Embedding table: row gathers on the host.
    HostOnly,
    /// Vision tower: loaded on demand, not in this slice.
    Lazy,
}

pub fn classify(name: &str) -> Residency {
    if name.starts_with("model.visual.") {
        return Residency::Lazy;
    }
    if name == "model.llm.embed.weight" {
        return Residency::HostOnly;
    }
    if name.contains(".mlp.experts.") && EXPERT_PARTS.iter().any(|p| name.ends_with(&format!(".{p}"))) {
        return Residency::Expert;
    }
    Residency::Resident
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    Nvfp4,
    Mxfp8,
}

/// Byte geometry of one expert of one layer, derived from the header (not hard-coded).
#[derive(Debug, Clone)]
pub struct ExpertGeometry {
    pub layer: usize,
    pub format: ExpertFormat,
    /// Per part: (file offset of the stacked tensor, bytes per expert).
    pub parts: [(u64, u64); 4],
    /// Bytes of one expert = sum of the four parts.
    pub bytes: u64,
}

impl ExpertGeometry {
    pub fn of(h: &Header, layer: usize) -> Result<ExpertGeometry, String> {
        let mut parts = [(0u64, 0u64); 4];
        let mut fmt = ExpertFormat::Nvfp4;
        for (i, p) in EXPERT_PARTS.iter().enumerate() {
            let t: &TensorInfo = h.get(&format!("model.llm.layers.{layer}.mlp.experts.{p}"))?;
            if t.shape.first() != Some(&(N_EXPERTS as u64)) || t.bytes % N_EXPERTS as u64 != 0 {
                return Err(format!("{}: expected a [128, ...] stack", t.name));
            }
            if i == 0 {
                fmt = match t.dtype.as_str() {
                    "U8" => ExpertFormat::Nvfp4,
                    "F8_E4M3" => ExpertFormat::Mxfp8,
                    d => return Err(format!("{}: unknown expert dtype {d}", t.name)),
                };
            }
            parts[i] = (t.offset, t.bytes / N_EXPERTS as u64);
        }
        let bytes = parts.iter().map(|p| p.1).sum();
        Ok(ExpertGeometry { layer, format: fmt, parts, bytes })
    }
    /// Offset of part `i` inside a slot (parts are packed back to back).
    pub fn part_offset_in_slot(&self, i: usize) -> u64 {
        self.parts[..i].iter().map(|p| p.1).sum()
    }
    /// File range of part `i` of expert `e`.
    pub fn file_range(&self, i: usize, e: usize) -> (u64, u64) {
        (self.parts[i].0 + e as u64 * self.parts[i].1, self.parts[i].1)
    }
}

/// The always-resident tensors in file order (so the arena copy is one forward pass over the file).
pub fn resident_tensors(h: &Header) -> Vec<&TensorInfo> {
    let mut v: Vec<&TensorInfo> = h.tensors.values().filter(|t| classify(&t.name) == Residency::Resident).collect();
    v.sort_by_key(|t| t.offset);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification() {
        assert_eq!(classify("model.llm.layers.3.attn.wq_du.weight"), Residency::Resident);
        assert_eq!(classify("model.llm.layers.3.mlp.experts.w13_weight"), Residency::Expert);
        assert_eq!(classify("model.llm.layers.3.mlp.experts.w2_weight_scale"), Residency::Expert);
        // per-layer scalar tables stay resident: the kernels index them by expert id
        assert_eq!(classify("model.llm.layers.3.mlp.experts.w13_weight_amax"), Residency::Resident);
        assert_eq!(classify("model.llm.layers.3.mlp.experts.w2_weight_outer_scale_denominator"), Residency::Resident);
        assert_eq!(classify("model.llm.layers.3.mlp.gate.weight"), Residency::Resident);
        assert_eq!(classify("model.llm.embed.weight"), Residency::HostOnly);
        assert_eq!(classify("model.llm.unembed.weight"), Residency::Resident);
        assert_eq!(classify("model.visual.proj_in.weight"), Residency::Lazy);
    }
}
