//! The process shape: context, arena, layout, staging, slot tables, host tier. Everything that needs
//! memory gets it here, at start-up; after `Runtime::start` returns nothing is allocated from the
//! driver again (the expert host tier is a pinned buffer sized at start, too).

use crate::arena::{self, align_up, Elastic, Layout, LayoutSpec, SlotId, ALIGN, MIB};
use crate::cuda::{self, Context, DeviceBuffer, Module, PinnedBuffer, Stream};
use crate::loader::{self, CopyItem, Dst, LoadOptions, LoadStats, Staging};
use crate::model::{self, ExpertFormat, ExpertGeometry, N_EXPERTS, N_LAYERS};
use crate::safetensors::{Header, TensorInfo};
use std::path::PathBuf;

pub static CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/runtime_kernels.cubin"));
/// The canonical global-attention kernels (opus-kern, task kernel-global-attention).
/// engine_kernels.cu + kernel-decode-fusion's decode_kernels.cu (when present at build time).
pub static DECODE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode_kernels.cubin"));
pub static ATTN_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_kernels.cubin"));
/// Multi-row global decode / verify scan (task multirow-scan-kernel).
pub static SCANM_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scanm_kernels.cubin"));

/// Fixed regions after the weights. Sizes derived in 00-model-facts.md ("Inference state").
pub const SLOT_TABLES: &str = "expert slot tables (24 x 128 x u64)";
pub const SWA_RING: &str = "sliding-window KV ring (40 visits x 1024 pos x 2048 B fp8)";
pub const CONV_RING: &str = "conv-state ring (48 visits x 3 pos x 6656 bf16)";
pub const SCRATCH: &str = "scratch (activations)";
pub const UNEMBED_FP8: &str = "unembed_fp8 (fp8 e4m3)";
pub const UNEMBED_FP8_SCALE: &str = "unembed_fp8_scale (f32)";
/// Task fp8-attn-proj: the 7 attention projections of all 24 layers as FP8 E4M3 + one FP32 scale per row.
pub const PROJ_FP8: &str = "attention projections (fp8 e4m3)";
pub const PROJ_FP8_SCALE: &str = "attention projection scales (f32 per row)";
/// Projection kinds in LayerW order: (q, r, gate, sink, k, v, o).
pub const PROJ_NAMES: [&str; 7] = ["wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv", "wo_ud"];
pub fn proj_tensor_name(layer: usize, kind: usize) -> String {
    format!("model.llm.layers.{layer}.attn.{}.weight", PROJ_NAMES[kind])
}
fn proj_kind_of(name: &str) -> Option<usize> {
    if !name.starts_with("model.llm.layers.") { return None; }
    PROJ_NAMES.iter().position(|k| name.ends_with(&format!(".attn.{k}.weight")))
}
pub const NOT_RESIDENT: u64 = 0;

pub struct Config {
    pub snapshot: PathBuf,
    pub arena_bytes: u64,
    /// Slot units reserved at start (one NVFP4 expert each).
    pub slot_units: u64,
    pub extent_bytes: u64,
    pub extents: u64,
    pub scratch_bytes: u64,
    pub staging_bufs: usize,
    pub staging_chunk: u64,
    /// Fixed regions supplied by the caller (the KV manager's tables and rings, engine scratch).
    /// When non-empty they replace the placeholder ring regions of slice 1.
    pub extra_fixed: Vec<(String, u64)>,
    /// Allocate an E4M3 head with per-row scales for the target or drafter.
    pub fp8_unembed: bool,
    /// Keep the original output weight when the target uses BF16.
    pub bf16_unembed: bool,
    /// Task fp8-attn-proj / proj-kind-ablation: storage format of each projection kind (PROJ_NAMES order:
    /// q, r, gate, sink, k, v, o): PROJ_BF16 (resident BF16), PROJ_FP8 (e4m3 + f32 row scale) or PROJ_NV4X2.
    pub proj_fmt: [u8; 7],
}
/// Prefill staging of two-term NVFP4 projections (one layer's seven tensors as BF16, filled per visit).
pub const PROJ_DQ: &str = "attention projection prefill staging (bf16)";
pub const PROJ_BF16_FMT: u8 = 0;
pub const PROJ_FP8_FMT: u8 = 1;
pub const PROJ_NV4X2_FMT: u8 = 2;
/// Index of a projection kind name (q, r, gate, sink, k, v, o).
pub fn proj_kind_index(k: &str) -> Option<usize> {
    ["q", "r", "gate", "sink", "k", "v", "o"].iter().position(|x| *x == k)
}

impl Config {
    /// Default arena: the gpu-run budget minus room for the context, module and driver (1 GiB).
    pub fn default_arena_bytes() -> u64 {
        let budget_mib: u64 = std::env::var("GPU_RUN_MEM_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096 + 1024);
        budget_mib.saturating_sub(1024) * MIB
    }
}

pub struct Runtime {
    pub header: Header,
    pub layout: Layout,
    pub arena: DeviceBuffer,
    pub elastic: Elastic,
    pub stream: Stream,
    pub staging: Staging,
    pub module: Module,
    pub file: PathBuf,
    /// slot_map[layer][expert] (host mirror of the device slot tables).
    pub slot_map: Vec<[Option<SlotId>; N_EXPERTS]>,
    pub geometry: Vec<ExpertGeometry>,
    pub resident_bytes: u64,
    pub fp8_unembed: bool,
    /// Any projection kind stored low-bit.
    pub fp8_proj: bool,
    pub proj_fmt: [u8; 7],
    /// fp8_proj: (weight, scale) offsets inside PROJ_FP8 / PROJ_FP8_SCALE, [layer][kind], and (N, K).
    pub proj_fp8: Vec<[(u64, u64, u64, u64); 7]>,
    // Rust drops fields in declaration order. Keep the primary context alive until every
    // arena, stream, module and pinned staging resource above has been destroyed.
    pub ctx: Context,
}

impl Runtime {
    pub fn start(cfg: &Config) -> Result<Runtime, String> {
        let file = cfg.snapshot.join("model-00001-of-00001.safetensors");
        let header = Header::read(&file)?;
        let geometry = (0..N_LAYERS).map(|l| ExpertGeometry::of(&header, l)).collect::<Result<Vec<_>, _>>()?;
        let unit = align_up(geometry[0].bytes, ALIGN);
        for g in &geometry {
            let need = match g.format {
                ExpertFormat::Nvfp4 => 1,
                ExpertFormat::Mxfp8 => 2,
            };
            if g.bytes > need * unit {
                return Err(format!("layer {}: expert of {} B does not fit {need} slot unit(s)", g.layer, g.bytes));
            }
        }
        let resident: Vec<&TensorInfo> = model::resident_tensors(&header)
            .into_iter()
            .filter(|t| !(!cfg.bf16_unembed && t.name == "model.llm.unembed.weight"))
            .filter(|t| proj_kind_of(&t.name).map_or(true, |k| cfg.proj_fmt[k] == PROJ_BF16_FMT))
            .collect();
        let resident_bytes = resident.iter().map(|t| t.bytes).sum();
        let mut fixed = if cfg.extra_fixed.is_empty() {
            vec![
                (SLOT_TABLES.into(), (N_LAYERS * N_EXPERTS * 8) as u64),
                (SWA_RING.into(), 40 * 1024 * 2048),
                (CONV_RING.into(), 48 * 3 * (1024 + 1024 + 2304 + 2304) * 2),
                (SCRATCH.into(), cfg.scratch_bytes),
            ]
        } else {
            let mut v = vec![(SLOT_TABLES.into(), (N_LAYERS * N_EXPERTS * 8) as u64), (SCRATCH.into(), cfg.scratch_bytes)];
            v.extend(cfg.extra_fixed.iter().cloned());
            v
        };
        if cfg.fp8_unembed {
            let t = header.tensors.get("model.llm.unembed.weight").ok_or("checkpoint missing model.llm.unembed.weight")?;
            if t.shape.len() != 2 {
                return Err(format!("unexpected unembed.weight shape {:?}", t.shape));
            }
            fixed.push((UNEMBED_FP8.into(), t.shape[0] * t.shape[1]));
            fixed.push((UNEMBED_FP8_SCALE.into(), t.shape[0] * 4));
        }
        let mut proj_fp8 = Vec::new();
        let any_low = cfg.proj_fmt.iter().any(|&f| f != PROJ_BF16_FMT);
        if any_low {
            let (mut wo, mut so) = (0u64, 0u64);
            for l in 0..N_LAYERS {
                let mut row = [(0u64, 0u64, 0u64, 0u64); 7];
                for (kind, r) in row.iter_mut().enumerate() {
                    let name = proj_tensor_name(l, kind);
                    let t = header.tensors.get(&name).ok_or(format!("checkpoint missing {name}"))?;
                    if t.shape.len() != 2 || t.bytes != t.shape[0] * t.shape[1] * 2 {
                        return Err(format!("{name}: expected a bf16 matrix, got {:?}", t.shape));
                    }
                    *r = (wo, so, t.shape[0], t.shape[1]);
                    if cfg.proj_fmt[kind] == PROJ_BF16_FMT { continue; }
                    let (wb, sb) = if cfg.proj_fmt[kind] == PROJ_NV4X2_FMT {
                        (t.shape[0] * t.shape[1] + t.shape[0] * t.shape[1] / 8, t.shape[0] * 8)
                    } else {
                        (t.shape[0] * t.shape[1], t.shape[0] * 4)
                    };
                    wo += align_up(wb, 256);
                    so += align_up(sb, 256);
                }
                proj_fp8.push(row);
            }
            fixed.push((PROJ_FP8.into(), wo));
            fixed.push((PROJ_FP8_SCALE.into(), so));
            if cfg.proj_fmt.iter().any(|&f| f == PROJ_NV4X2_FMT) {
                // offsets of the seven kinds inside one layer's staging = the BF16 layout of layer 0
                fixed.push((PROJ_DQ.into(), (0..7).map(|k| align_up(proj_fp8[0][k].2 * proj_fp8[0][k].3 * 2, 256)).sum()));
            }
        }
        let spec = LayoutSpec {
            arena_bytes: cfg.arena_bytes,
            resident: resident.iter().map(|t| (t.name.clone(), t.bytes)).collect(),
            fixed,
            slot_unit: unit,
            min_slot_units: cfg.slot_units,
            kv_unit: cfg.extent_bytes,
            min_kv_units: cfg.extents,
            fixed_align: 2 * MIB,
        };
        let layout = Layout::plan(&spec)?;
        crate::util::start_mark("runtime: header + layout");

        let ctx = Context::new(0).map_err(|e| e.to_string())?;
        crate::util::start_mark("runtime: CUDA context");
        let (free, _) = ctx.mem_info().map_err(|e| e.to_string())?;
        if (free as u64) < cfg.arena_bytes + 256 * MIB {
            return Err(format!(
                "arena of {} MiB does not fit: {} MiB free on the device",
                cfg.arena_bytes / MIB,
                free as u64 / MIB
            ));
        }
        // The only device allocation of the process.
        let arena = DeviceBuffer::alloc(cfg.arena_bytes as usize).map_err(|e| e.to_string())?;
        crate::util::start_mark("runtime: arena alloc");
        let elastic = Elastic::new(&layout);
        let stream = Stream::new().map_err(|e| e.to_string())?;
        let staging = Staging::new(cfg.staging_bufs, cfg.staging_chunk).map_err(|e| e.to_string())?;
        crate::util::start_mark("runtime: pinned staging alloc");
        let module = Module::load(CUBIN).map_err(|e| e.to_string())?;
        crate::util::start_mark("runtime: module load");
        let rt = Runtime {
            ctx,
            header,
            layout,
            arena,
            elastic,
            stream,
            staging,
            module,
            file,
            slot_map: vec![[None; N_EXPERTS]; N_LAYERS],
            geometry,
            resident_bytes,
            fp8_unembed: cfg.fp8_unembed,
            fp8_proj: any_low,
            proj_fmt: cfg.proj_fmt,
            proj_fp8,
        };
        if cuda::prof::enabled() {
            // gpuprof manifest: name every byte of the arena (no effect unless INKLING_PROF_MANIFEST is set)
            for (name, off) in &rt.layout.tensor_offset {
                let bytes = rt.header.tensors.get(name).map_or(0, |t| t.bytes);
                // the embedding is a gather of T rows, not a full read
                cuda::prof::register(rt.arena.ptr + off, bytes, name, name != "model.llm.embed.weight", true);
            }
            for r in &rt.layout.regions[1..] {
                // fixed regions are activations, rings, tables and small derived tensors: per-step reads are small
                // (L2) or declared by launch-site hints (sliding-window KV); only the expert slot table points at
                // bytes whose read size the kernel decides (routing), so it stays unsized unless hinted
                let w = r.name.contains("unembed");
                let sized = r.name != SLOT_TABLES;
                cuda::prof::register(rt.arena.ptr + r.offset, r.bytes, &r.name, w, sized);
            }
            let eb = rt.layout.elastic_base;
            cuda::prof::register(rt.arena.ptr + eb, cfg.arena_bytes - eb, "elastic (expert slots + KV)", false, false);
        }
        // every table entry starts as "not resident"
        cuda::memset_d8(rt.region_ptr(SLOT_TABLES), 0, N_LAYERS * N_EXPERTS * 8).map_err(|e| e.to_string())?;
        Ok(rt)
    }

    pub fn region_ptr(&self, name: &str) -> u64 {
        self.arena.ptr + self.layout.region(name).offset
    }
    pub fn tensor_ptr(&self, name: &str) -> u64 {
        self.arena.ptr + self.layout.tensor_offset[name]
    }
    pub fn slot_ptr(&self, s: SlotId) -> u64 {
        self.arena.ptr + self.elastic.slot_offset(s)
    }

    /// Copy every always-resident tensor into the weight region.
    pub fn load_resident(&self, opts: LoadOptions) -> Result<LoadStats, String> {
        let mut items: Vec<CopyItem> = model::resident_tensors(&self.header)
            .iter()
            .filter(|t| self.layout.tensor_offset.contains_key(&t.name))
            .map(|t| CopyItem { file_off: t.offset, len: t.bytes, dst: Dst::Dev(self.tensor_ptr(&t.name)) })
            .collect();
        loader::load(&self.file, &mut items, opts, &self.staging, &self.stream)
    }

    /// Stream BF16 unembed.weight from the checkpoint through a temporary scratch slice and quantize
    /// each vocabulary row into the arena's FP8 E4M3 weight + FP32 scale regions (zero extra VRAM peak).
    pub fn load_unembed_fp8(&self, scratch_dev: u64, scratch_bytes: u64, quant_fn: &cuda::Function, opts: LoadOptions) -> Result<(), String> {
        if !self.fp8_unembed { return Ok(()); }
        let t = self.header.tensors.get("model.llm.unembed.weight").ok_or("checkpoint missing model.llm.unembed.weight")?;
        let n_rows = t.shape[0];
        let k_cols = t.shape[1];
        let row_bytes = k_cols * 2;
        let chunk_rows = (scratch_bytes / row_bytes).min(16_384).max(1);
        let dst_w8 = self.region_ptr(UNEMBED_FP8);
        let dst_sc = self.region_ptr(UNEMBED_FP8_SCALE);
        let k_i32 = k_cols as i32;
        let mut r0 = 0u64;
        while r0 < n_rows {
            let rows = chunk_rows.min(n_rows - r0);
            let mut items = vec![CopyItem {
                file_off: t.offset + r0 * row_bytes,
                len: rows * row_bytes,
                dst: Dst::Dev(scratch_dev),
            }];
            loader::load(&self.file, &mut items, opts, &self.staging, &self.stream)?;
            let w8_ptr = dst_w8 + r0 * k_cols;
            let sc_ptr = dst_sc + r0 * 4;
            let n_i32 = rows as i32;
            let mut args: [*mut std::ffi::c_void; 5] = [
                &scratch_dev as *const u64 as *mut _,
                &w8_ptr as *const u64 as *mut _,
                &sc_ptr as *const u64 as *mut _,
                &n_i32 as *const i32 as *mut _,
                &k_i32 as *const i32 as *mut _,
            ];
            unsafe {
                cuda::launch_raw(*quant_fn, cuda::Dim::new((rows as u32, 1, 1), 256, 0), &self.stream, &mut args)
            }.map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            r0 += rows;
        }
        Ok(())
    }

    /// Task fp8-attn-proj: device (weight, scale) pointers of projection `kind` of `layer`.
    pub fn proj_fp8_ptr(&self, layer: usize, kind: usize) -> (u64, u64) {
        let (w, s, _, _) = self.proj_fp8[layer][kind];
        (self.region_ptr(PROJ_FP8) + w, self.region_ptr(PROJ_FP8_SCALE) + s)
    }

    /// Task fp8-attn-proj: stream every BF16 attention projection through a scratch slice and quantize
    /// its rows into the FP8 regions (per-row amax / 448 scale, round to nearest, satfinite). No extra
    /// VRAM: the BF16 tensors never get an arena region.
    pub fn load_proj_fp8(&self, scratch_dev: u64, scratch_bytes: u64, quant_fn: &cuda::Function, opts: LoadOptions) -> Result<(), String> {
        if !self.fp8_proj { return Ok(()); }
        self.load_proj_nv4x2()?;
        for l in 0..N_LAYERS {
            for kind in 0..7 {
                if self.proj_fmt[kind] != PROJ_FP8_FMT { continue; }
                let t = &self.header.tensors[&proj_tensor_name(l, kind)];
                let (n_rows, k_cols) = (t.shape[0], t.shape[1]);
                let row_bytes = k_cols * 2;
                let chunk_rows = (scratch_bytes / row_bytes).clamp(1, n_rows);
                let (dst_w8, dst_sc) = self.proj_fp8_ptr(l, kind);
                let k_i32 = k_cols as i32;
                let mut r0 = 0u64;
                while r0 < n_rows {
                    let rows = chunk_rows.min(n_rows - r0);
                    let mut items = vec![CopyItem { file_off: t.offset + r0 * row_bytes, len: rows * row_bytes, dst: Dst::Dev(scratch_dev) }];
                    loader::load(&self.file, &mut items, opts, &self.staging, &self.stream)?;
                    let (w8_ptr, sc_ptr, n_i32) = (dst_w8 + r0 * k_cols, dst_sc + r0 * 4, rows as i32);
                    let mut args: [*mut std::ffi::c_void; 5] = [
                        &scratch_dev as *const u64 as *mut _,
                        &w8_ptr as *const u64 as *mut _,
                        &sc_ptr as *const u64 as *mut _,
                        &n_i32 as *const i32 as *mut _,
                        &k_i32 as *const i32 as *mut _,
                    ];
                    unsafe { cuda::launch_raw(*quant_fn, cuda::Dim::new((rows as u32, 1, 1), 256, 0), &self.stream, &mut args) }
                        .map_err(|e| e.to_string())?;
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    r0 += rows;
                }
            }
        }
        Ok(())
    }

    /// Format ladder: two-term NVFP4 projections, quantized on the host (16 threads) from the checkpoint's BF16.
    /// Per [N, K] tensor: codes1 [N][K/2] (low nibble = even k), codes2, scales1 [N][K/16] e4m3, scales2;
    /// per row (o1, o2) f32 at the scale region. Term 1 = NVFP4 of W (inkling.reference.quant.nvfp4_quantize:
    /// four-over-six, outer = row amax / 1536); term 2 = the same quantizer on W - deq(term 1).
    fn load_proj_nv4x2(&self) -> Result<(), String> {
        let f = std::fs::File::open(&self.file).map_err(|e| e.to_string())?;
        for l in 0..N_LAYERS {
            for kind in 0..7 {
                if self.proj_fmt[kind] != PROJ_NV4X2_FMT { continue; }
                let (codes, scales, ob) = self.quant_proj_nv4x2(&f, l, kind)?;
                let (dw, ds) = self.proj_fp8_ptr(l, kind);
                cuda::memcpy_htod(dw, &codes).map_err(|e| e.to_string())?;
                cuda::memcpy_htod(dw + codes.len() as u64, &scales).map_err(|e| e.to_string())?;
                cuda::memcpy_htod(ds, &ob).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Two-term NVFP4 of one projection from the checkpoint's BF16 (see load_proj_nv4x2): (codes [term][n][k/2],
    /// scales [term][n][k/16], outer (o1, o2) f32 per row as bytes), exactly the bytes load_proj_nv4x2 uploads.
    pub(crate) fn quant_proj_nv4x2(&self, f: &std::fs::File, l: usize, kind: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
        use std::os::unix::fs::FileExt;
        let t = &self.header.tensors[&proj_tensor_name(l, kind)];
        let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
        let mut raw = vec![0u8; n * k * 2];
        f.read_exact_at(&mut raw, t.offset).map_err(|e| e.to_string())?;
        let w: Vec<f32> = raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
        let mut codes = vec![0u8; n * k]; // [term][n][k/2]
        let mut scales = vec![0u8; n * k / 8]; // [term][n][k/16]
        let mut outer = vec![0f32; n * 2];
        {
            let (c1, c2) = codes.split_at_mut(n * k / 2);
            let (s1, s2) = scales.split_at_mut(n * k / 16);
            let nt = 16usize;
            let rows_per = n.div_ceil(nt);
            std::thread::scope(|sc| {
                let parts = w.chunks(rows_per * k).zip(c1.chunks_mut(rows_per * k / 2)).zip(c2.chunks_mut(rows_per * k / 2))
                    .zip(s1.chunks_mut(rows_per * k / 16)).zip(s2.chunks_mut(rows_per * k / 16)).zip(outer.chunks_mut(rows_per * 2));
                for (((((wc, c1c), c2c), s1c), s2c), oc) in parts {
                    sc.spawn(move || {
                        let mut deq = vec![0f32; k];
                        let mut res = vec![0f32; k];
                        for r in 0..wc.len() / k {
                            let row = &wc[r * k..(r + 1) * k];
                            oc[2 * r] = nv4_quant_row(row, &mut c1c[r * k / 2..(r + 1) * k / 2], &mut s1c[r * k / 16..(r + 1) * k / 16], &mut deq);
                            for i in 0..k { res[i] = row[i] - deq[i]; }
                            oc[2 * r + 1] = nv4_quant_row(&res, &mut c2c[r * k / 2..(r + 1) * k / 2], &mut s2c[r * k / 16..(r + 1) * k / 16], &mut deq);
                        }
                    });
                }
            });
        }
        let ob: Vec<u8> = outer.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok((codes, scales, ob))
    }

    /// Copy items for one layer of experts into the given destinations (one per expert).
    fn expert_items(&self, layer: usize, dst: &dyn Fn(usize) -> Dst) -> Vec<CopyItem> {
        let g = &self.geometry[layer];
        let mut items = Vec::with_capacity(4 * N_EXPERTS);
        for e in 0..N_EXPERTS {
            for p in 0..4 {
                let (off, len) = g.file_range(p, e);
                let rel = g.part_offset_in_slot(p);
                let d = match dst(e) {
                    Dst::Dev(a) => Dst::Dev(a + rel),
                    Dst::Host(h) => Dst::Host(unsafe { h.add(rel as usize) }),
                };
                items.push(CopyItem { file_off: off, len, dst: d });
            }
        }
        items
    }

    /// Allocate a slot for every expert of `layer`, load them, and publish the slot table.
    pub fn load_expert_layer(&mut self, layer: usize, opts: LoadOptions) -> Result<LoadStats, String> {
        let units = match self.geometry[layer].format {
            ExpertFormat::Nvfp4 => 1,
            ExpertFormat::Mxfp8 => 2,
        };
        let mut slots = [None; N_EXPERTS];
        for (e, s) in slots.iter_mut().enumerate() {
            *s = Some(self.elastic.alloc_slot(units, (layer * N_EXPERTS + e) as u32).ok_or("out of expert slots")?);
        }
        let ptrs: Vec<u64> = slots.iter().map(|s| self.slot_ptr(s.unwrap())).collect();
        let mut items = self.expert_items(layer, &|e| Dst::Dev(ptrs[e]));
        let st = loader::load(&self.file, &mut items, opts, &self.staging, &self.stream)?;
        self.slot_map[layer] = slots;
        self.publish_slot_table(layer)?;
        Ok(st)
    }

    /// Write layer `layer`'s 128 device pointers (0 = not resident) into the device slot table.
    pub fn publish_slot_table(&self, layer: usize) -> Result<(), String> {
        let mut row = [0u8; N_EXPERTS * 8];
        for (e, s) in self.slot_map[layer].iter().enumerate() {
            let p = s.map(|s| self.slot_ptr(s)).unwrap_or(NOT_RESIDENT);
            row[e * 8..e * 8 + 8].copy_from_slice(&p.to_le_bytes());
        }
        cuda::memcpy_htod(self.region_ptr(SLOT_TABLES) + (layer * N_EXPERTS * 8) as u64, &row).map_err(|e| e.to_string())
    }

    pub fn dump_layout(&self) -> String {
        arena::dump(&self.layout, &self.elastic.stats(), self.arena.ptr)
    }
}

/// Pinned host tier: one layer of experts in slot format (each expert contiguous, slot-unit stride),
/// so a fetch is exactly one H2D copy.
pub struct HostTier {
    pub layer: usize,
    pub buf: PinnedBuffer,
    pub stride: u64,
    pub expert_bytes: u64,
}

impl HostTier {
    pub fn alloc(rt: &Runtime, layer: usize) -> Result<HostTier, String> {
        let g = &rt.geometry[layer];
        let stride = align_up(g.bytes, ALIGN);
        let buf = PinnedBuffer::alloc((stride * N_EXPERTS as u64) as usize).map_err(|e| e.to_string())?;
        Ok(HostTier { layer, buf, stride, expert_bytes: g.bytes })
    }
    pub fn load(&self, rt: &Runtime, opts: LoadOptions) -> Result<LoadStats, String> {
        let base = self.buf.as_ptr();
        let stride = self.stride as usize;
        let mut items = rt.expert_items(self.layer, &|e| Dst::Host(unsafe { base.add(e * stride) }));
        loader::load(&rt.file, &mut items, opts, &rt.staging, &rt.stream)
    }
    /// Enqueue the copy of expert `e` into slot memory at `dst` (async on `s`).
    pub fn fetch_async(&self, e: usize, dst: u64, s: &Stream) -> cuda::Result<()> {
        unsafe { cuda::memcpy_htod_async(dst, self.buf.as_ptr().add(e * self.stride as usize), self.expert_bytes as usize, s) }
    }
}

/// e4m3 value (non-negative, representable) -> its bits.
fn e4m3_bits(v: f32) -> u8 {
    if v <= 0.0 { return 0; }
    let e = v.log2().floor() as i32;
    if e < -6 { return (v / (-9f32).exp2()).round() as u8; } // subnormal: m * 2^-9
    let m = ((v / (e as f32).exp2() - 1.0) * 8.0).round() as i32;
    (((e + 7) << 3) | m) as u8
}
/// round to e4m3 (RN, satfinite), x >= 0
fn e4m3_round(x: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    let e = x.log2().floor().max(-6.0);
    let step = (e - 3.0).exp2();
    ((x / step).round_ties_even() * step).min(448.0)
}
/// e2m1 round (nearest, ties as cvt.rn.satfinite.e2m1x2.f32 / inkling.reference.quant.e2m1_round) -> (code, value)
fn e2m1_code(x: f32) -> (u8, f32) {
    let a = x.abs();
    let (c, v) = if a <= 0.25 { (0u8, 0.0) } else if a < 0.75 { (1, 0.5) } else if a <= 1.25 { (2, 1.0) } else if a < 1.75 { (3, 1.5) }
        else if a <= 2.5 { (4, 2.0) } else if a < 3.5 { (5, 3.0) } else if a <= 5.0 { (6, 4.0) } else { (7, 6.0) };
    if x.is_sign_negative() && c != 0 { (c | 8, -v) } else { (c, v) }
}
/// NVFP4 (four-over-six) of one row: packed codes (low nibble = even k), e4m3 block scales, dequantized row; returns outer.
pub fn nv4_quant_row(r: &[f32], codes: &mut [u8], scales: &mut [u8], deq: &mut [f32]) -> f32 {
    let amax = r.iter().fold(0f32, |m, &v| m.max(v.abs()));
    if amax == 0.0 { codes.fill(0); scales.fill(0); deq.fill(0.0); return 0.0; }
    let enc = 1536.0 / amax;
    let outer = amax / 1536.0;
    for (bi, b) in r.chunks(16).enumerate() {
        let bmax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let mut best: (f32, f32, [u8; 16], [f32; 16]) = (f32::INFINITY, 0.0, [0; 16], [0.0; 16]);
        for div in [6.0f32, 4.0] {
            let sc = e4m3_round((bmax * enc / div).min(448.0));
            let inv = if sc > 0.0 { 1.0 / (sc * outer) } else { 0.0 };
            let (mut q, mut dv, mut err) = ([0u8; 16], [0f32; 16], 0f32);
            for i in 0..16 {
                let (c, v) = e2m1_code(b[i] * inv);
                q[i] = c; dv[i] = v * sc * outer; err += (dv[i] - b[i]).abs();
            }
            if err < best.0 { best = (err, sc, q, dv); }
        }
        scales[bi] = e4m3_bits(best.1);
        for i in 0..8 { codes[bi * 8 + i] = best.2[2 * i] | (best.2[2 * i + 1] << 4); }
        deq[bi * 16..bi * 16 + 16].copy_from_slice(&best.3);
    }
    outer
}

#[cfg(test)]
mod nv4_tests {
    use super::*;
    #[test]
    fn e4m3_bits_roundtrip() {
        for v in [0.0f32, 2f32.powi(-9), 3.0 * 2f32.powi(-9), 2f32.powi(-6), 1.0, 1.125, 1.875, 3.5, 240.0, 448.0] {
            let b = e4m3_bits(v);
            let back = if b & 0x78 == 0 { (b & 7) as f32 * 2f32.powi(-9) } else { (1.0 + (b & 7) as f32 / 8.0) * 2f32.powi(((b >> 3) & 15) as i32 - 7) };
            assert_eq!(back, v, "{v}");
        }
    }
    #[test]
    fn nv4_row_error_and_two_terms() {
        let k = 256;
        let r: Vec<f32> = (0..k).map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * (1.0 + (i % 5) as f32)).collect();
        let (mut c, mut s, mut d1, mut d2) = (vec![0u8; k / 2], vec![0u8; k / 16], vec![0f32; k], vec![0f32; k]);
        nv4_quant_row(&r, &mut c, &mut s, &mut d1);
        let res: Vec<f32> = r.iter().zip(&d1).map(|(a, b)| a - b).collect();
        nv4_quant_row(&res, &mut c, &mut s, &mut d2);
        let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let e1: Vec<f32> = r.iter().zip(&d1).map(|(a, b)| a - b).collect();
        let e2: Vec<f32> = r.iter().zip(d1.iter().zip(&d2)).map(|(a, (b, c))| a - b - c).collect();
        assert!(n(&e1) / n(&r) < 0.12 && n(&e2) / n(&r) < 0.02, "{} {}", n(&e1) / n(&r), n(&e2) / n(&r));
    }
}
