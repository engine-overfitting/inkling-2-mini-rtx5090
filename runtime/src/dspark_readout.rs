//! Full-vocabulary learned readout for the bounded single-session DSpark draft.
//! The target LM head is shared. Only a single 512-byte previous-token embedding
//! is read from the draft checkpoint per sampled step. The exact logits used for
//! the draw are returned to the stochastic target verifier.
//! Reimplements the Markov-head readout of vLLM's Inkling2DSparkModel (see the provenance note in dspark_context.rs).
use crate::cuda::{self, Context, DeviceBuffer, Dim, Function, Module, Stream};
use crate::fwd::{D, MODEL_CONTEXT_TOKENS, VOCAB};
use crate::{launch, launch_pdl};
use crate::safetensors::Header;
use crate::session::sampled_verify::sample_proposal;
use crate::session_image::{cached_file_sha256, hex};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const R: usize = 256;
const GATES: usize = 3 * R;
const WIDTH: usize = 7;
const PADDED: usize = 201024;
const CAP: f32 = 30.0;
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dspark_readout.cubin"));

/// A block of proposals whose q rows stay on the device (task dspark-device-loop).
pub struct DeviceProposal {
    pub ids: Vec<u32>,
    /// [ids.len(), VOCAB] f32 post-softcap rows the ids were drawn from (valid until the next propose).
    pub q_rows: u64,
    /// The ids on the device (u32, ids.len()).
    pub ids_ptr: u64,
}

pub struct DraftProposal {
    pub ids: Vec<u32>,
    /// Contiguous [ids.len(), VOCAB] post-softcap temperature-one rows.
    pub logits: Vec<f32>,
}

struct TensorFile {
    file: File,
    header: Header,
    size: u64,
}

impl TensorFile {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        Ok(Self {
            file,
            size,
            header: Header::read(path)?,
        })
    }

    fn region(&self, name: &str, shape: &[usize]) -> Result<(u64, usize), String> {
        let t = self.header.get(name)?;
        let bytes = shape
            .iter()
            .try_fold(2usize, |n, &d| n.checked_mul(d))
            .ok_or("draft tensor length overflow")?;
        if t.dtype != "BF16"
            || t.shape.iter().copied().ne(shape.iter().map(|&v| v as u64))
            || t.bytes != bytes as u64
            || t.offset.checked_add(t.bytes).is_none_or(|n| n > self.size)
        {
            return Err(format!("invalid BF16 tensor {name}"));
        }
        Ok((t.offset, bytes))
    }

    fn upload(&self, name: &str, shape: &[usize]) -> Result<DeviceBuffer, String> {
        let (offset, bytes) = self.region(name, shape)?;
        let mut src = vec![0; bytes];
        self.file
            .read_exact_at(&mut src, offset)
            .map_err(|e| format!("{name}: {e}"))?;
        let buf = DeviceBuffer::alloc(bytes).map_err(|e| e.to_string())?;
        cuda::memcpy_htod(buf.ptr, &src).map_err(|e| e.to_string())?;
        Ok(buf)
    }
}

/// The readout fold matrix in e4m3 rows by default (task dspark-lowbit-draft); INKLING_DS_FOLD=bf16 keeps BF16
fn fold_fp8_env() -> bool { std::env::var("INKLING_DS_FOLD").ok().as_deref() != Some("bf16") }

/// task draft-step-floor, INKLING_DQ_FUSED_DRAW=1: the fused readout-and-draw launch in propose_device (same bits;
/// measured slower at 4k: 38-53 us per step against ~33 us for logits8 + partial2 + finish), kept off
fn fused_draw() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DQ_FUSED_DRAW").is_ok_and(|v| v == "1"))
}
const DRAW_BLOCKS: usize = VOCAB.div_ceil(4 * 256);
struct GpuDraw {
    // One aligned {f64 score, u32 ID} per CTA plus the final u32.
    workspace: DeviceBuffer,
    partial: Function,
    finish: Function,
}

impl GpuDraw {
    /// Enqueue one proposal draw; the id lands at device address `id` (no synchronization).
    fn enqueue(&self, stream: &Stream, q: u64, seed: u64, position: u64, id: u64) -> Result<(), String> {
        let vocab = VOCAB as u32;
        let blocks = DRAW_BLOCKS as u32;
        launch_pdl!(self.partial, Dim::new((blocks,1,1), 256, 0), stream; q, vocab, seed, position, self.workspace.ptr)
            .map_err(|e| e.to_string())?;
        launch_pdl!(self.finish, Dim::new((1,1,1), 256, 0), stream; self.workspace.ptr, blocks, id)
            .map_err(|e| e.to_string())
    }

    fn draw(&self, stream: &Stream, q: u64, seed: u64, position: u64) -> Result<u32, String> {
        let vocab = VOCAB as u32;
        let blocks = DRAW_BLOCKS as u32;
        let id = self.workspace.ptr + (DRAW_BLOCKS * 16) as u64;
        launch!(self.partial, Dim::new((blocks,1,1), 256, 0), stream; q, vocab, seed, position, self.workspace.ptr)
            .map_err(|e| e.to_string())?;
        launch!(self.finish, Dim::new((1,1,1), 256, 0), stream; self.workspace.ptr, blocks, id)
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        let mut bytes = [0; 4];
        cuda::memcpy_dtoh(&mut bytes, id).map_err(|e| e.to_string())?;
        let token = u32::from_ne_bytes(bytes);
        if token == u32::MAX {
            return Err("GPU draft sampler: empty support".into());
        }
        if token >= vocab {
            return Err(format!(
                "GPU draft sampler: invalid logit or result {token}"
            ));
        }
        Ok(token)
    }
}

pub struct DSparkReadout {
    rnn: DeviceBuffer,
    rnn_bias: DeviceBuffer,
    fold: DeviceBuffer,
    /// task dspark-lowbit-draft: Some(row scales) when `fold` holds e4m3 rows (INKLING_DS_FOLD=fp8)
    fold_scale: Option<DeviceBuffer>,
    logits8: Function,
    /// task draft-step-floor (INKLING_DQ_SMALL=1): ds_readout_logits8 + ds_sample_partial2 in one launch, same bits
    logits8_draw: Function,
    fold_bias: DeviceBuffer,
    embedding: File,
    embedding_start: u64,
    base: DeviceBuffer,
    ctx: DeviceBuffer,
    raw: DeviceBuffer,
    state: DeviceBuffer,
    latent: DeviceBuffer,
    previous: DeviceBuffer,
    q: DeviceBuffer,
    gpu_draw: Option<GpuDraw>,
    /// Task dspark-device-loop: Markov embedding table on the device and the block's ids
    /// ([0] = anchor, [1..=steps] = proposals), for the readout without host round trips.
    table: Option<DeviceBuffer>,
    ids: DeviceBuffer,
    step_ids: Function,
    mix: Function,
    step: Function,
    gate: Function,
    logits: Function,
    _module: Module,
    // The primary context outlives modules and allocations, including in the isolated test.
    primary: Context,
}

impl DSparkReadout {
    /// The folded artifact is prepared by inkling/dspark/fold_readout.py from this checkpoint.
    pub fn load(
        snapshot: &Path,
        folded: &Path,
        expected_fold_sha256: &str,
    ) -> Result<Self, String> {
        Self::load_inner(snapshot, folded, expected_fold_sha256, false, fold_fp8_env())
    }

    /// Experimental full-vocabulary CUDA Gumbel draw. Keeps seven post-softcap rows
    /// for one block transfer into the ordinary stochastic verifier.
    pub fn load_with_gpu_sampler(
        snapshot: &Path,
        folded: &Path,
        expected_fold_sha256: &str,
    ) -> Result<Self, String> {
        Self::load_inner(snapshot, folded, expected_fold_sha256, true, fold_fp8_env())
    }

    /// task dspark-lowbit-draft: GPU-sampler readout with the fold matrix in BF16 or e4m3 rows (statistics arms)
    pub fn load_with_gpu_sampler_fold(snapshot: &Path, folded: &Path, expected_fold_sha256: &str, fold_fp8: bool) -> Result<Self, String> {
        Self::load_inner(snapshot, folded, expected_fold_sha256, true, fold_fp8)
    }

    fn load_inner(
        snapshot: &Path,
        folded: &Path,
        expected_fold_sha256: &str,
        gpu_sampler: bool,
        fold_fp8: bool,
    ) -> Result<Self, String> {
        if hex(&cached_file_sha256(folded)?) != expected_fold_sha256 {
            return Err("draft folded readout digest differs".into());
        }
        let draft = TensorFile::open(&snapshot.join("mtp.safetensors"))?;
        let weights = TensorFile::open(folded)?;
        let (embedding_start, _) = draft.region("markov_head.markov_w1.weight", &[PADDED, R])?;
        let primary = Context::new(0).map_err(|e| e.to_string())?;
        let table = if gpu_sampler { Some(draft.upload("markov_head.markov_w1.weight", &[PADDED, R])?) } else { None };
        let module = Module::load(CUBIN).map_err(|e| e.to_string())?;
        let alloc = |n| DeviceBuffer::alloc(n).map_err(|e| e.to_string());
        let fold_bf16 = weights.upload("fold_weight", &[VOCAB, R])?;
        let fold_q = if fold_fp8 {
            // the engine's per-row e4m3 quantizer (as the FP8 unembedding)
            let em = Module::load(crate::engine::CUBIN).map_err(|e| e.to_string())?;
            let qf = em.function("f_quant_bf16_fp8_row").map_err(|e| e.to_string())?;
            let (w8, sc) = (alloc(VOCAB * R)?, alloc(VOCAB * 4)?);
            let st = Stream::new().map_err(|e| e.to_string())?;
            let (n_, k_) = (VOCAB as i32, R as i32);
            launch!(qf, Dim::new((VOCAB as u32, 1, 1), 256, 0), &st; fold_bf16.ptr, w8.ptr, sc.ptr, n_, k_).map_err(|e| e.to_string())?;
            st.synchronize().map_err(|e| e.to_string())?;
            (w8, Some(sc))
        } else { (fold_bf16, None) };
        let func = |n| module.function(n).map_err(|e| e.to_string());
        Ok(Self {
            rnn: draft.upload("markov_head.rnn_proj.weight", &[GATES, 2 * R + 2 * D])?,
            rnn_bias: draft.upload("markov_head.rnn_proj.bias", &[GATES])?,
            fold: fold_q.0,
            fold_scale: fold_q.1,
            logits8: func("ds_readout_logits8")?,
            logits8_draw: func("ds_readout_logits8_draw")?,
            fold_bias: weights.upload("fold_bias", &[VOCAB])?,
            embedding: draft.file,
            embedding_start,
            base: alloc(WIDTH * VOCAB * 2)?,
            ctx: alloc(WIDTH * GATES * 4)?,
            raw: alloc(GATES * 4)?,
            state: alloc(R * 2)?,
            latent: alloc(R * 2)?,
            previous: alloc(R * 2)?,
            q: alloc((if gpu_sampler { WIDTH } else { 1 }) * VOCAB * 4)?,
            gpu_draw: if gpu_sampler {
                Some(GpuDraw {
                    workspace: alloc(DRAW_BLOCKS * 16 + 4)?,
                    partial: func(if std::env::var("INKLING_DS_SAMPLE2").map_or(true, |v| v != "0") { "ds_sample_partial2" } else { "ds_sample_partial" })?,
                    finish: func("ds_sample_finish")?,
                })
            } else {
                None
            },
            table,
            ids: alloc(32)?,
            step_ids: func("ds_readout_step_ids")?,
            mix: func("ds_readout_context4")?,
            step: func("ds_readout_step")?,
            gate: func("ds_readout_gate")?,
            logits: func("ds_readout_logits")?,
            _module: module,
            primary,
        })
    }

    /// Read seven normalized draft query rows and sample up to seven actual proposals.
    /// Context positions are absolute; the pending anchor occupies the context cursor.
    pub fn propose(
        &mut self,
        engine: &crate::fwd::Engine,
        query: &crate::dspark_query::QueryRows<'_>,
        ctx: &crate::dspark_context::ContextView<'_>,
        seed: u64,
        steps: usize,
    ) -> Result<DraftProposal, String> {
        if query.stream().raw != ctx.stream().raw
            || query.cursor() != ctx.cursor()
            || engine.kv.n != ctx.cursor()
            || query.rows() < steps
        {
            return Err("draft readout query and committed context differ".into());
        }
        let first = ctx.cursor().checked_add(1).ok_or("draft cursor overflow")?;
        let (shared_head, _) = engine.dspark_readout_head();
        let fp8_head = engine.dspark_readout_head_fp8();
        let linear = engine
            .rt
            .module
            .function("f_linear")
            .map_err(|e| e.to_string())?;
        self.sample_rows(
            ReadoutInputs {
                stream: query.stream(),
                linear,
                shared_head,
                fp8_head,
                hidden: query.device_ptr(),
                frontier: ctx.f_rnn_ptr(),
            },
            query.anchor(),
            seed,
            first,
            steps,
        )
    }

    /// Task dspark-device-loop: the whole block's readout enqueued at once - every step reads the
    /// previous proposal id from the device, so nothing returns to the host until the ids (one
    /// 32-byte readback). The proposal rows stay on the device for the device verifier.
    pub fn propose_device(
        &mut self,
        engine: &crate::fwd::Engine,
        query: &crate::dspark_query::QueryRows<'_>,
        ctx: &crate::dspark_context::ContextView<'_>,
        seed: u64,
        steps: usize,
    ) -> Result<DeviceProposal, String> {
        if query.stream().raw != ctx.stream().raw || query.cursor() != ctx.cursor()
            || engine.kv.n != ctx.cursor() || query.rows() < steps {
            return Err("draft readout query and committed context differ".into());
        }
        let first_position = ctx.cursor().checked_add(1).ok_or("draft cursor overflow")?;
        let anchor = query.anchor();
        if !(1..=WIDTH).contains(&steps) || anchor as usize >= VOCAB
            || first_position.checked_add(steps as u64).is_none_or(|end| end > MODEL_CONTEXT_TOKENS) {
            return Err("invalid learned draft width, anchor, or position".into());
        }
        let (draw, table) = match (&self.gpu_draw, &self.table) {
            (Some(d), Some(t)) => (d, t.ptr),
            _ => return Err("propose_device needs load_with_gpu_sampler".into()),
        };
        self.primary.bind().map_err(|e| e.to_string())?;
        let (shared_head, _) = engine.dspark_readout_head();
        let fp8_head = engine.dspark_readout_head_fp8();
        let linear = engine.rt.module.function("f_linear").map_err(|e| e.to_string())?;
        let stream = query.stream();
        let grid = |rows: usize| Dim::new((rows.div_ceil(8) as u32, 1, 1), 256, 0);
        let run = || -> Result<(), String> {
            let (n, vocab, k, width, stride, mode) = (steps as i32, VOCAB as i32, D as i32, D as i64, VOCAB as i64, 0i32);
            let hidden = query.device_ptr();
            let frontier = ctx.f_rnn_ptr();
            unsafe { cuda::memcpy_htod_async(self.ids.ptr, anchor.to_le_bytes().as_ptr(), 4, stream) }
                .map_err(|e| e.to_string())?;
            if let Some((w8, sc, lin_fp8)) = fp8_head {
                launch_pdl!(lin_fp8, Dim::new((VOCAB.div_ceil(16) as u32, steps.div_ceil(8) as u32, 1), 256, 0), stream;
                        hidden, width, w8, sc, vocab, k, n, self.base.ptr, stride, mode)
                    .map_err(|e| e.to_string())?;
            } else {
                if shared_head == 0 {
                    return Err("DSpark readout: neither BF16 nor FP8 unembedding weight is resident".into());
                }
                launch!(linear, grid(VOCAB), stream; hidden, width, shared_head, vocab, k, n, self.base.ptr, stride, mode)
                    .map_err(|e| e.to_string())?;
            }
            launch_pdl!(self.mix, Dim::new((GATES as u32, 1, 1), 128, 0), stream; hidden, frontier, self.rnn.ptr, self.rnn_bias.ptr, self.ctx.ptr, n)
                .map_err(|e| e.to_string())?;
            let vocab_u = VOCAB as u32;
            for j in 0..steps {
                let first = i32::from(j == 0);
                let context = self.ctx.ptr + (j * GATES * 4) as u64;
                let base = self.base.ptr + (j * VOCAB * 2) as u64;
                let ji = j as i32;
                launch_pdl!(self.step_ids, grid(GATES), stream; self.state.ptr, table, self.ids.ptr, ji, self.rnn.ptr, context, self.raw.ptr, first, vocab_u)
                    .map_err(|e| e.to_string())?;
                launch_pdl!(self.gate, Dim::new((1,1,1), R as u32, 0), stream; self.raw.ptr, self.state.ptr, self.latent.ptr, first)
                    .map_err(|e| e.to_string())?;
                let q = self.q.ptr + (j * VOCAB * 4) as u64;
                let cap = CAP;
                if let (true, Some(sc)) = (fused_draw(), &self.fold_scale) {
                    let (sp, pos, ws, blocks) = (sc.ptr, first_position + j as u64, draw.workspace.ptr, DRAW_BLOCKS as u32);
                    launch_pdl!(self.logits8_draw, Dim::new((blocks, 1, 1), 256, 0), stream; base, self.fold.ptr, sp, self.fold_bias.ptr, self.latent.ptr, q, vocab, cap, seed, pos, ws)
                        .map_err(|e| e.to_string())?;
                    let out = self.ids.ptr + 4 * (j as u64 + 1);
                    launch_pdl!(draw.finish, Dim::new((1,1,1), 256, 0), stream; ws, blocks, out).map_err(|e| e.to_string())?;
                    continue;
                }
                (if let Some(sc) = &self.fold_scale { let sp = sc.ptr; launch_pdl!(self.logits8, grid(VOCAB), stream; base, self.fold.ptr, sp, self.fold_bias.ptr, self.latent.ptr, q, vocab, cap) } else { launch_pdl!(self.logits, grid(VOCAB), stream; base, self.fold.ptr, self.fold_bias.ptr, self.latent.ptr, q, vocab, cap) })
                    .map_err(|e| e.to_string())?;
                draw.enqueue(stream, q, seed, first_position + j as u64, self.ids.ptr + 4 * (j as u64 + 1))?;
            }
            Ok(())
        };
        let result = run();
        let mut bytes = [0u8; 32];
        let read = cuda::drain_borrowed(stream, "draft readout (device)")
            .and_then(|_| cuda::memcpy_dtoh(&mut bytes, self.ids.ptr).map_err(|e| e.to_string()));
        result?;
        read?;
        let ids: Vec<u32> = (1..=steps).map(|j| u32::from_le_bytes(bytes[4 * j..4 * j + 4].try_into().unwrap())).collect();
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= VOCAB) {
            return Err(if bad == u32::MAX { "GPU draft sampler: empty support".into() }
                       else { format!("GPU draft sampler: invalid logit or result {bad}") });
        }
        Ok(DeviceProposal { ids, q_rows: self.q.ptr, ids_ptr: self.ids.ptr + 4 })
    }

    pub fn gpu_buffer_bytes(&self) -> usize {
        [
            &self.rnn,
            &self.rnn_bias,
            &self.fold,
            &self.fold_bias,
            &self.base,
            &self.ctx,
            &self.raw,
            &self.state,
            &self.latent,
            &self.previous,
            &self.q,
        ]
        .iter()
        .map(|b| b.bytes)
        .sum::<usize>()
            + self.fold_scale.as_ref().map_or(0, |b| b.bytes)
            + self.gpu_draw.as_ref().map_or(0, |d| d.workspace.bytes)
    }

    // Only called with borrowed device views owned by this model in the same primary context.
    // Input [steps,D] and frontier [D] are BF16. Work is drained before their borrows end.
    fn sample_rows(
        &mut self,
        inputs: ReadoutInputs<'_>,
        anchor: u32,
        seed: u64,
        first_position: u64,
        steps: usize,
    ) -> Result<DraftProposal, String> {
        if !(1..=WIDTH).contains(&steps)
            || anchor as usize >= VOCAB
            || first_position
                .checked_add(steps as u64)
                .is_none_or(|end| end > MODEL_CONTEXT_TOKENS)
        {
            return Err("invalid learned draft width, anchor, or position".into());
        }
        self.primary.bind().map_err(|e| e.to_string())?;
        let stream = inputs.stream;
        let result = self.sample_inner(inputs, anchor, seed, first_position, steps);
        // Also drain partially enqueued setup if a later checkpoint read or launch failed.
        cuda::drain_borrowed(stream, "draft readout after proposal")?;
        result
    }

    fn sample_inner(
        &self,
        i: ReadoutInputs<'_>,
        anchor: u32,
        seed: u64,
        first_position: u64,
        steps: usize,
    ) -> Result<DraftProposal, String> {
        let grid = |rows: usize| Dim::new((rows.div_ceil(8) as u32, 1, 1), 256, 0);
        let stream = i.stream;
        let (n, vocab, k, width, stride) =
            (steps as i32, VOCAB as i32, D as i32, D as i64, VOCAB as i64);
        let mode = 0i32; // BF16 base logits, unlike target F32 logits.
        if let Some((w8, sc, lin_fp8)) = i.fp8_head {
            launch_pdl!(lin_fp8, Dim::new((VOCAB.div_ceil(16) as u32, steps.div_ceil(8) as u32, 1), 256, 0), stream;
                    i.hidden, width, w8, sc, vocab, k, n, self.base.ptr, stride, mode)
                .map_err(|e| e.to_string())?;
        } else {
            if i.shared_head == 0 {
                return Err("DSpark readout: neither BF16 nor FP8 unembedding weight is resident".into());
            }
            launch!(i.linear, grid(VOCAB), stream; i.hidden, width, i.shared_head, vocab, k, n, self.base.ptr, stride, mode)
                .map_err(|e| e.to_string())?;
        }
        launch_pdl!(self.mix, Dim::new((GATES as u32, 1, 1), 128, 0), stream; i.hidden, i.frontier, self.rnn.ptr, self.rnn_bias.ptr, self.ctx.ptr, n)
            .map_err(|e| e.to_string())?;
        let mut prev = anchor;
        let mut proposal = DraftProposal {
            ids: Vec::with_capacity(steps),
            logits: Vec::with_capacity(steps * VOCAB),
        };
        let mut payload = if self.gpu_draw.is_none() {
            vec![0; VOCAB * 4]
        } else {
            Vec::new()
        };
        let mut embedding = [0u8; R * 2];
        for j in 0..steps {
            let first = i32::from(j == 0);
            let context = self.ctx.ptr + (j * GATES * 4) as u64;
            let base = self.base.ptr + (j * VOCAB * 2) as u64;
            self.embedding
                .read_exact_at(
                    &mut embedding,
                    self.embedding_start + u64::from(prev) * (R as u64 * 2),
                )
                .map_err(|e| format!("Markov embedding row {prev}: {e}"))?;
            cuda::memcpy_htod(self.previous.ptr, &embedding).map_err(|e| e.to_string())?;
            launch!(self.step, grid(GATES), stream; self.state.ptr, self.previous.ptr, self.rnn.ptr, context, self.raw.ptr, first)
                .map_err(|e| e.to_string())?;
            launch_pdl!(self.gate, Dim::new((1,1,1), R as u32, 0), stream; self.raw.ptr, self.state.ptr, self.latent.ptr, first)
                .map_err(|e| e.to_string())?;
            let cap = CAP;
            let q = self.q.ptr
                + if self.gpu_draw.is_some() {
                    (j * VOCAB * 4) as u64
                } else {
                    0
                };
            (if let Some(sc) = &self.fold_scale { let sp = sc.ptr; launch_pdl!(self.logits8, grid(VOCAB), stream; base, self.fold.ptr, sp, self.fold_bias.ptr, self.latent.ptr, q, vocab, cap) } else { launch_pdl!(self.logits, grid(VOCAB), stream; base, self.fold.ptr, self.fold_bias.ptr, self.latent.ptr, q, vocab, cap) })
                .map_err(|e| e.to_string())?;
            let position = first_position + j as u64;
            prev = if let Some(draw) = &self.gpu_draw {
                draw.draw(stream, q, seed, position)?
            } else {
                stream.synchronize().map_err(|e| e.to_string())?;
                cuda::memcpy_dtoh(&mut payload, q).map_err(|e| e.to_string())?;
                let offset = proposal.logits.len();
                proposal.logits.extend(
                    payload
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
                );
                sample_proposal(&proposal.logits[offset..], seed, position)
                    .map_err(|e| e.to_string())?
            };
            proposal.ids.push(prev);
        }
        if self.gpu_draw.is_some() {
            proposal.logits.resize(steps * VOCAB, 0.0);
            // SAFETY: every f32 bit pattern is valid. The exclusive initialized slice
            // covers exactly these rows and the synchronous copy finishes before return.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    proposal.logits.as_mut_ptr().cast::<u8>(),
                    steps * VOCAB * 4,
                )
            };
            cuda::memcpy_dtoh(dst, self.q.ptr).map_err(|e| e.to_string())?;
        }
        Ok(proposal)
    }
}

#[derive(Clone, Copy)]
struct ReadoutInputs<'a> {
    stream: &'a Stream,
    linear: Function,
    shared_head: u64,
    fp8_head: Option<(u64, u64, Function)>,
    hidden: u64,
    frontier: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires the guarded 5090 and the readout fixture"]
    fn conditional_readout_from_installed_weights() {
        check().unwrap();
    }

    fn check() -> Result<(), String> {
        let env_path = |k| {
            env::var_os(k)
                .map(PathBuf::from)
                .ok_or_else(|| format!("missing {k}"))
        };
        let snapshot = env_path("INKLING_SNAPSHOT")?;
        let fixture = env_path("DSPARK_READOUT_FIXTURE")?;
        let output = env_path("DSPARK_READOUT_OUTPUT")?;
        fs::create_dir(&output).map_err(|e| e.to_string())?;
        let folded = env_path("DSPARK_READOUT_FOLDED")?;
        let hash = env::var("DSPARK_READOUT_FOLD_SHA256").map_err(|e| e.to_string())?;
        let mut readout = DSparkReadout::load(&snapshot, &folded, &hash)?;
        let mut gpu = DSparkReadout::load_with_gpu_sampler(&snapshot, &folded, &hash)?;
        let target = TensorFile::open(&snapshot.join("model-00001-of-00001.safetensors"))?;
        let lm_head = target.upload("model.llm.unembed.weight", &[PADDED, D])?;
        let load = |f, n| -> Result<DeviceBuffer, String> {
            let data = fs::read(fixture.join(f)).map_err(|e| e.to_string())?;
            if data.len() != n {
                return Err(format!("fixture {f} has the wrong shape"));
            }
            let buf = DeviceBuffer::alloc(n).map_err(|e| e.to_string())?;
            cuda::memcpy_htod(buf.ptr, &data).map_err(|e| e.to_string())?;
            Ok(buf)
        };
        let hidden = load("hidden.bf16", WIDTH * D * 2)?;
        let frontier = load("frontier.bf16", D * 2)?;
        let module = Module::load(crate::engine::CUBIN).map_err(|e| e.to_string())?;
        let linear = module.function("f_linear").map_err(|e| e.to_string())?;
        let stream = Stream::new().map_err(|e| e.to_string())?;
        let input = ReadoutInputs {
            stream: &stream,
            linear,
            shared_head: lm_head.ptr,
            fp8_head: None,
            hidden: hidden.ptr,
            frontier: frontier.ptr,
        };
        let anchor = 171;
        let q = readout.sample_rows(input, anchor, 17, 950001, WIDTH)?;
        let retry = readout.sample_rows(input, anchor, 17, 950001, WIDTH)?;
        if q.ids != retry.ids || q.logits != retry.logits {
            return Err("readout replay changed".into());
        }
        if gpu.gpu_buffer_bytes() - readout.gpu_buffer_bytes()
            != (WIDTH - 1) * VOCAB * 4 + DRAW_BLOCKS * 16 + 4
        {
            return Err("unexpected GPU sampler workspace size".into());
        }
        let check_pair = |a: &DraftProposal, b: &DraftProposal| -> Result<(), String> {
            if a.ids != b.ids
                || a.logits.len() != b.logits.len()
                || a.logits
                    .iter()
                    .zip(&b.logits)
                    .any(|(x, y)| x.to_bits() != y.to_bits())
            {
                return Err(format!(
                    "host/GPU proposal IDs or actual q differ: {:?}, {:?}",
                    a.ids, b.ids
                ));
            }
            Ok(())
        };
        let gpu_q = gpu.sample_rows(input, anchor, 17, 950001, WIDTH)?;
        check_pair(&q, &gpu_q)?;
        let mut host_ms = Vec::new();
        let mut gpu_ms = Vec::new();
        for round in 0..6 {
            // Both paths are warm; alternate order and condition on the same sample history.
            let seed = [17, 29, 43][round % 3];
            let pos = 950001 + round as u64;
            let timed = |arm: &mut DSparkReadout, times: &mut Vec<f64>| {
                let start = std::time::Instant::now();
                let q = arm.sample_rows(input, anchor, seed, pos, WIDTH);
                times.push(start.elapsed().as_secs_f64() * 1000.0);
                q
            };
            let (a, b) = if round % 2 == 0 {
                let a = timed(&mut readout, &mut host_ms)?;
                let b = timed(&mut gpu, &mut gpu_ms)?;
                (a, b)
            } else {
                let b = timed(&mut gpu, &mut gpu_ms)?;
                let a = timed(&mut readout, &mut host_ms)?;
                (a, b)
            };
            check_pair(&a, &b)?;
        }
        // Cover the last, partial CTA and sparse/invalid support directly. These
        // are actual kernels on host-defined rows, independent of the learned readout.
        let probe = |row: &[f32]| -> Result<Result<u32, String>, String> {
            let bytes = row.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>();
            cuda::memcpy_htod(gpu.q.ptr, &bytes).map_err(|e| e.to_string())?;
            Ok(gpu
                .gpu_draw
                .as_ref()
                .unwrap()
                .draw(&stream, gpu.q.ptr, 43, 950002))
        };
        let mut row = vec![f32::NEG_INFINITY; VOCAB];
        row[VOCAB - 1] = -30.0;
        if probe(&row)?? != VOCAB as u32 - 1 {
            return Err("GPU sampler lost last token".into());
        }
        row[VOCAB - 1] = f32::NEG_INFINITY;
        for (v, expected) in [
            (f32::NEG_INFINITY, "empty support"),
            (f32::NAN, "invalid logit"),
            (f32::INFINITY, "invalid logit"),
        ] {
            row[VOCAB - 2] = v;
            if !matches!(probe(&row)?, Err(e) if e.contains(expected)) {
                return Err(format!("invalid GPU draw did not report {expected}"));
            }
        }
        let alternate = readout.sample_rows(input, anchor + 1, 17, 950001, 1)?;
        check_pair(
            &alternate,
            &gpu.sample_rows(input, anchor + 1, 17, 950001, 1)?,
        )?;
        println!("GPU_DRAW real_rows_bitwise_equal={} single_row_equal=true masked_last_and_invalid=true host_ms={host_ms:?} gpu_ms={gpu_ms:?} extra_device_bytes={}",
                 WIDTH * 7 + 1, gpu.gpu_buffer_bytes() - readout.gpu_buffer_bytes());
        if alternate.logits == q.logits[..VOCAB] {
            return Err("previous token had no effect".into());
        }
        if readout
            .sample_rows(input, VOCAB as u32, 17, 950001, 1)
            .is_ok()
            || readout
                .sample_rows(input, 171, 17, MODEL_CONTEXT_TOKENS, 1)
                .is_ok()
        {
            return Err("invalid proposal accepted".into());
        }
        let mut out = std::io::BufWriter::new(
            File::create(output.join("logits.f32")).map_err(|e| e.to_string())?,
        );
        for &v in &q.logits {
            out.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        let ids: Vec<u8> = q.ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        fs::write(output.join("tokens.u32"), ids).map_err(|e| e.to_string())?;
        println!("LEARNED_READOUT rows={} vocab={} ids={:?} device_bytes={} replay=exact anchor_changes_q=true",
                 WIDTH, VOCAB, q.ids, readout.gpu_buffer_bytes());
        Ok(())
    }
}
