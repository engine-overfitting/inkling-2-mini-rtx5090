//! Task dflash2-engine: the DFlash 2 draft (incoai/Inkling-2-Mini-DFlash2, Apache-2.0) as an alternative to DSpark.
//! Recipe: results/2026-11-30-existing-drafters section 2b; per-op reference: experiments/existing_drafters/
//! dflash2_stats.py. Per round: one 5-layer pass over 8 rows [anchor, mask x 7] at positions p..p+7, attending a
//! 2,048-key window of committed context K/V (projected from the 4 target feature taps) and the block itself
//! (non-causal), a grouped 2-tap convolution around every sublayer, top 16 of the target unembedding per row, the
//! rank-256 selector and a sequential walk. q per drafted token = the 16-way row it was drawn from, written into dense
//! [7, VOCAB] logits rows (-inf elsewhere) for the shared exact verifier. Weights: FP8 (per-row scale, the engine's
//! quantizer) for the big matrices by default (INKLING_DFL_WFMT=bf16 keeps BF16); codebooks BF16.
use crate::cuda::{self, Context, DeviceBuffer, Dim, Event, Function, Module, Stream};
use crate::dspark_readout::DeviceProposal;
use crate::fwd::{DSparkFeatureRows, Engine, D, VOCAB};
use crate::safetensors::Header;
use crate::residency::Mapped;
use std::{fs::File, os::unix::fs::FileExt, path::Path};

pub const BLOCK: usize = 8;
const NH: usize = 32;
const HD: usize = 128;
const QS: usize = NH * HD;
const KVS: usize = 8 * HD;
const QKV: usize = QS + 2 * KVS;
const MLP: usize = 6912;
const GROUPS: usize = 144;
const PROJ: usize = 4 * GROUPS;
const LAYERS: usize = 5;
pub const WINDOW: usize = 2048;
const TOPK: usize = 16;
const R: usize = 256;
const CODEBOOK_ROWS: usize = 201024;
const MASK_ID: u32 = 200056;
const TILE: usize = 256;
const MAX_PARTS: usize = (WINDOW + BLOCK).div_ceil(64);
const SELECT_ROWS: usize = 1 + (BLOCK - 2) * TOPK + (BLOCK - 1) * TOPK;
const PARTS_BYTES: usize = BLOCK * NH * MAX_PARTS * (HD + 2) * 4;
const _: () = assert!(SELECT_ROWS * R * 2 <= PARTS_BYTES);
/// INKLING_DFL_ATTN=scalar: the per-(row, head) warp kernel instead of the shared-tile one
fn attn_scalar() -> bool { std::env::var("INKLING_DFL_ATTN").is_ok_and(|v| v == "scalar") }
/// task draft-step-floor, INKLING_DFL_ATTN=mma: df_attn_mma (BF16 tensor cores, same tiles and partials; other bits)
fn attn_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DFL_ATTN").is_ok_and(|v| v == "mma"))
}
const TK_CHUNKS: usize = 64;
/// task draft-step-floor, INKLING_DFL_SMALL (default on since the review of 2026-12-01; =0 restores the old kernels): the draft's small ops with the same bits, fewer stalls and launches:
/// df_conv_w (one element per thread), df_add_norm_w (loads before stores), df_conv_add_norm (the side-1 conv fused
/// into the following residual add + norm), df_topk_*_w (warp-level top-16 rounds), df_ctx_rope_store
/// (context K rope written straight into the ring), PDL launches in append.
fn small_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DFL_SMALL").map_or(true, |v| v != "0"))
}
/// task draft-step-floor, INKLING_DFL_LIN8=1: FP8 GEMVs with K 4096 / 6912 / 9216 through df_lin8_* (same bits as
/// f_linear_fp8_tc1, all weight chunks of a warp in flight before the PDL wait)
/// Measured slower at 4k (draft step +0.024 ms with INKLING_DFL_SMALL), kept off.
fn lin8_prefetch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DFL_LIN8").is_ok_and(|v| v == "1"))
}
const MAX_POSITION: u64 = 1_048_576;
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash2.cubin"));
/// sha256 of incoai/Inkling-2-Mini-DFlash2 model.safetensors (third-party, Apache-2.0; downloaded once with the user's
/// permission to .cache/artifacts/existing-drafters/dflash2/, never fetched by the engine). INKLING_DFL_SHA256 overrides.
pub const WEIGHTS_SHA256: &str = "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee";

/// Checks that the DFlash 2 weights file exists and has the expected sha256 (sha256sum, ~3 s for 990 MB cold; the
/// digest is cached by file identity, session_image::cached_file_sha256).
pub fn check_weights(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("DFlash 2 weights not found at {} (third-party file, not part of the model snapshot; \
            pass --dflash2 PATH to model.safetensors of incoai/Inkling-2-Mini-DFlash2)", path.display()));
    }
    let want = std::env::var("INKLING_DFL_SHA256").unwrap_or_else(|_| WEIGHTS_SHA256.to_string());
    // task engine-start-time: through the stamp-keyed digest cache (a full sha256 only for a new or changed file)
    let got = crate::session_image::hex(&crate::session_image::cached_file_sha256(path)?);
    if got != want {
        return Err(format!("DFlash 2 weights {}: sha256 {got}, expected {want}", path.display()));
    }
    Ok(())
}

fn check<T>(r: cuda::Result<T>) -> Result<T, String> { r.map_err(|e| e.to_string()) }
/// INKLING_DFL_PDL=0: plain launches (for kernel timing with nsys; PDL launches overlap prologues and blur durations)
fn pdl() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DFL_PDL").map_or(true, |v| v != "0"))
}
macro_rules! dl {
    ($f:expr, $d:expr, $s:expr; $($a:expr),* $(,)?) => {
        if pdl() { crate::launch_pdl!($f, $d, $s; $($a),*) } else { crate::launch!($f, $d, $s; $($a),*) }
    };
}

/// append's launches: PDL under INKLING_DFL_SMALL (default) (and PDL on), plain otherwise (as before)
macro_rules! lpdl {
    ($f:expr, $d:expr, $s:expr; $($a:expr),* $(,)?) => {
        if small_fast() && pdl() { crate::launch_pdl!($f, $d, $s; $($a),*) } else { crate::launch!($f, $d, $s; $($a),*) }
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WFmt { Bf16, Fp8 }
impl WFmt {
    pub fn from_env() -> Result<WFmt, String> {
        match std::env::var("INKLING_DFL_WFMT").ok().as_deref() {
            None | Some("") | Some("fp8") => Ok(WFmt::Fp8),
            Some("bf16") => Ok(WFmt::Bf16),
            Some(o) => Err(format!("INKLING_DFL_WFMT: bf16 | fp8, not {o}")),
        }
    }
}

enum Mat { Bf16(DeviceBuffer), Fp8 { w: DeviceBuffer, s: DeviceBuffer } }
impl Mat {
    fn bytes(&self) -> usize { match self { Mat::Bf16(b) => b.bytes, Mat::Fp8 { w, s } => w.bytes + s.bytes } }
    fn new(b: DeviceBuffer, n: usize, k: usize, fmt: WFmt, eng: &Engine) -> Result<Mat, String> {
        if fmt == WFmt::Bf16 { return Ok(Mat::Bf16(b)); }
        let w = check(DeviceBuffer::alloc(n * k))?;
        let s = check(DeviceBuffer::alloc(n * 4))?;
        let f = check(eng.rt.module.function("f_quant_bf16_fp8_row"))?;
        let st = check(Stream::new())?;
        let (n_, k_) = (n as i32, k as i32);
        check(crate::launch!(f, Dim::new((n as u32, 1, 1), 256, 0), &st; b.ptr, w.ptr, s.ptr, n_, k_))?;
        check(st.synchronize())?;
        Ok(Mat::Fp8 { w, s })
    }
    /// (weight, scale) pointers offset by `row0` output rows of width k
    fn rows(&self, row0: usize, k: usize) -> (u64, Option<u64>) {
        match self {
            Mat::Bf16(b) => (b.ptr + (row0 * k * 2) as u64, None),
            Mat::Fp8 { w, s } => (w.ptr + (row0 * k) as u64, Some(s.ptr + (row0 * 4) as u64)),
        }
    }
}

struct WeightFile { file: File, header: Header }
impl WeightFile {
    fn bf16_section(&self, name: &str, shape: &[usize]) -> Result<(u64, usize), String> {
        let t = self.header.get(name)?;
        let bytes = shape.iter().product::<usize>() * 2;
        if t.dtype != "BF16" || !t.shape.iter().copied().eq(shape.iter().map(|&x| x as u64)) || t.bytes != bytes as u64 {
            return Err(format!("unexpected DFlash 2 tensor {name}"));
        }
        Ok((t.offset, bytes))
    }

    fn load(&self, names: &[(&str, &[usize])]) -> Result<DeviceBuffer, String> {
        let mut sections = Vec::new();
        let mut bytes = 0;
        for &(name, shape) in names {
            let (offset, n) = self.bf16_section(name, shape)?;
            sections.push((offset, n));
            bytes += n;
        }
        let dst = check(DeviceBuffer::alloc(bytes))?;
        let mut buf = vec![0; bytes.min(8 << 20)];
        let mut off = 0;
        for (fo, n) in sections {
            for st in (0..n).step_by(buf.len()) {
                let len = (n - st).min(buf.len());
                self.file.read_exact_at(&mut buf[..len], fo + st as u64).map_err(|e| format!("DFlash 2 read: {e}"))?;
                check(cuda::memcpy_htod(dst.ptr + off as u64, &buf[..len]))?;
                off += len;
            }
        }
        Ok(dst)
    }
}

/// Immutable BF16 selector weights. Both allocations expose the same CUDA kernel pointer ABI.
enum Codebook {
    Device(DeviceBuffer),
    Host(Mapped),
}
impl Codebook {
    fn load(file: &WeightFile, name: &str, mapped: bool) -> Result<Self, String> {
        let shape = [CODEBOOK_ROWS, R];
        if mapped {
            let (offset, bytes) = file.bf16_section(name, &shape)?;
            Ok(Self::Host(Mapped::from_file(&file.file, offset, bytes)?))
        } else {
            Ok(Self::Device(file.load(&[(name, &shape)])?))
        }
    }

    fn ptr(&self) -> u64 {
        match self { Self::Device(b) => b.ptr, Self::Host(b) => b.device_ptr() }
    }

    fn device_bytes(&self) -> usize {
        match self { Self::Device(b) => b.bytes, Self::Host(_) => 0 }
    }

    fn host_bytes(&self) -> usize {
        match self { Self::Device(_) => 0, Self::Host(b) => b.len() }
    }
}

struct Layer {
    input: DeviceBuffer, post: DeviceBuffer, q_norm: DeviceBuffer, k_norm: DeviceBuffer,
    qkv: Mat, o: Mat, gate_up: Mat, down: Mat,
    aconv_base: DeviceBuffer, aconv: Mat, mconv_base: DeviceBuffer, mconv: Mat,
}

struct K {
    norm_rows: Function, add_norm: Function, conv: Function, qk_rope: Function, ctx_rope: Function,
    ring_store: Function, attn: Function, attn_tile: Function, merge: Function, silu: Function, topk_part: Function,
    topk_merge: Function, select: Function, gather_rows: Function, select_packed: Function,
    walk: Function, fill: Function, embed: Function,
    lin: Function, lin8: Function,
    /// task draft-step-floor: df_lin8_{16,27,36} (bit-identical to lin8, weights prefetched before the PDL wait)
    lin8p: [Function; 3],
    conv_w: Function, add_norm_w: Function, conv_add_norm: Function, topk_part_w: Function, topk_merge_w: Function, attn_mma: Function, ctx_rope_store: Function,
}

pub struct DFlash2Save { rings: Vec<DeviceBuffer>, origin: u64, cursor: u64 }

#[cfg(feature = "placement-bench")]
pub struct DFlash2HostSave { rings: Vec<Vec<u8>>, origin: u64, cursor: u64, digest: String }

pub struct DFlash2 {
    layers: Vec<Layer>, fc: Mat, hidden_norm: DeviceBuffer, final_norm: DeviceBuffer, wh: Mat,
    a: Codebook, b: Codebook, stage_codebook_rows: bool, mask_normed: DeviceBuffer,
    /// per layer [K plane cap x 1024 | V plane cap x 1024] BF16
    rings: Vec<DeviceBuffer>, origin: u64, cursor: u64, max_rows: usize,
    // context scratch
    cfeat: DeviceBuffer, ckv: DeviceBuffer,
    // block scratch
    anchor_emb: DeviceBuffer, residual: DeviceBuffer, hidden: DeviceBuffer, conv: DeviceBuffer, proj: DeviceBuffer,
    qkv: DeviceBuffer, attn: DeviceBuffer, delta: DeviceBuffer, pair: DeviceBuffer, mid: DeviceBuffer,
    parts: DeviceBuffer, logits: DeviceBuffer, pv: DeviceBuffer, pi: DeviceBuffer, unary: DeviceBuffer,
    cand: DeviceBuffer, hp: DeviceBuffer, scores: DeviceBuffer, q: DeviceBuffer, prev: DeviceBuffer,
    ids: DeviceBuffer, path: DeviceBuffer,
    k: K, _module: Module, stream: Stream, done: Event, ctx: Context,
    /// INKLING_DFL_PROF=1: device ms per phase (layers, unembedding, top-16, selector + walk) summed over rounds
    prof: Option<([Event; 7], [f64; 6], usize)>,
    #[cfg(feature = "placement-bench")]
    selector_digest: bool,
    pub fmt: WFmt,
    /// task draft-step-floor, INKLING_DFL_ATTN_CHECK=1 (with INKLING_DFL_ATTN=mma): every round, every layer, the
    /// attention output of df_attn_tile is computed beside df_attn_mma's and the relative l2 is accumulated
    attn_check: Option<(DeviceBuffer, DeviceBuffer, Vec<f64>, usize)>,
}

impl DFlash2 {
    /// Immutable selector payload that the requested storage mode places outside the device pool.
    pub fn mapped_selector_bytes_from_env() -> Result<usize, String> {
        // task joint-kv-default: mapped codebooks are the default (validated 3 seeds x 8 kinds, frees ~196 MiB
        // with row staging); INKLING_DFL_MAPPED_CODEBOOKS=0 keeps both tables in device memory.
        match std::env::var("INKLING_DFL_MAPPED_CODEBOOKS").as_deref() {
            Ok("0") => Ok(0),
            Err(std::env::VarError::NotPresent) | Ok("" | "1") => Ok(2 * CODEBOOK_ROWS * R * std::mem::size_of::<u16>()),
            _ => Err("INKLING_DFL_MAPPED_CODEBOOKS expects 0 or 1".into()),
        }
    }

    /// `max_rows`: the largest feature append (prefill chunk or committed verify rows).
    pub fn load(eng: &Engine, draft: &Path, max_rows: usize) -> Result<Self, String> {
        Self::load_fmt(eng, draft, max_rows, WFmt::from_env()?)
    }
    pub fn load_fmt(eng: &Engine, draft: &Path, max_rows: usize, fmt: WFmt) -> Result<Self, String> {
        check_weights(draft)?;
        crate::util::start_mark("dflash2: weights sha256 check");
        let ctx = check(Context::new(0))?;
        let mapped = Self::mapped_selector_bytes_from_env()? != 0;
        let file = WeightFile { file: File::open(draft).map_err(|e| format!("{}: {e}", draft.display()))?, header: Header::read(draft)? };
        let stage_codebook_rows = match std::env::var("INKLING_DFL_STAGE_CODEBOOK_ROWS").as_deref() {
            // default: stage rows whenever the codebooks are mapped; =0 reads the mapped rows directly
            Err(std::env::VarError::NotPresent) | Ok("") => mapped,
            Ok("0") => false,
            Ok("1") if mapped => true,
            Ok("1") => return Err("row staging requires INKLING_DFL_MAPPED_CODEBOOKS=1".into()),
            _ => return Err("INKLING_DFL_STAGE_CODEBOOK_ROWS expects 0 or 1".into()),
        };
        eprintln!("DFL_CODEBOOKS mapped={mapped} staged={stage_codebook_rows}");
        let module = check(Module::load(CUBIN))?;
        let f = |n: &str| check(module.function(n));
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            let n = |s: &str| format!("layers.{i}.{s}");
            let w = |s: &str, sh: &[usize]| file.load(&[(&n(s), sh)]);
            layers.push(Layer {
                input: w("input_layernorm.weight", &[D])?, post: w("post_attention_layernorm.weight", &[D])?,
                q_norm: w("self_attn.q_norm.weight", &[HD])?, k_norm: w("self_attn.k_norm.weight", &[HD])?,
                qkv: Mat::new(file.load(&[(&n("self_attn.q_proj.weight"), &[QS, D]), (&n("self_attn.k_proj.weight"), &[KVS, D]),
                                          (&n("self_attn.v_proj.weight"), &[KVS, D])])?, QKV, D, fmt, eng)?,
                o: Mat::new(w("self_attn.o_proj.weight", &[D, QS])?, D, QS, fmt, eng)?,
                gate_up: Mat::new(file.load(&[(&n("mlp.gate_proj.weight"), &[MLP, D]), (&n("mlp.up_proj.weight"), &[MLP, D])])?,
                                  2 * MLP, D, fmt, eng)?,
                down: Mat::new(w("mlp.down_proj.weight", &[D, MLP])?, D, MLP, fmt, eng)?,
                aconv_base: w("attention_conv.base_kernel", &[2, 2, D])?,
                aconv: Mat::new(w("attention_conv.kernel_projection.weight", &[PROJ, D])?, PROJ, D, WFmt::Bf16, eng)?,
                mconv_base: w("mlp_conv.base_kernel", &[2, 2, D])?,
                mconv: Mat::new(w("mlp_conv.kernel_projection.weight", &[PROJ, D])?, PROJ, D, WFmt::Bf16, eng)?,
            });
        }
        let alloc = |b: usize| check(DeviceBuffer::alloc(b));
        let k = K {
            norm_rows: f("df_norm_rows")?, add_norm: f("df_add_norm")?, conv: f("df_conv")?, qk_rope: f("df_qk_rope")?,
            ctx_rope: f("df_ctx_rope")?, ring_store: f("df_ring_store")?, attn: f("df_attn_parts")?, attn_tile: f("df_attn_tile")?, merge: f("df_attn_merge")?,
            silu: f("df_silu")?, topk_part: f("df_topk_part")?, topk_merge: f("df_topk_merge")?, select: f("df_select")?,
            gather_rows: f("df_gather_selector_rows")?, select_packed: f("df_select_packed")?,
            walk: f("df_walk")?, fill: f("df_fill")?, embed: f("df_embed")?,
            lin: check(eng.rt.module.function("f_linear_tc1"))?, lin8: check(eng.rt.module.function("f_linear_fp8_tc1"))?,
            lin8p: [f("df_lin8_16")?, f("df_lin8_27")?, f("df_lin8_36")?],
            conv_w: f("df_conv_w")?, add_norm_w: f("df_add_norm_w")?, conv_add_norm: f("df_conv_add_norm")?,
            topk_part_w: f("df_topk_part_w")?, topk_merge_w: f("df_topk_merge_w")?, attn_mma: f("df_attn_mma")?,
            ctx_rope_store: f("df_ctx_rope_store")?,
        };
        let stream = check(Stream::new())?;
        let s = Self {
            layers, fc: Mat::new(file.load(&[("fc.weight", &[D, 4 * D])])?, D, 4 * D, fmt, eng)?,
            hidden_norm: file.load(&[("hidden_norm.weight", &[D])])?, final_norm: file.load(&[("norm.weight", &[D])])?,
            wh: Mat::new(file.load(&[("candidate_selector.hidden_projection.weight", &[R, D])])?, R, D, WFmt::Bf16, eng)?,
            a: Codebook::load(&file, "candidate_selector.predecessor_codebook", mapped)?,
            b: Codebook::load(&file, "candidate_selector.successor_codebook", mapped)?,
            stage_codebook_rows,
            mask_normed: alloc(D * 2)?,
            rings: (0..LAYERS).map(|_| alloc(2 * WINDOW * KVS * 2)).collect::<Result<_, _>>()?,
            origin: 0, cursor: 0, max_rows,
            cfeat: alloc(max_rows * D * 2)?, ckv: alloc(max_rows * 2 * KVS * 2)?,
            anchor_emb: alloc(D * 2)?, residual: alloc(BLOCK * D * 2)?, hidden: alloc(BLOCK * D * 2)?, conv: alloc(BLOCK * D * 2)?,
            proj: alloc(BLOCK * PROJ * 2)?, qkv: alloc(BLOCK * QKV * 2)?, attn: alloc(BLOCK * QS * 2)?,
            delta: alloc(BLOCK * D * 2)?, pair: alloc(BLOCK * 2 * MLP * 2)?, mid: alloc(BLOCK * MLP * 2)?,
            parts: alloc(PARTS_BYTES)?, logits: alloc(7 * VOCAB * 2)?,
            pv: alloc(7 * TK_CHUNKS * TOPK * 4)?, pi: alloc(7 * TK_CHUNKS * TOPK * 4)?, unary: alloc(7 * TOPK * 4)?,
            cand: alloc(7 * TOPK * 4)?, hp: alloc(BLOCK * R * 2)?, scores: alloc(7 * TOPK * TOPK * 4)?,
            q: alloc(7 * VOCAB * 4)?, prev: alloc(7 * TOPK * 4)?, ids: alloc(BLOCK * 4)?, path: alloc(8 * 4)?,
            k, _module: module, stream, done: check(Event::new(false))?, ctx, fmt,
            #[cfg(feature = "placement-bench")]
            selector_digest: std::env::var("INKLING_DFL_SELECTOR_DIGEST").as_deref() == Ok("1"),
            prof: if std::env::var("INKLING_DFL_PROF").is_ok_and(|v| v == "1") {
                Some(([check(Event::new(true))?, check(Event::new(true))?, check(Event::new(true))?, check(Event::new(true))?, check(Event::new(true))?, check(Event::new(true))?, check(Event::new(true))?], [0.0; 6], 0))
            } else { None },
            attn_check: if std::env::var("INKLING_DFL_ATTN_CHECK").is_ok_and(|v| v == "1") {
                Some((alloc(BLOCK * NH * MAX_PARTS * (HD + 2) * 4)?, alloc(BLOCK * QS * 2)?, Vec::new(), 0))
            } else { None },
        };
        // q rows start at -inf; prev = -1 (nothing to clear)
        let (qp, n, ninf) = (s.q.ptr, (7 * VOCAB) as i64, f32::NEG_INFINITY);
        check(crate::launch!(s.k.fill, Dim::new((1024, 1, 1), 256, 0), &s.stream; qp, n, ninf))?;
        check(cuda::memcpy_htod(s.prev.ptr, &vec![0xffu8; 7 * TOPK * 4]))?;
        // the mask row: the target's embed_norm(embed(200056)) (no mask_embedding.pt in the drafter repo)
        let mask = eng.dspark_anchor_embedding(MASK_ID)?;
        check(cuda::memcpy_htod(s.anchor_emb.ptr, mask))?;
        let gamma = eng.dspark_embed_norm()?;
        let (src, dst, xs) = (s.anchor_emb.ptr, s.mask_normed.ptr, D as i64);
        check(crate::launch!(s.k.norm_rows, Dim::new((1, 1, 1), 256, 0), &s.stream; src, xs, gamma, dst, xs))?;
        check(s.stream.synchronize())?;
        crate::util::start_mark("dflash2: loaded");
        Ok(s)
    }

    pub fn selector_device_bytes(&self) -> usize { self.a.device_bytes() + self.b.device_bytes() }
    pub fn selector_host_bytes(&self) -> usize { self.a.host_bytes() + self.b.host_bytes() }

    /// Device-resident weights. Mapped selector payload is accounted separately.
    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(|l| [&l.input, &l.post, &l.q_norm, &l.k_norm, &l.aconv_base, &l.mconv_base].iter().map(|b| b.bytes).sum::<usize>()
            + [&l.qkv, &l.o, &l.gate_up, &l.down, &l.aconv, &l.mconv].iter().map(|m| m.bytes()).sum::<usize>()).sum::<usize>()
            + self.fc.bytes() + self.wh.bytes() + self.hidden_norm.bytes + self.final_norm.bytes + self.selector_device_bytes()
    }
    pub fn state_bytes(&self) -> usize {
        self.rings.iter().map(|b| b.bytes).sum::<usize>()
            + [&self.mask_normed, &self.anchor_emb, &self.cfeat, &self.ckv, &self.residual, &self.hidden, &self.conv, &self.proj, &self.qkv, &self.attn, &self.delta,
               &self.pair, &self.mid, &self.parts, &self.logits, &self.pv, &self.pi, &self.unary, &self.cand,
               &self.hp, &self.scores, &self.q, &self.prev, &self.ids, &self.path].iter().map(|b| b.bytes).sum::<usize>()
            + self.attn_check.as_ref().map_or(0, |(parts, merged, _, _)| parts.bytes + merged.bytes)
    }
    pub fn cursor(&self) -> u64 { self.cursor }
    pub fn stream(&self) -> &Stream { &self.stream }

    fn linear(&self, x: u64, xs: usize, m: &Mat, row0: usize, n: usize, kdim: usize, t: usize, out: u64, os: usize, mode: i32) -> Result<(), String> {
        let (w, s) = m.rows(row0, kdim);
        let g = Dim::new((n.div_ceil(16) as u32, t.div_ceil(8) as u32, 1), 256, 0);
        let (xs, n, kdim, t, os) = (xs as i64, n as i32, kdim as i32, t as i32, os as i64);
        match s {
            None => check(dl!(self.k.lin, g, &self.stream; x, xs, w, n, kdim, t, out, os, mode)),
            Some(s) => {
                let f = match (lin8_prefetch(), kdim) {
                    (true, 4096) => &self.k.lin8p[0], (true, 6912) => &self.k.lin8p[1], (true, 9216) => &self.k.lin8p[2],
                    _ => &self.k.lin8,
                };
                check(dl!(*f, g, &self.stream; x, xs, w, s, n, kdim, t, out, os, mode))
            }
        }
    }

    pub fn reset_empty(&mut self, position: u64) -> Result<(), String> {
        if position > MAX_POSITION { return Err("DFlash 2 reset beyond the model limit".into()); }
        check(self.ctx.bind())?;
        check(self.stream.synchronize())?;
        self.origin = position; self.cursor = position;
        Ok(())
    }
    pub fn save(&self) -> Result<DFlash2Save, String> {
        check(self.ctx.bind())?;
        let mut rings = Vec::new();
        for r in &self.rings {
            let b = check(DeviceBuffer::alloc(r.bytes))?;
            check(cuda::memcpy_dtod_async(b.ptr, r.ptr, r.bytes, &self.stream))?;
            rings.push(b);
        }
        check(self.stream.synchronize())?;
        Ok(DFlash2Save { rings, origin: self.origin, cursor: self.cursor })
    }
    pub fn restore(&mut self, s: &DFlash2Save) -> Result<(), String> {
        check(self.ctx.bind())?;
        for (r, b) in self.rings.iter().zip(&s.rings) { check(cuda::memcpy_dtod_async(r.ptr, b.ptr, r.bytes, &self.stream))?; }
        check(self.stream.synchronize())?;
        self.origin = s.origin; self.cursor = s.cursor;
        Ok(())
    }

    /// Benchmark-only backing for the five immutable restart rings outside the target arena.
    #[cfg(feature = "placement-bench")]
    pub fn bench_save_host(&self) -> Result<DFlash2HostSave, String> {
        check(self.ctx.bind())?;
        check(self.stream.synchronize())?;
        let mut rings = Vec::with_capacity(self.rings.len());
        for ring in &self.rings {
            let mut bytes = vec![0; ring.bytes];
            check(cuda::memcpy_dtoh(&mut bytes, ring.ptr))?;
            rings.push(bytes);
        }
        let digest = crate::session_image::hex(&crate::session_image::hash_parts(
            &rings.iter().map(Vec::as_slice).collect::<Vec<_>>())?);
        println!("DRAFT_HOST_SNAPSHOT stage=save origin={} cursor={} bytes={} digest={digest}",
                 self.origin, self.cursor, rings.iter().map(Vec::len).sum::<usize>());
        Ok(DFlash2HostSave { rings, origin: self.origin, cursor: self.cursor, digest })
    }

    #[cfg(feature = "placement-bench")]
    pub fn bench_restore_host(&mut self, saved: &DFlash2HostSave) -> Result<(), String> {
        check(self.ctx.bind())?;
        check(self.stream.synchronize())?;
        if saved.rings.len() != self.rings.len() { return Err("DFlash host checkpoint ring count changed".into()); }
        let mut readback = Vec::new();
        for (ring, bytes) in self.rings.iter().zip(&saved.rings) {
            if ring.bytes != bytes.len() { return Err("DFlash host checkpoint ring size changed".into()); }
            check(cuda::memcpy_htod(ring.ptr, bytes))?;
            readback.resize(bytes.len(), 0);
            check(cuda::memcpy_dtoh(&mut readback, ring.ptr))?;
            if readback != *bytes { return Err("DFlash host checkpoint readback differs".into()); }
        }
        self.origin = saved.origin;
        self.cursor = saved.cursor;
        println!("DRAFT_HOST_SNAPSHOT stage=restore origin={} cursor={} bytes={} digest={} readback=exact",
                 self.origin, self.cursor, saved.rings.iter().map(Vec::len).sum::<usize>(), saved.digest);
        Ok(())
    }

    /// Commit `rows` target feature rows (positions cursor .. cursor + rows): ctx = hidden_norm(fc(taps)), per layer
    /// K = RoPE(k_norm(k_proj ctx)), V = v_proj ctx into the 2,048-slot rings. Ordered after the producer's stream;
    /// the producer waits for this consumer before its next forward.
    pub fn append(&mut self, features: &DSparkFeatureRows<'_>, rows: usize) -> Result<(), String> {
        if features.start_position() != self.cursor || rows == 0 || rows > features.rows() || rows > self.max_rows {
            return Err(format!("DFlash 2 append: features at {} x {} rows, cursor {}, rows {rows}, max {}",
                features.start_position(), features.rows(), self.cursor, self.max_rows));
        }
        check(self.ctx.bind())?;
        let ev = check(Event::new(false))?;
        check(ev.record(features.stream()))?;
        check(self.stream.wait(&ev))?;
        let fp = features.storage.ptr;
        self.linear(fp, 4 * D, &self.fc, 0, D, 4 * D, rows, self.cfeat.ptr, D, 0)?;
        let (cf, xs, hn) = (self.cfeat.ptr, D as i64, self.hidden_norm.ptr);
        check(lpdl!(self.k.norm_rows, Dim::new((rows as u32, 1, 1), 256, 0), &self.stream; cf, xs, hn, cf, xs))?;
        for (i, l) in self.layers.iter().enumerate() {
            // k_proj and v_proj are rows 4096 .. 6143 of the fused qkv weight
            self.linear(self.cfeat.ptr, D, &l.qkv, QS, 2 * KVS, D, rows, self.ckv.ptr, 2 * KVS, 0)?;
            let (kv, kn, start) = (self.ckv.ptr, l.k_norm.ptr, self.cursor);
            let (rk, rv) = (self.rings[i].ptr, self.rings[i].ptr + (WINDOW * KVS * 2) as u64);
            let (rows_i, cap) = (rows as i32, WINDOW as i32);
            if small_fast() {
                check(lpdl!(self.k.ctx_rope_store, Dim::new((rows as u32, 8, 1), 128, 0), &self.stream; kv, rows_i, kn, rk, rv, start, cap))?;
                continue;
            }
            check(lpdl!(self.k.ctx_rope, Dim::new((rows as u32, 8, 1), 128, 0), &self.stream; kv, kn, start))?;
            check(lpdl!(self.k.ring_store, Dim::new((rows as u32, 1, 1), 256, 0), &self.stream; kv, rows_i, rk, rv, start, cap))?;
        }
        check(self.done.record(&self.stream))?;
        check(features.stream().wait(&self.done))?;
        self.cursor += rows as u64;
        Ok(())
    }

    /// One draft round at the frontier: anchor = the token at position `cursor` (sampled, not yet in the target KV).
    /// Returns `steps` drawn ids, the dense q rows they were drawn from and the device ids (as DSpark's readout).
    pub fn propose(&mut self, eng: &Engine, anchor: u32, seed: u64, steps: usize) -> Result<DeviceProposal, String> {
        if !(1..BLOCK).contains(&steps) || anchor as usize >= VOCAB || self.cursor != eng.kv.n
            || self.cursor + BLOCK as u64 > MAX_POSITION {
            return Err(format!("DFlash 2 propose: steps {steps}, anchor {anchor}, cursor {} vs target {}", self.cursor, eng.kv.n));
        }
        check(self.ctx.bind())?;
        let emb = eng.dspark_anchor_embedding(anchor)?;
        let gamma = eng.dspark_embed_norm()?;
        let st = &self.stream;
        #[cfg(feature = "placement-bench")]
        eng.mark_alias_draft(st,true)?;
        let k = &self.k;
        let g = |x: usize, y: usize, z: usize, b: u32| Dim::new((x as u32, y as u32, z as u32), b, 0);
        check(unsafe { cuda::memcpy_htod_async(self.anchor_emb.ptr, emb.as_ptr(), D * 2, st) })?;
        check(unsafe { cuda::memcpy_htod_async(self.ids.ptr, anchor.to_le_bytes().as_ptr(), 4, st) })?;
        let (ae, mn, res) = (self.anchor_emb.ptr, self.mask_normed.ptr, self.residual.ptr);
        if let Some((e, _, _)) = &self.prof { check(e[0].record(st))?; }
        check(dl!(k.embed, g(BLOCK, 1, 1, 256), st; ae, gamma, mn, res))?;
        let count = (self.cursor - self.origin).min((WINDOW - 1) as u64) as usize;
        let slot0 = ((self.cursor - count as u64) % WINDOW as u64) as i32;
        let scalar = attn_scalar();
        let nparts = if scalar { (count + BLOCK).div_ceil(TILE) } else { (count + BLOCK).div_ceil(64) };
        let (h, cv, pj, qkv, at, dl, pr, md, pa) = (self.hidden.ptr, self.conv.ptr, self.proj.ptr, self.qkv.ptr, self.attn.ptr,
            self.delta.ptr, self.pair.ptr, self.mid.ptr, self.parts.ptr);
        let null = 0u64;
        if small_fast() {
            let rows8 = 8u32;
            for (i, l) in self.layers.iter().enumerate() {
                if i == 0 {
                    let w = l.input.ptr;
                    check(dl!(k.add_norm_w, g(BLOCK, 1, 1, 256), st; res, null, w, h))?;
                }
                self.linear(h, D, &l.aconv, 0, PROJ, D, BLOCK, pj, PROJ, 0)?;
                let (b0, side0) = (l.aconv_base.ptr, 0i32);
                check(dl!(k.conv_w, Dim::new((rows8, 9, 1), 256, 0), st; h, pj, b0, side0, cv))?;
                self.linear(cv, D, &l.qkv, 0, QKV, D, BLOCK, qkv, QKV, 0)?;
                let (qn, kn, pos0) = (l.q_norm.ptr, l.k_norm.ptr, self.cursor);
                check(dl!(k.qk_rope, g(BLOCK, NH + 8, 1, 128), st; qkv, qn, kn, pos0))?;
                let (rk, rv) = (self.rings[i].ptr, self.rings[i].ptr + (WINDOW * KVS * 2) as u64);
                let (cnt, cap) = (count as i32, WINDOW as i32);
                if attn_mma() {
                    check(dl!(k.attn_mma, g(8, nparts, 1, 128), st; qkv, rk, rv, slot0, cnt, cap, pa))?;
                } else {
                    check(dl!(k.attn_tile, g(8, nparts, 1, 256), st; qkv, rk, rv, slot0, cnt, cap, pa))?;
                }
                let np = nparts as i32;
                check(dl!(k.merge, g(BLOCK, NH, 1, 128), st; pa, np, at))?;
                if let Some((p2, a2, _, _)) = &self.attn_check {
                    let (p2, a2) = (p2.ptr, a2.ptr);
                    check(dl!(k.attn_tile, g(8, nparts, 1, 256), st; qkv, rk, rv, slot0, cnt, cap, p2))?;
                    check(dl!(k.merge, g(BLOCK, NH, 1, 128), st; p2, np, a2))?;
                    check(st.synchronize())?;
                    let mut x = vec![0u8; BLOCK * QS * 2]; let mut y = vec![0u8; BLOCK * QS * 2];
                    check(cuda::memcpy_dtoh(&mut x, at))?; check(cuda::memcpy_dtoh(&mut y, a2))?;
                    let f = |b: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16) as f64;
                    let (mut num, mut den) = (0f64, 0f64);
                    for i in 0..BLOCK * QS { let d = f(&x, i) - f(&y, i); num += d * d; den += f(&y, i) * f(&y, i); }
                    let rel = (num / den.max(1e-30)).sqrt();
                    if let Some((_, _, v, _)) = &mut self.attn_check { v.push(rel); }
                }
                self.linear(at, QS, &l.o, 0, D, QS, BLOCK, dl, D, 0)?;
                let w = l.post.ptr;
                check(dl!(k.conv_add_norm, g(BLOCK, 1, 1, 256), st; dl, pj, b0, res, w, h))?;
                self.linear(h, D, &l.mconv, 0, PROJ, D, BLOCK, pj, PROJ, 0)?;
                let mb = l.mconv_base.ptr;
                check(dl!(k.conv_w, Dim::new((rows8, 9, 1), 256, 0), st; h, pj, mb, side0, cv))?;
                self.linear(cv, D, &l.gate_up, 0, 2 * MLP, D, BLOCK, pr, 2 * MLP, 0)?;
                check(dl!(k.silu, g(MLP.div_ceil(256), BLOCK, 1, 256), st; pr, md))?;
                self.linear(md, MLP, &l.down, 0, D, MLP, BLOCK, dl, D, 0)?;
                let w = if i + 1 < LAYERS { self.layers[i + 1].input.ptr } else { self.final_norm.ptr };
                check(dl!(k.conv_add_norm, g(BLOCK, 1, 1, 256), st; dl, pj, mb, res, w, h))?;
            }
        } else {
            for (i, l) in self.layers.iter().enumerate() {
                // pre-norm: layer 0's residual is the block input; later layers add the previous layer's (convolved) MLP out
                let add = if i == 0 { null } else { cv };
                let w = l.input.ptr;
                check(dl!(k.add_norm, g(BLOCK, 1, 1, 256), st; res, add, w, h))?;
                self.linear(h, D, &l.aconv, 0, PROJ, D, BLOCK, pj, PROJ, 0)?;
                let (b0, side0) = (l.aconv_base.ptr, 0i32);
                check(dl!(k.conv, g(BLOCK, 1, 1, 256), st; h, pj, b0, side0, cv))?;
                self.linear(cv, D, &l.qkv, 0, QKV, D, BLOCK, qkv, QKV, 0)?;
                let (qn, kn, pos0) = (l.q_norm.ptr, l.k_norm.ptr, self.cursor);
                check(dl!(k.qk_rope, g(BLOCK, NH + 8, 1, 128), st; qkv, qn, kn, pos0))?;
                let (rk, rv) = (self.rings[i].ptr, self.rings[i].ptr + (WINDOW * KVS * 2) as u64);
                let (cnt, cap) = (count as i32, WINDOW as i32);
                if scalar {
                    check(dl!(k.attn, g(BLOCK, NH, nparts, 128), st; qkv, rk, rv, slot0, cnt, cap, pa))?;
                } else {
                    check(dl!(k.attn_tile, g(8, nparts, 1, 256), st; qkv, rk, rv, slot0, cnt, cap, pa))?;
                }
                let np = nparts as i32;
                check(dl!(k.merge, g(BLOCK, NH, 1, 128), st; pa, np, at))?;
                self.linear(at, QS, &l.o, 0, D, QS, BLOCK, dl, D, 0)?;
                let side1 = 1i32;
                check(dl!(k.conv, g(BLOCK, 1, 1, 256), st; dl, pj, b0, side1, cv))?;
                let w = l.post.ptr;
                check(dl!(k.add_norm, g(BLOCK, 1, 1, 256), st; res, cv, w, h))?;
                self.linear(h, D, &l.mconv, 0, PROJ, D, BLOCK, pj, PROJ, 0)?;
                let mb = l.mconv_base.ptr;
                check(dl!(k.conv, g(BLOCK, 1, 1, 256), st; h, pj, mb, side0, cv))?;
                self.linear(cv, D, &l.gate_up, 0, 2 * MLP, D, BLOCK, pr, 2 * MLP, 0)?;
                check(dl!(k.silu, g(MLP.div_ceil(256), BLOCK, 1, 256), st; pr, md))?;
                self.linear(md, MLP, &l.down, 0, D, MLP, BLOCK, dl, D, 0)?;
                check(dl!(k.conv, g(BLOCK, 1, 1, 256), st; dl, pj, mb, side1, cv))?;
            }
        let w = self.final_norm.ptr;
        check(dl!(k.add_norm, g(BLOCK, 1, 1, 256), st; res, cv, w, h))?;
        }
        if let Some((e, _, _)) = &self.prof { check(e[1].record(st))?; }
        // candidates: rows 1..7 through the target unembedding (BF16 logits), top 16 over the valid vocabulary
        let h1 = h + (D * 2) as u64;
        let (lg, vocab_i, vocab_l, d_i, d_l, rows7) = (self.logits.ptr, VOCAB as i32, VOCAB as i64, D as i32, D as i64, 7i32);
        let mode = 0i32;
        let gv = Dim::new((VOCAB.div_ceil(16) as u32, 1, 1), 256, 0);
        if let Some((w8, sc, lin8)) = eng.dspark_readout_head_fp8() {
            check(dl!(lin8, gv, st; h1, d_l, w8, sc, vocab_i, d_i, rows7, lg, vocab_l, mode))?;
        } else {
            let (head, _) = eng.dspark_readout_head();
            if head == 0 { return Err("DFlash 2: no resident unembedding".into()); }
            check(dl!(k.lin, gv, st; h1, d_l, head, vocab_i, d_i, rows7, lg, vocab_l, mode))?;
        }
        if let Some((e, _, _)) = &self.prof { check(e[2].record(st))?; }
        let (pv, pi, un, cd) = (self.pv.ptr, self.pi.ptr, self.unary.ptr, self.cand.ptr);
        if small_fast() {
            check(dl!(k.topk_part_w, g(7, TK_CHUNKS, 1, 256), st; lg, vocab_l, vocab_i, pv, pi))?;
            check(dl!(k.topk_merge_w, g(7, 1, 1, 256), st; pv, pi, un, cd))?;
        } else {
            check(dl!(k.topk_part, g(7, TK_CHUNKS, 1, 256), st; lg, vocab_l, vocab_i, pv, pi))?;
            check(dl!(k.topk_merge, g(7, 1, 1, 32), st; pv, pi, un, cd))?;
        }
        if let Some((e, _, _)) = &self.prof { check(e[3].record(st))?; }
        // selector
        let hp = self.hp.ptr;
        self.linear(h1, D, &self.wh, 0, R, D, 7, hp, R, 0)?;
        let (a, b, ids, sc, rl) = (self.a.ptr(), self.b.ptr(), self.ids.ptr, self.scores.ptr, R as i64);
        if let Some((e, _, _)) = &self.prof { check(e[4].record(st))?; }
        if self.stage_codebook_rows {
            // Attention has finished with its partials on this stream. Reuse them for the selected BF16 rows.
            let packed = self.parts.ptr;
            check(dl!(k.gather_rows, g(SELECT_ROWS.div_ceil(4), 1, 1, 128), st; a, b, cd, ids, packed))?;
            check(dl!(k.select_packed, g(7, TOPK, 1, 512), st; hp, rl, packed, un, sc))?;
        } else {
            check(dl!(k.select, g(7, TOPK, 1, 512), st; hp, rl, a, b, cd, un, ids, sc))?;
        }
        if let Some((e, _, _)) = &self.prof { check(e[5].record(st))?; }
        let (q, prev, pos0, steps_i, path) = (self.q.ptr, self.prev.ptr, self.cursor + 1, steps as i32, self.path.ptr);
        check(dl!(k.walk, g(1, 1, 1, 32), st; sc, cd, q, vocab_l, prev, ids, seed, pos0, steps_i, path))?;
        if let Some((e, _, _)) = &self.prof { check(e[6].record(st))?; }
        let mut bytes = [0u8; 32];
        #[cfg(feature = "placement-bench")]
        eng.mark_alias_draft(st,false)?;
        check(st.synchronize())?;
        if let Some((e, acc, n)) = &mut self.prof {
            for i in 0..6 { acc[i] += check(Event::elapsed_ms(&e[i], &e[i + 1]))? as f64; }
            *n += 1;
        }
        check(cuda::memcpy_dtoh(&mut bytes, self.ids.ptr))?;
        let ids: Vec<u32> = (1..=steps).map(|j| u32::from_le_bytes(bytes[4 * j..4 * j + 4].try_into().unwrap())).collect();
        if ids.iter().any(|&t| t as usize >= VOCAB) { return Err(format!("DFlash 2: invalid draft ids {ids:?}")); }
        #[cfg(feature = "placement-bench")]
        if self.selector_digest {
            let digest = |b: &DeviceBuffer| -> Result<String, String> {
                let mut data = vec![0u8; b.bytes];
                check(cuda::memcpy_dtoh(&mut data, b.ptr))?;
                Ok(crate::session_image::hex(&crate::session_image::hash_parts(&[&data])?))
            };
            println!("DFL_SELECTOR_DIGEST cursor={} anchor={anchor} steps={steps} seed={seed} ids={ids:?} logits={} candidates={} unary={} scores={} q={}",
                self.cursor, digest(&self.logits)?, digest(&self.cand)?, digest(&self.unary)?, digest(&self.scores)?, digest(&self.q)?);
        }
        Ok(DeviceProposal { ids, q_rows: self.q.ptr, ids_ptr: self.ids.ptr + 4 })
    }

    /// Distribution check of the selector walk: re-walk the last round's lattice `trials` times with seeds
    /// seed0 .. seed0 + trials - 1 (q rows are rewritten each time) and return the chosen candidate indices [trials][7].
    pub fn walk_test(&mut self, seed0: u64, trials: usize) -> Result<Vec<[i32; 7]>, String> {
        check(self.ctx.bind())?;
        let st = &self.stream;
        let (sc, cd, q, prev, ids, path, vocab_l, pos0, steps) =
            (self.scores.ptr, self.cand.ptr, self.q.ptr, self.prev.ptr, self.ids.ptr, self.path.ptr, VOCAB as i64, self.cursor + 1, 7i32);
        let mut out = Vec::with_capacity(trials);
        for t in 0..trials {
            let seed = seed0 + t as u64;
            check(crate::launch!(self.k.walk, Dim::new((1, 1, 1), 32, 0), st; sc, cd, q, vocab_l, prev, ids, seed, pos0, steps, path))?;
            check(st.synchronize())?;
            let mut b = [0u8; 28];
            check(cuda::memcpy_dtoh(&mut b, self.path.ptr))?;
            out.push(std::array::from_fn(|i| i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())));
        }
        Ok(out)
    }

    /// Diagnostics for the per-op check: final hidden rows [8, D] bf16, candidates [7,16], unary [7,16], scores [7,16,16].
    pub fn read_debug(&self) -> Result<(Vec<u8>, Vec<i32>, Vec<f32>, Vec<f32>), String> {
        check(self.ctx.bind())?;
        check(self.stream.synchronize())?;
        let mut h = vec![0u8; BLOCK * D * 2];
        check(cuda::memcpy_dtoh(&mut h, self.hidden.ptr))?;
        let rd = |p: u64, n: usize| -> Result<Vec<u8>, String> { let mut v = vec![0u8; n * 4]; check(cuda::memcpy_dtoh(&mut v, p))?; Ok(v) };
        let c = rd(self.cand.ptr, 7 * TOPK)?.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        let u = rd(self.unary.ptr, 7 * TOPK)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let s = rd(self.scores.ptr, 7 * TOPK * TOPK)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Ok((h, c, u, s))
    }
}

impl Drop for DFlash2 {
    fn drop(&mut self) {
        if let Some((_, acc, n)) = &self.prof {
            if *n > 0 {
                let m = |i: usize| acc[i] / *n as f64;
                println!("DFL_PROF rounds={n} layers_ms={:.3} unembed_ms={:.3} topk_ms={:.3} select_walk_ms={:.3} df_select_ms={:.6}", m(0), m(1), m(2), m(3)+m(4)+m(5), m(4));
            }
        }
        if let Some((_, _, v, _)) = &self.attn_check {
            if !v.is_empty() {
                let mut w = v.clone(); w.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("DFL_ATTN_CHECK n={} rel_l2_mean={:.3e} median={:.3e} max={:.3e}", w.len(), w.iter().sum::<f64>() / w.len() as f64, w[w.len() / 2], w[w.len() - 1]);
            }
        }
        if self.ctx.bind().is_ok() { let _ = self.stream.synchronize(); }
    }
}
