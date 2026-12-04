//! Opt-in three-layer learned Inkling2 draft. A query reads committed bounded context
//! and an anchor. Its temporary, bidirectional block K/V never enters a committed ring.
//! Reimplements the query block of vLLM's Inkling2DSparkModel (see the provenance note in dspark_context.rs).
use crate::cuda::{self, Context, DeviceBuffer, Dim, Event, Function, Module, Stream};
use crate::dspark_context::ContextView;
use crate::fwd::{Engine, D, VOCAB};
use crate::safetensors::Header;
use std::{fs::File, os::unix::fs::FileExt, path::PathBuf};

const BLOCK: usize = 8;
const HQ: usize = 24;
const D_HEAD: usize = 128;
const Q: usize = HQ * D_HEAD;
const KV: usize = 8 * D_HEAD;
const QKV: usize = Q + 2 * KV;
const MLP: usize = 9216;
const GLOBAL_WINDOW: usize = 16384;
/// task draft-context-window: the global draft window is a load-time choice (default GLOBAL_WINDOW; INKLING_DQ_WINDOW or
/// load_with_window). Above GLOBAL_WINDOW only the tensor-core attention (dq_attn_tc + dq_attn_merge2) is allowed:
/// the older merge kernel has a fixed 65-partial table.
fn window_from_env() -> Result<usize, String> {
    std::env::var("INKLING_DQ_WINDOW").map_or(Ok(GLOBAL_WINDOW), |v| v.parse().map_err(|_| format!("INKLING_DQ_WINDOW: {v}")))
}
/// task draft-context-window (opus-window): the draft's global layer attends the whole context while the context fits
/// in the window; once the context is longer than the window it attends only the last `far_window` keys
/// (INKLING_DQ_FAR_WINDOW, default GLOBAL_WINDOW; set it to the window for a plain sliding window). Measured: covering
/// the whole 32k context gives +0.29 tokens per round (texts quote the document start, 32.8k back), while at 240k a
/// 64k or whole-context window gains +0.06 and its extra draft time (+0.37 / +1.5 ms per round) costs more than that.
fn far_window_from_env() -> Result<usize, String> {
    std::env::var("INKLING_DQ_FAR_WINDOW").map_or(Ok(GLOBAL_WINDOW), |v| v.parse().map_err(|_| format!("INKLING_DQ_FAR_WINDOW: {v}")))
}
/// Keys of the global layer actually attended: all `count` while the context (`end`) fits in the window, else the
/// last min(count, far_window).
fn attended(end: u64, count: u64, window: usize, far_window: usize) -> u64 {
    if end <= window as u64 { count } else { count.min(far_window as u64) }
}
const TILE: usize = 256;
/// task dspark-draft-cost: keys per partial of the tensor-core attention (dq_attn_tc)
const TILE3: usize = 64;
/// INKLING_DQ_ATTN_TC=0 restores dq_attn_parts2 + dq_attn_merge
fn attn_tc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DQ_ATTN_TC").map_or(true, |v| v != "0"))
}
const MAX_POSITION: u64 = 1048576;
/// task draft-step-floor, INKLING_DQ_SMALL (default on since the review of 2026-12-01; =0 restores dq_norm): dq_norm_w (loads before stores; same bits as dq_norm).
/// INKLING_DQ_LIN8=1: dq_lin8_36 for down_proj (same bits as f_linear_fp8_tc1, all weight chunks in flight before the PDL
/// wait); measured slower (26-27 us against 16-20 us per call at 4k), kept off.
fn lin8_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DQ_LIN8").is_ok_and(|v| v == "1"))
}
fn small_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DQ_SMALL").map_or(true, |v| v != "0"))
}
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dspark_query.cubin"));

fn check<T>(r: cuda::Result<T>) -> Result<T, String> { r.map_err(|e| e.to_string()) }

struct WeightFile { file: File, header: Header }
impl WeightFile {
    /// Contiguous output rows let Q/K/V and gate/up share one tensor-core GEMM each.
    fn load(&self, names: &[(&str, &[usize])]) -> Result<DeviceBuffer, String> {
        let mut sections = Vec::with_capacity(names.len());
        let mut bytes = 0;
        for &(name, shape) in names {
            let t = self.header.get(name)?;
            let n = shape.iter().product::<usize>() * 2;
            if t.dtype != "BF16" || !t.shape.iter().copied().eq(shape.iter().map(|&x| x as u64))
                || t.bytes != n as u64 {
                return Err(format!("unexpected DSpark BF16 tensor {name}"));
            }
            sections.push((t.offset, n));
            bytes += n;
        }
        let dst = check(DeviceBuffer::alloc(bytes))?;
        let mut buf = vec![0; bytes.min(4 << 20)];
        let mut offset = 0;
        for (file_offset, n) in sections {
            for start in (0..n).step_by(buf.len()) {
                let len = (n - start).min(buf.len());
                self.file.read_exact_at(&mut buf[..len], file_offset + start as u64)
                    .map_err(|e| format!("draft weight read at {file_offset}+{start}: {e}"))?;
                check(cuda::memcpy_htod(dst.ptr + offset as u64, &buf[..len]))?;
                offset += len;
            }
        }
        Ok(dst)
    }
}

/// Task dspark-lowbit-draft: storage format of the draft query's matrices. The verifier keeps the output exact for any
/// draft distribution q, so a lower precision can only change the acceptance rate.
///   fp8 (default since results/2026-11-30-dspark-lowbit-draft) | bf16 | fp8: e4m3 with one f32 scale per output row (the engine's f_quant_bf16_fp8_row and
///   f_linear_fp8_tc1, as the FP8 unembedding) | nv4: NVFP4 (four-over-six, the engine's nv4_quant_row) dequantized
///   back into BF16 storage, a statistics-only arm (same bytes as BF16).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WFmt { Bf16, Fp8, Nv4Fake }
impl WFmt {
    pub fn from_env() -> Result<WFmt, String> {
        match std::env::var("INKLING_DQ_WFMT").ok().as_deref() {
            Some("bf16") => Ok(WFmt::Bf16),
            None | Some("") | Some("fp8") => Ok(WFmt::Fp8),
            Some("nv4") => Ok(WFmt::Nv4Fake),
            Some(o) => Err(format!("INKLING_DQ_WFMT: bf16 | fp8 | nv4, not {o}")),
        }
    }
}
enum Mat { Bf16(DeviceBuffer), Fp8 { w: DeviceBuffer, s: DeviceBuffer } }
impl Mat {
    fn bytes(&self) -> usize { match self { Mat::Bf16(b) => b.bytes, Mat::Fp8 { w, s } => w.bytes + s.bytes } }
    /// [n, k] BF16 rows in `b` -> the format
    fn from_bf16(b: DeviceBuffer, n: usize, k: usize, fmt: WFmt, eng: &Engine) -> Result<Mat, String> {
        match fmt {
            WFmt::Bf16 => Ok(Mat::Bf16(b)),
            WFmt::Fp8 => {
                let w = check(DeviceBuffer::alloc(n * k))?;
                let s = check(DeviceBuffer::alloc(n * 4))?;
                let f = check(eng.rt.module.function("f_quant_bf16_fp8_row"))?;
                let st = check(Stream::new())?;
                let (n_, k_) = (n as i32, k as i32);
                check(crate::launch!(f, Dim::new((n as u32, 1, 1), 256, 0), &st; b.ptr, w.ptr, s.ptr, n_, k_))?;
                check(st.synchronize())?;
                Ok(Mat::Fp8 { w, s })
            }
            WFmt::Nv4Fake => {
                let mut raw = vec![0u8; n * k * 2];
                check(cuda::memcpy_dtoh(&mut raw, b.ptr))?;
                let x: Vec<f32> = raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
                let rows_per = n.div_ceil(16);
                std::thread::scope(|sc| {
                    for (xc, rc) in x.chunks(rows_per * k).zip(raw.chunks_mut(rows_per * k * 2)) {
                        sc.spawn(move || {
                            let (mut codes, mut scales, mut deq) = (vec![0u8; k / 2], vec![0u8; k / 16], vec![0f32; k]);
                            for r in 0..xc.len() / k {
                                crate::engine::nv4_quant_row(&xc[r * k..(r + 1) * k], &mut codes, &mut scales, &mut deq);
                                for i in 0..k {
                                    let u = deq[i].to_bits();
                                    let h = ((u.wrapping_add(0x7fff + ((u >> 16) & 1))) >> 16) as u16;
                                    rc[2 * (r * k + i)..2 * (r * k + i) + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        });
                    }
                });
                check(cuda::memcpy_htod(b.ptr, &raw))?;
                Ok(Mat::Bf16(b))
            }
        }
    }
}

struct Layer {
    input: DeviceBuffer, post: DeviceBuffer, q_norm: DeviceBuffer, k_norm: DeviceBuffer,
    qkv: Mat, o: Mat, gate_up: Mat, down: Mat,
}
impl Layer {
    fn load(file: &WeightFile, i: usize, fmt: WFmt, eng: &Engine) -> Result<Self, String> {
        let name = |s: &str| format!("layers.{i}.{s}.weight");
        let w = |s: &str, shape: &[usize]| file.load(&[(&name(s), shape)]);
        Ok(Self {
            input: w("input_layernorm", &[D])?, post: w("post_attention_layernorm", &[D])?,
            q_norm: w("self_attn.q_norm", &[D_HEAD])?, k_norm: w("self_attn.k_norm", &[D_HEAD])?,
            qkv: Mat::from_bf16(file.load(&[(&name("self_attn.q_proj"), &[Q,D]), (&name("self_attn.k_proj"), &[KV,D]),
                             (&name("self_attn.v_proj"), &[KV,D])])?, QKV, D, fmt, eng)?,
            o: Mat::from_bf16(w("self_attn.o_proj", &[D,Q])?, D, Q, fmt, eng)?,
            gate_up: Mat::from_bf16(file.load(&[(&name("mlp.gate_proj"), &[MLP,D]), (&name("mlp.up_proj"), &[MLP,D])])?, 2 * MLP, D, fmt, eng)?,
            down: Mat::from_bf16(w("mlp.down_proj", &[D,MLP])?, D, MLP, fmt, eng)?,
        })
    }
    fn bytes(&self) -> usize {
        [&self.input,&self.post,&self.q_norm,&self.k_norm].iter().map(|b| b.bytes).sum::<usize>()
            + [&self.qkv,&self.o,&self.gate_up,&self.down].iter().map(|m| m.bytes()).sum::<usize>()
    }
}

struct Kernels { embed: Function, norm: Function, rope: Function, attn: Function, attn2: Function, merge: Function, silu: Function, attn_tc: Function, merge2: Function ,norm_w:Function,lin8_36:Function}

pub struct DSparkQuery {
    layers: [Layer;3], mask: DeviceBuffer, final_norm: DeviceBuffer,
    anchor: DeviceBuffer, residual: DeviceBuffer, hidden: DeviceBuffer, delta: DeviceBuffer,
    qkv: DeviceBuffer, attn: DeviceBuffer, pair: DeviceBuffer, mid: DeviceBuffer, parts: DeviceBuffer,
    kernels: Kernels, _module: Module, done: Event, stream_id: Option<usize>,
    /// Task dspark-device-loop: accept a context whose rings hold less than their window (history
    /// starts at the context's reset origin; the draft simply sees less - verification is unaffected).
    pub allow_partial_history: bool,
    window: usize, far_window: usize,
    snapshot: PathBuf, _context: Context,
}

/// Final-normalized mask rows on the draft stream. Holding the view prevents a second
/// query from overwriting them. Its event protects borrowed target resources at release.
pub struct QueryRows<'a> { query: &'a DSparkQuery, stream: &'a Stream, cursor:u64, anchor:u32 }
impl QueryRows<'_> {
    pub fn rows(&self) -> usize { BLOCK - 1 }
    pub fn cursor(&self) -> u64 { self.cursor }
    pub fn anchor(&self) -> u32 { self.anchor }
    pub(crate) fn device_ptr(&self) -> u64 { self.query.hidden.ptr + (D*2) as u64 }
    pub fn stream(&self) -> &Stream { self.stream }
    pub fn read_bf16_bytes(&self) -> Result<Vec<u8>,String> {
        check(self.query.done.synchronize())?;
        let mut bytes=vec![0; self.rows()*D*2];
        check(cuda::memcpy_dtoh(&mut bytes,self.device_ptr()))?;
        Ok(bytes)
    }
}
impl Drop for QueryRows<'_> {
    fn drop(&mut self) {
        if self.query.done.synchronize().is_err() {
            let _ = cuda::drain_borrowed(self.stream, "DSpark query completion");
        }
    }
}

// Geometry is validated on the CPU, including the model position cap and physical wrap.
fn geometry(start: u64, end: u64, cap: usize, layer: usize, window: usize) -> Result<(i32,i32,i32,i32),String> {
    let limit = if layer == 1 {window} else {1024};
    let count = end.checked_sub(start).ok_or("reversed draft context")?;
    if end > MAX_POSITION - BLOCK as u64 || cap == 0 || cap > i32::MAX as usize
        || count > limit as u64 || count > cap as u64 || layer >= 3 {
        return Err("unsupported bounded draft ring or query position".into());
    }
    Ok(((start%cap as u64) as i32,count as i32,cap as i32,(count as usize+BLOCK).div_ceil(TILE) as i32))
}

impl DSparkQuery {
    pub fn load(eng: &Engine) -> Result<Self,String> { Self::load_with_window(eng, WFmt::from_env()?, window_from_env()?) }
    pub fn load_fmt(eng: &Engine, fmt: WFmt) -> Result<Self,String> { Self::load_with_window(eng, fmt, window_from_env()?) }
    pub fn load_with_window(eng: &Engine, fmt: WFmt, window: usize) -> Result<Self,String> {
        if !(1..=MAX_POSITION as usize).contains(&window) { return Err("draft window outside 1..=1048576".into()); }
        let max_parts = (GLOBAL_WINDOW + BLOCK).div_ceil(TILE).max((window.max(GLOBAL_WINDOW) + BLOCK).div_ceil(TILE3));
        let context=check(Context::new(0))?;
        let snapshot=eng.cfg.snapshot.canonicalize().map_err(|e| e.to_string())?;
        let path=snapshot.join("mtp.safetensors");
        let file=WeightFile{file:File::open(&path).map_err(|e|e.to_string())?,header:Header::read(&path)?};
        let module=check(Module::load(CUBIN))?;
        let func=|n| check(module.function(n));
        let reserve=|bytes| check(DeviceBuffer::alloc(bytes));
        Ok(Self {
            layers:[Layer::load(&file,0,fmt,eng)?,Layer::load(&file,1,fmt,eng)?,Layer::load(&file,2,fmt,eng)?],
            mask:file.load(&[("mask_embed",&[D])])?,final_norm:file.load(&[("norm.weight",&[D])])?,
            anchor:reserve(D*2)?, residual:reserve(BLOCK*D*2)?, hidden:reserve(BLOCK*D*2)?,
            delta:reserve(BLOCK*D*2)?, qkv:reserve(BLOCK*QKV*2)?,attn:reserve(BLOCK*Q*2)?,
            pair:reserve(BLOCK*2*MLP*2)?,mid:reserve(BLOCK*MLP*2)?,
            parts:reserve(BLOCK*HQ*max_parts*(D_HEAD+2)*4)?, window, far_window:far_window_from_env()?.clamp(1, window),
            kernels:Kernels{embed:func("dq_embed")?,norm:func("dq_norm")?,rope:func("dq_rope")?,
                            attn:func("dq_attn_parts")?,attn2:func("dq_attn_parts2")?,merge:func("dq_attn_merge")?,
                            attn_tc:func("dq_attn_tc")?,merge2:func("dq_attn_merge2")?,silu:func("dq_silu")?,
                            norm_w:func("dq_norm_w")?,lin8_36:func("dq_lin8_36")?},
            _module:module, done:check(Event::new(false))?,stream_id:None,allow_partial_history:false,snapshot,_context:context,
        })
    }
    /// task draft-context-window: let one query serve several draft contexts (each has its own stream). Waits for
    /// the last query's completion, then forgets the stream binding; the next run binds the caller's stream.
    pub fn release_stream(&mut self) -> Result<(),String> {
        check(self.done.synchronize())?;
        self.stream_id=None;
        Ok(())
    }
    pub fn weight_bytes(&self)->usize {
        self.mask.bytes+self.final_norm.bytes+self.layers.iter().map(Layer::bytes).sum::<usize>()
    }
    pub fn scratch_bytes(&self)->usize {
        [&self.anchor,&self.residual,&self.hidden,&self.delta,&self.qkv,&self.attn,&self.pair,&self.mid,&self.parts]
            .iter().map(|b|b.bytes).sum()
    }

    pub fn run<'a>(&'a mut self, eng:&'a Engine, ctx:&'a ContextView<'_>, anchor:u32)
        -> Result<QueryRows<'a>,String> {
        let stream=ctx.stream();
        if anchor as usize>=VOCAB || ctx.cursor()!=eng.kv.n || self.stream_id.is_some_and(|old| old != stream.raw as usize) {
            return Err("draft anchor, context frontier or execution stream differs".into());
        }
        if eng.cfg.snapshot.canonicalize().map_err(|e|e.to_string())? != self.snapshot {
            return Err("target and learned query checkpoints differ".into());
        }
        check(self._context.bind())?;
        self.stream_id=Some(stream.raw as usize);
        let embedding=eng.dspark_anchor_embedding(anchor)?;
        let gamma=eng.dspark_embed_norm()?;
        let proj=check(eng.rt.module.function("f_linear_tc1"))?;
        let proj8=check(eng.rt.module.function("f_linear_fp8_tc1"))?;
        let k=&self.kernels;
        let grid=|x,y,b|Dim::new((x,y,1),b,0);
        let run=|| -> Result<(),String> {
            // All consumers run on the ring producer's stream, including the shared target GEMM.
            // The source is immutable pinned storage owned by the borrowed Engine.
            check(unsafe {cuda::memcpy_htod_async(self.anchor.ptr,embedding.as_ptr(),D*2,stream)})?;
            check(crate::launch_pdl!(k.embed,grid(8,1,256),stream;
                                self.anchor.ptr,gamma,self.mask.ptr,self.residual.ptr))?;
            let linear=|src:u64,weights:&Mat,n:usize,dim:usize,dst:u64| match weights {
                Mat::Bf16(w) => check(crate::launch_pdl!(proj,grid(n.div_ceil(16) as u32,1,256),stream;
                    src,dim as i64,w.ptr,n as i32,dim as i32,BLOCK as i32,dst,n as i64,0i32)),
                Mat::Fp8 { w, s } => check(crate::launch_pdl!(if lin8_env() && dim == 9216 {k.lin8_36} else {proj8},grid(n.div_ceil(16) as u32,1,256),stream;
                    src,dim as i64,w.ptr,s.ptr,n as i32,dim as i32,BLOCK as i32,dst,n as i64,0i32)),
            };
            let norm=|add:u64,w:&DeviceBuffer| check(crate::launch_pdl!(if small_fast() {k.norm_w} else {k.norm},grid(8,1,256),stream;
                                            self.residual.ptr,add,w.ptr,self.hidden.ptr));
            let mut add=0u64;
            for (i,layer) in self.layers.iter().enumerate(){
                let ring=ctx.layer(i)?;
                let full=ring.start==ring.end.saturating_sub(ring.capacity as u64);
                if ring.end!=ctx.cursor() || !(full || self.allow_partial_history) {
                    return Err("layer ring lacks committed history for the configured draft window".into());
                }
                let start=if i==1 {ring.end-attended(ring.end,ring.end-ring.start,self.window,self.far_window)} else {ring.start};
                let (slot,count,capacity,splits)=geometry(start,ring.end,ring.capacity,i,self.window)?;
                if count as usize > GLOBAL_WINDOW && !(attn_tc() && std::env::var_os("INKLING_DQ_ATTN1").is_none()) {
                    return Err("draft windows above 16384 need the tensor-core draft attention".into());
                }
                norm(add,&layer.input)?;
                linear(self.hidden.ptr,&layer.qkv,QKV,D,self.qkv.ptr)?;
                check(crate::launch_pdl!(k.rope,grid(8,32,128),stream;
                                     self.qkv.ptr,layer.q_norm.ptr,layer.k_norm.ptr,ctx.inv_freq_ptr(),ctx.cursor() as i32))?;
                if attn_tc() && std::env::var_os("INKLING_DQ_ATTN1").is_none() {
                    let parts3=(count as usize+BLOCK).div_ceil(TILE3) as i32;
                    check(crate::launch_pdl!(k.attn_tc,Dim::new((8,parts3 as u32,1),64,0),stream;
                                         self.qkv.ptr,ring.k,ring.v,slot,count,capacity,self.parts.ptr))?;
                    check(crate::launch_pdl!(k.merge2,grid(8,24,128),stream;self.parts.ptr,parts3,self.attn.ptr))?;
                } else if std::env::var_os("INKLING_DQ_ATTN1").is_some() {
                    check(crate::launch!(k.attn,Dim::new((8,24,splits as u32),128,0),stream;
                                         self.qkv.ptr,ring.k,ring.v,slot,count,capacity,self.parts.ptr))?;
                } else {
                    check(crate::launch!(k.attn2,Dim::new((8,splits as u32,1),256,0),stream;
                                         self.qkv.ptr,ring.k,ring.v,slot,count,capacity,self.parts.ptr))?;
                }
                if !(attn_tc() && std::env::var_os("INKLING_DQ_ATTN1").is_none()) {
                    check(crate::launch!(k.merge,grid(8,24,128),stream;self.parts.ptr,splits,self.attn.ptr))?;
                }
                linear(self.attn.ptr,&layer.o,D,Q,self.delta.ptr)?;
                norm(self.delta.ptr,&layer.post)?;
                linear(self.hidden.ptr,&layer.gate_up,2*MLP,D,self.pair.ptr)?;
                check(crate::launch_pdl!(k.silu,grid((MLP/256) as u32,8,256),stream;self.pair.ptr,self.mid.ptr))?;
                linear(self.mid.ptr,&layer.down,D,MLP,self.delta.ptr)?;
                add=self.delta.ptr;
            }
            norm(add,&self.final_norm)?;
            check(self.done.record(stream))
        };
        if let Err(error)=run() {
            return match cuda::drain_borrowed(stream, "DSpark query enqueue") {
                Ok(()) => Err(error),
                Err(drained) => Err(format!("{error}; {drained}")),
            };
        }
        Ok(QueryRows{query:self,stream,cursor:ctx.cursor(),anchor})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absolute_windows_and_final_block() {
        assert_eq!(geometry(0,0,1024,0,16384).unwrap(),(0,0,1024,1));
        assert_eq!(geometry(949873-16384,949873,16448,1,16384).unwrap().3,65);
        assert_eq!(geometry(1048568-1024,1048568,1024,2,16384).unwrap().0,1016);
        assert!(geometry(1048569,1048569,1024,0,16384).is_err());
        assert!(geometry(0,1025,1088,2,16384).is_err());
        assert!(geometry(1,0,16384,1,16384).is_err());
        assert!(geometry(0,16385,65536,1,16384).is_err());
        assert_eq!(geometry(0,240000,245760,1,245760).unwrap().1,240000);
        // whole context while it fits the window, the last far_window keys beyond it
        assert_eq!(attended(32800,32800,65536,16384),32800);
        assert_eq!(attended(65536,65536,65536,16384),65536);
        assert_eq!(attended(240000,65536,65536,16384),16384);
        assert_eq!(attended(240000,65536,65536,65536),65536);
    }
}
