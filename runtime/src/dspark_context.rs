//! Optional learned-draft committed-context projection, independent of target Session state.
//!
//! Provenance: the DSpark draft model (weights: the checkpoint's mtp.safetensors) is defined by its reference
//! implementation in vLLM (https://github.com/vllm-project/vllm, Apache-2.0), vllm/models/inkling2/nvidia/dspark.py.
//! The dspark_* modules and kernels here reimplement that computation for this engine; no code is copied.
//!
//! Installed Inkling2DSparkModel.precompute_and_store_context_kv / compute_f_rnn:
//! four target feature taps -> learned BF16-alpha mix/RMSNorm -> three K/V projections;
//! K alone receives learned head RMSNorm and absolute NeoX RoPE. No query block or MLP runs.
//! This uses native BF16 tensor-core projections and on-demand RoPE, not a claim of bitwise
//! equality to vLLM's selected GEMM/reductions. The actual resulting draft q must be verified.
//! No Session, image, graph, tentative-query, or rollback integration is implied. A caller
//! promotes only committed feature rows. Failed publication poisons this context until rebuild.
use crate::{cuda::{self, Context, DeviceBuffer, Dim, Event, Function, Module, Stream},
            engine, fwd::DSparkFeatureRows, launch, safetensors::{parse_json, Header, Json},
            util::bf16_to_f32};
use std::{fs::File, io::{Read, Seek, SeekFrom}, path::Path};

const D: usize=2304;
const KV: usize=1024;
const ROW_BYTES: usize=KV*2;
const MAX_POSITION: u64=1_048_576;
/// task draft-step-floor, INKLING_DQ_SMALL (default on, =0 restores the old append; shared with dspark_query): PDL launches in append and one ring-copy kernel
fn small_fast()->bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKLING_DQ_SMALL").map_or(true, |v| v != "0"))
}
#[repr(C)] #[derive(Clone,Copy)]
struct RingCopies { dst:[u64;16], src:[u64;16], bytes:[i64;16], n:i32 }
pub const CONTEXT_CUBIN: &[u8]=include_bytes!(concat!(env!("OUT_DIR"),"/dspark_context.cubin"));

fn round_bf16(x:f32)->u16 { ((x.to_bits().wrapping_add(0x7fff+((x.to_bits()>>16)&1)))>>16) as u16 }
fn bytes(values:&[u16])->Vec<u8> { values.iter().flat_map(|v|v.to_le_bytes()).collect() }
fn err(e:impl std::fmt::Display)->String { e.to_string() }

struct Weights {
    alpha:Vec<u16>, norms:Vec<Vec<u16>>, key_norms:Vec<Vec<u16>>,
    projections:Vec<Vec<u16>>, inv_freq:Vec<f32>,
}
impl Weights {
    fn load(snapshot:&Path)->Result<Self,String> {
        let config=parse_json(&std::fs::read(snapshot.join("config.json")).map_err(err)?)?;
        let c=config.get("mtp_config").ok_or("missing mtp_config")?;
        for (key,want) in [("hidden_size",2304),("num_hidden_layers",3),("num_attention_heads",24),
            ("num_key_value_heads",8),("head_dim",128),("sliding_window_size",1024),("block_size",8),
            ("max_position_embeddings",1_048_576)] {
            if c.get(key)!=Some(&Json::Int(want)) { return Err(format!("unsupported DSpark {key}")); }
        }
        for (key,want) in [("rms_norm_eps",1e-6),("rope_theta",1e6)] {
            let value=match c.get(key) { Some(Json::Num(v))=>*v, Some(Json::Int(v))=>*v as f64,_=>f64::NAN };
            if value!=want { return Err(format!("unsupported DSpark {key}")); }
        }
        if c.get("local_layer_ids")!=Some(&Json::Arr(vec![Json::Int(0),Json::Int(2)]))
            || c.get("target_layer_ids")!=Some(&Json::Arr(vec![Json::Int(5),Json::Int(23),Json::Int(41),Json::Int(48)])) {
            return Err("unsupported draft layers or feature taps".into());
        }
        let path=snapshot.join("mtp.safetensors");let header=Header::read(&path)?;
        let mut file=File::open(path).map_err(err)?;
        let mut get=|name:&str,shape:&[u64]|->Result<Vec<u16>,String> {
            let t=header.get(name)?;let count=shape.iter().try_fold(1u64,|a,b|a.checked_mul(*b)).ok_or("weight shape overflow")?;
            if t.dtype!="BF16" || t.shape!=shape || t.bytes!=count.checked_mul(2).ok_or("weight bytes overflow")? {
                return Err(format!("unexpected draft tensor {name}"));
            }
            let mut raw=vec![0;t.bytes as usize];file.seek(SeekFrom::Start(t.offset)).map_err(err)?;file.read_exact(&mut raw).map_err(err)?;
            let v:Vec<_>=raw.chunks_exact(2).map(|b|u16::from_le_bytes([b[0],b[1]])).collect();
            if v.iter().any(|&v|!bf16_to_f32(v).is_finite()) { return Err(format!("nonfinite draft tensor {name}")); }
            Ok(v)
        };
        let fuse=get("fuse_weight",&[4,4])?;let mut alpha=Vec::with_capacity(16);
        // fuse_alpha is empty_like(BF16 fuse_weight), then softmax(float) is copied into it.
        for row in fuse.chunks_exact(4) {
            let max=row.iter().map(|&v|bf16_to_f32(v)).fold(f32::NEG_INFINITY,f32::max);
            let ex:Vec<_>=row.iter().map(|&v|(bf16_to_f32(v)-max).exp()).collect();let sum: f32=ex.iter().sum();
            alpha.extend(ex.iter().map(|v|round_bf16(v/sum)));
        }
        let mut norms=Vec::new();let mut key_norms=Vec::new();let mut projections=Vec::new();
        for layer in 0..3 {
            norms.push(get(&format!("layers.{layer}.dflare_norm.weight"),&[D as u64])?);
            key_norms.push(get(&format!("layers.{layer}.self_attn.k_norm_ctx.weight"),&[128])?);
            for plane in ["k","v"] { projections.push(get(&format!("layers.{layer}.self_attn.{plane}_proj_ctx.weight"),&[KV as u64,D as u64])?); }
        }
        norms.push(get("markov_head.dflare_norm.weight",&[D as u64])?);
        // A bounded 64-value inverse-frequency table, shared with the query RoPE consumer.
        let inv_freq=(0..64).map(|i|1.0f32/1_000_000f32.powf((2*i) as f32/128.)).collect();
        Ok(Self{alpha,norms,key_norms,projections,inv_freq})
    }
}

/// Checked logical plan. Capacity is storage policy; positions remain absolute.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct ContextConfig { pub global_window:usize, pub max_rows:usize }
impl ContextConfig {
    pub fn validate(self)->Result<Self,String> {
        // task draft-context-window: up to the model's whole context (4 KiB per position in BF16)
        if !(1..=MAX_POSITION as usize).contains(&self.global_window) || !(1..=2048).contains(&self.max_rows) {
            return Err("draft context requires global window 1..1048576, max_rows 1..2048".into());
        }
        Ok(self)
    }
    pub fn capacities(self)->[usize;3] { [1024,self.global_window,1024] }
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct ContextStats { pub origin:u64,pub cursor:u64,pub device_buffer_bytes:usize,pub weight_bytes:usize }

/// Read-only borrowed pointers; enqueue query consumers on this view's stream. Later
/// maintenance uses that stream too, and cannot mutate the owner while this borrow lives.
pub struct ContextView<'a> { owner:&'a DSparkContext }
pub struct LayerView<'a> {
    pub(crate) k:u64, pub(crate) v:u64,
    pub start:u64,pub end:u64,pub capacity:usize,
    _owner:&'a DSparkContext,
}
impl ContextView<'_> {
    pub fn cursor(&self)->u64 { self.owner.cursor }
    pub fn stream(&self)->&Stream { &self.owner.stream }
    pub(crate) fn f_rnn_ptr(&self)->u64 { self.owner.frontier.ptr }
    pub(crate) fn inv_freq_ptr(&self)->u64 { self.owner.weight_ptr(self.owner.freq_off) }
    pub fn layer(&self,i:usize)->Result<LayerView<'_>,String> {
        let cap=*self.owner.caps.get(i).ok_or("draft layer outside 0..3")?;
        Ok(LayerView{k:self.owner.rings[i].ptr,v:self.owner.rings[i].ptr+(cap*ROW_BYTES) as u64,
            start:self.owner.origin.max(self.owner.cursor.saturating_sub(cap as u64)),end:self.owner.cursor,
            capacity:cap,_owner:self.owner})
    }
}

pub struct ContextSave { bufs:Vec<DeviceBuffer>,origin:u64,cursor:u64,has_frontier:bool }

pub struct DSparkContext {
    config:ContextConfig,caps:[usize;3],origin:u64,cursor:u64,healthy:bool,has_frontier:bool,
    weights:DeviceBuffer,rings:Vec<DeviceBuffer>,mixed:DeviceBuffer,staged:DeviceBuffer,
    frontier:DeviceBuffer,frontier_stage:DeviceBuffer,
    norm_off:[usize;4],key_norm_off:[usize;3],projection_off:[usize;6],freq_off:usize,
    mix:Function,rope:Function,linear:Function,
    /// task draft-step-floor (INKLING_DQ_SMALL=1): PDL append kernels and one launch for all ring copies
    mix_p:Function,rope_p:Function,ring_copy:Function,
    _module:Module,_native_module:Module,producer:Event,consumed:Event,stream:Stream,
    // Retain the same device-0 primary context until all owned CUDA resources are dropped.
    ctx:Context,
}
impl DSparkContext {
    pub fn load(snapshot:&Path,config:ContextConfig)->Result<Self,String> {
        let config=config.validate()?;let host=Weights::load(snapshot)?;
        let mut packed=bytes(&host.alpha);
        fn put(packed:&mut Vec<u8>,raw:&[u8])->usize {
            packed.resize(packed.len().next_multiple_of(256),0);let off=packed.len();packed.extend_from_slice(raw);off
        }
        let norm_off=std::array::from_fn(|i|put(&mut packed,&bytes(&host.norms[i])));
        let key_norm_off=std::array::from_fn(|i|put(&mut packed,&bytes(&host.key_norms[i])));
        let projection_off=std::array::from_fn(|i|put(&mut packed,&bytes(&host.projections[i])));
        let freq_off=put(&mut packed,&host.inv_freq.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>());
        let ctx=Context::new(0).map_err(err)?;let stream=Stream::new().map_err(err)?;
        let weights=DeviceBuffer::alloc(packed.len()).map_err(err)?;cuda::memcpy_htod(weights.ptr,&packed).map_err(err)?;
        let module=Module::load(CONTEXT_CUBIN).map_err(err)?;let native_module=Module::load(engine::CUBIN).map_err(err)?;
        let caps=config.capacities();let mut rings=Vec::new();
        for cap in caps { rings.push(DeviceBuffer::alloc(2*cap*ROW_BYTES).map_err(err)?); }
        Ok(Self{config,caps,origin:0,cursor:0,healthy:true,has_frontier:false,
            weights,rings,mixed:DeviceBuffer::alloc(config.max_rows*D*2).map_err(err)?,
            staged:DeviceBuffer::alloc(6*config.max_rows*ROW_BYTES).map_err(err)?,
            frontier:DeviceBuffer::alloc(D*2).map_err(err)?,frontier_stage:DeviceBuffer::alloc(D*2).map_err(err)?,
            norm_off,key_norm_off,projection_off,freq_off,mix:module.function("dspark_mix").map_err(err)?,
            rope:module.function("dspark_context_rope").map_err(err)?,
            mix_p:module.function("dspark_mix_p").map_err(err)?,rope_p:module.function("dspark_context_rope_p").map_err(err)?,
            ring_copy:module.function("dspark_ring_copy").map_err(err)?,linear:native_module.function("f_linear_tc1").map_err(err)?,
            _module:module,_native_module:native_module,producer:Event::new(false).map_err(err)?,consumed:Event::new(false).map_err(err)?,stream,ctx})
    }
    fn weight_ptr(&self,offset:usize)->u64 { self.weights.ptr+offset as u64 }
    fn stage_ptr(&self,plane:usize)->u64 { self.staged.ptr+(plane*self.config.max_rows*ROW_BYTES) as u64 }
    pub fn stats(&self)->ContextStats {
        ContextStats{origin:self.origin,cursor:self.cursor,weight_bytes:self.weights.bytes,
            device_buffer_bytes:self.weights.bytes+self.rings.iter().map(|v|v.bytes).sum::<usize>()+
                self.mixed.bytes+self.staged.bytes+self.frontier.bytes+self.frontier_stage.bytes}
    }
    /// Discard validity, retaining allocations. This is explicitly COLD; no missing history
    /// is fabricated. On a target restore/truncate the caller must reset and rebuild.
    pub fn reset_empty(&mut self,position:u64)->Result<(),String> {
        if position>MAX_POSITION { return Err("draft reset position exceeds model limit".into()); }
        self.ctx.bind().map_err(err)?;
        if let Err(e)=cuda::drain_borrowed(&self.stream,"DSpark context reset") { self.healthy=false;return Err(e); }
        self.origin=position;self.cursor=position;self.has_frontier=false;self.healthy=true;Ok(())
    }
    pub fn view(&self)->Result<ContextView<'_>,String> {
        if !self.healthy || !self.has_frontier { return Err("draft context is poisoned or COLD".into()); }
        Ok(ContextView{owner:self})
    }
    pub fn append(&mut self,features:&DSparkFeatureRows<'_>,committed_rows:usize)->Result<ContextStats,String> {
        if !self.healthy { return Err("poisoned draft context requires reset/rebuild".into()); }
        let end=checked_append(self.cursor,features.start_position(),features.rows(),committed_rows,self.config.max_rows)?;
        self.ctx.bind().map_err(err)?;
        let result=self.append_inner(features,committed_rows);
        if let Err(cause)=result {
            self.healthy=false;
            let drain=cuda::drain_borrowed(&self.stream,"DSpark context failed append");
            return Err(format!("draft context update failed: {cause}; drain={drain:?}; reset/rebuild required"));
        }
        self.cursor=end;self.has_frontier=true;Ok(self.stats())
    }
    fn append_inner(&self,features:&DSparkFeatureRows<'_>,rows:usize)->Result<(),String> {
        self.producer.record(features.stream()).map_err(err)?;self.stream.wait(&self.producer).map_err(err)?;
        let fp=features.storage.ptr;let alpha=self.weights.ptr;
        let n=KV as i32;let k=D as i32;let t=rows as i32;let xs=D as i64;let os=KV as i64;let mode=0i32;
        let fast=small_fast();
        macro_rules! go { ($f:expr,$d:expr; $($a:expr),*) => {
            if fast { crate::launch_pdl!($f,$d,&self.stream; $($a),*) } else { launch!($f,$d,&self.stream; $($a),*) }
        } }
        let (mixf,ropef)=if fast {(self.mix_p,self.rope_p)} else {(self.mix,self.rope)};
        for i in 0..3 {
            let norm=self.weight_ptr(self.norm_off[i]);let mixed=self.mixed.ptr;let mix=i as i32;
            go!(mixf,Dim::new((rows as u32,1,1),256,0);fp,alpha,norm,mixed,mix).map_err(err)?;
            for p in 0..2 {
                let weight=self.weight_ptr(self.projection_off[2*i+p]);let dst=self.stage_ptr(2*i+p);
                go!(self.linear,Dim::new(((KV/16) as u32,rows.div_ceil(8) as u32,1),256,0);
                        mixed,xs,weight,n,k,t,dst,os,mode).map_err(err)?;
            }
            let key=self.stage_ptr(2*i);let norm=self.weight_ptr(self.key_norm_off[i]);
            let freq=self.weight_ptr(self.freq_off);let start=self.cursor;
            go!(ropef,Dim::new((rows as u32,8,1),128,0);key,norm,freq,start).map_err(err)?;
        }
        let fp=fp+((rows-1)*4*D*2) as u64;let norm=self.weight_ptr(self.norm_off[3]);let dst=self.frontier_stage.ptr;let mix=3i32;
        go!(mixf,Dim::new((1,1,1),256,0);fp,alpha,norm,dst,mix).map_err(err)?;
        // Task dspark-device-loop: no host synchronization. The ring copies are ordered after the
        // math on this stream; any failure poisons the whole draft context (as before).
        if fast {
            let mut c=RingCopies{dst:[0;16],src:[0;16],bytes:[0;16],n:0};
            let mut push=|d:u64,s:u64,b:usize| { let i=c.n as usize; c.dst[i]=d; c.src[i]=s; c.bytes[i]=b as i64; c.n+=1; };
            for i in 0..3 { for p in 0..2 {
                let cap=self.caps[i];let dst=self.rings[i].ptr+(p*cap*ROW_BYTES) as u64;
                for span in ring_spans(self.cursor,rows,cap) {
                    push(dst+(span.dst*ROW_BYTES) as u64,self.stage_ptr(2*i+p)+(span.src*ROW_BYTES) as u64,span.rows*ROW_BYTES);
                }
            } }
            push(self.frontier.ptr,self.frontier_stage.ptr,D*2);
            let blocks=((rows*ROW_BYTES/16).div_ceil(256)).clamp(1,64) as u32;
            crate::launch_pdl!(self.ring_copy,Dim::new((blocks,c.n as u32,1),256,0),&self.stream;c).map_err(err)?;
        } else {
        for i in 0..3 { for p in 0..2 {
            let cap=self.caps[i];let dst=self.rings[i].ptr+(p*cap*ROW_BYTES) as u64;
            for span in ring_spans(self.cursor,rows,cap) {
                cuda::memcpy_dtod_async(dst+(span.dst*ROW_BYTES) as u64,
                    self.stage_ptr(2*i+p)+(span.src*ROW_BYTES) as u64,span.rows*ROW_BYTES,&self.stream).map_err(err)?;
            }
        } }
        cuda::memcpy_dtod_async(self.frontier.ptr,self.frontier_stage.ptr,D*2,&self.stream).map_err(err)?;
        }
        // The target's next forward overwrites the feature rows: order it after this consumer.
        self.consumed.record(&self.stream).map_err(err)?;
        features.stream().wait(&self.consumed).map_err(err)
    }
    /// Task dspark-device-loop: a device copy of the whole context state (rings, frontier, cursor),
    /// so one teacher-forced prompt can serve many decode cells. Byte copies only.
    pub fn save(&self)->Result<ContextSave,String> {
        if !self.healthy { return Err("poisoned draft context".into()); }
        self.ctx.bind().map_err(err)?;
        let mut bufs=Vec::new();
        for r in self.rings.iter().chain(std::iter::once(&self.frontier)) {
            let b=DeviceBuffer::alloc(r.bytes).map_err(err)?;
            cuda::memcpy_dtod_async(b.ptr,r.ptr,r.bytes,&self.stream).map_err(err)?;
            bufs.push(b);
        }
        self.stream.synchronize().map_err(err)?;
        Ok(ContextSave{bufs,origin:self.origin,cursor:self.cursor,has_frontier:self.has_frontier})
    }
    pub fn restore(&mut self,save:&ContextSave)->Result<(),String> {
        self.ctx.bind().map_err(err)?;
        for (r,b) in self.rings.iter().chain(std::iter::once(&self.frontier)).zip(&save.bufs) {
            cuda::memcpy_dtod_async(r.ptr,b.ptr,r.bytes,&self.stream).map_err(err)?;
        }
        self.stream.synchronize().map_err(err)?;
        self.origin=save.origin;self.cursor=save.cursor;self.has_frontier=save.has_frontier;self.healthy=true;Ok(())
    }

    /// Diagnostic-only chronological readback; never used by a normal query consumer.
    pub fn read_layer(&self,layer:usize)->Result<(u64,Vec<u8>,Vec<u8>),String> {
        let view=self.view()?;let v=view.layer(layer)?;self.stream.synchronize().map_err(err)?;
        let count=(v.end-v.start) as usize;let mut out=[vec![0;count*ROW_BYTES],vec![0;count*ROW_BYTES]];
        for (p,src) in [v.k,v.v].into_iter().enumerate() {
            let first=(v.start%v.capacity as u64) as usize;let a=count.min(v.capacity-first);
            cuda::memcpy_dtoh(&mut out[p][..a*ROW_BYTES],src+(first*ROW_BYTES) as u64).map_err(err)?;
            if a<count { cuda::memcpy_dtoh(&mut out[p][a*ROW_BYTES..],src).map_err(err)?; }
        }
        let [k,v]=out;Ok((view.layer(layer)?.start,k,v))
    }
    pub fn read_f_rnn(&self)->Result<Vec<u8>,String> {
        self.view()?;self.stream.synchronize().map_err(err)?;
        let mut out=vec![0;D*2];cuda::memcpy_dtoh(&mut out,self.frontier.ptr).map_err(err)?;Ok(out)
    }
}
impl Drop for DSparkContext {
    fn drop(&mut self) {
        if let Err(e)=self.ctx.bind() {
            eprintln!("DSpark context drop could not bind owner: {e}; terminating before release");
            std::process::exit(1);
        }
        let _=cuda::drain_borrowed(&self.stream,"DSpark context drop");
    }
}

fn checked_append(cursor:u64,start:u64,available:usize,rows:usize,max:usize)->Result<u64,String> {
    if start!=cursor || rows==0 || rows>available || rows>max { return Err("draft feature frontier/row range mismatch".into()); }
    cursor.checked_add(rows as u64).filter(|n|*n<=MAX_POSITION).ok_or("draft context exceeds position limit".into())
}
#[derive(Debug,PartialEq,Eq)]
struct Span { src:usize,dst:usize,rows:usize }
fn ring_spans(start:u64,rows:usize,capacity:usize)->Vec<Span> {
    let skip=rows.saturating_sub(capacity);let count=rows-skip;
    let dst=((start+skip as u64)%capacity as u64) as usize;let a=count.min(capacity-dst);
    let mut spans=vec![Span{src:skip,dst,rows:a}];
    if a<count { spans.push(Span{src:skip+a,dst:0,rows:count-a}); }
    spans
}

/// Slow independent scalar-FP64 algebra for the dedicated diagnostic executable.
/// BF16 rounding boundaries and the shared FP32 inverse-frequency/absolute-phase policy
/// are retained. This is not the CUDA reduction/MMA order or a vLLM-bit oracle.
pub struct ContextReference { pub keys:[Vec<u8>;3],pub values:[Vec<u8>;3],pub f_rnn:Vec<u8> }
pub fn reference_context(snapshot:&Path,features:&[u8],start:u64)->Result<ContextReference,String> {
    if features.is_empty() || features.len()%(4*D*2)!=0 { return Err("reference feature shape".into()); }
    let rows=features.len()/(4*D*2);
    if rows>2048 || start.checked_add(rows as u64).is_none_or(|n|n>MAX_POSITION) {
        return Err("reference position/row limit".into());
    }
    let x:Vec<f64>=features.chunks_exact(2).map(|b|bf16_to_f32(u16::from_le_bytes([b[0],b[1]])) as f64).collect();
    if x.iter().any(|v|!v.is_finite()) { return Err("nonfinite reference features".into()); }
    let w=Weights::load(snapshot)?;
    fn mix(x:&[f64],alpha:&[u16],norm:&[u16])->Vec<u16> {
        let mut v=vec![0.;D];
        for d in 0..D { v[d]=(0..4).map(|tap|x[tap*D+d]*bf16_to_f32(alpha[tap]) as f64).sum(); }
        let inv=(v.iter().map(|v|v*v).sum::<f64>()/D as f64+1e-6).sqrt().recip();
        v.iter().zip(norm).map(|(v,&n)|round_bf16((v*inv*bf16_to_f32(n) as f64) as f32)).collect()
    }
    let mut keys=std::array::from_fn(|_|Vec::with_capacity(rows*ROW_BYTES));
    let mut values=std::array::from_fn(|_|Vec::with_capacity(rows*ROW_BYTES));
    for layer in 0..3 { for t in 0..rows {
        let m=mix(&x[t*4*D..(t+1)*4*D],&w.alpha[layer*4..layer*4+4],&w.norms[layer]);
        let mut kv=[vec![0u16;KV],vec![0u16;KV]];
        for plane in 0..2 { for out in 0..KV {
            let wr=&w.projections[2*layer+plane][out*D..(out+1)*D];
            let dot:f64=m.iter().zip(wr).map(|(&a,&b)|bf16_to_f32(a) as f64*bf16_to_f32(b) as f64).sum();
            kv[plane][out]=round_bf16(dot as f32);
        } }
        for h in 0..8 {
            let key=&mut kv[0][h*128..(h+1)*128];
            let inv=(key.iter().map(|&b|{let v=bf16_to_f32(b) as f64;v*v}).sum::<f64>()/128.+1e-6).sqrt().recip();
            for d in 0..128 { key[d]=round_bf16((bf16_to_f32(key[d]) as f64*inv*bf16_to_f32(w.key_norms[layer][d]) as f64) as f32); }
            for d in 0..64 {
                let phase=((start+t as u64) as f32*w.inv_freq[d]) as f64;
                let (s,c)=(phase.sin() as f32,phase.cos() as f32);
                let (a,b)=(bf16_to_f32(key[d]) as f64,bf16_to_f32(key[d+64]) as f64);
                key[d]=round_bf16((a*c as f64-b*s as f64) as f32);
                key[d+64]=round_bf16((b*c as f64+a*s as f64) as f32);
            }
        }
        keys[layer].extend(bytes(&kv[0]));values[layer].extend(bytes(&kv[1]));
    } }
    let f_rnn=bytes(&mix(&x[(rows-1)*4*D..rows*4*D],&w.alpha[12..16],&w.norms[3]));
    Ok(ContextReference{keys,values,f_rnn})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn bounded_geometry_and_absolute_cursor() {
        assert!(ContextConfig{global_window:0,max_rows:8}.validate().is_err());
        assert!(ContextConfig{global_window:1_048_577,max_rows:8}.validate().is_err());
        assert!(ContextConfig{global_window:16384,max_rows:2049}.validate().is_err());
        assert_eq!(checked_append(1_000_000,1_000_000,8,3,8).unwrap(),1_000_003);
        assert!(checked_append(5,4,8,3,8).is_err());assert!(checked_append(5,5,2,3,8).is_err());
        assert!(checked_append(MAX_POSITION-1,MAX_POSITION-1,8,2,8).is_err());
        assert!(checked_append(0,0,8,0,8).is_err());
    }
    #[test] fn ring_spans_match_sequential_log_for_wrap_and_oversized_append() {
        for cap in [1,3,8,1024] { for start in [0,1,7,1023,1_000_000] { for rows in [1,3,8,1025,2048] {
            let mut sequential=vec![None;cap];for r in 0..rows { sequential[((start+r as u64)%cap as u64) as usize]=Some(r); }
            let mut copied=vec![None;cap];
            for span in ring_spans(start,rows,cap) { for r in 0..span.rows {
                assert!(copied[span.dst+r].is_none());copied[span.dst+r]=Some(span.src+r);
            } }
            assert_eq!(sequential,copied);
        } } }
    }
    #[test] fn bf16_ties_round_even() {
        assert_eq!(round_bf16(f32::from_bits(0x3f808000)),0x3f80);
        assert_eq!(round_bf16(f32::from_bits(0x3f818000)),0x3f82);
        assert_eq!(round_bf16(-0.0),0x8000);
    }
}
