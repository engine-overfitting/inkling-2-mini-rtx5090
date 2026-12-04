// Native Inkling2 DSpark query block. Context and all eight block rows are visible
// to each query. Context K already has its learned norm and absolute RoPE.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>

using B = __nv_bfloat16;
constexpr int D = 2304, Q = 3072, KV = 1024, HD = 128, STRIDE = Q + 2 * KV;
constexpr int TILE = 256, DH = 24, HIDDEN_MLP = 9216;

static __device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

extern "C" __global__ void dq_embed(const B *anchor, const B *norm, const B *mask, B *out) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int row = blockIdx.x, t = threadIdx.x;
    if (row != 0) {
        for (int d=t; d<D; d+=blockDim.x) out[row*D+d] = mask[d];
        return;
    }
    __shared__ float ss[256];
    float sum=0.f;
    for (int d=t; d<D; d+=blockDim.x) { float x=__bfloat162float(anchor[d]); sum+=x*x; }
    ss[t]=sum; __syncthreads();
    for (int k=128;k;k>>=1) { if (t<k) ss[t]+=ss[t+k]; __syncthreads(); }
    float scale=rsqrtf(ss[0]/D+1.e-6f);
    for (int d=t; d<D; d+=blockDim.x) out[d]=__float2bfloat16(__bfloat162float(anchor[d])*scale*__bfloat162float(norm[d]));
}

// In the fused-add case use the unrounded residual sum for normalization and
// save a separately rounded BF16 residual, as flashinfer fused_add_rmsnorm does.
extern "C" __global__ void dq_norm(B *residual,const B *add,const B *weight,B *out) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int row=blockIdx.x, t=threadIdx.x;
    float x[D/256]; __shared__ float ss[256];
    float sum=0.f;
    for (int i=0;i<D/256;++i) {
        int off=row*D+i*256+t;
        x[i]=__bfloat162float(residual[off]);
        if (add) { x[i]+=__bfloat162float(add[off]); residual[off]=__float2bfloat16(x[i]); }
        sum+=x[i]*x[i];
    }
    ss[t]=sum; __syncthreads();
    for(int k=128;k;k>>=1){ if(t<k)ss[t]+=ss[t+k]; __syncthreads(); }
    float inv=rsqrtf(ss[0]/D+1.e-6f);
    for(int i=0;i<D/256;++i){ int d=i*256+t; out[row*D+d]=__float2bfloat16(x[i]*inv*__bfloat162float(weight[d])); }
}

extern "C" __global__ void dq_rope(B *qkv,const B *qw,const B *kw,const float *inv_freq,int pos) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int row=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    B *base=qkv+row*STRIDE+h*HD;
    const B *weight=h<DH?qw:kw;
    __shared__ float ss[HD];
    float x=__bfloat162float(base[d]);
    ss[d]=x*x; __syncthreads();
    for(int k=64;k;k>>=1){ if(d<k)ss[d]+=ss[d+k]; __syncthreads(); }
    float norm=x*rsqrtf(ss[0]/HD+1.e-6f)*__bfloat162float(weight[d]);
    __syncthreads();
    ss[d]=__bfloat162float(__float2bfloat16(norm));
    __syncthreads();
    if (d<64) {
        float cs,sn;
        sincosf(float(row+pos)*inv_freq[d],&sn,&cs);
        base[d]=__float2bfloat16(ss[d]*cs-ss[d+64]*sn);
        base[d+64]=__float2bfloat16(ss[d+64]*cs+ss[d]*sn);
    }
}

// One CTA per (query row, query head, 256 keys). Count is the visible window
// ending at the anchor; the eight proposal KV rows are separate and immutable.
extern "C" __global__ void dq_attn_parts(const B *qkv,const B *ck,const B *cv,
                                         int slot0,int count,int capacity,float *parts) {
    int t=threadIdx.x,lane=t&31,warp=t>>5,row=blockIdx.x,h=blockIdx.y,p=blockIdx.z;
    int kvh=h/3, first=p*TILE, n=min(TILE,count+8-first);
    __shared__ float probs[TILE],red[HD];
    const B *q=qkv+row*STRIDE+h*HD;
    for(int i=warp;i<n;i+=4){
        int j=first+i;
        const B *k=(j<count ? ck+((slot0+j)%capacity)*KV : qkv+(j-count)*STRIDE+Q)+kvh*HD;
        float dot=0.f;
        for(int d=lane; d<HD; d+=32) dot=fmaf(__bfloat162float(q[d]),__bfloat162float(k[d]),dot);
        dot=warp_sum(dot);
        if(!lane) probs[i]=dot*0.08838834764831844f;
    }
    __syncthreads();
    float maximum=-CUDART_INF_F;
    for(int i=t;i<n;i+=HD) maximum=fmaxf(maximum,probs[i]);
    red[t]=maximum; __syncthreads();
    for(int k=64;k;k>>=1){ if(t<k)red[t]=fmaxf(red[t],red[t+k]); __syncthreads(); }
    maximum=red[0]; __syncthreads();
    float sum=0.f;
    for(int i=t;i<n;i+=HD){ float a=expf(probs[i]-maximum); probs[i]=a; sum+=a; }
    red[t]=sum; __syncthreads();
    for(int k=64;k;k>>=1){ if(t<k)red[t]+=red[t+k]; __syncthreads(); }
    float value=0.f;
    for(int i=0;i<n;++i){
        int j=first+i;
        const B *v=(j<count ? cv+((slot0+j)%capacity)*KV : qkv+(j-count)*STRIDE+Q+KV)+kvh*HD;
        value=fmaf(probs[i],__bfloat162float(v[t]),value);
    }
    float *s=parts+((row*DH+h)*gridDim.z+p)*(HD+2);
    if(!t){ s[0]=maximum; s[1]=red[0]; }
    s[2+t]=value;
}

extern "C" __global__ void dq_attn_merge(const float *parts,int count,B *out) {
    int row=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    const float *s=parts+(row*DH+h)*count*(HD+2);
    __shared__ float scale[65],denom;  // ceil((16384+8)/256)
    if(!d){
        float m=-CUDART_INF_F, sum=0.f;
        for(int p=0;p<count;++p)m=fmaxf(m,s[p*(HD+2)]);
        for(int p=0;p<count;++p){scale[p]=expf(s[p*(HD+2)]-m); sum+=scale[p]*s[p*(HD+2)+1];}
        denom=sum;
    }
    __syncthreads();
    float v=0.f;
    for(int p=0;p<count;++p)v=fmaf(scale[p],s[p*(HD+2)+2+d],v);
    out[(row*DH+h)*HD+d]=__float2bfloat16(v/denom);
}

extern "C" __global__ void dq_silu(const B *pair,B *mid) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int d=blockIdx.x*blockDim.x+threadIdx.x, row=blockIdx.y;
    if(d<HIDDEN_MLP){
        const B *g=pair+row*2*HIDDEN_MLP;
        float x=__bfloat162float(g[d]);
        mid[row*HIDDEN_MLP+d]=__float2bfloat16(x/(1.f+expf(-x))*__bfloat162float(g[d+HIDDEN_MLP]));
    }
}

// Task dspark-device-loop: the same partials as dq_attn_parts, one CTA per (KV head, 256-key split)
// for all 8 block rows x 3 query heads of that KV head, so each K/V row is read once per CTA instead
// of 24 times (dq_attn_parts was ~0.6 ms per draft at 4k, linear in the window). Keys are staged in
// shared memory 64 at a time; online softmax per query; f32 arithmetic from BF16 inputs as before.
constexpr int NQ2 = 24, CH2 = 48;
extern "C" __global__ void __launch_bounds__(256) dq_attn_parts2(const B *qkv,const B *ck,const B *cv,
                                         int slot0,int count,int capacity,float *parts) {
    const int t=threadIdx.x, kvh=blockIdx.x, p=blockIdx.y;
    const int first=p*TILE, n=min(TILE,count+8-first);
    __shared__ float qs[NQ2][HD+1];
    __shared__ B ks[CH2][HD+8];
    __shared__ B vs[CH2][HD];
    __shared__ float sc[NQ2][CH2+1];
    __shared__ float mrun[NQ2], lrun[NQ2], fac[NQ2];
    // query q = row*3 + g  ->  head h = kvh*3 + g
    for (int i=t;i<NQ2*HD;i+=256){ int q=i/HD,d=i%HD,row=q/3,g=q%3;
        qs[q][d]=__bfloat162float(qkv[row*STRIDE+(kvh*3+g)*HD+d]); }
    if (t<NQ2){ mrun[t]=-CUDART_INF_F; lrun[t]=0.f; }
    const int d=t&127, qh=t>>7;   // PV: this thread owns dim d of queries qh, qh+2, ..., qh+22
    float o[12];
    #pragma unroll
    for (int i=0;i<12;++i) o[i]=0.f;
    __syncthreads();
    for (int c0=0;c0<n;c0+=CH2){
        const int m=min(CH2,n-c0);
        for (int i=t;i<m*(HD/8);i+=256){ int j=i/(HD/8), seg=(i%(HD/8))*8, key=first+c0+j;
            const B *kr=(key<count ? ck+(long)((slot0+key)%capacity)*KV : qkv+(key-count)*STRIDE+Q)+kvh*HD;
            const B *vr=(key<count ? cv+(long)((slot0+key)%capacity)*KV : qkv+(key-count)*STRIDE+Q+KV)+kvh*HD;
            *(uint4*)&ks[j][seg]=*(const uint4*)(kr+seg);
            *(uint4*)&vs[j][seg]=*(const uint4*)(vr+seg); }
        __syncthreads();
        for (int i=t;i<NQ2*m;i+=256){ int q=i/m,j=i%m; float s=0.f;
            #pragma unroll 8
            for (int e=0;e<HD;++e) s=fmaf(qs[q][e],__bfloat162float(ks[j][e]),s);
            sc[q][j]=s*0.08838834764831844f; }
        __syncthreads();
        if (t<NQ2){ float mx=mrun[t];
            for (int j=0;j<m;++j) mx=fmaxf(mx,sc[t][j]);
            float f=expf(mrun[t]-mx), l=lrun[t]*f;
            for (int j=0;j<m;++j){ float e=expf(sc[t][j]-mx); sc[t][j]=e; l+=e; }
            mrun[t]=mx; lrun[t]=l; fac[t]=f; }
        __syncthreads();
        #pragma unroll
        for (int i=0;i<12;++i){ int q=qh+2*i; float acc=o[i]*fac[q];
            for (int j=0;j<m;++j) acc=fmaf(sc[q][j],__bfloat162float(vs[j][d]),acc);
            o[i]=acc; }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<12;++i){ int q=qh+2*i,row=q/3,h=kvh*3+q%3;
        float *s=parts+((row*DH+h)*gridDim.y+p)*(HD+2);
        if (d==0){ s[0]=mrun[q]; s[1]=lrun[q]; }
        s[2+d]=o[i]; }
}

// ------------------------------------------------------------------------------------------------
// Task dspark-draft-cost (opus-verify2): the block's attention on the tensor cores. dq_attn_parts2 is scalar fp32 with
// two shared-memory loads per FMA and a serial softmax by 24 threads: 94 us per layer for a 1,032-key window and
// 330 us for the 16k global window at 262k (gpuprof). Here one CTA = 64 keys of one KV head, 2 warps = 2 groups of
// 16 query columns (column c = row * 3 + head-in-group, 24 real, 8 padding). Per warp: S^T = Q K^T with bf16 mma
// (M = 16 columns, N = 8 keys, K = 16 dims), online-free softmax over its 64 keys (one partial per CTA), O = P V with
// f16 mma (P in f16, V converted bf16 -> f16). Partials (m, l, o[128]) as dq_attn_parts2, one per 64 keys; merged by
// dq_attn_merge2. Draft-side arithmetic only: the verifier uses the q rows this produces, so the sampled
// distribution stays exact.
constexpr int TILE3 = 64;
static __device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
static __device__ __forceinline__ uint32_t ld32(const B *p) { return __ldg(reinterpret_cast<const unsigned int *>(p)); }

extern "C" __global__ void __launch_bounds__(64) dq_attn_tc(const B *qkv,const B *ck,const B *cv,
                                         int slot0,int count,int capacity,float *parts) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
    const int kvh=blockIdx.x, p=blockIdx.y, key0=p*TILE3, total=count+8;
    // Q fragments of this warp's 16 columns (A operand, row = column c, k = dims)
    uint32_t qa[8][4];
    #pragma unroll
    for (int hh=0; hh<2; ++hh) {
        const int c=warp*16+g+8*hh;
        const B *qp = c<NQ2 ? qkv+(c/3)*STRIDE+(kvh*3+c%3)*HD : nullptr;
        #pragma unroll
        for (int ks=0; ks<8; ++ks) {
            qa[ks][hh]   = qp ? ld32(qp+16*ks+2*t)   : 0u;
            qa[ks][2+hh] = qp ? ld32(qp+16*ks+2*t+8) : 0u;
        }
    }
    auto krow=[&](int key)->const B* { return (key<count ? ck+(long)((slot0+key)%capacity)*KV : qkv+(long)(key-count)*STRIDE+Q)+kvh*HD; };
    auto vrow=[&](int key)->const B* { return (key<count ? cv+(long)((slot0+key)%capacity)*KV : qkv+(long)(key-count)*STRIDE+Q+KV)+kvh*HD; };
    // S^T for 8 key n-tiles of 8 keys
    float s[8][4];
    #pragma unroll
    for (int nt=0; nt<8; ++nt) {
        s[nt][0]=s[nt][1]=s[nt][2]=s[nt][3]=0.f;
        const int key=key0+nt*8+g;
        const bool ok=key<total;
        const B *kp=ok ? krow(key) : nullptr;
        #pragma unroll
        for (int ks=0; ks<8; ++ks) {
            const uint32_t b0=ok ? ld32(kp+16*ks+2*t) : 0u, b1=ok ? ld32(kp+16*ks+2*t+8) : 0u;
            mma_bf16(s[nt], qa[ks], b0, b1);
        }
    }
    // softmax over this CTA's 64 keys, per column (rows g and g + 8 of the warp)
    float m[2]={-CUDART_INF_F,-CUDART_INF_F}, l[2]={0.f,0.f};
    #pragma unroll
    for (int nt=0; nt<8; ++nt)
        #pragma unroll
        for (int e=0; e<4; ++e) {
            const int key=key0+nt*8+2*t+(e&1);
            s[nt][e] = key<total ? s[nt][e]*0.08838834764831844f : -CUDART_INF_F;
            m[e>>1]=fmaxf(m[e>>1], s[nt][e]);
        }
    #pragma unroll
    for (int r=0; r<2; ++r) { m[r]=fmaxf(m[r],__shfl_xor_sync(0xffffffffu,m[r],1)); m[r]=fmaxf(m[r],__shfl_xor_sync(0xffffffffu,m[r],2)); }
    uint32_t pa[4][4];  // P as A operand (row = column, k = keys) per k-step of 16 keys
    #pragma unroll
    for (int nt=0; nt<8; ++nt) {
        float pv[4];
        #pragma unroll
        for (int e=0; e<4; ++e) { pv[e]=s[nt][e]==-CUDART_INF_F ? 0.f : expf(s[nt][e]-m[e>>1]); l[e>>1]+=pv[e]; }
        pa[nt>>1][(nt&1)*2+0]=pack_h2(pv[0],pv[1]);
        pa[nt>>1][(nt&1)*2+1]=pack_h2(pv[2],pv[3]);
    }
    #pragma unroll
    for (int r=0; r<2; ++r) { l[r]+=__shfl_xor_sync(0xffffffffu,l[r],1); l[r]+=__shfl_xor_sync(0xffffffffu,l[r],2); }
    // O = P V: 16 dim n-tiles of 8, 4 k-steps of 16 keys
    float o[16][4];
    #pragma unroll
    for (int dn=0; dn<16; ++dn) o[dn][0]=o[dn][1]=o[dn][2]=o[dn][3]=0.f;
    #pragma unroll
    for (int kk=0; kk<4; ++kk) {
        const int ka=key0+16*kk+2*t;
        const B *v0=ka<total ? vrow(ka) : nullptr, *v1=ka+1<total ? vrow(ka+1) : nullptr;
        const B *v8=ka+8<total ? vrow(ka+8) : nullptr, *v9=ka+9<total ? vrow(ka+9) : nullptr;
        #pragma unroll
        for (int dn=0; dn<16; ++dn) {
            const int dd=dn*8+g;
            const float x0=v0?__bfloat162float(v0[dd]):0.f, x1=v1?__bfloat162float(v1[dd]):0.f;
            const float x8=v8?__bfloat162float(v8[dd]):0.f, x9=v9?__bfloat162float(v9[dd]):0.f;
            mma_f16(o[dn], pa[kk], pack_h2(x0,x1), pack_h2(x8,x9));
        }
    }
    const int np=gridDim.y;
    #pragma unroll
    for (int hh=0; hh<2; ++hh) {
        const int c=warp*16+g+8*hh;
        if (c>=NQ2) continue;
        float *dst=parts+(((c/3)*DH+kvh*3+c%3)*np+p)*(HD+2);
        if (t==0) { dst[0]=m[hh]; dst[1]=l[hh]; }
        #pragma unroll
        for (int dn=0; dn<16; ++dn) { dst[2+dn*8+2*t]=o[dn][2*hh]; dst[2+dn*8+2*t+1]=o[dn][2*hh+1]; }
    }
}
// Merge of up to 512 partials, all threads: grid (8 rows, 24 heads), block 128 (thread = dim).
extern "C" __global__ void __launch_bounds__(128) dq_attn_merge2(const float *parts,int count,B *out) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    const int row=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    const float *s=parts+(row*DH+h)*count*(HD+2);
    __shared__ float red[128];
    float m=-CUDART_INF_F;
    for (int p=d;p<count;p+=128) m=fmaxf(m,s[p*(HD+2)]);
    red[d]=m; __syncthreads();
    for (int k=64;k;k>>=1){ if(d<k) red[d]=fmaxf(red[d],red[d+k]); __syncthreads(); }
    m=red[0]; __syncthreads();
    float den=0.f;
    for (int p=d;p<count;p+=128) { const float mp=s[p*(HD+2)]; if (mp!=-CUDART_INF_F) den+=expf(mp-m)*s[p*(HD+2)+1]; }
    red[d]=den; __syncthreads();
    for (int k=64;k;k>>=1){ if(d<k) red[d]+=red[d+k]; __syncthreads(); }
    den=red[0];
    float v=0.f;
    for (int p=0;p<count;++p) { const float mp=s[p*(HD+2)]; if (mp!=-CUDART_INF_F) v=fmaf(expf(mp-m),s[p*(HD+2)+2+d],v); }
    out[(row*DH+h)*HD+d]=__float2bfloat16(v/den);
}

// ---------------------------------------------------------------- task draft-step-floor (same bits as before)
// dq_norm with every load issued before the first store (dq_norm's stores to `residual` kept the next element's
// loads behind them); same arithmetic in the same order.
extern "C" __global__ void dq_norm_w(B * __restrict__ residual,const B * __restrict__ add,const B * __restrict__ weight,B * __restrict__ out) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    int row=blockIdx.x, t=threadIdx.x;
    float x[D/256], a[D/256]; __shared__ float ss[256];
    float sum=0.f;
    for (int i=0;i<D/256;++i) { int off=row*D+i*256+t; x[i]=__bfloat162float(residual[off]); a[i]=add?__bfloat162float(add[off]):0.f; }
    for (int i=0;i<D/256;++i) {
        int off=row*D+i*256+t;
        if (add) { x[i]+=a[i]; residual[off]=__float2bfloat16(x[i]); }
        sum+=x[i]*x[i];
    }
    ss[t]=sum; __syncthreads();
    for(int k=128;k;k>>=1){ if(t<k)ss[t]+=ss[t+k]; __syncthreads(); }
    float inv=rsqrtf(ss[0]/D+1.e-6f);
    for(int i=0;i<D/256;++i){ int d=i*256+t; out[row*D+d]=__float2bfloat16(x[i]*inv*__bfloat162float(weight[d])); }
}
// FP8 GEMV with the bits of the engine's f_linear_fp8_tc1 (lane mapping, MMA order, cross-warp sum), every weight
// chunk of a warp loaded before the PDL wait: down_proj (K 9216, 36 chunks per warp) takes the engine's 3-deep loop.
__device__ __forceinline__ uint32_t d8_fp8x2_to_f16x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
__device__ __forceinline__ uint32_t d8_bf16x2_to_f16x2(uint32_t w) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(__uint_as_float(w & 0xffff0000u)), "f"(__uint_as_float(w << 16)));
  return r;
}
__device__ __forceinline__ void d8_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int PER>
__device__ __forceinline__ void d8_body(const B* __restrict__ x, long x_stride, const uint8_t* __restrict__ W8,
                                        const float* __restrict__ scale, int N, int K, int T, void* __restrict__ out,
                                        long out_stride, int out_mode) {
  constexpr int KS = 8;
  __shared__ float red[KS - 1][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * 16, tb = blockIdx.y * 8;
  const int na = min(n0 + g, N - 1), nb = min(n0 + g + 8, N - 1);
  const uint8_t* wa = W8 + (long)na * K + 8 * t4;
  const uint8_t* wb = W8 + (long)nb * K + 8 * t4;
  const int row = tb + g;
  const bool live = row < T;
  const B* xr = x + (long)(live ? row : 0) * x_stride + 8 * t4;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint2 ua[PER], ub[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int k0 = (warp * PER + i) * 32;
    ua[i] = __ldcs(reinterpret_cast<const uint2*>(wa + k0));
    ub[i] = __ldcs(reinterpret_cast<const uint2*>(wb + k0));
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int k0 = (warp * PER + i) * 32;
    const uint4 xv = live ? *reinterpret_cast<const uint4*>(xr + k0) : make_uint4(0, 0, 0, 0);
    d8_mma(d, d8_fp8x2_to_f16x2((uint16_t)(ua[i].x & 0xffff)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].x & 0xffff)),
           d8_fp8x2_to_f16x2((uint16_t)(ua[i].x >> 16)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].x >> 16)),
           d8_bf16x2_to_f16x2(xv.x), d8_bf16x2_to_f16x2(xv.y));
    d8_mma(d, d8_fp8x2_to_f16x2((uint16_t)(ua[i].y & 0xffff)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].y & 0xffff)),
           d8_fp8x2_to_f16x2((uint16_t)(ua[i].y >> 16)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].y >> 16)),
           d8_bf16x2_to_f16x2(xv.z), d8_bf16x2_to_f16x2(xv.w));
  }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp - 1][lane][i] = d[i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] += red[p][lane][i];
  const float sa = scale[na], sb = scale[nb];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int r = tb + 2 * t4 + c;
    if (r >= T) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = n0 + g + 8 * h;
      if (n >= N) continue;
      const long o = (long)r * out_stride + n;
      const float v = d[2 * h + c] * (h == 0 ? sa : sb);
      if (out_mode == 0) reinterpret_cast<B*>(out)[o] = __float2bfloat16_rn(v);
      else reinterpret_cast<float*>(out)[o] = v;
    }
  }
}
#define D8_KERNEL(P)                                                                                                   \
  extern "C" __global__ void __launch_bounds__(256) df_lin8_##P(const B* x, long xs, const uint8_t* W8, const float* s, \
                                                                int N, int K, int T, void* out, long os, int mode) {    \
    d8_body<P>(x, xs, W8, s, N, K, T, out, os, mode);                                                                  \
  }
extern "C" __global__ void __launch_bounds__(256) dq_lin8_36(const B* x, long xs, const uint8_t* W8, const float* s,
                                                              int N, int K, int T, void* out, long os, int mode) {
  d8_body<36>(x, xs, W8, s, N, K, T, out, os, mode);
}
