// Multi-row global decode / verify scan (task multirow-scan-kernel, opus-scan 2026-11-26).
// nvcc -cubin -arch=sm_120a; same inputs and the same partial layout as attn_scanC (attn_kernels.cu), so
// attn_combine_group / attn_combine fold its output unchanged (with chunk_size = this kernel's chunk).
//
// KV layout (docs/kv.md): address(s, kv, p) = ext[p / E] + (2 s + kv) * E * rowb + (p % E) * rowb
//   fp8   row (1024 B): [8 heads][128] e4m3
//   nvfp4 row ( 576 B): [8 heads][64 B] e2m1 codes (dim 2b low nibble of byte b), then [8 heads][8] e4m3 scales
//
// Design (why it differs from scanC, see agent-doc/results/2026-11-26-multirow-scan-kernel/README.md):
//  * raw K/V bytes of a stage of SK keys of one KV head go global -> shared with cp.async (16/8-byte, coalesced
//    row slices, zero-fill past the last key), NS stages in flight; no register prefetch buffer;
//  * warps = CG column groups x KG key groups. Warp (cg, kg) owns NTW = NT / CG n-tiles of 8 query columns
//    (column = row * 3 + head-in-group) and R = SK / (16 KG) key m-tiles of every stage; it decodes its K/V
//    fragments from the raw shared bytes just in time (no 64-register decoded copy);
//  * the MMA k-slot <-> head-dim map is permuted so that a lane's K bytes are one contiguous 16-byte read
//    (lane t holds dims [32 t, 32 t + 32)); q uses the same map, so the dot product is unchanged;
//    V^T rows map to dims 16 g + 2 mt (+1), so a lane's V bytes per key are one contiguous 8 (nvfp4) or
//    16 (fp8) byte read;
//  * q is pre-scaled by 1/8 (exact) in f16, the f32 scores by log2(e) / sqrt(128) * 8 (scores in log2 units);
//  * online softmax with a lazy rescale (the running max moves only when a score exceeds it by more than
//    TAU; exact either way because l and o share the same reference); l is a per-lane partial reduced once;
//  * causal mask and relative bias only in stages that reach the last REL positions (warp-uniform branch);
//  * optional f16-accumulate QK (FLAGS & 2): 128-dim dot products accumulate in f16 (q pre-scaled by 1/8);
//  * optional f16-accumulate P.V (FLAGS & 1): one m16n8k16 with f16 C per (mt, nt, 16 keys), added into f32 o.
//    Twice the tensor rate on this card (446 vs 222 TFLOPS measured); gated on quality.
#include <cuda_fp16.h>
#include <stdint.h>

#define NKV 8
#define NH 24
#define HD 128
#define REL 1024
#define DT_FP8 0
#define DT_NV4 2
#define DT_FP8K_NV4V 3
#define DT_FP8K_S0 4
#define ROWB_FP8 1024
#define ROWB_NV 576

__device__ __forceinline__ bool scanm_k_is_fp8(int dt, int stream) {
  return dt == DT_FP8 || dt == DT_FP8K_NV4V || (dt == DT_FP8K_S0 && stream == 0);
}
__device__ __forceinline__ void scanm_kv_ptrs(unsigned long long base, int E, int stream, int ioff, int dt,
                                              const uint8_t*& kp, const uint8_t*& vp) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(base);
  if (dt == DT_FP8) {
    kp = b + (size_t)(2 * stream) * E * ROWB_FP8 + (size_t)ioff * ROWB_FP8;
    vp = kp + (size_t)E * ROWB_FP8;
  } else if (dt == DT_FP8K_NV4V) {
    const size_t s_off = (size_t)stream * E * (ROWB_FP8 + ROWB_NV);
    kp = b + s_off + (size_t)ioff * ROWB_FP8;
    vp = b + s_off + (size_t)E * ROWB_FP8 + (size_t)ioff * ROWB_NV;
  } else if (dt == DT_FP8K_S0) {
    if (stream == 0) {
      kp = b + (size_t)ioff * ROWB_FP8;
      vp = b + (size_t)E * ROWB_FP8 + (size_t)ioff * ROWB_NV;
    } else {
      const size_t s_off = (size_t)E * (ROWB_FP8 + ROWB_NV) + (size_t)(stream - 1) * 2 * E * ROWB_NV;
      kp = b + s_off + (size_t)ioff * ROWB_NV;
      vp = b + s_off + (size_t)E * ROWB_NV + (size_t)ioff * ROWB_NV;
    }
  } else {
    kp = b + (size_t)(2 * stream) * E * ROWB_NV + (size_t)ioff * ROWB_NV;
    vp = kp + (size_t)E * ROWB_NV;
  }
}
#define LOG2E 1.4426950408889634f
#define QSCALE 0.125f  // exact in f16; the rest of log2(e)/sqrt(128) is applied to the f32 scores
#define QREST (0.08838834764831845f * 1.4426950408889634f / 0.125f)
#define MAXEXT 64

#ifndef SCANM_WARP_TRACE
#define SCANM_WARP_TRACE 0
#endif

// Chunk of a CTA (task verify-row-cost). The last chunk holds the bias / causal edge stages, the slowest of a
// scan; with blockIdx.y in chunk order it was scheduled last and ran alone at the end (a 40-47 us tail per visit at
// 8 rows). SCANM_EDGE_FIRST maps blockIdx.y = 0 to the last chunk. The partial index is the chunk, so the output
// bits do not depend on the order.
#ifndef SCANM_EDGE_FIRST
#define SCANM_EDGE_FIRST 1
#endif
#if SCANM_EDGE_FIRST
#define SCANM_CHUNK(by) ((int)gridDim.y - 1 - (int)(by))
#else
#define SCANM_CHUNK(by) ((int)(by))
#endif
#ifndef SCANM_BIAS_EARLY
#define SCANM_BIAS_EARLY 1
#endif
// Diagnostic only (SCANM_NOBIAS=1): relative bias loads replaced by 0 (wrong output; isolates their cost).
#ifndef SCANM_NOBIAS
#define SCANM_NOBIAS 0
#endif
__device__ __forceinline__ uint32_t cvt_e4m3x2(uint32_t v) {
  uint32_t r;
  asm("{\n .reg .b16 h;\n cvt.u16.u32 h, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t cvt_e2m1x2(uint32_t byte) {
  uint32_t r;
  asm("{\n .reg .b8 b;\n cvt.u8.u32 b, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(r) : "r"(byte));
  return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_bcast(uint32_t byte) {  // f16x2 (s, s)
  const uint32_t h = cvt_e4m3x2(byte & 0xffu);
  return __byte_perm(h, h, 0x1010);
}
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t b0, uint32_t b1) {  // f16x2 (s0, s1)
  return cvt_e4m3x2((b0 & 0xffu) | ((b1 & 0xffu) << 8));
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 unpack_f16x2(uint32_t v) {
  __half2 h = *reinterpret_cast<__half2*>(&v);
  return __half22float2(h);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void mma_f32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16z(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
      : "=r"(d[0]), "=r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u));
}
__device__ __forceinline__ void mma_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp8(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint16_t r;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(r) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds8(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u8 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}

__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

struct Ext {
  const unsigned long long* base;  // [n_extents] device addresses
  const unsigned char* dtype;      // [n_extents]
  int E;                           // rows per extent (multiple of SK)
  int stream;                      // global stream (visit) index inside an extent
  int S;                           // streams per extent
};

// stage buffer: fp8 Kc[SK][128] | Vc[SK][128] (16-byte chunks XOR-swizzled by row & 7)
//               nvfp4 Kc[SK][64] | Ks[SK][8] | (pad) | Vc[SK][64] at SK*128 | Vs[SK][8] at SK*192
//               fp8k_nv4v: fp8 K in [0..SK*128), nvfp4 V in [SK*128..SK*256)
template <int SK, int NTHR>
__device__ __forceinline__ void issue_stage_kv(uint32_t buf, const uint8_t* kp, const uint8_t* vp,
                                               bool k_fp8, bool v_fp8, int valid, int kh, int tid) {
  if (k_fp8 && v_fp8) {
#pragma unroll
    for (int n = 0; n < (2 * SK * 8 + NTHR - 1) / NTHR; ++n) {
      const int i = tid + n * NTHR;
      if (i < 2 * SK * 8) {
        const int pl = i / (SK * 8), r = (i >> 3) % SK, c = i & 7;
        const bool ok = r < valid;
        const uint8_t* src = (pl ? vp : kp) + (uint32_t)((ok ? r : 0) * ROWB_FP8 + kh * HD + 16 * c);
        cp16(buf + pl * SK * 128 + r * 128 + 16 * (c ^ (r & 7)), src, ok ? 16 : 0);
      }
    }
  } else if (!k_fp8 && !v_fp8) {
#pragma unroll
    for (int n = 0; n < (2 * SK * 4 + NTHR - 1) / NTHR; ++n) {
      const int i = tid + n * NTHR;
      if (i < 2 * SK * 4) {
        const int pl = i / (SK * 4), r = (i >> 2) % SK, c = i & 3;
        const bool ok = r < valid;
        const uint8_t* src = (pl ? vp : kp) + (uint32_t)((ok ? r : 0) * ROWB_NV + kh * 64 + 16 * c);
        cp16(buf + pl * SK * 128 + r * 64 + 16 * c, src, ok ? 16 : 0);
      }
    }
#pragma unroll
    for (int n = 0; n < (2 * SK + NTHR - 1) / NTHR; ++n) {
      const int i = tid + n * NTHR;
      if (i < 2 * SK) {
        const int pl = i / SK, r = i % SK;
        const bool ok = r < valid;
        const uint8_t* src = (pl ? vp : kp) + (uint32_t)((ok ? r : 0) * ROWB_NV + 512 + kh * 8);
        cp8(buf + pl * SK * 128 + SK * 64 + r * 8, src, ok ? 8 : 0);
      }
    }
  } else {
    // Mixed: FP8 K + NVFP4 V
#pragma unroll
    for (int n = 0; n < (SK * 8 + NTHR - 1) / NTHR; ++n) {
      const int i = tid + n * NTHR;
      if (i < SK * 8) {
        const int r = i >> 3, c = i & 7;
        const bool ok = r < valid;
        cp16(buf + r * 128 + 16 * (c ^ (r & 7)), kp + (uint32_t)((ok ? r : 0) * ROWB_FP8 + kh * HD + 16 * c), ok ? 16 : 0);
      }
    }
#pragma unroll
    for (int n = 0; n < (SK * 4 + NTHR - 1) / NTHR; ++n) {
      const int i = tid + n * NTHR;
      if (i < SK * 4) {
        const int r = i >> 2, c = i & 3;
        const bool ok = r < valid;
        cp16(buf + SK * 128 + r * 64 + 16 * c, vp + (uint32_t)((ok ? r : 0) * ROWB_NV + kh * 64 + 16 * c), ok ? 16 : 0);
      }
    }
#pragma unroll
    for (int n = 0; n < (SK + NTHR - 1) / NTHR; ++n) {
      const int i = tid + n * NTHR;
      if (i < SK) {
        const bool ok = i < valid;
        cp8(buf + SK * 192 + i * 8, vp + (uint32_t)((ok ? i : 0) * ROWB_NV + 512 + kh * 8), ok ? 8 : 0);
      }
    }
  }
}

template <int SK, int NTHR>
__device__ __forceinline__ void issue_stage(uint32_t buf, const uint8_t* kp, uint32_t vplane, int dt, int valid, int kh, int tid) {
  issue_stage_kv<SK, NTHR>(buf, kp, kp + vplane, dt == DT_FP8, dt == DT_FP8, valid, kh, tid);
}

// FLAGS & 8: decode a raw stage once into f16 tiles F[2][SK][128] (natural dim order, 16-byte chunks XOR-swizzled
// by key & 7) that all warps read with ldmatrix. Item = (plane, key, 32-dim segment).
template <int SK, int NTHR>
__device__ __forceinline__ void decode_stage_kv(uint32_t raw, uint32_t F, bool k_fp8, bool v_fp8, int tid) {
#pragma unroll
  for (int n = 0; n < (2 * SK * 4 + NTHR - 1) / NTHR; ++n) {
    const int i = tid + n * NTHR;
    if (i < 2 * SK * 4) {
      const int pl = i / (SK * 4), r = (i >> 2) % SK, sg = i & 3;
      const bool pl_fp8 = pl == 0 ? k_fp8 : v_fp8;
      uint32_t h[16];
      if (pl_fp8) {
        const uint4 c0 = lds128(raw + pl * SK * 128 + r * 128 + 16 * ((2 * sg) ^ (r & 7)));
        const uint4 c1 = lds128(raw + pl * SK * 128 + r * 128 + 16 * ((2 * sg + 1) ^ (r & 7)));
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) h[2 * k] = cvt_e4m3x2(w[k]), h[2 * k + 1] = cvt_e4m3x2(w[k] >> 16);
      } else {
        const uint4 c = lds128(raw + pl * SK * 128 + r * 64 + 16 * sg);
        const uint32_t sc = lds16(raw + pl * SK * 128 + SK * 64 + r * 8 + 2 * sg);
        const uint32_t s0 = e4m3_bcast(sc), s1 = e4m3_bcast(sc >> 8);
        const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int k = 0; k < 16; ++k) h[k] = hmul2(cvt_e2m1x2(w[k >> 2] >> (8 * (k & 3))), k < 8 ? s0 : s1);
      }
      const uint32_t row = F + pl * SK * 256 + r * 256;
#pragma unroll
      for (int q = 0; q < 4; ++q) sts128(row + 16 * ((4 * sg + q) ^ (r & 7)), make_uint4(h[4 * q], h[4 * q + 1], h[4 * q + 2], h[4 * q + 3]));
    }
  }
}
template <int SK, int NTHR>
__device__ __forceinline__ void decode_stage(uint32_t raw, uint32_t F, int dt, int tid) {
  decode_stage_kv<SK, NTHR>(raw, F, dt == DT_FP8, dt == DT_FP8, tid);
}

template <int NT, int CG, int KG, int SK, int NS, int FLAGS>
struct ScanM {
  static constexpr int NTW = NT / CG;
  static constexpr int R = SK / (16 * KG);
  static constexpr int NW = CG * KG;
  static constexpr int STAGE = SK * 256;
  static constexpr int QBYTES = NT * 8 * 32 * 8;
  static constexpr int BUFB = NT / CG * 8 * (2 + HD) * 4;  // merge buffer, one column group (aliases the stages)
  static constexpr int FTILE = (FLAGS & 8) ? SK * 512 : 0;  // decoded f16 K and V of one stage
  static constexpr int STAGES_B = NS * STAGE + FTILE > BUFB ? NS * STAGE + FTILE : BUFB;
  static constexpr int SMEM = STAGES_B + QBYTES + MAXEXT * 9 + 16;
  static_assert(NT % CG == 0, "NT % CG");
  static_assert(SK % (16 * KG) == 0 && R >= 1, "SK");
};

// float TAU: lazy-rescale threshold in log2 units (P <= 2^TAU)
template <int NT, int CG, int KG, int SK, int NS, int FLAGS>
__device__ __forceinline__ void scanM_body(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0,
                                           int nq, int chunk, float* __restrict__ part) {
  using C = ScanM<NT, CG, KG, SK, NS, FLAGS>;
  constexpr int NTW = C::NTW, R = C::R, NW = C::NW;
  constexpr float TAU = (FLAGS & 1) ? 0.f : 8.f;
  extern __shared__ __align__(128) unsigned char smraw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cg = warp % CG, kg = warp / CG;
  const int kh = blockIdx.x, ci = SCANM_CHUNK(blockIdx.y);
  const int ncols = 3 * nq;
  const int kmax = p0 + nq - 1;
  const int kbeg = ci * chunk, kend = min(kbeg + chunk, kmax + 1);  // keys [kbeg, kend)
  const int nst = (kend - kbeg + SK - 1) / SK;
  unsigned char* qs_b = smraw + (C::STAGES_B);
  unsigned long long* tb = reinterpret_cast<unsigned long long*>(qs_b + C::QBYTES);
  unsigned char* td = reinterpret_cast<unsigned char*>(tb + MAXEXT);
  const uint32_t stage0 = smem_u32(smraw), qs0 = smem_u32(qs_b);
  const int e0 = kbeg / X.E;
  {
    const int ne = (kend - 1) / X.E - e0 + 1;
    if (tid < ne) tb[tid] = X.base[e0 + tid], td[tid] = X.dtype[e0 + tid];
  }
  // q fragments: qs[nt][j][lane] = {Q'[col][32t+4j .. +1], Q'[col][32t+4j+2 .. +3]}, col = nt*8 + g
  for (int idx = tid; idx < NT * 8 * 32; idx += NW * 32) {
    const int ln = idx & 31, j = (idx >> 5) & 7, nt = idx >> 8;
    const int col = nt * 8 + (ln >> 2);
    const int d = (FLAGS & 8) ? 16 * j + 2 * (ln & 3) : 32 * (ln & 3) + 4 * j;  // first dim of b0
    const int d2 = (FLAGS & 8) ? d + 8 : d + 2;                                   // first dim of b1
    uint32_t w0 = 0, w1 = 0;
    if (col < ncols) {
      const uint16_t* qp = q + ((long)(col / 3) * NH + kh * 3 + col % 3) * HD;
      const float qs = (FLAGS & 2) ? QSCALE * QREST : QSCALE;  // f16 QK: the whole scale goes into q
      w0 = pack_f16x2(bf2f(qp[d]) * qs, bf2f(qp[d + 1]) * qs);
      w1 = pack_f16x2(bf2f(qp[d2]) * qs, bf2f(qp[d2 + 1]) * qs);
    }
    *reinterpret_cast<uint2*>(qs_b + idx * 8) = make_uint2(w0, w1);
  }
  __syncthreads();

  // stage cursors (E is a multiple of SK and chunk starts are multiples of SK: a stage never straddles extents)
  int iel = 0, ioff = kbeg - e0 * X.E, ik0 = kbeg;  // issue cursor
  auto issue_next = [&](int slot) {
    if (ik0 < kend) {
      const int dt = td[iel];
      const uint8_t *kp, *vp;
      scanm_kv_ptrs(tb[iel], X.E, X.stream, ioff, dt, kp, vp);
      issue_stage_kv<SK, NW * 32>(stage0 + slot * C::STAGE, kp, vp, scanm_k_is_fp8(dt, X.stream), dt == DT_FP8,
                                  min(SK, kend - ik0), kh, tid);
      ik0 += SK, ioff += SK;
      if (ioff == X.E) ioff = 0, ++iel;
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) issue_next(s);
  int cel = 0, coff = kbeg - e0 * X.E;  // compute cursor

  float o[8][NTW][4], m[NTW][2], l[NTW][2];
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt) {
#pragma unroll
    for (int c = 0; c < 2; ++c) m[nt][c] = -INFINITY, l[nt][c] = 0.f;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) o[mt][nt][0] = o[mt][nt][1] = o[mt][nt][2] = o[mt][nt][3] = 0.f;
  }

  for (int s = 0; s < nst; ++s) {
    // Relative bias of an edge stage: prefetched into L1 before the stage wait, so the scattered 2-byte loads in the
    // mask below hit L1 instead of sitting between the QK MMAs and the softmax at L2 latency (task verify-row-cost;
    // no registers, the loads themselves are unchanged). cp.async.cg bypasses L1, so the stages do not evict them.
    // One thread per (column, 128-byte line): a stage's keys k0 .. k0 + SK - 1 need distances
    // p0 + row - k0 - SK + 1 .. p0 + row - k0 of each column's bias row (SK <= 64: at most 2 lines).
    if (SCANM_BIAS_EARLY && !SCANM_NOBIAS && tid < 2 * ncols) {
      const int k0b = kbeg + s * SK;
      if ((p0 - (k0b + SK - 1)) < REL) {
        const int col = tid >> 1, row = col / 3;
        const int dhi = min(p0 + row - k0b, REL - 1), dlo = max(p0 + row - k0b - SK + 1, 0);
        const int d = (tid & 1) ? dhi : dlo;
        if (dhi >= 0 && dlo < REL)
          asm volatile("prefetch.global.L1 [%0];" ::"l"(bias + ((long)row * NH + kh * 3 + col % 3) * REL + d));
      }
    }
    cp_wait<NS - 2>();
    __syncthreads();
    issue_next((s + NS - 1) % NS);
    const uint32_t buf = stage0 + (s % NS) * C::STAGE;
    const int k0 = kbeg + s * SK;
    const int dt = td[cel];
    coff += SK;
    if (coff == X.E) coff = 0, ++cel;
    const uint32_t F = stage0 + NS * C::STAGE;
    if (FLAGS & 8) {
      decode_stage_kv<SK, NW * 32>(buf, F, scanm_k_is_fp8(dt, X.stream), dt == DT_FP8, tid);
      __syncthreads();
    }
    const bool slow = (p0 - (k0 + SK - 1)) < REL;  // stage reaches the bias window / causal edge

    // ---- S^T = K Q'^T for R key m-tiles ----
    // FLAGS & 4: two accumulator sets (even / odd k-steps) halve the dependent MMA chain
    constexpr int NA = (FLAGS & 4) ? 2 : 1;
    float S[R][NTW][4], Sx[NA][R][NTW][4];
    uint32_t S16[NA][R][NTW][2];  // FLAGS & 2: f16-accumulate QK
#pragma unroll
    for (int x = 0; x < NA; ++x)
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        Sx[x][r][nt][0] = Sx[x][r][nt][1] = Sx[x][r][nt][2] = Sx[x][r][nt][3] = 0.f;
        S16[x][r][nt][0] = S16[x][r][nt][1] = 0u;
      }
    if (FLAGS & 8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint2 qb[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) qb[nt] = lds64(qs0 + (((cg * NTW + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int row = (kg * R + r) * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          uint32_t a[4];
          ldsm4(a, F + row * 256 + 16 * ((2 * j + (lane >> 4)) ^ (row & 7)));
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 2) mma_f16(S16[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
            else mma_f32(Sx[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
          }
        }
      }
    } else if (scanm_k_is_fp8(dt, X.stream)) {
      uint4 kr[R][2][2];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int row = (kg * R + r) * 16 + g + 8 * hh;
#pragma unroll
          for (int x = 0; x < 2; ++x) kr[r][hh][x] = lds128(buf + row * 128 + 16 * ((2 * t + x) ^ (row & 7)));
        }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint2 qb[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) qb[nt] = lds64(qs0 + (((cg * NTW + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint32_t a[4];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint4 v4 = kr[r][hh][j >> 2];
            const uint32_t w = (j & 3) == 0 ? v4.x : (j & 3) == 1 ? v4.y : (j & 3) == 2 ? v4.z : v4.w;
            a[hh] = cvt_e4m3x2(w);
            a[2 + hh] = cvt_e4m3x2(w >> 16);
          }
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 2) mma_f16(S16[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
            else mma_f32(Sx[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
          }
        }
      }
    } else {
      uint4 kr[R][2];
      uint32_t ksc[R][2][2];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int row = (kg * R + r) * 16 + g + 8 * hh;
          kr[r][hh] = lds128(buf + row * 64 + 16 * t);
          const uint32_t sc = lds16(buf + SK * 64 + row * 8 + 2 * t);
          ksc[r][hh][0] = e4m3_bcast(sc);
          ksc[r][hh][1] = e4m3_bcast(sc >> 8);
        }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint2 qb[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) qb[nt] = lds64(qs0 + (((cg * NTW + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint32_t a[4];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint4 v4 = kr[r][hh];
            const uint32_t w = (j >> 1) == 0 ? v4.x : (j >> 1) == 1 ? v4.y : (j >> 1) == 2 ? v4.z : v4.w;
            const uint32_t sh = (j & 1) * 16;
            a[hh] = hmul2(cvt_e2m1x2(w >> sh), ksc[r][hh][j >> 2]);
            a[2 + hh] = hmul2(cvt_e2m1x2(w >> (sh + 8)), ksc[r][hh][j >> 2]);
          }
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 2) mma_f16(S16[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
            else mma_f32(Sx[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
          }
        }
      }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        if (FLAGS & 2) {
          float2 x0 = unpack_f16x2(S16[0][r][nt][0]), x1 = unpack_f16x2(S16[0][r][nt][1]);
          if (NA == 2) {
            const float2 y0 = unpack_f16x2(S16[NA - 1][r][nt][0]), y1 = unpack_f16x2(S16[NA - 1][r][nt][1]);
            x0.x += y0.x, x0.y += y0.y, x1.x += y1.x, x1.y += y1.y;
          }
          S[r][nt][0] = x0.x, S[r][nt][1] = x0.y, S[r][nt][2] = x1.x, S[r][nt][3] = x1.y;
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) S[r][nt][e] = NA == 2 ? Sx[0][r][nt][e] + Sx[NA - 1][r][nt][e] : Sx[0][r][nt][e];
        }
      }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[r][nt][e] *= (FLAGS & 2) ? 1.f : QREST;
    // ---- mask + bias (edge stages only) ----
    if (slow) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = k0 + (kg * R + r) * 16 + g + 8 * (e >> 1);
            const int col = (cg * NTW + nt) * 8 + 2 * t + (e & 1);
            const int row = col / 3;
            const int dist = p0 + row - key;
            float v = -INFINITY;
            if (col < ncols && dist >= 0) {
              v = S[r][nt][e];
              if (dist < REL) v = fmaf(SCANM_NOBIAS ? 0.f : bf2f(bias[((long)row * NH + kh * 3 + col % 3) * REL + dist]), LOG2E, v);
            }
            S[r][nt][e] = v;
          }
    }

    // ---- online softmax (lazy rescale), P^T fragments ----
    uint32_t pb[R][NTW][2];
    {
      bool any = false;
      float alpha[NTW][2];
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float mx = fmaxf(S[0][nt][c], S[0][nt][2 + c]);
#pragma unroll
          for (int r = 1; r < R; ++r) mx = fmaxf(mx, fmaxf(S[r][nt][c], S[r][nt][2 + c]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
          const bool up = mx > m[nt][c] + TAU;
          alpha[nt][c] = 1.f;
          if (up) {
            alpha[nt][c] = ex2(m[nt][c] - mx);  // m = -inf -> 0
            m[nt][c] = mx;
          }
          any |= up;
        }
      if (__any_sync(0xffffffff, any)) {
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            l[nt][c] *= alpha[nt][c];
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) o[mt][nt][c] *= alpha[nt][c], o[mt][nt][2 + c] *= alpha[nt][c];
          }
      }
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
          float p[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float mm = m[nt][e & 1];
            p[e] = (slow && S[r][nt][e] == -INFINITY) ? 0.f : ex2(S[r][nt][e] - mm);
          }
          l[nt][0] += p[0] + p[2];
          l[nt][1] += p[1] + p[3];
          pb[r][nt][0] = movtrans(pack_f16x2(p[0], p[1]));  // (keys 2t, 2t+1; col g)
          pb[r][nt][1] = movtrans(pack_f16x2(p[2], p[3]));  // (keys 2t+8, 2t+9; col g)
        }
    }

    // ---- O^T += V^T P^T ----
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int kb = (kg * R + r) * 16;
      const int kk[4] = {kb + 2 * t, kb + 2 * t + 1, kb + 2 * t + 8, kb + 2 * t + 9};
      if (FLAGS & 8) {
        const int key = kb + (lane & 7) + 8 * (lane >> 4);
        const uint32_t vrow = F + SK * 256 + key * 256;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          uint32_t a[4];
          ldsm4t(a, vrow + 16 * ((2 * mt + ((lane >> 3) & 1)) ^ (key & 7)));
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 1) {
              uint32_t d[2];
              mma_f16z(d, a, pb[r][nt][0], pb[r][nt][1]);
              const float2 x0 = unpack_f16x2(d[0]), x1 = unpack_f16x2(d[1]);
              o[mt][nt][0] += x0.x, o[mt][nt][1] += x0.y, o[mt][nt][2] += x1.x, o[mt][nt][3] += x1.y;
            } else {
              mma_f32(o[mt][nt], a, pb[r][nt][0], pb[r][nt][1]);
            }
          }
        }
      } else if (dt == DT_FP8) {
        uint4 vw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) vw[i] = lds128(buf + SK * 128 + kk[i] * 128 + 16 * (g ^ (kk[i] & 7)));
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          uint32_t f[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint4 v4 = vw[i];
            const uint32_t w = (mt >> 1) == 0 ? v4.x : (mt >> 1) == 1 ? v4.y : (mt >> 1) == 2 ? v4.z : v4.w;
            f[i] = cvt_e4m3x2(w >> ((mt & 1) * 16));
          }
          const uint32_t a[4] = {__byte_perm(f[0], f[1], 0x5410), __byte_perm(f[0], f[1], 0x7632),
                                 __byte_perm(f[2], f[3], 0x5410), __byte_perm(f[2], f[3], 0x7632)};
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 1) {
              uint32_t d[2];
              mma_f16z(d, a, pb[r][nt][0], pb[r][nt][1]);
              const float2 x0 = unpack_f16x2(d[0]), x1 = unpack_f16x2(d[1]);
              o[mt][nt][0] += x0.x, o[mt][nt][1] += x0.y, o[mt][nt][2] += x1.x, o[mt][nt][3] += x1.y;
            } else {
              mma_f32(o[mt][nt], a, pb[r][nt][0], pb[r][nt][1]);
            }
          }
        }
      } else {
        uint2 vw[4];
        uint32_t vsb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vw[i] = lds64(buf + SK * 128 + kk[i] * 64 + 8 * g);
          vsb[i] = lds8(buf + SK * 192 + kk[i] * 8 + g);
        }
        const uint32_t sp01 = e4m3_pair(vsb[0], vsb[1]), sp89 = e4m3_pair(vsb[2], vsb[3]);
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          uint32_t f[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) f[i] = cvt_e2m1x2((mt < 4 ? vw[i].x : vw[i].y) >> (8 * (mt & 3)));
          const uint32_t a[4] = {hmul2(__byte_perm(f[0], f[1], 0x5410), sp01), hmul2(__byte_perm(f[0], f[1], 0x7632), sp01),
                                 hmul2(__byte_perm(f[2], f[3], 0x5410), sp89), hmul2(__byte_perm(f[2], f[3], 0x7632), sp89)};
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 1) {
              uint32_t d[2];
              mma_f16z(d, a, pb[r][nt][0], pb[r][nt][1]);
              const float2 x0 = unpack_f16x2(d[0]), x1 = unpack_f16x2(d[1]);
              o[mt][nt][0] += x0.x, o[mt][nt][1] += x0.y, o[mt][nt][2] += x1.x, o[mt][nt][3] += x1.y;
            } else {
              mma_f32(o[mt][nt], a, pb[r][nt][0], pb[r][nt][1]);
            }
          }
        }
      }
    }
  }
  cp_wait<0>();

  // ---- l across the 8 key lanes; merge the KG key groups in order; write the chunk partial ----
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float x = l[nt][c];
      x += __shfl_xor_sync(0xffffffff, x, 4);
      x += __shfl_xor_sync(0xffffffff, x, 8);
      x += __shfl_xor_sync(0xffffffff, x, 16);
      l[nt][c] = x;
    }
  __syncthreads();
  float* B = reinterpret_cast<float*>(smraw);  // one column group at a time: NTW * 8 columns x 130
  float* dst = part + ((long)ci * NKV + kh) * ncols * (2 + HD);
  for (int cgi = 0; cgi < CG; ++cgi) {
    for (int w = 0; w < KG; ++w) {
      if (kg == w && cg == cgi) {
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            float* Bc = B + (nt * 8 + 2 * t + c) * (2 + HD);
            float fa = 0.f, fb = 1.f;
            if (w > 0) {
              const float ma = Bc[0], mb = m[nt][c], mm = fmaxf(ma, mb);
              fa = 1.f, fb = 0.f;
              if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
              __syncwarp();
              if (g == 0) Bc[0] = mm, Bc[1] = fmaf(Bc[1], fa, l[nt][c] * fb);
            } else if (g == 0) {
              Bc[0] = m[nt][c], Bc[1] = l[nt][c];
            }
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const int d = (FLAGS & 8) ? 16 * mt + g + 8 * hh : 16 * g + 2 * mt + hh;
                const float ov = o[mt][nt][2 * hh + c] * fb;
                Bc[2 + d] = w > 0 ? fmaf(Bc[2 + d], fa, ov) : ov;
              }
            __syncwarp();
          }
      }
      __syncthreads();
    }
    const int c0 = cgi * NTW * 8, nc = min(NTW * 8, ncols - c0);
    for (int idx = tid; idx < nc * (2 + HD); idx += NW * 32) dst[c0 * (2 + HD) + idx] = B[idx];
    if (CG > 1) __syncthreads();
  }
}

// ============================================================================================
// scanW: warp-specialized variant for 9..16 rows (48 columns). Per CTA (KV head, chunk), 6 warps:
//   warps 0, 1 (QK): columns [24 h, 24 h + 24); decode K of the stage, S^T = K Q^T, online softmax (own m, l),
//                    P^T fragments + rescale factors to shared memory;
//   warps 2..5 (PV): head dims of the V^T rows mt in {2 b, 2 b + 1} (lane g: dims 16 g + 4 b .. + 3) for all
//                    48 columns; decode only their V bytes, O^T += V^T P^T.
// So K and V are each decoded once per key (scanM with CG = 2 decodes both twice) and no warp holds more than
// 48 accumulators. The PV warps run one stage behind the QK warps (P double-buffered); one barrier per stage.
// Stage = 32 keys (2 m-tiles), NS = 3 raw buffers, prefetch distance 1.
// ============================================================================================
template <int FLAGS>
struct ScanW {
  static constexpr int SK = 32, NS = 3, NT = 6, NW = 6;
  static constexpr int STAGE = SK * 256;
  static constexpr int QBYTES = NT * 8 * 32 * 8;
  static constexpr int PBYTES = 2 * 2 * NT * 32 * 8;  // [buf][m-tile][nt][lane] uint2
  static constexpr int ABYTES = 2 * 2 * 32 * 4 * 2;   // [buf][qk warp][32 floats: alpha of its 24 columns + flag]
  static constexpr int SMEM = NS * STAGE + QBYTES + PBYTES + ABYTES + MAXEXT * 9 + 16;
};
template <int FLAGS>
__device__ __forceinline__ void scanW_body(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0,
                                           int nq, int chunk, float* __restrict__ part) {
  using C = ScanW<FLAGS>;
  constexpr int SK = C::SK, NS = C::NS, NW = C::NW;
  constexpr float TAU = 8.f;
  extern __shared__ __align__(128) unsigned char smraw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.x, ci = SCANM_CHUNK(blockIdx.y);
  const int ncols = 3 * nq;
  const int kmax = p0 + nq - 1;
  const int kbeg = ci * chunk, kend = min(kbeg + chunk, kmax + 1);
  const int nst = (kend - kbeg + SK - 1) / SK;
  unsigned char* qs_b = smraw + NS * C::STAGE;
  unsigned char* pb_b = qs_b + C::QBYTES;
  float* al_b = reinterpret_cast<float*>(pb_b + C::PBYTES);
  unsigned long long* tb = reinterpret_cast<unsigned long long*>(reinterpret_cast<unsigned char*>(al_b) + C::ABYTES);
  unsigned char* td = reinterpret_cast<unsigned char*>(tb + MAXEXT);
  const uint32_t stage0 = smem_u32(smraw), qs0 = smem_u32(qs_b), pb0 = smem_u32(pb_b);
  const int e0 = kbeg / X.E;
  {
    const int ne = (kend - 1) / X.E - e0 + 1;
    if (tid < ne) tb[tid] = X.base[e0 + tid], td[tid] = X.dtype[e0 + tid];
  }
  for (int idx = tid; idx < C::NT * 8 * 32; idx += NW * 32) {
    const int ln = idx & 31, j = (idx >> 5) & 7, nt = idx >> 8;
    const int col = nt * 8 + (ln >> 2), d = 32 * (ln & 3) + 4 * j;
    uint32_t w0 = 0, w1 = 0;
    if (col < ncols) {
      const uint16_t* qp = q + ((long)(col / 3) * NH + kh * 3 + col % 3) * HD + d;
      const float qsc = (FLAGS & 2) ? QSCALE * QREST : QSCALE;
      w0 = pack_f16x2(bf2f(qp[0]) * qsc, bf2f(qp[1]) * qsc);
      w1 = pack_f16x2(bf2f(qp[2]) * qsc, bf2f(qp[3]) * qsc);
    }
    *reinterpret_cast<uint2*>(qs_b + idx * 8) = make_uint2(w0, w1);
  }
  __syncthreads();

  int iel = 0, ioff = kbeg - e0 * X.E, ik0 = kbeg;
  auto issue_next = [&](int slot) {
    if (ik0 < kend) {
      const int dt = td[iel];
      const uint8_t *kp, *vp;
      scanm_kv_ptrs(tb[iel], X.E, X.stream, ioff, dt, kp, vp);
      issue_stage_kv<SK, NW * 32>(stage0 + slot * C::STAGE, kp, vp, scanm_k_is_fp8(dt, X.stream), dt == DT_FP8,
                                  min(SK, kend - ik0), kh, tid);
      ik0 += SK, ioff += SK;
      if (ioff == X.E) ioff = 0, ++iel;
    }
    cp_commit();
  };
  issue_next(0);
  const bool qkw = warp < 2;
  const int h = warp, b = warp - 2;  // QK half / PV quarter
  // QK state
  float m[3][2], l[3][2];
  // PV state: o[mt in {2b, 2b+1}][nt 0..5][4]
  float o[2][6][4];
#pragma unroll
  for (int nt = 0; nt < 3; ++nt) m[nt][0] = m[nt][1] = -INFINITY, l[nt][0] = l[nt][1] = 0.f;
#pragma unroll
  for (int x = 0; x < 2; ++x)
#pragma unroll
    for (int nt = 0; nt < 6; ++nt) o[x][nt][0] = o[x][nt][1] = o[x][nt][2] = o[x][nt][3] = 0.f;
  int dt_prev = 0, dt_cur = td[0];
  int cel = 0, coff = kbeg - e0 * X.E;

  for (int s = 0; s <= nst; ++s) {
    cp_wait<0>();
    __syncthreads();
    issue_next((s + 1) % NS);
    // dtype of stage s (QK) and s - 1 (PV)
    if (s > 0) {
      dt_prev = dt_cur;
      coff += SK;
      if (coff == X.E) coff = 0, ++cel;
      dt_cur = s < nst ? td[cel] : 0;
    }
    if (qkw) {
      if (s < nst) {
        const uint32_t buf = stage0 + (s % NS) * C::STAGE;
        const int k0 = kbeg + s * SK;
        const bool slow = (p0 - (k0 + SK - 1)) < REL;
        float S[2][3][4];
        uint32_t S16[2][3][2];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int nt = 0; nt < 3; ++nt) {
            S[r][nt][0] = S[r][nt][1] = S[r][nt][2] = S[r][nt][3] = 0.f;
            S16[r][nt][0] = S16[r][nt][1] = 0u;
          }
        if (scanm_k_is_fp8(dt_cur, X.stream)) {
          uint4 kr[2][2][2];
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int row = r * 16 + g + 8 * hh;
#pragma unroll
              for (int x = 0; x < 2; ++x) kr[r][hh][x] = lds128(buf + row * 128 + 16 * ((2 * t + x) ^ (row & 7)));
            }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint2 qb[3];
#pragma unroll
            for (int nt = 0; nt < 3; ++nt) qb[nt] = lds64(qs0 + (((3 * h + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              uint32_t a[4];
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const uint4 v4 = kr[r][hh][j >> 2];
                const uint32_t w = (j & 3) == 0 ? v4.x : (j & 3) == 1 ? v4.y : (j & 3) == 2 ? v4.z : v4.w;
                a[hh] = cvt_e4m3x2(w);
                a[2 + hh] = cvt_e4m3x2(w >> 16);
              }
#pragma unroll
              for (int nt = 0; nt < 3; ++nt) {
                if (FLAGS & 2) mma_f16(S16[r][nt], a, qb[nt].x, qb[nt].y);
                else mma_f32(S[r][nt], a, qb[nt].x, qb[nt].y);
              }
            }
          }
        } else {
          uint4 kr[2][2];
          uint32_t ksc[2][2][2];
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int row = r * 16 + g + 8 * hh;
              kr[r][hh] = lds128(buf + row * 64 + 16 * t);
              const uint32_t sc = lds16(buf + SK * 64 + row * 8 + 2 * t);
              ksc[r][hh][0] = e4m3_bcast(sc);
              ksc[r][hh][1] = e4m3_bcast(sc >> 8);
            }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint2 qb[3];
#pragma unroll
            for (int nt = 0; nt < 3; ++nt) qb[nt] = lds64(qs0 + (((3 * h + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              uint32_t a[4];
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const uint4 v4 = kr[r][hh];
                const uint32_t w = (j >> 1) == 0 ? v4.x : (j >> 1) == 1 ? v4.y : (j >> 1) == 2 ? v4.z : v4.w;
                const uint32_t sh = (j & 1) * 16;
                a[hh] = hmul2(cvt_e2m1x2(w >> sh), ksc[r][hh][j >> 2]);
                a[2 + hh] = hmul2(cvt_e2m1x2(w >> (sh + 8)), ksc[r][hh][j >> 2]);
              }
#pragma unroll
              for (int nt = 0; nt < 3; ++nt) {
                if (FLAGS & 2) mma_f16(S16[r][nt], a, qb[nt].x, qb[nt].y);
                else mma_f32(S[r][nt], a, qb[nt].x, qb[nt].y);
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int nt = 0; nt < 3; ++nt) {
            if (FLAGS & 2) {
              const float2 x0 = unpack_f16x2(S16[r][nt][0]), x1 = unpack_f16x2(S16[r][nt][1]);
              S[r][nt][0] = x0.x, S[r][nt][1] = x0.y, S[r][nt][2] = x1.x, S[r][nt][3] = x1.y;
            } else {
#pragma unroll
              for (int e = 0; e < 4; ++e) S[r][nt][e] *= QREST;
            }
          }
        if (slow) {
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int nt = 0; nt < 3; ++nt)
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const int key = k0 + r * 16 + g + 8 * (e >> 1);
                const int col = (3 * h + nt) * 8 + 2 * t + (e & 1);
                const int row = col / 3;
                const int dist = p0 + row - key;
                float v = -INFINITY;
                if (col < ncols && dist >= 0) {
                  v = S[r][nt][e];
                  if (dist < REL) v = fmaf(SCANM_NOBIAS ? 0.f : bf2f(bias[((long)row * NH + kh * 3 + col % 3) * REL + dist]), LOG2E, v);
                }
                S[r][nt][e] = v;
              }
        }
        bool any = false;
        float alpha[3][2];
#pragma unroll
        for (int nt = 0; nt < 3; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            float mx = fmaxf(fmaxf(S[0][nt][c], S[0][nt][2 + c]), fmaxf(S[1][nt][c], S[1][nt][2 + c]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
            const bool up = mx > m[nt][c] + TAU;
            alpha[nt][c] = 1.f;
            if (up) alpha[nt][c] = ex2(m[nt][c] - mx), m[nt][c] = mx;
            any |= up;
          }
        const bool wany = __any_sync(0xffffffff, any);
        float* al = al_b + ((s & 1) * 2 + h) * 32;
        if (wany) {
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              l[nt][c] *= alpha[nt][c];
              if (g == 0) al[nt * 8 + 2 * t + c] = alpha[nt][c];
            }
        }
        if (lane == 0) al[31] = wany ? 1.f : 0.f;
        const uint32_t pbs = pb0 + (s & 1) * (2 * 6 * 32 * 8);
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int nt = 0; nt < 3; ++nt) {
            float p[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) p[e] = (slow && S[r][nt][e] == -INFINITY) ? 0.f : ex2(S[r][nt][e] - m[nt][e & 1]);
            l[nt][0] += p[0] + p[2];
            l[nt][1] += p[1] + p[3];
            const uint32_t x0 = movtrans(pack_f16x2(p[0], p[1])), x1 = movtrans(pack_f16x2(p[2], p[3]));
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(pbs + ((r * 6 + 3 * h + nt) * 32 + lane) * 8), "r"(x0), "r"(x1));
          }
      }
    } else if (s > 0) {
      // ---- PV of stage s - 1 ----
      const uint32_t buf = stage0 + ((s - 1) % NS) * C::STAGE;
      const float* al = al_b + ((s - 1) & 1) * 64;
      // rescale (any QK warp moved its running max)
#pragma unroll
      for (int hw = 0; hw < 2; ++hw)
        if (al[hw * 32 + 31] != 0.f) {
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const float a = al[hw * 32 + nt * 8 + 2 * t + c];
#pragma unroll
              for (int x = 0; x < 2; ++x) o[x][3 * hw + nt][c] *= a, o[x][3 * hw + nt][2 + c] *= a;
            }
        }
      const uint32_t pbs = pb0 + ((s - 1) & 1) * (2 * 6 * 32 * 8);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint2 pf[6];
#pragma unroll
        for (int nt = 0; nt < 6; ++nt) pf[nt] = lds64(pbs + ((r * 6 + nt) * 32 + lane) * 8);
        const int kb = r * 16;
        const int kk[4] = {kb + 2 * t, kb + 2 * t + 1, kb + 2 * t + 8, kb + 2 * t + 9};
        uint32_t f[2][4];  // [mt local][key]: f16x2 (dim 16g+2mt, +1) of key kk[i]
        uint32_t sp01 = 0, sp89 = 0;
        if (dt_prev == DT_FP8) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            // bytes 2 mt .. 2 mt + 3 of the key's 16-byte lane slice (dims 16 g + 4 b .. + 3)
            const uint32_t w = *reinterpret_cast<const uint32_t*>(smraw + (buf - stage0) + SK * 128 + kk[i] * 128 +
                                                                    16 * (g ^ (kk[i] & 7)) + 4 * b);
            f[0][i] = cvt_e4m3x2(w);
            f[1][i] = cvt_e4m3x2(w >> 16);
          }
        } else {
          uint32_t vsb[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t w = lds16(buf + SK * 128 + kk[i] * 64 + 8 * g + 2 * b);  // bytes 2b, 2b+1: mt = 2b, 2b+1
            f[0][i] = cvt_e2m1x2(w);
            f[1][i] = cvt_e2m1x2(w >> 8);
            vsb[i] = lds8(buf + SK * 192 + kk[i] * 8 + g);
          }
          sp01 = e4m3_pair(vsb[0], vsb[1]), sp89 = e4m3_pair(vsb[2], vsb[3]);
        }
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          uint32_t a[4] = {__byte_perm(f[x][0], f[x][1], 0x5410), __byte_perm(f[x][0], f[x][1], 0x7632),
                           __byte_perm(f[x][2], f[x][3], 0x5410), __byte_perm(f[x][2], f[x][3], 0x7632)};
          if (dt_prev != DT_FP8) a[0] = hmul2(a[0], sp01), a[1] = hmul2(a[1], sp01), a[2] = hmul2(a[2], sp89), a[3] = hmul2(a[3], sp89);
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) mma_f32(o[x][nt], a, pf[nt].x, pf[nt].y);
        }
      }
    }
  }
  cp_wait<0>();
  // ---- write the chunk partial directly: m, l from the QK warps, o from the PV warps ----
  float* dst = part + ((long)ci * NKV + kh) * ncols * (2 + HD);
  if (qkw) {
#pragma unroll
    for (int nt = 0; nt < 3; ++nt)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float x = l[nt][c];
        x += __shfl_xor_sync(0xffffffff, x, 4);
        x += __shfl_xor_sync(0xffffffff, x, 8);
        x += __shfl_xor_sync(0xffffffff, x, 16);
        const int col = (3 * h + nt) * 8 + 2 * t + c;
        if (g == 0 && col < ncols) dst[col * (2 + HD)] = m[nt][c], dst[col * (2 + HD) + 1] = x;
      }
  } else {
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
      for (int nt = 0; nt < 6; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int col = nt * 8 + 2 * t + c;
          if (col < ncols) {
            const int mt = 2 * b + x;
            dst[col * (2 + HD) + 2 + 16 * g + 2 * mt] = o[x][nt][c];
            dst[col * (2 + HD) + 2 + 16 * g + 2 * mt + 1] = o[x][nt][2 + c];
          }
        }
  }
}
#define SCANW(NAME, FLAGS, MINB)                                                                              \
  extern "C" __global__ void __launch_bounds__(192, MINB)                                                    \
      NAME(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int nq, int chunk, \
           float* __restrict__ part) {                                                                       \
    scanW_body<FLAGS>(X, q, bias, p0, nq, chunk, part);                                                      \
  }                                                                                                          \
  extern "C" __global__ void NAME##_smem(int* out) { *out = ScanW<FLAGS>::SMEM; }
SCANW(scanw_n6, 0, 2)
SCANW(scanw_n6q, 2, 2)

#define SCANM(NAME, NT, CG, KG, SK, NS, FLAGS, MINB)                                                          \
  extern "C" __global__ void __launch_bounds__(CG * KG * 32, MINB)                                          \
      NAME(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int nq, int chunk, \
           float* __restrict__ part) {                                                                       \
    scanM_body<NT, CG, KG, SK, NS, FLAGS>(X, q, bias, p0, nq, chunk, part);                                  \
  }                                                                                                          \
  extern "C" __global__ void NAME##_smem(int* out) { *out = ScanM<NT, CG, KG, SK, NS, FLAGS>::SMEM; }

// candidate configurations (name: nt, cg, kg, stage keys, stages, flags, min blocks per SM)
// smem = max(NS * SK * 256, NT * 8 * 520) + NT * 2048 + 592; 99 KiB per SM on this card
// flags: 1 = f16-accumulate P.V, 2 = f16-accumulate QK, 4 = split QK accumulators, 8 = decode once + ldmatrix
SCANM(scanm_n1, 1, 1, 4, 64, 3, 0, 3)
SCANM(scanm_n1x, 1, 1, 4, 64, 3, 4, 3)
SCANM(scanm_n2b, 2, 1, 4, 64, 3, 0, 4)
SCANM(scanm_n2x, 2, 1, 4, 64, 3, 4, 4)
SCANM(scanm_n2u, 2, 1, 4, 64, 2, 0, 3)
SCANM(scanm_n2ux, 2, 1, 4, 64, 2, 4, 3)
SCANM(scanm_n3u, 3, 1, 4, 64, 2, 0, 3)
SCANM(scanm_n3ux, 3, 1, 4, 64, 2, 4, 2)
SCANM(scanm_n3uhx, 3, 1, 4, 64, 2, 5, 2)
SCANM(scanm_n3t, 3, 1, 2, 32, 2, 0, 4)
SCANM(scanm_n3tx, 3, 1, 2, 32, 2, 4, 4)
SCANM(scanm_n6th, 6, 2, 2, 32, 2, 1, 2)
SCANM(scanm_n6thx, 6, 2, 2, 32, 2, 5, 2)
SCANM(scanm_n6thq, 6, 2, 2, 32, 2, 3, 2)
SCANM(scanm_n6thqx, 6, 2, 2, 32, 2, 7, 2)
SCANM(scanm_n6sh, 6, 3, 2, 32, 3, 1, 2)
SCANM(scanm_n6shx, 6, 3, 2, 32, 3, 5, 2)
SCANM(scanm_n6shqx, 6, 3, 2, 32, 3, 7, 2)
SCANM(scanm_n6uhx, 6, 3, 4, 64, 2, 5, 1)
SCANM(scanm_n6tq, 6, 2, 2, 32, 2, 2, 2)
SCANM(scanm_n6tqx, 6, 2, 2, 32, 2, 6, 2)
SCANM(scanm_n6sq, 6, 3, 2, 32, 3, 2, 2)
SCANM(scanm_n3uq, 3, 1, 4, 64, 2, 2, 3)
SCANM(scanm_n6d, 6, 2, 2, 32, 2, 8, 2)
SCANM(scanm_n6dx, 6, 2, 2, 32, 2, 12, 2)
SCANM(scanm_n6dq, 6, 2, 2, 32, 2, 10, 2)
SCANM(scanm_n6dh, 6, 2, 2, 32, 2, 9, 2)
SCANM(scanm_n6d3, 6, 3, 2, 32, 2, 8, 2)
SCANM(scanm_n6d3q, 6, 3, 2, 32, 2, 10, 2)
SCANM(scanm_n3d, 3, 1, 4, 64, 2, 8, 2)
SCANM(scanm_n3d2, 3, 1, 2, 32, 2, 8, 4)
SCANM(scanm_n2d, 2, 1, 4, 64, 2, 8, 2)
SCANM(scanm_n6r2, 6, 2, 2, 64, 2, 0, 2)
SCANM(scanm_n6r2q, 6, 2, 2, 64, 2, 2, 2)
SCANM(scanm_n6r2h, 6, 2, 2, 64, 2, 1, 2)
SCANM(scanm_n6r2k1, 6, 2, 1, 32, 2, 0, 4)
SCANM(scanm_n3r2, 3, 1, 2, 64, 2, 0, 3)
SCANM(scanm_n6t, 6, 2, 2, 32, 2, 0, 2)
SCANM(scanm_n6t3, 6, 2, 2, 32, 2, 0, 3)
SCANM(scanm_n6t3q, 6, 2, 2, 32, 2, 2, 3)
SCANM(scanm_n4, 4, 2, 2, 32, 2, 0, 3)
// task verify-row-cost: candidates for 6..12-row verify steps (one column group: K/V decoded once per key)
SCANM(scanm_n3s3, 3, 1, 4, 64, 3, 0, 1)
SCANM(scanm_n4u, 4, 1, 4, 64, 2, 0, 2)
SCANM(scanm_n5u, 5, 1, 4, 64, 2, 0, 2)
SCANM(scanm_n6u, 6, 1, 4, 64, 2, 0, 2)
SCANM(scanm_n4q, 4, 2, 2, 32, 2, 2, 3)
