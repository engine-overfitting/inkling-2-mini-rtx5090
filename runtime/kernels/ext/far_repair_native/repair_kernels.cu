// Far-KV exact repair (task far-repair-native-1m; design R1 in agent-doc/design/model-properties-and-redesign.md).
// Built only with the runtime's non-default Cargo feature `far-repair` (nvcc -cubin -arch=sm_120a -O3).
//
// After the engine's fast global attention for one visit has produced, per query row r and head h,
//   o[r][h][:]  = normalized attention value (fp32),  lse[r][h] = log sum_j exp(s_j)  (natural log),
// using NVFP4 K/V for the far (packed) extents, this pass:
//   1. scores every far key of every packed extent with the NVFP4 K (the same bytes the attention read),
//   2. selects, per (row, query head, extent), the TOPK highest-scoring keys,
//   3. replaces those keys' NVFP4 contribution by the exact FP8 one (original rows staged from the host):
//        d = sum_sel exp(s_new - lse) - exp(s_old - lse),   u = sum_sel exp(s_new - lse) v_new - exp(s_old - lse) v_old
//        o' = (o + u) / (1 + d),   lse' = lse + log1p(d)
//      and recomputes core = bf16(o' * sigmoid(gate) * sigmoid(lse' - sink)) with the attention kernel's formula.
// With TOPK = 0 the output is bit-identical to the unrepaired attention (u = d = 0).
//
// Layouts (serving-engine/docs/kv.md, experiments/kernel_attention/attn_kernels.cu):
//   packed extent e, plane kv: base[e] + (2 stream + kv) * E * 576 + row * 576
//     row = [8 heads][64 B] e2m1 codes (element 2j in the low nibble) + [8 heads][8] e4m3 block scales (16 dims)
//   staged fp8 originals of this visit: staged + ((e * 2 + kv) * E + row) * 1024, row = [8 heads][128] e4m3
// Scores: s = dot(f16(q), K) / sqrt(128) (fp32 accumulate); far keys carry no relative bias (distance >= 1024).
#include <cuda_fp16.h>
#include <stdint.h>

#define NKV 8
#define NH 24
#define HD 128
#define ROWB_FP8 1024
#define ROWB_NV 576
#define DT_NV4 2
#define EROWS 4096
#define MAXK 256
#define UB 8
#define INV_SQRT_HD 0.08838834764831845f

struct Ext {
  const unsigned long long* base;
  const unsigned char* dtype;
  int E;
  int stream;
  int S;
};

__device__ __forceinline__ float e4m3f(uint32_t byte) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)(byte & 0xff)));
  return __half2float(__ushort_as_half((uint16_t)(r & 0xffff)));
}
__device__ __forceinline__ float e2m1f(uint32_t nib) {
  // exact e2m1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} without a local-memory table
  const uint32_t m = nib & 7u;
  const uint32_t bits = m < 2u ? (m ? 0x3f000000u : 0u) : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
  return __uint_as_float(bits | ((nib & 8u) << 28));
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {  // RNE, as attn_kernels.cu
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ unsigned okey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// dynamic smem: sc[3][EROWS] f32 | qs[3][HD] f32 | hist[256] u32 | sel[3][MAXK] i32 | red[8][3][HD+2] f32 | misc
// grid (nsplit, 8 kv heads, T rows), block 256
extern "C" __global__ void __launch_bounds__(256) far_repair_partial(
    Ext X, const uint8_t* __restrict__ staged, int nfar, const uint16_t* __restrict__ q,
    const float* __restrict__ lse, int T, int nsplit, int topk, int mode, float* __restrict__ part,
    unsigned* __restrict__ status) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* sc = reinterpret_cast<float*>(smem);
  float* qs = sc + 3 * EROWS;
  unsigned* hist = reinterpret_cast<unsigned*>(qs + 3 * HD);
  int* sel = reinterpret_cast<int*>(hist + 256);
  float* red = reinterpret_cast<float*>(sel + 3 * MAXK);
  __shared__ unsigned s_bin, s_need, s_prefix;
  const int split = blockIdx.x, kh = blockIdx.y, r = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = X.E;
  // q rounded to f16 exactly as the attention kernels do
  for (int i = tid; i < 3 * HD; i += 256) {
    const int h = kh * 3 + i / HD, d = i % HD;
    qs[i] = __half2float(__float2half_rn(bf2f(q[((long)r * NH + h) * HD + d])));
  }
  float L[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) L[j] = lse[r * NH + kh * 3 + j];
  float dd[3] = {0.f, 0.f, 0.f}, uu[3][4] = {};
  __syncthreads();
  if (E != EROWS && tid == 0) atomicOr(status, 1u);
  for (int e = split; e < nfar && topk > 0; e += nsplit) {
    if (X.dtype[e] != DT_NV4) { if (tid == 0) atomicOr(status, 2u); continue; }
    const uint8_t* kp = reinterpret_cast<const uint8_t*>(X.base[e]) + (long)(2 * X.stream + 0) * E * ROWB_NV;
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(X.base[e]) + (long)(2 * X.stream + 1) * E * ROWB_NV;
    const uint8_t* kf = staged + ((long)e * 2 + 0) * E * ROWB_FP8;
    const uint8_t* vf = staged + ((long)e * 2 + 1) * E * ROWB_FP8;
    // ---- 1. NVFP4 scores of all keys, 3 query heads ----
    for (int j = tid; j < EROWS; j += 256) {
      const uint8_t* row = kp + (long)j * ROWB_NV;
      const uint4 c4[4] = {*reinterpret_cast<const uint4*>(row + kh * 64), *reinterpret_cast<const uint4*>(row + kh * 64 + 16),
                           *reinterpret_cast<const uint4*>(row + kh * 64 + 32), *reinterpret_cast<const uint4*>(row + kh * 64 + 48)};
      const uint2 s2 = *reinterpret_cast<const uint2*>(row + 512 + kh * 8);
      const uint32_t* cw = reinterpret_cast<const uint32_t*>(c4);
      float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const float s = e4m3f(b < 4 ? (s2.x >> (8 * b)) : (s2.y >> (8 * (b - 4))));
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          const uint32_t word = cw[2 * b + w];
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            const int d = 16 * b + 8 * w + n;
            const float kv = e2m1f(word >> (4 * n)) * s;
            a0 = fmaf(qs[d], kv, a0), a1 = fmaf(qs[HD + d], kv, a1), a2 = fmaf(qs[2 * HD + d], kv, a2);
          }
        }
      }
      sc[j] = a0 * INV_SQRT_HD, sc[EROWS + j] = a1 * INV_SQRT_HD, sc[2 * EROWS + j] = a2 * INV_SQRT_HD;
    }
    __syncthreads();
    // ---- 2. exact top-k per head (radix select on order-preserving keys, ties to the lowest index) ----
    for (int h3 = 0; h3 < 3; ++h3) {
      const float* S = sc + h3 * EROWS;
      unsigned prefix = 0, mask = 0, need = (unsigned)topk;
      for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j < EROWS; j += 256) {
          const unsigned k = okey(S[j]);
          if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
          unsigned cum = 0;
          int b = 255;
          for (; b > 0; --b) {
            if (cum + hist[b] >= need) break;
            cum += hist[b];
          }
          s_bin = (unsigned)b, s_need = need - cum;
        }
        __syncthreads();
        prefix |= s_bin << shift, mask |= 255u << shift, need = s_need;
        __syncthreads();
      }
      // prefix = key of the topk-th largest score; take every key above it and the first `need` equal ones
      if (warp == 0) {
        unsigned count = 0, ties = need;
        for (int c = 0; c < EROWS / 32; ++c) {
          const int j = c * 32 + lane;
          const unsigned k = okey(S[j]);
          const bool eq = k == prefix;
          const unsigned eqm = __ballot_sync(0xffffffffu, eq);
          const unsigned rank = __popc(eqm & ((1u << lane) - 1u));
          const bool take = k > prefix || (eq && rank < ties);
          const unsigned tm = __ballot_sync(0xffffffffu, take);
          if (take) sel[h3 * MAXK + count + __popc(tm & ((1u << lane) - 1u))] = j;
          count += __popc(tm);
          ties -= min(ties, (unsigned)__popc(eqm));
        }
        if (lane == 0) s_prefix = count;
      }
      __syncthreads();
      if (tid == 0 && s_prefix != (unsigned)topk) atomicOr(status, 4u);
      __syncthreads();
    }
    // ---- 3. contribution changes of the selected keys (warp per key, lane per 4 dims) ----
    for (int h3 = 0; h3 < 3; ++h3) {
      for (int i = warp; i < topk; i += 8) {
        const int j = sel[h3 * MAXK + i];
        const float* qh = qs + h3 * HD;
        const int d0 = 4 * lane;
        float kn[4], vn[4], vo[4];
        // V old (NVFP4): 4 codes = 2 bytes at kh*64 + 2*lane, scale of block d0/16
        {
          const uint8_t* row = vp + (long)j * ROWB_NV;
          const uint32_t c = row[kh * 64 + 2 * lane] | ((uint32_t)row[kh * 64 + 2 * lane + 1] << 8);
          const float s = e4m3f(row[512 + kh * 8 + d0 / 16]);
#pragma unroll
          for (int n = 0; n < 4; ++n) vo[n] = e2m1f(c >> (4 * n)) * s;
        }
        if (mode == 1) {  // null repair: "new" = the same NVFP4 rows, scored through this lane-split path
          const uint8_t* row = kp + (long)j * ROWB_NV;
          const uint32_t c = row[kh * 64 + 2 * lane] | ((uint32_t)row[kh * 64 + 2 * lane + 1] << 8);
          const float s = e4m3f(row[512 + kh * 8 + d0 / 16]);
#pragma unroll
          for (int n = 0; n < 4; ++n) kn[n] = e2m1f(c >> (4 * n)) * s, vn[n] = vo[n];
        } else {
          const uint32_t kw = *reinterpret_cast<const uint32_t*>(kf + (long)j * ROWB_FP8 + kh * HD + d0);
          const uint32_t vw = *reinterpret_cast<const uint32_t*>(vf + (long)j * ROWB_FP8 + kh * HD + d0);
#pragma unroll
          for (int n = 0; n < 4; ++n) kn[n] = e4m3f(kw >> (8 * n)), vn[n] = e4m3f(vw >> (8 * n));
        }
        float a = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) a = fmaf(qh[d0 + n], kn[n], a);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        const float s_new = a * INV_SQRT_HD, s_old = sc[h3 * EROWS + j];
        const float wn = expf(s_new - L[h3]), wo = expf(s_old - L[h3]);
        dd[h3] += wn - wo;
#pragma unroll
        for (int n = 0; n < 4; ++n) uu[h3][n] += wn * vn[n] - wo * vo[n];
      }
    }
    __syncthreads();  // sc / sel are rewritten by the next extent
  }
  // ---- block reduction in warp order (deterministic), one partial per (split, row, head) ----
  for (int h3 = 0; h3 < 3; ++h3) {
    float* R = red + ((long)warp * 3 + h3) * (HD + 2);
#pragma unroll
    for (int n = 0; n < 4; ++n) R[2 + 4 * lane + n] = uu[h3][n];
    if (lane == 0) R[0] = dd[h3], R[1] = 0.f;
  }
  __syncthreads();
  for (int i = tid; i < 3 * (HD + 2); i += 256) {
    const int h3 = i / (HD + 2), c = i % (HD + 2);
    float acc = 0.f;
    for (int w = 0; w < 8; ++w) acc += red[((long)w * 3 + h3) * (HD + 2) + c];
    part[(((long)split * T + r) * NH + kh * 3 + h3) * (HD + 2) + c] = acc;
  }
}

// grid (T, 24), block 128. Folds the split partials in order and rewrites o, lse and core.
extern "C" __global__ void far_repair_finalize(const float* __restrict__ part, int nsplit, int T,
                                               const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink,
                                               float* __restrict__ o, float* __restrict__ lse, uint16_t* __restrict__ core,
                                               float* __restrict__ stats /* [T][24][2]: d, |u|/|o| */) {
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  float D = 0.f, U = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    const float* P = part + (((long)s * T + r) * NH + h) * (HD + 2);
    D += P[0], U += P[2 + d];
  }
  const long ix = (long)r * NH * HD + h * HD + d;
  const float L = lse[r * NH + h];
  const float on = (o[ix] + U) / (1.f + D);
  const float L2 = L + log1pf(D);
  const float g = __uint_as_float((uint32_t)gate[ix] << 16);
  const float sk = __uint_as_float((uint32_t)sink[r * NH + h] << 16);
  const float sg = 1.f / (1.f + __expf(-g)), ss = 1.f / (1.f + __expf(-(L2 - sk)));
  core[ix] = f2bf(on * sg * ss);
  o[ix] = on;
  __syncthreads();
  if (d == 0) {
    lse[r * NH + h] = L2;
    if (stats) stats[(r * NH + h) * 2] = D;
  }
}

// =====================================================================================================
// Hot-region repair (task far-repair-hot-region; design Decision 1 in model-properties-and-redesign.md §5).
//
// far_repair_partial2 computes exactly what far_repair_partial computes (same score arithmetic, same
// selection rule, same accumulation order, so the partials are bit-identical in mode 0), but:
//   - grid (8 kv heads, nsplit, T): the 8 blocks of one extent run together and share L2 sectors,
//   - NVFP4 codes are decoded two at a time with cvt.rn.f16x2.e2m1x2 (exact, same products),
//   - the three heads' radix selects run together, with warp-aggregated histogram atomics and a
//     parallel bin search (the old kernel had one thread walk 256 bins per pass and head),
//   - mode 2 ("hot") takes the exact FP8 rows only from the GPU hot region:
//       plane p = stream * 8 + kv head; far row r = extent * 4096 + key;
//       slot = slot_of[p][r] (-1: not resident). A resident row is repaired and its LRU stamp set to
//       `step`; a missing row keeps its NVFP4 contribution and is marked in the request bitmap, from
//       which hot_compact / hot_victims / hot_insert promote it between steps.
//   - repair is limited to extents < elim (validation only; INT_MAX otherwise).
// Hot row layout: hot.kv + (p * C + slot) * 256 = [128 B K e4m3][128 B V e4m3] of that kv head.
// =====================================================================================================
struct Hot {
  unsigned char* kv;
  int* slot_of;      // [64][R]
  unsigned* stamp;   // [total_slots]
  unsigned* req;     // [64][R/32] rows that missed this step
  unsigned* sel;     // [64][R/32] rows selected this step (any head)
  float* stats;      // [64][4]: hit pairs, missed pairs, hit NVFP4 mass, missed NVFP4 mass (pairs = (head, key))
  const int* plane_off; // [65] prefix sum of per-plane hot capacities
  int C;
  int R;
  int step;
  int elim;
  int phase;  // timing only: 1 = stop after scoring, 2 = stop after selection (outputs then wrong)
  int pad_;
};

__device__ __forceinline__ float2 e2m1x2f(uint32_t byte) {
  uint32_t r;
  asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(r) : "r"(byte & 0xffu));
  const __half2 h = *reinterpret_cast<const __half2*>(&r);
  return make_float2(__low2float(h), __high2float(h));
}

// dynamic smem: sc[3][EROWS] f32 | qs[3][HD] f32 | hist[3][256] u32 | sel[3][MAXK] i32 ; red aliases sc
extern "C" __global__ void __launch_bounds__(256) far_repair_partial2(
    Ext X, const uint8_t* __restrict__ staged, Hot H, int e0, int nfar, const uint16_t* __restrict__ q,
    const float* __restrict__ lse, int T, int nsplit, int topk, int mode, float* __restrict__ part,
    unsigned* __restrict__ status) {
  extern __shared__ __align__(16) unsigned char smem[];
  float* sc = reinterpret_cast<float*>(smem);
  float* qs = sc + 3 * EROWS;
  unsigned* hist = reinterpret_cast<unsigned*>(qs + 3 * HD);
  int* sel = reinterpret_cast<int*>(hist + 3 * 256);
  float* red = sc;  // used only after the extent loop
  __shared__ unsigned s_bin[3], s_need[3], s_cnt[3];
  const int kh = blockIdx.x, split = blockIdx.y, r = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = X.E;
  const int p = X.stream * NKV + kh;
  for (int i = tid; i < 3 * HD; i += 256) {
    const int h = kh * 3 + i / HD, d = i % HD;
    qs[i] = __half2float(__float2half_rn(bf2f(q[((long)r * NH + h) * HD + d])));
  }
  float L[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) L[j] = lse[r * NH + kh * 3 + j];
  float dd[3] = {0.f, 0.f, 0.f}, uu[3][4] = {};
  float st_hit = 0.f, st_miss = 0.f, st_mhit = 0.f, st_mmiss = 0.f;
  __syncthreads();
  if (E != EROWS && tid == 0) atomicOr(status, 1u);
  // extents [e0, nfar): e0 > 0 when the staged FP8 originals are streamed through a bounded buffer in chunks
  // (staged then points e0 extents before the buffer; only extents of the chunk are dereferenced)
  for (int e = e0 + split; e < nfar && topk > 0; e += nsplit) {
    if (X.dtype[e] != DT_NV4) { if (tid == 0) atomicOr(status, 2u); continue; }
    const uint8_t* kp = reinterpret_cast<const uint8_t*>(X.base[e]) + (long)(2 * X.stream + 0) * E * ROWB_NV;
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(X.base[e]) + (long)(2 * X.stream + 1) * E * ROWB_NV;
    const uint8_t* kf = staged + ((long)e * 2 + 0) * E * ROWB_FP8;
    const uint8_t* vf = staged + ((long)e * 2 + 1) * E * ROWB_FP8;
    // ---- 1. NVFP4 scores (same products and fp32 FMA order as far_repair_partial) ----
    // The first radix pass (top 8 key bits) is histogrammed here, while the scores are in registers.
    for (int i = tid; i < 3 * 256; i += 256) hist[i] = 0;
    __syncthreads();
    for (int j = tid; j < EROWS; j += 256) {
      const uint8_t* row = kp + (long)j * ROWB_NV;
      const uint4 c4[4] = {*reinterpret_cast<const uint4*>(row + kh * 64), *reinterpret_cast<const uint4*>(row + kh * 64 + 16),
                           *reinterpret_cast<const uint4*>(row + kh * 64 + 32), *reinterpret_cast<const uint4*>(row + kh * 64 + 48)};
      const uint2 s2 = *reinterpret_cast<const uint2*>(row + 512 + kh * 8);
      const uint32_t* cw = reinterpret_cast<const uint32_t*>(c4);
      float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const float s = e4m3f(b < 4 ? (s2.x >> (8 * b)) : (s2.y >> (8 * (b - 4))));
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          const uint32_t word = cw[2 * b + w];
#pragma unroll
          for (int n = 0; n < 8; n += 2) {
            const int d = 16 * b + 8 * w + n;
            const float2 f = e2m1x2f(word >> (4 * n));
            const float k0 = f.x * s, k1 = f.y * s;
            a0 = fmaf(qs[d], k0, a0), a1 = fmaf(qs[HD + d], k0, a1), a2 = fmaf(qs[2 * HD + d], k0, a2);
            a0 = fmaf(qs[d + 1], k1, a0), a1 = fmaf(qs[HD + d + 1], k1, a1), a2 = fmaf(qs[2 * HD + d + 1], k1, a2);
          }
        }
      }
      const float sv[3] = {a0 * INV_SQRT_HD, a1 * INV_SQRT_HD, a2 * INV_SQRT_HD};
#pragma unroll
      for (int h3 = 0; h3 < 3; ++h3) {
        sc[h3 * EROWS + j] = sv[h3];
        const unsigned bin = okey(sv[h3]) >> 24;  // EROWS is a multiple of 256: the whole warp is here
        const unsigned grp = __match_any_sync(0xffffffffu, bin);
        if (lane == __ffs(grp) - 1) atomicAdd(&hist[h3 * 256 + bin], (unsigned)__popc(grp));
      }
    }
    if (H.phase == 1) { __syncthreads(); continue; }
    // ---- 2. exact top-k per head, three heads at once (same rule: radix select, ties to the lowest index) ----
    unsigned prefix[3] = {0u, 0u, 0u}, need[3] = {(unsigned)topk, (unsigned)topk, (unsigned)topk}, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (shift != 24) {  // pass 24 was histogrammed during scoring
      for (int i = tid; i < 3 * 256; i += 256) hist[i] = 0;
      __syncthreads();
      for (int j = tid; j < EROWS; j += 256) {
#pragma unroll
        for (int h3 = 0; h3 < 3; ++h3) {
          const unsigned k = okey(sc[h3 * EROWS + j]);
          const bool in = (k & mask) == prefix[h3];
          const unsigned bin = in ? ((k >> shift) & 255u) : 0xffffffffu;
          const unsigned grp = __match_any_sync(0xffffffffu, bin);
          if (in && lane == __ffs(grp) - 1) atomicAdd(&hist[h3 * 256 + bin], (unsigned)__popc(grp));
        }
      }
      }
      __syncthreads();
      if (warp < 3) {  // warp h3 finds the bin where the count from the top reaches need[h3]
        const int h3 = warp;
        unsigned c[8], s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = hist[h3 * 256 + 255 - 8 * lane - i], s += c[i];
        unsigned inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const unsigned v = __shfl_up_sync(0xffffffffu, inc, o);
          if (lane >= o) inc += v;
        }
        unsigned cum = inc - s;
        const unsigned nd = need[h3];
        if (cum < nd && inc >= nd) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (cum + c[i] >= nd) { s_bin[h3] = 255u - 8u * lane - i; s_need[h3] = nd - cum; break; }
            cum += c[i];
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int h3 = 0; h3 < 3; ++h3) prefix[h3] |= s_bin[h3] << shift, need[h3] = s_need[h3];
      mask |= 255u << shift;
      __syncthreads();
    }
    if (warp < 3) {
      const int h3 = warp;
      const float* S = sc + h3 * EROWS;
      unsigned count = 0, ties = need[h3];
      for (int c = 0; c < EROWS / 32; ++c) {
        const int j = c * 32 + lane;
        const unsigned k = okey(S[j]);
        const bool eq = k == prefix[h3];
        const unsigned eqm = __ballot_sync(0xffffffffu, eq);
        const unsigned rank = __popc(eqm & ((1u << lane) - 1u));
        const bool take = k > prefix[h3] || (eq && rank < ties);
        const unsigned tm = __ballot_sync(0xffffffffu, take);
        if (take) sel[h3 * MAXK + count + __popc(tm & ((1u << lane) - 1u))] = j;
        count += __popc(tm);
        ties -= min(ties, (unsigned)__popc(eqm));
      }
      if (lane == 0) s_cnt[h3] = count;
    }
    __syncthreads();
    if (tid == 0 && (s_cnt[0] != (unsigned)topk || s_cnt[1] != (unsigned)topk || s_cnt[2] != (unsigned)topk)) atomicOr(status, 4u);
    // ---- 3. contribution changes of the selected keys (warp per key, lane per 4 dims) ----
    // Items it = h3 * topk + i; warp w takes it = w, w + 8, ... in ascending order, which (topk a
    // multiple of 8) is the old kernel's per-head key order. Loads of UB items are issued before any of
    // them is used (the old loop waited on three dependent DRAM loads per key).
    if (e < H.elim && H.phase != 2) {
      const int nit = 3 * topk, d0 = 4 * lane;
      for (int b0 = warp; b0 < nit; b0 += 8 * UB) {
        int js[UB], hs[UB], slot[UB];
        uint32_t vc[UB], vsb[UB], kw[UB], vw[UB];
#pragma unroll
        for (int u = 0; u < UB; ++u) {
          const int it = b0 + 8 * u;
          hs[u] = it < nit ? it / topk : 0;
          js[u] = it < nit ? sel[hs[u] * MAXK + it % topk] : 0;
          const uint8_t* row = vp + (long)js[u] * ROWB_NV;
          vc[u] = row[kh * 64 + 2 * lane] | ((uint32_t)row[kh * 64 + 2 * lane + 1] << 8);
          vsb[u] = row[512 + kh * 8 + d0 / 16];
          slot[u] = 0;
          if (mode == 2) slot[u] = H.slot_of[(long)p * H.R + (long)e * EROWS + js[u]];
        }
#pragma unroll
        for (int u = 0; u < UB; ++u) {
          if (mode == 1) {
            const uint8_t* row = kp + (long)js[u] * ROWB_NV;
            kw[u] = row[kh * 64 + 2 * lane] | ((uint32_t)row[kh * 64 + 2 * lane + 1] << 8);
            vw[u] = row[512 + kh * 8 + d0 / 16];
          } else if (mode == 2) {
            kw[u] = vw[u] = 0;
            if (slot[u] >= 0) {
              const long pbase = H.plane_off ? (long)H.plane_off[p] : (long)p * H.C;
              const uint8_t* kr = H.kv + (pbase + slot[u]) * 256;
              kw[u] = *reinterpret_cast<const uint32_t*>(kr + d0);
              vw[u] = *reinterpret_cast<const uint32_t*>(kr + 128 + d0);
            }
          } else {
            kw[u] = *reinterpret_cast<const uint32_t*>(kf + (long)js[u] * ROWB_FP8 + kh * HD + d0);
            vw[u] = *reinterpret_cast<const uint32_t*>(vf + (long)js[u] * ROWB_FP8 + kh * HD + d0);
          }
        }
#pragma unroll
        for (int u = 0; u < UB; ++u) {
          if (b0 + 8 * u >= nit) break;
          const int h3 = hs[u], j = js[u];
          const float s_old = sc[h3 * EROWS + j];
          float kn[4], vn[4], vo[4];
          const float vscale = e4m3f(vsb[u]);
#pragma unroll
          for (int n = 0; n < 4; ++n) vo[n] = e2m1f(vc[u] >> (4 * n)) * vscale;
          if (mode == 1) {
            const float s = e4m3f(vw[u]);
#pragma unroll
            for (int n = 0; n < 4; ++n) kn[n] = e2m1f(kw[u] >> (4 * n)) * s, vn[n] = vo[n];
          } else {
            if (mode == 2) {
              const long row = (long)e * EROWS + j;
              const unsigned bit = 1u << (row & 31);
              if (lane == 0) atomicOr(&H.sel[(long)p * (H.R / 32) + row / 32], bit);
              const float wo = expf(s_old - (h3 == 0 ? L[0] : h3 == 1 ? L[1] : L[2]));
              if (slot[u] < 0) {
                if (lane == 0) { atomicOr(&H.req[(long)p * (H.R / 32) + row / 32], bit); st_miss += 1.f, st_mmiss += wo; }
                continue;
              }
              const long pbase = H.plane_off ? (long)H.plane_off[p] : (long)p * H.C;
              if (lane == 0) { H.stamp[pbase + slot[u]] = (unsigned)H.step; st_hit += 1.f, st_mhit += wo; }
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) kn[n] = e4m3f(kw[u] >> (8 * n)), vn[n] = e4m3f(vw[u] >> (8 * n));
          }
          const float* qh = qs + h3 * HD;
          float a = 0.f;
#pragma unroll
          for (int n = 0; n < 4; ++n) a = fmaf(qh[d0 + n], kn[n], a);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
          const float s_new = a * INV_SQRT_HD;
          const float Lh = h3 == 0 ? L[0] : h3 == 1 ? L[1] : L[2];
          const float wn = expf(s_new - Lh), wo = expf(s_old - Lh);
          // constant indices keep dd / uu in registers
#define ACC(HH) { dd[HH] += wn - wo; _Pragma("unroll") for (int n = 0; n < 4; ++n) uu[HH][n] += wn * vn[n] - wo * vo[n]; }
          if (h3 == 0) ACC(0) else if (h3 == 1) ACC(1) else ACC(2)
#undef ACC
        }
      }
    }
    __syncthreads();  // sc / sel are rewritten by the next extent
  }
  if (mode == 2 && lane == 0 && (st_hit + st_miss) > 0.f) {
    atomicAdd(&H.stats[p * 4 + 0], st_hit), atomicAdd(&H.stats[p * 4 + 1], st_miss);
    atomicAdd(&H.stats[p * 4 + 2], st_mhit), atomicAdd(&H.stats[p * 4 + 3], st_mmiss);
  }
  // ---- block reduction in warp order (deterministic), one partial per (split, row, head) ----
  for (int h3 = 0; h3 < 3; ++h3) {
    float* R = red + ((long)warp * 3 + h3) * (HD + 2);
#pragma unroll
    for (int n = 0; n < 4; ++n) R[2 + 4 * lane + n] = uu[h3][n];
    if (lane == 0) R[0] = dd[h3], R[1] = 0.f;
  }
  __syncthreads();
  for (int i = tid; i < 3 * (HD + 2); i += 256) {
    const int h3 = i / (HD + 2), c = i % (HD + 2);
    float acc = 0.f;
    for (int w = 0; w < 8; ++w) acc += red[((long)w * 3 + h3) * (HD + 2) + c];
    part[(((long)split * T + r) * NH + kh * 3 + h3) * (HD + 2) + c] = acc;
  }
}

// ---- block-wide exclusive scan for 1024 threads; returns the prefix, writes the total to *total ----
__device__ unsigned block_scan1024(unsigned v, unsigned* tmp /*33*/, unsigned* total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned t = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += t;
  }
  if (lane == 31) tmp[warp] = inc;
  __syncthreads();
  if (warp == 0) {
    const unsigned w = tmp[lane];
    unsigned wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned t = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += t;
    }
    tmp[lane] = wi - w;
    if (lane == 31) tmp[32] = wi;
  }
  __syncthreads();
  const unsigned res = tmp[warp] + inc - v;
  *total = tmp[32];
  __syncthreads();
  return res;
}

// grid (64 planes), block 1024. Lists this step's non-resident missed rows of each plane in row order
// (at most plane_cap[p]), counts the distinct selected rows, and clears both bitmaps.
// Filters out rows already resident in slot_of (async 2-step lag can re-request a row that just got inserted).
// counts[p] = {selected, missed, listed, 0}.
extern "C" __global__ void __launch_bounds__(1024) hot_compact(unsigned* req, unsigned* sel, const int* slot_of,
                                                                int W, int R, const int* plane_off,
                                                                const int* plane_cap, int* miss, int* counts) {
  __shared__ unsigned tmp[33];
  const int p = blockIdx.x, tid = threadIdx.x;
  const int cap = plane_cap[p];
  const long pbase = (long)plane_off[p];
  unsigned* rq = req + (long)p * W;
  unsigned* sl = sel + (long)p * W;
  const int* so = slot_of + (long)p * R;
  const int w0 = (int)((long)W * tid / 1024), w1 = (int)((long)W * (tid + 1) / 1024);
  unsigned cnt = 0, scnt = 0;
  for (int w = w0; w < w1; ++w) {
    unsigned x = rq[w], live = 0;
    while (x) {
      const int b = __ffs(x) - 1;
      x &= x - 1;
      const int row = w * 32 + b;
      if (row < R && so[row] < 0) live |= (1u << b);
    }
    rq[w] = live;
    cnt += __popc(live), scnt += __popc(sl[w]);
  }
  unsigned total, stotal;
  unsigned pos = block_scan1024(cnt, tmp, &total);
  block_scan1024(scnt, tmp, &stotal);
  for (int w = w0; w < w1; ++w) {
    unsigned x = rq[w];
    while (x) {
      const int b = __ffs(x) - 1;
      x &= x - 1;
      if (pos < (unsigned)cap) miss[pbase + pos] = w * 32 + b;
      ++pos;
    }
    rq[w] = 0, sl[w] = 0;
  }
  if (tid == 0) {
    counts[p * 4 + 0] = (int)stotal, counts[p * 4 + 1] = (int)total;
    counts[p * 4 + 2] = (int)min(total, (unsigned)cap), counts[p * 4 + 3] = 0;
  }
}

// grid (64 planes), block 1024, smem 4096 u32. Chooses counts[p][2] victim slots: free slots first, then
// exact LRU over the used slots (smallest stamp, ties to the lowest slot). Stamps must be < 4096.
extern "C" __global__ void __launch_bounds__(1024) hot_victims(const int* counts, int* n_used,
                                                                const unsigned* stamp, const int* plane_off,
                                                                const int* plane_cap, int* victims,
                                                                unsigned* status) {
  __shared__ unsigned hist[4096];
  __shared__ unsigned tmp[33];
  __shared__ unsigned s_tau, s_lt;
  const int p = blockIdx.x, tid = threadIdx.x;
  const int C = plane_cap[p];
  const long pbase = (long)plane_off[p];
  const int need = counts[p * 4 + 2];
  const int U = n_used[p];
  const int f = min(need, C - U);
  for (int i = tid; i < f; i += 1024) victims[pbase + i] = U + i;
  const int need2 = need - f;
  if (need2 > 0) {
    const unsigned* st = stamp + pbase;
    for (int i = tid; i < 4096; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int s = tid; s < U; s += 1024) {
      const unsigned v = st[s];
      if (v >= 4096u) { atomicOr(status, 8u); continue; }
      atomicAdd(&hist[v], 1u);
    }
    __syncthreads();
    unsigned loc = 0;
    for (int i = 0; i < 4; ++i) loc += hist[tid * 4 + i];
    unsigned tot;
    unsigned cum = block_scan1024(loc, tmp, &tot);
    if (cum < (unsigned)need2 && cum + loc >= (unsigned)need2) {
      for (int i = 0; i < 4; ++i) {
        if (cum + hist[tid * 4 + i] >= (unsigned)need2) { s_tau = tid * 4 + i; s_lt = cum; break; }
        cum += hist[tid * 4 + i];
      }
    }
    __syncthreads();
    const unsigned tau = s_tau, eq_take = (unsigned)need2 - s_lt;
    const int s0 = (int)((long)U * tid / 1024), s1 = (int)((long)U * (tid + 1) / 1024);
    unsigned ltc = 0, eqc = 0;
    for (int s = s0; s < s1; ++s) { const unsigned v = st[s]; ltc += v < tau; eqc += v == tau; }
    unsigned t2;
    const unsigned eq_pre = block_scan1024(eqc, tmp, &t2);
    const unsigned take_eq = eq_pre >= eq_take ? 0u : min(eqc, eq_take - eq_pre);
    unsigned pos = block_scan1024(ltc + take_eq, tmp, &t2);
    unsigned left = take_eq;
    for (int s = s0; s < s1; ++s) {
      const unsigned v = st[s];
      if (v < tau || (v == tau && left > 0)) {
        if (v == tau) --left;
        victims[pbase + f + pos++] = s;
      }
    }
  }
  if (tid == 0) n_used[p] = U + f;
}

// grid (ceil(n/8)), block 256: warp per promoted row g in [g0, g1) of the concatenated plane lists.
// off[64+1] = start of each plane in the concatenation. staged row (g - g0) = [K 128 B][V 128 B].
extern "C" __global__ void __launch_bounds__(256) hot_insert(const int* miss, const int* victims, const int* off,
                                                              int g0, int g1, const int* plane_off, int R, int* slot_of,
                                                              int* row_of, unsigned* stamp, uint8_t* kv,
                                                              const uint8_t* staged, int step) {
  const int lane = threadIdx.x & 31;
  const int g = g0 + blockIdx.x * 8 + (threadIdx.x >> 5);
  if (g >= g1) return;
  int lo = 0, hi = 64;  // largest p with off[p] <= g
  while (hi - lo > 1) { const int m = (lo + hi) / 2; if (off[m] <= g) lo = m; else hi = m; }
  const int p = lo, i = g - off[p];
  const long pbase = (long)plane_off[p];
  const int v = victims[pbase + i];
  const int nr = miss[pbase + i];
  const int cur = slot_of[(long)p * R + nr];
  if (cur >= 0) {
    // Defense in depth: row is already resident; refresh its stamp without creating a zombie slot.
    if (lane == 0) stamp[pbase + cur] = (unsigned)step;
    return;
  }
  if (lane == 0) {
    const int old = row_of[pbase + v];
    if (old >= 0 && slot_of[(long)p * R + old] == v) slot_of[(long)p * R + old] = -1;
    slot_of[(long)p * R + nr] = v;
    row_of[pbase + v] = nr;
    stamp[pbase + v] = (unsigned)step;
  }
  const uint2 x = *reinterpret_cast<const uint2*>(staged + (long)(g - g0) * 256 + lane * 8);
  *reinterpret_cast<uint2*>(kv + (pbase + v) * 256 + lane * 8) = x;
}
