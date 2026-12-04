// Decode-step kernels for the bandwidth benchmark (task kernel-bandwidth-bench).
// Built with nvcc -cubin -arch=sm_120a; loaded and launched by bench.c through the CUDA driver API.
//
// Reuses the proven SM120 helpers of the toolchain spike (block-scaled mma, e2m1/e4m3 converters).
#include "../kernel_toolchain/kernels.cu"

#include <cuda_bf16.h>

// ============================================================================================
// small helpers
// ============================================================================================
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
// block-wide reduction, blockDim.x <= 1024; red must hold 32 floats
__device__ __forceinline__ float block_reduce(float v, float* red, bool is_max) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = is_max ? warp_max(v) : warp_sum(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float r = lane < nw ? red[lane] : (is_max ? 0.f : 0.f);
  r = is_max ? warp_max(r) : warp_sum(r);
  return r;
}
__device__ __forceinline__ void bf16x8_to_f32(uint4 u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
  uint16_t r;
  asm("{\n .reg .b8 b;\n cvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n cvt.u16.u8 %0, b;\n}" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint8_t)r;
}
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
  return (uint8_t)(r & 0xff);
}

// ============================================================================================
// 1) bf16 GEMV, B tokens: y[b, n] = sum_k W[n, k] * x[b, k]     (W row-major [N, K] bf16, x bf16)
//    One warp per row, grid-stride over rows, x staged in shared memory.
//    Each lane issues K/256 independent 16-byte streaming loads per row.
// ============================================================================================
template <int B, int K>
__device__ __forceinline__ void gemv_row(const uint4* __restrict__ wr, const __nv_bfloat16* xs, int lane, float (&acc)[B]) {
  constexpr int PER = K / 256;
  uint4 w[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) w[i] = __ldcs(wr + lane + 32 * i);
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    float wf[8];
    bf16x8_to_f32(w[i], wf);
    const int k = (lane + 32 * i) * 8;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float xf[8];
      bf16x8_to_f32(*reinterpret_cast<const uint4*>(xs + b * K + k), xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[b] = fmaf(wf[j], xf[j], acc[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = warp_sum(acc[b]);
}

template <int B, int K>
__device__ __forceinline__ void stage_x(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* xs) {
  for (int i = threadIdx.x; i < B * K / 8; i += blockDim.x)
    reinterpret_cast<uint4*>(xs)[i] = reinterpret_cast<const uint4*>(x)[i];
  __syncthreads();
}

template <int B, int K>
__device__ __forceinline__ void gemv_body(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                          float* __restrict__ y, int N) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  stage_x<B, K>(x, xs);
  const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  for (int row = blockIdx.x * warps + (threadIdx.x >> 5); row < N; row += gridDim.x * warps) {
    float acc[B];
    gemv_row<B, K>(reinterpret_cast<const uint4*>(W + (size_t)row * K), xs, lane, acc);
    if (lane == 0)
#pragma unroll
      for (int b = 0; b < B; ++b) y[(size_t)b * N + row] = acc[b];
  }
}

#define GEMV(B, K)                                                                                          \
  extern "C" __global__ void __launch_bounds__(256) gemv_bf16_b##B##_k##K(                                 \
      const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int N) { \
    gemv_body<B, K>(W, x, y, N);                                                                            \
  }
GEMV(1, 2304)
GEMV(1, 3072)
GEMV(8, 2304)
GEMV(8, 3072)

// ============================================================================================
// 2) NVFP4 grouped GEMV ("gather-GEMV") on the block-scaled tensor cores, mma m16n8k64.
//    Weights are REPACKED once at load time into mma-fragment order so that each lane issues one
//    coalesced 16-byte load per (16-row tile, k64 step):
//       Wp [E][N/16][K/64][32 lanes] uint4 = {a0, a1, a2, a3} of that lane
//       Sp [E][N/16][K/64][16 rows]  u32   = the 4 e4m3 block scales of the row for this k64 step
//    A "slot" is one expert with up to 8 activation columns (the n=8 of the mma):
//       slot_expert[s], slot_in[s*8+c] (activation row, -1 = empty), slot_out[s*8+c] (output row)
//    Activations: aq [R][K/2] e2m1, as [R][K/16] e4m3, ag [R] global scale.
//    out[o][n] = sum_k w * a  (fp32), already multiplied by both global scales.
//    Block = TPB tiles x KSPLIT warps; the KSPLIT warps of a tile split K and reduce in smem.
// ============================================================================================
template <int K, int TPB, int KSPLIT>
__device__ __forceinline__ void nvfp4_group_body(const uint4* __restrict__ Wp, const uint32_t* __restrict__ Sp,
                                                 const float* __restrict__ gscale, const int* __restrict__ slot_expert,
                                                 const int* __restrict__ slot_in, const int* __restrict__ slot_out,
                                                 const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as,
                                                 const float* __restrict__ ag, float* __restrict__ out, int N) {
  constexpr int KS = K / 64, KPART = KS / KSPLIT;
  static_assert(KS % KSPLIT == 0, "K split");
  __shared__ float red[TPB][KSPLIT > 1 ? KSPLIT - 1 : 1][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tl = warp / KSPLIT, part = warp % KSPLIT;
  const int tile = blockIdx.x * TPB + tl;
  const int s = blockIdx.y;
  const int NT = N / 16;
  const long e = slot_expert[s];
  const int in_row = slot_in[s * 8 + g];
  const uint4* wp = Wp + ((e * NT + tile) * KS + part * KPART) * 32 + lane;
  const uint32_t* sp = Sp + ((e * NT + tile) * KS + part * KPART) * 16 + g + 8 * (lane & 1);
  const uint8_t* bq = aq + (long)(in_row < 0 ? 0 : in_row) * (K / 2) + part * KPART * 32 + 4 * t;
  const uint8_t* bs = as + (long)(in_row < 0 ? 0 : in_row) * (K / 16) + part * KPART * 4;
  const uint32_t live = in_row < 0 ? 0u : 0xffffffffu;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 6
  for (int ks = 0; ks < KPART; ++ks) {
    const uint4 a = __ldcs(wp + ks * 32);
    const uint32_t sfa = __ldcs(sp + ks * 16);
    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(bq + ks * 32) & live,
                           *reinterpret_cast<const uint32_t*>(bq + ks * 32 + 16) & live};
    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(bs + ks * 4) & live;
    const uint32_t av[4] = {a.x, a.y, a.z, a.w};
    mma_nvf4(d, av, b, sfa, sfb);
  }
  if (KSPLIT > 1) {
    if (part > 0)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[tl][part - 1][lane][i] = d[i];
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int p = 0; p < KSPLIT - 1; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] += red[tl][p][lane][i];
  }
  const float ge = gscale[e];
#pragma unroll
  for (int c2 = 0; c2 < 2; ++c2) {
    const int c = 2 * t + c2;
    const int o = slot_out[s * 8 + c], src = slot_in[s * 8 + c];
    if (o < 0 || src < 0) continue;
    const float sc = ge * ag[src];
    out[(long)o * N + tile * 16 + g] = d[c2] * sc;
    out[(long)o * N + tile * 16 + g + 8] = d[2 + c2] * sc;
  }
}

#define NVFP4_GROUP(K, TPB, KSPLIT)                                                                            \
  extern "C" __global__ void __launch_bounds__(32 * TPB * KSPLIT) nvfp4_group_k##K##_t##TPB##_s##KSPLIT(       \
      const uint4* __restrict__ Wp, const uint32_t* __restrict__ Sp, const float* __restrict__ gscale,          \
      const int* __restrict__ slot_expert, const int* __restrict__ slot_in, const int* __restrict__ slot_out,  \
      const uint8_t* __restrict__ aq, const uint8_t* __restrict__ as, const float* __restrict__ ag,            \
      float* __restrict__ out, int N) {                                                                         \
    nvfp4_group_body<K, TPB, KSPLIT>(Wp, Sp, gscale, slot_expert, slot_in, slot_out, aq, as, ag, out, N);       \
  }
NVFP4_GROUP(2304, 1, 1)
NVFP4_GROUP(2304, 2, 2)
NVFP4_GROUP(2304, 1, 4)
NVFP4_GROUP(2304, 2, 4)
NVFP4_GROUP(1152, 1, 1)
NVFP4_GROUP(1152, 2, 2)
NVFP4_GROUP(1152, 1, 2)
NVFP4_GROUP(1152, 4, 2)

// ============================================================================================
// 3) NVFP4 activation quantizers (plain rule: global = amax/1536, block scale = blockmax/6 in e4m3,
//    RNE e2m1). One block per row, one thread per 16-value block.
//    quant_rows_bf16: x bf16 [R][K]                      -> aq, as, ag   (expert input)
//    swiglu_quant_rows: y fp32 [R][2*H] (gate | up)      -> h = silu(gate)*up, quantized (down input)
//      (stand-in activation: the model's is softcap(gate)*sigmoid(gate)*softcap(up)*gamma; same cost class)
// ============================================================================================
__device__ __forceinline__ void quant_block16(const float (&v)[16], float amax, uint8_t* q, uint8_t* sc) {
  const float gsc = amax / 1536.f;
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
  const uint8_t s8 = f32_to_e4m3(gsc > 0.f ? bmax / 6.f / gsc : 0.f);
  const float sf = e4m3_to_f32(s8) * gsc;
  const float inv = sf > 0.f ? 1.f / sf : 0.f;
  uint32_t w[2] = {0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i >> 2] |= (uint32_t)f32x2_to_e2m1x2(v[2 * i] * inv, v[2 * i + 1] * inv) << (8 * (i & 3));
  *reinterpret_cast<uint2*>(q) = make_uint2(w[0], w[1]);
  *sc = s8;
}

extern "C" __global__ void quant_rows_bf16(const __nv_bfloat16* __restrict__ x, int K, uint8_t* __restrict__ aq,
                                           uint8_t* __restrict__ as, float* __restrict__ ag) {
  __shared__ float red[32];
  const int r = blockIdx.x, j = threadIdx.x;  // blockDim.x == K/16
  float v[16];
  float f[8];
  const uint4* src = reinterpret_cast<const uint4*>(x + (long)r * K + 16 * j);
  bf16x8_to_f32(src[0], f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = f[i];
  bf16x8_to_f32(src[1], f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[8 + i] = f[i];
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
  const float amax = block_reduce(m, red, true);
  quant_block16(v, amax, aq + (long)r * (K / 2) + 8 * j, as + (long)r * (K / 16) + j);
  if (j == 0) ag[r] = amax / 1536.f;
}

extern "C" __global__ void swiglu_quant_rows(const float* __restrict__ y, int H, uint8_t* __restrict__ aq,
                                             uint8_t* __restrict__ as, float* __restrict__ ag) {
  __shared__ float red[32];
  const int r = blockIdx.x, j = threadIdx.x;  // blockDim.x == H/16
  const float4* gp = reinterpret_cast<const float4*>(y + (long)r * 2 * H + 16 * j);
  const float4* up = reinterpret_cast<const float4*>(y + (long)r * 2 * H + H + 16 * j);
  float v[16];
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 g4 = gp[i], u4 = up[i];
    const float gg[4] = {g4.x, g4.y, g4.z, g4.w}, uu[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float h = gg[q] / (1.f + __expf(-gg[q])) * uu[q];
      v[4 * i + q] = h;
      m = fmaxf(m, fabsf(h));
    }
  }
  const float amax = block_reduce(m, red, true);
  quant_block16(v, amax, aq + (long)r * (H / 2) + 8 * j, as + (long)r * (H / 16) + j);
  if (j == 0) ag[r] = amax / 1536.f;
}

// combine: out[t][n] = sum_j rw[t*8+j] * y2[(t*8+j)][n]   -> bf16 (the residual-stream dtype)
extern "C" __global__ void moe_combine(const float* __restrict__ y2, const float* __restrict__ rw, int N,
                                       __nv_bfloat16* __restrict__ out) {
  const int t = blockIdx.y, n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) acc += rw[t * 8 + j] * y2[(long)(t * 8 + j) * N + n];
  out[(long)t * N + n] = __float2bfloat16(acc);
}

// ============================================================================================
// 4) fixed-cost probes
// ============================================================================================
extern "C" __global__ void k_empty() {}

extern "C" __global__ void k_empty_pdl() {
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

// RMSNorm of one 2304-vector (one block): the typical "tiny dependent kernel" of a decode step.
template <bool PDL>
__device__ __forceinline__ void rmsnorm_body(const __nv_bfloat16* __restrict__ in, const __nv_bfloat16* __restrict__ w,
                                             __nv_bfloat16* __restrict__ out, int n) {
  __shared__ float red[32];
  if (PDL) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = __bfloat162float(in[i]);
    ss += v * v;
  }
  const float tot = block_reduce(ss, red, false);
  const float inv = rsqrtf(tot / n + 1e-6f);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    out[i] = __float2bfloat16(__bfloat162float(in[i]) * inv * __bfloat162float(w[i]));
}
extern "C" __global__ void k_rmsnorm(const __nv_bfloat16* in, const __nv_bfloat16* w, __nv_bfloat16* out, int n) {
  rmsnorm_body<false>(in, w, out, n);
}
extern "C" __global__ void k_rmsnorm_pdl(const __nv_bfloat16* in, const __nv_bfloat16* w, __nv_bfloat16* out, int n) {
  rmsnorm_body<true>(in, w, out, n);
}

// Same RMSNorm, one pass: each of the 256 threads keeps its 9 values in registers (one global
// read, one block reduction, one write) -- shows how much of a tiny kernel is its own latency chain.
extern "C" __global__ void __launch_bounds__(256) k_rmsnorm_reg(const __nv_bfloat16* __restrict__ in,
                                                               const __nv_bfloat16* __restrict__ w,
                                                               __nv_bfloat16* __restrict__ out, int n) {
  __shared__ float red[32];
  float v[9];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = threadIdx.x + 256 * j;
    v[j] = i < n ? __bfloat162float(in[i]) : 0.f;
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(block_reduce(ss, red, false) / n + 1e-6f);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = threadIdx.x + 256 * j;
    if (i < n) out[i] = __float2bfloat16(v[j] * inv * __bfloat162float(w[i]));
  }
}
// Dependent copy of 2304 bf16 (no reduction): one global read -> write latency.
extern "C" __global__ void k_copy(const __nv_bfloat16* __restrict__ in, const __nv_bfloat16* __restrict__ w,
                                  __nv_bfloat16* __restrict__ out, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = in[i];
}

// ============================================================================================
// 5) attention input projection + per-head clip/norm + fp8 KV write
//    Fused weight row order (ours, chosen at load time): [k 1024 | v 1024 | q 3072 | gate 3072 | r 384 | sink 24]
//    so that the 40 heads (k 8, v 8, q 24; 128 rows each) are the first 5120 rows.
//    Head ops (stand-ins with the model's cost):
//      k: L2 clip to C (22.63), v: RMS norm without gamma, q: L2 clip to C then * q_scale[h][d]
//    k, v are written as fp8 e4m3 into kcache/vcache [pos][8][128]; q and the pass-through rows as bf16.
// ============================================================================================
#define NHEAD_ROWS 5120
#define CLIP_C 22.63f

__device__ __forceinline__ void head_epilogue(int h, const float* __restrict__ y /*128 values*/,
                                              const __nv_bfloat16* __restrict__ qscale, int pos,
                                              uint8_t* __restrict__ kcache, uint8_t* __restrict__ vcache,
                                              __nv_bfloat16* __restrict__ qout) {
  // called by warp 0 of a block; lane handles 4 values
  const int lane = threadIdx.x & 31;
  const float4 v4 = __ldcg(reinterpret_cast<const float4*>(y) + lane);
  float v[4] = {v4.x, v4.y, v4.z, v4.w};
  const float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
  if (h < 16) {
    float f;
    if (h < 8) f = ss > CLIP_C * CLIP_C ? CLIP_C * rsqrtf(ss) : 1.f;  // k: L2 clip
    else f = rsqrtf(ss / 128.f + 1e-6f);                             // v: RMS norm
    uint8_t* dst = (h < 8 ? kcache : vcache) + ((long)pos * 8 + (h & 7)) * 128 + 4 * lane;
    uint32_t pk = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) pk |= (uint32_t)f32_to_e4m3(v[i] * f) << (8 * i);
    *reinterpret_cast<uint32_t*>(dst) = pk;
  } else {
    const int qh = h - 16;
    const float f = ss > CLIP_C * CLIP_C ? CLIP_C * rsqrtf(ss) : 1.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      qout[qh * 128 + 4 * lane + i] = __float2bfloat16(v[i] * f * __bfloat162float(qscale[qh * 128 + 4 * lane + i]));
  }
}

// separate path, kernel 2: per-head clip/norm + KV write (grid 40 blocks of 32 threads)
//                 plus pass-through rows to bf16 (grid.y = 1 extra block row handles them)
extern "C" __global__ void attn_head_epilogue(const float* __restrict__ y, const __nv_bfloat16* __restrict__ qscale,
                                              int pos, uint8_t* __restrict__ kcache, uint8_t* __restrict__ vcache,
                                              __nv_bfloat16* __restrict__ qout, __nv_bfloat16* __restrict__ rest, int N) {
  if (blockIdx.x < 40) {
    head_epilogue(blockIdx.x, y + blockIdx.x * 128, qscale, pos, kcache, vcache, qout);
  } else {
    for (int i = (blockIdx.x - 40) * blockDim.x + threadIdx.x; i < N - NHEAD_ROWS; i += (gridDim.x - 40) * blockDim.x)
      rest[i] = __float2bfloat16(y[NHEAD_ROWS + i]);
  }
}

// fused: GEMV rows (one warp per row, 8 rows per block) + the last block of each head runs the epilogue.
extern "C" __global__ void __launch_bounds__(256) attn_proj_fused(
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
    const __nv_bfloat16* __restrict__ qscale, int pos, uint8_t* __restrict__ kcache, uint8_t* __restrict__ vcache,
    __nv_bfloat16* __restrict__ qout, __nv_bfloat16* __restrict__ rest, unsigned* __restrict__ counters, int N) {
  constexpr int K = 2304;
  extern __shared__ __align__(16) unsigned char fsmem[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(fsmem);
  __shared__ int last;
  stage_x<1, K>(x, xs);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + warp;  // gridDim.x = N/8
  float acc[1];
  gemv_row<1, K>(reinterpret_cast<const uint4*>(W + (size_t)row * K), xs, lane, acc);
  if (row >= NHEAD_ROWS) {
    if (lane == 0) rest[row - NHEAD_ROWS] = __float2bfloat16(acc[0]);
    return;
  }
  if (lane == 0) y[row] = acc[0];
  __syncthreads();
  const int h = row >> 7;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[h], 1u) == 15u;  // 16 blocks of 8 rows per head
  }
  __syncthreads();
  if (!last) return;
  if (warp == 0) {
    __threadfence();
    head_epilogue(h, y + h * 128, qscale, pos, kcache, vcache, qout);
    if (lane == 0) counters[h] = 0;  // ready for the next replay
  }
}

// separate path, kernel 3 alternative is folded into attn_head_epilogue (it writes fp8 directly);
// the 3-kernel split used by the bench is: GEMV -> attn_head_norm (bf16 out) -> kv_write (fp8).
extern "C" __global__ void attn_head_norm(const float* __restrict__ y, const __nv_bfloat16* __restrict__ qscale,
                                          __nv_bfloat16* __restrict__ kvn, __nv_bfloat16* __restrict__ qout,
                                          __nv_bfloat16* __restrict__ rest, int N) {
  if (blockIdx.x < 40) {
    const int h = blockIdx.x, lane = threadIdx.x & 31;
    const float4 v4 = reinterpret_cast<const float4*>(y + h * 128)[lane];
    float v[4] = {v4.x, v4.y, v4.z, v4.w};
    const float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    float f;
    if (h < 8) f = ss > CLIP_C * CLIP_C ? CLIP_C * rsqrtf(ss) : 1.f;
    else if (h < 16) f = rsqrtf(ss / 128.f + 1e-6f);
    else f = ss > CLIP_C * CLIP_C ? CLIP_C * rsqrtf(ss) : 1.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 4 * lane + i;
      if (h < 16) kvn[h * 128 + d] = __float2bfloat16(v[i] * f);
      else qout[(h - 16) * 128 + d] = __float2bfloat16(v[i] * f * __bfloat162float(qscale[(h - 16) * 128 + d]));
    }
  } else {
    for (int i = (blockIdx.x - 40) * blockDim.x + threadIdx.x; i < N - NHEAD_ROWS; i += (gridDim.x - 40) * blockDim.x)
      rest[i] = __float2bfloat16(y[NHEAD_ROWS + i]);
  }
}
extern "C" __global__ void kv_write(const __nv_bfloat16* __restrict__ kvn, int pos, uint8_t* __restrict__ kcache,
                                    uint8_t* __restrict__ vcache) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // 0..2047
  if (i >= 2048) return;
  const int h = i >> 7, d = i & 127;
  uint8_t* dst = (h < 8 ? kcache : vcache) + ((long)pos * 8 + (h & 7)) * 128 + d;
  *dst = f32_to_e4m3(__bfloat162float(kvn[i]));
}
