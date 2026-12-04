// Ahead-of-time CUDA kernels for the kernel-toolchain spike (candidate 3: CUDA C++ + inline PTX).
// Built with: nvcc -cubin -arch=sm_120a -O3 kernels.cu   (see build.sh)
// All entry points are extern "C" so the driver can find them by plain name with cuModuleGetFunction.
//
// Weight layout = the checkpoint's own layout, unchanged:
//   W      [E, N, K/2]  uint8, two e2m1 per byte, low nibble = even k
//   Wscale [E, N, K/16] e4m3 block scales
//   amax   [E] f32, denom f32:  w = e2m1 * e4m3 * amax[e] / denom
#include <stdint.h>

// ---------------------------------------------------------------------------------------------
// 1) Weight-only dequant gather-GEMV on CUDA cores: y[s, n] = sum_k W[e_s, n, k] * x[s*x_stride + k]
//    Activation stays fp32 (no activation quantization). One warp per output row.
//    Uses the SM120 hardware converters cvt.rn.f16x2.e2m1x2 and cvt.rn.f16x2.e4m3x2.
// ---------------------------------------------------------------------------------------------
// 8 e2m1 values (one 32-bit word, low nibble first) -> 8 floats, via the SM100a/SM120a converter.
__device__ __forceinline__ void e2m1x8_to_f32(uint32_t word, float (&v)[8]) {
  uint32_t h[4];
  asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(word));
#pragma unroll
  for (int i = 0; i < 4; ++i)
    asm("{\n .reg .f16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}"
        : "=f"(v[2 * i]), "=f"(v[2 * i + 1]) : "r"(h[i]));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  uint32_t h2;
  uint16_t pair = b;  // second element zero
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
  float lo;
  asm("{\n .reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;\n}" : "=f"(lo) : "r"(h2));
  return lo;
}

extern "C" __global__ void nvfp4_gather_gemv_dequant(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Wscale, const float* __restrict__ amax,
    const float* __restrict__ denom, const int* __restrict__ experts, const float* __restrict__ x,
    long x_stride, float* __restrict__ y, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + warp;
  const int s = blockIdx.y;
  if (n >= N) return;
  const long e = experts[s];
  const uint8_t* wrow = W + (e * N + n) * (long)(K / 2);
  const uint8_t* srow = Wscale + (e * N + n) * (long)(K / 16);
  const float* xs = x + s * x_stride;
  float acc = 0.f;
  // each lane takes 16-value blocks (8 bytes + 1 scale) round-robin
  for (int blk = lane; blk < K / 16; blk += 32) {
    uint2 packed = *reinterpret_cast<const uint2*>(wrow + blk * 8);
    float sc = e4m3_to_f32(srow[blk]);
    const float4* xv = reinterpret_cast<const float4*>(xs + blk * 16);
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float w[8];
      e2m1x8_to_f32(j ? packed.y : packed.x, w);
      float4 x0 = xv[2 * j], x1 = xv[2 * j + 1];
      part += w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w +
              w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w;
    }
    acc += part * sc;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) y[s * (long)N + n] = acc * (amax[e] / denom[0]);
}

// ---------------------------------------------------------------------------------------------
// 2) Tensor-core gather-GEMV: block-scaled mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::4X ue4m3.
//    A = 16 weight rows x 64 k (e2m1), B = activation 64 k x 8 columns (e2m1, NVFP4-quantized).
//    All 8 B columns carry the same token here (decode = 1 token); with 8 distinct tokens this
//    is exactly the 8-query DSpark verify shape. One warp per 16 output rows.
//    Fragment layouts from CUTLASS cute/atom/mma_traits_sm120.hpp (SM120_16x8x64_TN_VS):
//      A reg r: row = g + 8*(r&1), k = 8*t + 32*(r>>1) .. +7   (g = lane/4, t = lane%4)
//      B reg r: col = g,          k = 8*t + 32*r .. +7
//      SFA: lane supplies the 4 block scales of row g + 8*(lane&1); SFB: of column g
//      C: c0,c1 = row g, cols 2t,2t+1; c2,c3 = row g+8
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void mma_nvf4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                         uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"((uint16_t)0),
        "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

extern "C" __global__ void nvfp4_gather_gemv_mma(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Wscale, const float* __restrict__ amax,
    const float* __restrict__ denom, const int* __restrict__ experts, const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xsc, const float* __restrict__ xg, long xq_stride, float* __restrict__ y,
    int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 16;
  const int s = blockIdx.y;
  if (row0 >= N) return;
  const long e = experts[s];
  const long KB = K / 2, KS = K / 16;
  const uint8_t* wa = W + (e * N + row0 + g) * KB;           // row g
  const uint8_t* wb = wa + 8 * KB;                            // row g+8
  const uint8_t* sfrow = Wscale + (e * N + row0 + g + 8 * (lane & 1)) * KS;
  const uint8_t* xb = xq + s * xq_stride;
  const uint8_t* xsb = xsc + s * (xq_stride / 8);
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < K; k0 += 64) {
    const int off = (k0 + 8 * t) / 2;  // byte offset of this lane's 8-nibble run
    uint32_t a[4], b[2];
    a[0] = *reinterpret_cast<const uint32_t*>(wa + off);
    a[1] = *reinterpret_cast<const uint32_t*>(wb + off);
    a[2] = *reinterpret_cast<const uint32_t*>(wa + off + 16);
    a[3] = *reinterpret_cast<const uint32_t*>(wb + off + 16);
    b[0] = *reinterpret_cast<const uint32_t*>(xb + off);
    b[1] = *reinterpret_cast<const uint32_t*>(xb + off + 16);
    uint32_t sfa = *reinterpret_cast<const uint32_t*>(sfrow + k0 / 16);
    uint32_t sfb = *reinterpret_cast<const uint32_t*>(xsb + k0 / 16);
    mma_nvf4(d, a, b, sfa, sfb);
  }
  if (t == 0) {  // column 0 of the 16x8 tile
    const float sc = xg[s] * (amax[e] / denom[0]);
    y[s * (long)N + row0 + g] = d[0] * sc;
    y[s * (long)N + row0 + g + 8] = d[2] * sc;
  }
}

// ---------------------------------------------------------------------------------------------
// 3) fp8 e4m3 QK: scores[j] = (K[j,:] . q) * qs * ks with mma.sync m16n8k32 e4m3.e4m3 -> f32.
//    A = 16 keys x 32 dims, B = query (32 x 8, all columns the same query). One warp per 16 keys.
//    A reg r: row = g + 8*(r&1), k = 4*t + 16*(r>>1) .. +3;  B reg r: col = g, k = 4*t + 16*r .. +3
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void fp8_qk(const uint8_t* __restrict__ q, const uint8_t* __restrict__ Kc,
                                  const float* __restrict__ scales, float* __restrict__ out, int T, int D) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int j0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 16;
  if (j0 >= T) return;
  const uint8_t* ka = Kc + (long)(j0 + g) * D;
  const uint8_t* kb = ka + 8 * D;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k0 = 0; k0 < D; k0 += 32) {
    const int off = k0 + 4 * t;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(ka + off);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(kb + off);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(ka + off + 16);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(kb + off + 16);
    uint32_t b0 = *reinterpret_cast<const uint32_t*>(q + off);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(q + off + 16);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  if (t == 0) {
    const float sc = scales[0] * scales[1];
    out[j0 + g] = d[0] * sc;
    out[j0 + g + 8] = d[2] * sc;
  }
}
