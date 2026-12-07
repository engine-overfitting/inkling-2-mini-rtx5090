// Fast canonical decode kernels (task kernel-decode-fusion). Included right after the engine's
// serving-engine/runtime/kernels/engine_kernels.cu (uses its structs and helpers: bf16, b2f, f2b,
// sigmoidf_t, RowSrc, ResSrc, e2m1_round, to_e4m3, ...). Entry points are extern "C", prefix k_.
//
// Contract (runtime README, "fast canonical"): every output row is a function of its own inputs only,
// with a reduction order fixed per weight matrix / per absolute position, never by batch size; and
// agreement with the exact (fp64) kernels within stated tolerances. Quantizer codes are bit-identical
// to the exact quantizers for equal inputs.
#include <stdint.h>

// ---------------------------------------------------------------- tensor-core helpers (SM120)
DEV void mma_nvf4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
DEV void mma_mxf8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
DEV float warp_max_f(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

// ================================================================================================
// Activation quantizers, packed codes. Arithmetic copied from e_quant_nvfp4 / e_quant_mxfp8, so for
// equal inputs the values (code x scale) are bit-identical to the exact kernels' bf16 `a`.
//   NVFP4: codes [R][K/2] (element 2j in the low nibble; sign bit 3, -0 kept), scales e4m3 [R][K/16],
//          amax [R]
//   MXFP8: codes e4m3 [R][K], exponents ue8m0 [R][K/32]
// ================================================================================================
// programmatic dependent launch: wait for the previous kernel's results / let the next kernel start.
// Both are no-ops when the launch has no programmatic dependency.
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV uint32_t e2m1_code(float x) {  // the index form of e2m1_round (same thresholds), sign kept
  const float a = fabsf(x);
  const uint32_t i = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
  return i | (signbit(x) ? 8u : 0u);
}
DEV float e2m1_from_code(uint32_t c) {
  const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (c & 8) ? -t[c & 7] : t[c & 7];
}
DEV uint8_t e4m3_byte(float x) {  // value already representable (to_e4m3 output)
  __nv_fp8_e4m3 v(x);
  return v.__x;
}

// one 16-value block of the four-over-six rule (e_quant_nvfp4's inner loop)
DEV void nvfp4_block(const float (&v)[16], float dec, float outer, float e6, float e4, uint8_t* codes8, uint8_t* sc) {
  float bm = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(v[j]));
  const float s6 = to_e4m3(fminf(__fmul_rn(bm, e6), 448.0f));
  const float s4 = to_e4m3(fminf(__fmul_rn(bm, e4), 448.0f));
  const float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(s6, dec)), 3.4028234663852886e38f);
  const float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(s4, dec)), 3.4028234663852886e38f);
  uint32_t c6[16], c4[16];
  float err6[16], err4[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float q6 = e2m1_round(__fmul_rn(v[j], inv6));
    const float q4 = e2m1_round(__fmul_rn(v[j], inv4));
    c6[j] = e2m1_code(__fmul_rn(v[j], inv6));
    c4[j] = e2m1_code(__fmul_rn(v[j], inv4));
    err6[j] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q6, s6), outer), v[j]));
    err4[j] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q4, s4), outer), v[j]));
  }
#pragma unroll
  for (int w = 16; w > 1; w >>= 1)
#pragma unroll
    for (int j = 0; j < w / 2; ++j) {
      err6[j] = __fadd_rn(err6[2 * j], err6[2 * j + 1]);
      err4[j] = __fadd_rn(err4[2 * j], err4[2 * j + 1]);
    }
  const bool use4 = err4[0] < err6[0];
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t c = use4 ? c4[j] : c6[j];
    if (j < 8) w0 |= c << (4 * j);
    else w1 |= c << (4 * (j - 8));
  }
  *reinterpret_cast<uint2*>(codes8) = make_uint2(w0, w1);
  *sc = e4m3_byte(use4 ? s4 : s6);
}

// rows of x (bf16 [R][K]); one block per row, blockDim >= K/16 (160 for K = 2304: one 16-value block per thread)
extern "C" __global__ void __launch_bounds__(160) k_quant_nvfp4(const bf16* __restrict__ x, long x_stride, int K,
                                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                               float* __restrict__ amax_out) {
  __shared__ float redf[32];
  pdl_wait();
  pdl_trigger();
  const long r = blockIdx.x;
  const bf16* xr = x + r * x_stride;
  float am = 0.0f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 u = *reinterpret_cast<const uint4*>(xr + i);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) am = fmaxf(am, fmaxf(fabsf(__uint_as_float(w[j] << 16)), fabsf(__uint_as_float(w[j] & 0xffff0000u))));
  }
  am = block_max_f(am, redf);
  const float enc = fminf(__fdiv_rn(1536.0f, am), 3.4028234663852886e38f);
  const float dec = __fdiv_rn(1.0f, enc);
  const float outer = __fmul_rn(am, (float)(1.0 / 1536.0));
  const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
  const float e4 = __fmul_rn(enc, 0.25f);
  for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
    float v[16];
    const uint4 u0 = *reinterpret_cast<const uint4*>(xr + b * 16), u1 = *reinterpret_cast<const uint4*>(xr + b * 16 + 8);
    const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
    nvfp4_block(v, dec, outer, e6, e4, codes + r * (K / 2) + b * 8, scales + r * (K / 16) + b);
  }
  if (threadIdx.x == 0) amax_out[r] = am;
}

DEV void mxfp8_block(const float (&v)[32], uint8_t* codes32, uint8_t* ex_out) {
  float am = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(v[j]));
  const float raw = __fmul_rn(am, (float)(1.0 / 448.0));
  int ex = ((__float_as_int(raw) + 0x007FFFFF) & 0x7F800000) >> 23;
  ex = raw <= 5.877471754111438e-39f ? 0 : min(ex, 254);
  const float scale = fmaxf(__int_as_float(ex << 23), 5.877471754111438e-39f);
  const float inv = ex == 0 ? 1.7014118346046923e38f : __fdiv_rn(1.0f, scale);
  uint32_t w[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t acc = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float q = to_e4m3(fminf(fmaxf(__fmul_rn(v[4 * i + j], inv), -448.0f), 448.0f));
      acc |= (uint32_t)e4m3_byte(q) << (8 * j);
    }
    w[i] = acc;
  }
  uint4* dst = reinterpret_cast<uint4*>(codes32);
  dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
  dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
  *ex_out = (uint8_t)ex;
}
extern "C" __global__ void __launch_bounds__(128) k_quant_mxfp8(const bf16* __restrict__ x, long x_stride, int K,
                                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ exps) {
  pdl_wait();
  pdl_trigger();
  const long r = blockIdx.x;
  const bf16* xr = x + r * x_stride;
  for (int b = threadIdx.x; b < K / 32; b += blockDim.x) {
    float v[32];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 u = *reinterpret_cast<const uint4*>(xr + b * 32 + 8 * q);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) v[8 * q + 2 * j] = __uint_as_float(w[j] << 16), v[8 * q + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
    }
    mxfp8_block(v, codes + r * (long)K + b * 32, exps + r * (K / 32) + b);
  }
}

// SwiGLU (e_swiglu's arithmetic, bf16 h kept in shared memory) fused with the down-projection
// input quantizer. gu bf16 [R][2I] interleaved (even = gate). One block of 128 threads per row.
template <bool MX>
DEV void swiglu_quant_body(const bf16* __restrict__ gu, const float* __restrict__ gammas, int I, float gate_cap,
                           float up_cap, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  __shared__ float redf[32];
  __shared__ float hs[1152];
  pdl_wait();
  pdl_trigger();
  const long r = blockIdx.x;
  const float gam = gammas[r];
  float am = 0.0f;
  if (I == 1152 && blockDim.x == 128) {
    uint32_t packed[9];
#pragma unroll
    for (int q = 0; q < 9; ++q)
      packed[q] = reinterpret_cast<const uint32_t*>(gu + r * 2 * I)[threadIdx.x + 128 * q];
#pragma unroll
    for (int q = 0; q < 9; ++q) {
      const int j = threadIdx.x + 128 * q;
      const float g = __uint_as_float(packed[q] << 16);
      const float u = __uint_as_float(packed[q] & 0xffff0000u);
    const float sig = sigmoidf_t(g);
    const float gc = __fmul_rn(gate_cap, tanhf(__fdiv_rn(g, gate_cap)));
    const float uc = __fmul_rn(up_cap, tanhf(__fdiv_rn(u, up_cap)));
    const float h = b2f(f2b(__fmul_rn(__fmul_rn(__fmul_rn(gc, sig), uc), gam)));
    hs[j] = h;
    am = fmaxf(am, fabsf(h));
    }
  } else {
    for (int j = threadIdx.x; j < I; j += blockDim.x) {
    const float g = b2f(gu[r * 2 * I + 2 * j]);
    const float u = b2f(gu[r * 2 * I + 2 * j + 1]);
    const float sig = sigmoidf_t(g);
    const float gc = __fmul_rn(gate_cap, tanhf(__fdiv_rn(g, gate_cap)));
    const float uc = __fmul_rn(up_cap, tanhf(__fdiv_rn(u, up_cap)));
    const float h = b2f(f2b(__fmul_rn(__fmul_rn(__fmul_rn(gc, sig), uc), gam)));
    hs[j] = h;
    am = fmaxf(am, fabsf(h));
  }
  }
  __syncthreads();
  if (!MX) {
    am = block_max_f(am, redf);
    const float enc = fminf(__fdiv_rn(1536.0f, am), 3.4028234663852886e38f);
    const float dec = __fdiv_rn(1.0f, enc);
    const float outer = __fmul_rn(am, (float)(1.0 / 1536.0));
    const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
    const float e4 = __fmul_rn(enc, 0.25f);
    for (int b = threadIdx.x; b < I / 16; b += blockDim.x) {
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = hs[b * 16 + j];
      nvfp4_block(v, dec, outer, e6, e4, codes + r * (I / 2) + b * 8, scales + r * (I / 16) + b);
    }
    if (threadIdx.x == 0) amax_out[r] = am;
  } else {
    for (int b = threadIdx.x; b < I / 32; b += blockDim.x) {
      float v[32];
#pragma unroll
      for (int j = 0; j < 32; ++j) v[j] = hs[b * 32 + j];
      mxfp8_block(v, codes + r * (long)I + b * 32, scales + r * (I / 32) + b);
    }
  }
}
// Hardware SM120 E2M1x2 quantize + exact dequantize (bit-identical to e2m1_code / e2m1_round).
DEV uint32_t nvfp4_e2m1x2_code(float lo, float hi) {
  uint16_t c2;
  asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n cvt.u16.u8 %0, q;\n}" : "=h"(c2) : "f"(hi), "f"(lo));
  return (uint32_t)(c2 & 0xffu);
}
DEV void nvfp4_e2m1x2_dequant(uint32_t c2, float& lo, float& hi) {
  uint32_t h2;
  uint16_t b = (uint16_t)c2;
  asm("{\n .reg .b8 q;\n cvt.u8.u16 q, %1;\n cvt.rn.f16x2.e2m1x2 %0, q;\n}" : "=r"(h2) : "h"(b));
  const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  const float2 ff = __half22float2(hh);
  lo = ff.x;
  hi = ff.y;
}

// Fast hardware NVFP4 four-over-six block (bit-identical to nvfp4_block).
DEV void nvfp4_block_hw(const float (&v)[16], float dec, float outer, float e6, float e4, uint8_t* codes8, uint8_t* sc) {
  float bm = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(v[j]));
  const float s6 = to_e4m3(fminf(__fmul_rn(bm, e6), 448.0f));
  const float s4 = to_e4m3(fminf(__fmul_rn(bm, e4), 448.0f));
  const float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(s6, dec)), 3.4028234663852886e38f);
  const float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(s4, dec)), 3.4028234663852886e38f);
  uint32_t c6[8], c4[8];
  float err6[8], err4[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float v0 = v[2 * j], v1 = v[2 * j + 1];
    const uint32_t b6 = nvfp4_e2m1x2_code(__fmul_rn(v0, inv6), __fmul_rn(v1, inv6));
    const uint32_t b4 = nvfp4_e2m1x2_code(__fmul_rn(v0, inv4), __fmul_rn(v1, inv4));
    c6[j] = b6;
    c4[j] = b4;
    float q60, q61, q40, q41;
    nvfp4_e2m1x2_dequant(b6, q60, q61);
    nvfp4_e2m1x2_dequant(b4, q40, q41);
    const float e60 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q60, s6), outer), v0));
    const float e61 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q61, s6), outer), v1));
    const float e40 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q40, s4), outer), v0));
    const float e41 = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q41, s4), outer), v1));
    err6[j] = __fadd_rn(e60, e61);
    err4[j] = __fadd_rn(e40, e41);
  }
#pragma unroll
  for (int w = 8; w > 1; w >>= 1)
#pragma unroll
    for (int j = 0; j < w / 2; ++j) {
      err6[j] = __fadd_rn(err6[2 * j], err6[2 * j + 1]);
      err4[j] = __fadd_rn(err4[2 * j], err4[2 * j + 1]);
    }
  const bool use4 = err4[0] < err6[0];
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w0 |= (use4 ? c4[j] : c6[j]) << (8 * j);
    w1 |= (use4 ? c4[j + 4] : c6[j + 4]) << (8 * j);
  }
  *reinterpret_cast<uint2*>(codes8) = make_uint2(w0, w1);
  *sc = e4m3_byte(use4 ? s4 : s6);
}

// Fast SwiGLU + NVFP4 four-over-six quantizer for I = 1152:
// grid (R, 1, 1), block 288 (9 warps = 72 blocks x 4 threads/block, 100% active, 0 SMEM for hs[]).
// Preserves exact binary-tree reduction order for err6/err4 (bit-identical to k_swiglu_quant_nvfp4).
extern "C" __global__ void __launch_bounds__(288) k_swiglu_quant_nvfp4_fast(
    const bf16* __restrict__ gu, const float* __restrict__ gammas, int R, int I, float gate_cap, float up_cap,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  __shared__ float redf[9];
  pdl_wait();
  pdl_trigger();
  const long r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int b = tid >> 2, sub = tid & 3;  // 72 blocks of 16, 4 threads per block (4 elems/thread)
  const float gam = gammas[r];
  const float inv_gc = 1.0f / gate_cap, inv_uc = 1.0f / up_cap;
  // Load 4 interleaved (gate, up) bf16 pairs = 16 bytes coalesced!
  const uint4 u = reinterpret_cast<const uint4*>(gu + r * 2 * I)[tid];
  const uint32_t packed[4] = {u.x, u.y, u.z, u.w};
  float v[4];
  float am = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float g = __uint_as_float(packed[k] << 16);
    const float up = __uint_as_float(packed[k] & 0xffff0000u);
    const float sig = sigmoidf_t(g);
    const float gc = __fmul_rn(gate_cap, tanhf(__fdiv_rn(g, gate_cap)));
    const float uc = __fmul_rn(up_cap, tanhf(__fdiv_rn(up, up_cap)));
    const float h = b2f(f2b(__fmul_rn(__fmul_rn(__fmul_rn(gc, sig), uc), gam)));
    v[k] = h;
    am = fmaxf(am, fabsf(h));
  }
  (void)inv_gc; (void)inv_uc;
  // 4-lane block max BEFORE row max so we don't recompute it!
  float bm = am;
  bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
  bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
  // Row max across all 288 threads (9 warps)
  float wm = bm;
  wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, 4));
  wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, 8));
  wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, 16));
  if (lane == 0) redf[warp] = wm;
  __syncthreads();
  float row_am = redf[0];
#pragma unroll
  for (int w = 1; w < 9; ++w) row_am = fmaxf(row_am, redf[w]);
  const float enc = fminf(__fdiv_rn(1536.0f, row_am), 3.4028234663852886e38f);
  const float dec = __fdiv_rn(1.0f, enc);
  const float outer = __fmul_rn(row_am, (float)(1.0 / 1536.0));
  const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
  const float e4 = __fmul_rn(enc, 0.25f);
  const float s6 = to_e4m3(fminf(__fmul_rn(bm, e6), 448.0f));
  const float s4 = to_e4m3(fminf(__fmul_rn(bm, e4), 448.0f));
  const float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(s6, dec)), 3.4028234663852886e38f);
  const float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(s4, dec)), 3.4028234663852886e38f);
  uint32_t c6_0 = nvfp4_e2m1x2_code(__fmul_rn(v[0], inv6), __fmul_rn(v[1], inv6));
  uint32_t c6_1 = nvfp4_e2m1x2_code(__fmul_rn(v[2], inv6), __fmul_rn(v[3], inv6));
  uint32_t c4_0 = nvfp4_e2m1x2_code(__fmul_rn(v[0], inv4), __fmul_rn(v[1], inv4));
  uint32_t c4_1 = nvfp4_e2m1x2_code(__fmul_rn(v[2], inv4), __fmul_rn(v[3], inv4));
  float q60, q61, q62, q63, q40, q41, q42, q43;
  nvfp4_e2m1x2_dequant(c6_0, q60, q61);
  nvfp4_e2m1x2_dequant(c6_1, q62, q63);
  nvfp4_e2m1x2_dequant(c4_0, q40, q41);
  nvfp4_e2m1x2_dequant(c4_1, q42, q43);
  float e6_sum = __fadd_rn(
      __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q60, s6), outer), v[0])),
                fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q61, s6), outer), v[1]))),
      __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q62, s6), outer), v[2])),
                fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q63, s6), outer), v[3]))));
  float e4_sum = __fadd_rn(
      __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q40, s4), outer), v[0])),
                fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q41, s4), outer), v[1]))),
      __fadd_rn(fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q42, s4), outer), v[2])),
                fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q43, s4), outer), v[3]))));
  // Exact binary-tree sum across 4 threads (sub=0..3): (sub0+sub1) + (sub2+sub3)
  e6_sum = __fadd_rn(e6_sum, __shfl_xor_sync(0xffffffff, e6_sum, 1));
  e4_sum = __fadd_rn(e4_sum, __shfl_xor_sync(0xffffffff, e4_sum, 1));
  e6_sum = __fadd_rn(e6_sum, __shfl_xor_sync(0xffffffff, e6_sum, 2));
  e4_sum = __fadd_rn(e4_sum, __shfl_xor_sync(0xffffffff, e4_sum, 2));
  const bool use4 = e4_sum < e6_sum;
  const uint16_t packed2 = (uint16_t)((use4 ? c4_0 : c6_0) | ((use4 ? c4_1 : c6_1) << 8));
  reinterpret_cast<uint16_t*>(codes + r * (I / 2))[tid] = packed2;
  if (sub == 0) scales[r * (I / 16) + b] = e4m3_byte(use4 ? s4 : s6);
  if (tid == 0) amax_out[r] = row_am;
}

// Fast SwiGLU + MXFP8 quantizer (zero SMEM, 288 threads = 36 blocks x 8 threads/block? Keep 128 for MXFP8).
extern "C" __global__ void __launch_bounds__(128) k_swiglu_quant_nvfp4(const bf16* __restrict__ gu, const float* __restrict__ gammas,
                                                                      int R, int I, float gate_cap, float up_cap,
                                                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                                      float* __restrict__ amax_out) {
  swiglu_quant_body<false>(gu, gammas, I, gate_cap, up_cap, codes, scales, amax_out);
}
extern "C" __global__ void __launch_bounds__(128) k_swiglu_quant_mxfp8(const bf16* __restrict__ gu, const float* __restrict__ gammas,
                                                                      int R, int I, float gate_cap, float up_cap,
                                                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ exps) {
  swiglu_quant_body<true>(gu, gammas, I, gate_cap, up_cap, codes, exps, nullptr);
}

// ================================================================================================
// Expert grouping: rows r = 0..R-1 select expert ids[r]; groups = distinct experts in order of first
// occurrence, each with its rows (in increasing r, at most 8 - R <= 64 rows of T <= 8 tokens; an
// expert appears at most once per token). grp: [0] = number of groups, then per group g (stride 9):
// expert, rows[8] (-1 padded). One block of 64 threads.
// ================================================================================================
extern "C" __global__ void k_group(const int* __restrict__ ids, int R, int* __restrict__ grp) {
  __shared__ int sid[64], gof[64], cnt_first[2];
  pdl_wait();
  pdl_trigger();
  const int r = threadIdx.x, lane = r & 31, warp = r >> 5;  // blockDim 64
  const int e = r < R ? ids[r] : -1 - r;
  sid[r] = e;
  __syncthreads();
  int f = r, pos = 0, cnt = 0;
  for (int q = 0; q < 64; ++q) {
    const bool same = q < R && sid[q] == e;
    if (same && q < f) f = q;
    if (same && q < r) ++pos;
    cnt += same;
  }
  const bool isf = r < R && f == r;
  const unsigned bal = __ballot_sync(0xffffffffu, isf);
  if (lane == 0) cnt_first[warp] = __popc(bal);
  __syncthreads();
  const int myg = (warp ? cnt_first[0] : 0) + __popc(bal & ((1u << lane) - 1u));
  gof[r] = myg;
  __syncthreads();
  if (r == 0) grp[0] = cnt_first[0] + cnt_first[1];
  if (r < R) {
    int* G = grp + 1 + gof[f] * 9;
    if (isf) {
      G[0] = e;
      for (int p = cnt; p < 8; ++p) G[1 + p] = -1;
    }
    G[1 + pos] = r;
  }
}

// Task copy-chain-15: k_group for 9..16-token steps (R <= 128, one block of 128 threads). Same layout as k_group. A group
// is one 8-column mma tile, and at T > 8 an expert can be chosen by up to T rows: an expert's rows 1..8 (in increasing r)
// form its group in order of first occurrence (groups 0..G1-1), rows 9..16 a second group, appended after all first
// groups in order of first occurrence. Each mma column's result does not depend on the other columns of its group, so
// every row keeps the bits it has in k_group's grouping (and in an 8-row step).
extern "C" __global__ void k_group16(const int* __restrict__ ids, int R, int* __restrict__ grp) {
  __shared__ int sid[128], first[128], big[128];
  pdl_wait();
  pdl_trigger();
  const int r = threadIdx.x;  // blockDim 128
  const int e = r < R ? ids[r] : -1 - r;
  sid[r] = e;
  __syncthreads();
  int f = r, pos = 0, cnt = 0;
  for (int q = 0; q < 128; ++q) {
    const bool same = q < R && sid[q] == e;
    if (same && q < f) f = q;
    if (same && q < r) ++pos;
    cnt += same;
  }
  const bool isf = r < R && f == r;
  first[r] = isf;
  big[r] = isf && cnt > 8;
  __syncthreads();
  int g1 = 0, gb = 0, n1 = 0, nb = 0;
  for (int q = 0; q < 128; ++q) {
    n1 += first[q];
    nb += big[q];
    if (q < f) { g1 += first[q]; gb += big[q]; }
  }
  if (r == 0) grp[0] = n1 + nb;
  if (r < R) {
    const int g = pos < 8 ? g1 : n1 + gb, p = pos & 7;
    int* G = grp + 1 + g * 9;
    if (p == 0) {
      G[0] = e;
      const int c = pos < 8 ? min(cnt, 8) : cnt - 8;
      for (int pp = c; pp < 8; ++pp) G[1 + pp] = -1;
    }
    G[1 + p] = r;
  }
}

// ================================================================================================
// Expert GEMV / small GEMM on the block-scaled tensor cores, weights in the slot's checkpoint layout.
//   out[r][n] = bf16( fp32(sum_k act[r] * W_e[n]) (NVFP4: * ((amax_act[ar] * amax_w[e]) * rcp)) )
//   with e = ids[r], ar = r / adiv (the activation row: token for w13, r for w2).
//   CTA = TPB 16-row tiles x KS warps (split-K, partials reduced in a fixed order); grid
//   (N / 16 / TPB, max groups). A group's rows are the mma's n columns; each column's result does not
//   depend on the other columns (tested), so a row's bits do not depend on the batch.
// ================================================================================================
template <bool MX, int TPB, int KS>
DEV void expert_body(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,
                     int adiv, const int* __restrict__ grp, const uint64_t* __restrict__ slot_table, long w_off, long s_off,
                     int N, int K, const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out) {
  __shared__ float red[TPB][KS > 1 ? KS - 1 : 1][32][4];
  pdl_wait();
  pdl_trigger();
  const int g_ = blockIdx.y;
  if (g_ >= grp[0]) return;
  const int* G = grp + 1 + g_ * 9;
  const int e = G[0];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tl = warp / KS, part = warp % KS;
  const int n0 = (blockIdx.x * TPB + tl) * 16;
  const uint8_t* slot = reinterpret_cast<const uint8_t*>(slot_table[e]);
  const int col = G[1 + g];                 // this lane's B column (row r of the group) or -1
  const int arow = col < 0 ? 0 : col / adiv;
  const uint32_t live = col < 0 ? 0u : 0xffffffffu;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  if (!MX) {
    const int KB = K / 2, KSB = K / 16, steps = K / 64, per = steps / KS;
    const uint8_t* wa = slot + w_off + (long)(n0 + g) * KB;
    const uint8_t* wb = wa + 8L * KB;
    const uint8_t* sfr = slot + s_off + (long)(n0 + g + 8 * (lane & 1)) * KSB;
    const uint8_t* bq = codes + (long)arow * KB;
    const uint8_t* bs = ascales + (long)arow * KSB;
#pragma unroll 4
    for (int s = part * per; s < (part + 1) * per; ++s) {
      const int off = s * 32 + 4 * t;
      const uint32_t a[4] = {__ldcs(reinterpret_cast<const unsigned*>(wa + off)), __ldcs(reinterpret_cast<const unsigned*>(wb + off)),
                             __ldcs(reinterpret_cast<const unsigned*>(wa + off + 16)), __ldcs(reinterpret_cast<const unsigned*>(wb + off + 16))};
      const uint32_t sfa = __ldcs(reinterpret_cast<const unsigned*>(sfr + s * 4));
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bq + off) & live, b1 = *reinterpret_cast<const uint32_t*>(bq + off + 16) & live;
      const uint32_t sfb = *reinterpret_cast<const uint32_t*>(bs + s * 4) & live;
      mma_nvf4(d, a, b0, b1, sfa, sfb);
    }
  } else {
    const int KSB = K / 32, steps = K / 32, per = steps / KS;
    const uint8_t* wa = slot + w_off + (long)(n0 + g) * K;
    const uint8_t* wb = wa + 8L * K;
    const uint8_t* sfr = slot + s_off + (long)(n0 + g + 8 * (lane & 1)) * KSB;
    const uint8_t* bq = codes + (long)arow * K;
    const uint8_t* bs = ascales + (long)arow * KSB;
// k-slot mapping within a 32-value scale block: slots 4t..4t+3 <- bytes 8t..8t+3, slots
    // 16+4t.. <- bytes 8t+4..8t+7 (same for weights and activations), so each lane loads 8 bytes
#pragma unroll 4
    for (int s = part * per; s < (part + 1) * per; ++s) {
      const int off = s * 32 + 8 * t;
      const uint2 ua = __ldcs(reinterpret_cast<const uint2*>(wa + off)), ub = __ldcs(reinterpret_cast<const uint2*>(wb + off));
      const uint32_t a[4] = {ua.x, ub.x, ua.y, ub.y};
      const uint32_t sfa = sfr[s];
      const uint2 bv = *reinterpret_cast<const uint2*>(bq + off);
      const uint32_t b0 = bv.x & live, b1 = bv.y & live;
      const uint32_t sfb = live ? bs[s] : 0u;
      mma_mxf8(d, a, b0, b1, sfa, sfb);
    }
  }
  if (KS > 1) {
    if (part > 0)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[tl][part - 1][lane][i] = d[i];
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int p = 0; p < KS - 1; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] += red[tl][p][lane][i];
  }
#pragma unroll
  for (int c2 = 0; c2 < 2; ++c2) {
    const int r = G[1 + 2 * t + c2];
    if (r < 0) continue;
    float f = 1.0f;
    if (!MX) f = __fmul_rn(__fmul_rn(amax_act[r / adiv], amax_w[e]), rcp);
    out[(long)r * N + n0 + g] = f2b(MX ? d[c2] : __fmul_rn(d[c2], f));
    out[(long)r * N + n0 + g + 8] = f2b(MX ? d[2 + c2] : __fmul_rn(d[2 + c2], f));
  }
}
#define EXPERT(NAME, MX, TPB, KS)                                                                                \
  extern "C" __global__ void __launch_bounds__(32 * TPB * KS) NAME(                                              \
      const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,  \
      int adiv, const int* __restrict__ grp, const uint64_t* __restrict__ slot_table, long w_off, long s_off,     \
      int N, int K, const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out) {                        \
    expert_body<MX, TPB, KS>(codes, ascales, amax_act, adiv, grp, slot_table, w_off, s_off, N, K, amax_w, rcp, out); \
  }
EXPERT(k_expert_nvfp4_w13, false, 1, 4)   // K = 2304: 36 k64 steps, 9 per warp
EXPERT(k_expert_nvfp4_w2, false, 2, 2)    // K = 1152: 18 steps, 9 per warp
EXPERT(k_expert_mxfp8_w13, true, 1, 4)    // K = 2304: 72 k32 steps, 18 per warp
EXPERT(k_expert_mxfp8_w2, true, 2, 2)     // K = 1152: 36 steps, 18 per warp

// ------------------------------------------------------------------------------------------------
// Staged variant (same arithmetic, same bits): the CTA's weight rows (16 TPB rows, contiguous in the
// slot) and their scale rows are fetched by TMA bulk copies into shared memory (rows padded by 16 B
// against bank conflicts) BEFORE griddepcontrol.wait, so with programmatic dependent launch the weight
// stream starts while the previous kernel (the activation quantizer) still runs. grp must come from a
// kernel that completed before the previous one passed its own griddepcontrol.wait (k_group launched
// before the quantizer). Dynamic shared memory: expert_smem_bytes(MX, TPB, K).
// ------------------------------------------------------------------------------------------------
#ifdef INKLING_BULK_EXPERT_ENTRIES
template <bool MX, int TPB, int KS, bool HostRows = false, bool CompactTile = false>
#else
template <bool MX, int TPB, int KS, bool HostRows = false>
#endif
DEV void expert_body_staged(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,
                            int adiv, const int* __restrict__ grp, const uint64_t* __restrict__ slot_table, long w_off, long s_off,
                            int N, int K, const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out,
                            uint64_t arena_lo = 0, uint64_t arena_hi = 0) {
  __shared__ float red[TPB][KS > 1 ? KS - 1 : 1][32][4];
  __shared__ __align__(8) uint64_t bar;
  extern __shared__ __align__(128) uint8_t ex_dyn[];
  const int g_ = blockIdx.y;
  if (g_ >= grp[0]) return;
  const int* G = grp + 1 + g_ * 9;
  const int e = G[0];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tl = warp / KS, part = warp % KS;
  constexpr int ROWS = 16 * TPB;
#ifdef INKLING_BULK_EXPERT_ENTRIES
  const int RB = MX ? K : K / 2, SB = MX ? K / 32 : K / 16;
  const int nbase = blockIdx.x * ROWS, n0 = nbase + tl * 16;
  const uint8_t* slot = reinterpret_cast<const uint8_t*>(slot_table[e]);
  const bool mapped = HostRows && (slot_table[e] < arena_lo || slot_table[e] >= arena_hi);
  const bool compact = CompactTile && mapped, host = !CompactTile && mapped;
  const int RS = compact ? RB : RB + 16;
  if (host) {
#else
  const int RB = MX ? K : K / 2, RS = RB + 16, SB = MX ? K / 32 : K / 16;
  const int nbase = blockIdx.x * ROWS, n0 = nbase + tl * 16;
  const uint8_t* slot = reinterpret_cast<const uint8_t*>(slot_table[e]);
  const bool host = HostRows && (slot_table[e] < arena_lo || slot_table[e] >= arena_hi);
  if (host) {
#endif
    // Four warps load contiguous 16-byte words from the mapped expert. Keep the ordinary
    // shared row stride and scale plane so the MMA operands and reduction are identical.
    for (int row = warp; row < ROWS; row += TPB * KS) {
      const uint4* src = reinterpret_cast<const uint4*>(slot + w_off + (long)(nbase + row) * RB);
      uint4* dst = reinterpret_cast<uint4*>(ex_dyn + row * RS);
      for (int word = lane; word < RB / 16; word += 32) dst[word] = src[word];
    }
    const uint4* src = reinterpret_cast<const uint4*>(slot + s_off + (long)nbase * SB);
    uint4* dst = reinterpret_cast<uint4*>(ex_dyn + ROWS * RS);
    for (int word = threadIdx.x; word < ROWS * SB / 16; word += 32 * TPB * KS) dst[word] = src[word];
  }
  const unsigned ba = (unsigned)__cvta_generic_to_shared(&bar);
  if (!host && threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(ba));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  if (!host && warp == 0) {
    if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(ba), "r"(ROWS * (RB + SB)));
    __syncwarp();
#ifdef INKLING_BULK_EXPERT_ENTRIES
    if (compact) {
      // Cold weights and scales each occupy one contiguous range for the entire output tile.
      if (lane == 0)
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     :: "r"((unsigned)__cvta_generic_to_shared(ex_dyn)),
                        "l"(slot + w_off + (long)nbase * RB), "r"(ROWS * RB), "r"(ba) : "memory");
    } else
#endif
    for (int r = lane; r < ROWS; r += 32)
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                       (unsigned)__cvta_generic_to_shared(ex_dyn + r * RS)),
                   "l"(slot + w_off + (long)(nbase + r) * RB), "r"(RB), "r"(ba)
                   : "memory");
    if (lane == 0)
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                       (unsigned)__cvta_generic_to_shared(ex_dyn + ROWS * RS)),
                   "l"(slot + s_off + (long)nbase * SB), "r"(ROWS * SB), "r"(ba)
                   : "memory");
  }
  const int col = G[1 + g];  // this lane's B column (row r of the group) or -1
  const int arow = col < 0 ? 0 : col / adiv;
  const uint32_t live = col < 0 ? 0u : 0xffffffffu;
  pdl_wait();  // activations (codes, scales, amax) come from the previous kernel
  if (!host) {
    unsigned done = 0;
    while (!done)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n"
                   : "=r"(done)
                   : "r"(ba)
                   : "memory");
  }
  pdl_trigger();
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  const uint8_t* wa = ex_dyn + (tl * 16 + g) * RS;
  const uint8_t* wb = wa + 8 * RS;
  const uint8_t* sfr = ex_dyn + ROWS * RS + (tl * 16 + g + 8 * (lane & 1)) * SB;
  if (!MX) {
    const int KB = K / 2, KSB = K / 16, steps = K / 64, per = steps / KS;
    const uint8_t* bq = codes + (long)arow * KB;
    const uint8_t* bs = ascales + (long)arow * KSB;
#pragma unroll 3
    for (int s = part * per; s < (part + 1) * per; ++s) {
      const int off = s * 32 + 4 * t;
      const uint32_t a[4] = {*reinterpret_cast<const unsigned*>(wa + off), *reinterpret_cast<const unsigned*>(wb + off),
                             *reinterpret_cast<const unsigned*>(wa + off + 16), *reinterpret_cast<const unsigned*>(wb + off + 16)};
      const uint32_t sfa = *reinterpret_cast<const unsigned*>(sfr + s * 4);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bq + off) & live, b1 = *reinterpret_cast<const uint32_t*>(bq + off + 16) & live;
      const uint32_t sfb = *reinterpret_cast<const uint32_t*>(bs + s * 4) & live;
      mma_nvf4(d, a, b0, b1, sfa, sfb);
    }
  } else {
    const int KSB = K / 32, steps = K / 32, per = steps / KS;
    const uint8_t* bq = codes + (long)arow * K;
    const uint8_t* bs = ascales + (long)arow * KSB;
#pragma unroll 3
    for (int s = part * per; s < (part + 1) * per; ++s) {
      const int off = s * 32 + 8 * t;
      const uint2 ua = *reinterpret_cast<const uint2*>(wa + off), ub = *reinterpret_cast<const uint2*>(wb + off);
      const uint32_t a[4] = {ua.x, ub.x, ua.y, ub.y};
      const uint32_t sfa = sfr[s];
      const uint2 bv = *reinterpret_cast<const uint2*>(bq + off);
      const uint32_t b0 = bv.x & live, b1 = bv.y & live;
      const uint32_t sfb = live ? bs[s] : 0u;
      mma_mxf8(d, a, b0, b1, sfa, sfb);
    }
  }
  if (KS > 1) {
    if (part > 0)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[tl][part - 1][lane][i] = d[i];
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int p = 0; p < KS - 1; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] += red[tl][p][lane][i];
  }
#pragma unroll
  for (int c2 = 0; c2 < 2; ++c2) {
    const int r = G[1 + 2 * t + c2];
    if (r < 0) continue;
    float f = 1.0f;
    if (!MX) f = __fmul_rn(__fmul_rn(amax_act[r / adiv], amax_w[e]), rcp);
    out[(long)r * N + n0 + g] = f2b(MX ? d[c2] : __fmul_rn(d[c2], f));
    out[(long)r * N + n0 + g + 8] = f2b(MX ? d[2 + c2] : __fmul_rn(d[2 + c2], f));
  }
}
#define EXPERT_S(NAME, MX, TPB, KS)                                                                              \
  extern "C" __global__ void __launch_bounds__(32 * TPB * KS) NAME(                                              \
      const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,  \
      int adiv, const int* __restrict__ grp, const uint64_t* __restrict__ slot_table, long w_off, long s_off,     \
      int N, int K, const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out) {                        \
    expert_body_staged<MX, TPB, KS>(codes, ascales, amax_act, adiv, grp, slot_table, w_off, s_off, N, K, amax_w, rcp, out); \
  }
// dynamic smem: 16 TPB rows x (row bytes + 16) + 16 TPB scale rows
EXPERT_S(k_expert_nvfp4_w13_s, false, 1, 4)  // 16 x 1168 + 16 x 144 = 20992 B
EXPERT_S(k_expert_nvfp4_w2_s, false, 2, 2)   // 32 x 592 + 32 x 72 = 21248 B
EXPERT_S(k_expert_mxfp8_w13_s, true, 1, 4)   // 16 x 2320 + 16 x 72 = 38272 B
EXPERT_S(k_expert_mxfp8_w2_s, true, 2, 2)    // 32 x 1168 + 32 x 36 = 38528 B

// Built into an opt-in module with its own entry points. Stock callers keep their original ABI.
#ifdef INKLING_HOST_EXPERT_ENTRIES
#define HOST_EXPERT(NAME, MX, TPB, KS)                                                                \
  extern "C" __global__ void __launch_bounds__(32 * TPB * KS) NAME(                                   \
      const uint8_t* codes, const uint8_t* ascales, const float* amax_act, int adiv, const int* grp,   \
      const uint64_t* slot_table, long w_off, long s_off, int N, int K, const float* amax_w,           \
      float rcp, bf16* out, uint64_t arena_lo, uint64_t arena_hi) {                                    \
    expert_body_staged<MX, TPB, KS, true>(codes, ascales, amax_act, adiv, grp, slot_table, w_off,      \
                                          s_off, N, K, amax_w, rcp, out, arena_lo, arena_hi);          \
  }
HOST_EXPERT(k_expert_nvfp4_w13_host_s, false, 1, 4)
HOST_EXPERT(k_expert_nvfp4_w2_host_s, false, 2, 2)
HOST_EXPERT(k_expert_mxfp8_w13_host_s, true, 1, 4)
HOST_EXPERT(k_expert_mxfp8_w2_host_s, true, 2, 2)
#undef HOST_EXPERT
#endif
#ifdef INKLING_BULK_EXPERT_ENTRIES
#define HOST_EXPERT(NAME, MX, TPB, KS, COMPACT)                                                       \
  extern "C" __global__ void __launch_bounds__(32 * TPB * KS) NAME(                                   \
      const uint8_t* codes, const uint8_t* ascales, const float* amax_act, int adiv, const int* grp,   \
      const uint64_t* slot_table, long w_off, long s_off, int N, int K, const float* amax_w,           \
      float rcp, bf16* out, uint64_t arena_lo, uint64_t arena_hi) {                                    \
    expert_body_staged<MX, TPB, KS, true, COMPACT>(codes, ascales, amax_act, adiv, grp, slot_table,   \
                                   w_off, s_off, N, K, amax_w, rcp, out, arena_lo, arena_hi);         \
  }
HOST_EXPERT(k_expert_nvfp4_w13_bulk_s, false, 1, 4, true)
HOST_EXPERT(k_expert_nvfp4_w2_bulk_s, false, 2, 2, true)
HOST_EXPERT(k_expert_mxfp8_w13_bulk_s, true, 1, 4, true)
HOST_EXPERT(k_expert_mxfp8_w2_bulk_s, true, 2, 2, true)
#undef HOST_EXPERT
#endif

// ================================================================================================
// PREFILL (wide-n) expert GEMMs. Rows are grouped per expert (k_group_wide); a CTA stages MT 16-row
// weight tiles (TMA, padded rows, as the staged decode kernels) and multiplies them with up to 64 of
// the expert's activation rows (4 warps x 2 n-tiles of 8), so each weight byte is read once per 64
// rows. Per output element the arithmetic is the decode kernels': KS partial chains of `per` k-steps
// (mma accumulate, from 0), summed part 0 + part 1 + ... in order, then the NVFP4 scale product and
// bf16 rounding; mma columns are independent, so the bits equal k_expert_*_w13/w2(_s) for every row.
// ================================================================================================
// k_group_wide: ids [R] -> cnt[128], start[128] (exclusive prefix), perm[R] (rows of expert e at
// perm[start[e] ..], order irrelevant for the bits), items: [0] = n, then (e, off) pairs, one per 64
// rows of an expert. One block of 1024 threads. ws: int scratch [128].
extern "C" __global__ void __launch_bounds__(1024) k_group_wide(const int* __restrict__ ids, int R, int* __restrict__ start,
                                                                 int* __restrict__ cnt_out, int* __restrict__ perm,
                                                                 int* __restrict__ items) {
  __shared__ int cnt[128], st[128], fill[128];
  pdl_wait();
  pdl_trigger();
  for (int e = threadIdx.x; e < 128; e += blockDim.x) cnt[e] = 0, fill[e] = 0;
  __syncthreads();
  for (int r = threadIdx.x; r < R; r += blockDim.x) atomicAdd(&cnt[ids[r]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0, n = 0;
    for (int e = 0; e < 128; ++e) {
      st[e] = acc;
      for (int o = 0; o < cnt[e]; o += 64) items[1 + 2 * n] = e, items[2 + 2 * n] = o, ++n;
      acc += cnt[e];
    }
    items[0] = n;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 128; e += blockDim.x) start[e] = st[e], cnt_out[e] = cnt[e];
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    const int e = ids[r];
    perm[st[e] + atomicAdd(&fill[e], 1)] = r;
  }
}
template <bool MX, int MT, int KS, int NQ>
DEV void expert_wide_body(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,
                          int adiv, const int* __restrict__ start, const int* __restrict__ cnt, const int* __restrict__ perm,
                          const int* __restrict__ items, const uint64_t* __restrict__ slot_table, long w_off, long s_off, int N,
                          int K, const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out) {
  __shared__ __align__(8) uint64_t bar;
  extern __shared__ __align__(128) uint8_t ex_dyn[];
  pdl_wait();
  const int it = blockIdx.y;
  if (it >= items[0]) return;
  const int e = items[1 + 2 * it], off = items[2 + 2 * it];
  const int ncol = min(64, cnt[e] - off);
  const int* rows = perm + start[e] + off;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  constexpr int ROWS = 16 * MT;
  const int RB = MX ? K : K / 2, RS = RB + 16, SB = MX ? K / 32 : K / 16;
  const int nbase = blockIdx.x * ROWS;
  const uint8_t* slot = reinterpret_cast<const uint8_t*>(slot_table[e]);
  const unsigned ba = (unsigned)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(ba));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  if (warp == 0) {
    if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(ba), "r"(ROWS * (RB + SB)));
    __syncwarp();
    for (int r = lane; r < ROWS; r += 32)
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                       (unsigned)__cvta_generic_to_shared(ex_dyn + r * RS)),
                   "l"(slot + w_off + (long)(nbase + r) * RB), "r"(RB), "r"(ba)
                   : "memory");
    if (lane == 0)
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                       (unsigned)__cvta_generic_to_shared(ex_dyn + ROWS * RS)),
                   "l"(slot + s_off + (long)nbase * SB), "r"(ROWS * SB), "r"(ba)
                   : "memory");
  }
  pdl_trigger();
  // this lane's B columns: n-tile j = NQ warp + q, column g (64 / (8 NQ) warps)
  int colr[NQ];
  uint32_t live[NQ];
  const uint8_t *bq[NQ], *bs[NQ];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const int c = (NQ * warp + q) * 8 + g;
    colr[q] = c < ncol ? rows[c] : -1;
    live[q] = colr[q] < 0 ? 0u : 0xffffffffu;
    const int arow = colr[q] < 0 ? 0 : colr[q] / adiv;
    bq[q] = codes + (long)arow * (MX ? K : K / 2);
    bs[q] = ascales + (long)arow * SB;
  }
  {
    unsigned done = 0;
    while (!done)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n"
                   : "=r"(done)
                   : "r"(ba)
                   : "memory");
  }
  float tot[MT][NQ][4];
  const int steps = MX ? K / 32 : K / 64, per = steps / KS;
#pragma unroll 1
  for (int p = 0; p < KS; ++p) {
    float acc[MT][NQ][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int q = 0; q < NQ; ++q) acc[m][q][0] = acc[m][q][1] = acc[m][q][2] = acc[m][q][3] = 0.f;
#pragma unroll 3
    for (int s = p * per; s < (p + 1) * per; ++s) {
      uint32_t b0[NQ], b1[NQ], sfb[NQ];
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        if (!MX) {
          const int o = s * 32 + 4 * t;
          b0[q] = *reinterpret_cast<const uint32_t*>(bq[q] + o) & live[q];
          b1[q] = *reinterpret_cast<const uint32_t*>(bq[q] + o + 16) & live[q];
          sfb[q] = *reinterpret_cast<const uint32_t*>(bs[q] + s * 4) & live[q];
        } else {
          const uint2 bv = *reinterpret_cast<const uint2*>(bq[q] + s * 32 + 8 * t);
          b0[q] = bv.x & live[q], b1[q] = bv.y & live[q];
          sfb[q] = live[q] ? bs[q][s] : 0u;
        }
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint8_t* wa = ex_dyn + (m * 16 + g) * RS;
        const uint8_t* wb = wa + 8 * RS;
        const uint8_t* sfr = ex_dyn + ROWS * RS + (m * 16 + g + 8 * (lane & 1)) * SB;
        uint32_t a[4], sfa;
        if (!MX) {
          const int o = s * 32 + 4 * t;
          a[0] = *reinterpret_cast<const unsigned*>(wa + o), a[1] = *reinterpret_cast<const unsigned*>(wb + o);
          a[2] = *reinterpret_cast<const unsigned*>(wa + o + 16), a[3] = *reinterpret_cast<const unsigned*>(wb + o + 16);
          sfa = *reinterpret_cast<const unsigned*>(sfr + s * 4);
        } else {
          const int o = s * 32 + 8 * t;
          const uint2 ua = *reinterpret_cast<const uint2*>(wa + o), ub = *reinterpret_cast<const uint2*>(wb + o);
          a[0] = ua.x, a[1] = ub.x, a[2] = ua.y, a[3] = ub.y;
          sfa = sfr[s];
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          if (MX) mma_mxf8(acc[m][q], a, b0[q], b1[q], sfa, sfb[q]);
          else mma_nvf4(acc[m][q], a, b0[q], b1[q], sfa, sfb[q]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i) tot[m][q][i] = p == 0 ? acc[m][q][i] : tot[m][q][i] + acc[m][q][i];
  }
  // outputs: element (m, q, i): weight row nbase + 16 m + g (+8 for i >= 2), column 2t + (i & 1) of n-tile q
#pragma unroll
  for (int q = 0; q < NQ; ++q)
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      const int c = (NQ * warp + q) * 8 + 2 * t + c2;
      if (c >= ncol) continue;
      const int r = rows[c];
      float f = 1.0f;
      if (!MX) f = __fmul_rn(__fmul_rn(amax_act[r / adiv], amax_w[e]), rcp);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int n0 = nbase + 16 * m;
        out[(long)r * N + n0 + g] = f2b(MX ? tot[m][q][c2] : __fmul_rn(tot[m][q][c2], f));
        out[(long)r * N + n0 + g + 8] = f2b(MX ? tot[m][q][2 + c2] : __fmul_rn(tot[m][q][2 + c2], f));
      }
    }
}
#define EXPERT_W(NAME, MX, MT, KS)                                                                               \
  extern "C" __global__ void __launch_bounds__(256) NAME(                                                       \
      const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,  \
      int adiv, const int* __restrict__ start, const int* __restrict__ cnt, const int* __restrict__ perm,           \
      const int* __restrict__ items, const uint64_t* __restrict__ slot_table, long w_off, long s_off, int N, int K, \
      const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out) {                                     \
    expert_wide_body<MX, MT, KS, 1>(codes, ascales, amax_act, adiv, start, cnt, perm, items, slot_table, w_off, s_off, N, K, \
                                 amax_w, rcp, out);                                                              \
  }
// grid (N / (16 MT), max items = R / 64 + 128), block 256 (8 warps x one 8-column n-tile), dynamic smem 16 MT (row bytes + 16 + scale bytes)
EXPERT_W(k_expert_nvfp4_w13_wide, false, 2, 4)  // 32 x (1168 + 144) = 41984 B
EXPERT_W(k_expert_nvfp4_w2_wide, false, 2, 2)   // 32 x (592 + 72) = 21248 B
EXPERT_W(k_expert_mxfp8_w13_wide, true, 1, 4)   // 16 x (2320 + 72) = 38272 B
EXPERT_W(k_expert_mxfp8_w2_wide, true, 2, 2)    // 32 x (1168 + 36) = 38528 B

// ------------------------------------------------------------------------------------------------
// Thread-block-cluster helpers (sm_90+): distributed shared memory and the cluster barrier.
DEV uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// store v into CTA `rank`'s copy of the shared variable at local address p
DEV void cl_st(const float* p, uint32_t rank, float v) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(v) : "memory");
}

// ================================================================================================
// SMALL OPS. One block of 256 threads per token; thread owns elements c = tid + 256 j, j = 0..8
// (D = 2304). Reductions: per-thread sum over j in order, warp xor tree (16, 8, 4, 2, 1), then the
// 8 warp partials summed in warp order. All fp32; a row's result does not depend on T.
// ================================================================================================
#define SD 2304
#define SJ 9
// reduce NV values per thread at once (one barrier pair). sh: [8][NV] floats, shared
template <int NV>
DEV void block_sum_vec(float (&v)[NV], float* sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v[i] += __shfl_xor_sync(0xffffffff, v[i], o);
  }
  __syncthreads();
  if (lane == 0)
#pragma unroll
    for (int i = 0; i < NV; ++i) sh[warp * NV + i] = v[i];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    float s = sh[i];
#pragma unroll
    for (int w = 1; w < 8; ++w) s += sh[w * NV + i];
    v[i] = s;
  }
}

// attn_res mix (fast): N sources xv[n][j] (fp32 values), Q queries (fp32 [Q][D], pre-scaled),
// rstd per source, softmax over sources, mix; optional RMSNorm with norms[q] -> bf16, else fp32.
struct Norms {
  const bf16* w[4];  // per query (may all be null: fp32 output)
};
template <int N>
DEV void attn_res_fast_n(const float (&xv)[9][SJ], const float* __restrict__ queries, int Q, int T, int t,
                         const Norms& nm, float norm_eps, float eps, void* __restrict__ out) {
  __shared__ float sh[8 * 45];
  // sumsq per source and q . x per (query, source), all reduced together
  float acc[45];
#pragma unroll
  for (int i = 0; i < 45; ++i) acc[i] = 0.f;
  float qv[4][SJ];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi)
#pragma unroll
    for (int j = 0; j < SJ; ++j) qv[qi][j] = qi < Q ? queries[(long)qi * SD + threadIdx.x + 256 * j] : 0.f;
#pragma unroll
  for (int n = 0; n < 9; ++n) {
    if (n >= N) break;
#pragma unroll
    for (int j = 0; j < SJ; ++j) {
      acc[n] = fmaf(xv[n][j], xv[n][j], acc[n]);
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) acc[9 + qi * 9 + n] = fmaf(qv[qi][j], xv[n][j], acc[9 + qi * 9 + n]);
    }
  }
  block_sum_vec<45>(acc, sh);
  float rstd[9];
#pragma unroll
  for (int n = 0; n < 9; ++n) rstd[n] = n < N ? rsqrtf(__fadd_rn(__fdiv_rn(acc[n], (float)SD), eps)) : 0.f;
  float mixall[4][SJ];
  float nss[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    nss[qi] = 0.f;
    if (qi >= Q) continue;
    float logit[9], m = -INFINITY;
#pragma unroll
    for (int n = 0; n < 9; ++n) {
      logit[n] = n < N ? __fmul_rn(acc[9 + qi * 9 + n], rstd[n]) : -INFINITY;
      m = fmaxf(m, logit[n]);
    }
    float e[9], s = 0.f;
#pragma unroll
    for (int n = 0; n < 9; ++n) {
      e[n] = n < N ? expf(__fsub_rn(logit[n], m)) : 0.f;
      s += e[n];
    }
    float w[9];
#pragma unroll
    for (int n = 0; n < 9; ++n) w[n] = n < N ? __fmul_rn(__fdiv_rn(e[n], s), rstd[n]) : 0.f;
#pragma unroll
    for (int j = 0; j < SJ; ++j) {
      float a = 0.f;
#pragma unroll
      for (int n = 0; n < 9; ++n)
        if (n < N) a = fmaf(w[n], xv[n][j], a);
      mixall[qi][j] = a;
      nss[qi] = fmaf(a, a, nss[qi]);
    }
  }
  if (nm.w[0]) block_sum_vec<4>(nss, sh);
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    if (qi >= Q) continue;
    if (!nm.w[0]) {
      float* o = reinterpret_cast<float*>(out) + ((long)qi * T + t) * SD;
#pragma unroll
      for (int j = 0; j < SJ; ++j) o[threadIdx.x + 256 * j] = mixall[qi][j];
    } else {
      const float r = rsqrtf(__fadd_rn(__fdiv_rn(nss[qi], (float)SD), norm_eps));
      bf16* o = reinterpret_cast<bf16*>(out) + ((long)qi * T + t) * SD;
#pragma unroll
      for (int j = 0; j < SJ; ++j) {
        const int i = threadIdx.x + 256 * j;
        o[i] = f2b(__fmul_rn(__fmul_rn(mixall[qi][j], r), b2f(nm.w[qi][i])));
      }
    }
  }
}
// sources: blocks [0, nb) from src, then `last` (fp32 values given, or src.last (+ src.addend))
template <int N>
DEV void load_sources_n(const ResSrc& src, int t, float (&xv)[9][SJ], const float* extra_last /* [SJ] or null */) {
#pragma unroll
  for (int n = 0; n < N - 1; ++n)
#pragma unroll
    for (int j = 0; j < SJ; ++j) xv[n][j] = b2f(src.blocks[n][(long)t * src.stride + threadIdx.x + 256 * j]);
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    float v;
    if (extra_last) v = extra_last[j];
    else {
      v = b2f(src.last[(long)t * src.stride + threadIdx.x + 256 * j]);
      if (src.addend) v = __fadd_rn(v, b2f(src.addend[(long)t * src.stride + threadIdx.x + 256 * j]));
    }
    xv[N - 1][j] = v;
  }
}
template <int N>
DEV void attn_res_n(const ResSrc& src, int t, const float* extra_last, const float* __restrict__ queries, int Q, int T,
                    const Norms& nm, float norm_eps, float eps, void* __restrict__ out) {
  float xv[9][SJ];
  load_sources_n<N>(src, t, xv, extra_last);
  attn_res_fast_n<N>(xv, queries, Q, T, t, nm, norm_eps, eps, out);
}
// N = src.nb + 1 sources, dispatched to a compile-time count (values stay in registers)
DEV void attn_res_any(const ResSrc& src, int t, const float* extra_last, const float* __restrict__ queries, int Q, int T,
                      const Norms& nm, float norm_eps, float eps, void* __restrict__ out) {
  switch (src.nb + 1) {
    case 1: attn_res_n<1>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 2: attn_res_n<2>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 3: attn_res_n<3>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 4: attn_res_n<4>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 5: attn_res_n<5>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 6: attn_res_n<6>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 7: attn_res_n<7>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    case 8: attn_res_n<8>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
    default: attn_res_n<9>(src, t, extra_last, queries, Q, T, nm, norm_eps, eps, out); break;
  }
}

// drop-in for e_attn_res (same arguments; `norm` = [Q][D] contiguous norm weights or null)
extern "C" __global__ void __launch_bounds__(256) k_attn_res(ResSrc src, const float* __restrict__ queries, int Q, int T,
                                                            const bf16* __restrict__ norm, float norm_eps, float eps,
                                                            void* __restrict__ out) {
  pdl_wait();
  pdl_trigger();
  Norms nm;
  for (int q = 0; q < 4; ++q) nm.w[q] = norm ? norm + (long)q * SD : nullptr;
  attn_res_any(src, blockIdx.x, nullptr, queries, Q, T, nm, norm_eps, eps, out);
}

// static conv (e_static_conv's arithmetic, bit-identical): the 4 tap rows of token t are resolved once
// (ring slot / this call's rows / zero), then every element reads them
struct Taps {
  const bf16* row[4];  // null = position < 0
};
DEV Taps sconv_taps(const bf16* __restrict__ x, const RowSrc& hist, int C, int t) {
  Taps tp;
  const long p = hist.n0 + t;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const long q = p - 3 + k;
    if (q < 0) tp.row[k] = nullptr;
    else if (q >= hist.n0) tp.row[k] = x + (q - hist.n0) * C;
    else tp.row[k] = reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes);
  }
  return tp;
}
DEV float sconv_elem(const Taps& tp, const bf16* __restrict__ w, int c, float scale) {
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) acc = fmaf(tp.row[k] ? b2f(tp.row[k][c]) : 0.0f, b2f(w[c * 4 + k]), acc);
  return b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(tp.row[3][c])), scale)));
}

// post-attention: attn_out = static_conv(attn_proj); mix = attn_res over the stack with
//   first: blocks = src.blocks[0..nb), last = attn_out          (src.last ignored)
//   else : blocks = src.blocks[0..nb), last = src.last + attn_out
// one launch replaces e_static_conv + e_attn_res
extern "C" __global__ void __launch_bounds__(256) k_post_attn(const bf16* __restrict__ attn_proj, RowSrc hist,
                                                             const bf16* __restrict__ conv_w, float scale, int first,
                                                             bf16* __restrict__ attn_out, ResSrc src,
                                                             const float* __restrict__ queries, int T, Norms nm,
                                                             float norm_eps, float eps, void* __restrict__ mix) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x;
  const Taps tp = sconv_taps(attn_proj, hist, SD, t);
  float last[SJ];
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    const int c = threadIdx.x + 256 * j;
    const float y = sconv_elem(tp, conv_w, c, scale);
    attn_out[(long)t * SD + c] = f2b(y);
    last[j] = first ? y : __fadd_rn(b2f(src.last[(long)t * src.stride + c]), y);
  }
  attn_res_any(src, t, last, queries, 1, T, nm, norm_eps, eps, mix);
}

// post-MoE: y = static_conv(moe_out); new = bf16((first ? attn_out : partial + attn_out) + y), written
// to `partial_out`; next inputs = attn_res(blocks = src.blocks[0..nb), last = new) with Q queries.
// one launch replaces e_static_conv + e_residual + e_attn_res
extern "C" __global__ void __launch_bounds__(256) k_post_moe(const bf16* __restrict__ moe_out, RowSrc hist,
                                                            const bf16* __restrict__ conv_w, float scale, int first,
                                                            const bf16* __restrict__ partial, const bf16* __restrict__ attn_out,
                                                            bf16* __restrict__ partial_out, ResSrc src,
                                                            const float* __restrict__ queries, int Q, int T, Norms nm,
                                                            float norm_eps, float eps, void* __restrict__ next_buf) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x;
  const Taps tp = sconv_taps(moe_out, hist, SD, t);
  float last[SJ];
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    const int c = threadIdx.x + 256 * j;
    const long i = (long)t * SD + c;
    const float y = sconv_elem(tp, conv_w, c, scale);
    const float acc = first ? b2f(attn_out[i]) : __fadd_rn(b2f(partial[i]), b2f(attn_out[i]));
    const bf16 nv = f2b(__fadd_rn(acc, y));
    partial_out[i] = nv;
    last[j] = b2f(nv);
  }
  attn_res_any(src, t, last, queries, Q, T, nm, norm_eps, eps, next_buf);
}

// ================================================================================================
// Cluster variants of the attn_res family (fast mode): one 8-CTA cluster per token, block 288, thread
// (rank r, j) owns the single element c = 288 r + j. The 45 per-source / per-query reductions are
// summed per CTA (warp xor tree, 9 warps in order), exchanged through distributed shared memory and
// summed over the 8 CTAs in rank order; the output norm the same way. Per element the mix is
// attn_res_fast_n's; only the fp32 order of the row reductions differs (fast-mode tolerance).
//   grid (8, T), cluster (8, 1, 1), block 288. Same arguments as the 256-thread kernels.
// ================================================================================================
#define AR_T 288
template <int NV>
DEV void ar_cluster_sum(float (&v)[NV], float (*sh)[NV] /* [9][NV] */, float (*part)[NV] /* [8][NV] */, uint32_t rank, bool& started) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < NV; ++i)
#pragma unroll
    for (int o = 16; o; o >>= 1) v[i] += __shfl_xor_sync(0xffffffff, v[i], o);
  if (lane == 0)
#pragma unroll
    for (int i = 0; i < NV; ++i) sh[warp][i] = v[i];
  __syncthreads();
  if (!started) { cl_wait(); started = true; }  // matches the relaxed arrive at kernel start
  for (int k = threadIdx.x; k < 8 * NV; k += AR_T) {
    const int i = k % NV, dst = k / NV;
    float s = sh[0][i];
#pragma unroll
    for (int w = 1; w < 9; ++w) s += sh[w][i];
    cl_st(&part[rank][i], dst, s);
  }
  cl_arrive();
  cl_wait();
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    float s = part[0][i];
#pragma unroll
    for (int r = 1; r < 8; ++r) s += part[r][i];
    v[i] = s;
  }
}
template <int N>
DEV void attn_res_c8_n(const float (&xv)[9], const float* __restrict__ queries, int Q, int T, int t, int c, uint32_t rank,
                       const Norms& nm, float norm_eps, float eps, void* __restrict__ out) {
  __shared__ float sh[9][45];
  __shared__ float part[8][45];
  __shared__ float sh4[9][4];
  __shared__ float part4[8][4];
  bool started = false;
  float acc[45];
#pragma unroll
  for (int i = 0; i < 45; ++i) acc[i] = 0.f;
  float qv[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) qv[qi] = qi < Q ? queries[(long)qi * SD + c] : 0.f;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    acc[n] = xv[n] * xv[n];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) acc[9 + qi * 9 + n] = qv[qi] * xv[n];
  }
  ar_cluster_sum<45>(acc, sh, part, rank, started);
  float rstd[9];
#pragma unroll
  for (int n = 0; n < 9; ++n) rstd[n] = n < N ? rsqrtf(__fadd_rn(__fdiv_rn(acc[n], (float)SD), eps)) : 0.f;
  float mixv[4], nss[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    nss[qi] = 0.f;
    mixv[qi] = 0.f;
    if (qi >= Q) continue;
    float logit[9], m = -INFINITY;
#pragma unroll
    for (int n = 0; n < 9; ++n) {
      logit[n] = n < N ? __fmul_rn(acc[9 + qi * 9 + n], rstd[n]) : -INFINITY;
      m = fmaxf(m, logit[n]);
    }
    float e[9], s = 0.f;
#pragma unroll
    for (int n = 0; n < 9; ++n) {
      e[n] = n < N ? expf(__fsub_rn(logit[n], m)) : 0.f;
      s += e[n];
    }
    float a = 0.f;
#pragma unroll
    for (int n = 0; n < 9; ++n)
      if (n < N) a = fmaf(__fmul_rn(__fdiv_rn(e[n], s), rstd[n]), xv[n], a);
    mixv[qi] = a;
    nss[qi] = a * a;
  }
  if (nm.w[0]) ar_cluster_sum<4>(nss, sh4, part4, rank, started);
  if (!started) cl_wait();  // every arrive is matched before exit
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    if (qi >= Q) continue;
    if (!nm.w[0]) {
      reinterpret_cast<float*>(out)[((long)qi * T + t) * SD + c] = mixv[qi];
    } else {
      const float r = rsqrtf(__fadd_rn(__fdiv_rn(nss[qi], (float)SD), norm_eps));
      reinterpret_cast<bf16*>(out)[((long)qi * T + t) * SD + c] = f2b(__fmul_rn(__fmul_rn(mixv[qi], r), b2f(nm.w[qi][c])));
    }
  }
}
// sources for element c: blocks [0, nb), then `last` (given value)
DEV void attn_res_c8_any(const ResSrc& src, int t, int c, float lastv, const float* __restrict__ queries, int Q, int T,
                         uint32_t rank, const Norms& nm, float norm_eps, float eps, void* __restrict__ out) {
  float xv[9];
#pragma unroll
  for (int n = 0; n < 8; ++n) xv[n] = n < src.nb ? b2f(src.blocks[n][(long)t * src.stride + c]) : 0.f;
  switch (src.nb + 1) {
#define AR_CASE(K) case K: xv[K - 1] = lastv; attn_res_c8_n<K>(xv, queries, Q, T, t, c, rank, nm, norm_eps, eps, out); break;
    AR_CASE(1) AR_CASE(2) AR_CASE(3) AR_CASE(4) AR_CASE(5) AR_CASE(6) AR_CASE(7) AR_CASE(8)
    default: xv[8] = lastv; attn_res_c8_n<9>(xv, queries, Q, T, t, c, rank, nm, norm_eps, eps, out); break;
#undef AR_CASE
  }
}
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_attn_res_c8(ResSrc src, const float* __restrict__ queries, int Q, int T,
                                                            const bf16* __restrict__ norm, float norm_eps, float eps,
                                                            void* __restrict__ out) {
  cl_arrive_relaxed();
  pdl_wait();
  pdl_trigger();
  const uint32_t rank = cl_rank();
  const int t = blockIdx.y, c = rank * AR_T + threadIdx.x;
  Norms nm;
  for (int q = 0; q < 4; ++q) nm.w[q] = norm ? norm + (long)q * SD : nullptr;
  float lastv = b2f(src.last[(long)t * src.stride + c]);
  if (src.addend) lastv = __fadd_rn(lastv, b2f(src.addend[(long)t * src.stride + c]));
  attn_res_c8_any(src, t, c, lastv, queries, Q, T, rank, nm, norm_eps, eps, out);
}
template <int Q>
DEV void attn_res_c8_any_q(const ResSrc& src, int t, int c, float lastv, const float* __restrict__ queries, int T,
                           uint32_t rank, const Norms& nm, float norm_eps, float eps, void* __restrict__ out);
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_post_attn_c8(const bf16* __restrict__ attn_proj, RowSrc hist,
                                                             const bf16* __restrict__ conv_w, float scale, int first,
                                                             bf16* __restrict__ attn_out, ResSrc src,
                                                             const float* __restrict__ queries, int T, Norms nm,
                                                             float norm_eps, float eps, void* __restrict__ mix) {
  cl_arrive_relaxed();
  pdl_wait();
  pdl_trigger();
  const uint32_t rank = cl_rank();
  const int t = blockIdx.y, c = rank * AR_T + threadIdx.x;
  const Taps tp = sconv_taps(attn_proj, hist, SD, t);
  const float y = sconv_elem(tp, conv_w, c, scale);
  attn_out[(long)t * SD + c] = f2b(y);
  const float lastv = first ? y : __fadd_rn(b2f(src.last[(long)t * src.stride + c]), y);
  attn_res_c8_any_q<1>(src, t, c, lastv, queries, T, rank, nm, norm_eps, eps, mix);
}
// Fast trimmed cluster attn_res: reduces only N * (Q + 1) values instead of hardcoded 45!
// Shared scratch (sh[9][36], part[8][36], sh4[9][4], part4[8][4]) is passed in so switch arms share 1 allocation.
template <int N, int Q>
DEV void attn_res_c8_nq(const float (&xv)[9], const float* __restrict__ queries, int T, int t, int c, uint32_t rank,
                        const Norms& nm, float norm_eps, float eps, void* __restrict__ out,
                        float (*sh)[36], float (*part)[36], float (*sh4)[4], float (*part4)[4]) {
  constexpr int NV = N * (Q + 1);
  bool started = false;
  float acc[NV];
  float qv[Q];
#pragma unroll
  for (int qi = 0; qi < Q; ++qi) qv[qi] = queries[(long)qi * SD + c];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    acc[n] = xv[n] * xv[n];
#pragma unroll
    for (int qi = 0; qi < Q; ++qi) acc[N + qi * N + n] = qv[qi] * xv[n];
  }
  {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < NV; ++i)
#pragma unroll
      for (int o = 16; o; o >>= 1) acc[i] += __shfl_xor_sync(0xffffffff, acc[i], o);
    if (lane == 0)
#pragma unroll
      for (int i = 0; i < NV; ++i) sh[warp][i] = acc[i];
    __syncthreads();
    cl_wait();
    started = true;
    for (int k = threadIdx.x; k < 8 * NV; k += AR_T) {
      const int i = k % NV, dst = k / NV;
      float s = sh[0][i];
#pragma unroll
      for (int w = 1; w < 9; ++w) s += sh[w][i];
      cl_st(&part[rank][i], dst, s);
    }
    cl_arrive();
    cl_wait();
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      float s = part[0][i];
#pragma unroll
      for (int r = 1; r < 8; ++r) s += part[r][i];
      acc[i] = s;
    }
  }
  float rstd[N];
#pragma unroll
  for (int n = 0; n < N; ++n) rstd[n] = rsqrtf(__fadd_rn(__fdiv_rn(acc[n], (float)SD), eps));
  float mixv[Q], nss[Q];
#pragma unroll
  for (int qi = 0; qi < Q; ++qi) {
    float logit[N], m = -INFINITY;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      logit[n] = __fmul_rn(acc[N + qi * N + n], rstd[n]);
      m = fmaxf(m, logit[n]);
    }
    float e[N], s = 0.f;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      e[n] = expf(__fsub_rn(logit[n], m));
      s += e[n];
    }
    float a = 0.f;
#pragma unroll
    for (int n = 0; n < N; ++n) a = fmaf(__fmul_rn(__fdiv_rn(e[n], s), rstd[n]), xv[n], a);
    mixv[qi] = a;
    nss[qi] = a * a;
  }
  if (nm.w[0]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < Q; ++i)
#pragma unroll
      for (int o = 16; o; o >>= 1) nss[i] += __shfl_xor_sync(0xffffffff, nss[i], o);
    if (lane == 0)
#pragma unroll
      for (int i = 0; i < Q; ++i) sh4[warp][i] = nss[i];
    __syncthreads();
    for (int k = threadIdx.x; k < 8 * Q; k += AR_T) {
      const int i = k % Q, dst = k / Q;
      float s = sh4[0][i];
#pragma unroll
      for (int w = 1; w < 9; ++w) s += sh4[w][i];
      cl_st(&part4[rank][i], dst, s);
    }
    cl_arrive();
    cl_wait();
#pragma unroll
    for (int i = 0; i < Q; ++i) {
      float s = part4[0][i];
#pragma unroll
      for (int r = 1; r < 8; ++r) s += part4[r][i];
      nss[i] = s;
    }
  }
  if (!started) cl_wait();
#pragma unroll
  for (int qi = 0; qi < Q; ++qi) {
    if (!nm.w[0]) {
      reinterpret_cast<float*>(out)[((long)qi * T + t) * SD + c] = mixv[qi];
    } else {
      const float r = rsqrtf(__fadd_rn(__fdiv_rn(nss[qi], (float)SD), norm_eps));
      reinterpret_cast<bf16*>(out)[((long)qi * T + t) * SD + c] = f2b(__fmul_rn(__fmul_rn(mixv[qi], r), b2f(nm.w[qi][c])));
    }
  }
}

template <int Q>
DEV void attn_res_c8_any_q(const ResSrc& src, int t, int c, float lastv, const float* __restrict__ queries, int T,
                           uint32_t rank, const Norms& nm, float norm_eps, float eps, void* __restrict__ out) {
  __shared__ float sh[9][36];
  __shared__ float part[8][36];
  __shared__ float sh4[9][4];
  __shared__ float part4[8][4];
  float xv[9];
#pragma unroll
  for (int n = 0; n < 8; ++n) xv[n] = n < src.nb ? b2f(src.blocks[n][(long)t * src.stride + c]) : 0.f;
  switch (src.nb + 1) {
#define ARQ_CASE(K) case K: xv[K - 1] = lastv; attn_res_c8_nq<K, Q>(xv, queries, T, t, c, rank, nm, norm_eps, eps, out, sh, part, sh4, part4); break;
    ARQ_CASE(1) ARQ_CASE(2) ARQ_CASE(3) ARQ_CASE(4) ARQ_CASE(5) ARQ_CASE(6) ARQ_CASE(7) ARQ_CASE(8)
    default: xv[8] = lastv; attn_res_c8_nq<9, Q>(xv, queries, T, t, c, rank, nm, norm_eps, eps, out, sh, part, sh4, part4); break;
#undef ARQ_CASE
  }
}

// Phase 1 Arm B2: Fused e_combine + k_post_moe_c8 (T=1, trimmed ar_cluster_sum, direct PDL off w2_s!).
// moe_out of row r recomputed from the expert outputs (e_combine's order and rounding): rows t > 0 of a verify step
// read their conv taps this way instead of from moe_out, which other CTAs of the same launch write (task
// verify-row-cost; T = 1 never takes this path).
DEV float combine_row(const bf16* __restrict__ down, long r, int c) {
  float a = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) a = __fadd_rn(a, b2f(down[(r * 8 + s) * SD + c]));
  return b2f(f2b(a));
}
// Task step-bus-gap-4 (INKLING_SMALL_PF): before griddepcontrol.wait, per-thread L2 prefetches of every
// address the combine reads that does not come from its PDL predecessor (w2): the conv history ring rows, the conv
// taps, partial / attn_out / the residual blocks (written by kernels that completed before this one could start), the
// attn_res queries and the next norm weights. Those are DRAM-cold at this point of a step (each visit streams ~60 MB
// through L2), and once the next projection's PDL CTAs start their weight preload the cold loads queue behind it.
// A prefetch only moves bytes into L2; every value is still read after the wait, so the arithmetic is unchanged.
DEV void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
DEV void combine_pf(const RowSrc& hist, const bf16* __restrict__ conv_w, int first, const bf16* __restrict__ partial,
                    const bf16* __restrict__ attn_out, const ResSrc& src, const float* __restrict__ queries, int Q,
                    const Norms& nm, int t, int c) {
  // one prefetch per 32-byte sector: every 16th bf16 element / 8th f32 element of the thread's row slice
  const long i = (long)t * SD + c;
  if ((c & 15) == 0) {
    const long p = hist.n0 + t;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const long q = p - 3 + k;
      if (q >= 0 && q < hist.n0) pf_l2(hist.ring + (q % hist.cap) * (long)hist.row_bytes + 2L * c);
    }
    if (!first && partial) pf_l2(partial + i);
    if (attn_out) pf_l2(attn_out + i);
    for (int n = 0; n < src.nb && n < 8; ++n) pf_l2(src.blocks[n] + (long)t * src.stride + c);
    for (int q = 0; q < Q && q < 4; ++q) if (nm.w[q]) pf_l2(nm.w[q] + c);
  }
  if ((c & 3) == 0) pf_l2(conv_w + c * 4);
  if ((c & 7) == 0) for (int q = 0; q < Q && q < 4; ++q) pf_l2(queries + (long)q * SD + c);
}
// Task step-bus-gap-4 (INKLING_SMALL_PF bit 2): k_post_attn_c8 with combine_pf's prefetches before the wait (attention
// conv ring rows, conv taps, the running block, the residual blocks, the MLP-mix query and norm). Same arithmetic.
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_post_attn_c8_pf(const bf16* __restrict__ attn_proj, RowSrc hist,
                                                             const bf16* __restrict__ conv_w, float scale, int first,
                                                             bf16* __restrict__ attn_out, ResSrc src,
                                                             const float* __restrict__ queries, int T, Norms nm,
                                                             float norm_eps, float eps, void* __restrict__ mix) {
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const int t = blockIdx.y, c = rank * AR_T + threadIdx.x;
  // hist (q < n0), conv taps, src.last (when not first), src blocks, queries [1], norm [1]; attn_out is written, not read
  combine_pf(hist, conv_w, first, src.last, nullptr, src, queries, 1, nm, t, c);
  pdl_wait();
  pdl_trigger();
  const Taps tp = sconv_taps(attn_proj, hist, SD, t);
  const float y = sconv_elem(tp, conv_w, c, scale);
  attn_out[(long)t * SD + c] = f2b(y);
  const float lastv = first ? y : __fadd_rn(b2f(src.last[(long)t * src.stride + c]), y);
  attn_res_c8_any_q<1>(src, t, c, lastv, queries, T, rank, nm, norm_eps, eps, mix);
}
template <bool PF>
DEV void combine_post_moe_c8_body(
    const bf16* __restrict__ down, bf16* __restrict__ moe_out, RowSrc hist, const bf16* __restrict__ conv_w, float scale,
    int first, const bf16* __restrict__ partial, const bf16* __restrict__ attn_out, bf16* __restrict__ partial_out,
    ResSrc src, const float* __restrict__ queries, int Q, int T, Norms nm, float norm_eps, float eps,
    void* __restrict__ next_buf) {
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const int t = blockIdx.y, c = rank * AR_T + threadIdx.x;
  if (PF) combine_pf(hist, conv_w, first, partial, attn_out, src, queries, Q, nm, t, c);
  pdl_wait();
  pdl_trigger();
  const long i = (long)t * SD + c;
  // Fuse e_combine: sum 8 experts in exact order -> write moe_out for conv ring
  float macc = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) macc = __fadd_rn(macc, b2f(down[((long)t * 8 + s) * SD + c]));
  const bf16 mb = f2b(macc);
  moe_out[i] = mb;
  const float m0 = b2f(mb);
  // Static conv with tap 3 already in register!
  const long p = hist.n0 + t;
  float sacc = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const long q = p - 3 + k;
    float v = 0.0f;
    if (q >= 0) {
      if (q >= hist.n0) v = combine_row(down, q - hist.n0, c);  // an earlier row of this call (T >= 2)
      else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
    }
    sacc = fmaf(v, b2f(conv_w[c * 4 + k]), sacc);
  }
  sacc = fmaf(m0, b2f(conv_w[c * 4 + 3]), sacc);
  const float y = b2f(f2b(__fmul_rn(__fadd_rn(sacc, m0), scale)));
  const float acc = first ? b2f(attn_out[i]) : __fadd_rn(b2f(partial[i]), b2f(attn_out[i]));
  const bf16 nv = f2b(__fadd_rn(acc, y));
  partial_out[i] = nv;
  if (Q == 1) attn_res_c8_any_q<1>(src, t, c, b2f(nv), queries, T, rank, nm, norm_eps, eps, next_buf);
  else if (Q == 3) attn_res_c8_any_q<3>(src, t, c, b2f(nv), queries, T, rank, nm, norm_eps, eps, next_buf);
  else attn_res_c8_any(src, t, c, b2f(nv), queries, Q, T, rank, nm, norm_eps, eps, next_buf);
}
#define COMBINE_C8_ARGS const bf16* __restrict__ down, bf16* __restrict__ moe_out, RowSrc hist, const bf16* __restrict__ conv_w, \
    float scale, int first, const bf16* __restrict__ partial, const bf16* __restrict__ attn_out, bf16* __restrict__ partial_out, \
    ResSrc src, const float* __restrict__ queries, int Q, int T, Norms nm, float norm_eps, float eps, void* __restrict__ next_buf
#define COMBINE_C8_PASS down, moe_out, hist, conv_w, scale, first, partial, attn_out, partial_out, src, queries, Q, T, nm, norm_eps, eps, next_buf
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_combine_post_moe_c8(COMBINE_C8_ARGS) {
  combine_post_moe_c8_body<false>(COMBINE_C8_PASS);
}
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_combine_post_moe_c8_pf(COMBINE_C8_ARGS) {
  combine_post_moe_c8_body<true>(COMBINE_C8_PASS);
}

// Phase 1 Arm B3: Fused (e_combine + post_moe_c8) on z=0 AND parallel independent (messages attn_res_c8) on z=1!
// grid (8, T, 2), cluster (8, 1, 1), block 288.
template <bool PF>
DEV void combine_post_moe_msg_c8_body(
    const bf16* __restrict__ down, bf16* __restrict__ moe_out, RowSrc hist, const bf16* __restrict__ conv_w, float scale,
    int first, const bf16* __restrict__ partial, const bf16* __restrict__ attn_out, bf16* __restrict__ partial_out,
    ResSrc src, const float* __restrict__ queries, int Q, int T, Norms nm, float norm_eps, float eps,
    void* __restrict__ next_buf,
    ResSrc msg_src, const float* __restrict__ msg_q, void* __restrict__ msg_out) {
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const int t = blockIdx.y, c = rank * AR_T + threadIdx.x;
  if (blockIdx.z == 1) {
    // Independent of w2_s! No pdl_wait needed — runs immediately while w2_s finishes!
    pdl_trigger();
    __shared__ float msh[9][36];
    __shared__ float mpart[8][36];
    __shared__ float msh4[9][4];
    __shared__ float mpart4[8][4];
    Norms no_nm{};
    float xv[9];
    xv[0] = b2f(msg_src.blocks[0][(long)t * msg_src.stride + c]);
    xv[1] = b2f(msg_src.last[(long)t * msg_src.stride + c]);
    attn_res_c8_nq<2, 4>(xv, msg_q, T, t, c, rank, no_nm, norm_eps, eps, msg_out, msh, mpart, msh4, mpart4);
    return;
  }
  if (PF) combine_pf(hist, conv_w, first, partial, attn_out, src, queries, Q, nm, t, c);
  pdl_wait();
  pdl_trigger();
  const long i = (long)t * SD + c;
  float macc = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) macc = __fadd_rn(macc, b2f(down[((long)t * 8 + s) * SD + c]));
  const bf16 mb = f2b(macc);
  moe_out[i] = mb;
  const float m0 = b2f(mb);
  const long p = hist.n0 + t;
  float sacc = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const long q = p - 3 + k;
    float v = 0.0f;
    if (q >= 0) {
      if (q >= hist.n0) v = combine_row(down, q - hist.n0, c);  // an earlier row of this call (T >= 2)
      else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
    }
    sacc = fmaf(v, b2f(conv_w[c * 4 + k]), sacc);
  }
  sacc = fmaf(m0, b2f(conv_w[c * 4 + 3]), sacc);
  const float y = b2f(f2b(__fmul_rn(__fadd_rn(sacc, m0), scale)));
  const float acc = first ? b2f(attn_out[i]) : __fadd_rn(b2f(partial[i]), b2f(attn_out[i]));
  const bf16 nv = f2b(__fadd_rn(acc, y));
  partial_out[i] = nv;
  if (Q == 1) attn_res_c8_any_q<1>(src, t, c, b2f(nv), queries, T, rank, nm, norm_eps, eps, next_buf);
  else if (Q == 3) attn_res_c8_any_q<3>(src, t, c, b2f(nv), queries, T, rank, nm, norm_eps, eps, next_buf);
  else attn_res_c8_any(src, t, c, b2f(nv), queries, Q, T, rank, nm, norm_eps, eps, next_buf);
}
#define COMBINE_MSG_ARGS COMBINE_C8_ARGS, ResSrc msg_src, const float* __restrict__ msg_q, void* __restrict__ msg_out
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_combine_post_moe_msg_c8(COMBINE_MSG_ARGS) {
  combine_post_moe_msg_c8_body<false>(COMBINE_C8_PASS, msg_src, msg_q, msg_out);
}
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_combine_post_moe_msg_c8_pf(COMBINE_MSG_ARGS) {
  combine_post_moe_msg_c8_body<true>(COMBINE_C8_PASS, msg_src, msg_q, msg_out);
}

extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(AR_T, 1) k_post_moe_c8(const bf16* __restrict__ moe_out, RowSrc hist,
                                                            const bf16* __restrict__ conv_w, float scale, int first,
                                                            const bf16* __restrict__ partial, const bf16* __restrict__ attn_out,
                                                            bf16* __restrict__ partial_out, ResSrc src,
                                                            const float* __restrict__ queries, int Q, int T, Norms nm,
                                                            float norm_eps, float eps, void* __restrict__ next_buf) {
  cl_arrive_relaxed();
  pdl_wait();
  pdl_trigger();
  const uint32_t rank = cl_rank();
  const int t = blockIdx.y, c = rank * AR_T + threadIdx.x;
  const Taps tp = sconv_taps(moe_out, hist, SD, t);
  const long i = (long)t * SD + c;
  const float y = sconv_elem(tp, conv_w, c, scale);
  const float acc = first ? b2f(attn_out[i]) : __fadd_rn(b2f(partial[i]), b2f(attn_out[i]));
  const bf16 nv = f2b(__fadd_rn(acc, y));
  partial_out[i] = nv;
  attn_res_c8_any(src, t, c, b2f(nv), queries, Q, T, rank, nm, norm_eps, eps, next_buf);
}

// drop-in fast RMSNorm (same arguments as e_rmsnorm; D = 2304 or a multiple of 256 up to 2304*2)
extern "C" __global__ void __launch_bounds__(256) k_rmsnorm(const void* __restrict__ x, int in_f32, long x_stride,
                                                           const bf16* __restrict__ w, float eps, bf16* __restrict__ out,
                                                           long out_stride, int D) {
  pdl_wait();
  pdl_trigger();
  __shared__ float sh[8];
  const long r = blockIdx.x;
  const float* xf = reinterpret_cast<const float*>(x) + r * x_stride;
  const bf16* xb = reinterpret_cast<const bf16*>(x) + r * x_stride;
  float v[18];
  float ss[1] = {0.f};
  const int J = D / 256;
#pragma unroll
  for (int j = 0; j < 18; ++j) {
    if (j >= J) break;
    const int i = threadIdx.x + 256 * j;
    v[j] = in_f32 ? xf[i] : b2f(xb[i]);
    ss[0] = fmaf(v[j], v[j], ss[0]);
  }
  block_sum_vec<1>(ss, sh);
  const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], (float)D), eps));
#pragma unroll
  for (int j = 0; j < 18; ++j) {
    if (j >= J) break;
    const int i = threadIdx.x + 256 * j;
    float y = __fmul_rn(v[j], rstd);
    if (w) y = __fmul_rn(y, b2f(w[i]));
    out[r * out_stride + i] = f2b(y);
  }
}

// ================================================================================================
// 128-thread block reductions (fp32): warp tree, then the 4 warp partials in order
// ================================================================================================
DEV float sum128(float v, float* sh4) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh4[threadIdx.x >> 5] = v;
  __syncthreads();
  return ((sh4[0] + sh4[1]) + sh4[2]) + sh4[3];
}

// ================================================================================================
// PRE-ATTENTION: k/v short conv (static, or dynamic with taps from x . proj), K L2 clip / V RMS norm,
// K/V store into the state, and q / r clip (+ tau on global layers), in ONE launch.
//   grid (T, 64), block 128. Unit u = blockIdx.y: 0-7 K head, 8-15 V head, 16-39 q head, 40-63 r head.
//   Replaces e_linear x2 (dyn taps) + e_{static,dynamic}_conv x2 + e_kv_post + e_store_kv + e_qr_post.
//   dtype 2 rows (NVFP4, inkling/kvquant.py, 576 B: [8][64] codes + [8][8] e4m3 scales) are supported
//   besides 0 (fp8) and 1 (bf16).
// ================================================================================================
struct PreAttn {
  const bf16 *ck, *cv;            // projection outputs [T][1024]
  const bf16 *xk, *xv;            // projection inputs [T][2304] (dynamic taps; global only)
  const bf16 *kproj, *vproj;      // [32][2304] (global only)
  const bf16 *kconv, *vconv;      // static: [1024][4]; global: static_w [4][1024]
  const bf16 *qraw, *rraw, *qscale, *rscale;  // [T][3072], [T][384], [24][128], [24][16]
  bf16 *kout, *vout, *q, *rq;     // [T][1024] x2, [T][24][128], [T][24][16]
  long n0;
  int global;
  float conv_scale, clip, eps, qclip, rclip;
};
DEV void store_nvfp4_row(uint8_t* row, int h, int d, float x) {
  // 16 consecutive dims = lanes (d & ~15) .. +15 of one warp: amax by xor shuffles
  float a = fabsf(x);
#pragma unroll
  for (int o = 8; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
  const uint8_t s8 = e4m3_byte(to_e4m3(__fdiv_rn(a, 6.0f)));  // e4m3 RNE of rn(amax / 6) (no saturation needed)
  __nv_fp8_e4m3 sv;
  sv.__x = s8;
  const float sf = float(sv);
  uint32_t code = 0;
  if (sf != 0.0f) {
    const float y = __fdiv_rn(x, sf);
    uint16_t c2;
    asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n cvt.u16.u8 %0, q;\n}" : "=h"(c2) : "f"(0.0f), "f"(y));
    code = c2 & 0xf;
    if ((code & 7) == 0) code = 0;  // zero is +0
  }
  const uint32_t other = __shfl_xor_sync(0xffffffff, code, 1);
  if ((d & 1) == 0) row[h * 64 + d / 2] = (uint8_t)(code | (other << 4));
  if ((d & 15) == 0) row[512 + h * 8 + d / 16] = s8;
}
DEV void pre_attn_body(const PreAttn& P, const RowSrc& hk, const RowSrc& hv, const RowDst& kd, const RowDst& vd,
                       const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  pdl_wait();
  pdl_trigger();
  __shared__ float sh4[4];
  __shared__ float rqs[16];
  const int t = blockIdx.x, u = blockIdx.y, d = threadIdx.x;
  if (u < 16) {
    const bool isv = u >= 8;
    const int h = u & 7, c = h * 128 + d;
    const bf16* x = isv ? P.cv : P.ck;
    const RowSrc& hist = isv ? hv : hk;
    const long p = hist.n0 + t;
    float y;
    if (!P.global) {
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const long q = p - 3 + k;
        float v;
        if (q < 0) v = 0.0f;
        else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * 1024 + c]);
        else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
        acc = fmaf(v, b2f((isv ? P.vconv : P.kconv)[c * 4 + k]), acc);
      }
      y = b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * 1024 + c])), P.conv_scale)));
    } else {
      // the 4 dynamic taps of this head: dyn[l] = bf16(x_t . proj[h*4 + l])
      const bf16* xin = (isv ? P.xv : P.xk) + (long)t * 2304;
      const bf16* pr = (isv ? P.vproj : P.kproj) + (long)h * 4 * 2304;
      float part[4] = {0.f, 0.f, 0.f, 0.f};
      for (int k = d; k < 2304; k += 128) {
        const float xv_ = b2f(xin[k]);
#pragma unroll
        for (int l = 0; l < 4; ++l) part[l] = fmaf(xv_, b2f(pr[l * 2304 + k]), part[l]);
      }
      float dyn[4];
#pragma unroll
      for (int l = 0; l < 4; ++l) dyn[l] = b2f(f2b(sum128(part[l], sh4)));
      const bf16* sw = isv ? P.vconv : P.kconv;
      float acc = 0.0f;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const long q = p - l;
        float v;
        if (q < 0) v = 0.0f;
        else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * 1024 + c]);
        else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
        const float tap = __fadd_rn(b2f(sw[l * 1024 + c]), dyn[l]);
        acc = l == 0 ? __fmul_rn(v, tap) : fmaf(v, tap, acc);
      }
      y = b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * 1024 + c])), P.conv_scale)));
    }
    const float ss = sum128(y * y, sh4);
    float o;
    if (isv) o = __fmul_rn(y, rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.0f), P.eps)));
    else {
      const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
      o = __fmul_rn(y, fminf(__fdiv_rn(P.clip, __fadd_rn(norm, 1e-6f)), 1.0f));
    }
    const bf16 ob = f2b(o);
    (isv ? P.vout : P.kout)[(long)t * 1024 + c] = ob;
    const RowDst& dst = isv ? vd : kd;
    uint8_t* row = dst_row(dst, dst.n0 + t);
    if (dst.dtype == 2) store_nvfp4_row(row, h, d, b2f(ob));
    else store_e(row, c, b2f(ob), dst.dtype);
  } else {
    const bool isr = u >= 40;
    const int h = isr ? u - 40 : u - 16;
    const int dim = isr ? 16 : 128;
    const bool act = d < dim;
    const long i = (long)t * 24 * dim + h * dim + d;
    const float raw = act ? b2f((isr ? P.rraw : P.qraw)[i]) : 0.0f;
    const float sc = act ? b2f((isr ? P.rscale : P.qscale)[h * dim + d]) : 0.0f;
    const float x = __fmul_rn(raw, sc);
    const float ss = sum128(act ? x * x : 0.0f, sh4);
    const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
    const float s = fminf(__fdiv_rn(isr ? P.rclip : P.qclip, __fadd_rn(norm, 1e-6f)), 1.0f);
    float y = __fmul_rn(x, s);
    if (P.global) {
      const float pos1 = (float)(P.n0 + t + 1);
      const float ratio = fmaxf(__fmul_rn(pos1, 1.0f / 8192.0f), 1.0f);
      const float tau = __fadd_rn(1.0f, __fmul_rn(0.1f, logf(ratio)));
      y = __fmul_rn(b2f(f2b(y)), tau);
    }
    if (act) (isr ? P.rq : P.q)[i] = f2b(y);
    if (isr && bias) {  // k_rel_bias for this (row, head): fp32 FMA chain over the 16 rel dims, bf16 out
      if (act) rqs[d] = b2f(f2b(y));
      __syncthreads();
      float q[16];
#pragma unroll
      for (int x2 = 0; x2 < 16; ++x2) q[x2] = rqs[x2];
      for (int dd = d; dd < 1024; dd += 128) {
        float s2 = 0.f;
#pragma unroll
        for (int x2 = 0; x2 < 16; ++x2) s2 = fmaf(q[x2], b2f(relproj[x2 * 1024 + dd]), s2);
        bias[((long)t * 24 + h) * 1024 + dd] = f2b(s2);
      }
    }
  }
}
// Global pre_attn + rel_bias4 fused in ONE launch (eliminates 8x separate rel_bias launches!).
// grid (T, 160), block 128. Units 0..63 = k_pre_attn_fast; units 64..159 = rel_bias4 with global tau!
extern "C" __global__ void __launch_bounds__(128) k_pre_attn_fast_bias4(
    PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd,
    const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  if (blockIdx.y < 64) {
    __shared__ float sh4[4][4];
    const int t = blockIdx.x, u = blockIdx.y, d = threadIdx.x;
    if (u < 16 && P.global) {
      const bool isv = u >= 8;
      const int h = u & 7, c = h * 128 + d;
      const bf16* pr = (isv ? P.vproj : P.kproj) + (long)h * 4 * 2304;
      uint32_t wp[4][9];
#pragma unroll
      for (int l = 0; l < 4; ++l)
#pragma unroll
        for (int q = 0; q < 9; ++q)
          wp[l][q] = *reinterpret_cast<const uint32_t*>(pr + (long)l * 2304 + q * 256 + 2 * d);
      pdl_wait();
      pdl_trigger();
      const bf16* xin = (isv ? P.xv : P.xk) + (long)t * 2304;
      float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < 9; ++q) {
        const uint32_t xv_ = *reinterpret_cast<const uint32_t*>(xin + q * 256 + 2 * d);
        const float x0 = __uint_as_float(xv_ << 16);
        const float x1 = __uint_as_float(xv_ & 0xffff0000u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          part[l] = fmaf(x0, __uint_as_float(wp[l][q] << 16), part[l]);
          part[l] = fmaf(x1, __uint_as_float(wp[l][q] & 0xffff0000u), part[l]);
        }
      }
      const int lane = d & 31, warp = d >> 5;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
#pragma unroll
        for (int o = 16; o; o >>= 1) part[l] += __shfl_xor_sync(0xffffffff, part[l], o);
        if (lane == 0) sh4[warp][l] = part[l];
      }
      __syncthreads();
      float dyn[4];
#pragma unroll
      for (int l = 0; l < 4; ++l) dyn[l] = b2f(f2b(((sh4[0][l] + sh4[1][l]) + sh4[2][l]) + sh4[3][l]));
      const bf16* x = isv ? P.cv : P.ck;
      const RowSrc& hist = isv ? hv : hk;
      const long p = hist.n0 + t;
      const bf16* sw = isv ? P.vconv : P.kconv;
      float acc = 0.0f;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const long q = p - l;
        float v;
        if (q < 0) v = 0.0f;
        else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * 1024 + c]);
        else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
        const float tap = __fadd_rn(b2f(sw[l * 1024 + c]), dyn[l]);
        acc = l == 0 ? __fmul_rn(v, tap) : fmaf(v, tap, acc);
      }
      const float y = b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * 1024 + c])), P.conv_scale)));
      float ss = y * y;
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
      __syncthreads();
      if (lane == 0) sh4[warp][0] = ss;
      __syncthreads();
      ss = ((sh4[0][0] + sh4[1][0]) + sh4[2][0]) + sh4[3][0];
      float o;
      if (isv) o = __fmul_rn(y, rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.0f), P.eps)));
      else {
        const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
        o = __fmul_rn(y, fminf(__fdiv_rn(P.clip, __fadd_rn(norm, 1e-6f)), 1.0f));
      }
      const bf16 ob = f2b(o);
      (isv ? P.vout : P.kout)[(long)t * 1024 + c] = ob;
      const RowDst& dst = isv ? vd : kd;
      uint8_t* row = dst_row(dst, dst.n0 + t);
      if (dst.dtype == 2) store_nvfp4_row(row, h, d, b2f(ob));
      else store_e(row, c, b2f(ob), dst.dtype);
      return;
    }
    pre_attn_body(P, hk, hv, kd, vd, nullptr, nullptr);
    return;
  }
  __shared__ float sh4[4];
  __shared__ float rqs[16];
  const int t = blockIdx.x, u = blockIdx.y - 64, h = u >> 2, part = u & 3, d = threadIdx.x;
  uint32_t rp[16];
  const int dd = part * 256 + 2 * d;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) rp[x2] = *reinterpret_cast<const uint32_t*>(relproj + x2 * 1024 + dd);
  pdl_wait();
  pdl_trigger();
  const bool act = d < 16;
  const long i = (long)t * 24 * 16 + h * 16 + d;
  const float raw = act ? b2f(P.rraw[i]) : 0.0f;
  const float sc = act ? b2f(P.rscale[h * 16 + d]) : 0.0f;
  const float x = __fmul_rn(raw, sc);
  const float ss = sum128(act ? x * x : 0.0f, sh4);
  const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
  const float sclip = fminf(__fdiv_rn(P.rclip, __fadd_rn(norm, 1e-6f)), 1.0f);
  float y = __fmul_rn(x, sclip);
  if (P.global) {
    const float pos1 = (float)(P.n0 + t + 1);
    const float ratio = fmaxf(__fmul_rn(pos1, 1.0f / 8192.0f), 1.0f);
    const float tau = __fadd_rn(1.0f, __fmul_rn(0.1f, logf(ratio)));
    y = __fmul_rn(b2f(f2b(y)), tau);
  }
  if (act) rqs[d] = b2f(f2b(y));
  __syncthreads();
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) {
    const float q = rqs[x2];
    s0 = fmaf(q, __uint_as_float(rp[x2] << 16), s0);
    s1 = fmaf(q, __uint_as_float(rp[x2] & 0xffff0000u), s1);
  }
  __nv_bfloat162 o;
  o.x = f2b(s0), o.y = f2b(s1);
  *reinterpret_cast<__nv_bfloat162*>(bias + ((long)t * 24 + h) * 1024 + dd) = o;
}

extern "C" __global__ void __launch_bounds__(128) k_pre_attn_fast(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd) {
  __shared__ float sh4[4][4];
  const int t = blockIdx.x, u = blockIdx.y, d = threadIdx.x;
  if (u < 16 && P.global) {
    // Global dynamic conv taps: vectorize pr loads (2304 / 128 = 18 bf16 = 9 uint2 per tap) and prefetch BEFORE pdl_wait!
    const bool isv = u >= 8;
    const int h = u & 7, c = h * 128 + d;
    const bf16* pr = (isv ? P.vproj : P.kproj) + (long)h * 4 * 2304;
    // 128 threads, stride 16 bf16 (2 uint4) -> 128 * 18 = 2304 -> use uint2 (4 bf16) x 4 + 2 bf16?
    // Even cleaner: 2304 = 9 * 256 -> thread d loads k = 2*d + 256*q (2 bf16 = uint32_t) for q = 0..8 -> 9 uint32_t x 4 taps = 36 regs!
    uint32_t wp[4][9];
#pragma unroll
    for (int l = 0; l < 4; ++l)
#pragma unroll
      for (int q = 0; q < 9; ++q)
        wp[l][q] = *reinterpret_cast<const uint32_t*>(pr + (long)l * 2304 + q * 256 + 2 * d);
    pdl_wait();
    pdl_trigger();
    const bf16* xin = (isv ? P.xv : P.xk) + (long)t * 2304;
    float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 9; ++q) {
      const uint32_t xv_ = *reinterpret_cast<const uint32_t*>(xin + q * 256 + 2 * d);
      const float x0 = __uint_as_float(xv_ << 16);
      const float x1 = __uint_as_float(xv_ & 0xffff0000u);
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        part[l] = fmaf(x0, __uint_as_float(wp[l][q] << 16), part[l]);
        part[l] = fmaf(x1, __uint_as_float(wp[l][q] & 0xffff0000u), part[l]);
      }
    }
    // Single 4-way reduction across 128 threads (1 barrier instead of 8!)
    const int lane = d & 31, warp = d >> 5;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
#pragma unroll
      for (int o = 16; o; o >>= 1) part[l] += __shfl_xor_sync(0xffffffff, part[l], o);
      if (lane == 0) sh4[warp][l] = part[l];
    }
    __syncthreads();
    float dyn[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) dyn[l] = b2f(f2b(((sh4[0][l] + sh4[1][l]) + sh4[2][l]) + sh4[3][l]));
    const bf16* x = isv ? P.cv : P.ck;
    const RowSrc& hist = isv ? hv : hk;
    const long p = hist.n0 + t;
    const bf16* sw = isv ? P.vconv : P.kconv;
    float acc = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const long q = p - l;
      float v;
      if (q < 0) v = 0.0f;
      else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * 1024 + c]);
      else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
      const float tap = __fadd_rn(b2f(sw[l * 1024 + c]), dyn[l]);
      acc = l == 0 ? __fmul_rn(v, tap) : fmaf(v, tap, acc);
    }
    const float y = b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * 1024 + c])), P.conv_scale)));
    float ss = y * y;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    __syncthreads();
    if (lane == 0) sh4[warp][0] = ss;
    __syncthreads();
    ss = ((sh4[0][0] + sh4[1][0]) + sh4[2][0]) + sh4[3][0];
    float o;
    if (isv) o = __fmul_rn(y, rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.0f), P.eps)));
    else {
      const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
      o = __fmul_rn(y, fminf(__fdiv_rn(P.clip, __fadd_rn(norm, 1e-6f)), 1.0f));
    }
    const bf16 ob = f2b(o);
    (isv ? P.vout : P.kout)[(long)t * 1024 + c] = ob;
    const RowDst& dst = isv ? vd : kd;
    uint8_t* row = dst_row(dst, dst.n0 + t);
    if (dst.dtype == 2) store_nvfp4_row(row, h, d, b2f(ob));
    else store_e(row, c, b2f(ob), dst.dtype);
    return;
  }
  pre_attn_body(P, hk, hv, kd, vd, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) k_pre_attn(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd) {
  pre_attn_body(P, hk, hv, kd, vd, nullptr, nullptr);
}
// k_pre_attn + k_rel_bias in one launch (local layers): the r-head CTAs also write the attention bias
// table bias [T][24][1024] bf16 from rel_proj [16][1024] (same arithmetic as k_rel_bias).
extern "C" __global__ void __launch_bounds__(128) k_pre_attn_bias(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd,
                                                                  const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  pre_attn_body(P, hk, hv, kd, vd, relproj, bias);
}
// k_pre_attn_bias with the bias table spread over 96 more CTAs: grid (T, 160), block 128. Units 0..63 are
// k_pre_attn's; unit 64 + 4h + j recomputes r head h's clipped rel_q (k_pre_attn's arithmetic, local
// layers only) and writes bias columns 256j .. 256j + 255 (two per thread, k_rel_bias's FMA chain).
extern "C" __global__ void __launch_bounds__(128) k_pre_attn_bias4(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd,
                                                                   const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  if (blockIdx.y < 64) {
    pre_attn_body(P, hk, hv, kd, vd, nullptr, nullptr);
    return;
  }
  __shared__ float sh4[4];
  __shared__ float rqs[16];
  const int t = blockIdx.x, u = blockIdx.y - 64, h = u >> 2, part = u & 3, d = threadIdx.x;
  // relproj columns for this thread before waiting (weights only)
  uint32_t rp[16];
  const int dd = part * 256 + 2 * d;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) rp[x2] = *reinterpret_cast<const uint32_t*>(relproj + x2 * 1024 + dd);
  pdl_wait();
  pdl_trigger();
  const bool act = d < 16;
  const long i = (long)t * 24 * 16 + h * 16 + d;
  const float raw = act ? b2f(P.rraw[i]) : 0.0f;
  const float sc = act ? b2f(P.rscale[h * 16 + d]) : 0.0f;
  const float x = __fmul_rn(raw, sc);
  const float ss = sum128(act ? x * x : 0.0f, sh4);
  const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
  const float sclip = fminf(__fdiv_rn(P.rclip, __fadd_rn(norm, 1e-6f)), 1.0f);
  if (act) rqs[d] = b2f(f2b(__fmul_rn(x, sclip)));
  __syncthreads();
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) {
    const float q = rqs[x2];
    s0 = fmaf(q, __uint_as_float(rp[x2] << 16), s0);
    s1 = fmaf(q, __uint_as_float(rp[x2] & 0xffff0000u), s1);
  }
  __nv_bfloat162 o;
  o.x = f2b(s0), o.y = f2b(s1);
  *reinterpret_cast<__nv_bfloat162*>(bias + ((long)t * 24 + h) * 1024 + dd) = o;
}

// Task step-bus-gap-4 (INKLING_SMALL_PF bit 4): k_pre_attn_bias4 whose pre_attn units L2-prefetch, before the wait, the
// short-conv ring rows and taps (k / v units, local layers) or the q / r scales (q / r units). Same arithmetic.
extern "C" __global__ void __launch_bounds__(128) k_pre_attn_bias4_pf(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd,
                                                                      const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  if (blockIdx.y < 64) {
    const int t = blockIdx.x, u = blockIdx.y, d = threadIdx.x;
    if (u < 16) {
      const bool isv = u >= 8;
      const int c = (u & 7) * 128 + d;
      const RowSrc& hist = isv ? hv : hk;
      if (!P.global) {
        if ((d & 15) == 0) {
          const long p = hist.n0 + t;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const long q = p - 3 + k;
            if (q >= 0 && q < hist.n0) pf_l2(hist.ring + (q % hist.cap) * (long)hist.row_bytes + 2L * c);
          }
        }
        if ((d & 3) == 0) pf_l2((isv ? P.vconv : P.kconv) + c * 4);
      }
    } else if (d == 0) {
      const bool isr = u >= 40;
      const int h = isr ? u - 40 : u - 16, dim = isr ? 16 : 128;
      for (int o = 0; o < dim; o += 16) pf_l2((isr ? P.rscale : P.qscale) + h * dim + o);
    }
    pre_attn_body(P, hk, hv, kd, vd, nullptr, nullptr);
    return;
  }
  __shared__ float sh4[4];
  __shared__ float rqs[16];
  const int t = blockIdx.x, u = blockIdx.y - 64, h = u >> 2, part = u & 3, d = threadIdx.x;
  uint32_t rp[16];
  const int dd = part * 256 + 2 * d;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) rp[x2] = *reinterpret_cast<const uint32_t*>(relproj + x2 * 1024 + dd);
  if (d < 16 && (d & 7) == 0) pf_l2(P.rscale + h * 16 + d);
  pdl_wait();
  pdl_trigger();
  const bool act = d < 16;
  const long i = (long)t * 24 * 16 + h * 16 + d;
  const float raw = act ? b2f(P.rraw[i]) : 0.0f;
  const float sc = act ? b2f(P.rscale[h * 16 + d]) : 0.0f;
  const float x = __fmul_rn(raw, sc);
  const float ss = sum128(act ? x * x : 0.0f, sh4);
  const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
  const float sclip = fminf(__fdiv_rn(P.rclip, __fadd_rn(norm, 1e-6f)), 1.0f);
  if (act) rqs[d] = b2f(f2b(__fmul_rn(x, sclip)));
  __syncthreads();
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) {
    const float q = rqs[x2];
    s0 = fmaf(q, __uint_as_float(rp[x2] << 16), s0);
    s1 = fmaf(q, __uint_as_float(rp[x2] & 0xffff0000u), s1);
  }
  __nv_bfloat162 o;
  o.x = f2b(s0), o.y = f2b(s1);
  *reinterpret_cast<__nv_bfloat162*>(bias + ((long)t * 24 + h) * 1024 + dd) = o;
}

// k_pre_attn_bias4m (task verify-clean-floor, opus-vfloor): k_pre_attn_bias4 for 2..8-row steps with one bias CTA per
//   (r head h, column quarter j) for ALL rows instead of one per (row, h, j). grid (T, 64 + ceil(96 / T)), block 128:
//   blockIdx.y < 64 is k_pre_attn's unit as before; bias unit u = (blockIdx.y - 64) T + blockIdx.x (< 96), h = u / 4,
//   j = u % 4. Each bias CTA loads its 16 x 256 relproj slice once (k_pre_attn_bias4 read it once per row: 8 KB x 96
//   x T from the same 32 KB, measured +2.4 us per 8-row launch). Lanes 16 r .. 16 r + 15 compute row r's clipped
//   rel_q: the 16-lane xor tree 8, 4, 2, 1 is sum128's tree with the 112 zero lanes removed (x + 0 = x exactly),
//   so rqs and every bias column (k_rel_bias's FMA chain) are byte-identical.
extern "C" __global__ void __launch_bounds__(128) k_pre_attn_bias4m(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd,
                                                                    const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  if (blockIdx.y < 64) {
    pre_attn_body(P, hk, hv, kd, vd, nullptr, nullptr);
    return;
  }
  __shared__ float rqs[8][16];
  const int T = gridDim.x, u = (blockIdx.y - 64) * T + blockIdx.x;
  if (u >= 96) return;
  const int h = u >> 2, part = u & 3, d = threadIdx.x;
  uint32_t rp[16];
  const int dd = part * 256 + 2 * d;
#pragma unroll
  for (int x2 = 0; x2 < 16; ++x2) rp[x2] = *reinterpret_cast<const uint32_t*>(relproj + x2 * 1024 + dd);
  pdl_wait();
  pdl_trigger();
  {
    const int r = d >> 4, i = d & 15;
    const bool act = r < T;
    const float raw = act ? b2f(P.rraw[(long)r * 24 * 16 + h * 16 + i]) : 0.0f;
    const float sc = act ? b2f(P.rscale[h * 16 + i]) : 0.0f;
    const float x = __fmul_rn(raw, sc);
    float ss = x * x;
#pragma unroll
    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
    const float sclip = fminf(__fdiv_rn(P.rclip, __fadd_rn(norm, 1e-6f)), 1.0f);
    if (act) rqs[r][i] = b2f(f2b(__fmul_rn(x, sclip)));
  }
  __syncthreads();
#pragma unroll 1
  for (int t = 0; t < T; ++t) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int x2 = 0; x2 < 16; ++x2) {
      const float q = rqs[t][x2];
      s0 = fmaf(q, __uint_as_float(rp[x2] << 16), s0);
      s1 = fmaf(q, __uint_as_float(rp[x2] & 0xffff0000u), s1);
    }
    __nv_bfloat162 o;
    o.x = f2b(s0), o.y = f2b(s1);
    *reinterpret_cast<__nv_bfloat162*>(bias + ((long)t * 24 + h) * 1024 + dd) = o;
  }
}

// ================================================================================================
// ROUTER: logits = x . W (fp32, lane-strided, fixed tree), then e_route's selection and weights.
//   grid (16, T), block 256: CTA j computes logits 8j .. 8j+7 of token t (one warp each); the last CTA
//   of the token (atomic counter, reset after use) runs the top-8 on all 128 logits.
//   Replaces e_linear (router) + e_route.
// ================================================================================================
extern "C" __global__ void __launch_bounds__(256) k_router(const bf16* __restrict__ x, const bf16* __restrict__ W,
                                                          const float* __restrict__ bias, float route_scale,
                                                          float* __restrict__ logits, unsigned* __restrict__ counters,
                                                          int* __restrict__ ids, float* __restrict__ gammas) {
  __shared__ int last;
  const int t = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + warp;
  const bf16* xr = x + (long)t * 2304;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];  // this lane's router weights, loaded before waiting for x (PDL prologue)
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  pdl_wait();
  pdl_trigger();
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int k0 = lane * 8 + 256 * i;
    const uint4 wv = wpre[i], xv = *reinterpret_cast<const uint4*>(xr + k0);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w}, xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(__uint_as_float(ww[i] << 16), __uint_as_float(xx[i] << 16), acc);
      acc = fmaf(__uint_as_float(ww[i] & 0xffff0000u), __uint_as_float(xx[i] & 0xffff0000u), acc);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) logits[(long)t * 128 + n] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[t], 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last || warp != 0) return;
  __threadfence();
  // top-8 by sel = sigmoid(l) + bias, stable (ties -> lower index); lane owns experts lane + 32 i
  float l4[4], sel[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    l4[i] = __ldcg(&logits[(long)t * 128 + lane + 32 * i]);
    sel[i] = __fadd_rn(sigmoidf_t(l4[i]), bias[lane + 32 * i]);
  }
  float lp[8];
  int sid[8];
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (sel[i] > bv) bv = sel[i], bi = lane + 32 * i;  // i increasing: lower index wins ties
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, bv, o);
      const int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    sid[k] = bi;
    if ((bi & 31) == lane) sel[bi >> 5] = -INFINITY;
    const float xl = __shfl_sync(0xffffffff, l4[bi >> 5], bi & 31);
    lp[k] = __fsub_rn(fminf(xl, 0.0f), log1pf(expf(-fabsf(xl))));
  }
  if (lane == 0) {
    float m = -INFINITY;
    for (int k = 0; k < 8; ++k) m = fmaxf(m, lp[k]);
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) s += expf(__fsub_rn(lp[k], m));
    const float lse = __fadd_rn(logf(s), m);
    for (int k = 0; k < 8; ++k) {
      ids[t * 8 + k] = sid[k];
      gammas[t * 8 + k] = __fmul_rn(expf(__fsub_rn(lp[k], lse)), route_scale);
    }
    counters[t] = 0;
  }
}

// ================================================================================================
// k_route_quant_{nvfp4,mxfp8}: one decode token's router + top-8, expert grouping and w13 input
// quantizer in one launch (replaces k_router + k_group + k_quant_*; same bits). grid (17, 1), block 256.
//   CTAs 0..15: k_router's logits; the last of them (atomic counter) runs k_router's top-8 and writes
//   grp for R = 8 rows of one token (8 distinct experts: group g = expert ids[g] with row g).
//   CTA 16: k_quant_*'s quantization of x. No CTA triggers dependents before exiting except the last
//   router CTA after grp is written, so a staged expert kernel launched with PDL reads final grp.
// ================================================================================================
template <bool MX>
DEV void route_quant_body(const bf16* __restrict__ x, const bf16* __restrict__ W, const float* __restrict__ bias, float route_scale,
                          float* __restrict__ logits, unsigned* __restrict__ counters, int* __restrict__ ids,
                          float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
                          uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  __shared__ int last;
  __shared__ float redf[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (blockIdx.x == 16) {
    pdl_wait();
    const int K = 2304;
    if (!MX) {
      float am = 0.0f;
      for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(x + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) am = fmaxf(am, fmaxf(fabsf(__uint_as_float(w[j] << 16)), fabsf(__uint_as_float(w[j] & 0xffff0000u))));
      }
      am = block_max_f(am, redf);
      const float enc = fminf(__fdiv_rn(1536.0f, am), 3.4028234663852886e38f);
      const float dec = __fdiv_rn(1.0f, enc);
      const float outer = __fmul_rn(am, (float)(1.0 / 1536.0));
      const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
      const float e4 = __fmul_rn(enc, 0.25f);
      for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
        float v[16];
        const uint4 u0 = *reinterpret_cast<const uint4*>(x + b * 16), u1 = *reinterpret_cast<const uint4*>(x + b * 16 + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        nvfp4_block(v, dec, outer, e6, e4, codes + b * 8, scales + b);
      }
      if (threadIdx.x == 0) amax_out[0] = am;
    } else {
      for (int b = threadIdx.x; b < K / 32; b += blockDim.x) {
        float v[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint4 u = *reinterpret_cast<const uint4*>(x + b * 32 + 8 * q);
          const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) v[8 * q + 2 * j] = __uint_as_float(w[j] << 16), v[8 * q + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
        mxfp8_block(v, codes + b * 32, scales + b);
      }
    }
    return;
  }
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  pdl_wait();
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int k0 = lane * 8 + 256 * i;
    const uint4 wv = wpre[i], xv = *reinterpret_cast<const uint4*>(x + k0);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w}, xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(__uint_as_float(ww[i] << 16), __uint_as_float(xx[i] << 16), acc);
      acc = fmaf(__uint_as_float(ww[i] & 0xffff0000u), __uint_as_float(xx[i] & 0xffff0000u), acc);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) logits[n] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[0], 1u) == 15;
  }
  __syncthreads();
  if (!last || warp != 0) return;
  __threadfence();
  float l4[4], sel[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    l4[i] = __ldcg(&logits[lane + 32 * i]);
    sel[i] = __fadd_rn(sigmoidf_t(l4[i]), bias[lane + 32 * i]);
  }
  float lp[8];
  int sid[8];
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (sel[i] > bv) bv = sel[i], bi = lane + 32 * i;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, bv, o);
      const int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    sid[k] = bi;
    if ((bi & 31) == lane) sel[bi >> 5] = -INFINITY;
    const float xl = __shfl_sync(0xffffffff, l4[bi >> 5], bi & 31);
    lp[k] = __fsub_rn(fminf(xl, 0.0f), log1pf(expf(-fabsf(xl))));
  }
  if (lane == 0) {
    float m = -INFINITY;
    for (int k = 0; k < 8; ++k) m = fmaxf(m, lp[k]);
    float s = 0.0f;
    for (int k = 0; k < 8; ++k) s += expf(__fsub_rn(lp[k], m));
    const float lse = __fadd_rn(logf(s), m);
    for (int k = 0; k < 8; ++k) {
      ids[k] = sid[k];
      gammas[k] = __fmul_rn(expf(__fsub_rn(lp[k], lse)), route_scale);
    }
    counters[0] = 0;
  }
  // grp (k_group's layout) for one token: 8 groups, group k = expert sid[k] with row k
  if (lane == 0) grp[0] = 8;
  if (lane < 8) {
    int* G = grp + 1 + lane * 9;
    int e = sid[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) if (lane == k) e = sid[k];
    G[0] = e;
    G[1] = lane;
#pragma unroll
    for (int p = 1; p < 8; ++p) G[1 + p] = -1;
  }
  __threadfence();
  __syncwarp();
  pdl_trigger();
}
// Round 3: Faster 17-CTA k_route_quant_v2 (hardware nvfp4_block_hw on CTA 16 + parallel 8-lane softmax!).
template <bool MX>
DEV void route_quant_v2_body(const bf16* __restrict__ x, const bf16* __restrict__ W, const float* __restrict__ bias, float route_scale,
                             float* __restrict__ logits, unsigned* __restrict__ counters, int* __restrict__ ids,
                             float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
                             uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  __shared__ int last;
  __shared__ float redf[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (blockIdx.x == 16) {
    pdl_wait();
    const int K = 2304;
    if (!MX) {
      float am = 0.0f;
      for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(x + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) am = fmaxf(am, fmaxf(fabsf(__uint_as_float(w[j] << 16)), fabsf(__uint_as_float(w[j] & 0xffff0000u))));
      }
      am = block_max_f(am, redf);
      const float enc = fminf(__fdiv_rn(1536.0f, am), 3.4028234663852886e38f);
      const float dec = __fdiv_rn(1.0f, enc);
      const float outer = __fmul_rn(am, (float)(1.0 / 1536.0));
      const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
      const float e4 = __fmul_rn(enc, 0.25f);
      for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
        float v[16];
        const uint4 u0 = *reinterpret_cast<const uint4*>(x + b * 16), u1 = *reinterpret_cast<const uint4*>(x + b * 16 + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        nvfp4_block_hw(v, dec, outer, e6, e4, codes + b * 8, scales + b);
      }
      if (threadIdx.x == 0) amax_out[0] = am;
    } else {
      for (int b = threadIdx.x; b < K / 32; b += blockDim.x) {
        float v[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint4 u = *reinterpret_cast<const uint4*>(x + b * 32 + 8 * q);
          const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) v[8 * q + 2 * j] = __uint_as_float(w[j] << 16), v[8 * q + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
        mxfp8_block(v, codes + b * 32, scales + b);
      }
    }
    return;
  }
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  pdl_wait();
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int k0 = lane * 8 + 256 * i;
    const uint4 wv = wpre[i], xv = *reinterpret_cast<const uint4*>(x + k0);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w}, xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc = fmaf(__uint_as_float(ww[j] << 16), __uint_as_float(xx[j] << 16), acc);
      acc = fmaf(__uint_as_float(ww[j] & 0xffff0000u), __uint_as_float(xx[j] & 0xffff0000u), acc);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) logits[n] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[0], 1u) == 15;
  }
  __syncthreads();
  if (!last || warp != 0) return;
  __threadfence();
  float l4[4], sel[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    l4[i] = __ldcg(&logits[lane + 32 * i]);
    sel[i] = __fadd_rn(sigmoidf_t(l4[i]), bias[lane + 32 * i]);
  }
  // Keep top-8 loop pure integer/float compare — move log1p/exp OUT of the loop into 8-lane parallel step!
  float my_xl = 0.0f;
  int my_id = 0;
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (sel[i] > bv) bv = sel[i], bi = lane + 32 * i;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, bv, o);
      const int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((bi & 31) == lane) sel[bi >> 5] = -INFINITY;
    const float xl = __shfl_sync(0xffffffff, l4[bi >> 5], bi & 31);
    if (lane == k) my_id = bi, my_xl = xl;
  }
  // Parallel across lanes 0..7: 1 log1pf + 1 expf instead of 8 serial!
  const float my_lp = lane < 8 ? __fsub_rn(fminf(my_xl, 0.0f), log1pf(expf(-fabsf(my_xl)))) : -INFINITY;
  float m = my_lp;
  m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
  const float my_e = lane < 8 ? expf(__fsub_rn(my_lp, m)) : 0.0f;
  // Exact left-to-right sum of the 8 exp values (bit-identical to k_router!)
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) s += __shfl_sync(0xffffffff, my_e, k);
  const float lse = __fadd_rn(logf(s), m);
  if (lane < 8) {
    ids[lane] = my_id;
    gammas[lane] = __fmul_rn(expf(__fsub_rn(my_lp, lse)), route_scale);
    int* G = grp + 1 + lane * 9;
    G[0] = my_id;
    G[1] = lane;
#pragma unroll
    for (int p = 1; p < 8; ++p) G[1 + p] = -1;
  }
  if (lane == 0) {
    grp[0] = 8;
    counters[0] = 0;
  }
  __threadfence();
  __syncwarp();
  pdl_trigger();
}
extern "C" __global__ void __launch_bounds__(256) k_route_quant_v2_nvfp4(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  route_quant_v2_body<false>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);
}
extern "C" __global__ void __launch_bounds__(256) k_route_quant_v2_mxfp8(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  route_quant_v2_body<true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);
}

// ================================================================================================
// k_route_quant_m_{nvfp4,mxfp8} (task verify-row-cost): k_route_quant_v2 for a verify step of T = 2..8 tokens
// (replaces k_router + k_group + k_quant_*; same bits as those three). grid (17, T), block 256.
//   CTAs (0..15, t): k_router's logits of token t; the last of them (counters[t]) runs the top-8 of token t
//   (v2's arithmetic) and then counts finished tokens in counters[T]; the CTA that finishes the last token
//   runs k_group over the 8 T rows and is the only router CTA that triggers dependents early.
//   CTA (16, t): k_quant_*'s quantization of row t.
// ================================================================================================
template <bool MX>
DEV void route_quant_m_body(const bf16* __restrict__ xall, const bf16* __restrict__ W, const float* __restrict__ bias, float route_scale,
                            float* __restrict__ logits_all, unsigned* __restrict__ counters, int* __restrict__ ids,
                            float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes_all,
                            uint8_t* __restrict__ scales_all, float* __restrict__ amax_all) {
  __shared__ int last;
  __shared__ float redf[32];
  __shared__ int sid[64], gof[64], cnt_first[2], fin;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tok = blockIdx.y, T = gridDim.y;
  const bf16* x = xall + (long)tok * 2304;
  if (blockIdx.x == 16) {
    pdl_wait();
    const int K = 2304;
    if (!MX) {
      uint8_t* codes = codes_all + (long)tok * (K / 2);
      uint8_t* scales = scales_all + (long)tok * (K / 16);
      float am = 0.0f;
      for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(x + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) am = fmaxf(am, fmaxf(fabsf(__uint_as_float(w[j] << 16)), fabsf(__uint_as_float(w[j] & 0xffff0000u))));
      }
      am = block_max_f(am, redf);
      const float enc = fminf(__fdiv_rn(1536.0f, am), 3.4028234663852886e38f);
      const float dec = __fdiv_rn(1.0f, enc);
      const float outer = __fmul_rn(am, (float)(1.0 / 1536.0));
      const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
      const float e4 = __fmul_rn(enc, 0.25f);
      for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
        float v[16];
        const uint4 u0 = *reinterpret_cast<const uint4*>(x + b * 16), u1 = *reinterpret_cast<const uint4*>(x + b * 16 + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        nvfp4_block_hw(v, dec, outer, e6, e4, codes + b * 8, scales + b);
      }
      if (threadIdx.x == 0) amax_all[tok] = am;
    } else {
      uint8_t* codes = codes_all + (long)tok * K;
      uint8_t* scales = scales_all + (long)tok * (K / 32);
      for (int b = threadIdx.x; b < K / 32; b += blockDim.x) {
        float v[32];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint4 u = *reinterpret_cast<const uint4*>(x + b * 32 + 8 * q);
          const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) v[8 * q + 2 * j] = __uint_as_float(w[j] << 16), v[8 * q + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
        mxfp8_block(v, codes + b * 32, scales + b);
      }
    }
    return;
  }
  float* logits = logits_all + (long)tok * 128;
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  pdl_wait();
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int k0 = lane * 8 + 256 * i;
    const uint4 wv = wpre[i], xv = *reinterpret_cast<const uint4*>(x + k0);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w}, xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc = fmaf(__uint_as_float(ww[j] << 16), __uint_as_float(xx[j] << 16), acc);
      acc = fmaf(__uint_as_float(ww[j] & 0xffff0000u), __uint_as_float(xx[j] & 0xffff0000u), acc);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) logits[n] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[tok], 1u) == 15;
  }
  __syncthreads();
  if (!last) return;  // CTA-uniform
  if (warp == 0) {
    __threadfence();
    float l4[4], sel[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      l4[i] = __ldcg(&logits[lane + 32 * i]);
      sel[i] = __fadd_rn(sigmoidf_t(l4[i]), bias[lane + 32 * i]);
    }
    float my_xl = 0.0f;
    int my_id = 0;
    for (int k = 0; k < 8; ++k) {
      float bv = -INFINITY;
      int bi = 1 << 30;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (sel[i] > bv) bv = sel[i], bi = lane + 32 * i;
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, bv, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
      }
      if ((bi & 31) == lane) sel[bi >> 5] = -INFINITY;
      const float xl = __shfl_sync(0xffffffff, l4[bi >> 5], bi & 31);
      if (lane == k) my_id = bi, my_xl = xl;
    }
    const float my_lp = lane < 8 ? __fsub_rn(fminf(my_xl, 0.0f), log1pf(expf(-fabsf(my_xl)))) : -INFINITY;
    float m = my_lp;
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
    const float my_e = lane < 8 ? expf(__fsub_rn(my_lp, m)) : 0.0f;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += __shfl_sync(0xffffffff, my_e, k);
    const float lse = __fadd_rn(logf(s), m);
    if (lane < 8) {
      ids[tok * 8 + lane] = my_id;
      gammas[tok * 8 + lane] = __fmul_rn(expf(__fsub_rn(my_lp, lse)), route_scale);
    }
    __syncwarp();
    if (lane == 0) {
      counters[tok] = 0;
      __threadfence();
      fin = atomicAdd(&counters[T], 1u) == (unsigned)T - 1;
    }
    __syncwarp();
  }
  __syncthreads();
  if (!fin) return;  // CTA-uniform: this CTA finished the last token
  __threadfence();
  // k_group over R = 8 T rows (same algorithm and output)
  const int R = 8 * T;
  const int r = threadIdx.x;
  int e = -1 - r;
  if (r < 64) {
    e = r < R ? __ldcg(&ids[r]) : -1 - r;
    sid[r] = e;
  }
  __syncthreads();
  int f = r, pos = 0, cnt = 0;
  if (r < 64) {
    for (int q = 0; q < 64; ++q) {
      const bool same = q < R && sid[q] == e;
      if (same && q < f) f = q;
      if (same && q < r) ++pos;
      cnt += same;
    }
  }
  const bool isf = r < R && f == r;
  const unsigned bal = __ballot_sync(0xffffffffu, isf);
  if (r < 64 && lane == 0) cnt_first[warp] = __popc(bal);
  __syncthreads();
  if (r < 64) gof[r] = (warp ? cnt_first[0] : 0) + __popc(bal & ((1u << lane) - 1u));
  __syncthreads();
  if (r == 0) {
    grp[0] = cnt_first[0] + cnt_first[1];
    counters[T] = 0;
  }
  if (r < R) {
    int* G = grp + 1 + gof[f] * 9;
    if (isf) {
      G[0] = e;
      for (int p = cnt; p < 8; ++p) G[1 + p] = -1;
    }
    G[1 + pos] = r;
  }
  __threadfence();
  __syncthreads();
  pdl_trigger();
}
extern "C" __global__ void __launch_bounds__(256) k_route_quant_m_nvfp4(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  route_quant_m_body<false>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);
}
extern "C" __global__ void __launch_bounds__(256) k_route_quant_m_mxfp8(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  route_quant_m_body<true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);
}

extern "C" __global__ void __launch_bounds__(256) k_route_quant_nvfp4(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  route_quant_body<false>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);
}
extern "C" __global__ void __launch_bounds__(256) k_route_quant_mxfp8(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out) {
  route_quant_body<true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);
}

// ================================================================================================
// LOOP CONTROLLER (passes > 0): out = rmsnorm((1 - tanh f) dest + tanh g msg, w) with
//   pair = bf16([rms(dest), rms(msg)]), hidden = bf16(pair . down) [64], g/f = hidden . gain/forget.
//   k_blend_down: grid (8, T), block 256: every CTA recomputes both row norms, warp w -> hidden 8j + w.
//   k_blend_up:   grid (9, T), block 256: thread -> element c, g / f (64-term dots), fp32 blend; the
//                 last CTA of the token (atomic counter) does the final RMSNorm -> bf16 out.
//   Replaces e_rmsnorm x3 + e_linear x3 + e_blend_mix.
// ================================================================================================
// Preserve the eight BF16-input FMAs in the original order.
DEV float blend_group(float acc, uint4 wv, const float* src, float rr) {
  const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
  const float4 a0 = *reinterpret_cast<const float4*>(src), a1 = *reinterpret_cast<const float4*>(src + 4);
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc = fmaf(b2f(f2b(__fmul_rn(av[2 * i], rr))), __uint_as_float(ww[i] << 16), acc);
    acc = fmaf(b2f(f2b(__fmul_rn(av[2 * i + 1], rr))), __uint_as_float(ww[i] & 0xffff0000u), acc);
  }
  return acc;
}

template <bool Prefetch>
DEV void shared_body(const float* __restrict__ dest, const float* __restrict__ msg,
                     const bf16* __restrict__ down, bf16* __restrict__ hidden) {
  pdl_wait();
  pdl_trigger();
  __shared__ float sh[16];
  __shared__ __align__(16) float raw[2][2304];
  const int t = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float* dr = dest + (long)t * 2304;
  const float* mr = msg + (long)t * 2304;
  float ss[2] = {0.f, 0.f};
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    const float a = dr[threadIdx.x + 256 * j], b = mr[threadIdx.x + 256 * j];
    raw[0][threadIdx.x + 256 * j] = a;
    raw[1][threadIdx.x + 256 * j] = b;
    ss[0] = fmaf(a, a, ss[0]);
    ss[1] = fmaf(b, b, ss[1]);
  }
  // The unchanged helper's CTA barriers also publish every raw input store.
  block_sum_vec<2>(ss, sh);
  const float r0 = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], 2304.0f), 1e-6f)), r1 = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], 2304.0f), 1e-6f));
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = down + (long)n * 4608;
  float acc = 0.f;
  if constexpr (!Prefetch) {
    for (int k0 = lane * 8; k0 < 4608; k0 += 256) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w + k0);
      const float* src = k0 < 2304 ? raw[0] + k0 : raw[1] + (k0 - 2304);
      const float rr = k0 < 2304 ? r0 : r1;
      acc = blend_group(acc, wv, src, rr);
    }
  } else {
    for (int batch = 0; batch < 18; batch += 6) {
      uint4 weights[6];
#pragma unroll
      for (int i = 0; i < 6; ++i)
        weights[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + (batch + i) * 256);
      // Source-level prefetch only: inspect SASS before asserting issued-load order.
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int k0 = lane * 8 + (batch + i) * 256;
        const float* src = k0 < 2304 ? raw[0] + k0 : raw[1] + (k0 - 2304);
        const float rr = k0 < 2304 ? r0 : r1;
        acc = blend_group(acc, weights[i], src, rr);
      }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) hidden[(long)t * 64 + n] = f2b(acc);
}

extern "C" __global__ void __launch_bounds__(256) k_blend_down(
    const float* __restrict__ dest, const float* __restrict__ msg,
    const bf16* __restrict__ down, bf16* __restrict__ hidden) {
  shared_body<true>(dest, msg, down, hidden);
}

extern "C" __global__ void __launch_bounds__(256) k_blend_up(const float* __restrict__ dest, const float* __restrict__ msg,
                                                            const bf16* __restrict__ hidden, const bf16* __restrict__ gain,
                                                            const bf16* __restrict__ forget, const bf16* __restrict__ norm_w,
                                                            float eps, float* __restrict__ blend, unsigned* __restrict__ counters,
                                                            bf16* __restrict__ out) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const uint4* gr = reinterpret_cast<const uint4*>(gain + (long)c * 64);
  const uint4* fr = reinterpret_cast<const uint4*>(forget + (long)c * 64);
  uint4 gpre[8], fpre[8];
#pragma unroll
  for (int q8 = 0; q8 < 8; ++q8) gpre[q8] = gr[q8], fpre[q8] = fr[q8];
  pdl_wait();
  pdl_trigger();
  __shared__ float hs[64];
  __shared__ float sh[8];
  __shared__ int last;
  if (threadIdx.x < 64) hs[threadIdx.x] = b2f(hidden[(long)t * 64 + threadIdx.x]);
  __syncthreads();
  float g = 0.f, f = 0.f;
#pragma unroll
  for (int q8 = 0; q8 < 8; ++q8) {
    const uint4 gv = gpre[q8], fv = fpre[q8];
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w}, fw[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      g = fmaf(hs[8 * q8 + 2 * i], __uint_as_float(gw[i] << 16), g);
      g = fmaf(hs[8 * q8 + 2 * i + 1], __uint_as_float(gw[i] & 0xffff0000u), g);
      f = fmaf(hs[8 * q8 + 2 * i], __uint_as_float(fw[i] << 16), f);
      f = fmaf(hs[8 * q8 + 2 * i + 1], __uint_as_float(fw[i] & 0xffff0000u), f);
    }
  }
  const long i = (long)t * 2304 + c;
  blend[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f)), dest[i]), __fmul_rn(tanhf(g), msg[i]));
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[t], 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  float v[SJ];
  float ss[1] = {0.f};
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    v[j] = __ldcg(&blend[(long)t * 2304 + threadIdx.x + 256 * j]);
    ss[0] = fmaf(v[j], v[j], ss[0]);
  }
  block_sum_vec<1>(ss, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], 2304.0f), eps));
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    const int cc = threadIdx.x + 256 * j;
    out[(long)t * 2304 + cc] = f2b(__fmul_rn(__fmul_rn(v[j], r), b2f(norm_w[cc])));
  }
  if (threadIdx.x == 0) counters[t] = 0;
}

// Several controller streams of one visit in one launch pair (the 3 attention-input streams q / k / v
// share dest and run together; the MLP stream follows attention and goes alone). blockIdx.z = stream.
// Each warp / thread loads its weight rows BEFORE griddepcontrol.wait, so under PDL the weights stream
// in while the previous kernel finishes. Per element the arithmetic is k_blend_down / k_blend_up's.
struct BlendSet {
  const float* dest[4];
  const float* msg[4];
  const bf16* down[4];
  const bf16* gain[4];
  const bf16* forget[4];
  const bf16* norm_w[4];
  bf16* out[4];
  bf16* hidden;        // scratch [4][T][64]
  float* blend;        // scratch [4][T][2304]
  unsigned* counters;  // [4][T], zeroed once, reset in-kernel
  float eps;
};
extern "C" __global__ void __launch_bounds__(256) k_blend_down_m(BlendSet B) {
  __shared__ float sh[16];
  const int t = blockIdx.y, z = blockIdx.z, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, T = gridDim.y;
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = B.down[z] + (long)n * 4608;
  uint4 wpre[18];
#pragma unroll
  for (int q = 0; q < 18; ++q) wpre[q] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * q);
  pdl_wait();
  pdl_trigger();
  const float* dr = B.dest[z] + (long)t * 2304;
  const float* mr = B.msg[z] + (long)t * 2304;
  float ss[2] = {0.f, 0.f};
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    const float a = dr[threadIdx.x + 256 * j], b = mr[threadIdx.x + 256 * j];
    ss[0] = fmaf(a, a, ss[0]);
    ss[1] = fmaf(b, b, ss[1]);
  }
  block_sum_vec<2>(ss, sh);
  const float r0 = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], 2304.0f), 1e-6f)), r1 = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], 2304.0f), 1e-6f));
  float acc = 0.f;
#pragma unroll
  for (int q = 0; q < 18; ++q) {
    const int k0 = lane * 8 + 256 * q;
    const uint32_t ww[4] = {wpre[q].x, wpre[q].y, wpre[q].z, wpre[q].w};
    const float* src = k0 < 2304 ? dr + k0 : mr + (k0 - 2304);
    const float rr = k0 < 2304 ? r0 : r1;
    const float4 a0 = *reinterpret_cast<const float4*>(src), a1 = *reinterpret_cast<const float4*>(src + 4);
    const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      acc = fmaf(b2f(f2b(__fmul_rn(av[2 * i2], rr))), __uint_as_float(ww[i2] << 16), acc);
      acc = fmaf(b2f(f2b(__fmul_rn(av[2 * i2 + 1], rr))), __uint_as_float(ww[i2] & 0xffff0000u), acc);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
  if (lane == 0) B.hidden[((long)z * T + t) * 64 + n] = f2b(acc);
}
extern "C" __global__ void __launch_bounds__(256) k_blend_up_m(BlendSet B) {
  __shared__ float hs[64];
  __shared__ float sh[8];
  __shared__ int last;
  const int t = blockIdx.y, z = blockIdx.z, T = gridDim.y, c = blockIdx.x * 256 + threadIdx.x;
  uint4 gpre[8], fpre[8];
  {
    const uint4* gr = reinterpret_cast<const uint4*>(B.gain[z] + (long)c * 64);
    const uint4* fr = reinterpret_cast<const uint4*>(B.forget[z] + (long)c * 64);
#pragma unroll
    for (int q8 = 0; q8 < 8; ++q8) gpre[q8] = gr[q8], fpre[q8] = fr[q8];
  }
  pdl_wait();
  pdl_trigger();
  if (threadIdx.x < 64) hs[threadIdx.x] = b2f(B.hidden[((long)z * T + t) * 64 + threadIdx.x]);
  __syncthreads();
  float g = 0.f, f = 0.f;
#pragma unroll
  for (int q8 = 0; q8 < 8; ++q8) {
    const uint32_t gw[4] = {gpre[q8].x, gpre[q8].y, gpre[q8].z, gpre[q8].w}, fw[4] = {fpre[q8].x, fpre[q8].y, fpre[q8].z, fpre[q8].w};
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      g = fmaf(hs[8 * q8 + 2 * i2], __uint_as_float(gw[i2] << 16), g);
      g = fmaf(hs[8 * q8 + 2 * i2 + 1], __uint_as_float(gw[i2] & 0xffff0000u), g);
      f = fmaf(hs[8 * q8 + 2 * i2], __uint_as_float(fw[i2] << 16), f);
      f = fmaf(hs[8 * q8 + 2 * i2 + 1], __uint_as_float(fw[i2] & 0xffff0000u), f);
    }
  }
  const float* dest = B.dest[z];
  const float* msg = B.msg[z];
  float* blend = B.blend + (long)z * T * 2304;
  const long i = (long)t * 2304 + c;
  blend[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f)), dest[i]), __fmul_rn(tanhf(g), msg[i]));
  __syncthreads();
  unsigned* counters = B.counters + (long)z * T;
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[t], 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  float v[SJ];
  float ss[1] = {0.f};
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    v[j] = __ldcg(&blend[(long)t * 2304 + threadIdx.x + 256 * j]);
    ss[0] = fmaf(v[j], v[j], ss[0]);
  }
  block_sum_vec<1>(ss, sh);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], 2304.0f), B.eps));
#pragma unroll
  for (int j = 0; j < SJ; ++j) {
    const int cc = threadIdx.x + 256 * j;
    B.out[z][(long)t * 2304 + cc] = f2b(__fmul_rn(__fmul_rn(v[j], r), b2f(B.norm_w[z][cc])));
  }
  if (threadIdx.x == 0) counters[t] = 0;
}

// ================================================================================================
// k_ctrl_c8: one whole loop controller per 8-CTA cluster (fast mode; replaces k_blend_down_m +
// k_blend_up_m). grid (8, T, streams), block 288, cluster (8, 1, 1); BlendSet's scratch fields are unused.
//   CTA c: down outputs 8c .. 8c+7 (one warp each, k_blend_down's per-element chain), up columns
//   288c .. 288c+287 (one thread each, k_blend_up's chains). The 64 hidden values and the 8 partial
//   sums of the output norm travel through distributed shared memory, so there is no second launch,
//   no global scratch and no last-CTA tail. The row norms are summed over 288 threads (different
//   fp32 order from the 256-thread kernels: a fast-mode tolerance, not bit equality).
// ================================================================================================
#define CT_T 288
DEV void ct_sum2(float& a, float& b, float* sh /* [9][2] */) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o), b += __shfl_xor_sync(0xffffffff, b, o);
  if (lane == 0) sh[warp * 2] = a, sh[warp * 2 + 1] = b;
  __syncthreads();
  a = sh[0], b = sh[1];
#pragma unroll
  for (int w = 1; w < 9; ++w) a += sh[w * 2], b += sh[w * 2 + 1];
}
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(CT_T, 1) k_ctrl_c8(BlendSet B) {
  __shared__ __align__(16) float pair[4608];
  __shared__ float hs[64];
  __shared__ float part[8];
  __shared__ float sh[2][18];
  const int t = blockIdx.y, z = blockIdx.z, j = threadIdx.x, lane = j & 31, warp = j >> 5;
  const uint32_t c = cl_rank();
  const int col = c * CT_T + j;
  uint4 wpre[18], gpre[8], fpre[8];
  if (warp < 8) {
    const bf16* w = B.down[z] + (long)(c * 8 + warp) * 4608;
#pragma unroll
    for (int q = 0; q < 18; ++q) wpre[q] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * q);
  }
  {
    const uint4* gr = reinterpret_cast<const uint4*>(B.gain[z] + (long)col * 64);
    const uint4* fr = reinterpret_cast<const uint4*>(B.forget[z] + (long)col * 64);
#pragma unroll
    for (int q8 = 0; q8 < 8; ++q8) gpre[q8] = gr[q8], fpre[q8] = fr[q8];
  }
  const float nw = b2f(B.norm_w[z][col]);
  cl_arrive_relaxed();  // phase 1: every CTA of the cluster has started (before any remote store)
  pdl_wait();
  pdl_trigger();
  const float* dr = B.dest[z] + (long)t * 2304;
  const float* mr = B.msg[z] + (long)t * 2304;
  float a[8], b[8], ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = dr[j + CT_T * i], b[i] = mr[j + CT_T * i];
    ss0 = fmaf(a[i], a[i], ss0), ss1 = fmaf(b[i], b[i], ss1);
  }
  const float dcol = dr[col], mcol = mr[col];
  ct_sum2(ss0, ss1, sh[0]);
  const float r0 = rsqrtf(__fadd_rn(__fdiv_rn(ss0, 2304.0f), 1e-6f)), r1 = rsqrtf(__fadd_rn(__fdiv_rn(ss1, 2304.0f), 1e-6f));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pair[j + CT_T * i] = b2f(f2b(__fmul_rn(a[i], r0)));
    pair[2304 + j + CT_T * i] = b2f(f2b(__fmul_rn(b[i], r1)));
  }
  __syncthreads();
  cl_wait();
  if (warp < 8) {
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 18; ++q) {
      const int k0 = lane * 8 + 256 * q;
      const uint32_t ww[4] = {wpre[q].x, wpre[q].y, wpre[q].z, wpre[q].w};
      const float4 p0 = *reinterpret_cast<const float4*>(pair + k0), p1 = *reinterpret_cast<const float4*>(pair + k0 + 4);
      const float av[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        acc = fmaf(av[2 * i2], __uint_as_float(ww[i2] << 16), acc);
        acc = fmaf(av[2 * i2 + 1], __uint_as_float(ww[i2] & 0xffff0000u), acc);
      }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    const float h = b2f(f2b(acc));
    if (lane < 8) cl_st(&hs[c * 8 + warp], lane, h);
  }
  cl_arrive();  // phase 2: all 64 hidden values are in every CTA
  cl_wait();
  float g = 0.f, f = 0.f;
#pragma unroll
  for (int q8 = 0; q8 < 8; ++q8) {
    const uint32_t gw[4] = {gpre[q8].x, gpre[q8].y, gpre[q8].z, gpre[q8].w}, fw[4] = {fpre[q8].x, fpre[q8].y, fpre[q8].z, fpre[q8].w};
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      g = fmaf(hs[8 * q8 + 2 * i2], __uint_as_float(gw[i2] << 16), g);
      g = fmaf(hs[8 * q8 + 2 * i2 + 1], __uint_as_float(gw[i2] & 0xffff0000u), g);
      f = fmaf(hs[8 * q8 + 2 * i2], __uint_as_float(fw[i2] << 16), f);
      f = fmaf(hs[8 * q8 + 2 * i2 + 1], __uint_as_float(fw[i2] & 0xffff0000u), f);
    }
  }
  const float v = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f)), dcol), __fmul_rn(tanhf(g), mcol));
  float s2 = v * v, dummy = 0.f;
  ct_sum2(s2, dummy, sh[1]);
  if (j < 8) cl_st(&part[c], j, s2);
  cl_arrive();  // phase 3: the 8 partial sums of the output norm are in every CTA
  cl_wait();
  float tot = part[0];
#pragma unroll
  for (int r = 1; r < 8; ++r) tot += part[r];
  const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, 2304.0f), B.eps));
  B.out[z][(long)t * 2304 + col] = f2b(__fmul_rn(__fmul_rn(v, rn), nw));
}

// k_ctrl_c8n (task verify-clean-floor, opus-vfloor): k_ctrl_c8 with several tokens per cluster. grid (8, GY, streams),
//   token t = blockIdx.y + GY i for t < T. One CTA per SM (288 threads x ~180 registers) and clusters of 8 leave room
//   for ~20 resident clusters, so k_ctrl_c8's grid of T x streams clusters ran in two waves at 8 rows x 3 streams
//   (20.8 us against 11.8 at 4 rows, measured). Here the weights (down rows, gain / forget columns, norm weight) are
//   loaded once per cluster and stay in registers across its tokens; every token runs k_ctrl_c8's arithmetic
//   unchanged (same chains, same 288-thread norm order): byte-identical outputs. Cluster barriers per token: the
//   relaxed arrive at the top of each token pairs with the first wait as in k_ctrl_c8; remote stores into hs / part
//   of token i + 1 happen after every CTA passed token i's last wait, so no CTA still reads them.
extern "C" __global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(CT_T, 1) k_ctrl_c8n(BlendSet B, int T) {
  __shared__ __align__(16) float pair[4608];
  __shared__ float hs[64];
  __shared__ float part[8];
  __shared__ float sh[2][18];
  const int z = blockIdx.z, j = threadIdx.x, lane = j & 31, warp = j >> 5;
  const uint32_t c = cl_rank();
  const int col = c * CT_T + j;
  uint4 gpre[8], fpre[8];
  // this warp's down row (9216 B) is re-read per token from L1 (registers for both it and gain / forget spill once
  // the body is a loop); pulled into L1 before the PDL wait
  const bf16* w = B.down[z] + (long)(c * 8 + (warp < 8 ? warp : 0)) * 4608;
  if (warp < 8) {
#pragma unroll
    for (int q = 0; q < 3; ++q)
      if (lane + 32 * q < 72) asm volatile("prefetch.global.L1 [%0];" ::"l"(w + 64 * (lane + 32 * q)));
  }
  {
    const uint4* gr = reinterpret_cast<const uint4*>(B.gain[z] + (long)col * 64);
    const uint4* fr = reinterpret_cast<const uint4*>(B.forget[z] + (long)col * 64);
#pragma unroll
    for (int q8 = 0; q8 < 8; ++q8) gpre[q8] = gr[q8], fpre[q8] = fr[q8];
  }
  const float nw = b2f(B.norm_w[z][col]);
  pdl_wait();
  pdl_trigger();
#pragma unroll 1
  for (int t = blockIdx.y; t < T; t += gridDim.y) {
    cl_arrive_relaxed();  // phase 1 (first token: every CTA of the cluster has started)
    const float* dr = B.dest[z] + (long)t * 2304;
    const float* mr = B.msg[z] + (long)t * 2304;
    float a[8], b[8], ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = dr[j + CT_T * i], b[i] = mr[j + CT_T * i];
      ss0 = fmaf(a[i], a[i], ss0), ss1 = fmaf(b[i], b[i], ss1);
    }
    const float dcol = dr[col], mcol = mr[col];
    ct_sum2(ss0, ss1, sh[0]);
    const float r0 = rsqrtf(__fadd_rn(__fdiv_rn(ss0, 2304.0f), 1e-6f)), r1 = rsqrtf(__fadd_rn(__fdiv_rn(ss1, 2304.0f), 1e-6f));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pair[j + CT_T * i] = b2f(f2b(__fmul_rn(a[i], r0)));
      pair[2304 + j + CT_T * i] = b2f(f2b(__fmul_rn(b[i], r1)));
    }
    __syncthreads();
    cl_wait();
    if (warp < 8) {
      uint4 wpre[18];
#pragma unroll
      for (int q = 0; q < 18; ++q) wpre[q] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * q);
      float acc = 0.f;
#pragma unroll
      for (int q = 0; q < 18; ++q) {
        const int k0 = lane * 8 + 256 * q;
        const uint32_t ww[4] = {wpre[q].x, wpre[q].y, wpre[q].z, wpre[q].w};
        const float4 p0 = *reinterpret_cast<const float4*>(pair + k0), p1 = *reinterpret_cast<const float4*>(pair + k0 + 4);
        const float av[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          acc = fmaf(av[2 * i2], __uint_as_float(ww[i2] << 16), acc);
          acc = fmaf(av[2 * i2 + 1], __uint_as_float(ww[i2] & 0xffff0000u), acc);
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
      const float h = b2f(f2b(acc));
      if (lane < 8) cl_st(&hs[c * 8 + warp], lane, h);
    }
    cl_arrive();  // phase 2: all 64 hidden values are in every CTA
    cl_wait();
    float g = 0.f, f = 0.f;
#pragma unroll
    for (int q8 = 0; q8 < 8; ++q8) {
      const uint32_t gw[4] = {gpre[q8].x, gpre[q8].y, gpre[q8].z, gpre[q8].w}, fw[4] = {fpre[q8].x, fpre[q8].y, fpre[q8].z, fpre[q8].w};
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        g = fmaf(hs[8 * q8 + 2 * i2], __uint_as_float(gw[i2] << 16), g);
        g = fmaf(hs[8 * q8 + 2 * i2 + 1], __uint_as_float(gw[i2] & 0xffff0000u), g);
        f = fmaf(hs[8 * q8 + 2 * i2], __uint_as_float(fw[i2] << 16), f);
        f = fmaf(hs[8 * q8 + 2 * i2 + 1], __uint_as_float(fw[i2] & 0xffff0000u), f);
      }
    }
    const float v = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f)), dcol), __fmul_rn(tanhf(g), mcol));
    float s2 = v * v, dummy = 0.f;
    ct_sum2(s2, dummy, sh[1]);
    if (j < 8) cl_st(&part[c], j, s2);
    cl_arrive();  // phase 3: the 8 partial sums of the output norm are in every CTA
    cl_wait();
    float tot = part[0];
#pragma unroll
    for (int r = 1; r < 8; ++r) tot += part[r];
    const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, 2304.0f), B.eps));
    B.out[z][(long)t * 2304 + col] = f2b(__fmul_rn(__fmul_rn(v, rn), nw));
  }
}

// ================================================================================================
// SLIDING-WINDOW ATTENTION (local layers), decode (NQ = 1) and verify (NQ = 8) rows.
//   Same canonical tree and per-element arithmetic as the global kernels (serving-engine/docs/
//   canonical-order.md: 16-key steps at absolute k0 = 0 mod 16, sub-ranges of 256, chunks of 1024,
//   groups of 32 chunks), plus the window mask: a row at position x sees keys max(0, x - 1023) .. x.
//   Keys come from the ring (slot p % cap) for p < n0 and from this call's rows (chunk) for p >= n0
//   (RowSrc), fp8 (dtype 0) or bf16 (dtype 1, converted to f16: exact for |v| >= 2^-14).
//   k_rel_bias: bias table [NQ][24][1024] bf16 (fp32 FMA chain over the 16 rel dims, as the global path)
//   k_local_attn: grid (8 KV heads, sr_hi - sr_lo + 1 <= 6 sub-ranges), block 128, dynamic smem
//   LA_SMEM_BYTES; sr_lo = max(0, p0 - 1023) / 256, sr_hi = (p0 + T - 1) / 256. One CTA per 256-key
//   sub-range (warp w computes column tile w); the last CTA of each KV head folds the sub-range
//   partials (sub-ranges of a chunk in order, chunks in canonical groups) and writes o fp32, lse and,
//   with gate/sink, the gated core bf16. Scratch: part [6][8][3 NQ][130] fp32, counters[8] zeroed once.
// ================================================================================================
#define LA_INV_SQRT_HD 0.08838834764831845f
#define LA_LOG2E 1.4426950408889634f
#define LA_SMEM_BYTES 73728  // dynamic shared bytes of k_local_attn_q* (16 fp8 / 8 bf16 steps of K and V)
#ifndef LA_FI
#define LA_FI 4
#endif
#define LA_MAX_SR 6          // sub-ranges a window of 1024 keys + 8 rows can touch
DEV uint32_t la_cvt_e4m3x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
DEV uint32_t la_pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV uint32_t la_bf16x2_to_f16x2(uint32_t w) { return la_pack_f16x2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); }
DEV float la_ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV void la_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t la_movtrans(uint32_t x) {
  uint32_t r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
extern "C" __global__ void k_rel_bias(const bf16* __restrict__ rq, const bf16* __restrict__ relproj, bf16* __restrict__ bias) {
  pdl_wait();
  pdl_trigger();
  const int r = blockIdx.x, h = blockIdx.y;
  float q[16];
#pragma unroll
  for (int x = 0; x < 16; ++x) q[x] = b2f(rq[(r * 24 + h) * 16 + x]);
  for (int d = threadIdx.x; d < 1024; d += blockDim.x) {
    float s = 0.f;
#pragma unroll
    for (int x = 0; x < 16; ++x) s = fmaf(q[x], b2f(relproj[x * 1024 + d]), s);
    bias[((long)r * 24 + h) * 1024 + d] = f2b(s);
  }
}

#ifdef LA_PROF
__device__ long long la_prof[64];
DEV long long la_gt() {
  long long r;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(r));
  return r;
}
#define LA_PT(i) \
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) la_prof[i] = clock64();
#define LA_GT(i) \
  if (blockIdx.x == 0 && threadIdx.x == 0) la_prof[i] = la_gt();
#else
#define LA_PT(i)
#define LA_GT(i)
#endif
DEV void la_wait_upto(int n) {  // cp.async.wait_group with a runtime bound (clamped: waiting for more is safe)
  switch (n < 0 ? 0 : n) {
#define LA_W(N) \
  case N: asm volatile("cp.async.wait_group " #N ";\n" ::); break;
    LA_W(0) LA_W(1) LA_W(2) LA_W(3) LA_W(4) LA_W(5) LA_W(6) LA_W(7) LA_W(8) LA_W(9) LA_W(10) LA_W(11) LA_W(12) LA_W(13) LA_W(14)
#undef LA_W
    default: asm volatile("cp.async.wait_group 15;\n" ::); break;
  }
}
// NTC: column tiles this CTA computes, starting at column col0 (task verify-row-cost: k_local_attn_q8c splits
// the 3 tiles of an 8-row block over 3 CTAs; columns are independent, so every column's bits are unchanged).
// SRW: keys per sub-range (one CTA); the in-kernel fold assumes 256 (other widths fold with k_local_fold_w).
template <int NQ, int NTC = (3 * NQ + 7) / 8, int SRW = 256>
DEV void local_attn_body(RowSrc K, RowSrc V, const bf16* __restrict__ q, const bf16* __restrict__ bias, int p0, int sr_lo,
                         int sri, int nsr, int nrows,
                         float* __restrict__ part, unsigned* __restrict__ counters, const bf16* __restrict__ gate,
                         const bf16* __restrict__ sink, float* __restrict__ o_out, float* __restrict__ lse_out,
                         bf16* __restrict__ core, int col0 = 0) {
  constexpr int NT = NTC;  // 8-column tiles; warp w < NT computes tile w (columns are independent)
  constexpr int COLS = 3 * NQ;  // partial layout
  pdl_wait();
  pdl_trigger();
  __shared__ uint32_t qb[NT][8][2][32];
  __shared__ int last;
  extern __shared__ __align__(16) uint8_t la_dyn[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  // this CTA: sub-range sri (of nsr) of one KV head; rows p0 .. p0 + nrows - 1 (nrows <= NQ)
  const int kh = blockIdx.x, sr = sr_lo + sri;
  LA_GT(40 + sri);
  const int kmax = p0 + nrows - 1;
  const int CV = 3 * nrows;  // valid columns
  const int klo = max(0, p0 - 1023);  // first key any row sees
  for (int idx = threadIdx.x; idx < NT * 8 * 2 * 32; idx += blockDim.x) {
    const int ln = idx & 31, reg = (idx >> 5) & 1, j = (idx >> 6) & 7, nt = idx >> 9;
    const int col = col0 + nt * 8 + (ln >> 2), d = 16 * j + 4 * (ln & 3) + 2 * reg;
    uint32_t val = 0;
    if (col < CV) {
      const bf16* qp = q + ((long)(col / 3) * 24 + kh * 3 + col % 3) * 128 + d;
      val = la_pack_f16x2(b2f(qp[0]), b2f(qp[1]));
    }
    qb[nt][j][reg][ln] = val;
  }
  const int kbeg = max(sr * SRW, klo & ~15);  // steps before every window are identities
  const int kend = min(sr * SRW + SRW, kmax + 1);
  const int nsteps = kbeg < kend ? (kend - kbeg + 15) / 16 : 0;
  // K/V of the sub-range go through a ring of `stages` 16-key steps in dynamic shared memory (rows
  // padded by 16 B against bank conflicts): all 16 steps at once for fp8 rows, 8 for bf16, issued as
  // 16-byte cp.async with one commit group per step. Address generation is incremental (ring slots
  // advance by 16 per step; no divisions in the loop: per-piece index math cost more than the copies).
  // Keys outside [klo, kmax] are zero-filled.
  const int kw = K.dtype == 1 ? 256 : 128, vw = V.dtype == 1 ? 256 : 128;
  const int kstr = kw + 16, vstr = vw + 16;
  const int stage_bytes = 16 * (kstr + vstr);
  const int stages = min(LA_SMEM_BYTES / stage_bytes, 16);
  // thread -> (row, 16-byte piece) of K and of V; bf16 rows take two passes of 8 rows
  const int kpl = kw >> 4, vpl = vw >> 4;                       // pieces per row: 8 or 16
  const int krow0 = threadIdx.x / kpl, kpc = threadIdx.x % kpl;  // rows krow0 (+ 8 for bf16)
  const int vrow0 = threadIdx.x / vpl, vpc = threadIdx.x % vpl;
  const int kpass = kpl >> 3, vpass = vpl >> 3;                 // 1 (fp8) or 2 (bf16)
  int kslot[2], vslot[2];
#pragma unroll
  for (int ps = 0; ps < 2; ++ps) {
    kslot[ps] = (kbeg + krow0 + 8 * ps) % K.cap;
    vslot[ps] = (kbeg + vrow0 + 8 * ps) % V.cap;
  }
  const uint8_t* kring = K.ring + kh * kw + 16 * kpc;
  const uint8_t* vring = V.ring + kh * vw + 16 * vpc;
  const uint8_t* kchk = K.chunk ? K.chunk + kh * kw + 16 * kpc : nullptr;
  const uint8_t* vchk = V.chunk ? V.chunk + kh * vw + 16 * vpc : nullptr;
  auto cp16 = [&](uint8_t* dst, const uint8_t* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src),
                 "r"(ok ? 16 : 0));
  };
  auto issue = [&](int si) {
    const int k0 = kbeg + 16 * si;
    uint8_t* sk = la_dyn + (si % stages) * stage_bytes;
    uint8_t* sv = sk + 16 * kstr;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      if (ps < kpass) {
        const int r = krow0 + 8 * ps, key = k0 + r;
        const bool ok = key >= klo && key <= kmax;
        const uint8_t* src = (kchk && key >= K.n0) ? kchk + (long)(key - K.n0) * K.chunk_stride : kring + (long)kslot[ps] * K.row_bytes;
        cp16(sk + r * kstr + 16 * kpc, ok ? src : K.ring, ok);
        kslot[ps] += 16;
        if (kslot[ps] >= K.cap) kslot[ps] -= K.cap;
      }
      if (ps < vpass) {
        const int r = vrow0 + 8 * ps, key = k0 + r;
        const bool ok = key >= klo && key <= kmax;
        const uint8_t* src = (vchk && key >= V.n0) ? vchk + (long)(key - V.n0) * V.chunk_stride : vring + (long)vslot[ps] * V.row_bytes;
        cp16(sv + r * vstr + 16 * vpc, ok ? src : V.ring, ok);
        vslot[ps] += 16;
        if (vslot[ps] >= V.cap) vslot[ps] -= V.cap;
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  const int first = min(nsteps, stages);
  LA_PT(61);
  for (int si = 0; si < first; ++si) issue(si);  // in order: the slots advance incrementally
  int issued = first;
  LA_PT(62);
  // Work split (one mma.sync per ~74 cycles per SM sub-partition is the limit, so all 4 warps share
  // the MMAs of every step): per batch of 4 steps, warp w computes the QK chains of step b0 + w (all
  // column tiles) and stores the masked log2-domain scores in shared memory; then every warp runs the
  // online softmax of all 4 steps (identical arithmetic, so identical m, l, P in every warp) and the PV
  // MMAs of its own 2 of the 8 dim tiles (mt = 2w, 2w + 1).
  __shared__ float4 scs[2][4][NT][32];
  __shared__ float2 scm[2][4][NT][32];  // per-step column maxima (lane-replicated over g)
  float m[NT][2], l[NT][2], o[NT][2][4];
  int cpos[NT][2], crow[NT][2], chead[NT][2];
  bool cvalid[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = col0 + nt * 8 + 2 * t + c;
      cvalid[nt][c] = col < CV;
      crow[nt][c] = cvalid[nt][c] ? col / 3 : 0;
      chead[nt][c] = kh * 3 + (cvalid[nt][c] ? col % 3 : 0);
      cpos[nt][c] = p0 + crow[nt][c];
      m[nt][c] = -INFINITY, l[nt][c] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) o[nt][i][0] = o[nt][i][1] = o[nt][i][2] = o[nt][i][3] = 0.f;
  }
  if (sri == 1) LA_GT(57);
  LA_PT(60);
  for (int b0 = 0, par = 0; b0 < nsteps; b0 += 4, par ^= 1) {
    const int nb = min(4, nsteps - b0);
    const int my = b0 + warp;  // the step whose scores this warp computes
    const int myk0 = kbeg + 16 * my;
    float bv[NT][2][2];  // bias of that step: issued before the wait so the loads overlap it
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int dist = cpos[nt][c] - (myk0 + g + 8 * hh);
          bv[nt][c][hh] = (warp < nb && dist >= 0 && dist < 1024) ? b2f(bias[((long)crow[nt][c] * 24 + chead[nt][c]) * 1024 + dist]) : 0.f;
        }
    la_wait_upto(issued - (b0 + nb));
    __syncthreads();
    LA_PT(b0 * 2 + 0);
    if (warp < nb) {
      const uint8_t* sk = la_dyn + (my % stages) * stage_bytes;
      uint32_t ka[8][4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint8_t* kr = sk + (g + 8 * hh) * kstr;
        if (K.dtype == 1) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint2 w = *reinterpret_cast<const uint2*>(kr + 2 * (16 * j + 4 * t));
            ka[j][hh] = la_bf16x2_to_f16x2(w.x);
            ka[j][2 + hh] = la_bf16x2_to_f16x2(w.y);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(kr + 16 * j + 4 * t);
            ka[j][hh] = la_cvt_e4m3x2((uint16_t)(w & 0xffff));
            ka[j][2 + hh] = la_cvt_e4m3x2((uint16_t)(w >> 16));
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; ++j) la_mma(acc, ka[j], qb[nt][j][0][lane], qb[nt][j][1][lane]);
        float v[4];
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int dist = cpos[nt][c] - (myk0 + g + 8 * hh);
            const float scv = fmaf(acc[2 * hh + c], LA_INV_SQRT_HD, bv[nt][c][hh]) * LA_LOG2E;
            v[2 * hh + c] = (cvalid[nt][c] && dist >= 0 && dist < 1024) ? scv : -INFINITY;
          }
        scs[par][warp][nt][lane] = make_float4(v[0], v[1], v[2], v[3]);
        float mx2[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float x = fmaxf(v[c], v[2 + c]);
          x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 4));
          x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 8));
          x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 16));
          mx2[c] = x;
        }
        scm[par][warp][nt][lane] = make_float2(mx2[0], mx2[1]);
      }
    }
    __syncthreads();
    LA_PT(b0 * 2 + 1);
    // pass A (independent across steps once the running maxima are known, which is a cheap fmax chain):
    // alpha, P (f16) and the row sums of every step; steps past the end are identities (alpha 1, P 0)
    float al[4][NT][2], rsum[4][NT][2];
    uint32_t pxs[4][NT][2];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const bool valid = u < nb;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const float4 sv4 = scs[par][u][nt][lane];
        const float vv[4] = {sv4.x, sv4.y, sv4.z, sv4.w};
        const float2 mx4 = scm[par][u][nt][lane];
        const float mxv[2] = {mx4.x, mx4.y};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float mprev = m[nt][c];
          const float mnew = valid ? fmaxf(mprev, mxv[c]) : mprev;
          float alpha = 1.f, v0 = 0.f, v1 = 0.f;
          if (valid && mnew != -INFINITY) {
            alpha = la_ex2(mprev - mnew);
            v0 = la_ex2(vv[c] - mnew), v1 = la_ex2(vv[2 + c] - mnew);
          }
          const __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
          pxs[u][nt][c] = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
          float rs = __half2float(h0) + __half2float(h1);
          rs += __shfl_xor_sync(0xffffffff, rs, 4);
          rs += __shfl_xor_sync(0xffffffff, rs, 8);
          rs += __shfl_xor_sync(0xffffffff, rs, 16);
          al[u][nt][c] = alpha, rsum[u][nt][c] = rs;
          m[nt][c] = mnew;
        }
      }
    }
    // pass B (the chain): l and o in step order, PV MMAs of this warp's dim tiles
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const bool valid = u < nb;
      const uint8_t* sv = la_dyn + ((b0 + u) % stages) * stage_bytes + 16 * kstr;
      // this warp's V fragments: dims 16 g + 4 w .. +3 of the 4 key pairs (mt = 2w, 2w + 1)
      uint32_t vk[4][2];
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        const uint8_t* vr = sv + (a < 2 ? 2 * t + a : 8 + 2 * t + (a - 2)) * vstr;
        if (V.dtype == 1) {
          const uint2 w = *reinterpret_cast<const uint2*>(vr + 32 * g + 8 * warp);
          vk[a][0] = la_bf16x2_to_f16x2(w.x), vk[a][1] = la_bf16x2_to_f16x2(w.y);
        } else {
          const uint32_t w = *reinterpret_cast<const uint32_t*>(vr + 16 * g + 4 * warp);
          vk[a][0] = la_cvt_e4m3x2((uint16_t)(w & 0xffff)), vk[a][1] = la_cvt_e4m3x2((uint16_t)(w >> 16));
        }
        if (!valid) vk[a][0] = vk[a][1] = 0u;  // stale stage: never let it reach the MMA
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          l[nt][c] = fmaf(l[nt][c], al[u][nt][c], rsum[u][nt][c]);
#pragma unroll
          for (int i = 0; i < 2; ++i) o[nt][i][c] *= al[u][nt][c], o[nt][i][2 + c] *= al[u][nt][c];
        }
        const uint32_t pb0 = la_movtrans(__byte_perm(pxs[u][nt][0], pxs[u][nt][1], 0x5410));
        const uint32_t pb1 = la_movtrans(__byte_perm(pxs[u][nt][0], pxs[u][nt][1], 0x7632));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint32_t a[4] = {__byte_perm(vk[0][i], vk[1][i], 0x5410), __byte_perm(vk[0][i], vk[1][i], 0x7632),
                                 __byte_perm(vk[2][i], vk[3][i], 0x5410), __byte_perm(vk[2][i], vk[3][i], 0x7632)};
          la_mma(o[nt][i], a, pb0, pb1);
        }
      }
    }
    if (issued < nsteps) {  // refill consumed stages (bf16 rows only)
      __syncthreads();
      while (issued < nsteps && issued < b0 + nb + stages) issue(issued++);
    }
  }
  LA_GT(46 + sri);
  // sub-range partial (m, l, o[128]) per column; o element (mt = 2w + i, hh) of lane (g, t) is dim
  // 16 g + 2 mt + hh
  {
    float* dst = part + ((long)(sri * 8 + kh)) * COLS * 130;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int col = col0 + nt * 8 + 2 * t + c;
        if (col >= CV) continue;
        float* B = dst + col * 130;
        if (warp == 0 && g == 0) B[0] = m[nt][c], B[1] = l[nt][c];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) B[2 + 16 * g + 2 * (2 * warp + i) + hh] = o[nt][i][2 * hh + c];
      }
  }
  if (!counters || SRW != 256) return;  // the fold runs as a separate kernel (k_local_fold, k_local_fold_w)
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[kh], 1u) == (unsigned)nsr - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  LA_GT(53);
  // fold this KV head's sub-range partials in the canonical order: the 4 sub-ranges of a chunk in order
  // (merge-A from the empty state), then chunks in groups of 32, then groups
  // thread d handles dim d of every column; columns go in groups of 4 whose partial loads are all
  // issued before any is used (the fold is latency-bound otherwise: 24 columns at T = 8)
  const int d = threadIdx.x;
  constexpr int FI = LA_FI;
  const int cend = min(CV, col0 + 8 * NT);
  for (int c0 = col0; c0 < cend; c0 += FI) {
    float pm[FI][LA_MAX_SR], pl[FI][LA_MAX_SR], po[FI][LA_MAX_SR], gg[FI], skv[FI];
#pragma unroll
    for (int f = 0; f < FI; ++f) {
      const int col = c0 + f;
      if (col >= cend) continue;
      const int r = col / 3, h = kh * 3 + col % 3;
#pragma unroll
      for (int i = 0; i < LA_MAX_SR; ++i)
        if (i < nsr) {
          const float* P = part + ((long)(i * 8 + kh) * COLS + col) * 130;
          pm[f][i] = __ldcg(&P[0]), pl[f][i] = __ldcg(&P[1]), po[f][i] = __ldcg(&P[2 + d]);
        }
      if (core) gg[f] = b2f(gate[(long)r * 3072 + h * 128 + d]), skv[f] = b2f(sink[r * 24 + h]);
    }
#pragma unroll
    for (int f = 0; f < FI; ++f) {
      const int col = c0 + f;
      if (col >= cend) continue;
      const int r = col / 3, h = kh * 3 + col % 3;
      float M = -INFINITY, L = 0.f, O = 0.f, gm = -INFINITY, gl = 0.f, go = 0.f;
      float cm = -INFINITY, cl = 0.f, co = 0.f;
      int cur_chunk = sr_lo >> 2, cur_group = sr_lo >> 7;
      auto fold_chunk = [&]() {
        const float mm = fmaxf(gm, cm);
        if (mm != -INFINITY) {
          const float fa = la_ex2(gm - mm), fb = la_ex2(cm - mm);
          gl = fmaf(gl, fa, cl * fb), go = fmaf(go, fa, co * fb), gm = mm;
        }
      };
      auto close_group = [&]() {
        const float mm = fmaxf(M, gm);
        if (mm != -INFINITY) {
          const float fa = la_ex2(M - mm), fb = la_ex2(gm - mm);
          L = fmaf(L, fa, gl * fb), O = fmaf(O, fa, go * fb), M = mm;
        }
      };
#pragma unroll
      for (int i = 0; i < LA_MAX_SR; ++i) {
        if (i < nsr) {
          const int s_ = sr_lo + i;
          if ((s_ >> 2) != cur_chunk) {
            fold_chunk();
            cm = -INFINITY, cl = 0.f, co = 0.f, cur_chunk = s_ >> 2;
            if ((cur_chunk >> 5) != cur_group) close_group(), gm = -INFINITY, gl = 0.f, go = 0.f, cur_group = cur_chunk >> 5;
          }
          const float mm = fmaxf(cm, pm[f][i]);
          float fa = 1.f, fb = 0.f;
          if (mm != -INFINITY) fa = la_ex2(cm - mm), fb = la_ex2(pm[f][i] - mm);
          cm = mm, cl = fmaf(cl, fa, pl[f][i] * fb), co = fmaf(co, fa, po[f][i] * fb);
        }
      }
      fold_chunk();
      close_group();
      const float lse = (M + __log2f(L)) * 0.6931471805599453f;
      const float on = O / L;
      const long oi = ((long)r * 24 + h) * 128 + d;
      if (o_out) o_out[oi] = on;
      if (d == 0 && lse_out) lse_out[r * 24 + h] = lse;
      if (core) core[(long)r * 3072 + h * 128 + d] = f2b(__fmul_rn(__fmul_rn(on, sigmoidf_t(gg[f])), sigmoidf_t(__fsub_rn(lse, skv[f]))));
    }
  }
  if (threadIdx.x == 0) counters[kh] = 0;
  LA_GT(52);
}
// Separate fold (same arithmetic as the in-kernel fold): grid (8 KV heads, 3 NQ columns), block 128,
// launched after k_local_attn_q* with counters = nullptr (which then only writes the partials).
// Spreads the 24 columns of an 8-row block over 24 CTAs instead of one latency-bound CTA.
extern "C" __global__ void __launch_bounds__(128) k_local_fold(const float* __restrict__ part, int NQ, int p0, int sr_lo, int nsr,
                                                               const bf16* __restrict__ gate, const bf16* __restrict__ sink,
                                                               float* __restrict__ o_out, float* __restrict__ lse_out, bf16* __restrict__ core) {
  pdl_wait();
  pdl_trigger();
  const int kh = blockIdx.x, col = blockIdx.y, d = threadIdx.x, COLS = 3 * NQ;
  const int r = col / 3, h = kh * 3 + col % 3;
  float pm[LA_MAX_SR], pl[LA_MAX_SR], po[LA_MAX_SR];
#pragma unroll
  for (int i = 0; i < LA_MAX_SR; ++i)
    if (i < nsr) {
      const float* P = part + ((long)(i * 8 + kh) * COLS + col) * 130;
      pm[i] = __ldcg(&P[0]), pl[i] = __ldcg(&P[1]), po[i] = __ldcg(&P[2 + d]);
    }
  const float gg = core ? b2f(gate[(long)r * 3072 + h * 128 + d]) : 0.f, skv = core ? b2f(sink[r * 24 + h]) : 0.f;
  float M = -INFINITY, L = 0.f, O = 0.f, gm = -INFINITY, gl = 0.f, go = 0.f;
  float cm = -INFINITY, cl = 0.f, co = 0.f;
  int cur_chunk = sr_lo >> 2, cur_group = sr_lo >> 7;
  auto fold_chunk = [&]() {
    const float mm = fmaxf(gm, cm);
    if (mm != -INFINITY) {
      const float fa = la_ex2(gm - mm), fb = la_ex2(cm - mm);
      gl = fmaf(gl, fa, cl * fb), go = fmaf(go, fa, co * fb), gm = mm;
    }
  };
  auto close_group = [&]() {
    const float mm = fmaxf(M, gm);
    if (mm != -INFINITY) {
      const float fa = la_ex2(M - mm), fb = la_ex2(gm - mm);
      L = fmaf(L, fa, gl * fb), O = fmaf(O, fa, go * fb), M = mm;
    }
  };
#pragma unroll
  for (int i = 0; i < LA_MAX_SR; ++i) {
    if (i < nsr) {
      const int s_ = sr_lo + i;
      if ((s_ >> 2) != cur_chunk) {
        fold_chunk();
        cm = -INFINITY, cl = 0.f, co = 0.f, cur_chunk = s_ >> 2;
        if ((cur_chunk >> 5) != cur_group) close_group(), gm = -INFINITY, gl = 0.f, go = 0.f, cur_group = cur_chunk >> 5;
      }
      const float mm = fmaxf(cm, pm[i]);
      float fa = 1.f, fb = 0.f;
      if (mm != -INFINITY) fa = la_ex2(cm - mm), fb = la_ex2(pm[i] - mm);
      cm = mm, cl = fmaf(cl, fa, pl[i] * fb), co = fmaf(co, fa, po[i] * fb);
    }
  }
  fold_chunk();
  close_group();
  const float lse = (M + __log2f(L)) * 0.6931471805599453f;
  const float on = O / L;
  const long oi = ((long)r * 24 + h) * 128 + d;
  if (o_out) o_out[oi] = on;
  if (d == 0 && lse_out) lse_out[r * 24 + h] = lse;
  if (core) core[(long)r * 3072 + h * 128 + d] = f2b(__fmul_rn(__fmul_rn(on, sigmoidf_t(gg)), sigmoidf_t(__fsub_rn(lse, skv))));
}
#define LOCAL_ATTN(NQ)                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) k_local_attn_q##NQ(                                        \
      RowSrc K, RowSrc V, const bf16* __restrict__ q, const bf16* __restrict__ bias, int p0, int sr_lo,         \
      float* __restrict__ part, unsigned* __restrict__ counters, const bf16* __restrict__ gate,                \
      const bf16* __restrict__ sink, float* __restrict__ o_out, float* __restrict__ lse_out, bf16* __restrict__ core) { \
    local_attn_body<NQ>(K, V, q, bias, p0, sr_lo, blockIdx.y, gridDim.y, NQ, part, counters, gate, sink, o_out, lse_out, core);           \
  }
LOCAL_ATTN(1)
LOCAL_ATTN(8)
// Verify steps of 2..8 rows (task verify-row-cost): grid (8 KV heads, nsr sub-ranges, ceil(3 T / 8) column tiles),
// block 128, dynamic smem LA_SMEM_BYTES. CTA z computes the 8 columns 8z .. 8z + 7 of k_local_attn_q8's 24 (one
// n-tile, the q1 kernel's per-CTA work) and the last sub-range CTA of each (KV head, z) folds them. T is the real row
// count: keys past p0 + T - 1 are zero-filled instead of read from unwritten staging rows (both masked). Every
// column's arithmetic is k_local_attn_q8's, so o / lse / core are bit-identical to it. Partials keep q8's layout
// [nsr][8][24][130]; counters[8 z + kh] (zeroed once, reset in-kernel).
extern "C" __global__ void __launch_bounds__(128) k_local_attn_q8c(
    RowSrc K, RowSrc V, const bf16* __restrict__ q, const bf16* __restrict__ bias, int p0, int sr_lo, int T,
    float* __restrict__ part, unsigned* __restrict__ counters, const bf16* __restrict__ gate,
    const bf16* __restrict__ sink, float* __restrict__ o_out, float* __restrict__ lse_out, bf16* __restrict__ core) {
  local_attn_body<8, 1>(K, V, q, bias, p0, sr_lo, blockIdx.y, gridDim.y, T, part, counters + 8 * blockIdx.z, gate, sink,
                        o_out, lse_out, core, 8 * blockIdx.z);
}
// Experiment (task verify-row-cost): sub-ranges of SRW keys, column tiles over blockIdx.z, partials only
// ([nsr][8][24][130]); k_local_fold_w folds them (flat order: not bit-identical to q8, judged against the floor).
#define LOCAL_ATTN_W(SRW)                                                                                     \
  extern "C" __global__ void __launch_bounds__(128) k_local_attn_w##SRW(                                     \
      RowSrc K, RowSrc V, const bf16* __restrict__ q, const bf16* __restrict__ bias, int p0, int sr_lo, int T, \
      float* __restrict__ part) {                                                                             \
    local_attn_body<8, 1, SRW>(K, V, q, bias, p0, sr_lo, blockIdx.y, gridDim.y, T, part, nullptr, nullptr,    \
                               nullptr, nullptr, nullptr, nullptr, 8 * blockIdx.z);                           \
  }
LOCAL_ATTN_W(64)
LOCAL_ATTN_W(128)
#define LA_MAX_SRW 20
// grid (8 KV heads, 3 T columns), block 128 (thread = dim): o, lse, gated core of one column from nsr partials.
extern "C" __global__ void __launch_bounds__(128) k_local_fold_w(const float* __restrict__ part, int nsr,
                                                                 const bf16* __restrict__ gate, const bf16* __restrict__ sink,
                                                                 float* __restrict__ o_out, float* __restrict__ lse_out, bf16* __restrict__ core) {
  pdl_wait();
  pdl_trigger();
  const int kh = blockIdx.x, col = blockIdx.y, d = threadIdx.x, COLS = 24;
  const int r = col / 3, h = kh * 3 + col % 3;
  float pm[LA_MAX_SRW], pl[LA_MAX_SRW], po[LA_MAX_SRW];
#pragma unroll
  for (int i = 0; i < LA_MAX_SRW; ++i)
    if (i < nsr) {
      const float* P = part + ((long)(i * 8 + kh) * COLS + col) * 130;
      pm[i] = __ldcg(&P[0]), pl[i] = __ldcg(&P[1]), po[i] = __ldcg(&P[2 + d]);
    }
  const float gg = b2f(gate[(long)r * 3072 + h * 128 + d]), skv = b2f(sink[r * 24 + h]);
  float M = -INFINITY;
#pragma unroll
  for (int i = 0; i < LA_MAX_SRW; ++i) if (i < nsr) M = fmaxf(M, pm[i]);
  float L = 0.f, O = 0.f;
#pragma unroll
  for (int i = 0; i < LA_MAX_SRW; ++i)
    if (i < nsr && pm[i] != -INFINITY) {
      const float f = la_ex2(pm[i] - M);
      L = fmaf(pl[i], f, L), O = fmaf(po[i], f, O);
    }
  const float lse = (M + __log2f(L)) * 0.6931471805599453f;
  const float on = O / L;
  const long oi = ((long)r * 24 + h) * 128 + d;
  o_out[oi] = on;
  if (d == 0) lse_out[r * 24 + h] = lse;
  core[(long)r * 3072 + h * 128 + d] = f2b(__fmul_rn(__fmul_rn(on, sigmoidf_t(gg)), sigmoidf_t(__fsub_rn(lse, skv))));
}
// Prefill: G groups of up to 8 rows in one launch, grid (8, LA_MAX_SR, G), block 128, dynamic smem
// LA_SMEM_BYTES. Group z covers rows 8z .. min(8z + 8, T) - 1 at positions p0 + 8z (q, bias, gate, sink,
// o, lse, core offset by 8z rows); its sub-range count is computed in-kernel and CTAs beyond it exit.
// Scratch per group: part [LA_MAX_SR][8][24][130] fp32 and counters[8] (zeroed once, reset in-kernel).
// Per-row arithmetic is that of k_local_attn_q8 (and q1) for the same rows.
extern "C" __global__ void __launch_bounds__(128) k_local_attn_groups(
    RowSrc K, RowSrc V, const bf16* __restrict__ q, const bf16* __restrict__ bias, int p0, int T,
    float* __restrict__ part, unsigned* __restrict__ counters, const bf16* __restrict__ gate,
    const bf16* __restrict__ sink, float* __restrict__ o_out, float* __restrict__ lse_out, bf16* __restrict__ core) {
  const int z = blockIdx.z, pz = p0 + 8 * z, nrows = min(8, T - 8 * z);
  const int sr_lo = max(0, pz - 1023) / 256, nsr = (pz + nrows - 1) / 256 - sr_lo + 1;
  if ((int)blockIdx.y >= nsr) return;
  const long r0 = 8L * z;
  local_attn_body<8>(K, V, q + r0 * 3072, bias + r0 * 24 * 1024, pz, sr_lo, blockIdx.y, nsr, nrows,
                     part + (long)z * LA_MAX_SR * 8 * 24 * 130, counters + 8 * z, gate ? gate + r0 * 3072 : nullptr,
                     sink ? sink + r0 * 24 : nullptr, o_out ? o_out + r0 * 3072 : nullptr, lse_out ? lse_out + r0 * 24 : nullptr,
                     core ? core + r0 * 3072 : nullptr);
}

// ================================================================================================
// DIAGNOSTIC: dependent-load latency (pointer chase over a buffer of n u32 indices), one thread.
// ================================================================================================
extern "C" __global__ void k_dbg_chase(const unsigned* __restrict__ next, int steps, long long* __restrict__ out) {
  unsigned i = 0;
  const long long t0 = clock64();
  for (int s = 0; s < steps; ++s) i = __ldcg(&next[i]);
  const long long t1 = clock64();
  out[0] = t1 - t0;
  out[1] = i;
}
extern "C" __global__ void k_dbg_bw(const uint4* __restrict__ src, int per_cta_u4, long long* __restrict__ out) {
  const uint4* p = src + (long)blockIdx.x * per_cta_u4;
  unsigned acc = 0;
  const long long t0 = clock64();
  for (int base = 0; base < per_cta_u4; base += 8 * blockDim.x) {
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __ldcg(p + base + threadIdx.x + j * blockDim.x);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
  }
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) out[blockIdx.x * 2] = t1 - t0;
  if (acc == 0x12345678u) out[1] = acc;
}

// DIAGNOSTIC: block-scaled MMA throughput (8 independent accumulators per warp)
template <bool MX>
DEV void dbg_mma_body(int iters, float* out) {
  float d[8][4] = {};
  uint32_t a[4] = {threadIdx.x, threadIdx.x * 3u, threadIdx.x * 5u, threadIdx.x * 7u};
  uint32_t b0 = threadIdx.x * 11u, b1 = threadIdx.x * 13u, sf = 0x7f7f7f7fu;
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (MX) mma_mxf8(d[j], a, b0, b1, 0x7fu, 0x7fu);
      else mma_nvf4(d[j], a, b0, b1, 0x38383838u, 0x38383838u);
    }
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
  if (s == 1.2345f) out[0] = s;
  (void)sf;
}
extern "C" __global__ void k_dbg_mma_nvf4(int iters, float* out) { dbg_mma_body<false>(iters, out); }
extern "C" __global__ void k_dbg_mma_mxf8(int iters, float* out) { dbg_mma_body<true>(iters, out); }

// ================================================================================================
// k_argmax_wide: e_argmax (first maximal index per row) spread over AM_CTAS CTAs per row; partials
// (value, index) per CTA, the last CTA of the row (atomic counter, reset after use) reduces them.
// Same result as e_argmax. grid (AM_CTAS, rows), block 256; part [rows][AM_CTAS] (float, int).
// ================================================================================================
#define AM_CTAS 64
extern "C" __global__ void __launch_bounds__(256) k_argmax_wide(const float* __restrict__ x, int V, int* __restrict__ out,
                                                               float* __restrict__ pv, int* __restrict__ pi,
                                                               unsigned* __restrict__ counters) {
  __shared__ float bv[256];
  __shared__ int bi[256];
  __shared__ int last;
  pdl_wait();
  pdl_trigger();
  const int row = blockIdx.y;
  const float* r = x + (long)row * V;
  const int per = (V + AM_CTAS - 1) / AM_CTAS, lo = blockIdx.x * per, hi = min(V, lo + per);
  float best = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float v = r[i];
    if (v > best) best = v, idx = i;
  }
  bv[threadIdx.x] = best;
  bi[threadIdx.x] = idx;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const float ov = bv[threadIdx.x + s];
      const int oi = bi[threadIdx.x + s];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    pv[row * AM_CTAS + blockIdx.x] = bv[0];
    pi[row * AM_CTAS + blockIdx.x] = bi[0];
    __threadfence();
    last = atomicAdd(&counters[row], 1u) == AM_CTAS - 1;
  }
  __syncthreads();
  if (!last || threadIdx.x >= 32) return;
  __threadfence();
  float b = -INFINITY;
  int bidx = 0x7fffffff;
  for (int k = threadIdx.x; k < AM_CTAS; k += 32) {
    const float v = __ldcg(&pv[row * AM_CTAS + k]);
    const int i = __ldcg(&pi[row * AM_CTAS + k]);
    if (v > b || (v == b && i < bidx)) b = v, bidx = i;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, b, o);
    const int oi = __shfl_xor_sync(0xffffffff, bidx, o);
    if (ov > b || (ov == b && oi < bidx)) b = ov, bidx = oi;
  }
  if (threadIdx.x == 0) {
    out[row] = bidx;
    counters[row] = 0;
  }
}

// ================================================================================================
// k_sample_gumbel: Session's temperature sampler on the device (Gumbel-max over all V classes, the
// host formula: u = ((mix(key, i) >> 11) + 0.5) / 2^53, u = min(u, 1 - 2^-53), score = v / t - ln(-ln u)
// in fp64, first maximal index). Same structure as k_argmax_wide: grid (AM_CTAS, 1), block 256;
// part (double, int) [AM_CTAS], counters[1] zeroed once, reset in-kernel.
// ================================================================================================
DEV unsigned long long sg_mix(unsigned long long a, unsigned long long b) {
  unsigned long long x = a ^ (b * 0x9e3779b97f4a7c15ull);
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  return x ^ (x >> 33);
}
extern "C" __global__ void __launch_bounds__(256) k_sample_gumbel(const float* __restrict__ x, int V, float t, unsigned long long key,
                                                                 int* __restrict__ out, double* __restrict__ pv, int* __restrict__ pi,
                                                                 unsigned* __restrict__ counters) {
  __shared__ double bv[256];
  __shared__ int bi[256];
  __shared__ int last;
  const int per = (V + AM_CTAS - 1) / AM_CTAS, lo = blockIdx.x * per, hi = min(V, lo + per);
  double best = -INFINITY;
  int idx = 0x7fffffff;
  const double td = (double)t;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    double u = ((double)(sg_mix(key, (unsigned long long)i) >> 11) + 0.5) / 9007199254740992.0;
    u = fmin(u, 1.0 - 1.1102230246251565e-16);
    const double s = (double)x[i] / td - log(-log(u));
    if (s > best) best = s, idx = i;
  }
  bv[threadIdx.x] = best;
  bi[threadIdx.x] = idx;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const double ov = bv[threadIdx.x + s];
      const int oi = bi[threadIdx.x + s];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    pv[blockIdx.x] = bv[0];
    pi[blockIdx.x] = bi[0];
    __threadfence();
    last = atomicAdd(&counters[0], 1u) == AM_CTAS - 1;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0) return;
  __threadfence();
  double b = -INFINITY;
  int bidx = 0x7fffffff;
  for (int k = 0; k < AM_CTAS; ++k) {
    const double v = __ldcg(&pv[k]);
    const int i = __ldcg(&pi[k]);
    if (v > b || (v == b && i < bidx)) b = v, bidx = i;
  }
  out[0] = bidx;
  counters[0] = 0;
}
