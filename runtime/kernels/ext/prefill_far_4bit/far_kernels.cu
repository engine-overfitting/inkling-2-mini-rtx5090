// Far-key prefill global attention on 4-bit keys (task prefill-far-4bit).
// nvcc -cubin -arch=sm_120a -O3. Launched through the CUDA driver API (far_probe.py; runtime later).
//
// Far keys = whole packed NVFP4 extents that every query row of the call sees in full (no causal
// mask, no relative bias: the bias only reaches 1024 positions back). For those keys:
//   S = Q K^T     on the block-scaled FP4 tensor cores (mma kind::mxf4nvf4, scale_vec::4X, ue4m3).
//                 K is consumed exactly as stored (e2m1 codes + e4m3 block-16 scales); Q is
//                 quantized to NVFP4 per 16-dim block, optionally as two terms (Q1 + residual Q2).
//   O += P V      on the block-scaled FP8 tensor cores (mma kind::mxf8f6f4, scale_vec::1X, ue8m0):
//                 P in e4m3 with one power-of-two scale per (row, 32 keys) chosen from that block's
//                 own maximum (no tail underflow, whatever the row maximum is); V decoded once per
//                 CTA from NVFP4 to e4m3 (one rounding) into a transposed shared tile.
//   Online softmax state per row: reference m (log2 units, lazily raised by >= RESCALE_THR), l and
//   O relative to 2^m, all fp32. Output = partial state (m, l, o[128]) per (split, row, head),
//   merged in fp32 with the near part by the caller.
// Storage (serving-engine/docs/kv.md): address(s, kv, p) = ext[p / E] + (2 s + kv) E rowb + (p % E) rowb,
//   NVFP4 row (576 B) = [8 heads][64 B codes, element 2j in the low nibble] + [8 heads][8 e4m3 scales].
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define NKV 8
#define NH 24
#define HD 128
#define ROWB_NV 576
#define PART 130  // m, l, o[128]

struct Ext {
  const unsigned long long* base;
  const unsigned char* dtype;
  int E;
  int stream;
  int S;
};

__device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// ---------------------------------------------------------------- tensor-core wrappers (SM120)
// Fragment layouts (CUTLASS SM120_16x8x64_TN_VS / 16x8x32, verified by layout_test_* below):
//   m16n8k64 e2m1: A reg r: row g + 8 (r & 1), k = 8 t + 32 (r >> 1) .. +7 (nibble j = k + j)
//                  B reg r: col g, k = 8 t + 32 r .. +7
//   m16n8k32 e4m3: A reg r: row g + 8 (r & 1), k = 4 t + 16 (r >> 1) .. +3 (byte j = k + j)
//                  B reg r: col g, k = 4 t + 16 r .. +3
//   C: c0, c1 = row g, cols 2t, 2t+1; c2, c3 = row g + 8.
__device__ __forceinline__ void mma_nvf4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
__device__ __forceinline__ void mma_mxf8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// f16 x f16 -> f16 accumulate (2x the f32-accumulate rate on SM120). d / c: {row g cols 2t,2t+1; row g+8}.
__device__ __forceinline__ void mma_f16h(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ uint32_t cvt_e2m1x2_f16x2(uint32_t byte) {
  uint32_t r;
  asm("{\n .reg .b8 b;\n cvt.u8.u32 b, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(r) : "r"(byte));
  return r;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2_f16x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
__device__ __forceinline__ uint16_t cvt_f16x2_e4m3x2(uint32_t v) {  // RN, satfinite
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float lo, float hi) {  // byte 0 = lo
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// ---------------------------------------------------------------- e2m1 / e4m3 helpers (quantizer)
__device__ __forceinline__ uint32_t e2m1_code(float x) {  // RN to the e2m1 grid, saturating, sign kept
  const float a = fabsf(x);
  const uint32_t i = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
  return i | (x < 0.f ? 8u : 0u);
}
__device__ __forceinline__ float e2m1_val(uint32_t c) {
  const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (c & 8) ? -t[c & 7] : t[c & 7];
}

// ================================================================================================
// Layout tests: one warp, logical inputs in global memory, fragments built by the documented maps.
//   nvf4: A codes [16][32 B] (64 k), A scales [16][4]; B codes [8][32 B], B scales [8][4]; D [16][8]
//   mxf8: A [16][32] e4m3, A scales [16] ue8m0; B [8][32] e4m3, B scales [8]; D [16][8]
// ================================================================================================
extern "C" __global__ void layout_test_nvf4(const uint8_t* A, const uint8_t* As, const uint8_t* B, const uint8_t* Bs,
                                            float* D) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  uint32_t a[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) a[r] = *reinterpret_cast<const uint32_t*>(A + (g + 8 * (r & 1)) * 32 + 4 * t + 16 * (r >> 1));
  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(B + g * 32 + 4 * t);
  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(B + g * 32 + 4 * t + 16);
  const uint32_t sfa = *reinterpret_cast<const uint32_t*>(As + (g + 8 * (t & 1)) * 4);
  const uint32_t sfb = *reinterpret_cast<const uint32_t*>(Bs + g * 4);
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  mma_nvf4(d, a, b0, b1, sfa, sfb);
  D[g * 8 + 2 * t] = d[0], D[g * 8 + 2 * t + 1] = d[1], D[(g + 8) * 8 + 2 * t] = d[2], D[(g + 8) * 8 + 2 * t + 1] = d[3];
}
extern "C" __global__ void layout_test_mxf8(const uint8_t* A, const uint8_t* As, const uint8_t* B, const uint8_t* Bs,
                                            float* D) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  uint32_t a[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) a[r] = *reinterpret_cast<const uint32_t*>(A + (g + 8 * (r & 1)) * 32 + 4 * t + 16 * (r >> 1));
  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(B + g * 32 + 4 * t);
  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(B + g * 32 + 4 * t + 16);
  const uint32_t sfa = As[g + 8 * (t & 1)];
  const uint32_t sfb = Bs[g];
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  mma_mxf8(d, a, b0, b1, sfa, sfb);
  D[g * 8 + 2 * t] = d[0], D[g * 8 + 2 * t + 1] = d[1], D[(g + 8) * 8 + 2 * t] = d[2], D[(g + 8) * 8 + 2 * t + 1] = d[3];
}

// ================================================================================================
// Q quantizer: bf16 q [T][24][128] -> NVFP4 term(s). codes [NTERM][T][24][64], scales [NTERM][T][24][8].
//   scale = e4m3_rn(amax / 6) (code clamps at 6); term 2 quantizes the residual of term 1.
//   grid ceil(T * 24 * 8 / 256), block 256: one thread per 16-dim block.
// ================================================================================================
extern "C" __global__ void far_q_quant(const uint16_t* __restrict__ q, int T, int nterm, uint8_t* __restrict__ codes,
                                       uint8_t* __restrict__ scales) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;  // (row, head, block)
  const long nblk = (long)T * NH * 8;
  if (idx >= nblk) return;
  float v[16];
  const uint16_t* src = q + idx * 16;
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = bf2f(src[j]);
  for (int term = 0; term < nterm; ++term) {
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
    __nv_fp8_e4m3 s8(am * (1.0f / 6.0f));
    float s = float(s8);
    if (s == 0.f && am > 0.f) { s8 = __nv_fp8_e4m3(1.0f / 512.0f); s = float(s8); }  // smallest subnormal
    const float inv = s > 0.f ? 1.0f / s : 0.f;
    uint8_t* cdst = codes + ((long)term * nblk + idx) * 8;
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint32_t c = e2m1_code(v[j] * inv);
      v[j] -= e2m1_val(c) * s;  // residual for the next term
      if (j < 8) w0 |= c << (4 * j); else w1 |= c << (4 * (j - 8));
    }
    reinterpret_cast<uint32_t*>(cdst)[0] = w0;
    reinterpret_cast<uint32_t*>(cdst)[1] = w1;
    scales[(long)term * nblk + idx] = s8.__x;
  }
}

// ================================================================================================
// far attention. CTA = FW (8) warps x 16 rows (rows i = r * 3 + j of KV head kh, r = query row, head 3 kh + j),
// keys of split z = extents [ext0 + z * per, ...). grid (ceil(3T / 128), 8, nsplit), block 256.
// out: part [nsplit][T][24][130] (m in log2 units, l, o[128] relative to 2^m).
// KF = 0: packed NVFP4 extents, QK on mxf4nvf4 with Q as QTERMS NVFP4 terms (far_q_quant).
// KF = 1: FP8 extents (unit-scale e4m3), QK on mxf8f6f4 with Q as MXFP8 (e4m3 + ue8m0 per 32 dims, far_q_mx8).
// PV is the same for both: P e4m3 with a ue8m0 scale per (row, 32 keys), V e4m3 transposed in shared memory.
// ================================================================================================
#ifndef FW
// Warps per CTA (16 query-head rows each). 8 is the v2 shape, the only one with a clean power record on this
// card (~545 W at 950k). 12 warps measured 12% faster per far visit but ran the whole prefill at the 575 W cap
// with hw-thermal-slowdown events (results/2026-11-26-xid79-bisect); do not raise it by default.
#define FW 8
#endif
#ifndef FT_NV
#define FT_NV 64               // NVFP4 keys per pipeline stage / barrier (64 or 128)
#endif
#define NST_NV (FT_NV == 64 ? 4 : 3)
#define KSTR 80                // NV4: bytes per key row of the raw K code tile (64 + 16 pad: conflict-free ldmatrix)
#define KSTR8 144              // FP8: bytes per key row of the raw K / V tiles (128 + 16 pad)
// dynamic smem: NV4 = NST_NV * FT_NV * 160 + 2 * 128 * (FT_NV + 16); F8 = 4 * 64 * 288 + 2 * 128 * 80
#define RESCALE_THR 16.0f
#define QK_SCALE 0.12751743074602467f  // log2(e) / sqrt(128)
#define ROWB_F8 1024

// 4 keys' words (byte d = dim d) -> 4 dims' words (byte k = key k)
__device__ __forceinline__ void transpose4x4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t (&d)[4]) {
  const uint32_t lo01 = __byte_perm(a0, a1, 0x5140), hi01 = __byte_perm(a0, a1, 0x7362);
  const uint32_t lo23 = __byte_perm(a2, a3, 0x5140), hi23 = __byte_perm(a2, a3, 0x7362);
  d[0] = __byte_perm(lo01, lo23, 0x5410);
  d[1] = __byte_perm(lo01, lo23, 0x7632);
  d[2] = __byte_perm(hi01, hi23, 0x5410);
  d[3] = __byte_perm(hi01, hi23, 0x7632);
}

template <int KF, int QTERMS, int FTK, int NST>
__device__ __forceinline__ void far_attn_body(Ext X, const uint8_t* __restrict__ qc, const uint8_t* __restrict__ qs,
                                              int T, int ext0, int next, int per, float* __restrict__ part) {
  extern __shared__ __align__(16) unsigned char fsm[];
  // KF = 5 (task long-prefill-speed): FP8-K / NVFP4-V extents (DT_FP8K_NV4V): K as KF = 1, V as KF = 0.
  constexpr bool K8 = KF != 0;                    // K tile is FP8 (1024 B rows)
  constexpr bool QMX = KF == 1 || KF == 5;        // QK on mxf8f6f4 with MXFP8 Q
  constexpr bool QH = KF >= 2 && KF <= 4;         // exact Q (f16 QK)
  constexpr bool VNV = KF == 0 || KF == 5;        // V stored NVFP4 (decoded to e4m3 in shared memory)
  constexpr int STAGE = KF == 5 ? FTK * (KSTR8 + 64 + 8) : K8 ? 2 * FTK * KSTR8 : FTK * (KSTR + 8 + 64 + 8);
  constexpr int VTS = FTK + 16;  // bytes per dim row of the transposed V tile
  constexpr int NSUB = FTK / 64;
  constexpr int NQ = K8 ? 4 : 2;      // QK k-steps per term (32 or 64 dims each)
  constexpr int NT = QTERMS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.y, z = blockIdx.z;
  const int ROWS = 3 * T;
  const int i0 = blockIdx.x * (16 * FW) + warp * 16;
  const int e_lo = ext0 + z * per, e_hi = min(ext0 + next, e_lo + per);
  const int tiles_per_ext = X.E / FTK;
  const int ntiles = max(0, e_hi - e_lo) * tiles_per_ext;
  const long nblk = (long)T * NH * 8;

  // ---- Q fragments. NV4 (m16n8k64): reg r: row g + 8 (r & 1), dims 64 s + 8 t + 32 (r >> 1) .. +7 (4 bytes)
  //                  FP8 (m16n8k32): reg r: row g + 8 (r & 1), dims 32 s + 4 t + 16 (r >> 1) .. +3 (4 bytes)
  uint32_t qa[NT][NQ][4], qsf[NT][NQ];
  // KF = 2: Q as f16 (exact from bf16) for m16n8k16 f16 MMAs against K e4m3 -> f16 (exact). The k order inside each
  // 32-dim step follows the e4m3 B fragment: MMA half hf covers dims 32 s + 16 hf + 4 t .. +3, logical k (2t, 2t+1)
  // = dims +0, +1 and (2t+8, 2t+9) = dims +2, +3. qh[s][hf] = {row g +0/+1, row g+8 +0/+1, row g +2/+3, row g+8 +2/+3}.
  uint32_t qh[QH ? 4 : 1][2][4];
  if constexpr (QH) {
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(qc);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int i = i0 + g + 8 * hh;
      const bool v = i < ROWS;
      const long rh = v ? (long)(i / 3) * NH + kh * 3 + i % 3 : 0;
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint16_t* src = q16 + rh * 128 + 32 * s + 16 * hf + 4 * t;
          qh[s][hf][hh] = v ? pack_f16x2(bf2f(src[0]), bf2f(src[1])) : 0u;
          qh[s][hf][hh + 2] = v ? pack_f16x2(bf2f(src[2]), bf2f(src[3])) : 0u;
        }
    }
  } else {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int i = i0 + g + 8 * hh;
      const bool v = i < ROWS;
      const long rh = v ? (long)(i / 3) * NH + kh * 3 + i % 3 : 0;
#pragma unroll
      for (int term = 0; term < NT; ++term)
#pragma unroll
        for (int s = 0; s < NQ; ++s)
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const uint8_t* src = K8 ? qc + (long)term * T * NH * 128 + rh * 128 + 32 * s + 4 * t + 16 * rr
                                    : qc + ((long)term * nblk * 8) + rh * 64 + 32 * s + 4 * t + 16 * rr;
            qa[term][s][hh + 2 * rr] = v ? *reinterpret_cast<const uint32_t*>(src) : 0u;
          }
    }
    // SFA: lane supplies the scales of row g + 8 (t & 1)
    const int i = i0 + g + 8 * (t & 1);
    const bool v = i < ROWS;
    const long rh = v ? (long)(i / 3) * NH + kh * 3 + i % 3 : 0;
#pragma unroll
    for (int term = 0; term < NT; ++term)
#pragma unroll
      for (int s = 0; s < NQ; ++s)
        qsf[term][s] = K8 ? (v ? (uint32_t)qs[(long)term * T * NH * 4 + rh * 4 + s] : 127u)
                          : (v ? *reinterpret_cast<const uint32_t*>(qs + (long)term * nblk + rh * 8 + 4 * s) : 0x38383838u);
  }

  // lacc: an extra PV n-tile against V = 1, so l is the sum of the *rounded* probabilities (consistent with O)
  float m[2] = {-INFINITY, -INFINITY}, o[16][4], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(fsm);
  auto stage_addr = [&](int st) { return sbase + (uint32_t)(st * STAGE); };
  const uint32_t vt_base = sbase + NST * STAGE;

  auto issue = [&](int tile) {
    if (tile < ntiles && threadIdx.x < 256) {
      const int e = e_lo + tile / tiles_per_ext, r0 = (tile % tiles_per_ext) * FTK;
      const uint8_t* ext = reinterpret_cast<const uint8_t*>(X.base[e]);
      const uint32_t sa = stage_addr(tile % NST);
#pragma unroll
      for (int rep = 0; rep < NSUB; ++rep) {
        const int key = (threadIdx.x >> 2) + 64 * rep, c = threadIdx.x & 3;
        if constexpr (KF == 5) {
          const uint8_t* kpl = ext + (long)X.stream * X.E * (ROWB_F8 + ROWB_NV);
          const uint8_t* vpl = kpl + (long)X.E * ROWB_F8;
          const long ro = (long)(r0 + key) * ROWB_F8 + kh * 128;
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) cp16(sa + key * KSTR8 + 16 * (c + 4 * cc), kpl + ro + 16 * (c + 4 * cc));
          cp16(sa + FTK * KSTR8 + key * 64 + 16 * c, vpl + (long)(r0 + key) * ROWB_NV + kh * 64 + 16 * c);
          const int k1 = (threadIdx.x & 63) + 64 * rep;
          if (threadIdx.x < 64) cp8(sa + FTK * KSTR8 + FTK * 64 + k1 * 8, vpl + (long)(r0 + k1) * ROWB_NV + 512 + kh * 8);
        } else if (KF) {
          const uint8_t* kpl = ext + (long)(2 * X.stream) * X.E * ROWB_F8;
          const uint8_t* vpl = kpl + (long)X.E * ROWB_F8;
          const long ro = (long)(r0 + key) * ROWB_F8 + kh * 128;
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            cp16(sa + key * KSTR8 + 16 * (c + 4 * cc), kpl + ro + 16 * (c + 4 * cc));
            cp16(sa + FTK * KSTR8 + key * KSTR8 + 16 * (c + 4 * cc), vpl + ro + 16 * (c + 4 * cc));
          }
        } else {
          const uint8_t* kpl = ext + (long)(2 * X.stream) * X.E * ROWB_NV;
          const uint8_t* vpl = kpl + (long)X.E * ROWB_NV;
          const long ro = (long)(r0 + key) * ROWB_NV;
          cp16(sa + key * KSTR + 16 * c, kpl + ro + kh * 64 + 16 * c);
          cp16(sa + FTK * KSTR + FTK * 8 + key * 64 + 16 * c, vpl + ro + kh * 64 + 16 * c);
          const int k1 = (threadIdx.x & 63) + 64 * rep;
          if (threadIdx.x < 64) cp8(sa + FTK * KSTR + k1 * 8, kpl + (long)(r0 + k1) * ROWB_NV + 512 + kh * 8);
          else if (threadIdx.x < 128) cp8(sa + FTK * KSTR + FTK * 8 + FTK * 64 + k1 * 8, vpl + (long)(r0 + k1) * ROWB_NV + 512 + kh * 8);
        }
      }
    }
    cp_commit();
  };
  // V -> e4m3, transposed [dim][slot]. thread = (slot quad sq 0..15, 8-dim group h 0..15).
  // Slots 4 tt .. +3 of 32-key block b, half hi hold keys 32 b + 16 hi + {2 tt, 2 tt + 1, 8 + 2 tt, 9 + 2 tt}:
  // the order in which the S accumulator fragment holds them, so P needs no shuffle to become an A operand.
  auto decode_v = [&](int tile) {
#ifndef STUDY_NODECODE
    if (tile >= ntiles || threadIdx.x >= 256) return;
    const unsigned char* st = fsm + (tile % NST) * STAGE;
    unsigned char* vt = fsm + NST * STAGE + (tile & 1) * HD * VTS;
    const int h = threadIdx.x >> 4;
#pragma unroll
    for (int rep = 0; rep < NSUB; ++rep) {
    const int sq = (threadIdx.x & 15) + 16 * rep;
    const int b = sq >> 3, hi = (sq >> 2) & 1, tt = sq & 3;
    const int kb = 32 * b + 16 * hi + 2 * tt;
    const int keys[4] = {kb, kb + 1, kb + 8, kb + 9};
    if (!VNV) {
      const unsigned char* vc = st + FTK * KSTR8;
      uint32_t w[2][4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint2 x = *reinterpret_cast<const uint2*>(vc + keys[kk] * KSTR8 + 8 * h);
        w[0][kk] = x.x, w[1][kk] = x.y;
      }
#pragma unroll
      for (int ww = 0; ww < 2; ++ww) {
        uint32_t d[4];
        transpose4x4(w[ww][0], w[ww][1], w[ww][2], w[ww][3], d);
#pragma unroll
        for (int u = 0; u < 4; ++u) *reinterpret_cast<uint32_t*>(vt + (8 * h + 4 * ww + u) * VTS + 4 * sq) = d[u];
      }
    } else {
      const unsigned char* vc = KF == 5 ? st + FTK * KSTR8 : st + FTK * KSTR + FTK * 8;
      const unsigned char* vs = vc + FTK * 64;
      uint32_t e8[4][4];  // [key][dim pair u] e4m3x2 (dims 8h + 2u, +1) in the low 16 bits
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(vc + keys[kk] * 64 + 4 * h);
        const uint32_t sc = cvt_e4m3x2_f16x2((uint16_t)vs[keys[kk] * 8 + (h >> 1)]);
        const uint32_t sc2 = __byte_perm(sc, sc, 0x1010);
#pragma unroll
        for (int u = 0; u < 4; ++u) e8[kk][u] = cvt_f16x2_e4m3x2(hmul2(cvt_e2m1x2_f16x2((w >> (8 * u)) & 0xff), sc2));
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t k01 = e8[0][u] | (e8[1][u] << 16);  // k0d0 k0d1 k1d0 k1d1
        const uint32_t k23 = e8[2][u] | (e8[3][u] << 16);
        const uint32_t d0 = __byte_perm(k01, k23, 0x6420), d1 = __byte_perm(k01, k23, 0x7531);
        const int dim = 8 * h + 2 * u;
        *reinterpret_cast<uint32_t*>(vt + dim * VTS + 4 * sq) = d0;
        *reinterpret_cast<uint32_t*>(vt + (dim + 1) * VTS + 4 * sq) = d1;
      }
    }
    }
#endif
  };

  for (int s = 0; s < NST - 1; ++s) issue(s);
  cp_wait<NST - 2>();
  __syncthreads();
  decode_v(0);
  for (int tile = 0; tile < ntiles; ++tile) {
    cp_wait<NST - 3>();  // tile + 1 landed
    __syncthreads();         // Vt[tile & 1] complete; everyone is done with tile - 1
    issue(tile + NST - 1);
    decode_v(tile + 1);
    const uint32_t sa = stage_addr(tile % NST);
#pragma unroll 1
    for (int sub = 0; sub < NSUB; ++sub) {
    // ---- S = Q K^T: 8 n-tiles of 8 keys
    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0.f;
      if (K8) {
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {  // ldmatrix x4 = 16-byte chunks 4 hq .. 4 hq + 3 = (step 2 hq: b0, b1), (2 hq + 1: b0, b1)
          uint32_t kb4[4];
          ldsm_x4(kb4, sa + (uint32_t)((64 * sub + 8 * j + (lane & 7)) * KSTR8 + 16 * (4 * hq + (lane >> 3))));
          if constexpr (KF == 4) {  // f16 accumulation over the 64 dims of this hq (4 MMAs), then fp32
            uint32_t hacc[2] = {0u, 0u};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const uint32_t lo = cvt_e4m3x2_f16x2((uint16_t)(kb4[r] & 0xffffu));
              const uint32_t hi = cvt_e4m3x2_f16x2((uint16_t)(kb4[r] >> 16));
              mma_f16h(hacc, qh[2 * hq + (r >> 1)][r & 1], lo, hi);
            }
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[1]));
            sacc[j][0] += f0.x, sacc[j][1] += f0.y, sacc[j][2] += f1.x, sacc[j][3] += f1.y;
            continue;
          }
          if constexpr (QH) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {  // kb4[r] = step 2 hq + (r >> 1), half r & 1: dims 4t .. 4t + 3 of that half
              const uint32_t lo = cvt_e4m3x2_f16x2((uint16_t)(kb4[r] & 0xffffu));
              const uint32_t hi = cvt_e4m3x2_f16x2((uint16_t)(kb4[r] >> 16));
              mma_f16(sacc[j], qh[2 * hq + (r >> 1)][r & 1], lo, hi);
            }
            continue;
          }
#pragma unroll
          for (int term = 0; term < NT; ++term) {
            mma_mxf8(sacc[j], qa[term][2 * hq], kb4[0], kb4[1], qsf[term][2 * hq], 127u);
            mma_mxf8(sacc[j], qa[term][2 * hq + 1], kb4[2], kb4[3], qsf[term][2 * hq + 1], 127u);
          }
        }
      } else {
        uint32_t kb4[4];  // (step 0: b0, b1), (step 1: b0, b1)
        ldsm_x4(kb4, sa + (uint32_t)((64 * sub + 8 * j + (lane & 7)) * KSTR + 16 * (lane >> 3)));
        const uint32_t* ksc = reinterpret_cast<const uint32_t*>(fsm + (tile % NST) * STAGE + FTK * KSTR + (64 * sub + 8 * j + g) * 8);
        const uint32_t sb0 = ksc[0], sb1 = ksc[1];
#pragma unroll
        for (int term = 0; term < NT; ++term) {
          mma_nvf4(sacc[j], qa[term][0], kb4[0], kb4[1], qsf[term][0], sb0);
          mma_nvf4(sacc[j], qa[term][1], kb4[2], kb4[3], qsf[term][1], sb1);
        }
      }
    }
    // ---- softmax with per-(row, 32-key) power-of-two P scales
    uint32_t pa[2][4], psf[2][2];  // [32-key block][A reg], [block][row half]
    uint32_t ph[KF == 3 ? 2 : 1][2][4];  // KF = 3: f16 P, [block][16-key half][A reg]
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float bm[2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float mx = -INFINITY;
#pragma unroll
        for (int j = 4 * b; j < 4 * b + 4; ++j) mx = fmaxf(mx, fmaxf(sacc[j][2 * hh], sacc[j][2 * hh + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        bm[b] = mx * QK_SCALE;
      }
      const float tm = fmaxf(bm[0], bm[1]);
      // KF = 3 keeps P in f16 without block scales: p = 2^(s - m) <= 2^8 needs the tighter lazy threshold
      if (tm > m[hh] + (KF == 3 ? 8.0f : RESCALE_THR)) {
        const float alpha = ex2(m[hh] - tm);
        lacc[2 * hh] *= alpha, lacc[2 * hh + 1] *= alpha;
#pragma unroll
        for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
        m[hh] = tm;
      }
      if constexpr (KF == 3) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          float p[8];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            p[2 * jj] = ex2(fmaf(sacc[4 * b + jj][2 * hh], QK_SCALE, -m[hh]));
            p[2 * jj + 1] = ex2(fmaf(sacc[4 * b + jj][2 * hh + 1], QK_SCALE, -m[hh]));
          }
          // f16 A fragment of the 16-key half kk2: {row g slots 4t,4t+1; row g+8 same; row g slots 4t+2,4t+3; row g+8}
#pragma unroll
          for (int kk2 = 0; kk2 < 2; ++kk2) {
            ph[b][kk2][hh] = pack_f16x2(p[4 * kk2], p[4 * kk2 + 1]);
            ph[b][kk2][hh + 2] = pack_f16x2(p[4 * kk2 + 2], p[4 * kk2 + 3]);
          }
        }
        continue;
      }
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        int E = (int)ceilf(bm[b] - m[hh]) - 8;
        E = max(-126, min(127, E));
        const float base = m[hh] + (float)E;
        float p[8];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          p[2 * jj] = ex2(fmaf(sacc[4 * b + jj][2 * hh], QK_SCALE, -base));
          p[2 * jj + 1] = ex2(fmaf(sacc[4 * b + jj][2 * hh + 1], QK_SCALE, -base));
        }
        // A reg (row half hh, k half kk2): slots 4t .. +3 = keys (j = 2 kk2, c 0..1), (j = 2 kk2 + 1, c 0..1)
#pragma unroll
        for (int kk2 = 0; kk2 < 2; ++kk2) {
          const uint32_t lo = cvt_f32x2_e4m3x2(p[4 * kk2], p[4 * kk2 + 1]);
          const uint32_t hi = cvt_f32x2_e4m3x2(p[4 * kk2 + 2], p[4 * kk2 + 3]);
          pa[b][hh + 2 * kk2] = lo | (hi << 16);
        }
        psf[b][hh] = (uint32_t)(E + 127);
      }
    }
    // ---- O += P V: 2 k-steps (32 keys) x 16 n-tiles (8 dims); ldmatrix x4 = (n: b0, b1), (n + 1: b0, b1)
    const uint32_t vb = vt_base + (uint32_t)((tile & 1) * HD * VTS);
    if constexpr (KF == 3) {  // PV on f16 MMAs: V e4m3 -> f16 (exact) per B register, two k16 halves per 32 keys
#pragma unroll
      for (int b = 0; b < 2; ++b) {
#pragma unroll
        for (int n = 0; n < 16; n += 2) {
          uint32_t vb4[4];
          ldsm_x4(vb4, vb + (uint32_t)((8 * (n + (lane >> 4)) + (lane & 7)) * VTS + 64 * sub + 32 * b + 16 * ((lane >> 3) & 1)));
#pragma unroll
          for (int r = 0; r < 4; ++r) {  // vb4: (n: half 0, half 1), (n + 1: half 0, half 1)
            const uint32_t lo = cvt_e4m3x2_f16x2((uint16_t)(vb4[r] & 0xffffu));
            const uint32_t hi = cvt_e4m3x2_f16x2((uint16_t)(vb4[r] >> 16));
            mma_f16(o[n + (r >> 1)], ph[b][r & 1], lo, hi);
          }
        }
#pragma unroll
        for (int kk2 = 0; kk2 < 2; ++kk2) mma_f16(lacc, ph[b][kk2], 0x3c003c00u, 0x3c003c00u);
      }
    } else
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t sfa = psf[b][t & 1];
#pragma unroll
      for (int n = 0; n < 16; n += 2) {
        uint32_t vb4[4];
        ldsm_x4(vb4, vb + (uint32_t)((8 * (n + (lane >> 4)) + (lane & 7)) * VTS + 64 * sub + 32 * b + 16 * ((lane >> 3) & 1)));
        mma_mxf8(o[n], pa[b], vb4[0], vb4[1], sfa, 127u);
        mma_mxf8(o[n + 1], pa[b], vb4[2], vb4[3], sfa, 127u);
      }
      mma_mxf8(lacc, pa[b], 0x38383838u, 0x38383838u, sfa, 127u);
    }
      }
  }
  // ---- write the partial state
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const float ll = lacc[2 * hh];
    const int i = i0 + g + 8 * hh;
    if (i >= ROWS) continue;
    float* P = part + (((long)z * T + i / 3) * NH + kh * 3 + i % 3) * PART;
    if (t == 0) P[0] = m[hh], P[1] = ll;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      P[2 + 8 * n + 2 * t] = o[n][2 * hh];
      P[2 + 8 * n + 2 * t + 1] = o[n][2 * hh + 1];
    }
  }
}

extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_q1(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                              int next, int per, float* part) {
  far_attn_body<0, 1, FT_NV, NST_NV>(X, qc, qs, T, ext0, next, per, part);
}
extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_q2(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                              int next, int per, float* part) {
  far_attn_body<0, 2, FT_NV, NST_NV>(X, qc, qs, T, ext0, next, per, part);
}
// FP8 extents beyond the bias window (no causal mask): qc = MXFP8 codes [T][24][128], qs = ue8m0 [T][24][4]
extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_f8(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                              int next, int per, float* part) {
  far_attn_body<1, 1, 64, 4>(X, qc, qs, T, ext0, next, per, part);
}
// FP8-K / NVFP4-V extents (DT_FP8K_NV4V, the 1M far format): QK as far_attn_f8 (MXFP8 Q, FP8 K), PV as far_attn_q2
// (V decoded NVFP4 -> e4m3). Task long-prefill-speed.
extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_f8k(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                               int next, int per, float* part) {
  far_attn_body<5, 1, 64, 4>(X, qc, qs, T, ext0, next, per, part);
}
// FP8 extents, exact QK: qc = Q bf16 [T][24][128] (qs unused); QK on f16 MMAs (K e4m3 -> f16), PV as far_attn_f8.
// Task prefill-arithmetic-attribution: Q as one MXFP8 term was the largest operand error of far_attn_f8.
extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_f8h(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                               int next, int per, float* part) {
  far_attn_body<2, 1, 64, 4>(X, qc, qs, T, ext0, next, per, part);
}
// FP8 extents, exact QK and f16 P: as far_attn_f8h, PV on f16 MMAs with P f16 (no block scale; lazy threshold 8)
// and V e4m3 -> f16. Task prefill-arithmetic-attribution.
extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_f8hh(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                                int next, int per, float* part) {
  far_attn_body<3, 1, 64, 4>(X, qc, qs, T, ext0, next, per, part);
}
// FP8 extents, f16 QK with f16 accumulation per 64 dims (summed in fp32), PV as far_attn_f8: the exact-Q
// product at the fp8 MMA rate. Task prefill-arithmetic-attribution.
extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_f8hq(Ext X, const uint8_t* qc, const uint8_t* qs, int T, int ext0,
                                                                int next, int per, float* part) {
  far_attn_body<4, 1, 64, 4>(X, qc, qs, T, ext0, next, per, part);
}
// The two-term MXFP8 variant (far_attn_f8q2, far_attn_body<1, 2, 64, 4>) was removed on 2026-11-26: over the
// whole fp8 context it dropped the card off the PCIe bus (Xid 79) in 4 of 6 runs and bought no quality
// (results/2026-11-26-xid79-bisect). Never reinstate it on this machine; history: tag xid79-v5-source.

// ================================================================================================
// Q -> MXFP8: e4m3 codes [T][24][128], ue8m0 scale per 32 dims [T][24][4]; scale = 2^ceil(log2(amax / 448)).
// grid ceil(T * 24 * 4 / 256), block 256: one thread per 32-dim block.
// ================================================================================================
extern "C" __global__ void far_q_mx8(const uint16_t* __restrict__ q, int T, int nterm, uint8_t* __restrict__ codes,
                                     uint8_t* __restrict__ scales) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long nb = (long)T * NH * 4;
  if (idx >= nb) return;
  float v[32];
  const uint16_t* src = q + idx * 32;
#pragma unroll
  for (int j = 0; j < 32; ++j) v[j] = bf2f(src[j]);
  for (int term = 0; term < nterm; ++term) {
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(v[j]));
    int e = am > 0.f ? (int)ceilf(log2f(am / 448.0f)) : -127;
    e = max(-127, min(127, e));
    const float inv = exp2f((float)-e), sc = exp2f((float)e);
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t lo = cvt_f32x2_e4m3x2(v[4 * j] * inv, v[4 * j + 1] * inv);
      const uint32_t hi = cvt_f32x2_e4m3x2(v[4 * j + 2] * inv, v[4 * j + 3] * inv);
      w[j] = lo | (hi << 16);
#pragma unroll
      for (int u = 0; u < 4; ++u) {  // residual for the next term
        const uint8_t b = (uint8_t)((w[j] >> (8 * u)) & 0xff);
        __nv_fp8_e4m3 x; x.__x = b;
        v[4 * j + u] -= float(x) * sc;
      }
    }
    uint4* dst = reinterpret_cast<uint4*>(codes + (term * nb + idx) * 32);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    scales[term * nb + idx] = (uint8_t)(e + 127);
  }
}

// ================================================================================================
// merge nsplit partial states -> one partial state [T][24][130] (fp32; m in log2 units).
// grid (T, 24), block 128 (thread = dim).
// ================================================================================================
extern "C" __global__ void far_merge(const float* __restrict__ part, int nsplit, int T, float* __restrict__ out) {
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  float M = -INFINITY;
  for (int z = 0; z < nsplit; ++z) M = fmaxf(M, part[(((long)z * T + r) * NH + h) * PART]);
  float L = 0.f, O = 0.f;
  if (M != -INFINITY) {
    for (int z = 0; z < nsplit; ++z) {
      const float* P = part + (((long)z * T + r) * NH + h) * PART;
      const float f = ex2(P[0] - M);
      L = fmaf(P[1], f, L);
      O = fmaf(P[2 + d], f, O);
    }
  }
  float* Q = out + ((long)r * NH + h) * PART;
  Q[2 + d] = O;
  if (d == 0) Q[0] = M, Q[1] = L;
}
