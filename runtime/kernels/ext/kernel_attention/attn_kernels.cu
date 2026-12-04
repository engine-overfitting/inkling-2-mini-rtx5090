// Global-attention decode kernels over KV extents (task kernel-global-attention).
// nvcc -cubin -arch=sm_120a; launched from attn.c through the CUDA driver API.
//
// KV layout (serving-engine/docs/kv.md, plane-major extents, position-major rows):
//   address(s, kv, p) = ext[p / E] + (2 s + kv) * plane_bytes + (p % E) * row_bytes,  plane_bytes = E * row_bytes
//   fp8   row (1024 B): [8 heads][128] e4m3, unit scale
//   nvfp4 row ( 576 B): [8 heads][64 B] e2m1 codes, element 2j in the low nibble (natural order),
//                       then [8 heads][8] e4m3 block scales (block = 16 consecutive dims)
//   The nvfp4 codes and scales are bit-identical to inkling/kvquant.py (quality-study spec).
//
// Canonical reduction order (architecture.md 6.1b), a function of absolute positions only:
//   chunk c = positions [c*CHUNK, (c+1)*CHUNK); inside a chunk, warp w owns [w*CHUNK/4, (w+1)*CHUNK/4)
//   and walks it in 16-key steps with an online softmax; the 4 warp partials are merged in warp
//   order; chunk partials are merged in increasing c by attn_combine. Rows, batch size, extent size
//   E (any multiple of 16) and the number of CTAs do not enter the arithmetic.
//
// Arithmetic: f16 tensor-core mma (m16n8k16, fp32 accumulate). K/V decode to f16 exactly
// (e4m3 and e2m1 x e4m3 are exact in f16); q goes bf16 -> f16 (exact for |q| >= 2^-14);
// probabilities are rounded to f16 for P.V and the same rounded values are summed into l.
#include <cuda_fp16.h>
#include <stdint.h>

#define NKV 8
#define NH 24
#define HD 128
#define REL 1024
#define ROWB_FP8 1024
#define ROWB_NV 576
#define DT_FP8 0
#define DT_NV4 2
#define DT_BF16 1
#define DT_FP8K_NV4V 3
#define DT_FP8K_S0 4
#define ROWB_BF16 2048
// BF16 storage is preserved, but attention operands intentionally round to F16.
// Only scanC, tiled-prefill and kv_append support DT_BF16 in this experiment.
__device__ __forceinline__ long storage_row_bytes(int dt) {
  return dt == DT_FP8 ? ROWB_FP8 : (dt == DT_BF16 ? ROWB_BF16 : ROWB_NV);
}

__device__ __forceinline__ uint32_t cvt_e4m3x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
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
__device__ __forceinline__ uint32_t e4m3_to_f16x2_bcast(uint32_t byte) {  // (s, s)
  uint32_t h = cvt_e4m3x2((uint16_t)byte);  // low half = s
  return __byte_perm(h, h, 0x1010);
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
__device__ __forceinline__ uint16_t f2bf(float f) {  // RNE
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t bf16_pair_to_f16(uint32_t x) {
  return pack_f16x2(bf2f((uint16_t)x), bf2f((uint16_t)(x >> 16)));
}
__device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Ext {
  const unsigned long long* base;  // [n_extents] device addresses
  const unsigned char* dtype;      // [n_extents]
  int E;                           // rows per extent (multiple of 16)
  int stream;                      // global stream (visit) index inside an extent
  int S;                           // streams per extent
};
__device__ __forceinline__ const uint8_t* row_ptr(const Ext& x, int p, int kv, int* dt) {
  const int e = p / x.E;
  const int r = p % x.E;
  const int d = x.dtype[e];
  const uint8_t* b = reinterpret_cast<const uint8_t*>(x.base[e]);
  if (d == DT_FP8K_NV4V) {
    const long s_off = (long)x.stream * x.E * (ROWB_FP8 + ROWB_NV);
    if (kv == 0) {
      *dt = DT_FP8;
      return b + s_off + (long)r * ROWB_FP8;
    } else {
      *dt = DT_NV4;
      return b + s_off + (long)x.E * ROWB_FP8 + (long)r * ROWB_NV;
    }
  }
  if (d == DT_FP8K_S0) {
    if (x.stream == 0) {
      if (kv == 0) {
        *dt = DT_FP8;
        return b + (long)r * ROWB_FP8;
      } else {
        *dt = DT_NV4;
        return b + (long)x.E * ROWB_FP8 + (long)r * ROWB_NV;
      }
    } else {
      *dt = DT_NV4;
      const long s_off = (long)x.E * (ROWB_FP8 + ROWB_NV) + (long)((x.stream - 1) * 2 + kv) * x.E * ROWB_NV;
      return b + s_off + (long)r * ROWB_NV;
    }
  }
  const long rowb = storage_row_bytes(d);
  *dt = d;
  return b + (long)(2 * x.stream + kv) * x.E * rowb + (long)r * rowb;
}

// ============================================================================================
// write side: quantize T new rows of K and V (bf16 [T][8][128]) into the extents
//   grid (T, 2 = K/V), block 64: thread = (head, 16-element block)
// ============================================================================================
extern "C" __global__ void kv_append(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, int p0,
                                     const unsigned long long* ext_base, const unsigned char* ext_dtype, int E,
                                     int stream) {
  const int t = blockIdx.x, kv = blockIdx.y, h = threadIdx.x >> 3, b = threadIdx.x & 7;
  const uint16_t* src = (kv ? v : k) + ((long)t * NKV + h) * HD + 16 * b;
  float x[16];
  const uint4 u0 = reinterpret_cast<const uint4*>(src)[0], u1 = reinterpret_cast<const uint4*>(src)[1];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) x[2 * i] = __uint_as_float(w[i] << 16), x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  const int p = p0 + t, e = p / E;
  const int dt = ext_dtype[e];
  const long rowb = storage_row_bytes(dt);
  uint8_t* row = reinterpret_cast<uint8_t*>(ext_base[e]) + (long)(2 * stream + kv) * E * rowb + (long)(p % E) * rowb;
  if (dt == DT_BF16) {
    uint4* dst = reinterpret_cast<uint4*>(row + (h * HD + 16 * b) * 2);
    dst[0] = u0; dst[1] = u1;  // storage copy, no floating conversion
    return;
  }
  if (dt == DT_FP8) {
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint16_t lo, hi;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x[4 * i + 1]), "f"(x[4 * i]));
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x[4 * i + 3]), "f"(x[4 * i + 2]));
      o[i] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    *reinterpret_cast<uint4*>(row + h * HD + 16 * b) = make_uint4(o[0], o[1], o[2], o[3]);
  } else {
    // kvquant.py: scale = e4m3_rne(rn(amax / 6)); y = rn(x / scale); code = e2m1 RNE, saturating; zero is +0
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[i]));
    uint16_t s2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(s2) : "f"(0.f), "f"(__fdiv_rn(amax, 6.f)));
    const uint8_t s8 = (uint8_t)(s2 & 0xff);
    const float sf = __half2float(__ushort_as_half((uint16_t)(cvt_e4m3x2(s8) & 0xffff)));
    uint32_t codes[2] = {0, 0};
    if (sf != 0.f) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float y0 = __fdiv_rn(x[2 * i], sf), y1 = __fdiv_rn(x[2 * i + 1], sf);
        uint16_t c;
        asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n cvt.u16.u8 %0, q;\n}" : "=h"(c) : "f"(y1), "f"(y0));
        uint32_t lo = c & 0xf, hi = (c >> 4) & 0xf;
        if ((lo & 7) == 0) lo = 0;  // never store -0
        if ((hi & 7) == 0) hi = 0;
        codes[i >> 2] |= (lo | (hi << 4)) << (8 * (i & 3));
      }
    }
    *reinterpret_cast<uint2*>(row + h * 64 + 8 * b) = make_uint2(codes[0], codes[1]);
    row[512 + h * 8 + b] = s8;
  }
}

// ============================================================================================
// relative-position bias table: bias[r][h][d] = bf16( sum_x rq[r][h][x] * relproj[x][d] ), d < 1024
//   grid (NQ, 24), block 256. fp32 FMA chain in x order (the reference sums in fp64, then rounds).
// ============================================================================================
extern "C" __global__ void rel_bias(const uint16_t* __restrict__ rq, const uint16_t* __restrict__ relproj,
                                    uint16_t* __restrict__ bias) {
  const int r = blockIdx.x, h = blockIdx.y;
  float q[16];
#pragma unroll
  for (int x = 0; x < 16; ++x) q[x] = bf2f(rq[(r * NH + h) * 16 + x]);
  for (int d = threadIdx.x; d < REL; d += blockDim.x) {
    float s = 0.f;
#pragma unroll
    for (int x = 0; x < 16; ++x) s = fmaf(q[x], bf2f(relproj[x * REL + d]), s);
    bias[((long)r * NH + h) * REL + d] = f2bf(s);
  }
}

// ============================================================================================
// scan: one CTA = one chunk of CHUNK key positions x one KV head (grid x = head, y = chunk); 4 warps.
//   q [NQ][24][128] bf16 (rows at positions p0 .. p0+NQ-1), bias [NQ][24][1024] bf16
//   part [nchunks][8][3*NQ][2 + 128] fp32: (m in log2 units, l, o[128])
// ============================================================================================
#define INV_SQRT_HD 0.08838834764831845f
#define LOG2E 1.4426950408889634f

template <int NQ>
struct ScanSmem {
  static constexpr int MT = (3 * NQ + 15) / 16;
  uint32_t qa[MT][8][4][32];              // q A-fragments
  float buf[MT * 16][2 + HD];             // running CTA partial (merged in warp order)
};

template <int NQ, int CHUNK>
__device__ __forceinline__ void scan_body(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias,
                                          int p0, float* __restrict__ part) {
  constexpr int MT = (3 * NQ + 15) / 16;
  constexpr int ROWS = 3 * NQ;
  constexpr int WKEYS = CHUNK / 4;
  extern __shared__ __align__(16) unsigned char smraw[];
  ScanSmem<NQ>& sm = *reinterpret_cast<ScanSmem<NQ>*>(smraw);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.x, chunk = blockIdx.y;  // the 8 heads of a chunk are neighbouring CTAs (DRAM locality)
  const int kmax = p0 + NQ - 1;

  // q fragments: logical k (step j, slot 2t,2t+1 / 2t+8,2t+9) <-> dim 16 j + 4 t + {0,1} / {2,3}
  for (int idx = threadIdx.x; idx < MT * 8 * 4 * 32; idx += blockDim.x) {
    const int ln = idx & 31, reg = (idx >> 5) & 3, j = (idx >> 7) & 7, mt = idx >> 10;
    const int gg = ln >> 2, tt = ln & 3;
    const int i = mt * 16 + gg + ((reg & 1) ? 8 : 0);
    const int d = 16 * j + 4 * tt + ((reg & 2) ? 2 : 0);
    uint32_t val = 0;
    if (i < ROWS) {
      const int r = i / 3, h = kh * 3 + i % 3;
      const uint16_t* qp = q + ((long)r * NH + h) * HD + d;
      val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
    }
    sm.qa[mt][j][reg][ln] = val;
  }
  for (int idx = threadIdx.x; idx < MT * 16 * (2 + HD); idx += blockDim.x) {
    const int rr = idx / (2 + HD), cc = idx % (2 + HD);
    sm.buf[rr][cc] = cc == 0 ? -INFINITY : 0.f;
  }
  __syncthreads();

  float m[MT][2], l[MT][2], o[MT][16][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    m[mt][0] = m[mt][1] = -INFINITY;
    l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n) o[mt][n][0] = o[mt][n][1] = o[mt][n][2] = o[mt][n][3] = 0.f;
  }
  // row bookkeeping for this lane's two rows per m-tile
  int rpos[MT][2], rhead[MT][2], rrow[MT][2];
  bool rvalid[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int i = mt * 16 + g + 8 * hh;
      rvalid[mt][hh] = i < ROWS;
      rrow[mt][hh] = rvalid[mt][hh] ? i / 3 : 0;
      rhead[mt][hh] = kh * 3 + (rvalid[mt][hh] ? i % 3 : 0);
      rpos[mt][hh] = p0 + rrow[mt][hh];
    }

  const int kbeg = chunk * CHUNK + warp * WKEYS;
  for (int k0 = kbeg; k0 < kbeg + WKEYS && k0 <= kmax; k0 += 16) {
    int dt;
    const uint8_t* kr0 = row_ptr(X, k0, 0, &dt);
    const uint8_t* vr0 = row_ptr(X, k0, 1, &dt);
    const long rowb = storage_row_bytes(dt);
    // ---------------- S = q K^T for 16 keys (2 n-tiles of 8) ----------------
    float s[MT][2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const uint8_t* kr = kr0 + (long)(8 * nt + g) * rowb;
      uint32_t bk[8][2];
      if (dt == DT_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w4 = *reinterpret_cast<const uint32_t*>(kr + kh * HD + 16 * j + 4 * t);
          bk[j][0] = cvt_e4m3x2((uint16_t)(w4 & 0xffff));
          bk[j][1] = cvt_e4m3x2((uint16_t)(w4 >> 16));
        }
      } else {
        const uint2 sc = *reinterpret_cast<const uint2*>(kr + 512 + kh * 8);
        const uint32_t scw[2] = {sc.x, sc.y};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w2 = *reinterpret_cast<const uint16_t*>(kr + kh * 64 + 8 * j + 2 * t);
          const uint32_t s2 = e4m3_to_f16x2_bcast((scw[j >> 2] >> (8 * (j & 3))) & 0xff);
          bk[j][0] = hmul2(cvt_e2m1x2(w2 & 0xff), s2);
          bk[j][1] = hmul2(cvt_e2m1x2(w2 >> 8), s2);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t a[4] = {sm.qa[mt][j][0][lane], sm.qa[mt][j][1][lane], sm.qa[mt][j][2][lane], sm.qa[mt][j][3][lane]};
          mma16816(acc, a, bk[j][0], bk[j][1]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) s[mt][nt][e] = acc[e];
      }
    }
    // ---------------- scale, bias, mask, online softmax ----------------
    uint32_t pa[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float v4[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int key = k0 + 8 * nt + 2 * t + c;
            const int dist = rpos[mt][hh] - key;
            float b = 0.f;
            if (dist >= 0 && dist < REL) b = bf2f(bias[((long)rrow[mt][hh] * NH + rhead[mt][hh]) * REL + dist]);
            const float sc = fmaf(s[mt][nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
            v4[2 * nt + c] = (rvalid[mt][hh] && dist >= 0) ? sc : -INFINITY;
          }
        float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        const float mnew = fmaxf(m[mt][hh], mx);
        float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
        if (mnew != -INFINITY) {
          alpha = ex2(m[mt][hh] - mnew);  // m = -inf -> 0
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
        }
        // round p to f16 once; the same values feed l and P.V
        const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
        const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
        float rs = (f01.x + f01.y) + (f23.x + f23.y);
        rs += __shfl_xor_sync(0xffffffff, rs, 1);
        rs += __shfl_xor_sync(0xffffffff, rs, 2);
        l[mt][hh] = fmaf(l[mt][hh], alpha, rs);
        m[mt][hh] = mnew;
#pragma unroll
        for (int n = 0; n < 16; ++n) o[mt][n][2 * hh] *= alpha, o[mt][n][2 * hh + 1] *= alpha;
        // A operand of P.V: a0a1 = (row g, keys 2t,2t+1) = nt0, a4a5 = (row g, keys 8+2t, 9+2t) = nt1
        pa[mt][hh] = p01;       // rows g (hh=0) / g+8 (hh=1), keys 2t, 2t+1
        pa[mt][2 + hh] = p23;   // keys 8+2t, 9+2t
      }
    }
    // ---------------- O += P V ----------------
    uint32_t vk[4][8];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int kk = (a < 2 ? 2 * t + a : 8 + 2 * t + (a - 2));
      const bool live = k0 + kk <= kmax;
      const uint8_t* vr = vr0 + (long)kk * rowb;
      if (dt == DT_FP8) {
        const uint4 u = live ? *reinterpret_cast<const uint4*>(vr + kh * HD + 16 * g) : make_uint4(0, 0, 0, 0);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vk[a][2 * i] = cvt_e4m3x2((uint16_t)(w[i] & 0xffff));
          vk[a][2 * i + 1] = cvt_e4m3x2((uint16_t)(w[i] >> 16));
        }
      } else {
        const uint2 u = live ? *reinterpret_cast<const uint2*>(vr + kh * 64 + 8 * g) : make_uint2(0, 0);
        const uint32_t s2 = e4m3_to_f16x2_bcast(live ? vr[512 + kh * 8 + g] : 0);
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) vk[a][i] = hmul2(cvt_e2m1x2((w[i >> 2] >> (8 * (i & 3))) & 0xff), s2);
      }
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {  // output column g of n-tile n <-> dim 16 g + n
      const int i = n >> 1;
      const uint32_t sel = (n & 1) ? 0x7632 : 0x5410;
      const uint32_t b0 = __byte_perm(vk[0][i], vk[1][i], sel);  // (key 2t, key 2t+1) at dim 16g+n
      const uint32_t b1 = __byte_perm(vk[2][i], vk[3][i], sel);  // (key 2t+8, key 2t+9)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t a[4] = {pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3]};
        mma16816(o[mt][n], a, b0, b1);
      }
    }
  }

  // ---------------- merge the 4 warp partials in warp order ----------------
  for (int w = 0; w < 4; ++w) {
    if (warp == w) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int rr = mt * 16 + g + 8 * hh;
          float* B = sm.buf[rr];
          const float ma = B[0], mb = m[mt][hh];
          const float mm = fmaxf(ma, mb);
          float fa = 1.f, fb = 0.f;
          if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
          __syncwarp();
          if (t == 0) {
            B[0] = mm;
            B[1] = fmaf(B[1], fa, l[mt][hh] * fb);
          }
#pragma unroll
          for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int d = 16 * (2 * t + c) + n;
              B[2 + d] = fmaf(B[2 + d], fa, o[mt][n][2 * hh + c] * fb);
            }
        }
    }
    __syncthreads();
  }
  // ---------------- write the chunk partial ----------------
  float* dst = part + ((long)chunk * NKV + kh) * ROWS * (2 + HD);
  for (int idx = threadIdx.x; idx < ROWS * (2 + HD); idx += blockDim.x) dst[idx] = sm.buf[idx / (2 + HD)][idx % (2 + HD)];
}

#define SCAN(NQ, CH)                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) attn_scan_q##NQ##_c##CH(                                 \
      Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, float* __restrict__ part) { \
    scan_body<NQ, CH>(X, q, bias, p0, part);                                                                  \
  }
SCAN(1, 256)
SCAN(1, 512)
SCAN(1, 1024)
SCAN(1, 2048)
SCAN(8, 256)
SCAN(8, 512)
SCAN(8, 1024)
SCAN(8, 2048)

// ============================================================================================
// scan, variant B ("transposed"): fewer tensor-core instructions per key.
//   S^T = K q^T      A = K tile (16 keys x 16 dims), B = q (16 dims x 8 query columns)
//   O^T += V^T P^T   A = V^T (16 dims x 16 keys),   B = P^T, obtained from the S^T fragment with
//                    movmatrix.trans (no shared memory)
//   Query column c = r*3 + (h - 3 kh); NT = ceil(3 NQ / 8) column tiles. Per 16 keys and KV head:
//   8 NT (QK) + 8 NT (PV) mma, against 16 MT + 16 MT for variant A.
//   Same canonical order as variant A (16-key steps, 4 fixed sub-ranges per chunk, warp-ordered merge).
// ============================================================================================
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t r;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
template <int NQ>
struct ScanSmemB {
  static constexpr int NT = (3 * NQ + 7) / 8;
  uint32_t qb[NT][8][2][32];        // q B-fragments
  float buf[NT * 8][2 + HD];        // running CTA partial per query column
};

template <int NQ, int CHUNK>
__device__ __forceinline__ void scanB_body(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias,
                                           int p0, float* __restrict__ part) {
  constexpr int NT = (3 * NQ + 7) / 8;
  constexpr int COLS = 3 * NQ;
  constexpr int WKEYS = CHUNK / 4;
  extern __shared__ __align__(16) unsigned char smraw[];
  ScanSmemB<NQ>& sm = *reinterpret_cast<ScanSmemB<NQ>*>(smraw);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.x, chunk = blockIdx.y;  // the 8 heads of a chunk are neighbouring CTAs (DRAM locality)
  const int kmax = p0 + NQ - 1;

  // q B-fragments: b0 = (dims 16j+4t+{0,1}, col g), b1 = (dims 16j+4t+{2,3}, col g)
  for (int idx = threadIdx.x; idx < NT * 8 * 2 * 32; idx += blockDim.x) {
    const int ln = idx & 31, reg = (idx >> 5) & 1, j = (idx >> 6) & 7, nt = idx >> 9;
    const int col = nt * 8 + (ln >> 2), d = 16 * j + 4 * (ln & 3) + 2 * reg;
    uint32_t val = 0;
    if (col < COLS) {
      const uint16_t* qp = q + ((long)(col / 3) * NH + kh * 3 + col % 3) * HD + d;
      val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
    }
    sm.qb[nt][j][reg][ln] = val;
  }
  for (int idx = threadIdx.x; idx < NT * 8 * (2 + HD); idx += blockDim.x) {
    const int rr = idx / (2 + HD), cc = idx % (2 + HD);
    sm.buf[rr][cc] = cc == 0 ? -INFINITY : 0.f;
  }
  __syncthreads();

  // this lane's query columns: 2t, 2t+1 of each column tile
  float m[NT][2], l[NT][2], o[8][NT][4];
  int cpos[NT][2], crow[NT][2], chead[NT][2];
  bool cvalid[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = nt * 8 + 2 * t + c;
      cvalid[nt][c] = col < COLS;
      crow[nt][c] = cvalid[nt][c] ? col / 3 : 0;
      chead[nt][c] = kh * 3 + (cvalid[nt][c] ? col % 3 : 0);
      cpos[nt][c] = p0 + crow[nt][c];
      m[nt][c] = -INFINITY;
      l[nt][c] = 0.f;
    }
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) o[mt][nt][0] = o[mt][nt][1] = o[mt][nt][2] = o[mt][nt][3] = 0.f;
  }

  const int kbeg = chunk * CHUNK + warp * WKEYS;
  for (int k0 = kbeg; k0 < kbeg + WKEYS && k0 <= kmax; k0 += 16) {
    int dt_k, dt_v;
    const uint8_t* kr0 = row_ptr(X, k0, 0, &dt_k);
    const uint8_t* vr0 = row_ptr(X, k0, 1, &dt_v);
    const long rowb_k = storage_row_bytes(dt_k), rowb_v = storage_row_bytes(dt_v);
    // ---- K tile as A: rows keys g (regs 0,2) and g+8 (regs 1,3) ----
    uint32_t ka[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint8_t* kr = kr0 + (long)(g + 8 * hh) * rowb_k;
      if (dt_k == DT_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w4 = *reinterpret_cast<const uint32_t*>(kr + kh * HD + 16 * j + 4 * t);
          ka[j][hh] = cvt_e4m3x2((uint16_t)(w4 & 0xffff));
          ka[j][2 + hh] = cvt_e4m3x2((uint16_t)(w4 >> 16));
        }
      } else {
        const uint2 sc = *reinterpret_cast<const uint2*>(kr + 512 + kh * 8);
        const uint32_t scw[2] = {sc.x, sc.y};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w2 = *reinterpret_cast<const uint16_t*>(kr + kh * 64 + 8 * j + 2 * t);
          const uint32_t s2 = e4m3_to_f16x2_bcast((scw[j >> 2] >> (8 * (j & 3))) & 0xff);
          ka[j][hh] = hmul2(cvt_e2m1x2(w2 & 0xff), s2);
          ka[j][2 + hh] = hmul2(cvt_e2m1x2(w2 >> 8), s2);
        }
      }
    }
    // ---- V rows for this lane: keys 2t, 2t+1, 2t+8, 2t+9; dims 16g .. 16g+15 ----
    uint32_t vk[4][8];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int kk = (a < 2 ? 2 * t + a : 8 + 2 * t + (a - 2));
      const bool live = k0 + kk <= kmax;
      const uint8_t* vr = vr0 + (long)kk * rowb_v;
      if (dt_v == DT_FP8) {
        const uint4 u = live ? *reinterpret_cast<const uint4*>(vr + kh * HD + 16 * g) : make_uint4(0, 0, 0, 0);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vk[a][2 * i] = cvt_e4m3x2((uint16_t)(w[i] & 0xffff));
          vk[a][2 * i + 1] = cvt_e4m3x2((uint16_t)(w[i] >> 16));
        }
      } else {
        const uint2 u = live ? *reinterpret_cast<const uint2*>(vr + kh * 64 + 8 * g) : make_uint2(0, 0);
        const uint32_t s2 = e4m3_to_f16x2_bcast(live ? vr[512 + kh * 8 + g] : 0);
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) vk[a][i] = hmul2(cvt_e2m1x2((w[i >> 2] >> (8 * (i & 3))) & 0xff), s2);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};  // (key g, cols 2t,2t+1), (key g+8, cols 2t,2t+1)
#pragma unroll
      for (int j = 0; j < 8; ++j) mma16816(acc, ka[j], sm.qb[nt][j][0][lane], sm.qb[nt][j][1][lane]);
      uint32_t pb[2];  // P^T B-fragment after the transpose
      uint32_t px[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float v2[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int key = k0 + g + 8 * hh;
          const int dist = cpos[nt][c] - key;
          float b = 0.f;
          if (dist >= 0 && dist < REL) b = bf2f(bias[((long)crow[nt][c] * NH + chead[nt][c]) * REL + dist]);
          const float sc = fmaf(acc[2 * hh + c], INV_SQRT_HD, b) * LOG2E;
          v2[hh] = (cvalid[nt][c] && dist >= 0) ? sc : -INFINITY;
        }
        float mx = fmaxf(v2[0], v2[1]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
        const float mnew = fmaxf(m[nt][c], mx);
        float alpha = 1.f;
        if (mnew != -INFINITY) {
          alpha = ex2(m[nt][c] - mnew);
          v2[0] = ex2(v2[0] - mnew), v2[1] = ex2(v2[1] - mnew);
        } else {
          v2[0] = v2[1] = 0.f;
        }
        // round to f16 once; the rounded values feed l and P.V
        const float r0 = __half2float(__float2half_rn(v2[0])), r1 = __half2float(__float2half_rn(v2[1]));
        px[c] = (uint32_t)__half_as_ushort(__float2half_rn(v2[0])) | ((uint32_t)__half_as_ushort(__float2half_rn(v2[1])) << 16);
        float rs = r0 + r1;
        rs += __shfl_xor_sync(0xffffffff, rs, 4);
        rs += __shfl_xor_sync(0xffffffff, rs, 8);
        rs += __shfl_xor_sync(0xffffffff, rs, 16);
        l[nt][c] = fmaf(l[nt][c], alpha, rs);
        m[nt][c] = mnew;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) o[mt][nt][c] *= alpha, o[mt][nt][2 + c] *= alpha;
      }
      // px[c] = (p(key g, col 2t+c), p(key g+8, col 2t+c)); build the 8x8 fragments (row = key, col pair)
      const uint32_t m0 = __byte_perm(px[0], px[1], 0x5410);  // key g:   cols 2t, 2t+1
      const uint32_t m1 = __byte_perm(px[0], px[1], 0x7632);  // key g+8: cols 2t, 2t+1
      pb[0] = movtrans(m0);  // (keys 2t, 2t+1; col g)
      pb[1] = movtrans(m1);  // (keys 2t+8, 2t+9; col g)
#pragma unroll
      for (int mt = 0; mt < 8; ++mt) {  // dims: row g <-> 16g+2mt, row g+8 <-> 16g+2mt+1
        const uint32_t a[4] = {__byte_perm(vk[0][mt], vk[1][mt], 0x5410), __byte_perm(vk[0][mt], vk[1][mt], 0x7632),
                               __byte_perm(vk[2][mt], vk[3][mt], 0x5410), __byte_perm(vk[2][mt], vk[3][mt], 0x7632)};
        mma16816(o[mt][nt], a, pb[0], pb[1]);
      }
    }
  }

  // ---- merge the 4 warp partials in warp order (per query column) ----
  for (int w = 0; w < 4; ++w) {
    if (warp == w) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float* B = sm.buf[nt * 8 + 2 * t + c];
          const float ma = B[0], mb = m[nt][c];
          const float mm = fmaxf(ma, mb);
          float fa = 1.f, fb = 0.f;
          if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
          __syncwarp();
          if (g == 0) {
            B[0] = mm;
            B[1] = fmaf(B[1], fa, l[nt][c] * fb);
          }
#pragma unroll
          for (int mt = 0; mt < 8; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int d = 16 * g + 2 * mt + hh;
              B[2 + d] = fmaf(B[2 + d], fa, o[mt][nt][2 * hh + c] * fb);
            }
          __syncwarp();
        }
    }
    __syncthreads();
  }
  float* dst = part + ((long)chunk * NKV + kh) * COLS * (2 + HD);
  for (int idx = threadIdx.x; idx < COLS * (2 + HD); idx += blockDim.x) dst[idx] = sm.buf[idx / (2 + HD)][idx % (2 + HD)];
}

#define SCANB(NQ, CH)                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) attn_scanB_q##NQ##_c##CH(                                 \
      Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, float* __restrict__ part) { \
    scanB_body<NQ, CH>(X, q, bias, p0, part);                                                                  \
  }
SCANB(1, 256)
SCANB(1, 512)
SCANB(1, 1024)
SCANB(1, 2048)
SCANB(8, 256)
SCANB(8, 512)
SCANB(8, 1024)
SCANB(8, 2048)

// ============================================================================================
// scan, variant C = variant B with the next 16-key step's raw K/V bytes loaded (into registers)
// before the current step is computed (software pipelining). Same arithmetic, same bits as B.
// ============================================================================================
struct RawStep {
  int dt;
  int dt_v;
  uint32_t kw[2][16];   // fp8: 4 bytes per k-step; nvfp4: 2 bytes (low half)
  uint32_t ks[2][2];   // nvfp4 K block scales (8 bytes) for keys g, g+8
  uint4 vw[8];         // fp8: 16 bytes; nvfp4: 8 bytes in .x,.y
  uint32_t vs[4];      // nvfp4 V block scale
};
__device__ __forceinline__ void load_step(const Ext& X, int k0, int kmax, int kh, int g, int t, RawStep& R) {
  int dt_k, dt_v;
  const uint8_t* kr0 = row_ptr(X, k0, 0, &dt_k);
  const uint8_t* vr0 = row_ptr(X, k0, 1, &dt_v);
  R.dt = dt_k;
  R.dt_v = dt_v;
  const long rowb_k = storage_row_bytes(dt_k), rowb_v = storage_row_bytes(dt_v);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const uint8_t* kr = kr0 + (long)(g + 8 * hh) * rowb_k;
    if (dt_k == DT_FP8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) R.kw[hh][j] = *reinterpret_cast<const uint32_t*>(kr + kh * HD + 16 * j + 4 * t);
    } else if (dt_k == DT_BF16) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint2 w = *reinterpret_cast<const uint2*>(kr + (kh * HD + 16 * j + 4 * t) * 2);
        R.kw[hh][2 * j] = w.x; R.kw[hh][2 * j + 1] = w.y;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) R.kw[hh][j] = *reinterpret_cast<const uint16_t*>(kr + kh * 64 + 8 * j + 2 * t);
      const uint2 sc = *reinterpret_cast<const uint2*>(kr + 512 + kh * 8);
      R.ks[hh][0] = sc.x, R.ks[hh][1] = sc.y;
    }
  }
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int kk = (a < 2 ? 2 * t + a : 8 + 2 * t + (a - 2));
    const bool live = k0 + kk <= kmax;
    const uint8_t* vr = vr0 + (long)kk * rowb_v;
    if (dt_v == DT_FP8) {
      R.vw[a] = live ? *reinterpret_cast<const uint4*>(vr + kh * HD + 16 * g) : make_uint4(0, 0, 0, 0);
    } else if (dt_v == DT_BF16) {
      const uint4* p = reinterpret_cast<const uint4*>(vr + (kh * HD + 16 * g) * 2);
      R.vw[a] = live ? p[0] : make_uint4(0, 0, 0, 0);
      R.vw[a + 4] = live ? p[1] : make_uint4(0, 0, 0, 0);
    } else {
      const uint2 u = live ? *reinterpret_cast<const uint2*>(vr + kh * 64 + 8 * g) : make_uint2(0, 0);
      R.vw[a] = make_uint4(u.x, u.y, 0, 0);
      R.vs[a] = live ? vr[512 + kh * 8 + g] : 0;
    }
  }
}

template <int NQ, int CHUNK>
__device__ __forceinline__ void scanC_body(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias,
                                           int p0, float* __restrict__ part) {
  constexpr int NT = (3 * NQ + 7) / 8;
  constexpr int COLS = 3 * NQ;
  constexpr int WKEYS = CHUNK / 4;
  extern __shared__ __align__(16) unsigned char smraw[];
  ScanSmemB<NQ>& sm = *reinterpret_cast<ScanSmemB<NQ>*>(smraw);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.x, chunk = blockIdx.y;  // the 8 heads of a chunk are neighbouring CTAs (DRAM locality)
  const int kmax = p0 + NQ - 1;
  const int kbeg = chunk * CHUNK + warp * WKEYS, kend = min(kbeg + WKEYS, kmax + 1);
  RawStep cur;
  if (kbeg < kend) load_step(X, kbeg, kmax, kh, g, t, cur);  // first loads overlap the prologue

  for (int idx = threadIdx.x; idx < NT * 8 * 2 * 32; idx += blockDim.x) {
    const int ln = idx & 31, reg = (idx >> 5) & 1, j = (idx >> 6) & 7, nt = idx >> 9;
    const int col = nt * 8 + (ln >> 2), d = 16 * j + 4 * (ln & 3) + 2 * reg;
    uint32_t val = 0;
    if (col < COLS) {
      const uint16_t* qp = q + ((long)(col / 3) * NH + kh * 3 + col % 3) * HD + d;
      val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
    }
    sm.qb[nt][j][reg][ln] = val;
  }
  for (int idx = threadIdx.x; idx < NT * 8 * (2 + HD); idx += blockDim.x) {
    const int rr = idx / (2 + HD), cc = idx % (2 + HD);
    sm.buf[rr][cc] = cc == 0 ? -INFINITY : 0.f;
  }
  __syncthreads();

  float m[NT][2], l[NT][2], o[8][NT][4];
  int cpos[NT][2], crow[NT][2], chead[NT][2];
  bool cvalid[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = nt * 8 + 2 * t + c;
      cvalid[nt][c] = col < COLS;
      crow[nt][c] = cvalid[nt][c] ? col / 3 : 0;
      chead[nt][c] = kh * 3 + (cvalid[nt][c] ? col % 3 : 0);
      cpos[nt][c] = p0 + crow[nt][c];
      m[nt][c] = -INFINITY;
      l[nt][c] = 0.f;
    }
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) o[mt][nt][0] = o[mt][nt][1] = o[mt][nt][2] = o[mt][nt][3] = 0.f;
  }

  for (int k0 = kbeg; k0 < kend; k0 += 16) {
    RawStep nxt;
    if (k0 + 16 < kend) load_step(X, k0 + 16, kmax, kh, g, t, nxt);
    // ---- decode the current step ----
    uint32_t ka[8][4], vk[4][8];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (cur.dt == DT_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          ka[j][hh] = cvt_e4m3x2((uint16_t)(cur.kw[hh][j] & 0xffff));
          ka[j][2 + hh] = cvt_e4m3x2((uint16_t)(cur.kw[hh][j] >> 16));
        }
      } else if (cur.dt == DT_BF16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          ka[j][hh] = bf16_pair_to_f16(cur.kw[hh][2 * j]);
          ka[j][2 + hh] = bf16_pair_to_f16(cur.kw[hh][2 * j + 1]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t s2 = e4m3_to_f16x2_bcast((cur.ks[hh][j >> 2] >> (8 * (j & 3))) & 0xff);
          ka[j][hh] = hmul2(cvt_e2m1x2(cur.kw[hh][j] & 0xff), s2);
          ka[j][2 + hh] = hmul2(cvt_e2m1x2((cur.kw[hh][j] >> 8) & 0xff), s2);
        }
      }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      if (cur.dt_v == DT_FP8) {
        const uint32_t w[4] = {cur.vw[a].x, cur.vw[a].y, cur.vw[a].z, cur.vw[a].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vk[a][2 * i] = cvt_e4m3x2((uint16_t)(w[i] & 0xffff));
          vk[a][2 * i + 1] = cvt_e4m3x2((uint16_t)(w[i] >> 16));
        }
      } else if (cur.dt_v == DT_BF16) {
        const uint32_t w[8] = {cur.vw[a].x, cur.vw[a].y, cur.vw[a].z, cur.vw[a].w,
                              cur.vw[a + 4].x, cur.vw[a + 4].y, cur.vw[a + 4].z, cur.vw[a + 4].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) vk[a][i] = bf16_pair_to_f16(w[i]);
      } else {
        const uint32_t s2 = e4m3_to_f16x2_bcast(cur.vs[a]);
        const uint32_t w[2] = {cur.vw[a].x, cur.vw[a].y};
#pragma unroll
        for (int i = 0; i < 8; ++i) vk[a][i] = hmul2(cvt_e2m1x2((w[i >> 2] >> (8 * (i & 3))) & 0xff), s2);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 8; ++j) mma16816(acc, ka[j], sm.qb[nt][j][0][lane], sm.qb[nt][j][1][lane]);
      uint32_t px[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float v2[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int key = k0 + g + 8 * hh;
          const int dist = cpos[nt][c] - key;
          float b = 0.f;
          if (dist >= 0 && dist < REL) b = bf2f(bias[((long)crow[nt][c] * NH + chead[nt][c]) * REL + dist]);
          const float sc = fmaf(acc[2 * hh + c], INV_SQRT_HD, b) * LOG2E;
          v2[hh] = (cvalid[nt][c] && dist >= 0) ? sc : -INFINITY;
        }
        float mx = fmaxf(v2[0], v2[1]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
        const float mnew = fmaxf(m[nt][c], mx);
        float alpha = 1.f;
        if (mnew != -INFINITY) {
          alpha = ex2(m[nt][c] - mnew);
          v2[0] = ex2(v2[0] - mnew), v2[1] = ex2(v2[1] - mnew);
        } else {
          v2[0] = v2[1] = 0.f;
        }
        const __half h0 = __float2half_rn(v2[0]), h1 = __float2half_rn(v2[1]);
        px[c] = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
        float rs = __half2float(h0) + __half2float(h1);
        rs += __shfl_xor_sync(0xffffffff, rs, 4);
        rs += __shfl_xor_sync(0xffffffff, rs, 8);
        rs += __shfl_xor_sync(0xffffffff, rs, 16);
        l[nt][c] = fmaf(l[nt][c], alpha, rs);
        m[nt][c] = mnew;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) o[mt][nt][c] *= alpha, o[mt][nt][2 + c] *= alpha;
      }
      const uint32_t pb0 = movtrans(__byte_perm(px[0], px[1], 0x5410));
      const uint32_t pb1 = movtrans(__byte_perm(px[0], px[1], 0x7632));
#pragma unroll
      for (int mt = 0; mt < 8; ++mt) {
        const uint32_t a[4] = {__byte_perm(vk[0][mt], vk[1][mt], 0x5410), __byte_perm(vk[0][mt], vk[1][mt], 0x7632),
                               __byte_perm(vk[2][mt], vk[3][mt], 0x5410), __byte_perm(vk[2][mt], vk[3][mt], 0x7632)};
        mma16816(o[mt][nt], a, pb0, pb1);
      }
    }
    cur = nxt;
  }

  for (int w = 0; w < 4; ++w) {
    if (warp == w) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float* B = sm.buf[nt * 8 + 2 * t + c];
          const float ma = B[0], mb = m[nt][c];
          const float mm = fmaxf(ma, mb);
          float fa = 1.f, fb = 0.f;
          if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
          __syncwarp();
          if (g == 0) {
            B[0] = mm;
            B[1] = fmaf(B[1], fa, l[nt][c] * fb);
          }
#pragma unroll
          for (int mt = 0; mt < 8; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int d = 16 * g + 2 * mt + hh;
              B[2 + d] = fmaf(B[2 + d], fa, o[mt][nt][2 * hh + c] * fb);
            }
          __syncwarp();
        }
    }
    __syncthreads();
  }
  float* dst = part + ((long)chunk * NKV + kh) * COLS * (2 + HD);
  for (int idx = threadIdx.x; idx < COLS * (2 + HD); idx += blockDim.x) dst[idx] = sm.buf[idx / (2 + HD)][idx % (2 + HD)];
}

#define SCANC(NQ, CH)                                                                                         \
  extern "C" __global__ void __launch_bounds__(128) attn_scanC_q##NQ##_c##CH(                                 \
      Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, float* __restrict__ part) { \
    scanC_body<NQ, CH>(X, q, bias, p0, part);                                                                  \
  }
SCANC(1, 256)
SCANC(1, 512)
SCANC(1, 1024)
SCANC(1, 2048)
SCANC(8, 256)
SCANC(8, 512)
SCANC(8, 1024)
SCANC(8, 2048)

// ============================================================================================
// combine, two fixed levels (part of the canonical order): chunk partials are folded in increasing
// order inside absolute groups of GROUP = 32 chunks (attn_combine_group), then the group partials are
// folded in increasing order (attn_combine). Loads are batched so the fold is not a chain of
// dependent memory round trips.
//   part  [nchunks][8][3 nq][130]      gpart [ngroups][8][3 nq][130]
// ============================================================================================
#define GROUP 32
__device__ __forceinline__ void fold(float& m, float& l, float& o, float mb, float lb, float ob) {
  const float mm = fmaxf(m, mb);
  if (mm == -INFINITY) return;
  const float fa = ex2(m - mm), fb = ex2(mb - mm);
  l = fmaf(l, fa, lb * fb);
  o = fmaf(o, fa, ob * fb);
  m = mm;
}
// grid (ngroups, nq, 24), block 128
extern "C" __global__ void attn_combine_group(const float* __restrict__ part, int nq, int p0, int chunk_size,
                                              float* __restrict__ gpart) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int gi = blockIdx.x, r = blockIdx.y, h = blockIdx.z, d = threadIdx.x;
  const int kh = h / 3, i = r * 3 + h % 3, rows = 3 * nq;
  const int nc = (p0 + r) / chunk_size + 1;
  const int c0 = gi * GROUP, c1 = min(c0 + GROUP, nc);
  float vm[GROUP], vl[GROUP], vo[GROUP];
#pragma unroll
  for (int k = 0; k < GROUP; ++k) {
    vm[k] = -INFINITY, vl[k] = 0.f, vo[k] = 0.f;
    if (c0 + k < c1) {
      const float* P = part + (((long)(c0 + k) * NKV + kh) * rows + i) * (2 + HD);
      vm[k] = P[0], vl[k] = P[1], vo[k] = P[2 + d];
    }
  }
  float m = -INFINITY, l = 0.f, o = 0.f;
#pragma unroll
  for (int k = 0; k < GROUP; ++k) fold(m, l, o, vm[k], vl[k], vo[k]);
  float* G = gpart + (((long)gi * NKV + kh) * rows + i) * (2 + HD);
  if (d == 0) G[0] = m, G[1] = l;
  G[2 + d] = o;
}
// fold the groups, then core = o / l * sigmoid(gate) * sigmoid(lse - sink) -> bf16; grid (nq, 24), block 128
extern "C" __global__ void attn_combine(const float* __restrict__ gpart, int nq, int p0, int chunk_size,
                                        const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink,
                                        uint16_t* __restrict__ core, float* __restrict__ lse_out,
                                        float* __restrict__ o_out /* optional fp32 o [nq][24][128] */) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int kh = h / 3, i = r * 3 + h % 3, rows = 3 * nq;
  const int ng = ((p0 + r) / chunk_size + 1 + GROUP - 1) / GROUP;
  float m = -INFINITY, l = 0.f, o = 0.f;
  for (int g0 = 0; g0 < ng; g0 += 16) {
    float vm[16], vl[16], vo[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      vm[k] = -INFINITY, vl[k] = 0.f, vo[k] = 0.f;
      if (g0 + k < ng) {
        const float* P = gpart + (((long)(g0 + k) * NKV + kh) * rows + i) * (2 + HD);
        vm[k] = P[0], vl[k] = P[1], vo[k] = P[2 + d];
      }
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) fold(m, l, o, vm[k], vl[k], vo[k]);
  }
  const float lse = (m + __log2f(l)) * 0.6931471805599453f;
  const float g = __uint_as_float((uint32_t)gate[(long)r * NH * HD + h * HD + d] << 16);
  const float sk = __uint_as_float((uint32_t)sink[r * NH + h] << 16);
  const float sg = 1.f / (1.f + __expf(-g)), ss = 1.f / (1.f + __expf(-(lse - sk)));
  const float on = o / l;
  if (o_out) o_out[(long)r * NH * HD + h * HD + d] = on;
  core[(long)r * NH * HD + h * HD + d] = f2bf(on * sg * ss);
  if (d == 0) lse_out[r * NH + h] = lse;
}

// ============================================================================================
// bandwidth ceiling: read the same K and V bytes of positions [0, n) (one stream), no math
//   grid-stride over 16-position groups; one warp reads 16 rows x (8 heads) per iteration
// ============================================================================================
extern "C" __global__ void kv_stream_read(Ext X, int n, unsigned* __restrict__ sink_out) {
  const int lane = threadIdx.x & 31;
  const int warps = (gridDim.x * blockDim.x) >> 5, wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  uint32_t acc = 0;
  for (int k0 = wid * 16; k0 < n; k0 += warps * 16) {
    for (int kv = 0; kv < 2; ++kv) {
      int dt;
      const uint8_t* r0 = row_ptr(X, k0, kv, &dt);
      const int bytes = 16 * (storage_row_bytes(dt));  // 16 contiguous rows
      for (int off = lane * 16; off < bytes; off += 512) {
        const uint4 u = __ldcs(reinterpret_cast<const uint4*>(r0 + off));
        acc ^= u.x ^ u.y ^ u.z ^ u.w;
      }
    }
  }
  if (acc == 0x12345678u) sink_out[0] = acc;
}

// ============================================================================================
// PREFILL: T query rows at positions p0 .. p0+T-1 (keys 0 .. own position), same canonical tree
// and same per-element arithmetic as attn_scanC (see serving-engine/docs/canonical-order.md):
//   one warp = 16 rows i (i = r*3 + j, r = query row, head = 3 kh + j) of one KV head, walking the
//   keys in 16-key steps (q as the mma A operand, K and V as B operands), with the reduction levels
//   held per row:  sub-range (registers) -> chunk (shared) -> group (global scratch) -> total (global
//   scratch), merged at absolute boundaries 256 / 1024 / 32768 with the decode kernels' formulas.
//   grid (ceil(3T / 64), 8), block 128; scratch [8][3T][2][130] fp32.
// ============================================================================================
extern "C" __global__ void __launch_bounds__(128) attn_prefill_c1024(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  constexpr int SUB = 256, CH = 1024, GRP = 32 * 1024;
  __shared__ float cbuf[4][16][2 + HD];  // chunk level per warp
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.y;
  const int ROWS = 3 * T;
  const int i0 = (blockIdx.x * 4 + warp) * 16;
  if (i0 >= ROWS) return;  // whole warp idle (no block-wide sync below)
  float* S = scratch + ((long)kh * ROWS) * 2 * (2 + HD);  // [row][level 0 = group, 1 = total][130]

  // rows of this lane
  int rpos[2], rrow[2], rhead[2];
  bool rvalid[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int i = i0 + g + 8 * hh;
    rvalid[hh] = i < ROWS;
    rrow[hh] = rvalid[hh] ? i / 3 : 0;
    rhead[hh] = kh * 3 + (rvalid[hh] ? i % 3 : 0);
    rpos[hh] = p0 + rrow[hh];
  }
  const int ilast = min(i0 + 15, ROWS - 1);
  const int kmax = p0 + ilast / 3;  // last key any row of this warp sees

  // q A-fragments (same logical-k <-> dim mapping as the decode B operand)
  uint32_t qa[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int reg = 0; reg < 4; ++reg) {
      const int hh = reg & 1;
      const int d = 16 * j + 4 * t + ((reg & 2) ? 2 : 0);
      uint32_t val = 0;
      if (rvalid[hh]) {
        const uint16_t* qp = q + ((long)rrow[hh] * NH + rhead[hh]) * HD + d;
        val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
      }
      qa[j][reg] = val;
    }
  // empty chunk / group / total levels
  for (int e = lane; e < 16 * (2 + HD); e += 32) cbuf[warp][e / (2 + HD)][e % (2 + HD)] = (e % (2 + HD)) == 0 ? -INFINITY : 0.f;
  for (int e = lane; e < 16 * 2 * (2 + HD); e += 32) {
    const int rr = e / (2 * (2 + HD));
    if (i0 + rr < ROWS) S[(long)(i0 + rr) * 2 * (2 + HD) + e % (2 * (2 + HD))] = (e % (2 + HD)) == 0 ? -INFINITY : 0.f;
  }
  __syncwarp();

  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

  // running sub-range -> chunk level (the decode kernel's warp merge, same formula)
  auto flush_sub = [&]() {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float* B = cbuf[warp][g + 8 * hh];
      const float ma = B[0], mb = m[hh];
      const float mm = fmaxf(ma, mb);
      float fa = 1.f, fb = 0.f;
      if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
      __syncwarp();
      if (t == 0) {
        B[0] = mm;
        B[1] = fmaf(B[1], fa, l[hh] * fb);
      }
#pragma unroll
      for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int d = 16 * (2 * t + c) + n;
          B[2 + d] = fmaf(B[2 + d], fa, o[n][2 * hh + c] * fb);
        }
      __syncwarp();
      m[hh] = -INFINITY, l[hh] = 0.f;
#pragma unroll
      for (int n = 0; n < 16; ++n) o[n][2 * hh] = o[n][2 * hh + 1] = 0.f;
    }
  };
  // level a (buffer A, stride sa) folded into level b (buffer, stride) with the combine kernels' fold()
  auto fold_level = [&](float* Abase, long astride, float* Bbase, long bstride, bool resetA) {
    for (int rr = 0; rr < 16; ++rr) {
      if (i0 + rr >= ROWS) break;
      float* A = Abase + rr * astride;
      float* B = Bbase + rr * bstride;
      const float ma = B[0], la = B[1], mb = A[0], lb = A[1];
      const float mm = fmaxf(ma, mb);
      __syncwarp();
      if (mm != -INFINITY) {
        const float fa = ex2(ma - mm), fb = ex2(mb - mm);
        for (int d = lane; d < HD; d += 32) B[2 + d] = fmaf(B[2 + d], fa, A[2 + d] * fb);
        if (lane == 0) B[0] = mm, B[1] = fmaf(la, fa, lb * fb);
      }
      __syncwarp();
      if (resetA) {
        for (int d = lane; d < HD; d += 32) A[2 + d] = 0.f;
        if (lane == 0) A[0] = -INFINITY, A[1] = 0.f;
      }
      __syncwarp();
    }
  };
  float* Sgrp = S + (long)i0 * 2 * (2 + HD);
  float* Stot = Sgrp + (2 + HD);

  for (int k0 = 0; k0 <= kmax; k0 += 16) {
    if (k0 > 0 && k0 % SUB == 0) {
      flush_sub();
      if (k0 % CH == 0) fold_level(&cbuf[warp][0][0], 2 + HD, Sgrp, 2 * (2 + HD), true);
      if (k0 % GRP == 0) fold_level(Sgrp, 2 * (2 + HD), Stot, 2 * (2 + HD), true);
    }
    int dt_k, dt_v;
    const uint8_t* kr0 = row_ptr(X, k0, 0, &dt_k);
    const uint8_t* vr0 = row_ptr(X, k0, 1, &dt_v);
    const long rowb_k = storage_row_bytes(dt_k), rowb_v = storage_row_bytes(dt_v);
    // ---- S = q K^T: two n-tiles of 8 keys ----
    float s[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const uint8_t* kr = kr0 + (long)(8 * nt + g) * rowb_k;
      uint32_t bk[8][2];
      if (dt_k == DT_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w4 = *reinterpret_cast<const uint32_t*>(kr + kh * HD + 16 * j + 4 * t);
          bk[j][0] = cvt_e4m3x2((uint16_t)(w4 & 0xffff));
          bk[j][1] = cvt_e4m3x2((uint16_t)(w4 >> 16));
        }
      } else {
        const uint2 sc = *reinterpret_cast<const uint2*>(kr + 512 + kh * 8);
        const uint32_t scw[2] = {sc.x, sc.y};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w2 = *reinterpret_cast<const uint16_t*>(kr + kh * 64 + 8 * j + 2 * t);
          const uint32_t s2 = e4m3_to_f16x2_bcast((scw[j >> 2] >> (8 * (j & 3))) & 0xff);
          bk[j][0] = hmul2(cvt_e2m1x2(w2 & 0xff), s2);
          bk[j][1] = hmul2(cvt_e2m1x2(w2 >> 8), s2);
        }
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 8; ++j) mma16816(acc, qa[j], bk[j][0], bk[j][1]);
#pragma unroll
      for (int e = 0; e < 4; ++e) s[nt][e] = acc[e];
    }
    // ---- softmax: same formulas and the same 16-key sum tree as attn_scanC ----
    uint32_t pa[4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float v4[4];  // keys 2t, 2t+1, 8+2t, 9+2t
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int key = k0 + 8 * nt + 2 * t + c;
          const int dist = rpos[hh] - key;
          float b = 0.f;
          if (dist >= 0 && dist < REL) b = bf2f(bias[((long)rrow[hh] * NH + rhead[hh]) * REL + dist]);
          const float sc = fmaf(s[nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
          v4[2 * nt + c] = (rvalid[hh] && dist >= 0) ? sc : -INFINITY;
        }
      float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      const float mnew = fmaxf(m[hh], mx);
      float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
      if (mnew != -INFINITY) {
        alpha = ex2(m[hh] - mnew);
#pragma unroll
        for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
      }
      const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
      const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
      // tree: a_k = p_k + p_{k+8}; then (a_2t + a_2t+1); then across t^1; then across t^2
      float rs = (f01.x + f23.x) + (f01.y + f23.y);
      rs += __shfl_xor_sync(0xffffffff, rs, 1);
      rs += __shfl_xor_sync(0xffffffff, rs, 2);
      l[hh] = fmaf(l[hh], alpha, rs);
      m[hh] = mnew;
#pragma unroll
      for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
      pa[hh] = p01;
      pa[2 + hh] = p23;
    }
    // ---- O += P V (B = V: keys 2t,2t+1 | 2t+8,2t+9; output column g of n-tile n <-> dim 16 g + n) ----
    uint32_t vk[4][8];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int kk = (a < 2 ? 2 * t + a : 8 + 2 * t + (a - 2));
      const bool live = k0 + kk <= kmax;
      const uint8_t* vr = vr0 + (long)kk * rowb_v;
      if (dt_v == DT_FP8) {
        const uint4 u = live ? *reinterpret_cast<const uint4*>(vr + kh * HD + 16 * g) : make_uint4(0, 0, 0, 0);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vk[a][2 * i] = cvt_e4m3x2((uint16_t)(w[i] & 0xffff));
          vk[a][2 * i + 1] = cvt_e4m3x2((uint16_t)(w[i] >> 16));
        }
      } else {
        const uint2 u = live ? *reinterpret_cast<const uint2*>(vr + kh * 64 + 8 * g) : make_uint2(0, 0);
        const uint32_t s2 = e4m3_to_f16x2_bcast(live ? vr[512 + kh * 8 + g] : 0);
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) vk[a][i] = hmul2(cvt_e2m1x2((w[i >> 2] >> (8 * (i & 3))) & 0xff), s2);
      }
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int ii = n >> 1;
      const uint32_t sel = (n & 1) ? 0x7632 : 0x5410;
      mma16816(o[n], pa, __byte_perm(vk[0][ii], vk[1][ii], sel), __byte_perm(vk[2][ii], vk[3][ii], sel));
    }
  }
  // close all levels in order
  flush_sub();
  fold_level(&cbuf[warp][0][0], 2 + HD, Sgrp, 2 * (2 + HD), true);
  fold_level(Sgrp, 2 * (2 + HD), Stot, 2 * (2 + HD), false);
  // epilogue (attn_combine's formulas)
  for (int rr = 0; rr < 16; ++rr) {
    const int i = i0 + rr;
    if (i >= ROWS) break;
    const int r = i / 3, h = kh * 3 + i % 3;
    const float* P = Stot + (long)rr * 2 * (2 + HD);
    const float mm = P[0], ll = P[1];
    const float lse = (mm + __log2f(ll)) * 0.6931471805599453f;
    const float sk = __uint_as_float((uint32_t)sink[r * NH + h] << 16);
    const float ss = 1.f / (1.f + __expf(-(lse - sk)));
    for (int d = lane; d < HD; d += 32) {
      const float on = P[2 + d] / ll;
      const float gg = __uint_as_float((uint32_t)gate[(long)r * NH * HD + h * HD + d] << 16);
      const float sg = 1.f / (1.f + __expf(-gg));
      if (o_out) o_out[(long)r * NH * HD + h * HD + d] = on;
      core[(long)r * NH * HD + h * HD + d] = f2bf(on * sg * ss);
    }
    if (lane == 0) lse_out[r * NH + h] = lse;
  }
}

// ---- templated prefill: MT m-tiles (16 MT rows) per warp; all reduction levels in global scratch ----
template <int MT>
__device__ __forceinline__ void prefill_body(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  constexpr int SUB = 256, CH = 1024, GRP = 32 * 1024, WR = 16 * MT;  // rows per warp
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.y;
  const int ROWS = 3 * T;
  const int i0 = (blockIdx.x * 4 + warp) * WR;
  if (i0 >= ROWS) return;  // whole warp idle (no block-wide sync below)
  float* S = scratch + ((long)kh * ROWS) * 3 * (2 + HD);  // [row][level 0 = chunk, 1 = group, 2 = total][130]

  // rows of this lane
  int rpos[MT][2], rrow[MT][2], rhead[MT][2];
  bool rvalid[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int i = i0 + 16 * mt + g + 8 * hh;
      rvalid[mt][hh] = i < ROWS;
      rrow[mt][hh] = rvalid[mt][hh] ? i / 3 : 0;
      rhead[mt][hh] = kh * 3 + (rvalid[mt][hh] ? i % 3 : 0);
      rpos[mt][hh] = p0 + rrow[mt][hh];
    }
  const int ilast = min(i0 + WR - 1, ROWS - 1);
  const int kmax = p0 + ilast / 3;  // last key any row of this warp sees

  // q A-fragments (same logical-k <-> dim mapping as the decode B operand)
  uint32_t qa[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int reg = 0; reg < 4; ++reg) {
      const int hh = reg & 1;
      const int d = 16 * j + 4 * t + ((reg & 2) ? 2 : 0);
      uint32_t val = 0;
      if (rvalid[mt][hh]) {
        const uint16_t* qp = q + ((long)rrow[mt][hh] * NH + rhead[mt][hh]) * HD + d;
        val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
      }
      qa[mt][j][reg] = val;
    }
  // empty chunk / group / total levels
  for (int e = lane; e < WR * 3 * (2 + HD); e += 32) {
    const int rr = e / (3 * (2 + HD));
    if (i0 + rr < ROWS) S[(long)(i0 + rr) * 3 * (2 + HD) + e % (3 * (2 + HD))] = (e % (2 + HD)) == 0 ? -INFINITY : 0.f;
  }
  __syncwarp();

  float m[MT][2], l[MT][2], o[MT][16][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    m[mt][0] = m[mt][1] = -INFINITY;
    l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n) o[mt][n][0] = o[mt][n][1] = o[mt][n][2] = o[mt][n][3] = 0.f;
  }
  float* Schk = S + (long)i0 * 3 * (2 + HD);
  float* Sgrp = Schk + (2 + HD);
  float* Stot = Schk + 2 * (2 + HD);
  constexpr long LS = 3 * (2 + HD);  // row stride of the levels

  // running sub-range -> chunk level (the decode kernel's warp merge, same formula)
  auto flush_sub = [&]() {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      // rows past the end belong to the next KV head's scratch: no memory access (all lanes still sync)
      const bool rv = i0 + 16 * mt + g + 8 * hh < ROWS;
      float* B = rv ? Schk + (16 * mt + g + 8 * hh) * LS : nullptr;
      float bdummy[2 + HD];
      if (!rv) { B = bdummy; B[0] = -INFINITY; B[1] = 0.f; }
      const float ma = B[0], mb = m[mt][hh];
      const float mm = fmaxf(ma, mb);
      float fa = 1.f, fb = 0.f;
      if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
      __syncwarp();
      if (t == 0) {
        B[0] = mm;
        B[1] = fmaf(B[1], fa, l[mt][hh] * fb);
      }
#pragma unroll
      for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int d = 16 * (2 * t + c) + n;
          B[2 + d] = fmaf(B[2 + d], fa, o[mt][n][2 * hh + c] * fb);
        }
      __syncwarp();
      m[mt][hh] = -INFINITY, l[mt][hh] = 0.f;
#pragma unroll
      for (int n = 0; n < 16; ++n) o[mt][n][2 * hh] = o[mt][n][2 * hh + 1] = 0.f;
    }
  };
  // level a (buffer A, stride sa) folded into level b (buffer, stride) with the combine kernels' fold()
  auto fold_level = [&](float* Abase, long astride, float* Bbase, long bstride, bool resetA) {
    for (int rr = 0; rr < WR; ++rr) {
      if (i0 + rr >= ROWS) break;
      float* A = Abase + rr * astride;
      float* B = Bbase + rr * bstride;
      const float ma = B[0], la = B[1], mb = A[0], lb = A[1];
      const float mm = fmaxf(ma, mb);
      __syncwarp();
      if (mm != -INFINITY) {
        const float fa = ex2(ma - mm), fb = ex2(mb - mm);
        for (int d = lane; d < HD; d += 32) B[2 + d] = fmaf(B[2 + d], fa, A[2 + d] * fb);
        if (lane == 0) B[0] = mm, B[1] = fmaf(la, fa, lb * fb);
      }
      __syncwarp();
      if (resetA) {
        for (int d = lane; d < HD; d += 32) A[2 + d] = 0.f;
        if (lane == 0) A[0] = -INFINITY, A[1] = 0.f;
      }
      __syncwarp();
    }
  };

  for (int k0 = 0; k0 <= kmax; k0 += 16) {
    if (k0 > 0 && k0 % SUB == 0) {
      flush_sub();
      if (k0 % CH == 0) fold_level(Schk, LS, Sgrp, LS, true);
      if (k0 % GRP == 0) fold_level(Sgrp, LS, Stot, LS, true);
    }
    int dt_k, dt_v;
    const uint8_t* kr0 = row_ptr(X, k0, 0, &dt_k);
    const uint8_t* vr0 = row_ptr(X, k0, 1, &dt_v);
    const long rowb_k = storage_row_bytes(dt_k), rowb_v = storage_row_bytes(dt_v);
    // ---- S = q K^T: two n-tiles of 8 keys ----
    float s[MT][2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const uint8_t* kr = kr0 + (long)(8 * nt + g) * rowb_k;
      uint32_t bk[8][2];
      if (dt_k == DT_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w4 = *reinterpret_cast<const uint32_t*>(kr + kh * HD + 16 * j + 4 * t);
          bk[j][0] = cvt_e4m3x2((uint16_t)(w4 & 0xffff));
          bk[j][1] = cvt_e4m3x2((uint16_t)(w4 >> 16));
        }
      } else {
        const uint2 sc = *reinterpret_cast<const uint2*>(kr + 512 + kh * 8);
        const uint32_t scw[2] = {sc.x, sc.y};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w2 = *reinterpret_cast<const uint16_t*>(kr + kh * 64 + 8 * j + 2 * t);
          const uint32_t s2 = e4m3_to_f16x2_bcast((scw[j >> 2] >> (8 * (j & 3))) & 0xff);
          bk[j][0] = hmul2(cvt_e2m1x2(w2 & 0xff), s2);
          bk[j][1] = hmul2(cvt_e2m1x2(w2 >> 8), s2);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 8; ++j) mma16816(acc, qa[mt][j], bk[j][0], bk[j][1]);
#pragma unroll
        for (int e = 0; e < 4; ++e) s[mt][nt][e] = acc[e];
      }
    }
    // ---- softmax: same formulas and the same 16-key sum tree as attn_scanC ----
    uint32_t pa[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float v4[4];  // keys 2t, 2t+1, 8+2t, 9+2t
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int key = k0 + 8 * nt + 2 * t + c;
          const int dist = rpos[mt][hh] - key;
          float b = 0.f;
          if (dist >= 0 && dist < REL) b = bf2f(bias[((long)rrow[mt][hh] * NH + rhead[mt][hh]) * REL + dist]);
          const float sc = fmaf(s[mt][nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
          v4[2 * nt + c] = (rvalid[mt][hh] && dist >= 0) ? sc : -INFINITY;
        }
      float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      const float mnew = fmaxf(m[mt][hh], mx);
      float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
      if (mnew != -INFINITY) {
        alpha = ex2(m[mt][hh] - mnew);
#pragma unroll
        for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
      }
      const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
      const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
      // tree: a_k = p_k + p_{k+8}; then (a_2t + a_2t+1); then across t^1; then across t^2
      float rs = (f01.x + f23.x) + (f01.y + f23.y);
      rs += __shfl_xor_sync(0xffffffff, rs, 1);
      rs += __shfl_xor_sync(0xffffffff, rs, 2);
      l[mt][hh] = fmaf(l[mt][hh], alpha, rs);
      m[mt][hh] = mnew;
#pragma unroll
      for (int n = 0; n < 16; ++n) o[mt][n][2 * hh] *= alpha, o[mt][n][2 * hh + 1] *= alpha;
      pa[mt][hh] = p01;
      pa[mt][2 + hh] = p23;
    }
    // ---- O += P V (B = V: keys 2t,2t+1 | 2t+8,2t+9; output column g of n-tile n <-> dim 16 g + n) ----
    uint32_t vk[4][8];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int kk = (a < 2 ? 2 * t + a : 8 + 2 * t + (a - 2));
      const bool live = k0 + kk <= kmax;
      const uint8_t* vr = vr0 + (long)kk * rowb_v;
      if (dt_v == DT_FP8) {
        const uint4 u = live ? *reinterpret_cast<const uint4*>(vr + kh * HD + 16 * g) : make_uint4(0, 0, 0, 0);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vk[a][2 * i] = cvt_e4m3x2((uint16_t)(w[i] & 0xffff));
          vk[a][2 * i + 1] = cvt_e4m3x2((uint16_t)(w[i] >> 16));
        }
      } else {
        const uint2 u = live ? *reinterpret_cast<const uint2*>(vr + kh * 64 + 8 * g) : make_uint2(0, 0);
        const uint32_t s2 = e4m3_to_f16x2_bcast(live ? vr[512 + kh * 8 + g] : 0);
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) vk[a][i] = hmul2(cvt_e2m1x2((w[i >> 2] >> (8 * (i & 3))) & 0xff), s2);
      }
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int ii = n >> 1;
      const uint32_t sel = (n & 1) ? 0x7632 : 0x5410;
      const uint32_t b0 = __byte_perm(vk[0][ii], vk[1][ii], sel), b1 = __byte_perm(vk[2][ii], vk[3][ii], sel);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][n], pa[mt], b0, b1);
    }
  }
  // close all levels in order
  flush_sub();
  fold_level(Schk, LS, Sgrp, LS, true);
  fold_level(Sgrp, LS, Stot, LS, false);
  // epilogue (attn_combine's formulas)
  for (int rr = 0; rr < WR; ++rr) {
    const int i = i0 + rr;
    if (i >= ROWS) break;
    const int r = i / 3, h = kh * 3 + i % 3;
    const float* P = Stot + (long)rr * LS;
    const float mm = P[0], ll = P[1];
    const float lse = (mm + __log2f(ll)) * 0.6931471805599453f;
    const float sk = __uint_as_float((uint32_t)sink[r * NH + h] << 16);
    const float ss = 1.f / (1.f + __expf(-(lse - sk)));
    for (int d = lane; d < HD; d += 32) {
      const float on = P[2 + d] / ll;
      const float gg = __uint_as_float((uint32_t)gate[(long)r * NH * HD + h * HD + d] << 16);
      const float sg = 1.f / (1.f + __expf(-gg));
      if (o_out) o_out[(long)r * NH * HD + h * HD + d] = on;
      core[(long)r * NH * HD + h * HD + d] = f2bf(on * sg * ss);
    }
    if (lane == 0) lse_out[r * NH + h] = lse;
  }
}

#define PREFILL(MT)                                                                                            \
  extern "C" __global__ void __launch_bounds__(128) attn_prefill_m##MT(                                        \
      Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,                 \
      const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,       \
      uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {                    \
    prefill_body<MT>(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out);                            \
  }
PREFILL(1)
PREFILL(2)

// ============================================================================================
// tensor-core ceiling probes: each warp issues `iters` x 8 independent mma (no memory traffic)
// ============================================================================================
#define MMA_PEAK(NAME, ASM, KDIM)                                                                     \
  extern "C" __global__ void NAME(int iters, float* out) {                                           \
    uint32_t a[4] = {threadIdx.x, threadIdx.x * 3u, threadIdx.x * 5u, threadIdx.x * 7u};             \
    uint32_t b0 = threadIdx.x * 11u, b1 = threadIdx.x * 13u;                                         \
    float d[8][4];                                                                                    \
    for (int k = 0; k < 8; ++k) d[k][0] = d[k][1] = d[k][2] = d[k][3] = 0.f;                       \
    for (int it = 0; it < iters; ++it) {                                                              \
      _Pragma("unroll") for (int k = 0; k < 8; ++k) asm volatile(ASM                                \
          : "+f"(d[k][0]), "+f"(d[k][1]), "+f"(d[k][2]), "+f"(d[k][3])                                \
          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));                            \
    }                                                                                                 \
    float s = 0.f;                                                                                    \
    for (int k = 0; k < 8; ++k) s += d[k][0] + d[k][1] + d[k][2] + d[k][3];                           \
    if (s == 1.2345f) out[0] = s;                                                                     \
  }
MMA_PEAK(peak_f16_f32, "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};", 16)
MMA_PEAK(peak_bf16_f32, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};", 16)
MMA_PEAK(peak_e4m3_f32, "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};", 32)
// f16 accumulate: 2 registers of f16x2 for C/D
extern "C" __global__ void peak_f16_f16(int iters, float* out) {
  uint32_t a[4] = {threadIdx.x, threadIdx.x * 3u, threadIdx.x * 5u, threadIdx.x * 7u};
  uint32_t b0 = threadIdx.x * 11u, b1 = threadIdx.x * 13u;
  uint32_t d[8][2];
  for (int k = 0; k < 8; ++k) d[k][0] = d[k][1] = 0u;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                   : "+r"(d[k][0]), "+r"(d[k][1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
  uint32_t s = 0;
  for (int k = 0; k < 8; ++k) s ^= d[k][0] ^ d[k][1];
  if (s == 0x12345u) out[0] = 1.f;
}

// ============================================================================================
// TILED PREFILL (task kernel-prefill-tiled). Same canonical tree and per-element arithmetic as
// attn_prefill_m1 / attn_scanC (serving-engine/docs/canonical-order.md); only data movement changes:
//   CTA = 8 warps x 16 rows (128 query-head rows of one KV head). K/V are decoded to f16 ONCE per CTA
//   into shared-memory tiles of 64 keys (double buffered), and the warps read mma operands with
//   ldmatrix. K is stored with each 16-dim block permuted so that ldmatrix delivers the canonical
//   k-slot <-> dim mapping: stored position s of block j holds dim 16 j + pi(s),
//   pi(2t+e) = 4t+e, pi(8+2t+e) = 4t+2+e.  V is stored naturally and read with ldmatrix.trans.
//   grid (ceil(3T / 128), 8), block 256, dynamic smem = 2 x (K + V) tiles.
// ============================================================================================
#define TK 64                 // keys per shared tile
#define TSTR 136              // halves per smem row (128 + 8 pad: conflict-free ldmatrix)
#define TWARPS 8
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
struct TileRaw {  // one thread's share of a 64-key tile: key (tid / 4), dims 32 (tid % 4) .. +31, K and V
  int dt;
  int dt_v;
  uint4 k[4], v[4];   // fp8: 32 bytes each; nvfp4: 16 bytes in k[0] / v[0]
  uint32_t ks, vs;    // nvfp4: the 2 block scales (bytes 0, 1)
};
__device__ __forceinline__ void tile_load(const Ext& X, int key, int kmax, int kh, int part, TileRaw& R) {
  if (key > kmax) {  // beyond the last written key of this CTA: zeros
    R.dt = DT_FP8;
    R.dt_v = DT_FP8;
    R.k[0] = R.k[1] = R.v[0] = R.v[1] = make_uint4(0, 0, 0, 0);
    return;
  }
  int dt_k, dt_v;
  const uint8_t* kr = row_ptr(X, key, 0, &dt_k);
  const uint8_t* vr = row_ptr(X, key, 1, &dt_v);
  R.dt = dt_k;
  R.dt_v = dt_v;
  if (dt_k == DT_FP8) {
    const uint4* kp = reinterpret_cast<const uint4*>(kr + kh * HD + 32 * part);
    R.k[0] = kp[0], R.k[1] = kp[1];
  } else if (dt_k == DT_BF16) {
    const uint4* kp = reinterpret_cast<const uint4*>(kr + (kh * HD + 32 * part) * 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) R.k[i] = kp[i];
  } else {
    R.k[0] = *reinterpret_cast<const uint4*>(kr + kh * 64 + 16 * part);
    R.ks = *reinterpret_cast<const uint16_t*>(kr + 512 + kh * 8 + 2 * part);
  }
  if (dt_v == DT_FP8) {
    const uint4* vp = reinterpret_cast<const uint4*>(vr + kh * HD + 32 * part);
    R.v[0] = vp[0], R.v[1] = vp[1];
  } else if (dt_v == DT_BF16) {
    const uint4* vp = reinterpret_cast<const uint4*>(vr + (kh * HD + 32 * part) * 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) R.v[i] = vp[i];
  } else {
    R.v[0] = *reinterpret_cast<const uint4*>(vr + kh * 64 + 16 * part);
    R.vs = *reinterpret_cast<const uint16_t*>(vr + 512 + kh * 8 + 2 * part);
  }
}
// decode one thread's share into the shared tiles (row = key - tile start)
__device__ __forceinline__ void tile_store(const TileRaw& R, int row, int part, __half* Ks, __half* Vs) {
  // 4 consecutive dims 4u..4u+3 of 16-dim block jj as two f16x2: (4u, 4u+1), (4u+2, 4u+3)
  uint32_t kd[2][8], vd[2][8];  // [block within part][pair index 0..7 = dims (2i, 2i+1)]
  if (R.dt == DT_FP8) {
    const uint32_t kw[8] = {R.k[0].x, R.k[0].y, R.k[0].z, R.k[0].w, R.k[1].x, R.k[1].y, R.k[1].z, R.k[1].w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      kd[i >> 2][2 * (i & 3)] = cvt_e4m3x2((uint16_t)(kw[i] & 0xffff));
      kd[i >> 2][2 * (i & 3) + 1] = cvt_e4m3x2((uint16_t)(kw[i] >> 16));
    }
  } else if (R.dt == DT_BF16) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t kw[8] = {R.k[2*b].x, R.k[2*b].y, R.k[2*b].z, R.k[2*b].w,
                              R.k[2*b+1].x, R.k[2*b+1].y, R.k[2*b+1].z, R.k[2*b+1].w};
#pragma unroll
      for (int i = 0; i < 8; ++i) kd[b][i] = bf16_pair_to_f16(kw[i]);
    }
  } else {
    const uint32_t kw[4] = {R.k[0].x, R.k[0].y, R.k[0].z, R.k[0].w};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t ksc = e4m3_to_f16x2_bcast((R.ks >> (8 * b)) & 0xff);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int w = 2 * b + (i >> 2), sh = 8 * (i & 3);
        kd[b][i] = hmul2(cvt_e2m1x2((kw[w] >> sh) & 0xff), ksc);
      }
    }
  }
  if (R.dt_v == DT_FP8) {
    const uint32_t vw[8] = {R.v[0].x, R.v[0].y, R.v[0].z, R.v[0].w, R.v[1].x, R.v[1].y, R.v[1].z, R.v[1].w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vd[i >> 2][2 * (i & 3)] = cvt_e4m3x2((uint16_t)(vw[i] & 0xffff));
      vd[i >> 2][2 * (i & 3) + 1] = cvt_e4m3x2((uint16_t)(vw[i] >> 16));
    }
  } else if (R.dt_v == DT_BF16) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t vw[8] = {R.v[2*b].x, R.v[2*b].y, R.v[2*b].z, R.v[2*b].w,
                              R.v[2*b+1].x, R.v[2*b+1].y, R.v[2*b+1].z, R.v[2*b+1].w};
#pragma unroll
      for (int i = 0; i < 8; ++i) vd[b][i] = bf16_pair_to_f16(vw[i]);
    }
  } else {
    const uint32_t vw[4] = {R.v[0].x, R.v[0].y, R.v[0].z, R.v[0].w};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t vsc = e4m3_to_f16x2_bcast((R.vs >> (8 * b)) & 0xff);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int w = 2 * b + (i >> 2), sh = 8 * (i & 3);
        vd[b][i] = hmul2(cvt_e2m1x2((vw[w] >> sh) & 0xff), vsc);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int jj = 2 * part + b;  // 16-dim block index 0..7
    // K permuted: stored pair u (positions 2u, 2u+1) = dims (4u, 4u+1) = pair 2u; stored 8+2u.. = dims (4u+2, 4u+3) = pair 2u+1
    uint32_t ks8[8];
#pragma unroll
    for (int u = 0; u < 4; ++u) ks8[u] = kd[b][2 * u], ks8[4 + u] = kd[b][2 * u + 1];
    uint4* kdst = reinterpret_cast<uint4*>(Ks + row * TSTR + 16 * jj);
    kdst[0] = make_uint4(ks8[0], ks8[1], ks8[2], ks8[3]);
    kdst[1] = make_uint4(ks8[4], ks8[5], ks8[6], ks8[7]);
    uint4* vdst = reinterpret_cast<uint4*>(Vs + row * TSTR + 16 * jj);
    vdst[0] = make_uint4(vd[b][0], vd[b][1], vd[b][2], vd[b][3]);
    vdst[1] = make_uint4(vd[b][4], vd[b][5], vd[b][6], vd[b][7]);
  }
}

// k_begin (multiple of TK): first key position read; keys below it come from `far` instead
// (task prefill-far-4bit): far = partial state [T][24][2 + 128] (m in log2 units, l, o relative to 2^m)
// merged in fp32 before the epilogue. k_begin = 0 and far = nullptr is attn_prefill_tiled unchanged.
__device__ __forceinline__ void attn_prefill_tiled_body(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out,
    int k_begin, const float* __restrict__ far) {
  constexpr int SUB = 256, CH = 1024, GRP = 32 * 1024;
  constexpr long LS = 3 * (2 + HD);
  extern __shared__ __align__(16) unsigned char tsm[];
  __half* KsB[2] = {reinterpret_cast<__half*>(tsm), reinterpret_cast<__half*>(tsm) + 2 * TK * TSTR};
  __half* VsB[2] = {KsB[0] + TK * TSTR, KsB[1] + TK * TSTR};
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.y;
  const int ROWS = 3 * T;
  const int c0 = blockIdx.x * TWARPS * 16;
  const int i0 = c0 + warp * 16;
  const bool wactive = i0 < ROWS;
  const int kmax_cta = p0 + (min(c0 + TWARPS * 16, ROWS) - 1) / 3;
  const int kmax = wactive ? p0 + (min(i0 + 15, ROWS - 1)) / 3 : -1;
  float* S = scratch + ((long)kh * ROWS) * LS;
  float* Schk = S + (long)i0 * LS;
  float* Sgrp = Schk + (2 + HD);
  float* Stot = Schk + 2 * (2 + HD);

  int rpos[2], rrow[2], rhead[2];
  bool rvalid[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int i = i0 + g + 8 * hh;
    rvalid[hh] = i < ROWS;
    rrow[hh] = rvalid[hh] ? i / 3 : 0;
    rhead[hh] = kh * 3 + (rvalid[hh] ? i % 3 : 0);
    rpos[hh] = p0 + rrow[hh];
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int reg = 0; reg < 4; ++reg) {
      const int hh = reg & 1;
      const int d = 16 * j + 4 * t + ((reg & 2) ? 2 : 0);
      uint32_t val = 0;
      if (rvalid[hh]) {
        const uint16_t* qp = q + ((long)rrow[hh] * NH + rhead[hh]) * HD + d;
        val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
      }
      qa[j][reg] = val;
    }
  if (wactive) {
    for (int e = lane; e < 16 * LS; e += 32) {
      const int rr = e / LS;
      if (i0 + rr < ROWS) S[(long)(i0 + rr) * LS + e % LS] = (e % (2 + HD)) == 0 ? -INFINITY : 0.f;
    }
  }
  __syncwarp();
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

  // o fragment (n-tile n, element c of row-half hh) <-> dim 8 n + 2 t + c
  auto flush_sub = [&]() {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      // rows past the end belong to the next KV head's scratch: no memory access (all lanes still sync)
      const bool rv = i0 + g + 8 * hh < ROWS;
      float* B = rv ? Schk + (g + 8 * hh) * LS : nullptr;
      float bdummy[2 + HD];
      if (!rv) { B = bdummy; B[0] = -INFINITY; B[1] = 0.f; }
      const float ma = B[0], mb = m[hh];
      const float mm = fmaxf(ma, mb);
      float fa = 1.f, fb = 0.f;
      if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
      __syncwarp();
      if (t == 0) {
        B[0] = mm;
        B[1] = fmaf(B[1], fa, l[hh] * fb);
      }
#pragma unroll
      for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int d = 8 * n + 2 * t + c;
          B[2 + d] = fmaf(B[2 + d], fa, o[n][2 * hh + c] * fb);
        }
      __syncwarp();
      m[hh] = -INFINITY, l[hh] = 0.f;
#pragma unroll
      for (int n = 0; n < 16; ++n) o[n][2 * hh] = o[n][2 * hh + 1] = 0.f;
    }
  };
  auto fold_level = [&](float* Abase, float* Bbase, bool resetA) {
    for (int rr = 0; rr < 16; ++rr) {
      if (i0 + rr >= ROWS) break;
      float* A = Abase + rr * LS;
      float* B = Bbase + rr * LS;
      const float ma = B[0], la = B[1], mb = A[0], lb = A[1];
      const float mm = fmaxf(ma, mb);
      __syncwarp();
      if (mm != -INFINITY) {
        const float fa = ex2(ma - mm), fb = ex2(mb - mm);
        for (int d = lane; d < HD; d += 32) B[2 + d] = fmaf(B[2 + d], fa, A[2 + d] * fb);
        if (lane == 0) B[0] = mm, B[1] = fmaf(la, fa, lb * fb);
      }
      __syncwarp();
      if (resetA) {
        for (int d = lane; d < HD; d += 32) A[2 + d] = 0.f;
        if (lane == 0) A[0] = -INFINITY, A[1] = 0.f;
      }
      __syncwarp();
    }
  };

  // cooperative tile loader: thread -> (key = tid / 4, part = tid % 4)
  const int lrow = threadIdx.x >> 2, lpart = threadIdx.x & 3;
  const int ntiles = kmax_cta / TK + 1;
  const int tt0 = k_begin / TK;
  TileRaw raw;
  tile_load(X, tt0 * TK + lrow, kmax_cta, kh, lpart, raw);
  tile_store(raw, lrow, lpart, KsB[tt0 & 1], VsB[tt0 & 1]);
  __syncthreads();
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(tsm);
  for (int tt = tt0; tt < ntiles; ++tt) {
    const int buf = tt & 1;
    if (tt + 1 < ntiles) tile_load(X, (tt + 1) * TK + lrow, kmax_cta, kh, lpart, raw);
    const uint32_t kb = sbase + (uint32_t)(buf * 2 * TK * TSTR * 2), vb = kb + (uint32_t)(TK * TSTR * 2);
#pragma unroll 1
    for (int st = 0; st < TK / 16; ++st) {
      const int k0 = tt * TK + 16 * st;
      if (k0 > kmax) break;
      if (k0 > 0 && k0 % SUB == 0) {
        flush_sub();
        if (k0 % CH == 0) fold_level(Schk, Sgrp, true);
        if (k0 % GRP == 0) fold_level(Sgrp, Stot, true);
      }
      // ---- S = q K^T ----
      float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      {
        // lanes 0-7: keys 0-7, positions 0-7 | 8-15: keys 0-7, pos 8-15 | 16-23: keys 8-15, pos 0-7 | 24-31: keys 8-15, pos 8-15
        const int krow = 16 * st + (lane & 7) + ((lane & 16) ? 8 : 0);
        const uint32_t kaddr = kb + (uint32_t)((krow * TSTR + ((lane & 8) ? 8 : 0)) * 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t r[4];
          ldsm_x4(r, kaddr + (uint32_t)(32 * j));
          mma16816(s[0], qa[j], r[0], r[1]);
          mma16816(s[1], qa[j], r[2], r[3]);
        }
      }
      // ---- softmax step (identical to attn_prefill_m1) ----
      uint32_t pa[4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float v4[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int key = k0 + 8 * nt + 2 * t + c;
            const int dist = rpos[hh] - key;
            float b = 0.f;
            if (dist >= 0 && dist < REL) b = bf2f(bias[((long)rrow[hh] * NH + rhead[hh]) * REL + dist]);
            const float sc = fmaf(s[nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
            v4[2 * nt + c] = (rvalid[hh] && dist >= 0) ? sc : -INFINITY;
          }
        float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        const float mnew = fmaxf(m[hh], mx);
        float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
        if (mnew != -INFINITY) {
          alpha = ex2(m[hh] - mnew);
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
        }
        const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
        const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
        float rs = (f01.x + f23.x) + (f01.y + f23.y);
        rs += __shfl_xor_sync(0xffffffff, rs, 1);
        rs += __shfl_xor_sync(0xffffffff, rs, 2);
        l[hh] = fmaf(l[hh], alpha, rs);
        m[hh] = mnew;
#pragma unroll
        for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
        pa[hh] = p01;
        pa[2 + hh] = p23;
      }
      // ---- O += P V : ldmatrix.trans; matrix m: keys (m & 1 ? 8 : 0) + row, dims 16 qq + (m >> 1) * 8 ----
      {
        const int mi = lane >> 3;
        const int vrow = 16 * st + (lane & 7) + ((mi & 1) ? 8 : 0);
        const uint32_t vaddr = vb + (uint32_t)((vrow * TSTR + ((mi >> 1) ? 8 : 0)) * 2);
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
          uint32_t r[4];
          ldsm_x4_t(r, vaddr + (uint32_t)(32 * qq));
          mma16816(o[2 * qq], pa, r[0], r[1]);
          mma16816(o[2 * qq + 1], pa, r[2], r[3]);
        }
      }
    }
    if (tt + 1 < ntiles) tile_store(raw, lrow, lpart, KsB[buf ^ 1], VsB[buf ^ 1]);
    __syncthreads();
  }
  if (!wactive) return;
  flush_sub();
  fold_level(Schk, Sgrp, true);
  fold_level(Sgrp, Stot, false);
  for (int rr = 0; rr < 16; ++rr) {
    const int i = i0 + rr;
    if (i >= ROWS) break;
    const int r = i / 3, h = kh * 3 + i % 3;
    const float* P = Stot + (long)rr * LS;
    float mm = P[0], ll = P[1], fa = 1.f, fb = 0.f;
    const float* F = far ? far + ((long)r * NH + h) * (2 + HD) : nullptr;
    if (F) {
      const float mf = F[0], M = fmaxf(mm, mf);
      if (M != -INFINITY) fa = ex2(mm - M), fb = ex2(mf - M);
      ll = fmaf(ll, fa, F[1] * fb);
      mm = M;
    }
    const float lse = (mm + __log2f(ll)) * 0.6931471805599453f;
    const float sk = __uint_as_float((uint32_t)sink[r * NH + h] << 16);
    const float ss = 1.f / (1.f + __expf(-(lse - sk)));
    for (int d = lane; d < HD; d += 32) {
      const float on = (F ? fmaf(P[2 + d], fa, F[2 + d] * fb) : P[2 + d]) / ll;
      const float gg = __uint_as_float((uint32_t)gate[(long)r * NH * HD + h * HD + d] << 16);
      const float sg = 1.f / (1.f + __expf(-gg));
      if (o_out) o_out[(long)r * NH * HD + h * HD + d] = on;
      core[(long)r * NH * HD + h * HD + d] = f2bf(on * sg * ss);
    }
    if (lane == 0) lse_out[r * NH + h] = lse;
  }
}

extern "C" __global__ void __launch_bounds__(256) attn_prefill_tiled(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  attn_prefill_tiled_body(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out, 0, nullptr);
}
// near part of a far/near split (task prefill-far-4bit): keys [k_begin, own position], merged with `far`
extern "C" __global__ void __launch_bounds__(256) attn_prefill_tiled_near(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out, int k_begin,
    const float* __restrict__ far) {
  attn_prefill_tiled_body(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out, k_begin, far);
}

// Tiled FlashAttention sliding-window local prefill (Direction B): 128 columns per CTA (8 warps x 16 rows),
// double-buffered 64-key tiles in SMEM, zero split-K, register-only online softmax, optional on-the-fly bias.
// Layout matches fwd::RowSrc exactly.
struct SwaSrc {
  const uint8_t* ring;
  const uint8_t* chunk;
  long n0;
  int cap;
  int row_bytes;
  int chunk_stride;
  int dtype;
};
__device__ __forceinline__ void tile_load_swa(const SwaSrc& K, const SwaSrc& V, int key, int klo, int kmax, int kh,
                                              int part, TileRaw& R) {
  if (key < klo || key > kmax) {
    R.dt = DT_FP8;
    R.dt_v = DT_FP8;
    R.k[0] = R.k[1] = R.v[0] = R.v[1] = make_uint4(0, 0, 0, 0);
    return;
  }
  const uint8_t* kr = (K.chunk && key >= K.n0) ? K.chunk + (long)(key - K.n0) * K.chunk_stride
                                               : K.ring + (long)(key % K.cap) * K.row_bytes;
  const uint8_t* vr = (V.chunk && key >= V.n0) ? V.chunk + (long)(key - V.n0) * V.chunk_stride
                                               : V.ring + (long)(key % V.cap) * V.row_bytes;
  R.dt = K.dtype;
  R.dt_v = V.dtype;  // TileRaw gained dt_v (fp8k) after this kernel was written on t/neon-exp
  if (K.dtype == DT_FP8) {
    const uint4* kp = reinterpret_cast<const uint4*>(kr + kh * HD + 32 * part);
    const uint4* vp = reinterpret_cast<const uint4*>(vr + kh * HD + 32 * part);
    R.k[0] = kp[0], R.k[1] = kp[1], R.v[0] = vp[0], R.v[1] = vp[1];
  } else {
    const uint4* kp = reinterpret_cast<const uint4*>(kr + (kh * HD + 32 * part) * 2);
    const uint4* vp = reinterpret_cast<const uint4*>(vr + (kh * HD + 32 * part) * 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) { R.k[i] = kp[i]; R.v[i] = vp[i]; }
  }
}

extern "C" __global__ void __launch_bounds__(256) attn_local_prefill(
    SwaSrc K, SwaSrc V, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ rq, const uint16_t* __restrict__ rel_proj, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  extern __shared__ __align__(16) unsigned char tsm[];
  __half* KsB[2] = {reinterpret_cast<__half*>(tsm), reinterpret_cast<__half*>(tsm) + 2 * TK * TSTR};
  __half* VsB[2] = {KsB[0] + TK * TSTR, KsB[1] + TK * TSTR};
  uint16_t* rqs = reinterpret_cast<uint16_t*>(tsm + 4 * TK * TSTR * 2);  // [128][16] bf16 when bias == nullptr
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.y;
  const int ROWS = 3 * T;
  const int c0 = blockIdx.x * TWARPS * 16;
  const int i0 = c0 + warp * 16;
  const bool wactive = i0 < ROWS;
  const int p_first = p0 + c0 / 3;
  const int kmax_cta = p0 + (min(c0 + TWARPS * 16, ROWS) - 1) / 3;
  const int klo_cta = p_first > 1023 ? p_first - 1023 : 0;
  const int klo_w = wactive ? max(0, p0 + i0 / 3 - 1023) : 0;
  const int kmax_w = wactive ? p0 + (min(i0 + 15, ROWS - 1)) / 3 : -1;

  int rpos[2], rrow[2], rhead[2];
  bool rvalid[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int i = i0 + g + 8 * hh;
    rvalid[hh] = i < ROWS;
    rrow[hh] = rvalid[hh] ? i / 3 : 0;
    rhead[hh] = kh * 3 + (rvalid[hh] ? i % 3 : 0);
    rpos[hh] = p0 + rrow[hh];
  }
  if (!bias) {
    for (int idx = threadIdx.x; idx < 128 * 16; idx += 256) {
      const int rr = idx >> 4, x = idx & 15;
      const int i = c0 + rr;
      rqs[idx] = i < ROWS ? rq[((long)(i / 3) * NH + kh * 3 + (i % 3)) * 16 + x] : 0;
    }
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int reg = 0; reg < 4; ++reg) {
      const int hh = reg & 1;
      const int d = 16 * j + 4 * t + ((reg & 2) ? 2 : 0);
      uint32_t val = 0;
      if (rvalid[hh]) {
        const uint16_t* qp = q + ((long)rrow[hh] * NH + rhead[hh]) * HD + d;
        val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
      }
      qa[j][reg] = val;
    }
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

  const int lrow = threadIdx.x >> 2, lpart = threadIdx.x & 3;
  const int tt0 = klo_cta / TK;
  const int ntiles = kmax_cta / TK + 1;
  TileRaw raw;
  tile_load_swa(K, V, tt0 * TK + lrow, klo_cta, kmax_cta, kh, lpart, raw);
  tile_store(raw, lrow, lpart, KsB[tt0 & 1], VsB[tt0 & 1]);
  __syncthreads();
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(tsm);
  for (int tt = tt0; tt < ntiles; ++tt) {
    const int buf = tt & 1;
    if (tt + 1 < ntiles) tile_load_swa(K, V, (tt + 1) * TK + lrow, klo_cta, kmax_cta, kh, lpart, raw);
    const uint32_t kb = sbase + (uint32_t)(buf * 2 * TK * TSTR * 2), vb = kb + (uint32_t)(TK * TSTR * 2);
#pragma unroll 1
    for (int st = 0; st < TK / 16; ++st) {
      const int k0 = tt * TK + 16 * st;
      if (!wactive || k0 > kmax_w || k0 + 15 < klo_w) continue;
      float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      {
        const int krow = 16 * st + (lane & 7) + ((lane & 16) ? 8 : 0);
        const uint32_t kaddr = kb + (uint32_t)((krow * TSTR + ((lane & 8) ? 8 : 0)) * 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t r[4];
          ldsm_x4(r, kaddr + (uint32_t)(32 * j));
          mma16816(s[0], qa[j], r[0], r[1]);
          mma16816(s[1], qa[j], r[2], r[3]);
        }
      }
      uint32_t pa[4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float v4[4];
        const uint16_t* rqp = bias ? nullptr : rqs + (warp * 16 + g + 8 * hh) * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int key = k0 + 8 * nt + 2 * t + c;
            const int dist = rpos[hh] - key;
            const bool ok = rvalid[hh] && dist >= 0 && dist < REL;
            float b = 0.f;
            if (ok) {
              if (bias) {
                b = bf2f(bias[((long)rrow[hh] * NH + rhead[hh]) * REL + dist]);
              } else {
                float bs = 0.f;
#pragma unroll
                for (int x = 0; x < 16; ++x) bs = fmaf(bf2f(rqp[x]), bf2f(rel_proj[x * REL + dist]), bs);
                b = bf2f(f2bf(bs));
              }
            }
            const float sc = fmaf(s[nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
            v4[2 * nt + c] = ok ? sc : -INFINITY;
          }
        float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        const float mnew = fmaxf(m[hh], mx);
        float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
        if (mnew != -INFINITY) {
          alpha = ex2(m[hh] - mnew);
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
        }
        const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
        const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
        float rs = (f01.x + f23.x) + (f01.y + f23.y);
        rs += __shfl_xor_sync(0xffffffff, rs, 1);
        rs += __shfl_xor_sync(0xffffffff, rs, 2);
        l[hh] = fmaf(l[hh], alpha, rs);
        m[hh] = mnew;
#pragma unroll
        for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
        pa[hh] = p01;
        pa[2 + hh] = p23;
      }
      {
        const int mi = lane >> 3;
        const int vrow = 16 * st + (lane & 7) + ((mi & 1) ? 8 : 0);
        const uint32_t vaddr = vb + (uint32_t)((vrow * TSTR + ((mi >> 1) ? 8 : 0)) * 2);
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
          uint32_t r[4];
          ldsm_x4_t(r, vaddr + (uint32_t)(32 * qq));
          mma16816(o[2 * qq], pa, r[0], r[1]);
          mma16816(o[2 * qq + 1], pa, r[2], r[3]);
        }
      }
    }
    if (tt + 1 < ntiles) tile_store(raw, lrow, lpart, KsB[buf ^ 1], VsB[buf ^ 1]);
    __syncthreads();
  }
  if (!wactive) return;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!rvalid[hh]) continue;
    const int r = rrow[hh], h = rhead[hh];
    const float ll = l[hh];
    const float lse = (m[hh] + __log2f(ll)) * 0.6931471805599453f;
    const float sk = bf2f(sink[r * NH + h]);
    const float ss = 1.f / (1.f + __expf(-(lse - sk)));
    const float inv_l = 1.f / ll;
    const long row_off = ((long)r * NH + h) * HD;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int d = 8 * n + 2 * t + c;
        const float on = o[n][2 * hh + c] * inv_l;
        const float gg = bf2f(gate[row_off + d]);
        const float sg = 1.f / (1.f + __expf(-gg));
        if (o_out) o_out[row_off + d] = on;
        core[row_off + d] = f2bf(on * sg * ss);
      }
    }
    if (t == 0) lse_out[r * NH + h] = lse;
  }
}

// ---- study variants of the tiled prefill (same data movement; different softmax step) ----
// MODE 0: canonical. MODE 1 (study only, NOT canonical): one softmax step per 64 keys (one max, one
// rescale of O per tile). MODE 2 (study only, wrong numerics): no softmax work at all (p = f16(s)).
template <int MODE, int TW>
__device__ __forceinline__ void prefill_tiled_body(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  constexpr int SUB = 256, CH = 1024, GRP = 32 * 1024;
  constexpr long LS = 3 * (2 + HD);
  constexpr int TKT = 8 * TW;  // keys per shared tile: one (key, 32-dim part) per thread
  extern __shared__ __align__(16) unsigned char tsm[];
  __half* KsB[2] = {reinterpret_cast<__half*>(tsm), reinterpret_cast<__half*>(tsm) + 2 * TKT * TSTR};
  __half* VsB[2] = {KsB[0] + TKT * TSTR, KsB[1] + TKT * TSTR};
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.y;
  const int ROWS = 3 * T;
  const int c0 = blockIdx.x * TW * 16;
  const int i0 = c0 + warp * 16;
  const bool wactive = i0 < ROWS;
  const int kmax_cta = p0 + (min(c0 + TW * 16, ROWS) - 1) / 3;
  const int kmax = wactive ? p0 + (min(i0 + 15, ROWS - 1)) / 3 : -1;
  float* S = scratch + ((long)kh * ROWS) * LS;
  float* Schk = S + (long)i0 * LS;
  float* Sgrp = Schk + (2 + HD);
  float* Stot = Schk + 2 * (2 + HD);

  int rpos[2], rrow[2], rhead[2];
  bool rvalid[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int i = i0 + g + 8 * hh;
    rvalid[hh] = i < ROWS;
    rrow[hh] = rvalid[hh] ? i / 3 : 0;
    rhead[hh] = kh * 3 + (rvalid[hh] ? i % 3 : 0);
    rpos[hh] = p0 + rrow[hh];
  }
  uint32_t qa[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int reg = 0; reg < 4; ++reg) {
      const int hh = reg & 1;
      const int d = 16 * j + 4 * t + ((reg & 2) ? 2 : 0);
      uint32_t val = 0;
      if (rvalid[hh]) {
        const uint16_t* qp = q + ((long)rrow[hh] * NH + rhead[hh]) * HD + d;
        val = pack_f16x2(bf2f(qp[0]), bf2f(qp[1]));
      }
      qa[j][reg] = val;
    }
  if (wactive) {
    for (int e = lane; e < 16 * LS; e += 32) {
      const int rr = e / LS;
      if (i0 + rr < ROWS) S[(long)(i0 + rr) * LS + e % LS] = (e % (2 + HD)) == 0 ? -INFINITY : 0.f;
    }
  }
  __syncwarp();
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

  // o fragment (n-tile n, element c of row-half hh) <-> dim 8 n + 2 t + c
  auto flush_sub = [&]() {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      // rows past the end belong to the next KV head's scratch: no memory access (all lanes still sync)
      const bool rv = i0 + g + 8 * hh < ROWS;
      float* B = rv ? Schk + (g + 8 * hh) * LS : nullptr;
      float bdummy[2 + HD];
      if (!rv) { B = bdummy; B[0] = -INFINITY; B[1] = 0.f; }
      const float ma = B[0], mb = m[hh];
      const float mm = fmaxf(ma, mb);
      float fa = 1.f, fb = 0.f;
      if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
      __syncwarp();
      if (t == 0) {
        B[0] = mm;
        B[1] = fmaf(B[1], fa, l[hh] * fb);
      }
#pragma unroll
      for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int d = 8 * n + 2 * t + c;
          B[2 + d] = fmaf(B[2 + d], fa, o[n][2 * hh + c] * fb);
        }
      __syncwarp();
      m[hh] = -INFINITY, l[hh] = 0.f;
#pragma unroll
      for (int n = 0; n < 16; ++n) o[n][2 * hh] = o[n][2 * hh + 1] = 0.f;
    }
  };
  auto fold_level = [&](float* Abase, float* Bbase, bool resetA) {
    for (int rr = 0; rr < 16; ++rr) {
      if (i0 + rr >= ROWS) break;
      float* A = Abase + rr * LS;
      float* B = Bbase + rr * LS;
      const float ma = B[0], la = B[1], mb = A[0], lb = A[1];
      const float mm = fmaxf(ma, mb);
      __syncwarp();
      if (mm != -INFINITY) {
        const float fa = ex2(ma - mm), fb = ex2(mb - mm);
        for (int d = lane; d < HD; d += 32) B[2 + d] = fmaf(B[2 + d], fa, A[2 + d] * fb);
        if (lane == 0) B[0] = mm, B[1] = fmaf(la, fa, lb * fb);
      }
      __syncwarp();
      if (resetA) {
        for (int d = lane; d < HD; d += 32) A[2 + d] = 0.f;
        if (lane == 0) A[0] = -INFINITY, A[1] = 0.f;
      }
      __syncwarp();
    }
  };

  // cooperative tile loader: thread -> (key = tid / 4, part = tid % 4)
  const int lrow = threadIdx.x >> 2, lpart = threadIdx.x & 3;
  const int ntiles = kmax_cta / TKT + 1;
  TileRaw raw;
  tile_load(X, lrow, kmax_cta, kh, lpart, raw);
  tile_store(raw, lrow, lpart, KsB[0], VsB[0]);
  __syncthreads();
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(tsm);
  for (int tt = 0; tt < ntiles; ++tt) {
    const int buf = tt & 1;
    if (tt + 1 < ntiles) tile_load(X, (tt + 1) * TKT + lrow, kmax_cta, kh, lpart, raw);
    const uint32_t kb = sbase + (uint32_t)(buf * 2 * TKT * TSTR * 2), vb = kb + (uint32_t)(TKT * TSTR * 2);
    if (MODE == 3) {
      // canonical arithmetic, software-pipelined: the scores of step st+1 are issued before the
      // softmax of step st, so the tensor cores work while the softmax runs
      auto qk = [&](int st, float (&sv)[2][4]) {
        sv[0][0] = sv[0][1] = sv[0][2] = sv[0][3] = 0.f;
        sv[1][0] = sv[1][1] = sv[1][2] = sv[1][3] = 0.f;
        const int krow = 16 * st + (lane & 7) + ((lane & 16) ? 8 : 0);
        const uint32_t kaddr = kb + (uint32_t)((krow * TSTR + ((lane & 8) ? 8 : 0)) * 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t r[4];
          ldsm_x4(r, kaddr + (uint32_t)(32 * j));
          mma16816(sv[0], qa[j], r[0], r[1]);
          mma16816(sv[1], qa[j], r[2], r[3]);
        }
      };
      float sc[2][4], sn[2][4];
      const int nst = (kmax < tt * TKT) ? 0 : min(TKT / 16, (kmax - tt * TKT) / 16 + 1);
      if (nst > 0) qk(0, sc);
#pragma unroll 1
      for (int st = 0; st < nst; ++st) {
        const int k0 = tt * TKT + 16 * st;
        if (st + 1 < nst) qk(st + 1, sn);
        if (k0 > 0 && k0 % SUB == 0) {
          flush_sub();
          if (k0 % CH == 0) fold_level(Schk, Sgrp, true);
          if (k0 % GRP == 0) fold_level(Sgrp, Stot, true);
        }
        uint32_t pa[4];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          float v4[4];
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int key = k0 + 8 * nt + 2 * t + c;
              const int dist = rpos[hh] - key;
              float b = 0.f;
              if (dist >= 0 && dist < REL) b = bf2f(bias[((long)rrow[hh] * NH + rhead[hh]) * REL + dist]);
              const float scv = fmaf(sc[nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
              v4[2 * nt + c] = (rvalid[hh] && dist >= 0) ? scv : -INFINITY;
            }
          float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
          const float mnew = fmaxf(m[hh], mx);
          float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
          if (mnew != -INFINITY) {
            alpha = ex2(m[hh] - mnew);
#pragma unroll
            for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
          }
          const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
          const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
          float rs = (f01.x + f23.x) + (f01.y + f23.y);
          rs += __shfl_xor_sync(0xffffffff, rs, 1);
          rs += __shfl_xor_sync(0xffffffff, rs, 2);
          l[hh] = fmaf(l[hh], alpha, rs);
          m[hh] = mnew;
#pragma unroll
          for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
          pa[hh] = p01;
          pa[2 + hh] = p23;
        }
        {
          const int mi = lane >> 3;
          const int vrow = 16 * st + (lane & 7) + ((mi & 1) ? 8 : 0);
          const uint32_t vaddr = vb + (uint32_t)((vrow * TSTR + ((mi >> 1) ? 8 : 0)) * 2);
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            uint32_t r[4];
            ldsm_x4_t(r, vaddr + (uint32_t)(32 * qq));
            mma16816(o[2 * qq], pa, r[0], r[1]);
            mma16816(o[2 * qq + 1], pa, r[2], r[3]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) sc[nt][e] = sn[nt][e];
      }
    } else
    if (MODE != 0) {
      const int k0t = tt * TKT;
      if (k0t <= kmax) {
        if (k0t > 0 && k0t % SUB == 0) {
          flush_sub();
          if (k0t % CH == 0) fold_level(Schk, Sgrp, true);
          if (k0t % GRP == 0) fold_level(Sgrp, Stot, true);
        }
        float s4[4][2][4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          s4[st][0][0] = s4[st][0][1] = s4[st][0][2] = s4[st][0][3] = 0.f;
          s4[st][1][0] = s4[st][1][1] = s4[st][1][2] = s4[st][1][3] = 0.f;
          const int krow = 16 * st + (lane & 7) + ((lane & 16) ? 8 : 0);
          const uint32_t kaddr = kb + (uint32_t)((krow * TSTR + ((lane & 8) ? 8 : 0)) * 2);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t r[4];
            ldsm_x4(r, kaddr + (uint32_t)(32 * j));
            mma16816(s4[st][0], qa[j], r[0], r[1]);
            mma16816(s4[st][1], qa[j], r[2], r[3]);
          }
        }
        uint32_t pa4[4][4];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          float v[16];
#pragma unroll
          for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int c = 0; c < 2; ++c) {
                const int key = k0t + 16 * st + 8 * nt + 2 * t + c;
                const int dist = rpos[hh] - key;
                float bb = 0.f;
                if (MODE == 1 && dist >= 0 && dist < REL) bb = bf2f(bias[((long)rrow[hh] * NH + rhead[hh]) * REL + dist]);
                const float sc = fmaf(s4[st][nt][2 * hh + c], INV_SQRT_HD, bb) * LOG2E;
                v[4 * st + 2 * nt + c] = (rvalid[hh] && dist >= 0) ? sc : -INFINITY;
              }
          if (MODE == 2) {
#pragma unroll
            for (int st = 0; st < 4; ++st) {
              pa4[st][hh] = pack_f16x2(v[4 * st] * 0.001f, v[4 * st + 1] * 0.001f);
              pa4[st][2 + hh] = pack_f16x2(v[4 * st + 2] * 0.001f, v[4 * st + 3] * 0.001f);
            }
          } else {
            float mx = v[0];
#pragma unroll
            for (int e = 1; e < 16; ++e) mx = fmaxf(mx, v[e]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float mnew = fmaxf(m[hh], mx);
            float alpha = 1.f;
            float rs = 0.f;
            if (mnew != -INFINITY) {
              alpha = ex2(m[hh] - mnew);
#pragma unroll
              for (int st = 0; st < 4; ++st) {
                const uint32_t p01 = pack_f16x2(ex2(v[4 * st] - mnew), ex2(v[4 * st + 1] - mnew));
                const uint32_t p23 = pack_f16x2(ex2(v[4 * st + 2] - mnew), ex2(v[4 * st + 3] - mnew));
                const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
                rs += (f01.x + f23.x) + (f01.y + f23.y);
                pa4[st][hh] = p01, pa4[st][2 + hh] = p23;
              }
            } else {
#pragma unroll
              for (int st = 0; st < 4; ++st) pa4[st][hh] = pa4[st][2 + hh] = 0u;
            }
            rs += __shfl_xor_sync(0xffffffff, rs, 1);
            rs += __shfl_xor_sync(0xffffffff, rs, 2);
            l[hh] = fmaf(l[hh], alpha, rs);
            m[hh] = mnew;
#pragma unroll
            for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
          }
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int mi = lane >> 3;
          const int vrow = 16 * st + (lane & 7) + ((mi & 1) ? 8 : 0);
          const uint32_t vaddr = vb + (uint32_t)((vrow * TSTR + ((mi >> 1) ? 8 : 0)) * 2);
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            uint32_t r[4];
            ldsm_x4_t(r, vaddr + (uint32_t)(32 * qq));
            mma16816(o[2 * qq], pa4[st], r[0], r[1]);
            mma16816(o[2 * qq + 1], pa4[st], r[2], r[3]);
          }
        }
      }
    } else
#pragma unroll 1
    for (int st = 0; st < TKT / 16; ++st) {
      const int k0 = tt * TKT + 16 * st;
      if (k0 > kmax) break;
      if (k0 > 0 && k0 % SUB == 0) {
        flush_sub();
        if (k0 % CH == 0) fold_level(Schk, Sgrp, true);
        if (k0 % GRP == 0) fold_level(Sgrp, Stot, true);
      }
      // ---- S = q K^T ----
      float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      {
        // lanes 0-7: keys 0-7, positions 0-7 | 8-15: keys 0-7, pos 8-15 | 16-23: keys 8-15, pos 0-7 | 24-31: keys 8-15, pos 8-15
        const int krow = 16 * st + (lane & 7) + ((lane & 16) ? 8 : 0);
        const uint32_t kaddr = kb + (uint32_t)((krow * TSTR + ((lane & 8) ? 8 : 0)) * 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t r[4];
          ldsm_x4(r, kaddr + (uint32_t)(32 * j));
          mma16816(s[0], qa[j], r[0], r[1]);
          mma16816(s[1], qa[j], r[2], r[3]);
        }
      }
      // ---- softmax step (identical to attn_prefill_m1) ----
      uint32_t pa[4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float v4[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int key = k0 + 8 * nt + 2 * t + c;
            const int dist = rpos[hh] - key;
            float b = 0.f;
            if (dist >= 0 && dist < REL) b = bf2f(bias[((long)rrow[hh] * NH + rhead[hh]) * REL + dist]);
            const float sc = fmaf(s[nt][2 * hh + c], INV_SQRT_HD, b) * LOG2E;
            v4[2 * nt + c] = (rvalid[hh] && dist >= 0) ? sc : -INFINITY;
          }
        float mx = fmaxf(fmaxf(v4[0], v4[1]), fmaxf(v4[2], v4[3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        const float mnew = fmaxf(m[hh], mx);
        float alpha = 1.f, p[4] = {0.f, 0.f, 0.f, 0.f};
        if (mnew != -INFINITY) {
          alpha = ex2(m[hh] - mnew);
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = ex2(v4[e] - mnew);
        }
        const uint32_t p01 = pack_f16x2(p[0], p[1]), p23 = pack_f16x2(p[2], p[3]);
        const float2 f01 = unpack_f16x2(p01), f23 = unpack_f16x2(p23);
        float rs = (f01.x + f23.x) + (f01.y + f23.y);
        rs += __shfl_xor_sync(0xffffffff, rs, 1);
        rs += __shfl_xor_sync(0xffffffff, rs, 2);
        l[hh] = fmaf(l[hh], alpha, rs);
        m[hh] = mnew;
#pragma unroll
        for (int n = 0; n < 16; ++n) o[n][2 * hh] *= alpha, o[n][2 * hh + 1] *= alpha;
        pa[hh] = p01;
        pa[2 + hh] = p23;
      }
      // ---- O += P V : ldmatrix.trans; matrix m: keys (m & 1 ? 8 : 0) + row, dims 16 qq + (m >> 1) * 8 ----
      {
        const int mi = lane >> 3;
        const int vrow = 16 * st + (lane & 7) + ((mi & 1) ? 8 : 0);
        const uint32_t vaddr = vb + (uint32_t)((vrow * TSTR + ((mi >> 1) ? 8 : 0)) * 2);
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
          uint32_t r[4];
          ldsm_x4_t(r, vaddr + (uint32_t)(32 * qq));
          mma16816(o[2 * qq], pa, r[0], r[1]);
          mma16816(o[2 * qq + 1], pa, r[2], r[3]);
        }
      }
    }
    if (tt + 1 < ntiles) tile_store(raw, lrow, lpart, KsB[buf ^ 1], VsB[buf ^ 1]);
    __syncthreads();
  }
  if (!wactive) return;
  flush_sub();
  fold_level(Schk, Sgrp, true);
  fold_level(Sgrp, Stot, false);
  for (int rr = 0; rr < 16; ++rr) {
    const int i = i0 + rr;
    if (i >= ROWS) break;
    const int r = i / 3, h = kh * 3 + i % 3;
    const float* P = Stot + (long)rr * LS;
    const float mm = P[0], ll = P[1];
    const float lse = (mm + __log2f(ll)) * 0.6931471805599453f;
    const float sk = __uint_as_float((uint32_t)sink[r * NH + h] << 16);
    const float ss = 1.f / (1.f + __expf(-(lse - sk)));
    for (int d = lane; d < HD; d += 32) {
      const float on = P[2 + d] / ll;
      const float gg = __uint_as_float((uint32_t)gate[(long)r * NH * HD + h * HD + d] << 16);
      const float sg = 1.f / (1.f + __expf(-gg));
      if (o_out) o_out[(long)r * NH * HD + h * HD + d] = on;
      core[(long)r * NH * HD + h * HD + d] = f2bf(on * sg * ss);
    }
    if (lane == 0) lse_out[r * NH + h] = lse;
  }
}

extern "C" __global__ void __launch_bounds__(256) attn_prefill_tiled_s64(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  prefill_tiled_body<1, 8>(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out);
}
extern "C" __global__ void __launch_bounds__(256) attn_prefill_tiled_pp(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  prefill_tiled_body<3, 8>(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out);
}
extern "C" __global__ void __launch_bounds__(256) attn_prefill_tiled_nosm(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  prefill_tiled_body<2, 8>(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out);
}

// canonical tiled prefill with 4 warps per CTA (64 rows, 32-key tiles): finer CTA granularity, 2 CTAs per SM
extern "C" __global__ void __launch_bounds__(128) attn_prefill_tiled4(
    Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int T,
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ sink, float* __restrict__ scratch,
    uint16_t* __restrict__ core, float* __restrict__ lse_out, float* __restrict__ o_out) {
  prefill_tiled_body<0, 4>(X, q, bias, p0, T, gate, sink, scratch, core, lse_out, o_out);
}
