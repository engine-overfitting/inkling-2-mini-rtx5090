// Wide-row pre-attention at prefill widths (task prefill-constant-part): local layers (k_pre_attn's arithmetic) and
// global layers (P.global: k_pre_attn_fast's dynamic conv, pre_attn_body's q / r with tau).
// Requires engine_kernels.cu's helpers (bf16, b2f, f2b, to_e4m3, RowSrc, RowDst, dst_row, store_e) and decode_kernels.cu's
// PreAttn layout (repeated below under a guard when decode_kernels.cu is not in the same unit).
//
// Same arithmetic as decode_kernels.cu's k_pre_attn (pre_attn_body, P.global == 0) element by element, so the outputs are
// bit-identical (checked by test_pre_attn.cu). What changes is the work layout:
//   k_pre_attn:      grid (T, 64) x 128 threads, one (row, unit) per CTA: 131k CTAs at T = 2048, 625 us measured.
//   k_pre_attn_wide: grid (ceil(T / 16), 43) x 128 threads; a CTA does 16 rows of one unit, 4 rows per step with the
//                    4 block reductions sharing one pair of barriers; the 24 r heads (16 dims each) are packed 8 per CTA.
//   units 0-7 K heads, 8-15 V heads, 16-39 q heads, 40-42 r heads 8g .. 8g + 7.
#ifndef PRE_ATTN_WIDE_CUH
#define PRE_ATTN_WIDE_CUH

#ifndef HAVE_PREATTN_STRUCT
struct PreAttn {
  const bf16 *ck, *cv;
  const bf16 *xk, *xv;
  const bf16 *kproj, *vproj;
  const bf16 *kconv, *vconv;
  const bf16 *qraw, *rraw, *qscale, *rscale;
  bf16 *kout, *vout, *q, *rq;
  long n0;
  int global;
  float conv_scale, clip, eps, qclip, rclip;
};
#endif

#define PW_ROWS 16  // rows per CTA
#define PW_STEP 4   // rows per reduction step

// NVFP4 row store (decode_kernels.cu store_nvfp4_row, same arithmetic)
__device__ __forceinline__ void pw_store_nvfp4_row(uint8_t* row, int h, int d, float x) {
  float a = fabsf(x);
#pragma unroll
  for (int o = 8; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
  __nv_fp8_e4m3 s8v(to_e4m3(__fdiv_rn(a, 6.0f)));
  const uint8_t s8 = s8v.__x;
  __nv_fp8_e4m3 sv;
  sv.__x = s8;
  const float sf = float(sv);
  uint32_t code = 0;
  if (sf != 0.0f) {
    const float y = __fdiv_rn(x, sf);
    uint16_t c2;
    asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n cvt.u16.u8 %0, q;\n}" : "=h"(c2) : "f"(0.0f), "f"(y));
    code = c2 & 0xf;
    if ((code & 7) == 0) code = 0;
  }
  const uint32_t other = __shfl_xor_sync(0xffffffff, code, 1);
  if ((d & 1) == 0) row[h * 64 + d / 2] = (uint8_t)(code | (other << 4));
  if ((d & 15) == 0) row[512 + h * 8 + d / 16] = s8;
}

// PW_STEP independent 128-thread sums with sum128's order: warp xor tree, then ((w0 + w1) + w2) + w3.
__device__ __forceinline__ void pw_sum128x(float (&v)[PW_STEP], float (*sh)[4]) {
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int j = 0; j < PW_STEP; ++j) v[j] += __shfl_xor_sync(0xffffffff, v[j], o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0)
#pragma unroll
    for (int j = 0; j < PW_STEP; ++j) sh[j][threadIdx.x >> 5] = v[j];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < PW_STEP; ++j) v[j] = ((sh[j][0] + sh[j][1]) + sh[j][2]) + sh[j][3];
}

// global layers: y = bf16(y) * tau(position), pre_attn_body's arithmetic; local layers: y
__device__ __forceinline__ float pw_tau(const PreAttn& P, int t, float y) {
  if (!P.global) return y;
  const float pos1 = (float)(P.n0 + t + 1);
  const float ratio = fmaxf(__fmul_rn(pos1, 1.0f / 8192.0f), 1.0f);
  const float tau = __fadd_rn(1.0f, __fmul_rn(0.1f, logf(ratio)));
  return __fmul_rn(b2f(f2b(y)), tau);
}

extern "C" __global__ void __launch_bounds__(128) k_pre_attn_wide(PreAttn P, RowSrc hk, RowSrc hv, RowDst kd, RowDst vd, int T) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  __shared__ float sh[PW_STEP][4];
  const int u = blockIdx.y, d = threadIdx.x;
  const int t0 = blockIdx.x * PW_ROWS;
  if (u < 16 && P.global) {
    // global layers: k_pre_attn_fast's dynamic conv (its exact instruction order per row); the 4 x 2304 tap
    // projection weights of this head are loaded once per CTA instead of once per row
    const bool isv = u >= 8;
    const int h = u & 7, c = h * 128 + d;
    const bf16* pr = (isv ? P.vproj : P.kproj) + (long)h * 4 * 2304;
    uint32_t wp[4][9];
#pragma unroll
    for (int l = 0; l < 4; ++l)
#pragma unroll
      for (int q = 0; q < 9; ++q) wp[l][q] = *reinterpret_cast<const uint32_t*>(pr + (long)l * 2304 + q * 256 + 2 * d);
    const bf16* x = isv ? P.cv : P.ck;
    const RowSrc& hist = isv ? hv : hk;
    const bf16* sw = isv ? P.vconv : P.kconv;
    float swv[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) swv[l] = b2f(sw[l * 1024 + c]);
    const RowDst& dst = isv ? vd : kd;
    const int lane = d & 31, warp = d >> 5;
    __shared__ float sg[4][4];
    for (int t = t0; t < t0 + PW_ROWS && t < T; ++t) {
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
      __syncthreads();  // sg reuse across rows
#pragma unroll
      for (int l = 0; l < 4; ++l) {
#pragma unroll
        for (int o = 16; o; o >>= 1) part[l] += __shfl_xor_sync(0xffffffff, part[l], o);
        if (lane == 0) sg[warp][l] = part[l];
      }
      __syncthreads();
      float dyn[4];
#pragma unroll
      for (int l = 0; l < 4; ++l) dyn[l] = b2f(f2b(((sg[0][l] + sg[1][l]) + sg[2][l]) + sg[3][l]));
      const long p = hist.n0 + t;
      float acc = 0.0f;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const long q = p - l;
        float v;
        if (q < 0) v = 0.0f;
        else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * 1024 + c]);
        else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
        const float tap = __fadd_rn(swv[l], dyn[l]);
        acc = l == 0 ? __fmul_rn(v, tap) : fmaf(v, tap, acc);
      }
      const float y = b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * 1024 + c])), P.conv_scale)));
      float ss = y * y;
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
      __syncthreads();
      if (lane == 0) sg[warp][0] = ss;
      __syncthreads();
      ss = ((sg[0][0] + sg[1][0]) + sg[2][0]) + sg[3][0];
      float o;
      if (isv) o = __fmul_rn(y, rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.0f), P.eps)));
      else {
        const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
        o = __fmul_rn(y, fminf(__fdiv_rn(P.clip, __fadd_rn(norm, 1e-6f)), 1.0f));
      }
      const bf16 ob = f2b(o);
      (isv ? P.vout : P.kout)[(long)t * 1024 + c] = ob;
      uint8_t* row = dst_row(dst, dst.n0 + t);
      if (dst.dtype == 2) pw_store_nvfp4_row(row, h, d, b2f(ob));
      else store_e(row, c, b2f(ob), dst.dtype);
    }
  } else if (u < 16) {
    const bool isv = u >= 8;
    const int h = u & 7, c = h * 128 + d;
    const bf16* x = isv ? P.cv : P.ck;
    const RowSrc& hist = isv ? hv : hk;
    const bf16* cw = isv ? P.vconv : P.kconv;
    float w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = b2f(cw[c * 4 + k]);
    const RowDst& dst = isv ? vd : kd;
    for (int rb = 0; rb < PW_ROWS; rb += PW_STEP) {
      float y[PW_STEP], s[PW_STEP];
#pragma unroll
      for (int j = 0; j < PW_STEP; ++j) {
        const int t = t0 + rb + j;
        y[j] = 0.0f;
        if (t < T) {
          const long p = hist.n0 + t;
          float acc = 0.0f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const long q = p - 3 + k;
            float v;
            if (q < 0) v = 0.0f;
            else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * 1024 + c]);
            else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
            acc = fmaf(v, w[k], acc);
          }
          y[j] = b2f(f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * 1024 + c])), P.conv_scale)));
        }
        s[j] = y[j] * y[j];
      }
      pw_sum128x(s, sh);
#pragma unroll
      for (int j = 0; j < PW_STEP; ++j) {
        const int t = t0 + rb + j;
        if (t >= T) continue;  // uniform over the CTA
        const float ss = s[j];
        float o;
        if (isv) o = __fmul_rn(y[j], rsqrtf(__fadd_rn(__fdiv_rn(ss, 128.0f), P.eps)));
        else {
          const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
          o = __fmul_rn(y[j], fminf(__fdiv_rn(P.clip, __fadd_rn(norm, 1e-6f)), 1.0f));
        }
        const bf16 ob = f2b(o);
        (isv ? P.vout : P.kout)[(long)t * 1024 + c] = ob;
        uint8_t* row = dst_row(dst, dst.n0 + t);
        if (dst.dtype == 2) pw_store_nvfp4_row(row, h, d, b2f(ob));
        else store_e(row, c, b2f(ob), dst.dtype);
      }
    }
  } else if (u < 40) {
    const int h = u - 16;
    const float sc = b2f(P.qscale[h * 128 + d]);
    for (int rb = 0; rb < PW_ROWS; rb += PW_STEP) {
      float xv[PW_STEP], s[PW_STEP];
#pragma unroll
      for (int j = 0; j < PW_STEP; ++j) {
        const int t = t0 + rb + j;
        const float raw = t < T ? b2f(P.qraw[(long)t * 3072 + h * 128 + d]) : 0.0f;
        xv[j] = __fmul_rn(raw, sc);
        s[j] = xv[j] * xv[j];
      }
      pw_sum128x(s, sh);
#pragma unroll
      for (int j = 0; j < PW_STEP; ++j) {
        const int t = t0 + rb + j;
        if (t >= T) continue;
        const float ss = s[j];
        const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
        const float f = fminf(__fdiv_rn(P.qclip, __fadd_rn(norm, 1e-6f)), 1.0f);
        P.q[(long)t * 3072 + h * 128 + d] = f2b(pw_tau(P, t, __fmul_rn(xv[j], f)));
      }
    }
  } else {
    // 8 r heads per CTA, 16 lanes each (half a warp): sum128 over a head's 16 active lanes is this 16-lane tree
    // (its first xor step and the three warp partials only add exact zeros)
    const int h = (u - 40) * 8 + (d >> 4), dd = d & 15;
    const float sc = b2f(P.rscale[h * 16 + dd]);
    for (int t = t0; t < t0 + PW_ROWS && t < T; ++t) {
      const float x = __fmul_rn(b2f(P.rraw[(long)t * 384 + h * 16 + dd]), sc);
      float ss = x * x;
#pragma unroll
      for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
      const float norm = ss > 0.0f ? __fmul_rn(ss, rsqrtf(ss)) : 0.0f;
      const float f = fminf(__fdiv_rn(P.rclip, __fadd_rn(norm, 1e-6f)), 1.0f);
      P.rq[(long)t * 384 + h * 16 + dd] = f2b(pw_tau(P, t, __fmul_rn(x, f)));
    }
  }
}
#endif
