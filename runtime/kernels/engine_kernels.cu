// Engine forward v0 kernels (task engine-forward). Correctness first:
//  - every reduction (GEMM/GEMV, norms, attn_res, attention, softmax) accumulates in fp64 and is
//    rounded once, at exactly the points where the reference forward (serving-engine/inkling/
//    reference/model.py) rounds; products of bf16 / e2m1 / e4m3 values are exact in fp64, so the
//    result does not depend on the summation order: every row computes to the same bits alone, in
//    any batch, in decode and in prefill (architecture.md §6.1b), and equals the reference's bits
//    except where two fp64 sums round differently (rare, reported);
//  - elementwise fp32 math uses explicit _rn intrinsics (no contraction into FMA) and the CUDA math
//    functions PyTorch calls (expf, tanhf, logf, log1pf, rsqrtf), so it matches torch bit for bit.
// fp64 is slow on this card (1/64 rate): v0 is the bit-exact baseline, not the fast path.
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define DEV __device__ __forceinline__
typedef __nv_bfloat16 bf16;

DEV float b2f(bf16 x) { return __bfloat162float(x); }
DEV bf16 f2b(float x) { return __float2bfloat16_rn(x); }
// torch: double -> bf16 goes through float (c10::BFloat16(float(x)))
DEV bf16 d2b(double x) { return __float2bfloat16_rn(__double2float_rn(x)); }
DEV float sigmoidf_t(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }

DEV double warp_sum_d(double v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
// fixed-shape block reduction (sum or max) of doubles; blockDim.x multiple of 32, <= 1024
DEV double block_sum_d(double v, double* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum_d(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  double r = lane < nw ? red[lane] : 0.0;
  r = warp_sum_d(r);
  __syncthreads();
  return r;
}
DEV double block_max_d(double v, double* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffff, v, o));
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  double r = lane < nw ? red[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o; o >>= 1) r = fmax(r, __shfl_xor_sync(0xffffffff, r, o));
  __syncthreads();
  return r;
}

// ------------------------------------------------------------------------------------------------
// rows: rms_norm(x, w, eps) -> bf16.  x bf16 (in_f32 = 0) or fp32 (1); w bf16 or null.
// rstd = rsqrt(fp32(sum x^2 in fp64) / D + eps); y = (x * rstd) * w
// ------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) e_rmsnorm(const void* __restrict__ x, int in_f32, long x_stride,
                                                           const bf16* __restrict__ w, float eps, bf16* __restrict__ out,
                                                           long out_stride, int D) {
  __shared__ double red[32];
  const long r = blockIdx.x;
  const float* xf = reinterpret_cast<const float*>(x) + r * x_stride;
  const bf16* xb = reinterpret_cast<const bf16*>(x) + r * x_stride;
  double ss = 0.0;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const double v = in_f32 ? (double)xf[i] : (double)b2f(xb[i]);
    ss += v * v;
  }
  ss = block_sum_d(ss, red);
  const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(__double2float_rn(ss), (float)D), eps));
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = in_f32 ? xf[i] : b2f(xb[i]);
    float y = __fmul_rn(v, rstd);
    if (w) y = __fmul_rn(y, b2f(w[i]));
    out[r * out_stride + i] = f2b(y);
  }
}

// ------------------------------------------------------------------------------------------------
// linear: out[t, n] = sum_k x[t, k] * W[n, k], fp64, rounded once to bf16 (out_mode 0, via fp32 as
// torch does) or fp32 (1). One warp per output row n and up to 8 tokens; lanes stride k.
// ------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) e_linear(const bf16* __restrict__ x, long x_stride,
                                                          const bf16* __restrict__ W, int N, int K, int T,
                                                          void* __restrict__ out, long out_stride, int out_mode) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int t0 = blockIdx.y * 8;
  if (n >= N) return;
  const bf16* w = W + (long)n * K;
  double acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.0;
  const int tn = min(8, T - t0);
  for (int k = lane; k < K; k += 32) {
    const double wv = (double)b2f(w[k]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (j < tn) acc[j] += wv * (double)b2f(x[(long)(t0 + j) * x_stride + k]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j >= tn) break;
    const double s = warp_sum_d(acc[j]);
    if (lane == 0) {
      const long o = (long)(t0 + j) * out_stride + n;
      if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = d2b(s);
      else reinterpret_cast<float*>(out)[o] = __double2float_rn(s);
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Row sources for convs and attention: a row at absolute position p comes from the chunk buffer
// (p >= n0 and the chunk is staged / given), from the ring slot p % cap, or is zero (p < 0).
// ------------------------------------------------------------------------------------------------
struct RowSrc {
  const uint8_t* ring;   // this stream's ring base
  const uint8_t* chunk;  // rows of positions [n0, n0 + T) (may be null: then the ring holds them)
  long n0;
  int cap;
  int row_bytes;         // bytes per row in ring and chunk
  int chunk_stride;      // bytes between consecutive chunk rows
  int dtype;             // 0 fp8 e4m3, 1 bf16 (ring and chunk)
};
DEV const uint8_t* row_at(const RowSrc& s, long p) {
  if (p >= s.n0 && s.chunk) return s.chunk + (p - s.n0) * (long)s.chunk_stride;
  return s.ring + (p % s.cap) * (long)s.row_bytes;
}
DEV float load_e(const uint8_t* row, int i, int dtype) {
  if (dtype == 1) return b2f(reinterpret_cast<const bf16*>(row)[i]);
  __nv_fp8_e4m3 v;
  v.__x = row[i];
  return float(v);
}

// static conv: y[t, c] = ((sum_k fma(x[t-3+k, c], w[c, k], acc)) + x[t, c]) * 5^-1/2 -> bf16
// x: this call's inputs [T, C] bf16; history from `hist` (positions < n0), zero before 0.
extern "C" __global__ void e_static_conv(const bf16* __restrict__ x, RowSrc hist, const bf16* __restrict__ w, int C,
                                         int T, float scale, bf16* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= C) return;
  const long p = hist.n0 + t;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const long q = p - 3 + k;
    float v;
    if (q < 0) v = 0.0f;
    else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * C + c]);
    else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
    acc = fmaf(v, b2f(w[c * 4 + k]), acc);
  }
  out[(long)t * C + c] = f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * C + c])), scale));
}

// dynamic conv (global layers): tap_l = static_w[l, c] + dyn[t, head(c) * 4 + l];
// acc = x[t] * tap_0; acc = fma(x[t - l], tap_l, acc) for l = 1..3; y = (acc + x[t]) * 9^-1/2
extern "C" __global__ void e_dynamic_conv(const bf16* __restrict__ x, RowSrc hist, const bf16* __restrict__ static_w,
                                          const bf16* __restrict__ dyn, int C, int T, float scale, bf16* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= C) return;
  const long p = hist.n0 + t;
  const int h = c / 128;
  float acc = 0.0f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const long q = p - l;
    float v;
    if (q < 0) v = 0.0f;
    else if (q >= hist.n0) v = b2f(x[(q - hist.n0) * C + c]);
    else v = b2f(reinterpret_cast<const bf16*>(hist.ring + (q % hist.cap) * (long)hist.row_bytes)[c]);
    const float tap = __fadd_rn(b2f(static_w[l * C + c]), b2f(dyn[(long)t * 32 + h * 4 + l]));
    acc = l == 0 ? __fmul_rn(v, tap) : fmaf(v, tap, acc);
  }
  out[(long)t * C + c] = f2b(__fmul_rn(__fadd_rn(acc, b2f(x[(long)t * C + c])), scale));
}

// ------------------------------------------------------------------------------------------------
// K: L2 clip per head (22.627417); V: RMS norm per head without weight. Input yk / yv [T, 8, 128]
// bf16; writes the bf16 results to kout / vout (scratch, [T, 1024]); e_store_kv then writes them
// into the state. One block of 128 threads per (t, head, k|v).
// ------------------------------------------------------------------------------------------------
struct RowDst {
  uint8_t* ring;    // ring base (positions in place: slot p % cap) or extent table walk (global)
  uint8_t* chunk;   // staging rows for positions [n0, n0 + T) (null: write into the ring)
  const uint64_t* extents;  // global: device table of extent bases (null for rings)
  long n0;
  long plane_off;   // global: byte offset of this stream's plane inside an extent
  int cap;          // ring capacity, or E for extents
  int row_bytes;
  int chunk_stride;
  int dtype;
};
DEV uint8_t* dst_row(const RowDst& d, long p) {
  if (d.extents) return reinterpret_cast<uint8_t*>(d.extents[p / d.cap]) + d.plane_off + (p % d.cap) * (long)d.row_bytes;
  if (d.chunk) return d.chunk + (p - d.n0) * (long)d.chunk_stride;
  return d.ring + (p % d.cap) * (long)d.row_bytes;
}
DEV void store_e(uint8_t* row, int i, float v, int dtype) {
  if (dtype == 1) reinterpret_cast<bf16*>(row)[i] = f2b(v);
  else row[i] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

extern "C" __global__ void __launch_bounds__(128) e_kv_post(const bf16* __restrict__ yk, const bf16* __restrict__ yv,
                                                           bf16* __restrict__ kout, bf16* __restrict__ vout, float clip,
                                                           float eps) {
  __shared__ double red[32];
  const int t = blockIdx.x, h = blockIdx.y, isv = blockIdx.z, d = threadIdx.x;
  const long i = (long)t * 1024 + h * 128 + d;
  const float x = b2f((isv ? yv : yk)[i]);
  const double ss = block_sum_d((double)x * (double)x, red);
  const float ssf = __double2float_rn(ss);
  float y;
  if (isv) {
    y = __fmul_rn(x, rsqrtf(__fadd_rn(__fdiv_rn(ssf, 128.0f), eps)));
  } else {
    const float norm = ssf > 0.0f ? __fmul_rn(ssf, rsqrtf(ssf)) : 0.0f;
    const float s = fminf(__fdiv_rn(clip, __fadd_rn(norm, 1e-6f)), 1.0f);
    y = __fmul_rn(x, s);
  }
  (isv ? vout : kout)[i] = f2b(y);
}

// write the K / V rows of this call (bf16 scratch [T, 1024]) into the state (extent rows, ring
// slots or chunk staging), converting to the destination dtype
extern "C" __global__ void e_store_kv(const bf16* __restrict__ k, const bf16* __restrict__ v, RowDst kd, RowDst vd, int T) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)T * 1024) return;
  const long t = i / 1024;
  const int c = i % 1024;
  store_e(dst_row(kd, kd.n0 + t), c, b2f(k[i]), kd.dtype);
  store_e(dst_row(vd, vd.n0 + t), c, b2f(v[i]), vd.dtype);
}

// q / r post: x = clip(raw * scale) per head (q: 128 dims, clip 22.63; r: 16 dims, clip 8);
// global layers: bf16 round, then * tau. Block per (t, head, q|r) with 128 threads.
extern "C" __global__ void __launch_bounds__(128) e_qr_post(const bf16* __restrict__ qraw, const bf16* __restrict__ rraw,
                                                           const bf16* __restrict__ qscale, const bf16* __restrict__ rscale,
                                                           long n0, int global, float qclip, float rclip,
                                                           bf16* __restrict__ qout, bf16* __restrict__ rout) {
  __shared__ double red[32];
  const int t = blockIdx.x, h = blockIdx.y, isr = blockIdx.z, d = threadIdx.x;
  const int dim = isr ? 16 : 128;
  const bool act = d < dim;
  const long i = (long)t * 24 * dim + h * dim + d;
  const float raw = act ? b2f((isr ? rraw : qraw)[i]) : 0.0f;
  const float sc = act ? b2f((isr ? rscale : qscale)[h * dim + d]) : 0.0f;
  const float x = __fmul_rn(raw, sc);
  const double ss = block_sum_d(act ? (double)x * (double)x : 0.0, red);
  const float ssf = __double2float_rn(ss);
  const float norm = ssf > 0.0f ? __fmul_rn(ssf, rsqrtf(ssf)) : 0.0f;
  const float s = fminf(__fdiv_rn(isr ? rclip : qclip, __fadd_rn(norm, 1e-6f)), 1.0f);
  float y = __fmul_rn(x, s);
  if (global) {
    const float pos1 = (float)(n0 + t + 1);
    const float ratio = fmaxf(__fmul_rn(pos1, 1.0f / 8192.0f), 1.0f);
    const float tau = __fadd_rn(1.0f, __fmul_rn(0.1f, logf(ratio)));
    y = __fmul_rn(b2f(f2b(y)), tau);
  }
  if (act) (isr ? rout : qout)[i] = f2b(y);
}

// ------------------------------------------------------------------------------------------------
// attention, fp64: one block (128 threads) per (query t, head h). Keys [lo, x]; score =
// (q . k) * 128^-1/2 + bf16(r . rel_proj[:, dist]) (dist < 1024; 0 beyond on global layers);
// local layers see dist < 1024 only. lse = max + log(sum exp(s - max)); p = exp(s - max) / sum;
// o = sum p v (increasing positions). Scores go to `sbuf` (fp64, [Tq][24][max_keys]).
// ------------------------------------------------------------------------------------------------
struct KSrc {
  RowSrc k, v;              // local: ring + chunk
  const uint64_t* extents;  // global: extent table (k / v planes at k_plane / v_plane)
  long k_plane, v_plane;
  int E;
  int row_bytes;
  int dtype_global;         // extents' element type (0 fp8, 1 bf16); per-extent dtype is uniform in v0
};
DEV const uint8_t* key_row_g(const KSrc& s, long p, bool v) {
  return reinterpret_cast<const uint8_t*>(s.extents[p / s.E]) + (v ? s.v_plane : s.k_plane) + (p % s.E) * (long)s.row_bytes;
}

extern "C" __global__ void __launch_bounds__(128) e_attention(const bf16* __restrict__ q, const bf16* __restrict__ rq,
                                                             const bf16* __restrict__ rel_proj, KSrc src, int global,
                                                             long n0, int t_base, long max_keys, double* __restrict__ sbuf,
                                                             float* __restrict__ o_out, float* __restrict__ lse_out) {
  __shared__ double red[32];
  __shared__ double qs[128];
  __shared__ double rs[16];
  const int tl = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int t = t_base + tl;
  const long x = n0 + t;
  const long lo = global ? 0 : (x - 1023 > 0 ? x - 1023 : 0);
  const int kvh = h / 3;
  qs[d] = (double)b2f(q[((long)t * 24 + h) * 128 + d]);
  if (d < 16) rs[d] = (double)b2f(rq[((long)t * 24 + h) * 16 + d]);
  __syncthreads();
  double* S = sbuf + ((long)tl * 24 + h) * max_keys;
  const int dt = global ? src.dtype_global : src.k.dtype;
  double mx = -INFINITY;
  for (long p = lo + ((d - lo % 128 + 128) % 128); p <= x; p += 128) {  // thread = p mod 128
    const uint8_t* kr = global ? key_row_g(src, p, false) : row_at(src.k, p);
    double dot = 0.0;
    for (int j = 0; j < 128; ++j) dot += qs[j] * (double)load_e(kr, kvh * 128 + j, dt);
    double s = __dmul_rn(dot, 0.08838834764831845);
    const long dist = x - p;
    if (dist < 1024) {
      double b = 0.0;
      for (int r = 0; r < 16; ++r) b += rs[r] * (double)b2f(rel_proj[r * 1024 + dist]);
      s = __dadd_rn(s, (double)b2f(d2b(b)));
    }
    S[p - lo] = s;
    mx = fmax(mx, s);
  }
  mx = block_max_d(mx, red);
  double sum = 0.0;
  for (long p = lo + ((d - lo % 128 + 128) % 128); p <= x; p += 128) sum += exp(S[p - lo] - mx);
  sum = block_sum_d(sum, red);
  for (long p = lo + ((d - lo % 128 + 128) % 128); p <= x; p += 128) S[p - lo] = exp(S[p - lo] - mx) / sum;
  __syncthreads();
  double acc = 0.0;
  for (long p = lo; p <= x; ++p) {
    const uint8_t* vr = global ? key_row_g(src, p, true) : row_at(src.v, p);
    acc += S[p - lo] * (double)load_e(vr, kvh * 128 + d, dt);
  }
  o_out[((long)t * 24 + h) * 128 + d] = __double2float_rn(acc);
  if (d == 0) lse_out[(long)t * 24 + h] = __double2float_rn(mx + log(sum));
}

// core = bf16((o * sigmoid(gate)) * sigmoid(lse - sink))
extern "C" __global__ void e_attn_gate(const float* __restrict__ o, const float* __restrict__ lse,
                                       const bf16* __restrict__ gate, const bf16* __restrict__ sink, int T,
                                       bf16* __restrict__ core) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)T * 3072) return;
  const long t = i / 3072;
  const int h = (i % 3072) / 128;
  const float sg = sigmoidf_t(b2f(gate[i]));
  const float ss = sigmoidf_t(__fsub_rn(lse[t * 24 + h], b2f(sink[t * 24 + h])));
  core[i] = f2b(__fmul_rn(__fmul_rn(o[i], sg), ss));
}

// ------------------------------------------------------------------------------------------------
// attn_res over the block stack (one block of 256 threads per token).
// sources: nb bf16 blocks (ptrs[0..nb)), then tail = last (+ addend) in fp32.
// Q queries (fp32, pre-scaled). out: fp32 [Q][T][D] (norm == null) or bf16 rms_norm(mix, norm[q]).
// ------------------------------------------------------------------------------------------------
struct ResSrc {
  const bf16* blocks[8];
  int nb;
  const bf16* last;
  const bf16* addend;  // may be null
  long stride;         // elements between tokens in every source
};
extern "C" __global__ void __launch_bounds__(256) e_attn_res(ResSrc src, const float* __restrict__ queries, int Q, int T,
                                                            const bf16* __restrict__ norm, float norm_eps, float eps,
                                                            void* __restrict__ out) {
  __shared__ double red[32];
  __shared__ float rstd_s[9];
  __shared__ float w_s[4][9];
  const int t = blockIdx.x;
  const int N = src.nb + 1;
  const int D = 2304;
  float xv[9][9];  // [source][element] - 9 elements per thread, 9 sources max
  for (int n = 0; n < N; ++n) {
    double ss = 0.0;
    for (int j = 0; j < 9; ++j) {
      const int i = threadIdx.x + 256 * j;
      float v;
      if (n < src.nb) v = b2f(src.blocks[n][(long)t * src.stride + i]);
      else {
        v = b2f(src.last[(long)t * src.stride + i]);
        if (src.addend) v = __fadd_rn(v, b2f(src.addend[(long)t * src.stride + i]));
      }
      xv[n][j] = v;
      ss += (double)v * (double)v;
    }
    ss = block_sum_d(ss, red);
    if (threadIdx.x == 0) rstd_s[n] = rsqrtf(__fadd_rn(__fdiv_rn(__double2float_rn(ss), (float)D), eps));
  }
  __syncthreads();
  for (int qi = 0; qi < Q; ++qi) {
    const float* qv = queries + (long)qi * D;
    float logit[9];
    for (int n = 0; n < N; ++n) {
      double dot = 0.0;
      for (int j = 0; j < 9; ++j) dot += (double)qv[threadIdx.x + 256 * j] * (double)xv[n][j];
      dot = block_sum_d(dot, red);
      logit[n] = __fmul_rn(__double2float_rn(dot), rstd_s[n]);
    }
    if (threadIdx.x == 0) {
      double m = -INFINITY;
      for (int n = 0; n < N; ++n) m = fmax(m, (double)logit[n]);
      double e[9], s = 0.0;
      for (int n = 0; n < N; ++n) {
        e[n] = exp((double)logit[n] - m);
        s += e[n];
      }
      for (int n = 0; n < N; ++n) w_s[qi & 3][n] = __fmul_rn(__double2float_rn(e[n] / s), rstd_s[n]);
    }
    __syncthreads();
    float mix[9];
    double ss = 0.0;
    for (int j = 0; j < 9; ++j) {
      double a = 0.0;
      for (int n = 0; n < N; ++n) a += (double)w_s[qi & 3][n] * (double)xv[n][j];
      mix[j] = __double2float_rn(a);
      ss += (double)mix[j] * (double)mix[j];
    }
    if (!norm) {
      float* o = reinterpret_cast<float*>(out) + ((long)qi * T + t) * D;
      for (int j = 0; j < 9; ++j) o[threadIdx.x + 256 * j] = mix[j];
    } else {
      ss = block_sum_d(ss, red);
      const float r = rsqrtf(__fadd_rn(__fdiv_rn(__double2float_rn(ss), (float)D), norm_eps));
      bf16* o = reinterpret_cast<bf16*>(out) + ((long)qi * T + t) * D;
      for (int j = 0; j < 9; ++j) {
        const int i = threadIdx.x + 256 * j;
        o[i] = f2b(__fmul_rn(__fmul_rn(mix[j], r), b2f(norm[(long)qi * D + i])));
      }
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------------
// loop controller: x = (1 - tanh(f)) * dest + tanh(g) * msg (fp32), written fp32 [T, D]
// ------------------------------------------------------------------------------------------------
extern "C" __global__ void e_blend_mix(const float* __restrict__ dest, const float* __restrict__ msg,
                                       const float* __restrict__ g, const float* __restrict__ f, long n,
                                       float* __restrict__ out) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f[i])), dest[i]), __fmul_rn(tanhf(g[i]), msg[i]));
}

// ------------------------------------------------------------------------------------------------
// router: select = sigmoid(logit) + bias; top-8 (stable descending: ties to the lower index);
// log_p = min(x, 0) - log1p(exp(-|x|)); gamma = exp(log_p - lse(log_p)) * route_scale
// ------------------------------------------------------------------------------------------------
extern "C" __global__ void e_route(const float* __restrict__ logits, const float* __restrict__ bias, int T,
                                   float route_scale, int* __restrict__ ids, float* __restrict__ gammas) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const float* l = logits + (long)t * 128;
  float sel[128];
  for (int e = 0; e < 128; ++e) sel[e] = __fadd_rn(sigmoidf_t(l[e]), bias[e]);
  bool used[128];
  for (int e = 0; e < 128; ++e) used[e] = false;
  float lp[8];
  for (int k = 0; k < 8; ++k) {
    int best = -1;
    for (int e = 0; e < 128; ++e)
      if (!used[e] && (best < 0 || sel[e] > sel[best])) best = e;
    used[best] = true;
    ids[t * 8 + k] = best;
    const float x = l[best];
    lp[k] = __fsub_rn(fminf(x, 0.0f), log1pf(expf(-fabsf(x))));
  }
  double m = -INFINITY;
  for (int k = 0; k < 8; ++k) m = fmax(m, (double)lp[k]);
  double s = 0.0;
  for (int k = 0; k < 8; ++k) s += exp((double)lp[k] - m);
  const float lse = __double2float_rn(log(s) + m);
  for (int k = 0; k < 8; ++k) gammas[t * 8 + k] = __fmul_rn(expf(__fsub_rn(lp[k], lse)), route_scale);
}

// ------------------------------------------------------------------------------------------------
// activation quantizers (one block of 128 threads per row)
// ------------------------------------------------------------------------------------------------
DEV float e2m1_round(float x) {
  const float a = fabsf(x);
  float v = a <= 0.25f ? 0.0f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.0f : a < 1.75f ? 1.5f
          : a <= 2.5f ? 2.0f : a < 3.5f ? 3.0f : a <= 5.0f ? 4.0f : 6.0f;
  return signbit(x) ? -v : v;
}
DEV float to_e4m3(float x) {
  __nv_fp8_e4m3 v(x);  // round to nearest even, saturating to finite (inputs are clamped to 448)
  return float(v);
}
DEV float block_max_f(float v, float* redf) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  __syncthreads();
  if (lane == 0) redf[warp] = v;
  __syncthreads();
  float r = lane < nw ? redf[lane] : 0.0f;
#pragma unroll
  for (int o = 16; o; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffff, r, o));
  __syncthreads();
  return r;
}

// NVFP4 four-over-six: rows of x (bf16 [R, K], row r taken from x[src_row(r)]); out a bf16 [R, K]
// (e2m1 value * e4m3 block scale, exact) and amax fp32 [R]. `rep` repeats each source row (row r
// reads x row r / rep), as the reference's repeat_interleave.
extern "C" __global__ void __launch_bounds__(128) e_quant_nvfp4(const bf16* __restrict__ x, int K, int rep,
                                                               bf16* __restrict__ a, float* __restrict__ amax_out) {
  __shared__ float redf[32];
  const long r = blockIdx.x;
  const bf16* xr = x + (r / rep) * K;
  float am = 0.0f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) am = fmaxf(am, fabsf(b2f(xr[i])));
  am = block_max_f(am, redf);
  const float enc = fminf(__fdiv_rn(1536.0f, am), 3.4028234663852886e38f);
  const float dec = __fdiv_rn(1.0f, enc);
  const float outer = __fmul_rn(am, (float)(1.0 / 1536.0));
  const float e6 = __fmul_rn(enc, (float)(1.0 / 6.0));
  const float e4 = __fmul_rn(enc, 0.25f);
  for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
    float v[16];
    float bm = 0.0f;
    for (int j = 0; j < 16; ++j) {
      v[j] = b2f(xr[b * 16 + j]);
      bm = fmaxf(bm, fabsf(v[j]));
    }
    const float s6 = to_e4m3(fminf(__fmul_rn(bm, e6), 448.0f));
    const float s4 = to_e4m3(fminf(__fmul_rn(bm, e4), 448.0f));
    const float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(s6, dec)), 3.4028234663852886e38f);
    const float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(s4, dec)), 3.4028234663852886e38f);
    float q6[16], q4[16], err6[16], err4[16];
    for (int j = 0; j < 16; ++j) {
      q6[j] = e2m1_round(__fmul_rn(v[j], inv6));
      q4[j] = e2m1_round(__fmul_rn(v[j], inv4));
      err6[j] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q6[j], s6), outer), v[j]));
      err4[j] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(q4[j], s4), outer), v[j]));
    }
    for (int w = 16; w > 1; w >>= 1)
      for (int j = 0; j < w / 2; ++j) {
        err6[j] = __fadd_rn(err6[2 * j], err6[2 * j + 1]);
        err4[j] = __fadd_rn(err4[2 * j], err4[2 * j + 1]);
      }
    const bool c4 = err4[0] < err6[0];
    for (int j = 0; j < 16; ++j) a[r * K + b * 16 + j] = f2b(c4 ? __fmul_rn(q4[j], s4) : __fmul_rn(q6[j], s6));
  }
  if (threadIdx.x == 0) amax_out[r] = am;
}

// MXFP8: per 32 values, scale 2^ceil(log2(amax / 448)) (ue8m0), values e4m3; a = bf16(e4m3 * scale)
extern "C" __global__ void __launch_bounds__(128) e_quant_mxfp8(const bf16* __restrict__ x, int K, int rep,
                                                               bf16* __restrict__ a) {
  const long r = blockIdx.x;
  const bf16* xr = x + (r / rep) * K;
  for (int b = threadIdx.x; b < K / 32; b += blockDim.x) {
    float am = 0.0f;
    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(b2f(xr[b * 32 + j])));
    const float raw = __fmul_rn(am, (float)(1.0 / 448.0));
    int ex = ((__float_as_int(raw) + 0x007FFFFF) & 0x7F800000) >> 23;
    ex = raw <= 5.877471754111438e-39f ? 0 : min(ex, 254);
    const float scale = fmaxf(__int_as_float(ex << 23), 5.877471754111438e-39f);
    const float inv = ex == 0 ? 1.7014118346046923e38f : __fdiv_rn(1.0f, scale);
    const float ds = __int_as_float(ex == 0 ? 0x00400000 : ex << 23);
    for (int j = 0; j < 32; ++j) {
      const float q = to_e4m3(fminf(fmaxf(__fmul_rn(b2f(xr[b * 32 + j]), inv), -448.0f), 448.0f));
      a[r * K + b * 32 + j] = f2b(__fmul_rn(q, ds));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// expert GEMM, fp64: out[r, n] = bf16( fp32(sum_k a[r, k] * W_e[n, k]) (* row_scale) ), e = ids[r].
// Weights from the expert's slot: NVFP4 (e2m1 nibbles + e4m3 scale per 16) or MXFP8 (e4m3 + ue8m0
// per 32), dequantized to bf16 exactly as the reference does. One warp per (r, n).
// ------------------------------------------------------------------------------------------------
DEV float e2m1_val(uint32_t nib) {
  const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = t[nib & 7];
  return (nib & 8) ? -v : v;
}
extern "C" __global__ void __launch_bounds__(256) e_expert_gemm(
    const bf16* __restrict__ a, const int* __restrict__ ids, const uint64_t* __restrict__ slot_table,
    long w_off, long s_off, int N, int K, int mx, const float* __restrict__ amax_act,
    const float* __restrict__ amax_w, float rcp, int R, bf16* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int r = blockIdx.y;
  if (n >= N || r >= R) return;
  const int e = ids[r];
  const uint8_t* slot = reinterpret_cast<const uint8_t*>(slot_table[e]);
  double acc = 0.0;
  const bf16* ar = a + (long)r * K;
  if (!mx) {
    const uint8_t* wr = slot + w_off + (long)n * (K / 2);
    const uint8_t* sr = slot + s_off + (long)n * (K / 16);
    for (int b = lane; b < K / 16; b += 32) {
      __nv_fp8_e4m3 sc;
      sc.__x = sr[b];
      const float s = float(sc);
      for (int j = 0; j < 8; ++j) {
        const uint32_t byte = wr[b * 8 + j];
        const float w0 = b2f(f2b(__fmul_rn(e2m1_val(byte & 15), s)));
        const float w1 = b2f(f2b(__fmul_rn(e2m1_val(byte >> 4), s)));
        acc += (double)w0 * (double)b2f(ar[b * 16 + 2 * j]);
        acc += (double)w1 * (double)b2f(ar[b * 16 + 2 * j + 1]);
      }
    }
  } else {
    const uint8_t* wr = slot + w_off + (long)n * K;
    const uint8_t* sr = slot + s_off + (long)n * (K / 32);
    for (int b = lane; b < K / 32; b += 32) {
      const int ex = sr[b];
      const float s = __int_as_float(ex == 0 ? 0x00400000 : ex << 23);
      for (int j = 0; j < 32; ++j) {
        __nv_fp8_e4m3 wv;
        wv.__x = wr[b * 32 + j];
        const float w = b2f(f2b(__fmul_rn(float(wv), s)));
        acc += (double)w * (double)b2f(ar[b * 32 + j]);
      }
    }
  }
  acc = warp_sum_d(acc);
  if (lane == 0) {
    float v = __double2float_rn(acc);
    if (!mx) v = __fmul_rn(v, __fmul_rn(__fmul_rn(amax_act[r], amax_w[e]), rcp));
    out[(long)r * N + n] = f2b(v);
  }
}

// h = bf16(((cap4(g) * sigmoid(g)) * cap25(u)) * gamma), g / u interleaved in gu (even = gate)
extern "C" __global__ void e_swiglu(const bf16* __restrict__ gu, const float* __restrict__ gammas, int R, int I,
                                    float gate_cap, float up_cap, bf16* __restrict__ h) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)R * I) return;
  const long r = i / I;
  const int j = i % I;
  const float g = b2f(gu[r * 2 * I + 2 * j]);
  const float u = b2f(gu[r * 2 * I + 2 * j + 1]);
  const float sig = sigmoidf_t(g);
  const float gc = __fmul_rn(gate_cap, tanhf(__fdiv_rn(g, gate_cap)));
  const float uc = __fmul_rn(up_cap, tanhf(__fdiv_rn(u, up_cap)));
  h[i] = f2b(__fmul_rn(__fmul_rn(__fmul_rn(gc, sig), uc), gammas[r]));
}

// moe_out[t] = bf16(sum over slots 0..7 in order, fp32 from 0)
extern "C" __global__ void e_combine(const bf16* __restrict__ down, int T, int D, bf16* __restrict__ out) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)T * D) return;
  const long t = i / D;
  const int c = i % D;
  float acc = 0.0f;
  for (int s = 0; s < 8; ++s) acc = __fadd_rn(acc, b2f(down[(t * 8 + s) * D + c]));
  out[i] = f2b(acc);
}

// Prefill expert grouping in the layout of kernel-decode's k_group (grp[0] = groups, then per group
// stride 9: expert, rows[8], -1 padded), but over all R = 8 T rows of a chunk: groups ordered by expert
// id, each expert's rows in increasing r cut into groups of 8. The expert kernels compute each group
// column independently of the others, so a row's bits do not depend on which group it lands in; the
// order only puts the groups of one expert next to each other (its weights stay in L2).
// One block of 1024 threads (32 warps); warp w owns experts w, w + 32, w + 64, w + 96.
extern "C" __global__ void __launch_bounds__(1024) e_group_sorted(const int* __restrict__ ids, int R, int* __restrict__ grp) {
  __shared__ int ng[128], go[128];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int cnt[4];
  for (int j = 0; j < 4; ++j) {
    const int e = warp + 32 * j;
    int c = 0;
    for (int r0 = 0; r0 < R; r0 += 32) {
      const int r = r0 + lane;
      c += __popc(__ballot_sync(0xffffffffu, r < R && ids[r] == e));
    }
    cnt[j] = c;
    if (lane == 0) ng[e] = (c + 7) / 8;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int s = 0;
    for (int e = 0; e < 128; ++e) go[e] = s, s += ng[e];
    grp[0] = s;
  }
  __syncthreads();
  for (int j = 0; j < 4; ++j) {
    const int e = warp + 32 * j;
    int* G = grp + 1 + go[e] * 9;
    int run = 0;
    for (int r0 = 0; r0 < R; r0 += 32) {
      const int r = r0 + lane;
      const bool hit = r < R && ids[r] == e;
      const unsigned b = __ballot_sync(0xffffffffu, hit);
      if (hit) {
        const int p = run + __popc(b & ((1u << lane) - 1u));
        int* g = G + (p >> 3) * 9;
        if ((p & 7) == 0) g[0] = e;
        g[1 + (p & 7)] = r;
      }
      run += __popc(b);
    }
    if (cnt[j] & 7) {  // pad the expert's last group
      int* g = G + (cnt[j] >> 3) * 9;
      if (lane < 8 && lane >= (cnt[j] & 7)) g[1 + lane] = -1;
    }
  }
}

// partial' = bf16((first ? attn_out : partial + attn_out) + y)
extern "C" __global__ void e_residual(const bf16* __restrict__ partial, const bf16* __restrict__ attn_out,
                                      const bf16* __restrict__ y, int first, long n, bf16* __restrict__ out) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float acc = first ? b2f(attn_out[i]) : __fadd_rn(b2f(partial[i]), b2f(attn_out[i]));
  out[i] = f2b(__fadd_rn(acc, b2f(y[i])));
}

// logits = 30 * tanh(x * (1 / 30)) in place (x fp32 [T, V])
extern "C" __global__ void e_softcap(float* __restrict__ x, long n, float cap) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[i] = __fmul_rn(cap, tanhf(__fmul_rn(x[i], __fdiv_rn(1.0f, cap))));
}

// argmax per row (first maximal index), one block of 256 per row
extern "C" __global__ void __launch_bounds__(256) e_argmax(const float* __restrict__ x, int V, int* __restrict__ out) {
  __shared__ float bv[256];
  __shared__ int bi[256];
  const float* r = x + (long)blockIdx.x * V;
  float best = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += 256)
    if (r[i] > best) {
      best = r[i];
      idx = i;
    }
  bv[threadIdx.x] = best;
  bi[threadIdx.x] = idx;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const float ov = bv[threadIdx.x + s];
      const int oi = bi[threadIdx.x + s];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
        bv[threadIdx.x] = ov;
        bi[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

// Task exact-kv-adaptive-alias: per-session routed-expert hit counter (exact-KV mode with an adaptive alias set only).
// counts[layer * 128 + e] += 1 for every routed selection of this visit. Launched after the router (PDL-aware: waits
// for the router grid, then lets the next kernel start). Reads the ids only; changes no model state.
extern "C" __global__ void e_expert_hits(const int* __restrict__ ids, int n, int layer, unsigned* __restrict__ counts) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        int e = ids[i];
        if (e >= 0 && e < 128) atomicAdd(&counts[layer * 128 + e], 1u);
    }
}
