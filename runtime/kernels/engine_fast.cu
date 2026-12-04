// Fast canonical variants (Arith::Fast) of the engine's heavy kernels: fp32 accumulation in a fixed
// order that depends only on the weight index k (GEMVs) or the absolute key position (attention),
// never on how many tokens share a launch. Contract: bit-identical with themselves across batchings,
// chunkings and decode vs prefill; agreement with Exact within the noise floor.
// (Included after engine_kernels.cu: uses its helpers and structs.)

DEV float warp_sum_f(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

// out[t, n] = sum_k x[t, k] W[n, k] in fp32. Lane l owns k in [8(l + 32 i), +8) (K % 256 == 0) or
// k = l + 32 i (otherwise); its partial is summed in that order, then a fixed xor tree.
extern "C" __global__ void __launch_bounds__(256) f_linear(const bf16* __restrict__ x, long x_stride,
                                                          const bf16* __restrict__ W, int N, int K, int T,
                                                          void* __restrict__ out, long out_stride, int out_mode) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int t0 = blockIdx.y * 8;
  if (n >= N) return;
  const bf16* w = W + (long)n * K;
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
  const int tn = min(8, T - t0);
  if ((K & 255) == 0) {
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
      const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w + k0));
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
      float wf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wf[2 * i] = __uint_as_float(ww[i] << 16);
        wf[2 * i + 1] = __uint_as_float(ww[i] & 0xffff0000u);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j >= tn) break;
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (long)(t0 + j) * x_stride + k0);
        const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[j] = fmaf(wf[2 * i], __uint_as_float(xx[i] << 16), acc[j]);
          acc[j] = fmaf(wf[2 * i + 1], __uint_as_float(xx[i] & 0xffff0000u), acc[j]);
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      const float wv = b2f(w[k]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (j < tn) acc[j] = fmaf(wv, b2f(x[(long)(t0 + j) * x_stride + k]), acc[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j >= tn) break;
    const float s = warp_sum_f(acc[j]);
    if (lane == 0) {
      const long o = (long)(t0 + j) * out_stride + n;
      if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(s);
      else reinterpret_cast<float*>(out)[o] = s;
    }
  }
}

// expert GEMM in fp32 (same dequantized operands as the exact kernel; bf16 x bf16 products are exact
// in fp32, the sum is not): lane owns 16-value blocks b = lane + 32 i, summed in order, then a fixed tree.
extern "C" __global__ void __launch_bounds__(256) f_expert_gemm(
    const bf16* __restrict__ a, const int* __restrict__ ids, const uint64_t* __restrict__ slot_table,
    long w_off, long s_off, int N, int K, int mx, const float* __restrict__ amax_act,
    const float* __restrict__ amax_w, float rcp, int R, bf16* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int r = blockIdx.y;
  if (n >= N || r >= R) return;
  const int e = ids[r];
  const uint8_t* slot = reinterpret_cast<const uint8_t*>(slot_table[e]);
  float acc = 0.0f;
  const bf16* ar = a + (long)r * K;
  if (!mx) {
    const uint8_t* wr = slot + w_off + (long)n * (K / 2);
    const uint8_t* sr = slot + s_off + (long)n * (K / 16);
    for (int b = lane; b < K / 16; b += 32) {
      __nv_fp8_e4m3 sc;
      sc.__x = sr[b];
      const float s = float(sc);
      const uint2 packed = *reinterpret_cast<const uint2*>(wr + b * 8);
      const uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t byte = (words[q] >> (8 * j)) & 0xff;
          const int k = b * 16 + q * 8 + 2 * j;
          acc = fmaf(__fmul_rn(e2m1_val(byte & 15), s), b2f(ar[k]), acc);
          acc = fmaf(__fmul_rn(e2m1_val(byte >> 4), s), b2f(ar[k + 1]), acc);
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
        acc = fmaf(b2f(f2b(__fmul_rn(float(wv), s))), b2f(ar[b * 32 + j]), acc);
      }
    }
  }
  acc = warp_sum_f(acc);
  if (lane == 0) {
    float v = acc;
    if (!mx) v = __fmul_rn(v, __fmul_rn(__fmul_rn(amax_act[r], amax_w[e]), rcp));
    out[(long)r * N + n] = f2b(v);
  }
}

// attention in fp32 with the canonical order of e_attention: thread = key position mod 128 for the
// scores, a fixed tree for max and sum, and P V summed by each output dim over keys in increasing
// position. Every reduction is a function of absolute positions only.
DEV float block_sum_f(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum_f(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float r = lane < nw ? red[lane] : 0.0f;
  r = warp_sum_f(r);
  __syncthreads();
  return r;
}
DEV float block_max_ff(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float r = lane < nw ? red[lane] : -INFINITY;
#pragma unroll
  for (int o = 16; o; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffff, r, o));
  __syncthreads();
  return r;
}
extern "C" __global__ void __launch_bounds__(128) f_attention(const bf16* __restrict__ q, const bf16* __restrict__ rq,
                                                             const bf16* __restrict__ rel_proj, KSrc src, int global,
                                                             long n0, int t_base, long max_keys, float* __restrict__ sbuf,
                                                             float* __restrict__ o_out, float* __restrict__ lse_out) {
  __shared__ float red[32];
  __shared__ float qs[128];
  __shared__ float rs[16];
  const int tl = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int t = t_base + tl;
  const long x = n0 + t;
  const long lo = global ? 0 : (x - 1023 > 0 ? x - 1023 : 0);
  const int kvh = h / 3;
  qs[d] = b2f(q[((long)t * 24 + h) * 128 + d]);
  if (d < 16) rs[d] = b2f(rq[((long)t * 24 + h) * 16 + d]);
  __syncthreads();
  float* S = sbuf + ((long)tl * 24 + h) * max_keys;
  const int dt = global ? src.dtype_global : src.k.dtype;
  float mx = -INFINITY;
  for (long p = lo + ((d - lo % 128 + 128) % 128); p <= x; p += 128) {
    const uint8_t* kr = global ? key_row_g(src, p, false) : row_at(src.k, p);
    float dot = 0.0f;
    for (int j = 0; j < 128; ++j) dot = fmaf(qs[j], load_e(kr, kvh * 128 + j, dt), dot);
    float s = __fmul_rn(dot, 0.08838834764831845f);
    const long dist = x - p;
    if (dist < 1024) {
      float b = 0.0f;
      for (int r = 0; r < 16; ++r) b = fmaf(rs[r], b2f(rel_proj[r * 1024 + dist]), b);
      s = __fadd_rn(s, b2f(f2b(b)));
    }
    S[p - lo] = s;
    mx = fmaxf(mx, s);
  }
  mx = block_max_ff(mx, red);
  float sum = 0.0f;
  for (long p = lo + ((d - lo % 128 + 128) % 128); p <= x; p += 128) {
    const float e = __expf(S[p - lo] - mx);
    S[p - lo] = e;
    sum += e;
  }
  sum = block_sum_f(sum, red);
  __syncthreads();
  float acc = 0.0f;
  for (long p = lo; p <= x; ++p) {
    const uint8_t* vr = global ? key_row_g(src, p, true) : row_at(src.v, p);
    acc = fmaf(S[p - lo], load_e(vr, kvh * 128 + d, dt), acc);
  }
  o_out[((long)t * 24 + h) * 128 + d] = __fdiv_rn(acc, sum);
  if (d == 0) lse_out[(long)t * 24 + h] = mx + logf(sum);
}

// ================================================================================================
// Projections on the bf16 tensor cores (Arith::Fast for the attention projections).
//   out[t, n] = sum_k x[t, k] W[n, k], fp32. A warp owns 16 outputs n (the mma's m) and RT tiles of
//   8 rows t (the mma's n columns); KS = 8 warps split K into 8 equal ranges of 32-wide blocks; part
//   p's chain runs over its blocks in increasing k, two m16n8k16 per block, and the 8 partials are
//   added in part order. Lane (g, t4) feeds k slots {2t4, 2t4+1, 2t4+8, 2t4+9} of the first mma
//   from k = 8 t4 .. 8 t4 + 3 and of the second from 8 t4 + 4 .. + 7 (same map for W and x).
//   A column's result does not depend on the other columns, nor on RT, nor on T: decode, verify and
//   prefill rows compute the same bits. K % 256 == 0, x rows 16-byte aligned.
// ================================================================================================
// programmatic dependent launch: no-ops when the kernel was launched without the attribute
DEV void f_pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void f_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV void tc_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int RT>
DEV void tc_linear_body(const bf16* __restrict__ x, long x_stride, const bf16* __restrict__ W, int N, int K, int T,
                        void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8;
  __shared__ float red[KS - 1][32][4 * RT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16;
  const int tb = blockIdx.y * 8 * RT;
  const int na = min(n0 + g, N - 1), nb = min(n0 + g + 8, N - 1);
  const bf16* wa = W + (long)na * K + 8 * t4;
  const bf16* wb = W + (long)nb * K + 8 * t4;
  const bf16* xr[RT];
  bool live[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int row = tb + 8 * r + g;
    live[r] = row < T;
    xr[r] = x + (long)(live[r] ? row : 0) * x_stride + 8 * t4;
  }
  float d[RT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r) d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.f;
  const int per = K / 32 / KS;
  if (RT == 1 && (per == 9 || per == 12)) {
    // decode / verify: issue all of this warp's weight loads before the first mma (latency-bound);
    // the weights do not depend on the previous kernel, so they are requested before the PDL wait
    uint4 ua[12], ub[12], xv[12];
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < per) {
        const int k0 = (warp * per + i) * 32;
        ua[i] = __ldcs(reinterpret_cast<const uint4*>(wa + k0));
        ub[i] = __ldcs(reinterpret_cast<const uint4*>(wb + k0));
      }
    f_pdl_wait();
    f_pdl_trigger();
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < per) {
        const int k0 = (warp * per + i) * 32;
        xv[i] = live[0] ? reinterpret_cast<const uint4*>(xr[0] + k0)[0] : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < per) {
        tc_mma(d[0], ua[i].x, ub[i].x, ua[i].y, ub[i].y, xv[i].x, xv[i].y);
        tc_mma(d[0], ua[i].z, ub[i].z, ua[i].w, ub[i].w, xv[i].z, xv[i].w);
      }
  } else {
  f_pdl_wait();
  f_pdl_trigger();
#pragma unroll 3
  for (int s = warp * per; s < (warp + 1) * per; ++s) {
    const int k0 = s * 32;
    const uint4 ua = __ldg(reinterpret_cast<const uint4*>(wa + k0));
    const uint4 ub = __ldg(reinterpret_cast<const uint4*>(wb + k0));
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (live[r]) xv = __ldg(reinterpret_cast<const uint4*>(xr[r] + k0));
      tc_mma(d[r], ua.x, ub.x, ua.y, ub.y, xv.x, xv.y);
      tc_mma(d[r], ua.z, ub.z, ua.w, ub.w, xv.z, xv.w);
    }
  }
  }
  if (warp > 0) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp - 1][lane][4 * r + i] = d[r][i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[r][i] += red[p][lane][4 * r + i];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = tb + 8 * r + 2 * t4 + c;
      if (row >= T) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = n0 + g + 8 * h;
        if (n >= N) continue;
        const long o = (long)row * out_stride + n;
        const float v = d[r][2 * h + c];
        if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
        else reinterpret_cast<float*>(out)[o] = v;
      }
    }
}
#define TC_LINEAR(NAME, RT)                                                                                      \
  extern "C" __global__ void __launch_bounds__(256) NAME(const bf16* __restrict__ x, long x_stride,              \
                                                         const bf16* __restrict__ W, int N, int K, int T,        \
                                                         void* __restrict__ out, long out_stride, int out_mode) { \
    tc_linear_body<RT>(x, x_stride, W, N, K, T, out, out_stride, out_mode, blockIdx.x);                          \
  }
TC_LINEAR(f_linear_tc1, 1)
TC_LINEAR(f_linear_tc8, 8)

// Several projections with the same K in one launch (e.g. q, r, gate, sink from one input row and k, v
// from theirs): segment s covers 16-row tiles tile0[s] .. tile0[s] + ceil(N[s] / 16) - 1 of grid.x.
// Each output element runs exactly the chain of f_linear_tc*: same bits as separate launches.
struct LinSeg {
  const bf16* x;
  long x_stride;
  const bf16* w;
  void* out;
  long out_stride;
  int n;
  int tile0;
};
struct LinSegs {
  LinSeg s[8];
  int count;
  int k;
  int t;
  int mode;
};
template <int RT>
DEV void tc_linear_segs(const LinSegs& P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg& g = P.s[i];
  tc_linear_body<RT>(g.x, g.x_stride, g.w, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}
extern "C" __global__ void __launch_bounds__(256) f_linear_seg1(const __grid_constant__ LinSegs P) { tc_linear_segs<1>(P); }
extern "C" __global__ void __launch_bounds__(256) f_linear_seg8(const __grid_constant__ LinSegs P) { tc_linear_segs<8>(P); }

// ------------------------------------------------------------------------------------------------
// Prefill projections: the same per-element chain as tc_linear_body (8 warps = 8 K parts, two
// m16n8k16 per 32-wide block with the same k-slot map, parts added 0 + 1 + ... + 7 in order), but a
// warp owns NT 16-row weight tiles x RT 8-row x tiles, so each x fragment is reused NT times and each
// weight fragment RT times (L2 traffic / NT for x). Dynamic smem: 7 x 32 x (4 NT RT) floats.
// Segments as LinSegs, with tile0 / tiles counted in units of 16 NT weight rows.
// ------------------------------------------------------------------------------------------------
template <int RT, int NT>
DEV void tc_linear_wide(const bf16* __restrict__ x, long x_stride, const bf16* __restrict__ W, int N, int K, int T,
                        void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8;
  extern __shared__ float redw[];  // [KS - 1][32][4 * NT * RT]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16 * NT;
  const int tb = blockIdx.y * 8 * RT;
  const bf16* wa[NT];
  const bf16* wb[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    wa[j] = W + (long)min(n0 + 16 * j + g, N - 1) * K + 8 * t4;
    wb[j] = W + (long)min(n0 + 16 * j + g + 8, N - 1) * K + 8 * t4;
  }
  const bf16* xr[RT];
  bool live[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int row = tb + 8 * r + g;
    live[r] = row < T;
    xr[r] = x + (long)(live[r] ? row : 0) * x_stride + 8 * t4;
  }
  float d[NT][RT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) d[j][r][0] = d[j][r][1] = d[j][r][2] = d[j][r][3] = 0.f;
  f_pdl_wait();
  f_pdl_trigger();
  const int per = K / 32 / KS;
#pragma unroll 1
  for (int s = warp * per; s < (warp + 1) * per; ++s) {
    const int k0 = s * 32;
    uint4 ua[NT], ub[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      ua[j] = __ldg(reinterpret_cast<const uint4*>(wa[j] + k0));
      ub[j] = __ldg(reinterpret_cast<const uint4*>(wb[j] + k0));
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (live[r]) xv = __ldg(reinterpret_cast<const uint4*>(xr[r] + k0));
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        tc_mma(d[j][r], ua[j].x, ub[j].x, ua[j].y, ub[j].y, xv.x, xv.y);
        tc_mma(d[j][r], ua[j].z, ub[j].z, ua[j].w, ub[j].w, xv.z, xv.w);
      }
    }
  }
  constexpr int V = 4 * NT * RT;
  if (warp > 0) {
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) redw[((warp - 1) * 32 + lane) * V + (j * RT + r) * 4 + i] = d[j][r][i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll 1
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[j][r][i] += redw[(p * 32 + lane) * V + (j * RT + r) * 4 + i];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = tb + 8 * r + 2 * t4 + c;
        if (row >= T) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = n0 + 16 * j + g + 8 * h;
          if (n >= N) continue;
          const long o = (long)row * out_stride + n;
          const float v = d[j][r][2 * h + c];
          if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
          else reinterpret_cast<float*>(out)[o] = v;
        }
      }
}
#define WIDE_NT 4
#define WIDE_RT 4
extern "C" __global__ void __launch_bounds__(256) f_linear_wide(const bf16* __restrict__ x, long x_stride, const bf16* __restrict__ W,
                                                               int N, int K, int T, void* __restrict__ out, long out_stride, int out_mode) {
  tc_linear_wide<WIDE_RT, WIDE_NT>(x, x_stride, W, N, K, T, out, out_stride, out_mode, blockIdx.x);
}
extern "C" __global__ void __launch_bounds__(256) f_linear_seg_wide(const __grid_constant__ LinSegs P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg& g = P.s[i];
  tc_linear_wide<WIDE_RT, WIDE_NT>(g.x, g.x_stride, g.w, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}

// ------------------------------------------------------------------------------------------------
// Task fp8-unembed: per-row FP8 E4M3 unembedding (2x smaller arena weight + 2x less decode read
// bandwidth; F16 tensor-core MMA with FP32 accumulation + per-row FP32 scale).
// ------------------------------------------------------------------------------------------------
DEV float block_max_fp8u(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  return red[0];
}
DEV uint32_t fp8x2_to_f16x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
DEV uint32_t bf16x2_to_f16x2_fast(uint32_t w) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(__uint_as_float(w & 0xffff0000u)), "f"(__uint_as_float(w << 16)));
  return r;
}
DEV void tc_mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(256) f_quant_bf16_fp8_row(
    const bf16* __restrict__ W, uint8_t* __restrict__ W8, float* __restrict__ scale, int N, int K) {
  __shared__ float red[32];
  const int row = blockIdx.x;
  if (row >= N) return;
  const bf16* wr = W + (long)row * K;
  float am = 0.0f;
  for (int k = threadIdx.x; k < K; k += 256) am = fmaxf(am, fabsf(b2f(wr[k])));
  am = block_max_fp8u(am, red);
  const float sc = am > 0.0f ? (am / 448.0f) : 1.0f;
  const float inv = 1.0f / sc;
  uint16_t* dst = reinterpret_cast<uint16_t*>(W8 + (long)row * K);
  for (int k2 = threadIdx.x; k2 < (K >> 1); k2 += 256) {
    const float v0 = b2f(wr[2 * k2]) * inv;
    const float v1 = b2f(wr[2 * k2 + 1]) * inv;
    uint16_t q2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q2) : "f"(v1), "f"(v0));
    dst[k2] = q2;
  }
  if (threadIdx.x == 0) scale[row] = sc;
}

template <int RT>
DEV void tc_linear_fp8_body(const bf16* __restrict__ x, long x_stride, const uint8_t* __restrict__ W8,
                            const float* __restrict__ scale, int N, int K, int T,
                            void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8;
  __shared__ float red[KS - 1][32][4 * RT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16;
  const int tb = blockIdx.y * 8 * RT;
  const int na = min(n0 + g, N - 1), nb = min(n0 + g + 8, N - 1);
  const uint8_t* wa = W8 + (long)na * K + 8 * t4;
  const uint8_t* wb = W8 + (long)nb * K + 8 * t4;
  const bf16* xr[RT];
  bool live[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int row = tb + 8 * r + g;
    live[r] = row < T;
    xr[r] = x + (long)(live[r] ? row : 0) * x_stride + 8 * t4;
  }
  float d[RT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r) d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.f;
  const int per = K / 32 / KS;
  if (RT == 1 && (per == 9 || per == 12)) {
    uint2 ua[12], ub[12];
    uint4 xv[12];
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < per) {
        const int k0 = (warp * per + i) * 32;
        ua[i] = __ldcs(reinterpret_cast<const uint2*>(wa + k0));
        ub[i] = __ldcs(reinterpret_cast<const uint2*>(wb + k0));
      }
    f_pdl_wait();
    f_pdl_trigger();
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < per) {
        const int k0 = (warp * per + i) * 32;
        xv[i] = live[0] ? reinterpret_cast<const uint4*>(xr[0] + k0)[0] : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int i = 0; i < 12; ++i)
      if (i < per) {
        const uint32_t a0 = fp8x2_to_f16x2((uint16_t)(ua[i].x & 0xffff));
        const uint32_t a1 = fp8x2_to_f16x2((uint16_t)(ua[i].x >> 16));
        const uint32_t a2 = fp8x2_to_f16x2((uint16_t)(ua[i].y & 0xffff));
        const uint32_t a3 = fp8x2_to_f16x2((uint16_t)(ua[i].y >> 16));
        const uint32_t b0 = fp8x2_to_f16x2((uint16_t)(ub[i].x & 0xffff));
        const uint32_t b1 = fp8x2_to_f16x2((uint16_t)(ub[i].x >> 16));
        const uint32_t b2 = fp8x2_to_f16x2((uint16_t)(ub[i].y & 0xffff));
        const uint32_t b3 = fp8x2_to_f16x2((uint16_t)(ub[i].y >> 16));
        const uint32_t x0 = bf16x2_to_f16x2_fast(xv[i].x);
        const uint32_t x1 = bf16x2_to_f16x2_fast(xv[i].y);
        const uint32_t x2 = bf16x2_to_f16x2_fast(xv[i].z);
        const uint32_t x3 = bf16x2_to_f16x2_fast(xv[i].w);
        tc_mma_f16(d[0], a0, b0, a1, b1, x0, x1);
        tc_mma_f16(d[0], a2, b2, a3, b3, x2, x3);
      }
  } else {
    f_pdl_wait();
    f_pdl_trigger();
#pragma unroll 3
    for (int s = warp * per; s < (warp + 1) * per; ++s) {
      const int k0 = s * 32;
      const uint2 ua = __ldg(reinterpret_cast<const uint2*>(wa + k0));
      const uint2 ub = __ldg(reinterpret_cast<const uint2*>(wb + k0));
      const uint32_t a0 = fp8x2_to_f16x2((uint16_t)(ua.x & 0xffff));
      const uint32_t a1 = fp8x2_to_f16x2((uint16_t)(ua.x >> 16));
      const uint32_t a2 = fp8x2_to_f16x2((uint16_t)(ua.y & 0xffff));
      const uint32_t a3 = fp8x2_to_f16x2((uint16_t)(ua.y >> 16));
      const uint32_t b0 = fp8x2_to_f16x2((uint16_t)(ub.x & 0xffff));
      const uint32_t b1 = fp8x2_to_f16x2((uint16_t)(ub.x >> 16));
      const uint32_t b2 = fp8x2_to_f16x2((uint16_t)(ub.y & 0xffff));
      const uint32_t b3 = fp8x2_to_f16x2((uint16_t)(ub.y >> 16));
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (live[r]) xv = __ldg(reinterpret_cast<const uint4*>(xr[r] + k0));
        const uint32_t x0 = bf16x2_to_f16x2_fast(xv.x);
        const uint32_t x1 = bf16x2_to_f16x2_fast(xv.y);
        const uint32_t x2 = bf16x2_to_f16x2_fast(xv.z);
        const uint32_t x3 = bf16x2_to_f16x2_fast(xv.w);
        tc_mma_f16(d[r], a0, b0, a1, b1, x0, x1);
        tc_mma_f16(d[r], a2, b2, a3, b3, x2, x3);
      }
    }
  }
  if (warp > 0) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp - 1][lane][4 * r + i] = d[r][i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) d[r][i] += red[p][lane][4 * r + i];
  const float sa = scale[na], sb = scale[nb];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = tb + 8 * r + 2 * t4 + c;
      if (row >= T) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = n0 + g + 8 * h;
        if (n >= N) continue;
        const long o = (long)row * out_stride + n;
        const float v = d[r][2 * h + c] * (h == 0 ? sa : sb);
        if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
        else reinterpret_cast<float*>(out)[o] = v;
      }
    }
}

extern "C" __global__ void __launch_bounds__(256) f_linear_fp8_tc1(
    const bf16* __restrict__ x, long x_stride, const uint8_t* __restrict__ W8, const float* __restrict__ scale,
    int N, int K, int T, void* __restrict__ out, long out_stride, int out_mode) {
  tc_linear_fp8_body<1>(x, x_stride, W8, scale, N, K, T, out, out_stride, out_mode, blockIdx.x);
}

// ------------------------------------------------------------------------------------------------
// Task fp8-attn-proj: attention projections with FP8 E4M3 weights and one FP32 scale per output row
// (same quantizer as the unembedding, f_quant_bf16_fp8_row). Decode / verify (T <= 8): segments as
// LinSegs over tc_linear_fp8_body<1>. Prefill (T > 8): tc_linear_wide with the weight fragments
// converted e4m3 -> f16 and x bf16 -> f16 (exact for |x| in [2^-14, 65504]), F16 MMA, FP32
// accumulation, row scale applied once after the 8 K-part sum.
// ------------------------------------------------------------------------------------------------
struct LinSeg8 {
  const bf16* x;
  long x_stride;
  const uint8_t* w;
  const float* scale;
  void* out;
  long out_stride;
  int n;
  int tile0;
  int fmt;  // task proj-kind-ablation, f_linearM_seg1 only: 0 BF16 (w is bf16*), 1 FP8 e4m3, 2 two-term NVFP4
  int pad_;
};
struct LinSegs8 {
  LinSeg8 s[8];
  int count;
  int k;
  int t;
  int mode;
};
// Decode body with 16-byte weight loads: lane (g, t4) owns physical k = 64 c + 16 t4 .. +15 of 64-wide chunk c
// for weight rows g and g + 8 and x row g; 4 F16 MMAs per chunk; warps take chunks [w C / 8, (w + 1) C / 8).
// K % 64 == 0, K <= 3072 (C <= 48, at most 6 chunks per warp).
DEV void tc_linear_fp8w_body(const bf16* __restrict__ x, long x_stride, const uint8_t* __restrict__ W8,
                             const float* __restrict__ scale, int N, int K, int T,
                             void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8, MAXC = 6;
  __shared__ float red[KS - 1][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16, tb = blockIdx.y * 8;
  const int na = min(n0 + g, N - 1), nb = min(n0 + g + 8, N - 1);
  const uint8_t* wa = W8 + (long)na * K + 16 * t4;
  const uint8_t* wb = W8 + (long)nb * K + 16 * t4;
  const int row = tb + g;
  const bool live = row < T;
  const bf16* xr = x + (long)(live ? row : 0) * x_stride + 16 * t4;
  const int C = K / 64, c0 = warp * C / KS, c1 = (warp + 1) * C / KS;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 ua[MAXC], ub[MAXC];
#pragma unroll
  for (int i = 0; i < MAXC; ++i)
    if (c0 + i < c1) {
      ua[i] = __ldcs(reinterpret_cast<const uint4*>(wa + (c0 + i) * 64));
      ub[i] = __ldcs(reinterpret_cast<const uint4*>(wb + (c0 + i) * 64));
    }
  f_pdl_wait();
  f_pdl_trigger();
#pragma unroll
  for (int i = 0; i < MAXC; ++i)
    if (c0 + i < c1) {
      uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
      if (live) {
        x0 = reinterpret_cast<const uint4*>(xr + (c0 + i) * 64)[0];
        x1 = reinterpret_cast<const uint4*>(xr + (c0 + i) * 64)[1];
      }
      const uint32_t wA[4] = {ua[i].x, ua[i].y, ua[i].z, ua[i].w}, wB[4] = {ub[i].x, ub[i].y, ub[i].z, ub[i].w};
      const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        tc_mma_f16(d, fp8x2_to_f16x2((uint16_t)(wA[j] & 0xffff)), fp8x2_to_f16x2((uint16_t)(wB[j] & 0xffff)),
                   fp8x2_to_f16x2((uint16_t)(wA[j] >> 16)), fp8x2_to_f16x2((uint16_t)(wB[j] >> 16)),
                   bf16x2_to_f16x2_fast(xx[2 * j]), bf16x2_to_f16x2_fast(xx[2 * j + 1]));
      }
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
      if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
      else reinterpret_cast<float*>(out)[o] = v;
    }
  }
}
extern "C" __global__ void __launch_bounds__(256) f_linear8_seg1(const __grid_constant__ LinSegs8 P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg8& g = P.s[i];
  if (P.k % 64 == 0 && P.k <= 3072)
    tc_linear_fp8w_body(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
  else
    tc_linear_fp8_body<1>(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}

template <int RT, int NT>
DEV void tc_linear_wide_fp8(const bf16* __restrict__ x, long x_stride, const uint8_t* __restrict__ W,
                            const float* __restrict__ scale, int N, int K, int T,
                            void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8;
  extern __shared__ float redw[];  // [KS - 1][32][4 * NT * RT]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16 * NT;
  const int tb = blockIdx.y * 8 * RT;
  const uint8_t* wa[NT];
  const uint8_t* wb[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    wa[j] = W + (long)min(n0 + 16 * j + g, N - 1) * K + 8 * t4;
    wb[j] = W + (long)min(n0 + 16 * j + g + 8, N - 1) * K + 8 * t4;
  }
  const bf16* xr[RT];
  bool live[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int row = tb + 8 * r + g;
    live[r] = row < T;
    xr[r] = x + (long)(live[r] ? row : 0) * x_stride + 8 * t4;
  }
  float d[NT][RT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int r = 0; r < RT; ++r) d[j][r][0] = d[j][r][1] = d[j][r][2] = d[j][r][3] = 0.f;
  f_pdl_wait();
  f_pdl_trigger();
  const int per = K / 32 / KS;
#pragma unroll 1
  for (int s = warp * per; s < (warp + 1) * per; ++s) {
    const int k0 = s * 32;
    uint32_t a[NT][4], b[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint2 ua = __ldg(reinterpret_cast<const uint2*>(wa[j] + k0));
      const uint2 ub = __ldg(reinterpret_cast<const uint2*>(wb[j] + k0));
      a[j][0] = fp8x2_to_f16x2((uint16_t)(ua.x & 0xffff));
      a[j][1] = fp8x2_to_f16x2((uint16_t)(ua.x >> 16));
      a[j][2] = fp8x2_to_f16x2((uint16_t)(ua.y & 0xffff));
      a[j][3] = fp8x2_to_f16x2((uint16_t)(ua.y >> 16));
      b[j][0] = fp8x2_to_f16x2((uint16_t)(ub.x & 0xffff));
      b[j][1] = fp8x2_to_f16x2((uint16_t)(ub.x >> 16));
      b[j][2] = fp8x2_to_f16x2((uint16_t)(ub.y & 0xffff));
      b[j][3] = fp8x2_to_f16x2((uint16_t)(ub.y >> 16));
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (live[r]) xv = __ldg(reinterpret_cast<const uint4*>(xr[r] + k0));
      const uint32_t x0 = bf16x2_to_f16x2_fast(xv.x), x1 = bf16x2_to_f16x2_fast(xv.y);
      const uint32_t x2 = bf16x2_to_f16x2_fast(xv.z), x3 = bf16x2_to_f16x2_fast(xv.w);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        tc_mma_f16(d[j][r], a[j][0], b[j][0], a[j][1], b[j][1], x0, x1);
        tc_mma_f16(d[j][r], a[j][2], b[j][2], a[j][3], b[j][3], x2, x3);
      }
    }
  }
  constexpr int V = 4 * NT * RT;
  if (warp > 0) {
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) redw[((warp - 1) * 32 + lane) * V + (j * RT + r) * 4 + i] = d[j][r][i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll 1
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[j][r][i] += redw[(p * 32 + lane) * V + (j * RT + r) * 4 + i];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const float sc[2] = {scale[min(n0 + 16 * j + g, N - 1)], scale[min(n0 + 16 * j + g + 8, N - 1)]};
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = tb + 8 * r + 2 * t4 + c;
        if (row >= T) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = n0 + 16 * j + g + 8 * h;
          if (n >= N) continue;
          const long o = (long)row * out_stride + n;
          const float v = d[j][r][2 * h + c] * sc[h];
          if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
          else reinterpret_cast<float*>(out)[o] = v;
        }
      }
  }
}
extern "C" __global__ void __launch_bounds__(256) f_linear8_seg_wide(const __grid_constant__ LinSegs8 P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg8& g = P.s[i];
  tc_linear_wide_fp8<WIDE_RT, WIDE_NT>(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}

// ------------------------------------------------------------------------------------------------
// Task fp8-attn-proj, experiment B (INKLING_L2PF): L2 prefetch of static projection weights issued ahead of
// the small-op windows. Non-blocking bulk prefetches (4 KiB pieces) of up to 8 byte ranges; the kernel then
// waits on its PDL predecessor so the chain's memory ordering is unchanged for the kernel after it.
// ------------------------------------------------------------------------------------------------
struct PfSegs {
  const char* p[8];
  long n[8];
  int count;
};
extern "C" __global__ void __launch_bounds__(256) k_l2_prefetch(const __grid_constant__ PfSegs P) {
  const long tid = (long)blockIdx.x * blockDim.x + threadIdx.x, nth = (long)gridDim.x * blockDim.x;
  constexpr long CH = 4096;
  for (int s = 0; s < P.count; ++s) {
    for (long off = tid * CH; off < P.n[s]; off += nth * CH) {
      const unsigned size = (unsigned)min(CH, P.n[s] - off);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(P.p[s] + off), "r"(size) : "memory");
    }
  }
  f_pdl_trigger();
  f_pdl_wait();
}

// ------------------------------------------------------------------------------------------------
// Task step-bus-gap-4 (INKLING_L2PF_EXP): L2 prefetch of the routed experts' bytes from a side-stream branch that
// depends on the router node. Reads the `n` expert ids the router wrote (T x 8, duplicates skipped), and for each
// distinct expert e bulk-prefetches [table[e] + off, table[e] + off + bytes) into L2 in 4 KiB pieces, pieces
// interleaved across experts so the earliest-needed bytes of every expert come first. Slots outside [lo, hi) (host
// aliases) are skipped. Bytes into L2 only: no output, the main stream's arithmetic is unchanged.
// ------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_l2pf_experts(const int* __restrict__ ids, int n, const unsigned long long* __restrict__ table,
                                                                 long off, long bytes, unsigned long long lo, unsigned long long hi) {
  __shared__ unsigned long long base[64];
  __shared__ int nd;
  if (threadIdx.x == 0) {
    int c = 0;
    unsigned long long seen0 = 0, seen1 = 0;
    for (int i = 0; i < n && i < 64; ++i) {
      const int e = ids[i];
      if (e < 0 || e >= 128) continue;
      unsigned long long& s = e < 64 ? seen0 : seen1;
      const unsigned long long b = 1ull << (e & 63);
      if (s & b) continue;
      s |= b;
      const unsigned long long p = table[e];
      if (p < lo || p >= hi) continue;
      base[c++] = p + off;
    }
    nd = c;
  }
  __syncthreads();
  constexpr long CH = 4096;
  const long pieces = (bytes + CH - 1) / CH;
  const long total = pieces * nd;
  const long tid = (long)blockIdx.x * blockDim.x + threadIdx.x, nth = (long)gridDim.x * blockDim.x;
  for (long q = tid; q < total; q += nth) {
    const long piece = q / nd, e = q - piece * nd;
    const long o = piece * CH;
    const unsigned size = (unsigned)min(CH, bytes - o);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"((const char*)base[e] + o), "r"(size) : "memory");
  }
}

// ------------------------------------------------------------------------------------------------
// Task fp8-attn-proj, format ladder: two-term NVFP4 projections, W ~ o1 (q1 s1) + o2 (q2 s2) per output row
// (q: e2m1, s: e4m3 per 16-element K block, o: fp32 per row; term 2 quantizes the residual of term 1).
// Layout of one [N, K] tensor at W: codes1 [N][K/2] (low nibble = even k), codes2 [N][K/2], scales1 [N][K/16],
// scales2 [N][K/16]; `scale` points to [N][2] f32 (o1, o2). q * s is exact in f16; two F16 MMA accumulators.
// ------------------------------------------------------------------------------------------------
DEV uint32_t e2m1x2_to_f16x2(uint32_t byte) {
  uint32_t r;
  asm("{\n .reg .b8 q;\n cvt.u8.u32 q, %1;\n cvt.rn.f16x2.e2m1x2 %0, q;\n}" : "=r"(r) : "r"(byte));
  return r;
}
DEV uint32_t e4m3_splat_f16x2(uint32_t b) { return fp8x2_to_f16x2((uint16_t)(b | (b << 8))); }
DEV uint32_t hfma2_u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEV uint32_t hmul2_u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// 8 bytes of codes (16 elements) with one block scale -> 8 f16x2 registers, element order preserved
DEV void nv4_dq16(uint2 c, uint32_t s2, uint32_t (&o)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o[i] = hmul2_u(e2m1x2_to_f16x2((c.x >> (8 * i)) & 0xff), s2);
    o[4 + i] = hmul2_u(e2m1x2_to_f16x2((c.y >> (8 * i)) & 0xff), s2);
  }
}
DEV void tc_linear_nv4x2_body(const bf16* __restrict__ x, long x_stride, const uint8_t* __restrict__ W,
                              const float* __restrict__ oscale, int N, int K, int T,
                              void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8, MAXC = 6;
  __shared__ float red[KS - 1][32][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16, tb = blockIdx.y * 8;
  const int na = min(n0 + g, N - 1), nb = min(n0 + g + 8, N - 1);
  const long NK2 = (long)N * K / 2, NK16 = (long)N * K / 16;
  const uint8_t* c1 = W;
  const uint8_t* c2 = W + NK2;
  const uint8_t* s1 = W + 2 * NK2;
  const uint8_t* s2 = s1 + NK16;
  const long ra = (long)na * K, rb = (long)nb * K;
  const int row = tb + g;
  const bool live = row < T;
  const bf16* xr = x + (long)(live ? row : 0) * x_stride + 16 * t4;
  const int C = K / 64, c0 = warp * C / KS, c1e = (warp + 1) * C / KS;
  float d1[4] = {0.f, 0.f, 0.f, 0.f}, d2[4] = {0.f, 0.f, 0.f, 0.f};
  uint2 qa1[MAXC], qb1[MAXC], qa2[MAXC], qb2[MAXC];
  uint32_t sa1[MAXC], sb1[MAXC], sa2[MAXC], sb2[MAXC];
#pragma unroll
  for (int i = 0; i < MAXC; ++i)
    if (c0 + i < c1e) {
      const long k = (long)(c0 + i) * 64 + 16 * t4;
      qa1[i] = __ldcs(reinterpret_cast<const uint2*>(c1 + (ra + k) / 2));
      qb1[i] = __ldcs(reinterpret_cast<const uint2*>(c1 + (rb + k) / 2));
      qa2[i] = __ldcs(reinterpret_cast<const uint2*>(c2 + (ra + k) / 2));
      qb2[i] = __ldcs(reinterpret_cast<const uint2*>(c2 + (rb + k) / 2));
      sa1[i] = __ldcs(s1 + (ra + k) / 16); sb1[i] = __ldcs(s1 + (rb + k) / 16);
      sa2[i] = __ldcs(s2 + (ra + k) / 16); sb2[i] = __ldcs(s2 + (rb + k) / 16);
    }
  f_pdl_wait();
  f_pdl_trigger();
#pragma unroll
  for (int i = 0; i < MAXC; ++i)
    if (c0 + i < c1e) {
      uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
      if (live) {
        x0 = reinterpret_cast<const uint4*>(xr + (c0 + i) * 64)[0];
        x1 = reinterpret_cast<const uint4*>(xr + (c0 + i) * 64)[1];
      }
      const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      uint32_t xh[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) xh[j] = bf16x2_to_f16x2_fast(xx[j]);
      uint32_t A1[8], B1[8], A2[8], B2[8];
      nv4_dq16(qa1[i], e4m3_splat_f16x2(sa1[i]), A1);
      nv4_dq16(qb1[i], e4m3_splat_f16x2(sb1[i]), B1);
      nv4_dq16(qa2[i], e4m3_splat_f16x2(sa2[i]), A2);
      nv4_dq16(qb2[i], e4m3_splat_f16x2(sb2[i]), B2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        tc_mma_f16(d1, A1[2 * j], B1[2 * j], A1[2 * j + 1], B1[2 * j + 1], xh[2 * j], xh[2 * j + 1]);
        tc_mma_f16(d2, A2[2 * j], B2[2 * j], A2[2 * j + 1], B2[2 * j + 1], xh[2 * j], xh[2 * j + 1]);
      }
    }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { red[warp - 1][lane][i] = d1[i]; red[warp - 1][lane][4 + i] = d2[i]; }
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int i = 0; i < 4; ++i) { d1[i] += red[p][lane][i]; d2[i] += red[p][lane][4 + i]; }
  const float o1a = oscale[2 * na], o2a = oscale[2 * na + 1], o1b = oscale[2 * nb], o2b = oscale[2 * nb + 1];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int r = tb + 2 * t4 + c;
    if (r >= T) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = n0 + g + 8 * h;
      if (n >= N) continue;
      const long o = (long)r * out_stride + n;
      const float v = h == 0 ? d1[2 * h + c] * o1a + d2[2 * h + c] * o2a : d1[2 * h + c] * o1b + d2[2 * h + c] * o2b;
      if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
      else reinterpret_cast<float*>(out)[o] = v;
    }
  }
}
extern "C" __global__ void __launch_bounds__(256) f_linear4x2_seg1(const __grid_constant__ LinSegs8 P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg8& g = P.s[i];
  tc_linear_nv4x2_body(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}

// Prefill (T > 8): tc_linear_wide shape with NT = 2 weight tiles x RT = 4 x tiles per warp, two accumulators.
// Lane t4 owns physical k = k0 + 8 t4 .. +7 of a 32-wide step: 4 code bytes and 1 scale byte per term and row.
template <int RT, int NT>
DEV void tc_linear_wide_nv4x2(const bf16* __restrict__ x, long x_stride, const uint8_t* __restrict__ W,
                              const float* __restrict__ oscale, int N, int K, int T,
                              void* __restrict__ out, long out_stride, int out_mode, int ntile) {
  constexpr int KS = 8;
  extern __shared__ float redw[];  // [KS - 1][32][8 NT RT]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = ntile * 16 * NT;
  const int tb = blockIdx.y * 8 * RT;
  const long NK2 = (long)N * K / 2, NK16 = (long)N * K / 16;
  long ra[NT], rb[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    ra[j] = (long)min(n0 + 16 * j + g, N - 1) * K + 8 * t4;
    rb[j] = (long)min(n0 + 16 * j + g + 8, N - 1) * K + 8 * t4;
  }
  const bf16* xr[RT];
  bool live[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int row = tb + 8 * r + g;
    live[r] = row < T;
    xr[r] = x + (long)(live[r] ? row : 0) * x_stride + 8 * t4;
  }
  // task proj-kind-ablation: prefill folds term 2 into term 1 per row, w ~ o1 (q1 s1 + (o2 / o1) q2 s2), in f16
  // (one rounding of 2^-11 relative, far below the format's 0.8 %), so one F16 MMA per k16 step instead of two.
  float d1[NT][RT][4];
  uint32_t rr[NT][2];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = min(n0 + 16 * j + g + 8 * h, N - 1);
      const float o1 = oscale[2 * n], o2 = oscale[2 * n + 1];
      unsigned short hb;
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(o1 > 0.f ? o2 / o1 : 0.f));
      rr[j][h] = (uint32_t)hb * 0x10001u;
    }
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) d1[j][r][i] = 0.f;
  }
  f_pdl_wait();
  f_pdl_trigger();
  const int per = K / 32 / KS;
#pragma unroll 1
  for (int s = warp * per; s < (warp + 1) * per; ++s) {
    const int k0 = s * 32;
    uint32_t a1[NT][4], b1[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const long ka = ra[j] + k0, kb = rb[j] + k0;
      const uint32_t qa1 = __ldg(reinterpret_cast<const uint32_t*>(W + ka / 2));
      const uint32_t qb1 = __ldg(reinterpret_cast<const uint32_t*>(W + kb / 2));
      const uint32_t qa2 = __ldg(reinterpret_cast<const uint32_t*>(W + NK2 + ka / 2));
      const uint32_t qb2 = __ldg(reinterpret_cast<const uint32_t*>(W + NK2 + kb / 2));
      const uint32_t sa1 = e4m3_splat_f16x2(W[2 * NK2 + ka / 16]), sb1 = e4m3_splat_f16x2(W[2 * NK2 + kb / 16]);
      const uint32_t sa2 = e4m3_splat_f16x2(W[2 * NK2 + NK16 + ka / 16]), sb2 = e4m3_splat_f16x2(W[2 * NK2 + NK16 + kb / 16]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a1[j][i] = hfma2_u(hmul2_u(e2m1x2_to_f16x2((qa2 >> (8 * i)) & 0xff), sa2), rr[j][0],
                           hmul2_u(e2m1x2_to_f16x2((qa1 >> (8 * i)) & 0xff), sa1));
        b1[j][i] = hfma2_u(hmul2_u(e2m1x2_to_f16x2((qb2 >> (8 * i)) & 0xff), sb2), rr[j][1],
                           hmul2_u(e2m1x2_to_f16x2((qb1 >> (8 * i)) & 0xff), sb1));
      }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (live[r]) xv = __ldg(reinterpret_cast<const uint4*>(xr[r] + k0));
      const uint32_t x0 = bf16x2_to_f16x2_fast(xv.x), x1 = bf16x2_to_f16x2_fast(xv.y);
      const uint32_t x2 = bf16x2_to_f16x2_fast(xv.z), x3 = bf16x2_to_f16x2_fast(xv.w);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        tc_mma_f16(d1[j][r], a1[j][0], b1[j][0], a1[j][1], b1[j][1], x0, x1);
        tc_mma_f16(d1[j][r], a1[j][2], b1[j][2], a1[j][3], b1[j][3], x2, x3);
      }
    }
  }
  constexpr int V = 4 * NT * RT;
  if (warp > 0) {
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) redw[((warp - 1) * 32 + lane) * V + (j * RT + r) * 4 + i] = d1[j][r][i];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll 1
  for (int p = 0; p < KS - 1; ++p)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) d1[j][r][i] += redw[(p * 32 + lane) * V + (j * RT + r) * 4 + i];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int nA = min(n0 + 16 * j + g, N - 1), nB = min(n0 + 16 * j + g + 8, N - 1);
    const float o1[2] = {oscale[2 * nA], oscale[2 * nB]};
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = tb + 8 * r + 2 * t4 + c;
        if (row >= T) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int n = n0 + 16 * j + g + 8 * h;
          if (n >= N) continue;
          const long o = (long)row * out_stride + n;
          const float v = d1[j][r][2 * h + c] * o1[h];
          if (out_mode == 0) reinterpret_cast<bf16*>(out)[o] = f2b(v);
          else reinterpret_cast<float*>(out)[o] = v;
        }
      }
  }
}
extern "C" __global__ void __launch_bounds__(256) f_linear4x2_seg_wide(const __grid_constant__ LinSegs8 P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg8& g = P.s[i];
  tc_linear_wide_nv4x2<4, 2>(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}

// Task proj-kind-ablation: decode projections with a storage format per segment in one launch (mixed BF16 /
// FP8 / two-term NVFP4 kinds), each segment running exactly its format's body (same bits as its own kernel).
extern "C" __global__ void __launch_bounds__(256) f_linearM_seg1(const __grid_constant__ LinSegs8 P) {
  const int bx = blockIdx.x;
  int i = 0;
#pragma unroll 1
  while (i + 1 < P.count && bx >= P.s[i + 1].tile0) ++i;
  const LinSeg8& g = P.s[i];
  if (g.fmt == 0)
    tc_linear_body<1>(g.x, g.x_stride, reinterpret_cast<const bf16*>(g.w), g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
  else if (g.fmt == 2)
    tc_linear_nv4x2_body(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
  else if (P.k % 64 == 0 && P.k <= 3072)
    tc_linear_fp8w_body(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
  else
    tc_linear_fp8_body<1>(g.x, g.x_stride, g.w, g.scale, g.n, P.k, P.t, g.out, g.out_stride, P.mode, bx - g.tile0);
}

// Task proj-kind-ablation: prefill path of two-term NVFP4 projections. Dequantize one [N, K] tensor into a
// BF16 staging buffer (w = o1 q1 s1 + o2 q2 s2, rounded once to bf16) so prefill runs the BF16 wide kernel
// (the fused two-term wide kernel was 5-6 % slower over a 262k prefill). One thread per 16-element block.
extern "C" __global__ void __launch_bounds__(256) f_dq_nv4x2_bf16(const uint8_t* __restrict__ W, const float* __restrict__ oscale,
                                                                  int N, int K, bf16* __restrict__ out) {
  const long nb = (long)N * K / 16;
  const long b = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nb) return;
  const long NK2 = (long)N * K / 2, NK16 = nb;
  const int row = (int)(b * 16 / K);
  const float o1 = oscale[2 * row], o2 = oscale[2 * row + 1];
  const uint2 c1 = reinterpret_cast<const uint2*>(W)[b];
  const uint2 c2 = reinterpret_cast<const uint2*>(W + NK2)[b];
  const uint32_t s1 = e4m3_splat_f16x2(W[2 * NK2 + b]), s2 = e4m3_splat_f16x2(W[2 * NK2 + NK16 + b]);
  uint32_t h1[8], h2[8];
  nv4_dq16(c1, s1, h1);
  nv4_dq16(c2, s2, h2);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1[i]));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2[i]));
    const bf16 lo = f2b(f1.x * o1 + f2.x * o2), hi = f2b(f1.y * o1 + f2.y * o2);
    o[i] = (uint32_t)(*reinterpret_cast<const unsigned short*>(&lo)) | ((uint32_t)(*reinterpret_cast<const unsigned short*>(&hi)) << 16);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + b * 16);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}
