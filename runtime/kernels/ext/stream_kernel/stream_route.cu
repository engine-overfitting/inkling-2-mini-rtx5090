// Task router-expert-handoff (opus-stream, 2026-11-30): variants of the T=1 router -> w13 handoff.
// Included after decode_kernels.cu (uses its helpers and expert_body_staged).
//
// k_route_quant_v3_nvfp4_m<MODE>: route_quant_v2_body with the same arithmetic (bits) and a different signal point:
//   MODE 0  the original order (softmax and gammas, then ids / grp, then griddepcontrol.launch_dependents)
//   MODE 1  (a) ids / grp written and fenced, launch_dependents, THEN the gate softmax and gammas (only SwiGLU reads them,
//           and SwiGLU waits for w13's completion, which waits for this kernel's completion)
//   MODE 2  (b) launch_dependents at entry; ids / grp written and fenced, then flag[0] = 1 (st.release.gpu). The w13 kernel
//           (k_expert_nvfp4_w13_f) is then resident during the router and spins on flag[0] before it reads grp.
// k_expert_nvfp4_w13_f: wait for flag[0] (acquire), then expert_body_staged<false, 1, 4>; the last CTA to finish resets
//   flag[0..1] (flag[1] counts finished CTAs). The next router writes flag[0] only after its own griddepcontrol.wait,
//   i.e. after this kernel completed. flag: 2 x u32, zero before first use.
// *_dbg variants record %globaltimer: router dbg[0] CTA 0 entry, dbg[1] signal point, dbg[2] gammas written (MODE 1/2);
//   w13 dbg[4 + 4 * cta]: entry, after flag, after body (thread 0).
DEV unsigned long long rh_clock() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
DEV void rh_st_release(unsigned* p, unsigned v) { asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV unsigned rh_ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
template <bool MX, int MODE, bool DBG>
DEV void route_quant_v3_body(const bf16* __restrict__ x, const bf16* __restrict__ W, const float* __restrict__ bias, float route_scale,
                             float* __restrict__ logits, unsigned* __restrict__ counters, int* __restrict__ ids,
                             float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
                             uint8_t* __restrict__ scales, float* __restrict__ amax_out,
                             unsigned* __restrict__ flag, unsigned long long* __restrict__ dbg) {
  if (MODE == 2) pdl_trigger();  // (b): the w13 CTAs launch now and wait on `flag`
  if (DBG && blockIdx.x == 0 && threadIdx.x == 0) dbg[0] = rh_clock();
  __shared__ int last;
  __shared__ float redf[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long* rq = DBG ? dbg + 6000 + 16 * blockIdx.x : nullptr;  // per-CTA router records
  if (DBG && threadIdx.x == 0) rq[0] = rh_clock(), rq[8] = 0;
  if (blockIdx.x == 16) {
    pdl_wait();
    if (DBG && threadIdx.x == 0) rq[2] = rh_clock();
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
    if (DBG && threadIdx.x == 0) rq[3] = rh_clock();  // quantizer done
    return;
  }
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  pdl_wait();
  if (DBG && threadIdx.x == 0) rq[2] = rh_clock();  // past griddepcontrol.wait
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
  if (DBG && threadIdx.x == 0) rq[3] = rh_clock();  // this CTA's logits written (thread 0 = warp 0)
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[0], 1u) == 15;
  }
  if (DBG && threadIdx.x == 0) rq[4] = rh_clock();  // after the cross-CTA atomic
  __syncthreads();
  if (!last || warp != 0) return;
  if (DBG && lane == 0) rq[8] = 1;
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
  if (DBG && lane == 0) rq[5] = rh_clock();  // logits re-read, select computed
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
  if (MODE == 0) {
  // Parallel across lanes 0..7: 1 log1pf + 1 expf instead of 8 serial!
  if (DBG && lane == 0) rq[6] = rh_clock();  // top-8 done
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
  if (DBG && lane == 0) rq[7] = rh_clock();  // softmax done (MODE 0)
  if (lane < 8) {
    ids[lane] = my_id;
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
  if (lane < 8) gammas[lane] = __fmul_rn(expf(__fsub_rn(my_lp, lse)), route_scale);
  __threadfence();
  __syncwarp();
  if (DBG && lane == 0) dbg[1] = rh_clock();
  if (MODE == 2) {
    if (lane == 0) rh_st_release(flag, 1u);
  } else
    pdl_trigger();
  } else {
  if (lane < 8) {
    ids[lane] = my_id;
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
  if (DBG && lane == 0) dbg[1] = rh_clock();
  if (MODE == 2) {
    if (lane == 0) rh_st_release(flag, 1u);
  } else
    pdl_trigger();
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
  if (lane < 8) gammas[lane] = __fmul_rn(expf(__fsub_rn(my_lp, lse)), route_scale);
  if (DBG && lane == 0) dbg[2] = rh_clock();
  }
}

#define RQ3(NAME, MODE, DBG)                                                                                              \
  extern "C" __global__ void __launch_bounds__(256) NAME(const bf16* __restrict__ x, const bf16* __restrict__ W,            \
      const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,      \
      int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,               \
      uint8_t* __restrict__ scales, float* __restrict__ amax_out, unsigned* __restrict__ flag, unsigned long long* dbg) {  \
    route_quant_v3_body<false, MODE, DBG>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out, \
                                          flag, dbg);                                                                      \
  }
RQ3(k_route_quant_v3_nvfp4_m0, 0, false)
RQ3(k_route_quant_v3_nvfp4_m1, 1, false)
RQ3(k_route_quant_v3_nvfp4_m2, 2, false)
RQ3(k_route_quant_v3_nvfp4_m0_dbg, 0, true)
RQ3(k_route_quant_v3_nvfp4_m1_dbg, 1, true)
RQ3(k_route_quant_v3_nvfp4_m2_dbg, 2, true)

template <bool FLAG, bool DBG>
DEV void w13_flag_body(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act,
                       int adiv, const int* __restrict__ grp, const uint64_t* __restrict__ slot_table, long w_off, long s_off,
                       int N, int K, const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out, unsigned* __restrict__ flag,
                       unsigned long long* dbg) {
  unsigned long long* rec = DBG ? dbg + 4 + 4 * (blockIdx.y * gridDim.x + blockIdx.x) : nullptr;
  if (DBG && threadIdx.x == 0) rec[0] = rh_clock();
  if (FLAG) {
    if (threadIdx.x == 0)
      while (rh_ld_acquire(flag) == 0u) __nanosleep(20);
    __syncthreads();
  }
  if (DBG && threadIdx.x == 0) rec[1] = rh_clock();
  expert_body_staged<false, 1, 4>(codes, ascales, amax_act, adiv, grp, slot_table, w_off, s_off, N, K, amax_w, rcp, out);
  if (threadIdx.x == 0) {  // warp 0 is part 0: it reaches here after its outputs (or after the early group return)
    if (DBG) rec[2] = rh_clock();
    if (FLAG && atomicAdd(&flag[1], 1u) == gridDim.x * gridDim.y - 1) {
      flag[1] = 0u;
      flag[0] = 0u;
    }
  }
}
#define W13F(NAME, FLAG, DBG)                                                                                             \
  extern "C" __global__ void __launch_bounds__(128) NAME(                                                                 \
      const uint8_t* __restrict__ codes, const uint8_t* __restrict__ ascales, const float* __restrict__ amax_act, int adiv, \
      const int* __restrict__ grp, const uint64_t* __restrict__ slot_table, long w_off, long s_off, int N, int K,          \
      const float* __restrict__ amax_w, float rcp, bf16* __restrict__ out, unsigned* __restrict__ flag, unsigned long long* dbg) { \
    w13_flag_body<FLAG, DBG>(codes, ascales, amax_act, adiv, grp, slot_table, w_off, s_off, N, K, amax_w, rcp, out, flag, dbg); \
  }
W13F(k_expert_nvfp4_w13_f, true, false)
W13F(k_expert_nvfp4_w13_f_dbg, true, true)
W13F(k_expert_nvfp4_w13_n_dbg, false, true)

// ================================================================================================
// Task router-latency (opus-stream): k_route_fast_nvfp4 - the same routing chain, shorter.
//  - every logits CTA computes its rows' select value sel = sigmoid(logit) + bias itself (bias preloaded before the
//    wait), and writes logit and sel; the last CTA no longer evaluates 128 sigmoids after the handoff.
//  - top-8 by rank instead of 8 rounds of warp argmax: thread i of the last CTA counts the j with sel[j] > sel[i] or
//    (sel[j] == sel[i] and j < i) - the same order as the argmax loop (descending, ties to the lower index) - and the
//    threads with rank < 8 publish (id, logit) at position rank.
//  - ids / grp written and signalled before the gate softmax (variant (a) of router-expert-handoff).
// Same ids, gammas, grp, codes and scales as k_route_quant_v2_nvfp4 (same float operations on the same values).
// `logits` must hold 256 floats (row 0 logits, then sel).
// ================================================================================================
template <bool MX, bool DBG, bool PF = false>
DEV void route_fast_body(const bf16* __restrict__ x, const bf16* __restrict__ W, const float* __restrict__ bias, float route_scale,
                         float* __restrict__ logits, unsigned* __restrict__ counters, int* __restrict__ ids,
                         float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
                         uint8_t* __restrict__ scales, float* __restrict__ amax_out, unsigned long long* __restrict__ dbg,
                         const uint64_t* __restrict__ pf_list = nullptr, int pf_n = 0, int pf_bytes = 0,
                         const int* __restrict__ pred = nullptr, const uint64_t* __restrict__ ptable = nullptr,
                         int* __restrict__ hist_out = nullptr, uint64_t res_lo = 0, uint64_t res_hi = ~0ull) {
  if (PF && blockIdx.x >= 17 && pred != nullptr) {
    // predicted-expert prefetch: experts pred[0 .. pf_n) of this layer (slot pointers from its slot table), w13 codes +
    // scales (pf_bytes from the slot base) into L2, 32 KB per request, before griddepcontrol.wait
    const int nc = (pf_bytes + 32767) / 32768, total = pf_n * nc;
    for (int r = (blockIdx.x - 17) * 32 + (threadIdx.x & 31); threadIdx.x < 32 && r < total; r += (gridDim.x - 17) * 32) {
      const int e = r / nc, c = r % nc;
      const unsigned sz = (unsigned)min(32768, pf_bytes - c * 32768);
      const uint64_t base = ptable[pred[e] & 127];
      if (base < res_lo || base >= res_hi) continue;  // not a device-resident slot (e.g. a host alias): no prefetch
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + (uint64_t)c * 32768), "r"(sz) : "memory");
    }
    return;
  }
  if (PF && blockIdx.x >= 17) {
    // prefetch CTAs: bulk-prefetch pf_bytes from each of the pf_n predicted expert slots into L2, 32 KB per request,
    // the requests spread over (gridDim.x - 17) x 32 lanes; issued before griddepcontrol.wait (no data dependency)
    const int nc = (pf_bytes + 32767) / 32768, total = pf_n * nc;
    for (int r = (blockIdx.x - 17) * 32 + (threadIdx.x & 31); threadIdx.x < 32 && r < total; r += (gridDim.x - 17) * 32) {
      const int e = r / nc, c = r % nc;
      const unsigned sz = (unsigned)min(32768, pf_bytes - c * 32768);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pf_list[e] + (uint64_t)c * 32768), "r"(sz) : "memory");
    }
    return;
  }
  __shared__ int last;
  __shared__ float redf[32];
  __shared__ float ssel[128], slog[128];
  __shared__ int pick_id[8];
  __shared__ float pick_xl[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long* rq = DBG ? dbg + 6000 + 16 * blockIdx.x : nullptr;
  if (DBG && threadIdx.x == 0) rq[0] = rh_clock(), rq[8] = 0;
  if (blockIdx.x == 16) {
    pdl_wait();
    if (DBG && threadIdx.x == 0) rq[2] = rh_clock();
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
    if (DBG && threadIdx.x == 0) rq[3] = rh_clock();  // quantizer done
    return;
  }
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  const float bn = bias[n];
  pdl_wait();
  if (DBG && threadIdx.x == 0) rq[2] = rh_clock();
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
  if (lane == 0) {
    logits[n] = acc;
    logits[128 + n] = __fadd_rn(sigmoidf_t(acc), bn);
  }
  if (DBG && threadIdx.x == 0) rq[3] = rh_clock();
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[0], 1u) == 15;
  }
  __syncthreads();
  if (DBG && threadIdx.x == 0) rq[4] = rh_clock();
  if (!last) return;
  if (DBG && threadIdx.x == 0) rq[8] = 1;
  __threadfence();
  const int t = threadIdx.x;
  if (t < 128) ssel[t] = __ldcg(&logits[128 + t]);
  else slog[t - 128] = __ldcg(&logits[t - 128]);
  __syncthreads();
  if (DBG && threadIdx.x == 0) rq[5] = rh_clock();
  {  // rank of element i = t >> 1: the two threads of a pair scan the even / odd j (distinct banks), then add
    const int i = t >> 1, h = t & 1;
    const float si = ssel[i];
    int rank = 0;
#pragma unroll 8
    for (int k = 0; k < 64; ++k) {
      const int j = 2 * k + h;
      const float o = ssel[j];
      rank += (o > si) || (o == si && j < i);
    }
    rank += __shfl_xor_sync(0xffffffff, rank, 1);
    if (h == 0 && rank < 8) pick_id[rank] = i, pick_xl[rank] = slog[i];
  }
  __syncthreads();
  if (DBG && threadIdx.x == 0) rq[6] = rh_clock();
  if (warp != 0) return;
  const int my_id = lane < 8 ? pick_id[lane] : 0;
  const float my_xl = lane < 8 ? pick_xl[lane] : 0.0f;
  if (lane < 8) {
    ids[lane] = my_id;
    if (PF && hist_out != nullptr) hist_out[lane] = my_id;  // routing history (predictor input of later visits)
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
  if (DBG && lane == 0) dbg[1] = rh_clock();
  pdl_trigger();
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
  if (lane < 8) gammas[lane] = __fmul_rn(expf(__fsub_rn(my_lp, lse)), route_scale);
  if (DBG && lane == 0) rq[7] = rh_clock();
}
#define RQF(NAME, DBG)                                                                                                    \
  extern "C" __global__ void __launch_bounds__(256) NAME(const bf16* __restrict__ x, const bf16* __restrict__ W,            \
      const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,      \
      int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,               \
      uint8_t* __restrict__ scales, float* __restrict__ amax_out, unsigned* __restrict__ flag, unsigned long long* dbg) {  \
    route_fast_body<false, DBG>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out, dbg); \
  }
RQF(k_route_fast_nvfp4, false)
RQF(k_route_fast_nvfp4_dbg, true)

#define RQFP(NAME, DBG)                                                                                                   \
  extern "C" __global__ void __launch_bounds__(256) NAME(const bf16* __restrict__ x, const bf16* __restrict__ W,            \
      const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,      \
      int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,               \
      uint8_t* __restrict__ scales, float* __restrict__ amax_out, unsigned* __restrict__ flag, unsigned long long* dbg,    \
      const uint64_t* __restrict__ pf_list, int pf_n, int pf_bytes) {                                                     \
    route_fast_body<false, DBG, true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out, dbg, \
                                      pf_list, pf_n, pf_bytes);                                                           \
  }
RQFP(k_route_fast_pf_nvfp4, false)

// predicted-expert prefetch from the routing history (engine variant): pred = 8 ids of an earlier routing, ptable = the
// layer's slot table, hist_out = where this routing's ids are kept for later visits.
extern "C" __global__ void __launch_bounds__(256) k_route_fast_pfh_nvfp4(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out, const int* __restrict__ pred, const uint64_t* __restrict__ ptable,
    int pf_n, int pf_bytes, int* __restrict__ hist_out, uint64_t res_lo, uint64_t res_hi) {
  route_fast_body<false, false, true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out, nullptr,
                                      nullptr, pf_n, pf_bytes, pred, ptable, hist_out, res_lo, res_hi);
}
// MXFP8 layers (20-23): the same chain; CTA 16 runs main's MXFP8 activation quantizer (the MX branch above).
extern "C" __global__ void __launch_bounds__(256) k_route_fast_mxfp8(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out, unsigned* __restrict__ flag, unsigned long long* dbg) {
  route_fast_body<true, false>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out, nullptr);
}
extern "C" __global__ void __launch_bounds__(256) k_route_fast_pfh_mxfp8(const bf16* __restrict__ x, const bf16* __restrict__ W,
    const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,
    int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ amax_out, const int* __restrict__ pred, const uint64_t* __restrict__ ptable,
    int pf_n, int pf_bytes, int* __restrict__ hist_out, uint64_t res_lo, uint64_t res_hi) {
  route_fast_body<true, false, true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out, nullptr,
                                     nullptr, pf_n, pf_bytes, pred, ptable, hist_out, res_lo, res_hi);
}

// ================================================================================================
// Task verify-clean-floor (opus-stream): k_route_fast_m_{nvfp4,mxfp8} - k_route_quant_m for a 2..8-token verify step
// with router-latency's shorter chain per token. grid (17, T), block 256.
//   CTAs (0..15, t): logits of token t and their select values sel = sigmoid(logit) + bias (bias loaded before the
//     wait); logits in logits_all row t, sel in row 8 + t (the scratch has t_max + 8 >= 16 rows; the caller checks).
//   The last CTA of token t (counters[t]) ranks the 128 select values (pairwise rank = the argmax loop's order),
//     writes ids, counts finished tokens in counters[T]; the CTA that finishes the last token runs k_group's grouping
//     over the 8T rows and triggers dependents; every token CTA then computes its gate softmax (main's arithmetic).
//   CTA (16, t): the w13 input quantizer of row t (k_route_quant_m's).
// Same ids, gammas, grp, codes, scales and amax as k_route_quant_m / k_router + k_group + k_quant_*.
// ================================================================================================
template <bool MX, bool PF = false>
DEV void route_fast_m_body(const bf16* __restrict__ xall, const bf16* __restrict__ W, const float* __restrict__ bias, float route_scale,
                           float* __restrict__ logits_all, unsigned* __restrict__ counters, int* __restrict__ ids,
                           float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes_all,
                           uint8_t* __restrict__ scales_all, float* __restrict__ amax_all,
                           const int* __restrict__ pred = nullptr, const uint64_t* __restrict__ ptable = nullptr,
                           int pf_n = 0, int pf_bytes = 0, int* __restrict__ hist_out = nullptr,
                           uint64_t res_lo = 0, uint64_t res_hi = ~0ull) {
  if (PF && blockIdx.x >= 17) {
    // task verify-clean-floor (opus-vfloor): predicted-expert prefetch for 2..8-row steps. pred = an earlier multi-row
    // routing of this layer: pred[0] = its row count R, pred[1 + 8 r + k] = its ids. The pf_n experts named by the most
    // rows (ties to the lower id) have their w13 (pf_bytes from the slot base) bulk-prefetched into L2, 32 KB per
    // request, before griddepcontrol.wait. Bytes into L2 only: the routing and every output are unchanged.
    if (blockIdx.y != 0) return;
    __shared__ int votes[128];
    __shared__ int top[8];
    const int R = min(pred[0], 8);
    if (threadIdx.x < 128) votes[threadIdx.x] = 0;
    __syncthreads();
    if (threadIdx.x < 8 * R) atomicAdd(&votes[pred[1 + threadIdx.x] & 127], 1);
    __syncthreads();
    if (threadIdx.x < 128) {
      const int v = votes[threadIdx.x], i = threadIdx.x;
      int rank = 0;
      for (int j = 0; j < 128; ++j) {
        const int o = votes[j];
        rank += (o > v) || (o == v && j < i);
      }
      if (rank < 8) top[rank] = v > 0 ? i : -1;
    }
    __syncthreads();
    const int np = min(pf_n, 8);
    const int nc = (pf_bytes + 32767) / 32768, total = np * nc;
    for (int r = (blockIdx.x - 17) * 32 + (threadIdx.x & 31); threadIdx.x < 32 && r < total; r += (gridDim.x - 17) * 32) {
      const int e = r / nc, c = r % nc;
      if (top[e] < 0) continue;
      const unsigned sz = (unsigned)min(32768, pf_bytes - c * 32768);
      const uint64_t base = ptable[top[e]];
      if (base < res_lo || base >= res_hi) continue;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + (uint64_t)c * 32768), "r"(sz) : "memory");
    }
    return;
  }
  __shared__ int last;
  __shared__ float redf[32];
  __shared__ int sid[64], gof[64], cnt_first[2], fin;
  __shared__ float ssel[128], slog[128];
  __shared__ int pick_id[8];
  __shared__ float pick_xl[8];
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
  float* selrow = logits_all + (long)(8 + tok) * 128;
  const int n = blockIdx.x * 8 + warp;
  const bf16* w = W + (long)n * 2304;
  uint4 wpre[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) wpre[i] = *reinterpret_cast<const uint4*>(w + lane * 8 + 256 * i);
  const float bn = bias[n];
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
  if (lane == 0) {
    logits[n] = acc;
    selrow[n] = __fadd_rn(sigmoidf_t(acc), bn);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(&counters[tok], 1u) == 15;
  }
  __syncthreads();
  if (!last) return;  // CTA-uniform
  __threadfence();
  const int t = threadIdx.x;
  if (t < 128) ssel[t] = __ldcg(&selrow[t]);
  else slog[t - 128] = __ldcg(&logits[t - 128]);
  __syncthreads();
  {
    const int i = t >> 1, h = t & 1;
    const float si = ssel[i];
    int rank = 0;
#pragma unroll 8
    for (int k = 0; k < 64; ++k) {
      const int j = 2 * k + h;
      const float o = ssel[j];
      rank += (o > si) || (o == si && j < i);
    }
    rank += __shfl_xor_sync(0xffffffff, rank, 1);
    if (h == 0 && rank < 8) pick_id[rank] = i, pick_xl[rank] = slog[i];
  }
  __syncthreads();
  if (warp == 0) {
    if (lane < 8) ids[tok * 8 + lane] = pick_id[lane];
    if (PF && hist_out != nullptr) {
      if (lane < 8) hist_out[1 + tok * 8 + lane] = pick_id[lane];
      if (lane == 0 && tok == 0) hist_out[0] = T;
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
  if (fin) {  // CTA-uniform: this CTA finished the last token
    __threadfence();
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
    __threadfence();
    __syncthreads();
    pdl_trigger();
  }
  if (warp == 0) {  // gate softmax of this token (k_route_quant_m's arithmetic), after the ids are out
    const int my_id = lane < 8 ? pick_id[lane] : 0;
    const float my_xl = lane < 8 ? pick_xl[lane] : 0.0f;
    (void)my_id;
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
    if (lane < 8) gammas[tok * 8 + lane] = __fmul_rn(expf(__fsub_rn(my_lp, lse)), route_scale);
  }
}
#define RQFM(NAME, MX)                                                                                                    \
  extern "C" __global__ void __launch_bounds__(256) NAME(const bf16* __restrict__ x, const bf16* __restrict__ W,            \
      const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,      \
      int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,               \
      uint8_t* __restrict__ scales, float* __restrict__ amax_out) {                                                       \
    route_fast_m_body<MX>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out);          \
  }
RQFM(k_route_fast_m_nvfp4, false)
RQFM(k_route_fast_m_mxfp8, true)
// grid (17 + P, T): CTAs x >= 17 of row 0 are the predicted-expert prefetch CTAs (see route_fast_m_body); the routing
// writes its ids to hist_out for later visits.
#define RQFMPF(NAME, MX)                                                                                                  \
  extern "C" __global__ void __launch_bounds__(256) NAME(const bf16* __restrict__ x, const bf16* __restrict__ W,            \
      const float* __restrict__ bias, float route_scale, float* __restrict__ logits, unsigned* __restrict__ counters,      \
      int* __restrict__ ids, float* __restrict__ gammas, int* __restrict__ grp, uint8_t* __restrict__ codes,               \
      uint8_t* __restrict__ scales, float* __restrict__ amax_out, const int* __restrict__ pred,                            \
      const uint64_t* __restrict__ ptable, int pf_n, int pf_bytes, int* __restrict__ hist_out, uint64_t res_lo,           \
      uint64_t res_hi) {                                                                                                  \
    route_fast_m_body<MX, true>(x, W, bias, route_scale, logits, counters, ids, gammas, grp, codes, scales, amax_out,     \
                                pred, ptable, pf_n, pf_bytes, hist_out, res_lo, res_hi);                                  \
  }
RQFMPF(k_route_fast_mpf_nvfp4, false)
RQFMPF(k_route_fast_mpf_mxfp8, true)
