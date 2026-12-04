// Fused far-KV repair inside the single-row global-attention scan (task quality-1m-default, item 1).
// Built only with the runtime's non-default Cargo feature `far-repair` (nvcc -cubin -arch=sm_120a -O3).
//
// The separate repair pass of far-repair-hot-region (repair_kernels.cu, far_repair_partial2) re-read every far
// NVFP4 key to score it (4.06 GB per token at ~950k, 3.0 ms), radix-selected an exact per-extent top-k (1.6 ms)
// and then corrected (1.35-2.5 ms). Here the scan, which computes exactly those scores anyway, does it all:
//
//   1. selection by attention weight, not by rank: a far key is a candidate for (query head h) when its NVFP4
//      score s (log2 units) satisfies  s >= lse_prev[h] * log2(e) - T, i.e. its weight relative to the previous
//      token's normalizer of the same visit and head is at least 2^-T. Candidates are appended to a small
//      per-CTA list in shared memory (at most CAP; the rest is counted as overflow).
//   2. after the CTA's 4 warp partials are merged (the unchanged canonical scan), each candidate whose exact FP8
//      row is resident in the hot region replaces its NVFP4 contribution in the CTA partial (m, l, o):
//        l += 2^(s_new - m) - 2^(s_old - m),   o += 2^(s_new - m) v_new - 2^(s_old - m) v_old
//      (fp32, shared-memory atomics; the scan's own contribution used f16-rounded weights, the difference
//      is ~2^-11 of that key's weight). A candidate that is not resident sets its bit in the request bitmap
//      and is promoted between steps by hot_compact / hot_victims / hot_insert (repair_kernels.cu), exactly as
//      in far-repair-hot-region; a hit sets the slot's LRU stamp.
//   With T = -inf (or lse_prev = +inf) there are no candidates and the output is bit-identical to
//   attn_scanC_q1_c1024.
//
// Far rows: the packed extents are the first ones of the log, so far row index = key position. The plane of
// the hot region is stream * 8 + kv head; hot row = [128 B K e4m3][128 B V e4m3] of that kv head.
#include "../kernel_attention/attn_kernels.cu"

#define SR_CAP 1024

struct HotScan {
  const unsigned char* kv;
  const int* slot_of;   // [64][R]
  unsigned* stamp;      // [total_slots]
  unsigned* req;        // [64][R/32]
  unsigned* sel;        // [64][R/32]
  float* stats;         // [64][4]: hit pairs, missed pairs, hit mass, missed mass (mass vs lse_prev)
  unsigned* counts;     // [64][2]: candidates, overflowed candidates
  const float* lse_prev;  // [24] natural log, this visit's previous row
  const int* plane_off;   // [65] prefix sum of per-plane hot capacities
  uint2* cand_g;          // unused in scan_repair.cu (layout parity with scanm_repair.cu)
  int C;
  int R;
  int step;
  int far_rows;         // keys < far_rows are packed (NVFP4)
  float T;              // log2 units: candidates (repaired if resident, else promoted)
  float Ts;             // log2 units, <= T: strong candidates, kept first when the list overflows
  int flags;
  int pad_;
};

__device__ __forceinline__ float e4m3_1(uint32_t byte) {
  return __half2float(__ushort_as_half((uint16_t)(cvt_e4m3x2((uint16_t)(byte & 0xff)) & 0xffff)));
}
__device__ __forceinline__ float2 e2m1_2(uint32_t byte) {
  return unpack_f16x2(cvt_e2m1x2(byte & 0xff));
}

extern "C" __global__ void __launch_bounds__(128) attn_scanR_q1_c1024(Ext X, const uint16_t* __restrict__ q,
                                                                      const uint16_t* __restrict__ bias, int p0,
                                                                      float* __restrict__ part, HotScan H) {
  constexpr int NQ = 1, CHUNK = 1024;
  constexpr int NT = (3 * NQ + 7) / 8;
  constexpr int COLS = 3 * NQ;
  constexpr int WKEYS = CHUNK / 4;
  extern __shared__ __align__(16) unsigned char smraw[];
  ScanSmemB<NQ>& sm = *reinterpret_cast<ScanSmemB<NQ>*>(smraw);
  float* qf = reinterpret_cast<float*>(smraw + sizeof(ScanSmemB<NQ>));   // [3][HD] f16-rounded q
  uint2* cand = reinterpret_cast<uint2*>(qf + 3 * HD);                     // [SR_CAP] (key | col << 30, score bits)
  __shared__ unsigned s_n, s_w;  // strong entries fill cand[] upward, weak entries downward
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int kh = blockIdx.x, chunk = blockIdx.y;
  const int kmax = p0 + NQ - 1;
  const int kbeg = chunk * CHUNK + warp * WKEYS, kend = min(kbeg + WKEYS, kmax + 1);
  const bool any_far = chunk * CHUNK < H.far_rows;
  RawStep cur;
  if (kbeg < kend) load_step(X, kbeg, kmax, kh, g, t, cur);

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
  if (any_far) {
    for (int i = threadIdx.x; i < 3 * HD; i += blockDim.x)
      qf[i] = __half2float(__float2half_rn(bf2f(q[(long)(kh * 3 + i / HD) * HD + i % HD])));
  }
  if (threadIdx.x == 0) s_n = 0, s_w = 0;
  __syncthreads();

  float m[NT][2], l[NT][2], o[8][NT][4], thr[NT][2], ths[NT][2];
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
      thr[nt][c] = cvalid[nt][c] ? fmaf(H.lse_prev[chead[nt][c]], LOG2E, -H.T) : INFINITY;
      ths[nt][c] = cvalid[nt][c] ? fmaf(H.lse_prev[chead[nt][c]], LOG2E, -H.Ts) : INFINITY;
    }
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) o[mt][nt][0] = o[mt][nt][1] = o[mt][nt][2] = o[mt][nt][3] = 0.f;
  }

  for (int k0 = kbeg; k0 < kend; k0 += 16) {
    RawStep nxt;
    if (k0 + 16 < kend) load_step(X, k0 + 16, kmax, kh, g, t, nxt);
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
    const bool far_step = cur.dt == DT_NV4 && k0 < H.far_rows;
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
          // ---- fused selection: far keys whose weight vs the previous normalizer is >= 2^-T ----
          if (far_step && v2[hh] >= thr[nt][c]) {
            const uint2 ent = make_uint2((unsigned)key | ((unsigned)(nt * 8 + 2 * t + c) << 30), __float_as_uint(v2[hh]));
            if (v2[hh] >= ths[nt][c]) {
              const unsigned slot = atomicAdd(&s_n, 1u);
              if (slot < SR_CAP) cand[slot] = ent;  // may overwrite a weak entry: strong wins
            } else {
              const unsigned w = atomicAdd(&s_w, 1u);
              const unsigned slot = SR_CAP - 1 - w;
              if (w < SR_CAP && slot >= *(volatile unsigned*)&s_n) cand[slot] = ent;
            }
          }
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

  // ---- fused correction of the candidates from the hot region (warp per candidate, lane per 4 dims) ----
  const unsigned ns = min(s_n, (unsigned)SR_CAP), nw = min(s_w, (unsigned)SR_CAP - ns), ncand = s_n + s_w;
  if (ncand > 0) {
    const int p = X.stream * NKV + kh, d0 = 4 * lane, W = H.R >> 5;
    const unsigned n = ns + nw;
    float st_hit = 0.f, st_miss = 0.f, st_mhit = 0.f, st_mmiss = 0.f;
    for (unsigned i = warp; i < n; i += 4) {
      const uint2 ent = cand[i < ns ? i : SR_CAP - 1 - (i - ns)];
      const int key = (int)(ent.x & 0x3fffffffu), col = (int)(ent.x >> 30);
      const float s_old = __uint_as_float(ent.y);
      const int slot = H.slot_of[(long)p * H.R + key];
      const unsigned bit = 1u << (key & 31);
      const float wmass = ex2(s_old - H.lse_prev[kh * 3 + col] * LOG2E);
      if (lane == 0) atomicOr(&H.sel[(long)p * W + (key >> 5)], bit);
      if (slot < 0) {
        if (lane == 0) { atomicOr(&H.req[(long)p * W + (key >> 5)], bit); st_miss += 1.f, st_mmiss += wmass; }
        continue;
      }
      const long pbase = H.plane_off ? (long)H.plane_off[p] : (long)p * H.C;
      if (lane == 0) { H.stamp[pbase + slot] = (unsigned)H.step; st_hit += 1.f, st_mhit += wmass; }
      const uint8_t* hr = H.kv + (pbase + slot) * 256;
      const uint32_t kw = *reinterpret_cast<const uint32_t*>(hr + d0);
      const uint32_t vw = *reinterpret_cast<const uint32_t*>(hr + 128 + d0);
      int dt;
      const uint8_t* vr = row_ptr(X, key, 1, &dt);
      const uint32_t vc = *reinterpret_cast<const uint16_t*>(vr + kh * 64 + 2 * lane);
      const float vsc = e4m3_1(vr[512 + kh * 8 + (lane >> 2)]);
      const float2 o01 = e2m1_2(vc), o23 = e2m1_2(vc >> 8);
      const float vo[4] = {o01.x * vsc, o01.y * vsc, o23.x * vsc, o23.y * vsc};
      float vn[4], a = 0.f;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
        vn[nn] = e4m3_1(vw >> (8 * nn));
        a = fmaf(qf[col * HD + d0 + nn], e4m3_1(kw >> (8 * nn)), a);
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
      const float s_new = a * INV_SQRT_HD * LOG2E;
      float* B = sm.buf[col];
      const float mm = B[0];
      const float wn = ex2(s_new - mm), wo = ex2(s_old - mm);
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) atomicAdd(&B[2 + d0 + nn], wn * vn[nn] - wo * vo[nn]);
      if (lane == 0) atomicAdd(&B[1], wn - wo);
    }
    if (lane == 0) {
      if (st_hit + st_miss > 0.f) {
        atomicAdd(&H.stats[p * 4 + 0], st_hit), atomicAdd(&H.stats[p * 4 + 1], st_miss);
        atomicAdd(&H.stats[p * 4 + 2], st_mhit), atomicAdd(&H.stats[p * 4 + 3], st_mmiss);
      }
    }
    if (threadIdx.x == 0) {
      atomicAdd(&H.counts[p * 2 + 0], ncand);
      if (ncand > n) atomicAdd(&H.counts[p * 2 + 1], ncand - n);
    }
    __syncthreads();
  }
  float* dst = part + ((long)chunk * NKV + kh) * COLS * (2 + HD);
  for (int idx = threadIdx.x; idx < COLS * (2 + HD); idx += blockDim.x) dst[idx] = sm.buf[idx / (2 + HD)][idx % (2 + HD)];
}
