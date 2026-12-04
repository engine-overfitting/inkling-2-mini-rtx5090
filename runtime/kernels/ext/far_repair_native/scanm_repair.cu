// Fused far-KV repair inside the scanm global decode / verify scan (task fused-repair-default, opus-q1m).
// Built only with the runtime's feature `far-repair`. This file includes scanm_kernels.cu (opus-scan) and adds
// scanMR_body = scanM_body (copied, unchanged arithmetic) plus, as in scan_repair.cu for scanC:
//   - in every far NVFP4 stage, keys whose log2 score is >= lse_prev * log2(e) - T go to a per-CTA candidate
//     list (strong ones, >= ... - Ts, fill it from the front and win on overflow; weak ones from the back);
//   - after the key groups of a column group are merged (B holds that group's chunk partial), every candidate of
//     the group whose FP8 row is in the hot region replaces its NVFP4 contribution in B:
//       l += 2^(s_new - m) - 2^(s_old - m),  o += 2^(s_new - m) v_new - 2^(s_old - m) v_old
//     a miss sets the request bitmap; selection bitmap, LRU stamps and statistics as in far-repair-hot-region.
// Rows: column = row * 3 + head-in-group; lse_prev is the previous forward's last row for every row of a block.
// T = -inf (lse_prev = +inf) selects nothing and the output equals the plain scanm kernel.
#include "../multirow_scan/scanm_kernels.cu"

struct HotScan {
  const unsigned char* kv;
  const int* slot_of;
  unsigned* stamp;
  unsigned* req;
  unsigned* sel;
  float* stats;
  unsigned* counts;
  const float* lse_prev;  // [2][8][24] natural-log lse: [0] = prev step, [1] = 2 steps ago (offset +192 floats)
  const int* plane_off;   // [65] prefix sum of per-plane hot capacities (total slots = plane_off[64])
  uint2* cand_g;          // optional global-memory candidate list [(nchunks * 8) * SR_CAP] when GMEM_CAND=1
  int C;
  int R;
  int step;
  int far_rows;
  float T;
  float Ts;
  int flags;  // bit 0: promote only strong misses; bit 1: K-only; bits 8..19: LRU hit bonus
  int pad_;
};

__device__ __forceinline__ float e4m3_1f(uint32_t byte) {
  return __half2float(__ushort_as_half((uint16_t)(cvt_e4m3x2(byte & 0xffu) & 0xffff)));
}

// Correct the candidates of columns [c0, c0 + nc) in the merged partial B (natural dim order). Warp per candidate.
// Disjoint strong [0..SR_CAP_S) and weak [SR_CAP_S..SR_CAP) zones avoid concurrent overwrite races.
template <int SR_CAP>
__device__ __forceinline__ void repair_group(const Ext& X, const uint16_t* __restrict__ q, const HotScan& H, float* B,
                                             const uint2* cand, const unsigned* cnt, int kh, int c0, int nc,
                                             int warp, int lane, int NW, bool count) {
  constexpr unsigned SR_CAP_S = (unsigned)(SR_CAP * 3 / 4);
  constexpr unsigned SR_CAP_W = (unsigned)(SR_CAP - SR_CAP_S);
  const unsigned ns = min(cnt[0], SR_CAP_S), nw = min(cnt[1], SR_CAP_W), n = ns + nw;
  if (n == 0) return;
  const int p = X.stream * NKV + kh, d0 = 4 * lane, W = H.R >> 5;
  float st_hit = 0.f, st_miss = 0.f, st_mhit = 0.f, st_mmiss = 0.f;
  for (unsigned i = warp; i < n; i += NW) {
    const uint2 ent = cand[i < ns ? i : SR_CAP_S + (i - ns)];
    const int key = (int)(ent.x & 0x3ffffffu), col = (int)(ent.x >> 26);
    if (col < c0 || col >= c0 + nc) continue;
    const float s_old = __uint_as_float(ent.y);
    float* Bc = B + (col - c0) * (2 + HD);
    const float mm = Bc[0];
    // Drop stale early-stage candidates that fell below chunk max - T once a spike raised mm.
    if (s_old < mm - H.T) continue;
    const int row = col / 3, head = kh * 3 + col % 3;
    const int slot = H.slot_of[(long)p * H.R + key];
    const unsigned bit = 1u << (key & 31);
    const float lref = fmaxf(H.lse_prev[head] * LOG2E, mm);
    const float wmass = ex2(s_old - lref);
    if (lane == 0) atomicOr(&H.sel[(long)p * W + (key >> 5)], bit);
    if (slot < 0) {
      const bool admit = !(H.flags & 1) || i < ns;
      if (lane == 0) { if (admit) atomicOr(&H.req[(long)p * W + (key >> 5)], bit); st_miss += 1.f, st_mmiss += wmass; }
      continue;
    }
    // bits 8..19 of flags: LRU bonus of a hit (a row that was used again outlives fresh inserts by that many steps)
    const long pbase = H.plane_off ? (long)H.plane_off[p] : (long)p * H.C;
    if (lane == 0) { H.stamp[pbase + slot] = (unsigned)(H.step + ((H.flags >> 8) & 0xfff)); st_hit += 1.f, st_mhit += wmass; }
    const bool k_only = (H.flags & 2) != 0;
    const uint8_t* hr = H.kv + (pbase + slot) * 256;
    const uint32_t kw = *reinterpret_cast<const uint32_t*>(hr + d0);
    const uint32_t vw = k_only ? 0u : *reinterpret_cast<const uint32_t*>(hr + 128 + d0);
    const int ext = key / X.E;
    const uint8_t* vr = reinterpret_cast<const uint8_t*>(X.base[ext]) + (long)(2 * X.stream + 1) * X.E * ROWB_NV
                        + (long)(key % X.E) * ROWB_NV;
    const uint32_t vc = *reinterpret_cast<const uint16_t*>(vr + kh * 64 + 2 * lane);
    const float vsc = e4m3_1f(vr[512 + kh * 8 + (lane >> 2)]);
    const float2 o01 = unpack_f16x2(cvt_e2m1x2(vc & 0xffu)), o23 = unpack_f16x2(cvt_e2m1x2((vc >> 8) & 0xffu));
    const float vo[4] = {o01.x * vsc, o01.y * vsc, o23.x * vsc, o23.y * vsc};
    const uint16_t* qp = q + ((long)row * NH + head) * HD + d0;
    float vn[4], a = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      vn[k] = k_only ? vo[k] : e4m3_1f(vw >> (8 * k));
      a = fmaf(__half2float(__float2half_rn(bf2f(qp[k]))), e4m3_1f(kw >> (8 * k)), a);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
    const float s_new = a * (0.08838834764831845f * LOG2E);
    const float wn = ex2(s_new - mm), wo = ex2(s_old - mm);
#pragma unroll
    for (int k = 0; k < 4; ++k) atomicAdd(&Bc[2 + d0 + k], wn * vn[k] - wo * vo[k]);
    if (lane == 0) atomicAdd(&Bc[1], wn - wo);
  }
  if (lane == 0 && st_hit + st_miss > 0.f) {
    atomicAdd(&H.stats[p * 4 + 0], st_hit), atomicAdd(&H.stats[p * 4 + 1], st_miss);
    atomicAdd(&H.stats[p * 4 + 2], st_mhit), atomicAdd(&H.stats[p * 4 + 3], st_mmiss);
  }
  if (count && warp == 0 && lane == 0) {
    const unsigned tot = cnt[0] + cnt[1];
    const unsigned dropped = (cnt[0] > SR_CAP_S ? cnt[0] - SR_CAP_S : 0u) + (cnt[1] > SR_CAP_W ? cnt[1] - SR_CAP_W : 0u);
    atomicAdd(&H.counts[p * 2 + 0], tot);
    if (dropped > 0u) atomicAdd(&H.counts[p * 2 + 1], dropped);
  }
  __syncthreads();
}

// float TAU: lazy-rescale threshold in log2 units (P <= 2^TAU)
template <int NT, int CG, int KG, int SK, int NS, int FLAGS, int SR_CAP, int GMEM_CAND = 0>
__device__ __forceinline__ void scanMR_body(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0,
                                            int nq, int chunk, float* __restrict__ part, const HotScan& H) {
  using C = ScanM<NT, CG, KG, SK, NS, FLAGS>;
  constexpr int NTW = C::NTW, R = C::R, NW = C::NW;
  constexpr float TAU = (FLAGS & 1) ? 0.f : 8.f;
  extern __shared__ __align__(128) unsigned char smraw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cg = warp % CG, kg = warp / CG;
  const int kh = blockIdx.x, ci = blockIdx.y;
  const int ncols = 3 * nq;
  const int kmax = p0 + nq - 1;
  const int kbeg = ci * chunk, kend = min(kbeg + chunk, kmax + 1);  // keys [kbeg, kend)
  const int nst = (kend - kbeg + SK - 1) / SK;
  unsigned char* qs_b = smraw + (C::STAGES_B);
  unsigned long long* tb = reinterpret_cast<unsigned long long*>(qs_b + C::QBYTES);
  unsigned char* td = reinterpret_cast<unsigned char*>(tb + MAXEXT);
  const uint32_t stage0 = smem_u32(smraw), qs0 = smem_u32(qs_b);
  const int e0 = kbeg / X.E;
  {
    const int ne = (kend - 1) / X.E - e0 + 1;
    if (tid < ne) tb[tid] = X.base[e0 + tid], td[tid] = X.dtype[e0 + tid];
  }
  // q fragments: qs[nt][j][lane] = {Q'[col][32t+4j .. +1], Q'[col][32t+4j+2 .. +3]}, col = nt*8 + g
  for (int idx = tid; idx < NT * 8 * 32; idx += NW * 32) {
    const int ln = idx & 31, j = (idx >> 5) & 7, nt = idx >> 8;
    const int col = nt * 8 + (ln >> 2);
    const int d = (FLAGS & 8) ? 16 * j + 2 * (ln & 3) : 32 * (ln & 3) + 4 * j;  // first dim of b0
    const int d2 = (FLAGS & 8) ? d + 8 : d + 2;                                   // first dim of b1
    uint32_t w0 = 0, w1 = 0;
    if (col < ncols) {
      const uint16_t* qp = q + ((long)(col / 3) * NH + kh * 3 + col % 3) * HD;
      const float qs = (FLAGS & 2) ? QSCALE * QREST : QSCALE;  // f16 QK: the whole scale goes into q
      w0 = pack_f16x2(bf2f(qp[d]) * qs, bf2f(qp[d + 1]) * qs);
      w1 = pack_f16x2(bf2f(qp[d2]) * qs, bf2f(qp[d2 + 1]) * qs);
    }
    *reinterpret_cast<uint2*>(qs_b + idx * 8) = make_uint2(w0, w1);
  }
  uint2* cand = GMEM_CAND
                    ? (H.cand_g + ((size_t)ci * NKV + (size_t)kh) * (size_t)SR_CAP)
                    : reinterpret_cast<uint2*>(smraw + C::SMEM);  // [SR_CAP]: (key | col << 26, score bits)
  unsigned* cnt = GMEM_CAND
                      ? reinterpret_cast<unsigned*>(smraw + C::SMEM)
                      : reinterpret_cast<unsigned*>(cand + SR_CAP);  // [0] strong, [1] weak
  if (tid < 2) cnt[tid] = 0;
  __syncthreads();
  // per-lane reference normalizer: 1-step lse_prev (guarded by fmaxf(lp_base, m) during scan so
  // upward lse spikes do not flood candidate lists); +inf when reset disables selection bit-identically.
  float lp_base[NTW][2];
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = (cg * NTW + nt) * 8 + 2 * t + c;
      const int h = kh * 3 + col % 3;
      lp_base[nt][c] = col < ncols ? H.lse_prev[h] * LOG2E : INFINITY;
    }

  // stage cursors (E is a multiple of SK and chunk starts are multiples of SK: a stage never straddles extents)
  int iel = 0, ioff = kbeg - e0 * X.E, ik0 = kbeg;  // issue cursor
  auto issue_next = [&](int slot) {
    if (ik0 < kend) {
      const int dt = td[iel];
      const uint32_t rowb = dt == DT_FP8 ? ROWB_FP8 : ROWB_NV;
      const uint8_t* kp = reinterpret_cast<const uint8_t*>(tb[iel]) + (size_t)(2 * X.stream) * X.E * rowb + (size_t)ioff * rowb;
      issue_stage<SK, NW * 32>(stage0 + slot * C::STAGE, kp, (uint32_t)X.E * rowb, dt, min(SK, kend - ik0), kh, tid);
      ik0 += SK, ioff += SK;
      if (ioff == X.E) ioff = 0, ++iel;
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) issue_next(s);
  int cel = 0, coff = kbeg - e0 * X.E;  // compute cursor

  float o[8][NTW][4], m[NTW][2], l[NTW][2];
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt) {
#pragma unroll
    for (int c = 0; c < 2; ++c) m[nt][c] = -INFINITY, l[nt][c] = 0.f;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) o[mt][nt][0] = o[mt][nt][1] = o[mt][nt][2] = o[mt][nt][3] = 0.f;
  }

  for (int s = 0; s < nst; ++s) {
    cp_wait<NS - 2>();
    __syncthreads();
    issue_next((s + NS - 1) % NS);
    const uint32_t buf = stage0 + (s % NS) * C::STAGE;
    const int k0 = kbeg + s * SK;
    const int dt = td[cel];
    coff += SK;
    if (coff == X.E) coff = 0, ++cel;
    const uint32_t F = stage0 + NS * C::STAGE;
    if (FLAGS & 8) {
      decode_stage<SK, NW * 32>(buf, F, dt, tid);
      __syncthreads();
    }
    const bool slow = (p0 - (k0 + SK - 1)) < REL;  // stage reaches the bias window / causal edge

    // ---- S^T = K Q'^T for R key m-tiles ----
    // FLAGS & 4: two accumulator sets (even / odd k-steps) halve the dependent MMA chain
    constexpr int NA = (FLAGS & 4) ? 2 : 1;
    float S[R][NTW][4], Sx[NA][R][NTW][4];
    uint32_t S16[NA][R][NTW][2];  // FLAGS & 2: f16-accumulate QK
#pragma unroll
    for (int x = 0; x < NA; ++x)
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        Sx[x][r][nt][0] = Sx[x][r][nt][1] = Sx[x][r][nt][2] = Sx[x][r][nt][3] = 0.f;
        S16[x][r][nt][0] = S16[x][r][nt][1] = 0u;
      }
    if (FLAGS & 8) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint2 qb[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) qb[nt] = lds64(qs0 + (((cg * NTW + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int row = (kg * R + r) * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
          uint32_t a[4];
          ldsm4(a, F + row * 256 + 16 * ((2 * j + (lane >> 4)) ^ (row & 7)));
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 2) mma_f16(S16[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
            else mma_f32(Sx[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
          }
        }
      }
    } else if (dt == DT_FP8) {
      uint4 kr[R][2][2];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int row = (kg * R + r) * 16 + g + 8 * hh;
#pragma unroll
          for (int x = 0; x < 2; ++x) kr[r][hh][x] = lds128(buf + row * 128 + 16 * ((2 * t + x) ^ (row & 7)));
        }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint2 qb[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) qb[nt] = lds64(qs0 + (((cg * NTW + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint32_t a[4];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint4 v4 = kr[r][hh][j >> 2];
            const uint32_t w = (j & 3) == 0 ? v4.x : (j & 3) == 1 ? v4.y : (j & 3) == 2 ? v4.z : v4.w;
            a[hh] = cvt_e4m3x2(w);
            a[2 + hh] = cvt_e4m3x2(w >> 16);
          }
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 2) mma_f16(S16[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
            else mma_f32(Sx[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
          }
        }
      }
    } else {
      uint4 kr[R][2];
      uint32_t ksc[R][2][2];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int row = (kg * R + r) * 16 + g + 8 * hh;
          kr[r][hh] = lds128(buf + row * 64 + 16 * t);
          const uint32_t sc = lds16(buf + SK * 64 + row * 8 + 2 * t);
          ksc[r][hh][0] = e4m3_bcast(sc);
          ksc[r][hh][1] = e4m3_bcast(sc >> 8);
        }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint2 qb[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) qb[nt] = lds64(qs0 + (((cg * NTW + nt) * 8 + j) * 32 + lane) * 8);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint32_t a[4];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const uint4 v4 = kr[r][hh];
            const uint32_t w = (j >> 1) == 0 ? v4.x : (j >> 1) == 1 ? v4.y : (j >> 1) == 2 ? v4.z : v4.w;
            const uint32_t sh = (j & 1) * 16;
            a[hh] = hmul2(cvt_e2m1x2(w >> sh), ksc[r][hh][j >> 2]);
            a[2 + hh] = hmul2(cvt_e2m1x2(w >> (sh + 8)), ksc[r][hh][j >> 2]);
          }
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 2) mma_f16(S16[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
            else mma_f32(Sx[j % NA][r][nt], a, qb[nt].x, qb[nt].y);
          }
        }
      }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        if (FLAGS & 2) {
          float2 x0 = unpack_f16x2(S16[0][r][nt][0]), x1 = unpack_f16x2(S16[0][r][nt][1]);
          if (NA == 2) {
            const float2 y0 = unpack_f16x2(S16[NA - 1][r][nt][0]), y1 = unpack_f16x2(S16[NA - 1][r][nt][1]);
            x0.x += y0.x, x0.y += y0.y, x1.x += y1.x, x1.y += y1.y;
          }
          S[r][nt][0] = x0.x, S[r][nt][1] = x0.y, S[r][nt][2] = x1.x, S[r][nt][3] = x1.y;
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) S[r][nt][e] = NA == 2 ? Sx[0][r][nt][e] + Sx[NA - 1][r][nt][e] : Sx[0][r][nt][e];
        }
      }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[r][nt][e] *= (FLAGS & 2) ? 1.f : QREST;
    // ---- mask + bias (edge stages only) ----
    if (slow) {
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = k0 + (kg * R + r) * 16 + g + 8 * (e >> 1);
            const int col = (cg * NTW + nt) * 8 + 2 * t + (e & 1);
            const int row = col / 3;
            const int dist = p0 + row - key;
            float v = -INFINITY;
            if (col < ncols && dist >= 0) {
              v = S[r][nt][e];
              if (dist < REL) v = fmaf(bf2f(bias[((long)row * NH + kh * 3 + col % 3) * REL + dist]), LOG2E, v);
            }
            S[r][nt][e] = v;
          }
    }

    // ---- online softmax (lazy rescale), P^T fragments (run before candidate selection so m reflects spikes!) ----
    uint32_t pb[R][NTW][2];
    {
      bool any = false;
      float alpha[NTW][2];
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float mx = fmaxf(S[0][nt][c], S[0][nt][2 + c]);
#pragma unroll
          for (int r = 1; r < R; ++r) mx = fmaxf(mx, fmaxf(S[r][nt][c], S[r][nt][2 + c]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
          const bool up = mx > m[nt][c] + TAU;
          alpha[nt][c] = 1.f;
          if (up) {
            alpha[nt][c] = ex2(m[nt][c] - mx);  // m = -inf -> 0
            m[nt][c] = mx;
          }
          any |= up;
        }
      if (__any_sync(0xffffffff, any)) {
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            l[nt][c] *= alpha[nt][c];
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) o[mt][nt][c] *= alpha[nt][c], o[mt][nt][2 + c] *= alpha[nt][c];
          }
      }
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
          float p[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float mm = m[nt][e & 1];
            p[e] = (slow && S[r][nt][e] == -INFINITY) ? 0.f : ex2(S[r][nt][e] - mm);
          }
          l[nt][0] += p[0] + p[2];
          l[nt][1] += p[1] + p[3];
          pb[r][nt][0] = movtrans(pack_f16x2(p[0], p[1]));  // (keys 2t, 2t+1; col g)
          pb[r][nt][1] = movtrans(pack_f16x2(p[2], p[3]));  // (keys 2t+8, 2t+9; col g)
        }
    }

    // ---- fused selection (far-repair-defects): ref = max(min(lse_prev, lse_prev2), live m), race-free split ----
    if (dt == DT_NV4 && k0 < H.far_rows) {  // a stage never straddles extents; packed extents lead the log
      constexpr unsigned SR_CAP_S = (unsigned)(SR_CAP * 3 / 4);
      constexpr unsigned SR_CAP_W = (unsigned)(SR_CAP - SR_CAP_S);
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int c = e & 1;
            const float ref = fmaxf(lp_base[nt][c], m[nt][c]);
            const float v = S[r][nt][e];
            if (v >= ref - H.T) {
              const int key = k0 + (kg * R + r) * 16 + g + 8 * (e >> 1);
              const int col = (cg * NTW + nt) * 8 + 2 * t + c;
              const uint2 ent = make_uint2((unsigned)key | ((unsigned)col << 26), __float_as_uint(v));
              if (v >= ref - H.Ts) {
                const unsigned sl = atomicAdd(&cnt[0], 1u);
                if (sl < SR_CAP_S) cand[sl] = ent;
              } else {
                const unsigned w = atomicAdd(&cnt[1], 1u);
                if (w < SR_CAP_W) cand[SR_CAP_S + w] = ent;
              }
            }
          }
    }

    // ---- O^T += V^T P^T ----
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int kb = (kg * R + r) * 16;
      const int kk[4] = {kb + 2 * t, kb + 2 * t + 1, kb + 2 * t + 8, kb + 2 * t + 9};
      if (FLAGS & 8) {
        const int key = kb + (lane & 7) + 8 * (lane >> 4);
        const uint32_t vrow = F + SK * 256 + key * 256;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          uint32_t a[4];
          ldsm4t(a, vrow + 16 * ((2 * mt + ((lane >> 3) & 1)) ^ (key & 7)));
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 1) {
              uint32_t d[2];
              mma_f16z(d, a, pb[r][nt][0], pb[r][nt][1]);
              const float2 x0 = unpack_f16x2(d[0]), x1 = unpack_f16x2(d[1]);
              o[mt][nt][0] += x0.x, o[mt][nt][1] += x0.y, o[mt][nt][2] += x1.x, o[mt][nt][3] += x1.y;
            } else {
              mma_f32(o[mt][nt], a, pb[r][nt][0], pb[r][nt][1]);
            }
          }
        }
      } else if (dt == DT_FP8) {
        uint4 vw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) vw[i] = lds128(buf + SK * 128 + kk[i] * 128 + 16 * (g ^ (kk[i] & 7)));
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          uint32_t f[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint4 v4 = vw[i];
            const uint32_t w = (mt >> 1) == 0 ? v4.x : (mt >> 1) == 1 ? v4.y : (mt >> 1) == 2 ? v4.z : v4.w;
            f[i] = cvt_e4m3x2(w >> ((mt & 1) * 16));
          }
          const uint32_t a[4] = {__byte_perm(f[0], f[1], 0x5410), __byte_perm(f[0], f[1], 0x7632),
                                 __byte_perm(f[2], f[3], 0x5410), __byte_perm(f[2], f[3], 0x7632)};
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 1) {
              uint32_t d[2];
              mma_f16z(d, a, pb[r][nt][0], pb[r][nt][1]);
              const float2 x0 = unpack_f16x2(d[0]), x1 = unpack_f16x2(d[1]);
              o[mt][nt][0] += x0.x, o[mt][nt][1] += x0.y, o[mt][nt][2] += x1.x, o[mt][nt][3] += x1.y;
            } else {
              mma_f32(o[mt][nt], a, pb[r][nt][0], pb[r][nt][1]);
            }
          }
        }
      } else {
        uint2 vw[4];
        uint32_t vsb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vw[i] = lds64(buf + SK * 128 + kk[i] * 64 + 8 * g);
          vsb[i] = lds8(buf + SK * 192 + kk[i] * 8 + g);
        }
        const uint32_t sp01 = e4m3_pair(vsb[0], vsb[1]), sp89 = e4m3_pair(vsb[2], vsb[3]);
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
          uint32_t f[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) f[i] = cvt_e2m1x2((mt < 4 ? vw[i].x : vw[i].y) >> (8 * (mt & 3)));
          const uint32_t a[4] = {hmul2(__byte_perm(f[0], f[1], 0x5410), sp01), hmul2(__byte_perm(f[0], f[1], 0x7632), sp01),
                                 hmul2(__byte_perm(f[2], f[3], 0x5410), sp89), hmul2(__byte_perm(f[2], f[3], 0x7632), sp89)};
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) {
            if (FLAGS & 1) {
              uint32_t d[2];
              mma_f16z(d, a, pb[r][nt][0], pb[r][nt][1]);
              const float2 x0 = unpack_f16x2(d[0]), x1 = unpack_f16x2(d[1]);
              o[mt][nt][0] += x0.x, o[mt][nt][1] += x0.y, o[mt][nt][2] += x1.x, o[mt][nt][3] += x1.y;
            } else {
              mma_f32(o[mt][nt], a, pb[r][nt][0], pb[r][nt][1]);
            }
          }
        }
      }
    }
  }
  cp_wait<0>();

  // ---- l across the 8 key lanes; merge the KG key groups in order; write the chunk partial ----
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float x = l[nt][c];
      x += __shfl_xor_sync(0xffffffff, x, 4);
      x += __shfl_xor_sync(0xffffffff, x, 8);
      x += __shfl_xor_sync(0xffffffff, x, 16);
      l[nt][c] = x;
    }
  __syncthreads();
  float* B = reinterpret_cast<float*>(smraw);  // one column group at a time: NTW * 8 columns x 130
  float* dst = part + ((long)ci * NKV + kh) * ncols * (2 + HD);
  for (int cgi = 0; cgi < CG; ++cgi) {
    for (int w = 0; w < KG; ++w) {
      if (kg == w && cg == cgi) {
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            float* Bc = B + (nt * 8 + 2 * t + c) * (2 + HD);
            float fa = 0.f, fb = 1.f;
            if (w > 0) {
              const float ma = Bc[0], mb = m[nt][c], mm = fmaxf(ma, mb);
              fa = 1.f, fb = 0.f;
              if (mm != -INFINITY) fa = ex2(ma - mm), fb = ex2(mb - mm);
              __syncwarp();
              if (g == 0) Bc[0] = mm, Bc[1] = fmaf(Bc[1], fa, l[nt][c] * fb);
            } else if (g == 0) {
              Bc[0] = m[nt][c], Bc[1] = l[nt][c];
            }
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const int d = (FLAGS & 8) ? 16 * mt + g + 8 * hh : 16 * g + 2 * mt + hh;
                const float ov = o[mt][nt][2 * hh + c] * fb;
                Bc[2 + d] = w > 0 ? fmaf(Bc[2 + d], fa, ov) : ov;
              }
            __syncwarp();
          }
      }
      __syncthreads();
    }
    const int c0 = cgi * NTW * 8, nc = min(NTW * 8, ncols - c0);
    repair_group<SR_CAP>(X, q, H, B, cand, cnt, kh, c0, nc, warp, lane, NW, cgi == 0);
    for (int idx = tid; idx < nc * (2 + HD); idx += NW * 32) dst[c0 * (2 + HD) + idx] = B[idx];
    if (CG > 1) __syncthreads();
  }
}


#define SCANMR(NAME, NT, CG, KG, SK, NS, FLAGS, MINB, SRCAP, GMEM)                                            \
  extern "C" __global__ void __launch_bounds__(CG * KG * 32, MINB)                                          \
      NAME(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias, int p0, int nq, int chunk, \
           float* __restrict__ part, HotScan H) {                                                            \
    scanMR_body<NT, CG, KG, SK, NS, FLAGS, SRCAP, GMEM>(X, q, bias, p0, nq, chunk, part, H);                 \
  }
// Default scanmr_n1 + tuning variants (far-repair-tune):
// SMEM of ScanM<1,1,4,64,3,0> = 51,792 B; ScanM<1,1,4,64,2,0> = 35,408 B (<= 50,688 B -> 2 CTAs/SM).
// Default stays SR_CAP=4096: only +0.21 ms vs pre-fix s10 while keeping cand_ovf ~7.5% (vs 19.4% at 2048).
SCANMR(scanmr_n1, 1, 1, 4, 64, 3, 0, 3, 4096, 0)
SCANMR(scanmr_n1_c1024, 1, 1, 4, 64, 3, 0, 3, 1024, 0)
SCANMR(scanmr_n1_c1536, 1, 1, 4, 64, 3, 0, 3, 1536, 0)
SCANMR(scanmr_n1_c2048, 1, 1, 4, 64, 3, 0, 3, 2048, 0)
SCANMR(scanmr_n1_s2_c1792, 1, 1, 4, 64, 2, 0, 3, 1792, 0)
SCANMR(scanmr_n1_s2_g4096, 1, 1, 4, 64, 2, 0, 3, 4096, 1)
SCANMR(scanmr_n1_s3_g4096, 1, 1, 4, 64, 3, 0, 3, 4096, 1)
SCANMR(scanmr_n2u, 2, 1, 4, 64, 2, 0, 3, 1024, 0)
SCANMR(scanmr_n3u, 3, 1, 4, 64, 2, 0, 2, 1024, 0)
SCANMR(scanmr_n4, 4, 2, 2, 32, 2, 0, 3, 2048, 0)
SCANMR(scanmr_n6t3, 6, 2, 2, 32, 2, 0, 2, 2048, 0)
