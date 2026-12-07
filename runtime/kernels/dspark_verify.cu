// Task dspark-device-loop: temperature-one speculative verification on the device.
//
// The same decision as session/sampled_verify.rs `choose` (host oracle), in fp64:
//   for draft i = 0..k-1:  log r = log p_i(d_i) - log q_i(d_i);  accept if log r >= 0 or ln u_acc(pos+i) < log r
//                          (an accepted stop token ends the block);  on the first rejection draw the
//                          correction from max(p_i - q_i, 0) (Gumbel-max over log(p - q), RESIDUAL domain)
//   all accepted:          bonus draw from p_k (BONUS domain).
// p rows are the target logits of the verify forward (post-softcap f32, T = 1), q rows are the actual
// proposal logits the draft sampled from. Normalizers are computed here (online max / sum in fp64,
// merged across CTAs - another summation order than the host's serial loop, so the two agree to
// fp64 rounding, not bit for bit).
//
// Two launches, each finished by its last CTA (atomic counter, reset in-kernel):
//   dv_norm  grid (NB, 2k+1): partial (max, sum exp) of every p and q row; the last CTA merges them
//            and runs the sequential accept/reject walk, leaving the row and mode of the final draw.
//   dv_draw  grid (DRAW_CTAS): Gumbel-max over the residual or bonus row; the last CTA writes the result.
#include <stdint.h>
#include <math.h>

constexpr int NB = 32;          // CTAs per distribution row in dv_norm
constexpr int DRAW_CTAS = 320;
constexpr int MAXK = 15;  // task copy-chain-15: 16-row blocks (was 7)
constexpr int MAXD = 2 * MAXK + 1;
// Host domains (sampled_verify.rs ACCEPT / RESIDUAL / BONUS).
constexpr uint64_t D_ACCEPT = 0x6163636570747431ULL;
constexpr uint64_t D_RESIDUAL = 0x72657369642d7431ULL;
constexpr uint64_t D_BONUS = 0x626f6e75732d7431ULL;

enum : uint32_t { MODE_RESIDUAL = 0, MODE_BONUS = 1, MODE_DONE = 2, MODE_ERROR = 3 };
enum : uint32_t { ST_OK = 0, ST_INVALID_LOGIT = 1, ST_EMPTY_SUPPORT = 2, ST_ZERO_Q = 3, ST_EMPTY_RESIDUAL = 4, ST_SHAPE = 5 };

struct Ctrl {
  double pmax, plog, qmax, qlog;  // normalizers of the draw row (q unused for bonus)
  uint32_t mode, row, accepted, status;
  uint32_t tokens[MAXK + 1];
};
// Output: [status, accepted, len, tokens[MAXK + 1], spare] u32
struct Decision { uint32_t status, accepted, len, tokens[MAXK + 1], spare; };

__device__ __forceinline__ uint64_t dv_mix(uint64_t a, uint64_t b) {
  uint64_t x = a ^ (b * 0x9e3779b97f4a7c15ULL);
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  return x ^ (x >> 33);
}
// uniform(seed, position, domain, token) of sampled_verify.rs: 52-bit midpoints in (0, 1)
__device__ __forceinline__ double dv_uniform(uint64_t seed, uint64_t pos, uint64_t domain, uint64_t token) {
  const uint64_t bits = dv_mix(dv_mix(dv_mix(seed, domain), pos), token) >> 12;
  return ((double)bits + 0.5) * (1.0 / 4503599627370496.0);
}

struct MS { double m, s; };
__device__ __forceinline__ MS ms_merge(MS a, MS b) {
  if (b.m == -INFINITY) return a;
  if (a.m == -INFINITY) return b;
  const double m = fmax(a.m, b.m);
  return {m, a.s * exp(a.m - m) + b.s * exp(b.m - m)};
}

// part: [MAXD][NB] MS; flags: per-row bad flags folded into part via NaN marker
extern "C" __global__ void __launch_bounds__(256) dv_norm(
    const float* __restrict__ p, const float* __restrict__ q, const uint32_t* __restrict__ ids, int k, int vocab,
    uint64_t seed, uint64_t position, const uint32_t* __restrict__ stop, int nstop,
    MS* __restrict__ part, uint32_t* __restrict__ bad, Ctrl* __restrict__ ctrl, uint32_t* __restrict__ counter) {
  const int d = blockIdx.y;  // 0..k: p rows, k+1..2k: q rows
  const float* row = d <= k ? p + (size_t)d * vocab : q + (size_t)(d - k - 1) * vocab;
  const int per = (vocab + NB - 1) / NB, lo = blockIdx.x * per, hi = min(vocab, lo + per);
  float fm = -INFINITY;
  bool b = false;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float v = row[i];
    if (isnan(v) || v == INFINITY) b = true;
    fm = fmaxf(fm, v);
  }
  // block max (f32 values are exact in f64)
  __shared__ float sm[256];
  __shared__ double ss[256];
  __shared__ int last;
  sm[threadIdx.x] = fm;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
    __syncthreads();
  }
  const double m = (double)sm[0];
  // exp in f32 (each term rounded to ~1e-7 relative, then summed in f64): the decision then
  // differs from the fp64 host oracle only when ln u falls within ~1e-7 of the log ratio
  double acc = 0.0;
  if (m != -INFINITY) {
    const float mf = sm[0];
    float a32 = 0.f;
    for (int i = lo + threadIdx.x; i < hi; i += 256) a32 += expf(row[i] - mf);
    acc = (double)a32;
  }
  ss[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) ss[threadIdx.x] += ss[threadIdx.x + s];
    __syncthreads();
  }
  if (b) atomicOr(&bad[d], 1u);
  if (threadIdx.x == 0) {
    part[d * NB + blockIdx.x] = {m, ss[0]};
    __threadfence();
    last = atomicAdd(counter, 1u) == (unsigned)(NB * gridDim.y) - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  // ---- merge normalizers: one thread per distribution (the merge used to run serially on one
  // thread, ~0.05 ms per distribution in fp64)
  // Task verify-sampler-inf: all 256 threads first stage the partials, the bad flags, the draft
  // entries p_i(d_i), q_i(d_i) and the accept-domain logs into shared memory, so the serial parts
  // below run on shared memory instead of chains of dependent L2 loads, and the fp64 exp of the
  // merge runs on all threads. The arithmetic and the order of every sum are unchanged, so every
  // value is bit-identical to the old kernel (kernel parity: experiments/verify_sampler_inf).
  __shared__ MS spart[MAXD * NB];
  __shared__ double smx[MAXD], slg[MAXD], slu[MAXK], sterm[MAXD * NB];
  __shared__ float spd[MAXK], sqd[MAXK];
  __shared__ uint32_t sbad[MAXD], sflag[MAXD], sid[MAXK], sstop[8];
  const int nd = 2 * k + 1;
  for (int t = threadIdx.x; t < nd * NB; t += 256) spart[t] = {__ldcg(&part[t].m), __ldcg(&part[t].s)};
  if (threadIdx.x < nd) sflag[threadIdx.x] = __ldcg(&bad[threadIdx.x]);
  if (threadIdx.x >= 32 && threadIdx.x < 32 + k) {
    // the same expression the walk evaluated (lazily) before: a stateless hash of (seed, position + i)
    const int i = threadIdx.x - 32;
    slu[i] = log(dv_uniform(seed, position + i, D_ACCEPT, 0));
    const uint32_t id = ids[i];
    sid[i] = id;
    spd[i] = id < (uint32_t)vocab ? p[(size_t)i * vocab + id] : 0.f;
    sqd[i] = id < (uint32_t)vocab ? q[(size_t)i * vocab + id] : 0.f;
  }
  if (threadIdx.x >= 64 && threadIdx.x < 64 + nstop) sstop[threadIdx.x - 64] = stop[threadIdx.x - 64];
  __syncthreads();
  if (threadIdx.x < nd) {
    const int r = threadIdx.x;
    double M = -INFINITY;
    for (int c = 0; c < NB; ++c) M = fmax(M, spart[r * NB + c].m);
    smx[r] = M;
  }
  __syncthreads();
  // the 32 factors exp(m_c - M) of every distribution in parallel (the same fp64 call, so the same
  // bits); thread r then accumulates S += s_c * e_c in the old order c = 0..NB-1, written as before
  // so that the multiply-add is compiled the same way (fused or not) as in the old loop
  for (int t = threadIdx.x; t < nd * NB; t += 256) {
    const double M = smx[t / NB], m = spart[t].m;
    sterm[t] = (M != -INFINITY && m != -INFINITY) ? exp(m - M) : 0.0;
  }
  __syncthreads();
  if (threadIdx.x < nd) {
    const int r = threadIdx.x;
    const double M = smx[r];
    double S = 0.0;
    if (M != -INFINITY)
      for (int c = 0; c < NB; ++c)
        if (spart[r * NB + c].m != -INFINITY) S += spart[r * NB + c].s * sterm[r * NB + c];
    slg[r] = log(S);
    sbad[r] = sflag[r] ? 1u : (M == -INFINITY ? 2u : 0u);
    bad[r] = 0;
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  counter[0] = 0;
  const double* mx = smx;
  const double* lg = slg;
  uint32_t status = ST_OK;
  for (int r = 0; r < nd; ++r) {
    if (sbad[r] == 1u) status = ST_INVALID_LOGIT;
    else if (sbad[r] == 2u && status == ST_OK) status = ST_EMPTY_SUPPORT;
  }
  Ctrl c;
  c.status = status;
  c.accepted = 0;
  c.mode = MODE_ERROR;
  c.row = 0;
  for (int i = 0; i <= MAXK; ++i) c.tokens[i] = 0;
  if (status == ST_OK) {
    c.mode = MODE_BONUS;
    c.row = k;
    for (int i = 0; i < k; ++i) {
      const uint32_t id = sid[i];
      if (id >= (uint32_t)vocab) { c.status = ST_SHAPE; c.mode = MODE_ERROR; break; }
      if (sqd[i] == -INFINITY) { c.status = ST_ZERO_Q; c.mode = MODE_ERROR; break; }
      const double lp = ((double)spd[i] - mx[i]) - lg[i];
      const double lq = ((double)sqd[i] - mx[k + 1 + i]) - lg[k + 1 + i];
      const double lr = lp - lq;
      if (lr >= 0.0 || slu[i] < lr) {
        c.tokens[i] = id;
        c.accepted += 1;
        bool st = false;
        for (int s = 0; s < nstop; ++s) st |= sstop[s] == id;
        if (st) { c.mode = MODE_DONE; break; }
      } else {
        c.mode = MODE_RESIDUAL;
        c.row = i;
        break;
      }
    }
  }
  c.pmax = mx[c.row];
  c.plog = lg[c.row];
  c.qmax = c.mode == MODE_RESIDUAL ? mx[k + 1 + c.row] : 0.0;
  c.qlog = c.mode == MODE_RESIDUAL ? lg[k + 1 + c.row] : 0.0;
  *ctrl = c;
}

extern "C" __global__ void __launch_bounds__(256) dv_draw(
    const float* __restrict__ p, const float* __restrict__ q, int vocab, uint64_t seed, uint64_t position,
    const Ctrl* __restrict__ ctrl, double* __restrict__ pv, uint32_t* __restrict__ pi, uint32_t* __restrict__ flag,
    Decision* __restrict__ out, uint32_t* __restrict__ counter) {
  __shared__ double bv[256];
  __shared__ uint32_t bi[256];
  __shared__ int last;
  const Ctrl c = *ctrl;
  double best = -INFINITY;
  uint32_t idx = 0xffffffffu;
  bool badw = false;
  if (c.mode == MODE_RESIDUAL || c.mode == MODE_BONUS) {
    const float* pr = p + (size_t)c.row * vocab;
    const float* qr = q + (size_t)c.row * vocab;
    const uint64_t domain = c.mode == MODE_RESIDUAL ? D_RESIDUAL : D_BONUS;
    const uint64_t key = dv_mix(dv_mix(seed, domain), position + c.row);
    const int per = (vocab + DRAW_CTAS - 1) / DRAW_CTAS, lo = blockIdx.x * per, hi = min(vocab, lo + per);
    for (int j = lo + threadIdx.x; j < hi; j += 256) {
      const double a = ((double)pr[j] - c.pmax) - c.plog;
      double w;
      if (c.mode == MODE_RESIDUAL) {
        // Task verify-sampler-inf: outside the proposal support (q = -inf, all but 16 entries)
        // b - a = -inf, -expm1(-inf) = 1 and log(1) = 0 exactly, so w = a + 0 = a; skip the fp64
        // expm1 / log there (~10 us measured). Same value (up to the sign of a zero a, which no
        // comparison below can see).
        const float qf = qr[j];
        if (qf == -INFINITY) {
          w = a;
        } else {
          const double b = ((double)qf - c.qmax) - c.qlog;
          w = a <= b ? -INFINITY : a + log(-expm1(b - a));
        }
      } else {
        w = a;
      }
      if (w == -INFINITY) continue;
      if (!isfinite(w)) { badw = true; continue; }
      const double u = ((double)(dv_mix(key, (uint64_t)j) >> 12) + 0.5) * (1.0 / 4503599627370496.0);
      const double s = w - log(-log(u));
      if (s > best) best = s, idx = (uint32_t)j;  // ascending j per thread: first maximum kept
    }
  }
  bv[threadIdx.x] = best;
  bi[threadIdx.x] = idx;
  if (badw) atomicOr(flag, 1u);
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const double ov = bv[threadIdx.x + s];
      const uint32_t oi = bi[threadIdx.x + s];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    pv[blockIdx.x] = bv[0];
    pi[blockIdx.x] = bi[0];
    __threadfence();
    last = atomicAdd(counter, 1u) == DRAW_CTAS - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  // Task verify-sampler-inf: the last CTA merges the DRAW_CTAS partials with all its threads (the
  // single-thread loop of dependent L2 loads cost ~28 us measured). The merge is an exact argmax
  // under a total order (larger value, then smaller index), so any merge order gives the same
  // winner as the old serial loop.
  double b = -INFINITY;
  uint32_t bidx = 0xffffffffu;
  for (int t = threadIdx.x; t < DRAW_CTAS; t += 256) {
    const double v = __ldcg(&pv[t]);
    const uint32_t i = __ldcg(&pi[t]);
    if (v > b || (v == b && i < bidx)) b = v, bidx = i;
  }
  bv[threadIdx.x] = b;
  bi[threadIdx.x] = bidx;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const double ov = bv[threadIdx.x + s];
      const uint32_t oi = bi[threadIdx.x + s];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
    }
    __syncthreads();
  }
  if (threadIdx.x != 0) return;
  bidx = bi[0];
  counter[0] = 0;
  Decision o;
  o.status = c.status;
  o.accepted = c.accepted;
  o.spare = 0;
  for (int i = 0; i <= MAXK; ++i) o.tokens[i] = c.tokens[i];
  o.len = c.accepted;
  if (c.mode == MODE_RESIDUAL || c.mode == MODE_BONUS) {
    if (__ldcg(flag)) o.status = ST_INVALID_LOGIT;
    else if (bidx == 0xffffffffu) o.status = c.mode == MODE_RESIDUAL ? ST_EMPTY_RESIDUAL : ST_EMPTY_SUPPORT;
    o.tokens[c.row] = bidx;
    o.len = c.row + 1;
  }
  flag[0] = 0;
  *out = o;
}
