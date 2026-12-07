// Task dflash2-engine: the DFlash 2 draft (incoai/Inkling-2-Mini-DFlash2) on the device. Reimplemented from the
// recipe in results/2026-11-30-existing-drafters (section 2b) and serving-engine/experiments/existing_drafters/
// dflash2_stats.py (the per-op reference). BF16 activations rounded where the reference rounds; FP32 inside.
// The draft only changes q: the verifier keeps the output exact.
// Provenance: the DFlash 2 model and weights are by incoai (https://huggingface.co/incoai/Inkling-2-Mini-DFlash2,
// Apache-2.0). This forward was written from the published weights and configuration; its code was not used.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
using B = __nv_bfloat16;

constexpr int D = 2304, NH = 32, NKV = 8, HD = 128, QS = NH * HD, KVS = NKV * HD, QKV = QS + 2 * KVS;
constexpr int MLP = 6912, GROUPS = 144, GS = 16, BLOCK = 8, TOPK = 16, R = 256;
constexpr float EPS = 1e-6f, CAP = 30.f;
constexpr int PROJ = 2 * 2 * GROUPS;  // conv kernel projection width: [side][tap][group]
constexpr int TILE = 256;             // keys per attention partial

// Programmatic dependent launch: wait for the previous grid's results, then let the next grid start launching.
#define PDL() asm volatile("griddepcontrol.wait;\ngriddepcontrol.launch_dependents;\n" ::: "memory")
__device__ __forceinline__ float b2f(B x) { return __bfloat162float(x); }
__device__ __forceinline__ B f2b(float x) { return __float2bfloat16_rn(x); }

__device__ float block_sum(float v, float* sh) {
  for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x / 32] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < (int)blockDim.x / 32; ++i) t += sh[i];
  return t;
}

// out[r] = bf16(rms(x[r]) * w); one block (256 threads) per row of D.
extern "C" __global__ void df_norm_rows(const B* x, long xs, const B* w, B* out, long os) {
  PDL();
  __shared__ float sh[8];
  const B* xr = x + blockIdx.x * xs;
  float v[9], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) { v[j] = b2f(xr[threadIdx.x + 256 * j]); ss = fmaf(v[j], v[j], ss); }
  const float inv = rsqrtf(block_sum(ss, sh) / D + EPS);
#pragma unroll
  for (int j = 0; j < 9; ++j) { const int d = threadIdx.x + 256 * j; out[blockIdx.x * os + d] = f2b(v[j] * inv * b2f(w[d])); }
}

// residual[r] = bf16(residual + add) (add may be null), out[r] = bf16(rms(residual) * w); grid 8 rows.
extern "C" __global__ void df_add_norm(B* residual, const B* add, const B* w, B* out) {
  PDL();
  __shared__ float sh[8];
  const long o = (long)blockIdx.x * D;
  float v[9], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int d = threadIdx.x + 256 * j;
    float x = b2f(residual[o + d]);
    if (add) { x = b2f(f2b(x + b2f(add[o + d]))); residual[o + d] = f2b(x); }
    v[j] = x; ss = fmaf(x, x, ss);
  }
  const float inv = rsqrtf(block_sum(ss, sh) / D + EPS);
#pragma unroll
  for (int j = 0; j < 9; ++j) { const int d = threadIdx.x + 256 * j; out[o + d] = f2b(v[j] * inv * b2f(w[d])); }
}

// Grouped dynamic 2-tap convolution along the block: out_i = c0_i * x_i + c1_i * x_{i-1} (row 0: tap 1 = 0),
// c_tap = base[side][tap][channel] + proj[i][side][tap][group(channel)]. grid 8 rows, 256 threads.
extern "C" __global__ void df_conv(const B* x, const B* proj, const B* base, int side, B* out) {
  PDL();
  const int r = blockIdx.x;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int d = threadIdx.x + 256 * j, g = d / GS;
    const float c0 = b2f(base[(side * 2 + 0) * D + d]) + b2f(proj[r * PROJ + side * 2 * GROUPS + g]);
    float y = c0 * b2f(x[r * D + d]);
    if (r > 0) {
      const float c1 = b2f(base[(side * 2 + 1) * D + d]) + b2f(proj[r * PROJ + side * 2 * GROUPS + GROUPS + g]);
      y += c1 * b2f(x[(r - 1) * D + d]);
    }
    out[r * D + d] = f2b(y);
  }
}

// Head RMSNorm then NeoX RoPE (theta 1e4, full head) at position pos0 + row, in place.
// rows of `stride` elements; heads h < nq are q heads at h * 128, the rest k heads at koff + (h - nq) * 128.
__device__ void norm_rope_head(B* v, const B* w, unsigned long long pos) {
  __shared__ float sh[4];
  __shared__ float nv[HD];
  const int d = threadIdx.x;
  const float x = b2f(v[d]);
  const float inv = rsqrtf(block_sum(x * x, sh) / HD + EPS);
  nv[d] = b2f(f2b(x * inv * b2f(w[d])));
  __syncthreads();
  if (d < 64) {
    const float invf = 1.f / powf(10000.f, (float)(2 * d) / (float)HD);
    const float ph = (float)pos * invf;
    const float c = cosf(ph), s = sinf(ph), a = nv[d], b = nv[d + 64];
    v[d] = f2b(a * c - b * s);
    v[d + 64] = f2b(b * c + a * s);
  }
}
extern "C" __global__ void df_qk_rope(B* qkv, const B* qw, const B* kw, unsigned long long pos0) {
  PDL();
  const int r = blockIdx.x, h = blockIdx.y;
  B* row = qkv + (long)r * QKV;
  if (h < NH) norm_rope_head(row + h * HD, qw, pos0 + r);
  else norm_rope_head(row + QS + (h - NH) * HD, kw, pos0 + r);
}
// Context keys: rows of [k 1024 | v 1024]; grid (rows, 8), 128 threads.
extern "C" __global__ void df_ctx_rope(B* kv, const B* kw, unsigned long long start) {
  PDL();
  norm_rope_head(kv + (long)blockIdx.x * 2 * KVS + blockIdx.y * HD, kw, start + blockIdx.x);
}
// Ring store of the last min(rows, cap) context rows: grid rows, 256 threads.
extern "C" __global__ void df_ring_store(const B* kv, int rows, B* ring_k, B* ring_v, unsigned long long start, int cap) {
  PDL();
  const int t = blockIdx.x;
  if (t < rows - cap) return;
  const long slot = (long)((start + t) % (unsigned long long)cap);
  for (int i = threadIdx.x; i < KVS; i += blockDim.x) {
    ring_k[slot * KVS + i] = kv[(long)t * 2 * KVS + i];
    ring_v[slot * KVS + i] = kv[(long)t * 2 * KVS + KVS + i];
  }
}

// Non-causal block attention over `count` context keys (ring slots slot0 .. slot0 + count - 1 mod cap) plus the
// 8 block keys. grid (8 rows, 32 heads, parts), 128 threads (4 warps, lane = 4 dims). parts[r][h][p] = {m, l, acc[128]}.
extern "C" __global__ void __launch_bounds__(128) df_attn_parts(const B* qkv, const B* ring_k, const B* ring_v,
                                                                int slot0, int count, int cap, float* parts) {
  PDL();
  const int r = blockIdx.x, h = blockIdx.y, p = blockIdx.z, kh = h / (NH / NKV);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float scale = rsqrtf((float)HD);
  const B* qp = qkv + (long)r * QKV + h * HD + lane * 4;
  float q[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) q[i] = b2f(qp[i]) * scale;
  const int total = count + BLOCK, k0 = p * TILE, k1 = min(total, k0 + TILE);
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = k0 + warp; j < k1; j += 4) {
    const B *kp, *vp;
    if (j < count) {
      const long s = (slot0 + j) % cap;
      kp = ring_k + (s * NKV + kh) * HD; vp = ring_v + (s * NKV + kh) * HD;
    } else {
      const long br = j - count;
      kp = qkv + br * QKV + QS + kh * HD; vp = qkv + br * QKV + QS + KVS + kh * HD;
    }
    float sdot = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) sdot = fmaf(q[i], b2f(kp[lane * 4 + i]), sdot);
    for (int d = 16; d; d /= 2) sdot += __shfl_xor_sync(0xffffffff, sdot, d);
    const float mn = fmaxf(m, sdot), a = __expf(m - mn), e = __expf(sdot - mn);
    l = l * a + e;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * a + e * b2f(vp[lane * 4 + i]);
    m = mn;
  }
  __shared__ float sm[4], sl[4], sacc[4][HD];
  if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
  for (int i = 0; i < 4; ++i) sacc[warp][lane * 4 + i] = acc[i];
  __syncthreads();
  float M = -INFINITY;
  for (int w = 0; w < 4; ++w) M = fmaxf(M, sm[w]);
  const int d = threadIdx.x;
  float L = 0.f, A = 0.f;
  for (int w = 0; w < 4; ++w) {
    if (sm[w] == -INFINITY) continue;
    const float f = __expf(sm[w] - M);
    L += sl[w] * f; A += sacc[w][d] * f;
  }
  float* o = parts + (((long)r * NH + h) * gridDim.z + p) * (HD + 2);
  if (d == 0) { o[0] = M; o[1] = L; }
  o[2 + d] = A;
}
// grid (8, 32), 128 threads -> attn [8][4096] bf16
extern "C" __global__ void df_attn_merge(const float* parts, int nparts, B* out) {
  PDL();
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float* base = parts + ((long)r * NH + h) * nparts * (HD + 2);
  float M = -INFINITY;
  for (int p = 0; p < nparts; ++p) M = fmaxf(M, base[p * (HD + 2)]);
  float L = 0.f, A = 0.f;
  for (int p = 0; p < nparts; ++p) {
    const float m = base[p * (HD + 2)];
    if (m == -INFINITY) continue;
    const float f = __expf(m - M);
    L += base[p * (HD + 2) + 1] * f; A += base[p * (HD + 2) + 2 + d] * f;
  }
  out[(long)r * QS + h * HD + d] = f2b(A / L);
}

// mid[r] = bf16(silu(gate) * up); pair rows are [gate 6912 | up 6912]. grid (27, 8), 256 threads.
extern "C" __global__ void df_silu(const B* pair, B* mid) {
  PDL();
  const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  if (i >= MLP) return;
  const float g = b2f(pair[(long)r * 2 * MLP + i]), u = b2f(pair[(long)r * 2 * MLP + MLP + i]);
  mid[(long)r * MLP + i] = f2b(g / (1.f + __expf(-g)) * u);
}

// ---------------------------------------------------------------- top 16 of each unembedding row (bf16 logits)
struct VI { float v; int i; };
__device__ __forceinline__ VI vmax(VI a, VI b) { return (a.v > b.v || (a.v == b.v && a.i < b.i)) ? a : b; }
__device__ VI block_argmax(VI x, VI* sh) {
  for (int d = 16; d; d /= 2) {
    VI o{__shfl_xor_sync(0xffffffff, x.v, d), __shfl_xor_sync(0xffffffff, x.i, d)};
    x = vmax(x, o);
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x / 32] = x;
  __syncthreads();
  VI t = sh[0];
  for (int w = 1; w < (int)blockDim.x / 32; ++w) t = vmax(t, sh[w]);
  return t;
}
constexpr int TK_CHUNKS = 64, TK_PER = 13;  // 256 threads x 13 >= ceil(200058 / 64)
// grid (rows, 64), 256 threads -> pv/pi [rows][64][16]
extern "C" __global__ void df_topk_part(const B* logits, long stride, int n, float* pv, int* pi) {
  PDL();
  __shared__ VI sh[8];
  const int r = blockIdx.x, c = blockIdx.y, len = (n + TK_CHUNKS - 1) / TK_CHUNKS, c0 = c * len;
  float v[TK_PER];
#pragma unroll
  for (int j = 0; j < TK_PER; ++j) {
    const int i = c0 + threadIdx.x + 256 * j;
    v[j] = (threadIdx.x + 256 * j < len && i < n) ? b2f(logits[r * stride + i]) : -INFINITY;
  }
  for (int k = 0; k < TOPK; ++k) {
    VI best{-INFINITY, 0x7fffffff};
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) best = vmax(best, VI{v[j], c0 + (int)threadIdx.x + 256 * j});
    const VI w = block_argmax(best, sh);
    if (threadIdx.x == 0) { pv[(r * TK_CHUNKS + c) * TOPK + k] = w.v; pi[(r * TK_CHUNKS + c) * TOPK + k] = w.i; }
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) if (c0 + (int)threadIdx.x + 256 * j == w.i) v[j] = -INFINITY;
  }
}
// grid rows, one warp -> unary [rows][16] (descending), cand [rows][16]; lane holds 32 of the 1,024 chunk winners
extern "C" __global__ void df_topk_merge(const float* pv, const int* pi, float* unary, int* cand) {
  PDL();
  const int r = blockIdx.x, lane = threadIdx.x;
  float v[32]; int id[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) { v[j] = pv[r * TK_CHUNKS * TOPK + lane + 32 * j]; id[j] = pi[r * TK_CHUNKS * TOPK + lane + 32 * j]; }
  for (int k = 0; k < TOPK; ++k) {
    VI best{-INFINITY, 0x7fffffff};
#pragma unroll
    for (int j = 0; j < 32; ++j) best = vmax(best, VI{v[j], id[j]});
    for (int d = 16; d; d /= 2) best = vmax(best, VI{__shfl_xor_sync(0xffffffff, best.v, d), __shfl_xor_sync(0xffffffff, best.i, d)});
    if (lane == 0) { unary[r * TOPK + k] = best.v; cand[r * TOPK + k] = best.i; }
#pragma unroll
    for (int j = 0; j < 32; ++j) if (id[j] == best.i) v[j] = -INFINITY;
  }
}

// ---------------------------------------------------------------- selector
// scores[e][p][c] = 30 tanh((unary[e][c] + sum_r A[pred][r] hp[e][r] B[cand[e][c]][r]) / 30),
// pred = anchor (e = 0) or cand[e-1][p]. grid (7, 16), 512 threads (warp = candidate c, lane = 8 ranks).
constexpr int SELECT_PRED_ROWS = 1 + (BLOCK - 2) * TOPK;
constexpr int SELECT_SUCC_ROWS = (BLOCK - 1) * TOPK;

// One warp copies one 512-byte BF16 row. Source IDs are the current top-k and the anchor.
extern "C" __global__ void df_gather_selector_rows(const B* a, const B* b, const int* cand,
                                                   const unsigned* ids, B* packed) {
  PDL();
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= SELECT_PRED_ROWS + SELECT_SUCC_ROWS) return;
  const bool pred = row < SELECT_PRED_ROWS;
  const int id = pred ? (row == 0 ? (int)ids[0] : cand[row - 1]) : cand[row - SELECT_PRED_ROWS];
  const int lane = threadIdx.x % 32;
  static_assert(R * sizeof(B) == 32 * sizeof(uint4));
  const uint4* src = reinterpret_cast<const uint4*>((pred ? a : b) + (long)id * R);
  reinterpret_cast<uint4*>(packed + row * R)[lane] = src[lane];
}

template<bool Packed>
__device__ __forceinline__ void selector_scores(const B* hp, long hps, const B* A, const B* Bt, const int* cand,
                                               const float* unary, const unsigned* ids, float* scores) {
  const int e = blockIdx.x, p = blockIdx.y, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int prev = (e - 1) * TOPK + p;
  const long pred = Packed ? (e == 0 ? 0 : 1 + prev) : (e == 0 ? (long)ids[0] : (long)cand[prev]);
  const long cid = Packed ? e * TOPK + c : cand[e * TOPK + c];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < R / 32; ++j) {
    const int k = lane * (R / 32) + j;
    s = fmaf(b2f(A[pred * R + k]) * b2f(hp[e * hps + k]), b2f(Bt[cid * R + k]), s);
  }
  for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffff, s, d);
  if (lane == 0) {
    const float x = unary[e * TOPK + c] + s;
    scores[(e * TOPK + p) * TOPK + c] = CAP * tanhf(x / CAP);
  }
}

extern "C" __global__ void df_select(const B* hp, long hps, const B* A, const B* Bt, const int* cand, const float* unary,
                                     const unsigned* ids, float* scores) {
  PDL();
  selector_scores<false>(hp, hps, A, Bt, cand, unary, ids, scores);
}

extern "C" __global__ void df_select_packed(const B* hp, long hps, const B* packed, const float* unary, float* scores) {
  PDL();
  selector_scores<true>(hp, hps, packed, packed + SELECT_PRED_ROWS * R, nullptr, unary, nullptr, scores);
}

__device__ __forceinline__ uint64_t df_mix(uint64_t a, uint64_t b) {
  uint64_t x = a ^ (b * 0x9e3779b97f4a7c15ULL);
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
  return x ^ (x >> 33);
}
constexpr uint64_t D_WALK = 0x64666c6173683277ULL;  // "dflash2w": independent of the verifier's domains
// The selector walk: row 0 from scores[0][0], row e from the transition row of the sampled predecessor; writes the
// drawn ids to ids[1..steps] and the T = 1 logits (the 16 scores at the candidate ids, -inf elsewhere) of each row
// into the dense q rows [7][vocab], clearing the previous round's 16 entries first. One warp.
extern "C" __global__ void df_walk(const float* scores, const int* cand, float* q, long vocab, int* prev,
                                   unsigned* ids, unsigned long long seed, unsigned long long pos0, int steps,
                                   int* path) {
  PDL();
  const int lane = threadIdx.x;
  int pidx = 0;
  for (int e = 0; e < 7; ++e) {
    if (lane < TOPK) {
      const int old = prev[e * TOPK + lane];
      if (old >= 0) q[e * vocab + old] = -INFINITY;
    }
    __syncwarp();
    if (e >= steps) continue;
    const float s = lane < TOPK ? scores[(e * TOPK + (e == 0 ? 0 : pidx)) * TOPK + lane] : -INFINITY;
    float m = s;
    for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    const float ex = lane < TOPK ? expf(s - m) : 0.f;
    float cum = ex;  // inclusive prefix over candidate rank
    for (int d = 1; d < 32; d *= 2) { const float o = __shfl_up_sync(0xffffffff, cum, d); if (lane >= d) cum += o; }
    const float tot = __shfl_sync(0xffffffff, cum, 31);
    const uint64_t bits = df_mix(df_mix(df_mix(seed, D_WALK), pos0 + e), 0) >> 12;
    const float u = (float)(((double)bits + 0.5) * (1.0 / 4503599627370496.0)) * tot;
    const unsigned below = __ballot_sync(0xffffffff, lane < TOPK && cum <= u);
    const int k = min(__popc(below), TOPK - 1);
    if (lane < TOPK) {
      const int id = cand[e * TOPK + lane];
      q[e * vocab + id] = s;
      prev[e * TOPK + lane] = id;
    }
    if (lane == 0) { ids[e + 1] = (unsigned)cand[e * TOPK + k]; if (path) path[e] = k; }
    pidx = k;
    __syncwarp();
  }
}

// Fills a float buffer (q rows at load).
extern "C" __global__ void df_fill(float* x, long n, float v) {
  PDL();
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) x[i] = v;
}
// Block input: row 0 = bf16(rms(anchor embedding) * gamma), rows 1..7 = the normalized mask row. grid 8, 256 threads.
extern "C" __global__ void df_embed(const B* anchor, const B* gamma, const B* mask_normed, B* residual) {
  PDL();
  __shared__ float sh[8];
  if (blockIdx.x > 0) {
    for (int d = threadIdx.x; d < D; d += 256) residual[blockIdx.x * D + d] = mask_normed[d];
    return;
  }
  float v[9], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) { v[j] = b2f(anchor[threadIdx.x + 256 * j]); ss = fmaf(v[j], v[j], ss); }
  const float inv = rsqrtf(block_sum(ss, sh) / D + EPS);
#pragma unroll
  for (int j = 0; j < 9; ++j) { const int d = threadIdx.x + 256 * j; residual[d] = f2b(v[j] * inv * b2f(gamma[d])); }
}

// Tiled attention (default): one block per (KV head, tile of 64 keys) serves all 32 query columns that share the KV head
// (8 rows x 4 heads), with K (transposed) and V staged in shared memory once. 256 threads.
// Output partials as df_attn_parts, with parts = number of 64-key tiles, for df_attn_merge.
constexpr int AT = 64;
extern "C" __global__ void __launch_bounds__(256) df_attn_tile(const B* qkv, const B* ring_k, const B* ring_v,
                                                               int slot0, int count, int cap, float* parts) {
  PDL();
  __shared__ __align__(16) B qs[32][HD];        // 8 KB
  __shared__ __align__(16) B kt[HD][AT];        // 16 KB, transposed
  __shared__ __align__(16) B vs[AT][HD];        // 16 KB
  __shared__ float ps[32][AT];    // 8 KB
  const int kh = blockIdx.x, tile = blockIdx.y, t = threadIdx.x, k0 = tile * AT, total = count + BLOCK;
  const float scale = rsqrtf((float)HD);
  // staging with 16-byte loads: 16 chunks of 8 values per 128-wide row
  for (int i = t; i < 32 * 16; i += 256) {
    const int c = i >> 4, ch = i & 15, r = c / 4, h = kh * 4 + (c % 4);
    *reinterpret_cast<uint4*>(&qs[c][ch * 8]) = *reinterpret_cast<const uint4*>(qkv + (long)r * QKV + h * HD + ch * 8);
  }
  for (int i = t; i < AT * 16; i += 256) {
    const int k = i >> 4, ch = i & 15, j = k0 + k;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < count) {
      int sl = slot0 + j; if (sl >= cap) sl -= cap;
      const long o = ((long)sl * NKV + kh) * HD + ch * 8;
      kv = *reinterpret_cast<const uint4*>(ring_k + o); vv = *reinterpret_cast<const uint4*>(ring_v + o);
    } else if (j < total) {
      const long o = (long)(j - count) * QKV + QS + kh * HD + ch * 8;
      kv = *reinterpret_cast<const uint4*>(qkv + o); vv = *reinterpret_cast<const uint4*>(qkv + o + KVS);
    }
    *reinterpret_cast<uint4*>(&vs[k][ch * 8]) = vv;
    const B* kb = reinterpret_cast<const B*>(&kv);
#pragma unroll
    for (int e = 0; e < 8; ++e) kt[ch * 8 + e][k] = kb[e];
  }
  __syncthreads();
  const int c = t / 8, g = t % 8;
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = 0.f;
#pragma unroll 4
  for (int d = 0; d < HD; ++d) {
    const float q = b2f(qs[c][d]);
    const uint4 kk = *reinterpret_cast<const uint4*>(&kt[d][g * 8]);
    const B* kb = reinterpret_cast<const B*>(&kk);
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = fmaf(q, b2f(kb[j]), s[j]);
  }
  float m = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j) { s[j] = (k0 + g * 8 + j < total) ? s[j] * scale : -INFINITY; m = fmaxf(m, s[j]); }
  for (int o = 1; o < 8; o *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  float l = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { const float e = (m == -INFINITY) ? 0.f : __expf(s[j] - m); ps[c][g * 8 + j] = e; l += e; }
  for (int o = 1; o < 8; o *= 2) l += __shfl_xor_sync(0xffffffff, l, o);
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll 4
  for (int k = 0; k < AT; ++k) {
    const float p = ps[c][k];
    const uint4 v0 = *reinterpret_cast<const uint4*>(&vs[k][g * 16]), v1 = *reinterpret_cast<const uint4*>(&vs[k][g * 16 + 8]);
    const B* a0 = reinterpret_cast<const B*>(&v0); const B* a1 = reinterpret_cast<const B*>(&v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i] = fmaf(p, b2f(a0[i]), acc[i]); acc[8 + i] = fmaf(p, b2f(a1[i]), acc[8 + i]); }
  }
  const int r = c / 4, h = kh * 4 + (c % 4);
  float* o = parts + (((long)r * NH + h) * gridDim.y + tile) * (HD + 2);
  if (g == 0) { o[0] = m; o[1] = l; }
#pragma unroll
  for (int i = 0; i < 16; ++i) o[2 + g * 16 + i] = acc[i];
}

// ---------------------------------------------------------------- task draft-step-floor: draft-side FP8 GEMV
// Same lane mapping, MMA order and cross-warp reduction as the engine's tc_linear_fp8_body<1> (so the output bits
// are identical), with every weight chunk of the warp loaded before griddepcontrol.wait for any K = 256 * PER (the
// engine's body does that only for PER 9 / 12; o_proj K 4096 = PER 16, down K 6912 = PER 27 and fc K 9216 = PER 36
// take its 3-deep loop after the wait). grid (ceil(N / 16), ceil(T / 8)), 256 threads.
__device__ __forceinline__ uint32_t d8_fp8x2_to_f16x2(uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
__device__ __forceinline__ uint32_t d8_bf16x2_to_f16x2(uint32_t w) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(__uint_as_float(w & 0xffff0000u)), "f"(__uint_as_float(w << 16)));
  return r;
}
__device__ __forceinline__ void d8_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int PER>
__device__ __forceinline__ void d8_body(const B* __restrict__ x, long x_stride, const uint8_t* __restrict__ W8,
                                        const float* __restrict__ scale, int N, int K, int T, void* __restrict__ out,
                                        long out_stride, int out_mode) {
  constexpr int KS = 8;
  __shared__ float red[KS - 1][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n0 = blockIdx.x * 16, tb = blockIdx.y * 8;
  const int na = min(n0 + g, N - 1), nb = min(n0 + g + 8, N - 1);
  const uint8_t* wa = W8 + (long)na * K + 8 * t4;
  const uint8_t* wb = W8 + (long)nb * K + 8 * t4;
  const int row = tb + g;
  const bool live = row < T;
  const B* xr = x + (long)(live ? row : 0) * x_stride + 8 * t4;
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  uint2 ua[PER], ub[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int k0 = (warp * PER + i) * 32;
    ua[i] = __ldcs(reinterpret_cast<const uint2*>(wa + k0));
    ub[i] = __ldcs(reinterpret_cast<const uint2*>(wb + k0));
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int k0 = (warp * PER + i) * 32;
    const uint4 xv = live ? *reinterpret_cast<const uint4*>(xr + k0) : make_uint4(0, 0, 0, 0);
    d8_mma(d, d8_fp8x2_to_f16x2((uint16_t)(ua[i].x & 0xffff)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].x & 0xffff)),
           d8_fp8x2_to_f16x2((uint16_t)(ua[i].x >> 16)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].x >> 16)),
           d8_bf16x2_to_f16x2(xv.x), d8_bf16x2_to_f16x2(xv.y));
    d8_mma(d, d8_fp8x2_to_f16x2((uint16_t)(ua[i].y & 0xffff)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].y & 0xffff)),
           d8_fp8x2_to_f16x2((uint16_t)(ua[i].y >> 16)), d8_fp8x2_to_f16x2((uint16_t)(ub[i].y >> 16)),
           d8_bf16x2_to_f16x2(xv.z), d8_bf16x2_to_f16x2(xv.w));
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
      if (out_mode == 0) reinterpret_cast<B*>(out)[o] = f2b(v);
      else reinterpret_cast<float*>(out)[o] = v;
    }
  }
}
#define D8_KERNEL(P)                                                                                                   \
  extern "C" __global__ void __launch_bounds__(256) df_lin8_##P(const B* x, long xs, const uint8_t* W8, const float* s, \
                                                                int N, int K, int T, void* out, long os, int mode) {    \
    d8_body<P>(x, xs, W8, s, N, K, T, out, os, mode);                                                                  \
  }
D8_KERNEL(9)
D8_KERNEL(16)
D8_KERNEL(27)
D8_KERNEL(36)

// ---------------------------------------------------------------- task draft-step-floor: small ops, same bits
// df_conv with one element per thread over grid (8 rows, 9 column blocks): all loads independent (df_conv's stores
// to an un-restricted pointer kept each iteration's loads behind the previous store).
extern "C" __global__ void df_conv_w(const B* __restrict__ x, const B* __restrict__ proj, const B* __restrict__ base,
                                     int side, B* __restrict__ out) {
  PDL();
  const int r = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x, g = d / GS;
  const float c0 = b2f(base[(side * 2 + 0) * D + d]) + b2f(proj[r * PROJ + side * 2 * GROUPS + g]);
  float y = c0 * b2f(x[r * D + d]);
  if (r > 0) {
    const float c1 = b2f(base[(side * 2 + 1) * D + d]) + b2f(proj[r * PROJ + side * 2 * GROUPS + GROUPS + g]);
    y += c1 * b2f(x[(r - 1) * D + d]);
  }
  out[r * D + d] = f2b(y);
}
// df_add_norm with every load issued before the first store.
extern "C" __global__ void df_add_norm_w(B* __restrict__ residual, const B* __restrict__ add, const B* __restrict__ w,
                                         B* __restrict__ out) {
  PDL();
  __shared__ float sh[8];
  const long o = (long)blockIdx.x * D;
  float v[9], a[9], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) { v[j] = b2f(residual[o + threadIdx.x + 256 * j]); a[j] = add ? b2f(add[o + threadIdx.x + 256 * j]) : 0.f; }
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    if (add) { v[j] = b2f(f2b(v[j] + a[j])); residual[o + threadIdx.x + 256 * j] = f2b(v[j]); }
    ss = fmaf(v[j], v[j], ss);
  }
  const float inv = rsqrtf(block_sum(ss, sh) / D + EPS);
#pragma unroll
  for (int j = 0; j < 9; ++j) { const int d = threadIdx.x + 256 * j; out[o + d] = f2b(v[j] * inv * b2f(w[d])); }
}
// conv (side 1) of x into the residual, then the row norm: = df_conv(x, proj, base, 1, tmp); df_add_norm(residual,
// tmp, w, out), without tmp. grid 8 rows, 256 threads.
extern "C" __global__ void df_conv_add_norm(const B* __restrict__ x, const B* __restrict__ proj, const B* __restrict__ base,
                                            B* __restrict__ residual, const B* __restrict__ w, B* __restrict__ out) {
  PDL();
  __shared__ float sh[8];
  const int r = blockIdx.x;
  const long o = (long)r * D;
  float v[9], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int d = threadIdx.x + 256 * j, g = d / GS;
    const float c0 = b2f(base[2 * D + d]) + b2f(proj[r * PROJ + 2 * GROUPS + g]);
    float y = c0 * b2f(x[o + d]);
    if (r > 0) {
      const float c1 = b2f(base[3 * D + d]) + b2f(proj[r * PROJ + 3 * GROUPS + g]);
      y += c1 * b2f(x[o - D + d]);
    }
    v[j] = b2f(f2b(b2f(residual[o + d]) + b2f(f2b(y))));
  }
#pragma unroll
  for (int j = 0; j < 9; ++j) { residual[o + threadIdx.x + 256 * j] = f2b(v[j]); ss = fmaf(v[j], v[j], ss); }
  const float inv = rsqrtf(block_sum(ss, sh) / D + EPS);
#pragma unroll
  for (int j = 0; j < 9; ++j) { const int d = threadIdx.x + 256 * j; out[o + d] = f2b(v[j] * inv * b2f(w[d])); }
}

// Top 16 with warp-level rounds (no block barrier per round): each warp takes the top 16 of its lanes' values, then
// warp 0 takes the top 16 of the 8 x 16 warp winners. The result is the same as df_topk_part / df_topk_merge: the
// 16 largest under the order (value desc, index asc), in that order.
template <int PER>
__device__ __forceinline__ void warp_top16(float (&v)[PER], const int (&id)[PER], VI* out) {
  const int lane = threadIdx.x & 31;
  for (int k = 0; k < TOPK; ++k) {
    VI best{-INFINITY, 0x7fffffff};
#pragma unroll
    for (int j = 0; j < PER; ++j) best = vmax(best, VI{v[j], id[j]});
    for (int d = 16; d; d /= 2) best = vmax(best, VI{__shfl_xor_sync(0xffffffff, best.v, d), __shfl_xor_sync(0xffffffff, best.i, d)});
    if (lane == 0) out[k] = best;
#pragma unroll
    for (int j = 0; j < PER; ++j) if (id[j] == best.i) v[j] = -INFINITY;
  }
}
__device__ __forceinline__ void block_top16_finish(VI* sh, float* ov, int* oi) {
  __syncthreads();
  if (threadIdx.x >= 32) return;
  float v[4]; int id[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) { v[j] = sh[threadIdx.x * 4 + j].v; id[j] = sh[threadIdx.x * 4 + j].i; }
  __shared__ VI res[TOPK];
  warp_top16<4>(v, id, res);
  __syncwarp();
  if (threadIdx.x < TOPK) { ov[threadIdx.x] = res[threadIdx.x].v; oi[threadIdx.x] = res[threadIdx.x].i; }
}
// as df_topk_part; grid (rows, 64), 256 threads
extern "C" __global__ void df_topk_part_w(const B* logits, long stride, int n, float* pv, int* pi) {
  PDL();
  __shared__ VI sh[8 * TOPK];
  const int r = blockIdx.x, c = blockIdx.y, len = (n + TK_CHUNKS - 1) / TK_CHUNKS, c0 = c * len;
  float v[TK_PER]; int id[TK_PER];
#pragma unroll
  for (int j = 0; j < TK_PER; ++j) {
    const int i = c0 + threadIdx.x + 256 * j;
    id[j] = i;
    v[j] = (threadIdx.x + 256 * j < len && i < n) ? b2f(logits[r * stride + i]) : -INFINITY;
  }
  warp_top16<TK_PER>(v, id, sh + (threadIdx.x >> 5) * TOPK);
  block_top16_finish(sh, pv + (r * TK_CHUNKS + c) * TOPK, pi + (r * TK_CHUNKS + c) * TOPK);
}
// as df_topk_merge; grid rows, 256 threads
extern "C" __global__ void df_topk_merge_w(const float* pv, const int* pi, float* unary, int* cand) {
  PDL();
  __shared__ VI sh[8 * TOPK];
  const int r = blockIdx.x;
  float v[4]; int id[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) { v[j] = pv[r * TK_CHUNKS * TOPK + threadIdx.x * 4 + j]; id[j] = pi[r * TK_CHUNKS * TOPK + threadIdx.x * 4 + j]; }
  warp_top16<4>(v, id, sh + (threadIdx.x >> 5) * TOPK);
  block_top16_finish(sh, unary + r * TOPK, cand + r * TOPK);
}

// ---------------------------------------------------------------- task draft-step-floor: tensor-core attention
// Same work and partial format as df_attn_tile (one block per KV head and 64-key tile, all 32 query columns of that
// KV head: 8 rows x 4 heads), with S = Q K^T and O = P V on BF16 mma.sync (FP32 accumulation; P rounded to BF16).
// Not the same bits as df_attn_tile (summation order, P rounding): a draft-side numerics change. 128 threads.
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
constexpr int KP = HD + 8, VP = AT + 8, PP = AT + 8;
extern "C" __global__ void __launch_bounds__(128) df_attn_mma(const B* __restrict__ qkv, const B* __restrict__ ring_k,
                                                              const B* __restrict__ ring_v, int slot0, int count, int cap,
                                                              float* __restrict__ parts) {
  __shared__ __align__(16) B ks[AT][KP];     // keys x dims
  __shared__ __align__(16) B vt[HD][VP];     // dims x keys
  __shared__ __align__(16) B ps[32][PP];     // query columns x keys
  __shared__ float red[2][2][32];            // [max|sum][key half][column]
  const int kh = blockIdx.x, tile = blockIdx.y, t = threadIdx.x, k0 = tile * AT, total = count + BLOCK;
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, t4 = lane & 3, mt = warp & 1, half = warp >> 1;
  // K / V tile (ring and block rows are written by earlier kernels: wait first)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  for (int i = t; i < AT * 16; i += 128) {
    const int k = i >> 4, ch = i & 15, j = k0 + k;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < count) {
      int sl = slot0 + j; if (sl >= cap) sl -= cap;
      const long o = ((long)sl * NKV + kh) * HD + ch * 8;
      kv = *reinterpret_cast<const uint4*>(ring_k + o); vv = *reinterpret_cast<const uint4*>(ring_v + o);
    } else if (j < total) {
      const long o = (long)(j - count) * QKV + QS + kh * HD + ch * 8;
      kv = *reinterpret_cast<const uint4*>(qkv + o); vv = *reinterpret_cast<const uint4*>(qkv + o + KVS);
    }
    *reinterpret_cast<uint4*>(&ks[k][ch * 8]) = kv;
    const B* vb = reinterpret_cast<const B*>(&vv);
#pragma unroll
    for (int e = 0; e < 8; ++e) vt[ch * 8 + e][k] = vb[e];
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // Q fragments of this warp's 16 columns (column c = r * 4 + head-in-group), straight from global
  const int ca = mt * 16 + g, cb = ca + 8;
  const B* qa = qkv + (long)(ca >> 2) * QKV + (kh * 4 + (ca & 3)) * HD;
  const B* qb = qkv + (long)(cb >> 2) * QKV + (kh * 4 + (cb & 3)) * HD;
  uint32_t qf[8][4];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qf[s][0] = *reinterpret_cast<const uint32_t*>(qa + s * 16 + 2 * t4);
    qf[s][1] = *reinterpret_cast<const uint32_t*>(qb + s * 16 + 2 * t4);
    qf[s][2] = *reinterpret_cast<const uint32_t*>(qa + s * 16 + 2 * t4 + 8);
    qf[s][3] = *reinterpret_cast<const uint32_t*>(qb + s * 16 + 2 * t4 + 8);
  }
  __syncthreads();
  // S: this warp's 16 columns x 32 keys (key half `half`)
  float sc[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
    const int key = half * 32 + n * 8 + g;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&ks[key][s * 16 + 2 * t4]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&ks[key][s * 16 + 2 * t4 + 8]);
      mma_bf16(sc[n], qf[s][0], qf[s][1], qf[s][2], qf[s][3], b0, b1);
    }
  }
  const float scale = rsqrtf((float)HD);
  float ma = -INFINITY, mb = -INFINITY;
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const bool live = k0 + half * 32 + n * 8 + 2 * t4 + e < total;
      sc[n][e] = live ? sc[n][e] * scale : -INFINITY;
      sc[n][2 + e] = live ? sc[n][2 + e] * scale : -INFINITY;
      ma = fmaxf(ma, sc[n][e]); mb = fmaxf(mb, sc[n][2 + e]);
    }
  for (int o = 1; o < 4; o *= 2) { ma = fmaxf(ma, __shfl_xor_sync(0xffffffff, ma, o)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffff, mb, o)); }
  if (t4 == 0) { red[0][half][ca] = ma; red[0][half][cb] = mb; }
  __syncthreads();
  ma = fmaxf(red[0][0][ca], red[0][1][ca]); mb = fmaxf(red[0][0][cb], red[0][1][cb]);
  float la = 0.f, lb = 0.f;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const float e0 = ma == -INFINITY ? 0.f : __expf(sc[n][0] - ma), e1 = ma == -INFINITY ? 0.f : __expf(sc[n][1] - ma);
    const float e2 = mb == -INFINITY ? 0.f : __expf(sc[n][2] - mb), e3 = mb == -INFINITY ? 0.f : __expf(sc[n][3] - mb);
    la += e0 + e1; lb += e2 + e3;
    const int key = half * 32 + n * 8 + 2 * t4;
    *reinterpret_cast<uint32_t*>(&ps[ca][key]) = pack_bf16(e0, e1);
    *reinterpret_cast<uint32_t*>(&ps[cb][key]) = pack_bf16(e2, e3);
  }
  for (int o = 1; o < 4; o *= 2) { la += __shfl_xor_sync(0xffffffff, la, o); lb += __shfl_xor_sync(0xffffffff, lb, o); }
  if (t4 == 0) { red[1][half][ca] = la; red[1][half][cb] = lb; }
  __syncthreads();
  // O: this warp's 16 columns x 64 dims (dim half `half`), over the 64 keys
  float oc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oc[n][0] = oc[n][1] = oc[n][2] = oc[n][3] = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ps[ca][s * 16 + 2 * t4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ps[cb][s * 16 + 2 * t4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ps[ca][s * 16 + 2 * t4 + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ps[cb][s * 16 + 2 * t4 + 8]);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int dim = half * 64 + n * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vt[dim][s * 16 + 2 * t4]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vt[dim][s * 16 + 2 * t4 + 8]);
      mma_bf16(oc[n], a0, a1, a2, a3, b0, b1);
    }
  }
  const float La = red[1][0][ca] + red[1][1][ca], Lb = red[1][0][cb] + red[1][1][cb];
  float* oa = parts + (((long)(ca >> 2) * NH + kh * 4 + (ca & 3)) * gridDim.y + tile) * (HD + 2);
  float* ob = parts + (((long)(cb >> 2) * NH + kh * 4 + (cb & 3)) * gridDim.y + tile) * (HD + 2);
  if (half == 0 && t4 == 0) { oa[0] = ma; oa[1] = La; ob[0] = mb; ob[1] = Lb; }
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int dim = half * 64 + n * 8 + 2 * t4;
    *reinterpret_cast<float2*>(&oa[2 + dim]) = make_float2(oc[n][0], oc[n][1]);
    *reinterpret_cast<float2*>(&ob[2 + dim]) = make_float2(oc[n][2], oc[n][3]);
  }
}

// df_ctx_rope then df_ring_store for one (row, KV head): the K head normalised and rotated (norm_rope_head's
// arithmetic) straight into its ring slot, V copied. grid (rows, 8), 128 threads.
extern "C" __global__ void df_ctx_rope_store(const B* __restrict__ kv, int rows, const B* __restrict__ kw, B* __restrict__ ring_k,
                                             B* __restrict__ ring_v, unsigned long long start, int cap) {
  PDL();
  __shared__ float sh[4];
  __shared__ float nv[HD];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (t < rows - cap) return;
  const long slot = (long)((start + t) % (unsigned long long)cap);
  const B* src = kv + (long)t * 2 * KVS + h * HD;
  ring_v[slot * KVS + h * HD + d] = kv[(long)t * 2 * KVS + KVS + h * HD + d];
  const float x = b2f(src[d]);
  const float inv = rsqrtf(block_sum(x * x, sh) / HD + EPS);
  nv[d] = b2f(f2b(x * inv * b2f(kw[d])));
  __syncthreads();
  if (d < 64) {
    const unsigned long long pos = start + t;
    const float invf = 1.f / powf(10000.f, (float)(2 * d) / (float)HD);
    const float ph = (float)pos * invf;
    const float c = cosf(ph), s = sinf(ph), a = nv[d], b = nv[d + 64];
    ring_k[slot * KVS + h * HD + d] = f2b(a * c - b * s);
    ring_k[slot * KVS + h * HD + d + 64] = f2b(b * c + a * s);
  }
}
