// Single-user Inkling 2 Mini draft. Base logits come from the resident target LM head.
// All matrices are BF16 row-major. Each warp accumulates one output in FP32.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
using B = __nv_bfloat16;
constexpr int D = 2304, R = 256, G = 3 * R, K = 2 * R + 2 * D;
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float sum_warp(float v) {
    for (int s = 16; s; s >>= 1) v += __shfl_down_sync(0xffffffff, v, s);
    return v;
}

// The frontier term is identical across steps and is computed only once per warp.
extern "C" __global__ void ds_readout_context(const B* hidden, const B* frontier, const B* w,
                                             const B* bias, float* ctx, int steps) {
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= G) return;
    const B* wr = w + row * K + 2 * R;
    float frontier_dot = 0.0f, h[7] = {};
    for (int j = lane; j < D; j += 32) {
        frontier_dot = fmaf(float(wr[D + j]), float(frontier[j]), frontier_dot);
        float coeff = float(wr[j]);
        for (int i = 0; i < steps; ++i)
            h[i] = fmaf(coeff, float(hidden[i * D + j]), h[i]);
    }
    float shared = sum_warp(frontier_dot) + float(bias[row]);
    for (int i = 0; i < steps; ++i) {
        float projected = sum_warp(h[i]);
        if (lane == 0) ctx[i * G + row] = shared + projected;
    }
}

// Task dspark-draft-cost: the same dot products with 4 warps per output row (block 128, grid G): ds_readout_context
// runs 768 warps over 72 dependent iterations each (48 us measured); here each warp covers a quarter of D and the
// partials are added in a fixed order through shared memory. Draft-side arithmetic only.
extern "C" __global__ void __launch_bounds__(128) ds_readout_context4(const B* hidden, const B* frontier, const B* w,
                                             const B* bias, float* ctx, int steps) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = blockIdx.x;
    __shared__ float part[4][8];
    const B* wr = w + row * K + 2 * R;
    float frontier_dot = 0.0f, h[7] = {};
    for (int j = warp * (D / 4) + lane; j < (warp + 1) * (D / 4); j += 32) {
        frontier_dot = fmaf(float(wr[D + j]), float(frontier[j]), frontier_dot);
        const float coeff = float(wr[j]);
#pragma unroll
        for (int i = 0; i < 7; ++i)
            if (i < steps) h[i] = fmaf(coeff, float(hidden[i * D + j]), h[i]);
    }
    frontier_dot = sum_warp(frontier_dot);
#pragma unroll
    for (int i = 0; i < 7; ++i) h[i] = sum_warp(h[i]);
    if (lane == 0) {
        part[warp][7] = frontier_dot;
#pragma unroll
        for (int i = 0; i < 7; ++i) part[warp][i] = h[i];
    }
    __syncthreads();
    if (threadIdx.x < steps) {
        const int i = threadIdx.x;
        const float shared = ((part[0][7] + part[1][7]) + part[2][7]) + part[3][7] + float(bias[row]);
        ctx[i * G + row] = shared + (((part[0][i] + part[1][i]) + part[2][i]) + part[3][i]);
    }
}

extern "C" __global__ void ds_readout_step(const B* state, const B* previous,
                                          const B* w, const float* ctx, float* raw, int first) {
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= G) return;
    const B* wr = w + row * K;
    float v = 0;
    for (int j = lane; j < R; j += 32) {
        if (!first) v = fmaf(float(wr[j]), float(state[j]), v);
        v = fmaf(float(wr[R+j]), float(previous[j]), v);
    }
    float dot = sum_warp(v);
    if (lane == 0) raw[row] = dot + ctx[row];
}

// Task dspark-device-loop: the same step with the previous token's Markov embedding row gathered on
// the device (table [vocab, R] BF16, ids[j] = previous token; an out-of-range id reads row 0 and is
// rejected by the host after the block's single readback).
extern "C" __global__ void ds_readout_step_ids(const B* state, const B* table, const unsigned* ids, int j,
                                              const B* w, const float* ctx, float* raw, int first, unsigned vocab) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= G) return;
    unsigned id = ids[j];
    const B* previous = table + (size_t)(id < vocab ? id : 0u) * R;
    const B* wr = w + row * K;
    float v = 0;
    for (int i = lane; i < R; i += 32) {
        if (!first) v = fmaf(float(wr[i]), float(state[i]), v);
        v = fmaf(float(wr[R+i]), float(previous[i]), v);
    }
    float dot = sum_warp(v);
    if (lane == 0) raw[row] = dot + ctx[row];
}

extern "C" __global__ void ds_readout_gate(const float* raw, B* state, B* latent, int first) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int j = threadIdx.x;
    float gate = bf(__fdiv_rn(1.0f, 1.0f + expf(-bf(raw[j]))));
    float candidate = bf(tanhf(bf(raw[R + j])));
    float keep = first ? 0.0f : bf(gate * float(state[j]));
    float update = bf(bf(1.0f - gate) * candidate);
    state[j] = __float2bfloat16_rn(keep + update);
    latent[j] = __float2bfloat16_rn(tanhf(bf(raw[2 * R + j])));
}

// Folded recurrent readout, learned bias and temperature-one softcap share one weight read.
// The BF16 roundings before the sum, before tanh and after the cap are observable by q.
extern "C" __global__ void ds_readout_logits(const B* base, const B* w, const B* bias,
                                            const B* latent, float* q, int vocab, float cap) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= vocab) return;
    float v = 0.0f;
    for (int j = lane; j < R; j += 32) v = fmaf(float(w[row * R + j]), float(latent[j]), v);
    float dot = sum_warp(v);
    if (lane == 0) {
        float correction = bf(dot + float(bias[row]));
        float combined = bf(float(base[row]) + correction);
        q[row] = bf(cap * tanhf(combined / cap));
    }
}

// T=1 proposal domain, mix and 52-bit midpoints mirror session/sampled_verify.rs.
// Gumbel-max is invariant under the row's common log normalizer. Keep FP64 through
// comparison; on an exact score tie the host walks token IDs in ascending order.
#include <stdint.h>
struct Draw {
    double score;
    uint32_t token;
};
static_assert(sizeof(Draw) == 16, "host workspace stride");
constexpr uint32_t NO_TOKEN = UINT32_MAX, BAD_LOGIT = UINT32_MAX - 1;
__device__ __forceinline__ uint64_t ds_mix(uint64_t a, uint64_t b) {
    uint64_t x = a ^ (b * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}
__device__ __forceinline__ Draw ds_better(Draw a, Draw b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}
__device__ Draw ds_warp_best(Draw pair) {
    for (int d = 16; d; d >>= 1) {
        Draw other = {__shfl_down_sync(0xffffffff, pair.score, d),
                      __shfl_down_sync(0xffffffff, pair.token, d)};
        pair = ds_better(pair, other);
    }
    return pair;
}
// Both stages launch exactly 256 threads, then only lane 0 owns the block result.
__device__ Draw ds_block_best(Draw value) {
    __shared__ Draw warps[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    value = ds_warp_best(value);
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < 8 ? warps[lane] : Draw{-INFINITY, NO_TOKEN};
        value = ds_warp_best(value);
    }
    return value;
}

extern "C" __global__ void ds_sample_partial(const float* q, uint32_t vocab,
                                              uint64_t seed, uint64_t position, Draw* partial) {
    const uint64_t key = ds_mix(ds_mix(seed, 0x64726166742d7431ULL), position);
    Draw best = {-INFINITY, NO_TOKEN};
    // Four coalesced groups per CTA; the last CTA can be partial.
    for (int j = 0; j < 4; ++j) {
        uint32_t token = (blockIdx.x * 4 + j) * blockDim.x + threadIdx.x;
        if (token >= vocab) break;
        const float v = q[token];
        if (isnan(v) || v == INFINITY) {
            best = {INFINITY, BAD_LOGIT};
            break;
        }
        if (v == -INFINITY) continue;
        const double u = (double(ds_mix(key, token) >> 12) + 0.5) * 0x1p-52;
        // seed ~0: greedy (argmax q) proposal, task bytes-per-token-1m one-hot draft arm
        best = ds_better(best, {seed == ~0ULL ? double(v) : double(v) - log(-log(u)), token});
    }
    best = ds_block_best(best);
    if (threadIdx.x == 0) partial[blockIdx.x] = best;
}

extern "C" __global__ void ds_sample_finish(const Draw* partial, uint32_t count, uint32_t* id) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    Draw best = {-INFINITY, NO_TOKEN};
    for (uint32_t j = threadIdx.x; j < count; j += blockDim.x)
        best = ds_better(best, partial[j]);
    best = ds_block_best(best);
    if (threadIdx.x == 0) *id = best.token;
}

// Task dspark-draft-cost (opus-verify2): ds_sample_partial with the FP64 Gumbel keys computed only for tokens that can
// still win. Every token first gets an FP32 key with a conservative error interval [lo, hi] (u rounded to FP32,
// logf to a few ulp, x4 margin; u within 2^-20 of 1, where FP32 cannot resolve -log(u), is always a candidate). A
// token whose hi is below the block's largest lo cannot be the block's exact maximum, so the exact FP64 key (the
// expression of ds_sample_partial, same tie rule) is evaluated only for the rest: the block result is identical.
extern "C" __global__ void __launch_bounds__(256) ds_sample_partial2(const float* q, uint32_t vocab,
                                              uint64_t seed, uint64_t position, Draw* partial) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // PDL (task dspark-lowbit-draft); no-op without
    const uint64_t key = ds_mix(ds_mix(seed, 0x64726166742d7431ULL), position);
    __shared__ float red[8];
    const bool greedy = seed == ~0ULL;
    float lo[4], hi[4], vv[4];
    double uu[4];
    bool bad = false;
    float mylo = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo[j] = -INFINITY, hi[j] = -INFINITY, vv[j] = -INFINITY, uu[j] = 0.5;
        const uint32_t token = (blockIdx.x * 4 + j) * blockDim.x + threadIdx.x;
        if (token >= vocab || bad) continue;
        const float v = q[token];
        if (isnan(v) || v == INFINITY) { bad = true; continue; }
        if (v == -INFINITY) continue;
        vv[j] = v;
        if (greedy) { lo[j] = hi[j] = v; mylo = fmaxf(mylo, v); continue; }
        const double u = (double(ds_mix(key, token) >> 12) + 0.5) * 0x1p-52;
        uu[j] = u;
        if (u > 1.0 - 0x1p-20) { hi[j] = INFINITY; continue; }  // always a candidate, never sets the threshold
        const float L = -logf((float)u);                        // >= ~9.5e-7
        const float errL = 1.2e-7f + 2.4e-7f * L;
        const float G = -logf(L);
        const float errG = errL / L * 1.25f + 2.4e-7f * fabsf(G) + 1e-7f;
        const float k = v + G;
        const float err = 4.0f * (errG + 1.2e-7f * (fabsf(v) + fabsf(G)));
        lo[j] = k - err, hi[j] = k + err;
        mylo = fmaxf(mylo, lo[j]);
    }
    // block threshold: the largest lower bound
    float t = mylo;
    for (int d = 16; d; d >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, d));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    float thr = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) thr = fmaxf(thr, red[w]);
    Draw best = {-INFINITY, NO_TOKEN};
    if (bad) {
        best = {INFINITY, BAD_LOGIT};
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (vv[j] == -INFINITY || hi[j] < thr) continue;
            const uint32_t token = (blockIdx.x * 4 + j) * blockDim.x + threadIdx.x;
            best = ds_better(best, {greedy ? double(vv[j]) : double(vv[j]) - log(-log(uu[j])), token});
        }
    }
    best = ds_block_best(best);
    if (threadIdx.x == 0) partial[blockIdx.x] = best;
}


// Task dspark-lowbit-draft: ds_readout_logits with the fold matrix in e4m3 rows (one f32 scale per vocabulary row, the
// engine's f_quant_bf16_fp8_row): half the bytes of the per-step weight read. Lane l covers j = 8 l .. 8 l + 7.
extern "C" __global__ void ds_readout_logits8(const B* base, const uint8_t* w8, const float* wscale, const B* bias,
                                             const B* latent, float* q, int vocab, float cap) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= vocab) return;
    const uint2 c = *reinterpret_cast<const uint2*>(w8 + (long)row * R + 8 * lane);
    const uint32_t cw[2] = {c.x, c.y};
    float v = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t pair = (uint16_t)(cw[h] >> (16 * i));
            uint32_t f2;
            asm("{\n .reg .b16 t;\n mov.b16 t, %1;\n cvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(f2) : "h"(pair));
            const __half2 hh = *reinterpret_cast<const __half2*>(&f2);
            const int j = 8 * lane + 4 * h + 2 * i;
            v = fmaf(__low2float(hh), float(latent[j]), v);
            v = fmaf(__high2float(hh), float(latent[j + 1]), v);
        }
    float dot = sum_warp(v) * wscale[row];
    if (lane == 0) {
        float correction = bf(dot + float(bias[row]));
        float combined = bf(float(base[row]) + correction);
        q[row] = bf(cap * tanhf(combined / cap));
    }
}

// ---------------------------------------------------------------- task draft-step-floor (same bits as before)
// ds_readout_logits8 and ds_sample_partial2 in one launch: block b computes the q rows of tokens b*1024 .. +1023
// (warp w: 128 rows, 8 in flight; each row's arithmetic is ds_readout_logits8's), then runs ds_sample_partial2's body
// on the same 1,024 tokens and writes partial[b]. ds_sample_finish follows. grid DRAW_BLOCKS, 256 threads.
extern "C" __global__ void __launch_bounds__(256) ds_readout_logits8_draw(const B* base, const uint8_t* w8, const float* wscale,
        const B* bias, const B* latent, float* q, int vocab, float cap, uint64_t seed, uint64_t position, Draw* partial) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float lat[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lat[j] = float(latent[8 * lane + j]);
    const int row0 = blockIdx.x * 1024 + warp * 128;
    for (int i0 = 0; i0 < 128; i0 += 8) {
        uint2 c[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int row = min(row0 + i0 + u, vocab - 1);
            c[u] = *reinterpret_cast<const uint2*>(w8 + (long)row * R + 8 * lane);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int row = row0 + i0 + u;
            const uint32_t cw[2] = {c[u].x, c[u].y};
            float v = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint16_t pair = (uint16_t)(cw[h] >> (16 * i));
                    uint32_t f2;
                    asm("{\n .reg .b16 t;\n mov.b16 t, %1;\n cvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(f2) : "h"(pair));
                    const __half2 hh = *reinterpret_cast<const __half2*>(&f2);
                    const int j = 4 * h + 2 * i;
                    v = fmaf(__low2float(hh), lat[j], v);
                    v = fmaf(__high2float(hh), lat[j + 1], v);
                }
            const float s = sum_warp(v);
            if (row < vocab && lane == 0) {
                const float dot = s * wscale[row];
                float correction = bf(dot + float(bias[row]));
                float combined = bf(float(base[row]) + correction);
                q[row] = bf(cap * tanhf(combined / cap));
            }
        }
    }
    __syncthreads();
    // ds_sample_partial2's body (tokens (b * 4 + j) * 256 + t)
    const uint64_t key = ds_mix(ds_mix(seed, 0x64726166742d7431ULL), position);
    __shared__ float red[8];
    const bool greedy = seed == ~0ULL;
    float lo[4], hi[4], vv[4];
    double uu[4];
    bool bad = false;
    float mylo = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo[j] = -INFINITY, hi[j] = -INFINITY, vv[j] = -INFINITY, uu[j] = 0.5;
        const uint32_t token = (blockIdx.x * 4 + j) * blockDim.x + threadIdx.x;
        if (token >= (uint32_t)vocab || bad) continue;
        const float v = __ldcg(q + token);
        if (isnan(v) || v == INFINITY) { bad = true; continue; }
        if (v == -INFINITY) continue;
        vv[j] = v;
        if (greedy) { lo[j] = hi[j] = v; mylo = fmaxf(mylo, v); continue; }
        const double u = (double(ds_mix(key, token) >> 12) + 0.5) * 0x1p-52;
        uu[j] = u;
        if (u > 1.0 - 0x1p-20) { hi[j] = INFINITY; continue; }
        const float L = -logf((float)u);
        const float errL = 1.2e-7f + 2.4e-7f * L;
        const float G = -logf(L);
        const float errG = errL / L * 1.25f + 2.4e-7f * fabsf(G) + 1e-7f;
        const float k = v + G;
        const float err = 4.0f * (errG + 1.2e-7f * (fabsf(v) + fabsf(G)));
        lo[j] = k - err, hi[j] = k + err;
        mylo = fmaxf(mylo, lo[j]);
    }
    float t = mylo;
    for (int d = 16; d; d >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, d));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    float thr = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) thr = fmaxf(thr, red[w]);
    Draw best = {-INFINITY, NO_TOKEN};
    if (bad) {
        best = {INFINITY, BAD_LOGIT};
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (vv[j] == -INFINITY || hi[j] < thr) continue;
            const uint32_t token = (blockIdx.x * 4 + j) * blockDim.x + threadIdx.x;
            best = ds_better(best, {greedy ? double(vv[j]) : double(vv[j]) - log(-log(uu[j])), token});
        }
    }
    best = ds_block_best(best);
    if (threadIdx.x == 0) partial[blockIdx.x] = best;
}
