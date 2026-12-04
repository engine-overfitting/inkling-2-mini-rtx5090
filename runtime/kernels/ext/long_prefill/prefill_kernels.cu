// Prefill-width kernels for the loop controller (task long-prefill-speed). Ported from neon-w1's uncommitted
// t/neon-exp worktree ("Direction B", engine_fast.cu there), made self-contained here.
// nvcc -cubin -arch=sm_120a -O3. Used for steps of >= 512 rows; decode / verify widths keep k_blend_down / k_blend_up.
//
// The controller per row: pair = bf16([rms(dest), rms(msg)]) [2D]; h = bf16(pair . down^T) [64] (a tensor-core
// GEMM, f_linear_* in the engine); blend = (1 - tanh(h . forget)) * dest + tanh(h . gain) * msg; out = rmsnorm(blend).
// The decode kernel k_blend_down recomputes both row norms per CTA and re-reads the 590 KB down matrix for every row
// (measured 34 + 21 ms per 2048-row chunk); here the down matrix is read once per GEMM tile.
// The engine's exact kernels provide the shared helpers and row structs (bf16, b2f, f2b, to_e4m3, RowSrc, RowDst,
// dst_row, store_e); included by relative path. The wide pre-attention kernel (task prefill-constant-part) is in
// pre_attn_wide.cuh.
#include "../../engine_kernels.cu"
// decode_kernels.cu provides PreAttn and the wide expert GEMM body (expert_wide_body, EXPERT_W); this module only
// instantiates prefill variants of them, the decode / verify kernels keep coming from decode_kernels.cubin.
#include "../kernel_decode/decode_kernels.cu"
#define HAVE_PREATTN_STRUCT
#include "pre_attn_wide.cuh"
// Task prefill-constant-part: the NVFP4 wide expert GEMMs with 64 weight rows per CTA (MT 4) instead of 32. MT does not
// enter the per-element arithmetic (byte-identical, test_moe_wide.cu); it halves the activation re-reads from L2
// (each activation k-slice is read by N / (16 MT) CTAs). Quiet, T = 2048 x top-8: w13 1177 -> 782 us, w2 467 -> 356 us.
EXPERT_W(k_expert_nvfp4_w13_wide_mt4, false, 4, 4)  // 64 x (1168 + 144) = 83968 B dynamic smem
EXPERT_W(k_expert_nvfp4_w2_wide_mt4, false, 4, 2)   // 64 x (592 + 72) = 42496 B
#define D 2304
DEV float warp_sum_f(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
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
DEV void tc_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// grid (T), block 256: pair[t, 0..D) = bf16(rms(dest[t])), pair[t, D..2D) = bf16(rms(msg[t])) (eps 1e-6, no gamma).
extern "C" __global__ void __launch_bounds__(256) f_blend_pair_norm(
    const float* __restrict__ dest, const float* __restrict__ msg, bf16* __restrict__ pair, int T) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  if (t >= T) return;
  const float* dr = dest + (long)t * D;
  const float* mr = msg + (long)t * D;
  float dv[9], mv[9];
  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int c = threadIdx.x + 256 * j;
    dv[j] = dr[c];
    mv[j] = mr[c];
    ss0 = fmaf(dv[j], dv[j], ss0);
    ss1 = fmaf(mv[j], mv[j], ss1);
  }
  ss0 = block_sum_f(ss0, red);
  ss1 = block_sum_f(ss1, red);
  const float r0 = rsqrtf(__fadd_rn(__fdiv_rn(ss0, (float)D), 1e-6f));
  const float r1 = rsqrtf(__fadd_rn(__fdiv_rn(ss1, (float)D), 1e-6f));
  bf16* pr = pair + (long)t * 2 * D;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int c = threadIdx.x + 256 * j;
    pr[c] = f2b(__fmul_rn(dv[j], r0));
    pr[D + c] = f2b(__fmul_rn(mv[j], r1));
  }
}

// grid (D / 32, ceil(T / 64)), block 256 (8 warps: 2 column tiles x 4 row tiles; a warp owns 16 dims x 16 rows).
// g = hidden . gain^T, f = hidden . forget^T on bf16 tensor cores (K = 64), blend = (1 - tanh f) dest + tanh g msg.
extern "C" __global__ void __launch_bounds__(256) f_blend_up_tc(
    const float* __restrict__ dest, const float* __restrict__ msg, const bf16* __restrict__ hidden,
    const bf16* __restrict__ gain, const bf16* __restrict__ forget, int T, float* __restrict__ blend) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int nw = warp & 1, rw = warp >> 1;
  const int n0 = blockIdx.x * 32 + nw * 16;
  const int tb = blockIdx.y * 64 + rw * 16;
  const int na = n0 + g, nb = n0 + g + 8;
  const bf16* ga = gain + (long)na * 64 + 8 * t4;
  const bf16* gb = gain + (long)nb * 64 + 8 * t4;
  const bf16* fa = forget + (long)na * 64 + 8 * t4;
  const bf16* fb = forget + (long)nb * 64 + 8 * t4;
  const uint4 ga0 = __ldg(reinterpret_cast<const uint4*>(ga));
  const uint4 gb0 = __ldg(reinterpret_cast<const uint4*>(gb));
  const uint4 ga1 = __ldg(reinterpret_cast<const uint4*>(ga + 32));
  const uint4 gb1 = __ldg(reinterpret_cast<const uint4*>(gb + 32));
  const uint4 fa0 = __ldg(reinterpret_cast<const uint4*>(fa));
  const uint4 fb0 = __ldg(reinterpret_cast<const uint4*>(fb));
  const uint4 fa1 = __ldg(reinterpret_cast<const uint4*>(fa + 32));
  const uint4 fb1 = __ldg(reinterpret_cast<const uint4*>(fb + 32));
  float dg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float df[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = tb + 8 * r + g;
    const bool live = row < T;
    const bf16* xr = hidden + (long)(live ? row : 0) * 64 + 8 * t4;
    const uint4 xv0 = live ? __ldg(reinterpret_cast<const uint4*>(xr)) : make_uint4(0, 0, 0, 0);
    const uint4 xv1 = live ? __ldg(reinterpret_cast<const uint4*>(xr + 32)) : make_uint4(0, 0, 0, 0);
    tc_mma(dg[r], ga0.x, gb0.x, ga0.y, gb0.y, xv0.x, xv0.y);
    tc_mma(dg[r], ga0.z, gb0.z, ga0.w, gb0.w, xv0.z, xv0.w);
    tc_mma(dg[r], ga1.x, gb1.x, ga1.y, gb1.y, xv1.x, xv1.y);
    tc_mma(dg[r], ga1.z, gb1.z, ga1.w, gb1.w, xv1.z, xv1.w);
    tc_mma(df[r], fa0.x, fb0.x, fa0.y, fb0.y, xv0.x, xv0.y);
    tc_mma(df[r], fa0.z, fb0.z, fa0.w, fb0.w, xv0.z, xv0.w);
    tc_mma(df[r], fa1.x, fb1.x, fa1.y, fb1.y, xv1.x, xv1.y);
    tc_mma(df[r], fa1.z, fb1.z, fa1.w, fb1.w, xv1.z, xv1.w);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = tb + 8 * r + 2 * t4 + c;
      if (row >= T) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = n0 + g + 8 * h;
        const long idx = (long)row * D + n;
        const float gv = dg[r][2 * h + c];
        const float fv = df[r][2 * h + c];
        blend[idx] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(fv)), dest[idx]), __fmul_rn(tanhf(gv), msg[idx]));
      }
    }
}
