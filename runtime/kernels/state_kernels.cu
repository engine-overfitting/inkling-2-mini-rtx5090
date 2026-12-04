// Kernels of the state manager (task kv-manager): a batched copy, and a probe that computes one
// attention row from whatever the manager hands a kernel, in canonical absolute-position tiles.
#include <stdint.h>
#include <cuda_bf16.h>

// ------------------------------------------------------------------------------------------------
// batched_copy: one block per piece (pieces are <= 256 KiB, split on the host). Pieces of one launch
// must be independent (no piece reads bytes another piece writes).
// ------------------------------------------------------------------------------------------------
struct CopyPiece {
  uint64_t dst, src, bytes;
};

extern "C" __global__ void __launch_bounds__(256) batched_copy(const CopyPiece* __restrict__ pieces, int n) {
  const CopyPiece p = pieces[blockIdx.x];
  uint8_t* d = reinterpret_cast<uint8_t*>(p.dst);
  const uint8_t* s = reinterpret_cast<const uint8_t*>(p.src);
  if (((p.dst | p.src | p.bytes) & 15) == 0) {
    uint4* d4 = reinterpret_cast<uint4*>(d);
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    for (uint64_t i = threadIdx.x; i < p.bytes / 16; i += blockDim.x) d4[i] = __ldcs(s4 + i);
  } else {
    for (uint64_t i = threadIdx.x; i < p.bytes; i += blockDim.x) d[i] = s[i];
  }
}

// ------------------------------------------------------------------------------------------------
// attn_probe: attention of ONE query row (24 heads x 128, fp32) over keys [lo, x] of one stream,
// reduced in absolute tiles [t*Tile, (t+1)*Tile) in increasing t; inside a tile, positions in
// increasing order. The key/value rows come either from extents (global) or from the ring plus an
// optional staging buffer (local). The arithmetic depends only on positions and values, so the
// decode path (all keys in the ring) and the prefill path (the chunk's keys in staging) must give
// identical bits if the manager hands both the same bytes.
// Rows are [8 KV heads][128] of bf16 (dtype 1) or fp8 e4m3 (dtype 0); query head h uses KV head h/3.
// ------------------------------------------------------------------------------------------------
struct KeySrc {
  int mode;                 // 0: extents, 1: ring (+ staging)
  int dtype;                // 0 fp8, 1 bf16
  // extents
  const uint64_t* extents;  // device table entries: base of extent i
  uint64_t k_plane_off, v_plane_off;  // byte offset of this stream's K / V plane inside an extent
  int E;
  // ring + staging
  uint64_t k_ring, v_ring;  // this stream's K / V ring base
  int wr;
  uint64_t k_stage, v_stage;  // staging rows for positions [stage_start, stage_start + stage_len)
  int stage_start, stage_len;
  int row_stride;           // bytes per position row (8 * 128 * elem) in ring / extent
  int stage_stride;         // bytes per position row in staging
};

__device__ __forceinline__ const uint8_t* key_row(const KeySrc& s, int p, bool v) {
  if (s.mode == 0) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(s.extents[p / s.E]);
    return base + (v ? s.v_plane_off : s.k_plane_off) + (uint64_t)(p % s.E) * s.row_stride;
  }
  if (s.stage_len > 0 && p >= s.stage_start && p < s.stage_start + s.stage_len)
    return reinterpret_cast<const uint8_t*>(v ? s.v_stage : s.k_stage) + (uint64_t)(p - s.stage_start) * s.stage_stride;
  return reinterpret_cast<const uint8_t*>(v ? s.v_ring : s.k_ring) + (uint64_t)(p % s.wr) * s.row_stride;
}

__device__ __forceinline__ float load_elem(const uint8_t* row, int i, int dtype) {
  if (dtype == 1) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(row)[i]);
  uint16_t pair = row[i];
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
  float f;
  asm("{\n .reg .f16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;\n}" : "=f"(f) : "r"(h2));
  return f;
}

// grid = 24 query heads, block = 128 threads (one per dim). Fixed-shape tree reductions only.
extern "C" __global__ void __launch_bounds__(128) attn_probe(KeySrc s, const float* __restrict__ q, int lo, int x, int tile,
                                                             float* __restrict__ out) {
  __shared__ float red[4];
  __shared__ float sc[256];
  const int h = blockIdx.x, d = threadIdx.x, kvh = h / 3;
  const float qd = q[h * 128 + d];
  float m = -INFINITY, l = 0.f, acc = 0.f;
  for (int t0 = (lo / tile) * tile; t0 <= x; t0 += tile) {
    const int a = max(t0, lo), b = min(t0 + tile - 1, x);
    // scores of the tile, in position order
    for (int p = a; p <= b; ++p) {
      float v = qd * load_elem(key_row(s, p, false) + 0, kvh * 128 + d, s.dtype);
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      __syncthreads();
      if ((d & 31) == 0) red[d >> 5] = v;
      __syncthreads();
      if (d == 0) sc[p - a] = ((red[0] + red[1]) + (red[2] + red[3])) * 0.08838834764831845f;
    }
    __syncthreads();
    float tm = -INFINITY;
    for (int p = a; p <= b; ++p) tm = fmaxf(tm, sc[p - a]);
    const float nm = fmaxf(m, tm);
    float tl = 0.f, ta = 0.f;
    for (int p = a; p <= b; ++p) {
      const float w = __expf(sc[p - a] - nm);
      tl += w;
      ta += w * load_elem(key_row(s, p, true), kvh * 128 + d, s.dtype);
    }
    const float r = __expf(m - nm);
    l = l * r + tl;
    acc = acc * r + ta;
    m = nm;
    __syncthreads();
  }
  out[h * 128 + d] = acc / l;
}
