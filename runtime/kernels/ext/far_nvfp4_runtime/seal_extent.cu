// Single committed global extent, 16 plane-major arrays of 4096 rows.
// grid=(16384,1,1), block=(256,1,1). All pointers belong to the caller's stream.
// src, dst and invalid must be disjoint. Clear invalid before launch. A set bit
// rejects the entire destination; the caller retains the live FP8 source.
#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float expand_e4m3(uint8_t byte) {
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(uint16_t(byte)));
    return __half2float(__ushort_as_half(uint16_t(halves)));
}

static __device__ __forceinline__ uint8_t pack_pair(float even, float odd) {
    uint16_t pair;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u16.u8 %0,q; }"
        : "=h"(pair) : "f"(odd), "f"(even));
    // kvquant.py encodes both signs of zero magnitude as +0.
    if (!(pair & 7)) pair &= 0xf0;
    if (!(pair & 0x70)) pair &= 0x0f;
    return uint8_t(pair);
}

extern "C" __global__ __launch_bounds__(256)
void seal_global_fp8_nvfp4(const uint8_t* __restrict__ src,
                           uint8_t* __restrict__ dst,
                           uint32_t* __restrict__ invalid) {
    const unsigned group = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 words = reinterpret_cast<const uint4*>(src)[group];
    const uint32_t input[4] = {words.x, words.y, words.z, words.w};
    float x[16];
    uint8_t largest = 0;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const uint8_t code = uint8_t(input[i / 4] >> (8 * (i % 4)));
        const uint8_t magnitude = code & 0x7f;
        largest = max(unsigned(largest), unsigned(magnitude));
        x[i] = expand_e4m3(code);
    }
    // Finite E4M3FN magnitudes are ordered by their unsigned byte code.
    if (largest == 0x7f) {
        atomicOr(invalid, 1u);
        return;
    }
    uint16_t rounded;
    const float unrounded_scale = __fdiv_rn(expand_e4m3(largest), 6.0f);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;"
        : "=h"(rounded) : "f"(0.0f), "f"(unrounded_scale));
    const uint8_t scale_code = uint8_t(rounded);
    const float scale = expand_e4m3(scale_code);
    uint32_t codes[2] = {};
    if (scale_code) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float a = __fdiv_rn(x[2*i], scale);
            const float b = __fdiv_rn(x[2*i+1], scale);
            codes[i / 4] |= uint32_t(pack_pair(a, b)) << (8 * (i % 4));
        }
    }
    uint8_t* row = dst + (group / 64) * 576;
    const unsigned block = group % 64;
    reinterpret_cast<uint2*>(row)[block] = make_uint2(codes[0], codes[1]);
    row[512 + block] = scale_code;
}

static __device__ __forceinline__ void pack_one_16group(const uint4 words, uint8_t* dst_plane,
                                                        unsigned g_in_plane, uint32_t* invalid) {
    const uint32_t input[4] = {words.x, words.y, words.z, words.w};
    float x[16];
    uint8_t largest = 0;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const uint8_t code = uint8_t(input[i / 4] >> (8 * (i % 4)));
        const uint8_t magnitude = code & 0x7f;
        largest = max(unsigned(largest), unsigned(magnitude));
        x[i] = expand_e4m3(code);
    }
    if (largest == 0x7f) {
        atomicOr(invalid, 1u);
        return;
    }
    uint16_t rounded;
    const float unrounded_scale = __fdiv_rn(expand_e4m3(largest), 6.0f);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;"
        : "=h"(rounded) : "f"(0.0f), "f"(unrounded_scale));
    const uint8_t scale_code = uint8_t(rounded);
    const float scale = expand_e4m3(scale_code);
    uint32_t codes[2] = {};
    if (scale_code) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float a = __fdiv_rn(x[2*i], scale);
            const float b = __fdiv_rn(x[2*i+1], scale);
            codes[i / 4] |= uint32_t(pack_pair(a, b)) << (8 * (i % 4));
        }
    }
    uint8_t* row = dst_plane + (size_t)(g_in_plane / 64) * 576;
    const unsigned block = g_in_plane % 64;
    reinterpret_cast<uint2*>(row)[block] = make_uint2(codes[0], codes[1]);
    row[512 + block] = scale_code;
}

static __device__ __forceinline__ void copy_one_16group_fp8(const uint4 words, uint8_t* dst_plane,
                                                            unsigned g_in_plane, uint32_t* invalid) {
    const uint32_t input[4] = {words.x, words.y, words.z, words.w};
    uint8_t largest = 0;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const uint8_t code = uint8_t(input[i / 4] >> (8 * (i % 4)));
        largest = max(unsigned(largest), unsigned(code & 0x7f));
    }
    if (largest == 0x7f) {
        atomicOr(invalid, 1u);
        return;
    }
    reinterpret_cast<uint4*>(dst_plane)[g_in_plane] = words;
}

// Task fp8k-1m: all 8 global streams store FP8 K (4 MiB) + NVFP4 V (2.25 MiB) = 50 MiB/extent.
// Stream s layout: K at s * 4096 * 1600, V at s * 4096 * 1600 + 4096 * 1024.
// Same grid=(16384,1,1), block=(256,1,1) as seal_global_fp8_nvfp4.
extern "C" __global__ __launch_bounds__(256)
void seal_global_fp8_fp8k_nv4v(const uint8_t* __restrict__ src,
                               uint8_t* __restrict__ dst,
                               uint32_t* __restrict__ invalid) {
    const unsigned group = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned plane = group >> 18;      // 0..15
    const unsigned g = group & 0x3ffffu;     // 0..262143 (4096 rows x 64 groups/row)
    const unsigned s = plane >> 1;           // 0..7
    const unsigned kv = plane & 1;           // 0=K, 1=V
    const uint4 words = reinterpret_cast<const uint4*>(src)[group];
    uint8_t* dst_s = dst + (size_t)s * (4096ULL * 1600ULL);
    if (kv == 0) {
        copy_one_16group_fp8(words, dst_s, g, invalid);
    } else {
        pack_one_16group(words, dst_s + 4096ULL * 1024ULL, g, invalid);
    }
}

// Task fp8k-1m: stream 0 stores FP8 K (4 MiB) + NVFP4 V (2.25 MiB); streams 1..7 store NVFP4 K + V (4.5 MiB each).
// Total extent = 37.75 MiB (38 MiB in 2 MiB KV units). Same grid=(16384,1,1), block=(256,1,1).
extern "C" __global__ __launch_bounds__(256)
void seal_global_fp8_fp8k_s0(const uint8_t* __restrict__ src,
                             uint8_t* __restrict__ dst,
                             uint32_t* __restrict__ invalid) {
    const unsigned group = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned plane = group >> 18;
    const unsigned g = group & 0x3ffffu;
    const unsigned s = plane >> 1;
    const unsigned kv = plane & 1;
    const uint4 words = reinterpret_cast<const uint4*>(src)[group];
    if (s == 0 && kv == 0) {
        copy_one_16group_fp8(words, dst, g, invalid);
    } else if (s == 0) {
        pack_one_16group(words, dst + 4096ULL * 1024ULL, g, invalid);
    } else {
        uint8_t* dst_p = dst + 4096ULL * 1600ULL + (size_t)((s - 1) * 2 + kv) * (4096ULL * 576ULL);
        pack_one_16group(words, dst_p, g, invalid);
    }
}
