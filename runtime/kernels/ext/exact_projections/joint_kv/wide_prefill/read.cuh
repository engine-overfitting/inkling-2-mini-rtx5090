// Reconstruct one F2C tile directly into the shipping prefill reader's padded, unswizzled rows.
// All 256 threads are original attention workers. Four lanes own each 128-channel row.
constexpr int joint_rows = 4096;
constexpr int joint_low = joint_rows * 896;
constexpr int joint_starts = joint_low + 1024;
constexpr int joint_patches = joint_starts + 8 * 65 * 4;

__device__ __forceinline__ void joint_prefill_base(
    const uint8_t* extent, int stream, int head, int tile_row, uint8_t* dst, int tid) {
  const int row = tid >> 2, lane = tid & 3;
  const uint32_t* directory = reinterpret_cast<const uint32_t*>(extent);
#pragma unroll
  for (int plane = 0; plane < 2; ++plane) {
    const uint8_t* blob = extent + directory[2 * stream + plane];
    const uint8_t* tile = blob + (size_t(head) * joint_rows + tile_row) * 112;
    const uint4 a = *reinterpret_cast<const uint4*>(tile + 64 * row + 16 * lane);
    const uint2 b = *reinterpret_cast<const uint2*>(tile + 4096 + 32 * row + 8 * lane);
    const uint32_t sign = *reinterpret_cast<const uint32_t*>(tile + 6144 + 16 * row + 4 * lane);
    const uint4* floor = reinterpret_cast<const uint4*>(blob + joint_low + 128 * head + 32 * lane);
    const uint4 l0 = floor[0], l1 = floor[1];
    const uint32_t base[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const uint32_t nibble[4] = {a.x, a.y, a.z, a.w};
    uint4* output = reinterpret_cast<uint4*>(dst + (plane * 64 + row) * 144 + 32 * lane);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t two_bits = half ? b.y : b.x;
      uint32_t bytes[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 4 * half + i, shift = 4 - 2 * i;
        const uint32_t low = (nibble[j / 2] >> (4 * (j & 1))) & 0x0f0f0f0fu;
        const uint32_t high = (shift < 0 ? two_bits >> -shift : two_bits << shift) & 0x30303030u;
        const uint32_t signs = (sign << (7 - j)) & 0x80808080u;
        bytes[i] = (low | high | signs) + (base[j] << 3);
      }
      output[half] = make_uint4(bytes[0], bytes[1], bytes[2], bytes[3]);
    }
  }
}

__device__ __forceinline__ void joint_prefill_patch(
    const uint8_t* extent, int stream, int head, int tile_row, uint8_t* dst, int tid) {
  const uint32_t* directory = reinterpret_cast<const uint32_t*>(extent);
  const int plane = tid >> 7;
  const uint8_t* blob = extent + directory[2 * stream + plane];
  const uint32_t* range = reinterpret_cast<const uint32_t*>(blob + joint_starts)
                        + 65 * head + tile_row / 64;
  const unsigned first = range[0], stop = range[1];
  const uint16_t* patches = reinterpret_cast<const uint16_t*>(blob + joint_patches);
  for (unsigned i = first + (tid & 127); i < stop; i += 128) {
    const unsigned entry = patches[i], r = (entry >> 7) & 63, col = entry & 127;
    uint8_t* byte = dst + (plane * 64 + r) * 144 + col;
    *byte = static_cast<uint8_t>(unsigned(*byte) + ((entry & 0x2000) ? 64u : 192u));
  }
}

#ifdef __CUDACC__
__device__ __forceinline__ void joint_issue_fp8_tile(
    const uint8_t* extent, int stream, int head, int tile_row, uint8_t* dst) {
  joint_prefill_base(extent, stream, head, tile_row, dst, threadIdx.x);
  __syncthreads(); // All base bytes must exist before another lane revises an exception.
  joint_prefill_patch(extent, stream, head, tile_row, dst, threadIdx.x);
}
#endif
