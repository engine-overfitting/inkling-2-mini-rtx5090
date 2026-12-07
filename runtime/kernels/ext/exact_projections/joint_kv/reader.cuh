// F2C layout for one 4096-row FP8 plane. Each SM block owns one KV head.
constexpr int extent_rows = 4096;
constexpr int low_offset = extent_rows * 896;
constexpr int start_offset = low_offset + 1024;
constexpr int patch_offset = start_offset + 8 * 65 * 4;
constexpr int plane_record = 400, patch_slot = 2304;
constexpr unsigned char joint_type = 0x4a;

__device__ __forceinline__ uint32_t joint_load32(uint32_t p) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p));
    return v;
}
__device__ __forceinline__ void copy4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src));
}
// The two halves of the block handle K and V in parallel.
__device__ __forceinline__ void load_record(const uint8_t* extent, int stream, int head,
                                             uint32_t records, int tid) {
    int plane = tid >> 6, lane = tid & 63;
    uint32_t dst = records + plane_record * plane;
    uint32_t offset = reinterpret_cast<const uint32_t*>(extent)[2 * stream + plane];
    const uint8_t* blob = extent + offset;
    if (lane == 0)
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(dst+392), "r"(offset));
    if (lane < 8) cp16(dst+16*lane, blob+low_offset+128*head+16*lane, 16);
    for (int i = lane; i < 65; i += 64)
        copy4(dst+128+4*i, blob+start_offset+4*(65*head+i));
}

__device__ __forceinline__ void issue_joint(const uint8_t* extent, int head, int row,
                                             uint32_t buf, uint32_t records, uint32_t patches, int tid) {
    const int plane = tid >> 6, lane = tid & 63;
    uint32_t record = records + plane*plane_record;
    const uint8_t* blob = extent + joint_load32(record+392);
    const uint8_t* tile = blob + (size_t(head)*extent_rows+row)*112;
    buf += plane*8192;
#pragma unroll
    for (int i = lane; i < 448; i += 64) cp16(buf+16*i, tile+16*i, 16);
    const uint32_t index = record + 128 + 4*(row/64);
    const unsigned start = joint_load32(index), stop = joint_load32(index+4);
    const unsigned first = start/8;
    if (stop > start) {
        for (unsigned i = first+lane; i < (stop+7)/8; i+=64)
            cp16(patches+plane*patch_slot+16*(i-first), blob+patch_offset+size_t(16)*i, 16);
    }
}

__device__ __forceinline__ void expand_joint(uint32_t buf, uint32_t records, uint32_t patches,
                                              int tile_row, int tid) {
    const int plane = tid >> 6, lane = tid & 63, t = lane & 3;
    buf += plane*8192;
    uint32_t rec = records + plane*plane_record;
    const uint4 l0 = lds128(rec+32*t), l1 = lds128(rec+32*t+16);
    const uint32_t low[8] = {l0.x,l0.y,l0.z,l0.w,l1.x,l1.y,l1.z,l1.w};
    uint4 aa[4]; uint2 bb[4]; uint32_t cc[4];
#pragma unroll
    for (int n=0; n<4; ++n) {
        const int row = (lane>>2) + 16*n;
        aa[n] = lds128(buf+64*row+16*t);
        bb[n] = lds64(buf+4096+32*row+8*t);
        cc[n] = joint_load32(buf+6144+16*row+4*t);
    }
    __syncthreads();  // in-place expansion: all readers have consumed the compact bytes
#pragma unroll
    for (int n=0; n<4; ++n) {
        const int row = (lane>>2) + 16*n;
        const uint32_t a[] = {aa[n].x,aa[n].y,aa[n].z,aa[n].w};
#pragma unroll
        for (int half=0; half<2; ++half) {
            const uint32_t b = half ? bb[n].y : bb[n].x;
            uint32_t d[4];
#pragma unroll
            for (int i=0; i<4; ++i) {
                const int j = 4*half+i, shift = 4-2*i;
                const uint32_t nib = (a[j/2] >> (4*(j&1))) & 0x0f0f0f0fu;
                const uint32_t two = (shift < 0 ? b >> -shift : b << shift) & 0x30303030u;
                const uint32_t sign = (cc[n] << (7-j)) & 0x80808080u;
                d[i] = (nib | two | sign) + (low[j]<<3);
            }
            const int vec = (2*t+half) ^ (row&7);
            sts128(buf+128*row+16*vec, make_uint4(d[0],d[1],d[2],d[3]));
        }
    }
    __syncthreads();  // the patch addresses belong to arbitrary lanes
    const uint32_t index = rec + 128 + 4*(tile_row/64);
    const uint32_t first = joint_load32(index), count = joint_load32(index+4)-first;
    for (unsigned i = lane; i < count; i += 64) {
        const unsigned e = lds16(patches+plane*patch_slot+((2*first)&15)+2*i);
        const int row = (e>>7)&63, col = e&127;
        const uint32_t ptr = buf+128*row+16*((col>>4)^(row&7))+(col&15);
        const uint32_t val = lds8(ptr) + ((e&0x2000) ? 64u : 192u);
        asm volatile("st.shared.u8 [%0], %1;" :: "r"(ptr),"r"(val));
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(128, 2)
joint_fp8_roundtrip(const uint8_t* extent, int stream, uint8_t* out) {
    extern __shared__ __align__(128) unsigned char storage[];
    const int head=blockIdx.x, tile=blockIdx.y, tid=threadIdx.x;
    const uint32_t buf=smem_u32(storage), records=buf+16384, patches=records+800;
    load_record(extent,stream,head,records,tid);
    cp_commit(); cp_wait<0>(); __syncthreads();
    issue_joint(extent,head,64*tile,buf,records,patches,tid);
    cp_commit(); cp_wait<0>(); __syncthreads();
    expand_joint(buf,records,patches,64*tile,tid);
    for (int i=tid; i<1024; i+=128) {
        const int plane=i/512, row=(i/8)%64, col=i%8;
        uint4 v=lds128(buf+8192*plane+128*row+16*(col^(row&7)));
        uint8_t* dst=out+((plane*extent_rows+64*tile+row)*8+head)*128+16*col;
        *reinterpret_cast<uint4*>(dst)=v;
    }
}
