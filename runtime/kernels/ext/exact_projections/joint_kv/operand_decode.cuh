// Bit 6 of each FP8 byte (the high exponent bit) toggles for an out-of-window exponent.
// The last 1024 bytes of each 8192-byte plane slot hold transposed exception bits.
__device__ __forceinline__ void issue_zero_exceptions(uint32_t buf, const uint8_t* valid, int tid) {
    const int plane = tid >> 6, lane = tid & 63;
    cp16(buf + plane*8192 + 7168 + lane*16, valid, 0);
}

__device__ __forceinline__ void scatter_exceptions(uint32_t buf, uint32_t records, uint32_t patches, int row, int tid) {
    const int plane = tid >> 6, lane = tid & 63;
    const uint32_t index = records + plane*plane_record + 128 + 4*(row/64);
    const uint32_t start = joint_load32(index), count = joint_load32(index+4)-start;
    for (unsigned i=lane; i<count; i+=64) {
        const unsigned e = lds16(patches + plane*patch_slot + ((2*start)&15) + 2*i);
        const unsigned r=(e>>7)&63, col=e&127;
        const uint32_t addr=buf + plane*8192 + 7168 + r*16 + 4*(col/32);
        const uint32_t bit=1u << ((col&3)*8 + ((col>>2)&7));
        asm volatile("red.shared.or.b32 [%0], %1;" :: "r"(addr),"r"(bit) : "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ uint4 joint_operand16(uint32_t buf, uint32_t record, int row, int group) {
    const int half=group&1, pair=group>>1;
    const uint2 a=lds64(buf+64*row+8*group);
    const uint32_t b=joint_load32(buf+4096+32*row+4*group);
    const uint32_t sign=joint_load32(buf+6144+16*row+4*pair);
    const uint32_t except=joint_load32(buf+7168+16*row+4*pair);
    const uint4 window=lds128(record+16*group);
    const uint32_t low[4]={window.x,window.y,window.z,window.w};
    uint32_t data[4];
#pragma unroll
    for(int i=0;i<4;++i) {
        const int j=4*half+i, shift=4-2*i;
        const uint32_t nib=((i<2 ? a.x : a.y)>>(4*(i&1))) & 0x0f0f0f0fu;
        const uint32_t two=(shift<0 ? b>>-shift : b<<shift) & 0x30303030u;
        const uint32_t sg=(sign<<(7-j)) & 0x80808080u;
        const uint32_t correction=((except>>j)&0x01010101u)<<6;
        data[i]=((nib|two|sg)+(low[i]<<3)) ^ correction;
    }
    return make_uint4(data[0],data[1],data[2],data[3]);
}
