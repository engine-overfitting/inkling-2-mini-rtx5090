// Optional DSpark committed-context maintenance. BF16 weights/outputs; no target kernels changed.
#include <cuda_bf16.h>
#include <math.h>
using bf16 = __nv_bfloat16;

__device__ float block_sum(float v, float* shared) {
  for (int d=16; d; d/=2) v += __shfl_down_sync(0xffffffff, v, d);
  if ((threadIdx.x & 31)==0) shared[threadIdx.x/32]=v;
  __syncthreads();
  v = threadIdx.x < blockDim.x/32 ? shared[threadIdx.x] : 0.f;
  if (threadIdx.x < 32) {
    for (int d=16; d; d/=2) v += __shfl_down_sync(0xffffffff, v, d);
    if (threadIdx.x==0) shared[0]=v;
  }
  __syncthreads();
  return shared[0];
}

extern "C" __global__ void dspark_mix(const bf16* features, const bf16* alpha,
                                      const bf16* norm, bf16* output, int mix) {
  __shared__ float sums[8];
  const int row=blockIdx.x, lane=threadIdx.x;
  float v[9], ss=0.f;
  #pragma unroll
  for (int j=0;j<9;++j) {
    const int d=lane+j*256;
    float x=0.f;
    #pragma unroll
    for (int tap=0;tap<4;++tap)
      x=fmaf(__bfloat162float(features[(long)row*9216+tap*2304+d]),
             __bfloat162float(alpha[mix*4+tap]),x);
    v[j]=x; ss=fmaf(x,x,ss);
  }
  float inv=rsqrtf(block_sum(ss,sums)/2304.f+1.e-6f);
  #pragma unroll
  for (int j=0;j<9;++j) {
    int d=lane+j*256;
    output[(long)row*2304+d]=__float2bfloat16_rn(v[j]*inv*__bfloat162float(norm[d]));
  }
}

// k_proj already rounded to BF16. Learned head RMSNorm rounds before NeoX RoPE,
// as store_context_kv() does. Absolute position is never reduced modulo a KV ring.
extern "C" __global__ void dspark_context_rope(bf16* key, const bf16* norm,
                                               const float* inv_freq, unsigned long long start) {
  __shared__ float sums[4];
  __shared__ bf16 normalized[128];
  const int t=blockIdx.x, h=blockIdx.y, d=threadIdx.x;
  bf16* row=key+((long)t*8+h)*128;
  float x=__bfloat162float(row[d]);
  float inv=rsqrtf(block_sum(x*x,sums)/128.f+1.e-6f);
  normalized[d]=__float2bfloat16_rn(x*inv*__bfloat162float(norm[d]));
  __syncthreads();
  if (d<64) {
    float phase=(float)(start+(unsigned)t)*inv_freq[d];
    float c=cosf(phase), s=sinf(phase);
    float a=__bfloat162float(normalized[d]), b=__bfloat162float(normalized[d+64]);
    row[d]=__float2bfloat16_rn(fmaf(a,c,-b*s));
    row[d+64]=__float2bfloat16_rn(fmaf(b,c,a*s));
  }
}

// ---------------------------------------------------------------- task draft-step-floor (same bits as before)
// PDL variants of the append kernels (launched with programmatic dependent launch under INKLING_DQ_SMALL=1).
extern "C" __global__ void dspark_mix_p(const bf16* features, const bf16* alpha,
                                      const bf16* norm, bf16* output, int mix) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __shared__ float sums[8];
  const int row=blockIdx.x, lane=threadIdx.x;
  float v[9], ss=0.f;
  #pragma unroll
  for (int j=0;j<9;++j) {
    const int d=lane+j*256;
    float x=0.f;
    #pragma unroll
    for (int tap=0;tap<4;++tap)
      x=fmaf(__bfloat162float(features[(long)row*9216+tap*2304+d]),
             __bfloat162float(alpha[mix*4+tap]),x);
    v[j]=x; ss=fmaf(x,x,ss);
  }
  float inv=rsqrtf(block_sum(ss,sums)/2304.f+1.e-6f);
  #pragma unroll
  for (int j=0;j<9;++j) {
    int d=lane+j*256;
    output[(long)row*2304+d]=__float2bfloat16_rn(v[j]*inv*__bfloat162float(norm[d]));
  }
}

extern "C" __global__ void dspark_context_rope_p(bf16* key, const bf16* norm,
                                               const float* inv_freq, unsigned long long start) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __shared__ float sums[4];
  __shared__ bf16 normalized[128];
  const int t=blockIdx.x, h=blockIdx.y, d=threadIdx.x;
  bf16* row=key+((long)t*8+h)*128;
  float x=__bfloat162float(row[d]);
  float inv=rsqrtf(block_sum(x*x,sums)/128.f+1.e-6f);
  normalized[d]=__float2bfloat16_rn(x*inv*__bfloat162float(norm[d]));
  __syncthreads();
  if (d<64) {
    float phase=(float)(start+(unsigned)t)*inv_freq[d];
    float c=cosf(phase), s=sinf(phase);
    float a=__bfloat162float(normalized[d]), b=__bfloat162float(normalized[d+64]);
    row[d]=__float2bfloat16_rn(fmaf(a,c,-b*s));
    row[d+64]=__float2bfloat16_rn(fmaf(b,c,a*s));
  }
}

// All ring-span copies of one append (and the frontier row) in one launch: grid (blocks, copies), 16-byte moves.
struct RingCopies { unsigned long long dst[16], src[16]; long long bytes[16]; int n; };
extern "C" __global__ void dspark_ring_copy(const __grid_constant__ RingCopies c) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int i = blockIdx.y;
  if (i >= c.n) return;
  const long long n16 = c.bytes[i] / 16;
  uint4* d = reinterpret_cast<uint4*>(c.dst[i]);
  const uint4* s = reinterpret_cast<const uint4*>(c.src[i]);
  for (long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x; k < n16; k += (long long)gridDim.x * blockDim.x) d[k] = s[k];
}
