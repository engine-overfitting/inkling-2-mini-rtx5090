// Device code of the runtime. Slice 1 has no model kernels of its own: it embeds the measured
// experiment kernels unchanged (decode GEMVs, NVFP4 gather-GEMV, RMSNorm, empty probes), so the
// numbers the runtime reports are for exactly the code that kernel-bandwidth-bench timed.
// Built by build.rs: nvcc -cubin -arch=sm_120a -O3 (the "a" target is required for block-scaled mma).
#include "ext/kernel_bandwidth/bench_kernels.cu"
#include "state_kernels.cu"
#include "engine_kernels.cu"
#include "engine_fast.cu"
