// The fast decode kernels of task kernel-decode-fusion (opus-kern) are written to be compiled after
// engine_kernels.cu. They get their own cubin so their helpers (mma_nvf4, ...) do not clash with the
// experiment kernels in runtime_kernels.cu. Without the file this cubin holds the exact kernels only
// and the engine keeps its provisional fast variants.
#include "engine_kernels.cu"
#if __has_include(<decode_kernels.cu>)
#include <decode_kernels.cu>
#endif
// task router-latency (opus-stream): the shorter routing chain k_route_fast_nvfp4 (and the handoff variants)
#include "ext/stream_kernel/stream_route.cu"
