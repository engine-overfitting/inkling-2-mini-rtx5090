// gpuprof synthetic CUDA-graph program (task gpuprof): a decode-step look-alike with KNOWN bytes, used to
// develop the tracer without the model (<= 2 GiB) and to validate hardware counters.
//   synth [--layers 48] [--mb 32] [--tiny 12] [--steps 50] [--pdl 1] [--graph 1] [--manifest path]
// One step = per layer: one streaming read kernel over a distinct `mb` MB slice of a weight buffer (so the
// whole step reads layers*mb MB from DRAM, more than the 96 MB L2), then `tiny` 8-CTA kernels on a 9 KB
// vector (L2-resident). Steps are captured once into a CUDA graph (or launched eagerly with --graph 0).
// Prints STEP {"j":..,"wall_ms":..} per step (host wall: launch -> sync) and writes an engine-style
// manifest (one line per launch: seq, name, grid, bytes_read) when --manifest is given.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>
#include <thread>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void rd(const uint4 *__restrict__ w, size_t n16, float *out, int pdl) {
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldcs(w + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (pdl) asm volatile("griddepcontrol.launch_dependents;");
    if (acc == 0x12345678u) out[0] = 1.f;   // keeps the loads alive
}

// a desktop-like foreign GPU client: spins `ns` nanoseconds on a few CTAs
__global__ void spin(long long ns, int *sink) {
    long long t0 = clock64();
    // clock64 counts SM cycles; ~2.9 GHz under load -> ns * 2.9 cycles (approximate is fine)
    while (clock64() - t0 < ns * 29 / 10) { }
    if (threadIdx.x == 0 && ns < 0) sink[blockIdx.x] = 1;
}

__global__ void tiny(float *x, int n, int pdl) {
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = x[i] * 0.999f + 0.001f;
    if (pdl) asm volatile("griddepcontrol.launch_dependents;");
}

template <class... A> static void launch(void (*k)(A...), dim3 g, dim3 b, cudaStream_t s, bool pdl, A... a) {
    cudaLaunchConfig_t c = {};
    c.gridDim = g; c.blockDim = b; c.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&c, k, a...));
}

int main(int argc, char **argv) {
    int layers = 48, tinyn = 12, steps = 50, pdl = 1, graph = 1; size_t mb = 32; const char *man = nullptr;
    double period_ms = 0, busy_us = 0, seconds = 30; int ctas = 8;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--layers")) layers = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--mb")) mb = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "--tiny")) tinyn = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--pdl")) pdl = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--graph")) graph = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--manifest")) man = argv[i + 1];
        else if (!strcmp(argv[i], "--period-ms")) period_ms = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--busy-us")) busy_us = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--seconds")) seconds = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctas")) ctas = atoi(argv[i + 1]);
    }
    if (period_ms > 0) {   // foreign-client mode: every period, `busy_us` of GPU work, for `seconds`
        int *sink; CK(cudaMalloc(&sink, 4096));
        auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
        long n = 0;
        printf("FOREIGN period_ms=%.2f busy_us=%.1f ctas=%d duty=%.1f%%\n", period_ms, busy_us, ctas, 100 * busy_us / (period_ms * 1e3));
        fflush(stdout);
        while (std::chrono::steady_clock::now() < t_end) {
            auto t0 = std::chrono::steady_clock::now();
            spin<<<ctas, 128>>>((long long)(busy_us * 1e3), sink);
            CK(cudaDeviceSynchronize());
            n++;
            std::this_thread::sleep_until(t0 + std::chrono::duration<double, std::milli>(period_ms));
        }
        printf("FOREIGN done launches=%ld\n", n);
        return 0;
    }
    size_t slice = mb << 20, total = slice * layers;
    uint4 *w; float *x, *out;
    CK(cudaMalloc(&w, total)); CK(cudaMalloc(&x, 2304 * 4)); CK(cudaMalloc(&out, 4));
    CK(cudaMemset(w, 1, total)); CK(cudaMemset(x, 0, 2304 * 4));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    FILE *mf = man ? fopen(man, "w") : nullptr;
    if (mf) fprintf(mf, "seq\tname\tgrid\tbytes_read\ttensors\n");
    int seq = 0;
    auto step = [&](bool record) {
        for (int l = 0; l < layers; l++) {
            launch(rd, dim3(680), dim3(256), s, pdl != 0, (const uint4 *)((char *)w + l * slice), slice / 16, out, pdl);
            if (record && mf) fprintf(mf, "%d\trd\t680,1,1\t%zu\tw[%d]:%zu\n", seq, slice, l, slice);
            seq++;
            for (int t = 0; t < tinyn; t++) {
                launch(tiny, dim3(8), dim3(288), s, pdl != 0, x, 2304, pdl);
                if (record && mf) fprintf(mf, "%d\ttiny\t8,1,1\t%d\tx:%d\n", seq, 2304 * 4, 2304 * 4);
                seq++;
            }
        }
    };
    cudaGraphExec_t ge = nullptr;
    if (graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        step(true);
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
    }
    if (mf) fclose(mf);
    printf("READY layers=%d mb=%zu tiny=%d pdl=%d graph=%d bytes_per_step=%zu\n", layers, mb, tinyn, pdl, graph, total);
    std::vector<double> ws;
    for (int j = 0; j < steps + 3; j++) {
        auto t0 = std::chrono::steady_clock::now();
        if (graph) CK(cudaGraphLaunch(ge, s)); else step(false);
        CK(cudaStreamSynchronize(s));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (j >= 3) { ws.push_back(ms); printf("STEP {\"j\":%d,\"wall_ms\":%.4f}\n", j - 3, ms); }
    }
    std::sort(ws.begin(), ws.end());
    printf("SUMMARY median_ms=%.4f p10_ms=%.4f GBps_median=%.1f\n", ws[ws.size() / 2], ws[ws.size() / 10],
           total / (ws[ws.size() / 2] * 1e6));
    return 0;
}
