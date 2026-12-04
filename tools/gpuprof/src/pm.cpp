// gpuprof PM sampler (task gpuprof): device-wide DRAM read/write bytes every GPUPROF_PM_NS nanoseconds through the
// CUPTI PM-sampling API, written to OUT/pm.tsv as "start_ns end_ns read_bytes write_bytes" (GPU timestamps).
// The measured counterpart of the manifest-derived bus-rate timeline. Device-wide: valid only when nothing else
// runs on the GPU (gpu-run --quiet). Same idea as opus-bus's experiments/dram_timeline/cupti_pm.cpp; started from the
// tracer's first kernel / graph launch (a context exists then) and stopped at process exit.
// C++ because cupti_profiler_host.h is C++.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <thread>
#include <chrono>
#include <vector>
#include <cuda.h>
#include <cupti.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>

static std::atomic<int> g_go{0}, g_stop{0}, g_running{0}, g_in_cupti{0};
static std::thread g_thr;
static char g_out[1100];
static uint64_t g_interval = 0;
static const char *g_metrics[] = {"dram__bytes_op_read.sum", "dram__bytes_op_write.sum"};
static const size_t g_nm = 2;

#define CK(x) do { CUptiResult _r = (x); if (_r != CUPTI_SUCCESS) { const char *s_ = nullptr; cuptiGetResultString(_r, &s_); \
    fprintf(stderr, "gpuprof pm: %s failed: %s\n", #x, s_ ? s_ : "?"); g_running = 0; return; } } while (0)

static size_t dump(FILE *out, CUpti_PmSampling_Object *obj, CUpti_Profiler_Host_Object *host, uint8_t *img, size_t sz) {
    CUpti_PmSampling_GetCounterDataInfo_Params ci = {CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
    ci.pCounterDataImage = img; ci.counterDataImageSize = sz;
    if (cuptiPmSamplingGetCounterDataInfo(&ci) != CUPTI_SUCCESS) return 0;
    double v[2];
    for (size_t i = 0; i < ci.numCompletedSamples; i++) {
        CUpti_PmSampling_CounterData_GetSampleInfo_Params si = {CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
        si.pPmSamplingObject = obj;   // required (INVALID_PARAMETER for every sample without it)
        si.pCounterDataImage = img; si.counterDataImageSize = sz; si.sampleIndex = i;
        CUptiResult r1 = cuptiPmSamplingCounterDataGetSampleInfo(&si);
        static int warned1, warned2;
        if (r1 != CUPTI_SUCCESS) {
            if (!warned1++) { const char *e = nullptr; cuptiGetResultString(r1, &e); fprintf(stderr, "gpuprof pm: GetSampleInfo: %s\n", e ? e : "?"); }
            continue;
        }
        CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
        ev.pHostObject = host; ev.pCounterDataImage = img; ev.counterDataImageSize = sz; ev.rangeIndex = i;
        ev.ppMetricNames = g_metrics; ev.numMetrics = g_nm; ev.pMetricValues = v;
        CUptiResult r2 = cuptiProfilerHostEvaluateToGpuValues(&ev);
        if (r2 != CUPTI_SUCCESS) {
            if (!warned2++) { const char *e = nullptr; cuptiGetResultString(r2, &e); fprintf(stderr, "gpuprof pm: EvaluateToGpuValues: %s\n", e ? e : "?"); }
            continue;
        }
        fprintf(out, "%llu\t%llu\t%.0f\t%.0f\n", (unsigned long long)si.startTimestamp, (unsigned long long)si.endTimestamp, v[0], v[1]);
    }
    return ci.numCompletedSamples;
}

static void pm_main() {
    while (!g_go && !g_stop) std::this_thread::sleep_for(std::chrono::microseconds(500));
    if (g_stop) { g_running = 0; return; }
    const bool dbg = getenv("GPUPROF_PM_DEBUG") != nullptr;
#define STAGE(x) do { if (dbg) { fprintf(stderr, "gpuprof pm: %s\n", x); fflush(stderr); } } while (0)
    // the profiler calls below expect a current context on this thread (pm_list does the same)
    // GPUPROF_PM_CTX=0 skips it: a context costs a few hundred MiB, which a ~950k engine (480 MiB free) does not have
    const char *cx = getenv("GPUPROF_PM_CTX");
    if (!cx || atoi(cx)) {
        CUdevice dev; CUcontext ctx;
        if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || cuCtxSetCurrent(ctx) != CUDA_SUCCESS)
            fprintf(stderr, "gpuprof pm: no CUDA context (continuing without one)\n");
    }
    STAGE("context");
    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    CK(cuptiProfilerInitialize(&pi));
    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    cn.deviceIndex = 0;
    CK(cuptiDeviceGetChipName(&cn));
    CUpti_PmSampling_Enable_Params en = {CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
    en.deviceIndex = 0;
    STAGE("chip");
    CK(cuptiPmSamplingEnable(&en));
    STAGE("enabled");
    CUpti_PmSampling_Object *obj = en.pPmSamplingObject;
    CUpti_PmSampling_GetCounterAvailability_Params ca = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
    ca.deviceIndex = 0;
    CK(cuptiPmSamplingGetCounterAvailability(&ca));
    std::vector<uint8_t> avail(ca.counterAvailabilityImageSize);
    ca.pCounterAvailabilityImage = avail.data();
    CK(cuptiPmSamplingGetCounterAvailability(&ca));
    CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    hi.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING; hi.pChipName = cn.pChipName; hi.pCounterAvailabilityImage = avail.data();
    CK(cuptiProfilerHostInitialize(&hi));
    STAGE("host");
    CUpti_Profiler_Host_Object *host = hi.pHostObject;
    CUpti_Profiler_Host_ConfigAddMetrics_Params am = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
    am.pHostObject = host; am.ppMetricNames = g_metrics; am.numMetrics = g_nm;
    CK(cuptiProfilerHostConfigAddMetrics(&am));
    CUpti_Profiler_Host_GetConfigImageSize_Params cs = {CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
    cs.pHostObject = host;
    CK(cuptiProfilerHostGetConfigImageSize(&cs));
    std::vector<uint8_t> cfg(cs.configImageSize);
    CUpti_Profiler_Host_GetConfigImage_Params gc = {CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
    gc.pHostObject = host; gc.configImageSize = cs.configImageSize; gc.pConfigImage = cfg.data();
    CK(cuptiProfilerHostGetConfigImage(&gc));
    CUpti_PmSampling_SetConfig_Params sc = {CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
    sc.pPmSamplingObject = obj; sc.configSize = cs.configImageSize; sc.pConfig = cfg.data();
    const char *hb = getenv("GPUPROF_PM_HWBUF_MIB");
    sc.hardwareBufferSize = (size_t)(hb ? atol(hb) : 64) << 20;
    sc.samplingInterval = g_interval;
    sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    sc.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
    CK(cuptiPmSamplingSetConfig(&sc));
    STAGE("config");
    const uint32_t max_samples = 50000;
    CUpti_PmSampling_GetCounterDataSize_Params ds = {CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
    ds.pPmSamplingObject = obj; ds.pMetricNames = g_metrics; ds.numMetrics = g_nm; ds.maxSamples = max_samples;
    CK(cuptiPmSamplingGetCounterDataSize(&ds));
    std::vector<uint8_t> img(ds.counterDataSize);
    CUpti_PmSampling_CounterDataImage_Initialize_Params ii = {CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
    ii.pPmSamplingObject = obj; ii.counterDataSize = ds.counterDataSize; ii.pCounterData = img.data();
    CK(cuptiPmSamplingCounterDataImageInitialize(&ii));
    FILE *out = fopen(g_out, "w");
    if (!out) { perror(g_out); g_running = 0; return; }
    setvbuf(out, nullptr, _IOFBF, 4 << 20);
    fprintf(out, "# chip=%s interval_ns=%llu metrics=dram__bytes_op_read.sum,dram__bytes_op_write.sum (GPU timestamps)\n",
            cn.pChipName, (unsigned long long)g_interval);
    CUpti_PmSampling_Start_Params st = {CUpti_PmSampling_Start_Params_STRUCT_SIZE};
    st.pPmSamplingObject = obj;
    CK(cuptiPmSamplingStart(&st));
    STAGE("started");
    uint64_t t_cupti = 0; cuptiGetTimestamp(&t_cupti);
    fprintf(out, "# cupti_ns_at_start=%llu\n", (unsigned long long)t_cupti);
    // Samples are decoded and written every 5 ms, so nothing has to happen at teardown: when the context is about to
    // be destroyed (or the process exits) the loop only stops issuing CUPTI calls. Stop / Disable are not called then,
    // because the PM object does not outlive the context (calling them from teardown crashed the process).
    size_t total = 0; int overflow = 0;
    while (!g_stop) {
        g_in_cupti = 1;
        if (g_stop) { g_in_cupti = 0; break; }
        CUpti_PmSampling_DecodeData_Params dd = {CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
        dd.pPmSamplingObject = obj; dd.pCounterDataImage = img.data(); dd.counterDataImageSize = ds.counterDataSize;
        if (cuptiPmSamplingDecodeData(&dd) != CUPTI_SUCCESS) { g_in_cupti = 0; break; }
        overflow |= dd.overflow;
        total += dump(out, obj, host, img.data(), ds.counterDataSize);
        cuptiPmSamplingCounterDataImageInitialize(&ii);
        g_in_cupti = 0;
        fflush(out);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    fprintf(out, "# samples=%zu overflow=%d\n", total, overflow);
    fclose(out);
    fprintf(stderr, "gpuprof pm: %zu samples (overflow %d) -> %s\n", total, overflow, g_out);
    g_running = 0;
}

extern "C" void gp_pm_init(const char *dir, uint64_t interval_ns) {
    snprintf(g_out, sizeof g_out, "%s/pm.tsv", dir);
    g_interval = interval_ns;
    g_running = 1;
    g_thr = std::thread(pm_main);
}
extern "C" void gp_pm_go(void) { g_go = 1; }
extern "C" void gp_pm_finish(void) {
    // called from the context-destroy-starting callback and from exit: stop the loop and wait (<= 200 ms) until it
    // is outside CUPTI, then let teardown proceed; the thread finishes its file on its own
    g_stop = 1;
    for (int i = 0; i < 2000 && g_in_cupti; i++) std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (g_thr.joinable()) g_thr.detach();
}

#ifdef PM_MAIN
// Standalone sampler process (gpuprof run --pm-ns): PM sampling is device-wide, so it can run beside the traced
// program. Inside the traced process it crashed (SIGSEGV after cuptiPmSamplingEnable) whenever the CUPTI activity /
// callback tracer was active in the same process (CUDA 13.0, driver 580.178.04).
//   gpuprof_pm OUTDIR INTERVAL_NS [DELAY_S]   runs until SIGTERM / SIGINT, writes OUTDIR/pm.tsv (>= 2000 ns: at 1000 ns
//   the sampler stopped delivering after 0.2 s)
#include <csignal>
static void on_sig(int) { g_stop = 1; }
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gpuprof_pm OUTDIR INTERVAL_NS\n"); return 2; }
    if (cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "gpuprof_pm: cuInit failed\n"); return 1; }
    signal(SIGTERM, on_sig); signal(SIGINT, on_sig);
    // take the context now, before the traced program allocates its memory (a ~950k engine leaves < 500 MiB free)
    { CUdevice d; CUcontext c; if (cuDeviceGet(&d, 0) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&c, d) == CUDA_SUCCESS) cuCtxSetCurrent(c); }
    // optional third argument: seconds to wait before sampling (skip model load / prefill; keeps pm.tsv small)
    // "graph": wait until the traced process announces its first CUDA-graph launch (OUTDIR/.first_graph)
    double delay = argc > 3 ? atof(argv[3]) : 0;
    if (argc > 3 && !strcmp(argv[3], "graph")) {
        char p[1200]; snprintf(p, sizeof p, "%s/.first_graph", argv[1]);
        while (!g_stop) { FILE *f = fopen(p, "r"); if (f) { fclose(f); break; } std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    }
    for (double t = 0; t < delay && !g_stop; t += 0.02) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (g_stop) return 0;
    gp_pm_init(argv[1], strtoull(argv[2], nullptr, 10));
    gp_pm_go();
    while (!g_stop && g_running) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    g_stop = 1;
    if (g_thr.joinable()) g_thr.join();
    return 0;
}
#endif
