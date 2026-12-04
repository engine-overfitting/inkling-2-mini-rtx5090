// gpuprof tracer (task gpuprof, opus-prof). Loaded by the CUDA driver via CUDA_INJECTION64_PATH (or LD_PRELOAD with
// GPUPROF_PRELOAD=1) into any CUDA program; nothing changes unless
// GPUPROF_OUT is set. Grew out of neon-w1's 70-line CUPTI tracer (results/2026-11-27-decode-op-breakdown).
//
//   GPUPROF_OUT=dir        enable; writes dir/trace.tsv, dir/host.tsv, dir/nvml.tsv, dir/meta.txt
//   GPUPROF_NVML_MS=50     NVML sampling period in ms (0 = off): clocks, power, util, per-process SM util
//   GPUPROF_PM_INPROC=N    in-process PM sampling (crashes with the tracer active on CUDA 13.0; use gpuprof run
//                          --pm-ns, which runs the separate sampler process gpuprof_pm)
//   GPUPROF_LAUNCHES=0     do not record every cuLaunchKernel/cuLaunchKernelEx host call (recorded by default)
//
// trace.tsv  one line per GPU activity (CUPTI Activity API, CONCURRENT_KERNEL: no serialization, PDL kept):
//   kind K|M|S, stream, start_ns, end_ns, grid, block, dyn_smem, graph_id, graph_node_id, corr_id, bytes, name
// host.tsv   driver-API calls that delimit steps (sync, graph launch, capture, memcpy) with enter/exit ns
//            on the same clock as trace.tsv (cuptiGetTimestamp), and the correlation id of the call.
// nvml.tsv   G lines: cupti_ns unix_us gpu_util mem_util sm_mhz mem_mhz power_mw temp_c pstate clock_event_reasons used_mib
//            P lines: cupti_ns pid sample_unix_us sm_util mem_util (per-process samples from NVML; own pid included)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <cupti.h>

static FILE *g_trace, *g_host, *g_nvml;
static pthread_mutex_t g_host_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_count, g_dropped;
static char g_dir[1024];
static volatile int g_stop;
static pthread_t g_nvml_thr;
static int g_nvml_on;
static CUpti_SubscriberHandle g_sub;
static int g_launches;
static int g_pm;   // GPUPROF_PM_NS set: PM sampler (pm.cpp) started at the first launch, stopped before context teardown
void gp_pm_init(const char *dir, uint64_t interval_ns);
void gp_pm_go(void);
void gp_pm_finish(void);

static void CUPTIAPI buf_req(uint8_t **buffer, size_t *size, size_t *max) {
    size_t sz = 16u << 20;
    if (posix_memalign((void **)buffer, 8, sz)) { *buffer = NULL; *size = 0; return; }
    *size = sz; *max = 0;
}

static void CUPTIAPI buf_done(CUcontext ctx, uint32_t sid, uint8_t *buffer, size_t size, size_t valid) {
    (void)ctx; (void)sid; (void)size;
    CUpti_Activity *r = NULL;
    while (g_trace && cuptiActivityGetNextRecord(buffer, valid, &r) == CUPTI_SUCCESS) {
        if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || r->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
            CUpti_ActivityKernel10 *k = (CUpti_ActivityKernel10 *)r;
            fprintf(g_trace, "K\t%u\t%llu\t%llu\t%d,%d,%d\t%d\t%d\t%u\t%llu\t%u\t0\t%s\n", k->streamId,
                    (unsigned long long)k->start, (unsigned long long)k->end, k->gridX, k->gridY, k->gridZ,
                    k->blockX * k->blockY * k->blockZ, k->dynamicSharedMemory, k->graphId,
                    (unsigned long long)k->graphNodeId, k->correlationId, k->name ? k->name : "?");
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            CUpti_ActivityMemcpy6 *m = (CUpti_ActivityMemcpy6 *)r;
            fprintf(g_trace, "M\t%u\t%llu\t%llu\t-\t0\t0\t%u\t%llu\t%u\t%llu\tmemcpy_%u\n", m->streamId,
                    (unsigned long long)m->start, (unsigned long long)m->end, m->graphId,
                    (unsigned long long)m->graphNodeId, m->correlationId, (unsigned long long)m->bytes, m->copyKind);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            CUpti_ActivityMemset4 *m = (CUpti_ActivityMemset4 *)r;
            fprintf(g_trace, "S\t%u\t%llu\t%llu\t-\t0\t0\t%u\t%llu\t%u\t%llu\tmemset\n", m->streamId,
                    (unsigned long long)m->start, (unsigned long long)m->end, m->graphId,
                    (unsigned long long)m->graphNodeId, m->correlationId, (unsigned long long)m->bytes);
        } else continue;
        g_count++;
    }
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(ctx, sid, &dropped) == CUPTI_SUCCESS) g_dropped += dropped;
    free(buffer);
}

// Driver API callbacks: only the calls that delimit steps. Enter timestamps kept per thread.
static __thread uint64_t t_enter;
static void CUPTIAPI on_api(void *ud, CUpti_CallbackDomain dom, CUpti_CallbackId cbid, const void *data) {
    (void)ud;
    if (dom == CUPTI_CB_DOMAIN_RESOURCE) {
        if (g_pm && cbid == CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING) gp_pm_finish();
        return;
    }
    if (dom != CUPTI_CB_DOMAIN_DRIVER_API) return;
    if (g_pm && (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch || cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
                 cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx)) gp_pm_go();
    const CUpti_CallbackData *cb = (const CUpti_CallbackData *)data;
    uint64_t t; cuptiGetTimestamp(&t);
    if (cb->callbackSite == CUPTI_API_ENTER) { t_enter = t; return; }
    // the first graph launch is announced with a file, so a separate PM sampler (gpuprof_pm) can skip load / prefill
    static int graph_seen;
    if (!graph_seen && cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch) {
        graph_seen = 1;
        char p[1100]; snprintf(p, sizeof p, "%s/.first_graph", g_dir);
        FILE *f = fopen(p, "w"); if (f) fclose(f);
    }
    if (!g_host) return;
    pthread_mutex_lock(&g_host_mu);
    fprintf(g_host, "%s\t%llu\t%llu\t%u\t%ld\n", cb->functionName, (unsigned long long)t_enter, (unsigned long long)t,
            cb->correlationId, (long)gettid());
    pthread_mutex_unlock(&g_host_mu);
}

// ---- NVML sampler (dlopen: no link-time dependency) ----
typedef void *nvmlDevice_t;
typedef struct { unsigned int gpu, memory; } nvmlUtilization_t;
typedef struct { unsigned long long total, free, used; } nvmlMemory_t;
typedef struct { unsigned int pid; unsigned long long timeStamp; unsigned int smUtil, memUtil, encUtil, decUtil; } nvmlProcUtil_t;
static int (*p_init)(void);
static int (*p_handle)(unsigned int, nvmlDevice_t *);
static int (*p_util)(nvmlDevice_t, nvmlUtilization_t *);
static int (*p_clock)(nvmlDevice_t, int, unsigned int *);
static int (*p_power)(nvmlDevice_t, unsigned int *);
static int (*p_temp)(nvmlDevice_t, int, unsigned int *);
static int (*p_pstate)(nvmlDevice_t, int *);
static int (*p_reasons)(nvmlDevice_t, unsigned long long *);
static int (*p_mem)(nvmlDevice_t, nvmlMemory_t *);
static int (*p_procutil)(nvmlDevice_t, nvmlProcUtil_t *, unsigned int *, unsigned long long);
typedef struct { unsigned int pid; unsigned long long usedGpuMemory; unsigned int gi, ci; } nvmlProcInfo_t;
static int (*p_gprocs)(nvmlDevice_t, unsigned int *, nvmlProcInfo_t *);
static int (*p_cprocs)(nvmlDevice_t, unsigned int *, nvmlProcInfo_t *);

static void *nvml_thread(void *arg) {
    long ms = (long)arg;
    nvmlDevice_t dev;
    if (p_init() || p_handle(0, &dev)) { fprintf(stderr, "gpuprof: NVML init failed\n"); return NULL; }
    unsigned long long last_proc = 0;
    nvmlProcUtil_t ps[512];   // the driver keeps ~72 samples; a smaller buffer fails with INSUFFICIENT_SIZE
    while (!g_stop) {
        uint64_t tc; cuptiGetTimestamp(&tc);
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
        unsigned long long unix_us = (unsigned long long)ts.tv_sec * 1000000ull + ts.tv_nsec / 1000;
        nvmlUtilization_t u = {0, 0}; unsigned int sm = 0, mem = 0, pw = 0, tp = 0; int pst = -1;
        unsigned long long rs = 0; nvmlMemory_t mi = {0, 0, 0};
        p_util(dev, &u); p_clock(dev, 1, &sm); p_clock(dev, 2, &mem); p_power(dev, &pw); p_temp(dev, 0, &tp);
        p_pstate(dev, &pst); if (p_reasons) p_reasons(dev, &rs); p_mem(dev, &mi);
        fprintf(g_nvml, "G\t%llu\t%llu\t%u\t%u\t%u\t%u\t%u\t%u\t%d\t0x%llx\t%llu\n", (unsigned long long)tc, unix_us,
                u.gpu, u.memory, sm, mem, pw, tp, pst, rs, mi.used >> 20);
        if (p_procutil) {
            unsigned int n = 512;
            if (p_procutil(dev, ps, &n, last_proc) == 0) {
                for (unsigned int i = 0; i < n; i++) {
                    fprintf(g_nvml, "P\t%llu\t%u\t%llu\t%u\t%u\n", (unsigned long long)tc, ps[i].pid, ps[i].timeStamp,
                            ps[i].smUtil, ps[i].memUtil);
                    if (ps[i].timeStamp > last_proc) last_proc = ps[i].timeStamp;
                }
            }
        }
        // per-process device memory every ~1 s: M cupti_ns pid kind(G/C) used_mib
        static unsigned tick;
        if (tick++ % (1000 / (ms > 0 ? ms : 1) + 1) == 0) {
            nvmlProcInfo_t pi[64];
            for (int k = 0; k < 2; k++) {
                int (*fn)(nvmlDevice_t, unsigned int *, nvmlProcInfo_t *) = k ? p_cprocs : p_gprocs;
                unsigned int n = 64;
                if (fn && fn(dev, &n, pi) == 0)
                    for (unsigned int i = 0; i < n; i++)
                        fprintf(g_nvml, "M\t%llu\t%u\t%c\t%llu\n", (unsigned long long)tc, pi[i].pid, k ? 'C' : 'G',
                                pi[i].usedGpuMemory == ~0ull ? 0ull : pi[i].usedGpuMemory >> 20);
            }
        }
        fflush(g_nvml);
        usleep(ms * 1000);
    }
    return NULL;
}

static int nvml_load(void) {
    void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) return 0;
    p_init = dlsym(h, "nvmlInit_v2"); p_handle = dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
    p_util = dlsym(h, "nvmlDeviceGetUtilizationRates"); p_clock = dlsym(h, "nvmlDeviceGetClockInfo");
    p_power = dlsym(h, "nvmlDeviceGetPowerUsage"); p_temp = dlsym(h, "nvmlDeviceGetTemperature");
    p_pstate = dlsym(h, "nvmlDeviceGetPerformanceState");
    p_reasons = dlsym(h, "nvmlDeviceGetCurrentClocksEventReasons");
    if (!p_reasons) p_reasons = dlsym(h, "nvmlDeviceGetCurrentClocksThrottleReasons");
    p_mem = dlsym(h, "nvmlDeviceGetMemoryInfo"); p_procutil = dlsym(h, "nvmlDeviceGetProcessUtilization");
    p_gprocs = dlsym(h, "nvmlDeviceGetGraphicsRunningProcesses_v3"); p_cprocs = dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3");
    return p_init && p_handle && p_util && p_clock && p_power && p_temp && p_pstate && p_mem;
}

static FILE *open_out(const char *name, const char *header) {
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", g_dir, name);
    FILE *f = fopen(p, "w");
    if (!f) { perror(p); return NULL; }
    setvbuf(f, NULL, _IOFBF, 4 << 20);
    if (header) fputs(header, f);
    return f;
}

static void gp_finish(void) {
    if (!g_trace) return;
    if (g_pm) gp_pm_finish();
    g_stop = 1;
    if (g_nvml_on) pthread_join(g_nvml_thr, NULL);
    cuptiActivityFlushAll(1);
    if (g_sub) cuptiUnsubscribe(g_sub);
    FILE *t = g_trace; g_trace = NULL; fclose(t);
    pthread_mutex_lock(&g_host_mu);
    if (g_host) { fclose(g_host); g_host = NULL; }
    pthread_mutex_unlock(&g_host_mu);
    if (g_nvml) { fclose(g_nvml); g_nvml = NULL; }
    FILE *m = open_out("meta.txt", NULL);
    if (m) { fprintf(m, "records\t%llu\ndropped\t%llu\npid\t%d\n", (unsigned long long)g_count,
                     (unsigned long long)g_dropped, getpid()); fclose(m); }
    fprintf(stderr, "gpuprof: %llu GPU records (%llu dropped) -> %s\n", (unsigned long long)g_count,
            (unsigned long long)g_dropped, g_dir);
}

static void gp_init(void) {
    static int done;
    if (done++) return;
    const char *d = getenv("GPUPROF_OUT");
    if (!d || !d[0]) return;
    // the first CUDA process of a run owns GPUPROF_OUT; any further one (a child, a second program) writes to
    // GPUPROF_OUT/pid<N>/ so that no file is shared between processes
    char own[1100];
    snprintf(own, sizeof own, "%s/.owner", d);
    int fd = open(own, O_CREAT | O_EXCL | O_WRONLY, 0644);
    if (fd >= 0) { dprintf(fd, "%d\n", getpid()); close(fd); snprintf(g_dir, sizeof g_dir, "%s", d); }
    else { snprintf(g_dir, sizeof g_dir, "%s/pid%d", d, getpid()); mkdir(g_dir, 0755); }
    g_trace = open_out("trace.tsv", "kind\tstream\tstart_ns\tend_ns\tgrid\tblock\tdyn_smem\tgraph_id\tnode_id\tcorr\tbytes\tname\n");
    g_host = open_out("host.tsv", "api\tenter_ns\texit_ns\tcorr\ttid\n");
    if (!g_trace || !g_host) return;
    // the default 3 MiB device buffer pool drops records in 750-node graphs at high step rates
    size_t dev_buf = 32u << 20, pool = 16;
    cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &(size_t){sizeof dev_buf}, &dev_buf);
    cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT, &(size_t){sizeof pool}, &pool);
    cuptiActivityRegisterCallbacks(buf_req, buf_done);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    // kernel launch calls are recorded by default: they tell a host-late gap from a GPU-side stall in eager code
    g_launches = !getenv("GPUPROF_LAUNCHES") || atoi(getenv("GPUPROF_LAUNCHES"));
    if (cuptiSubscribe(&g_sub, (CUpti_CallbackFunc)on_api, NULL) == CUPTI_SUCCESS) {
        static const CUpti_CallbackId ids[] = {
            CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
            CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize, CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2,
            CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2, CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture,
            CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags, CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2, CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async,
            CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2,
        };
        for (size_t i = 0; i < sizeof ids / sizeof ids[0]; i++)
            cuptiEnableCallback(1, g_sub, CUPTI_CB_DOMAIN_DRIVER_API, ids[i]);
        if (g_launches) {
            cuptiEnableCallback(1, g_sub, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
            cuptiEnableCallback(1, g_sub, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx);
        }
        // in-process PM sampling crashes next to the activity tracer (see pm.cpp); kept behind GPUPROF_PM_INPROC
        const char *pm = getenv("GPUPROF_PM_INPROC");
        if (pm && atol(pm) > 0) {
            g_pm = 1;
            cuptiEnableCallback(1, g_sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING);
            if (!g_launches) {
                cuptiEnableCallback(1, g_sub, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
                cuptiEnableCallback(1, g_sub, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx);
            }
            gp_pm_init(g_dir, (uint64_t)atol(pm));
        }
    } else g_sub = NULL;
    long ms = getenv("GPUPROF_NVML_MS") ? atol(getenv("GPUPROF_NVML_MS")) : 50;
    if (ms > 0 && nvml_load()) {
        g_nvml = open_out("nvml.tsv", "# G cupti_ns unix_us gpu_util mem_util sm_mhz mem_mhz power_mw temp_c pstate reasons used_mib | P cupti_ns pid sample_unix_us sm_util mem_util | M cupti_ns pid G|C used_mib\n");
        if (g_nvml && pthread_create(&g_nvml_thr, NULL, nvml_thread, (void *)ms) == 0) g_nvml_on = 1;
    }
    atexit(gp_finish);
}

// Loaded by the CUDA driver itself when CUDA_INJECTION64_PATH points to this library: only processes that
// initialize CUDA are traced (LD_PRELOAD would also load it into wrapper shells). GPUPROF_PRELOAD=1 keeps the
// LD_PRELOAD constructor path for programs started without the injection variable.
int InitializeInjection(void) { gp_init(); return 1; }
__attribute__((constructor)) static void gp_ctor(void) {
    if (getenv("GPUPROF_PRELOAD") && atoi(getenv("GPUPROF_PRELOAD"))) gp_init();
}
