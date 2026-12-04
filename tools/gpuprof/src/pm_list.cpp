// gpuprof: which hardware metrics CUPTI PM sampling and range profiling accept on this GPU/driver, without root.
//   pm_list [filter-regex]   prints "TYPE profiler metric" lines and "ADD profiler metric OK|ERR" per candidate.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <vector>
#include <cuda.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>
#include <cupti_range_profiler.h>

static const char *err(CUptiResult r) { const char *s = nullptr; cuptiGetResultString(r, &s); return s ? s : "?"; }

static void probe(const char *label, CUpti_ProfilerType type, const char *chip, uint8_t *avail, const std::regex &re) {
    CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    hi.profilerType = type; hi.pChipName = chip; hi.pCounterAvailabilityImage = avail;
    CUptiResult r = cuptiProfilerHostInitialize(&hi);
    if (r != CUPTI_SUCCESS) { printf("%s host init: %s\n", label, err(r)); return; }
    std::vector<std::string> cands;
    for (int t = 0; t < CUPTI_METRIC_TYPE__COUNT; t++) {
        CUpti_Profiler_Host_GetBaseMetrics_Params bm = {CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
        bm.pHostObject = hi.pHostObject; bm.metricType = (CUpti_MetricType)t;
        if ((r = cuptiProfilerHostGetBaseMetrics(&bm)) != CUPTI_SUCCESS) { printf("%s base metrics type %d: %s\n", label, t, err(r)); continue; }
        int shown = 0;
        for (size_t i = 0; i < bm.numMetrics; i++) {
            if (!std::regex_search(bm.ppMetricNames[i], re)) continue;
            printf("BASE %s type%d %s\n", label, t, bm.ppMetricNames[i]); shown++;
            if (t == 0) cands.push_back(std::string(bm.ppMetricNames[i]) + ".sum");
        }
        printf("%s type%d: %zu base metrics, %d match\n", label, t, bm.numMetrics, shown);
    }
    const char *extra[] = {"dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct",
                           "sm__cycles_active.avg", "gpu__time_duration.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                           "lts__t_sectors_srcunit_tex_op_read.sum", "pcie__read_bytes.sum"};
    for (auto e : extra) cands.push_back(e);
    for (auto &c : cands) {
        CUpti_Profiler_Host_Initialize_Params h2 = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
        h2.profilerType = type; h2.pChipName = chip; h2.pCounterAvailabilityImage = avail;
        if (cuptiProfilerHostInitialize(&h2) != CUPTI_SUCCESS) continue;
        const char *m = c.c_str();
        CUpti_Profiler_Host_ConfigAddMetrics_Params am = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
        am.pHostObject = h2.pHostObject; am.ppMetricNames = &m; am.numMetrics = 1;
        r = cuptiProfilerHostConfigAddMetrics(&am);
        printf("ADD %s %s %s\n", label, m, r == CUPTI_SUCCESS ? "OK" : err(r));
        CUpti_Profiler_Host_Deinitialize_Params dh = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
        dh.pHostObject = h2.pHostObject; cuptiProfilerHostDeinitialize(&dh);
    }
}

int main(int argc, char **argv) {
    std::regex re(argc > 1 ? argv[1] : "^(dram__|lts__t_sector|sm__cycles_active|gpu__time|fbpa__)");
    cuInit(0);
    CUdevice d; CUcontext c; cuDeviceGet(&d, 0); cuDevicePrimaryCtxRetain(&c, d); cuCtxSetCurrent(c);
    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    CUptiResult r = cuptiProfilerInitialize(&pi);
    printf("profiler init: %s\n", err(r));
    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    cn.deviceIndex = 0; r = cuptiDeviceGetChipName(&cn);
    printf("chip: %s (%s)\n", r == CUPTI_SUCCESS ? cn.pChipName : "?", err(r));
    // PM sampling availability
    CUpti_PmSampling_Enable_Params en = {CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
    en.deviceIndex = 0; r = cuptiPmSamplingEnable(&en);
    printf("pm sampling enable: %s\n", err(r));
    if (r == CUPTI_SUCCESS) {
        CUpti_PmSampling_GetCounterAvailability_Params ca = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.deviceIndex = 0; cuptiPmSamplingGetCounterAvailability(&ca);
        std::vector<uint8_t> av(ca.counterAvailabilityImageSize);
        ca.pCounterAvailabilityImage = av.data();
        r = cuptiPmSamplingGetCounterAvailability(&ca);
        printf("pm counter availability: %s (%zu B)\n", err(r), av.size());
        probe("PM", CUPTI_PROFILER_TYPE_PM_SAMPLING, cn.pChipName, av.data(), re);
        CUpti_PmSampling_Disable_Params dis = {CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
        dis.pPmSamplingObject = en.pPmSamplingObject; cuptiPmSamplingDisable(&dis);
    }
    // range profiler availability
    CUpti_Profiler_GetCounterAvailability_Params ga = {CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
    ga.ctx = c; r = cuptiProfilerGetCounterAvailability(&ga);
    printf("range profiler counter availability size: %s\n", err(r));
    if (r == CUPTI_SUCCESS) {
        std::vector<uint8_t> av(ga.counterAvailabilityImageSize);
        ga.pCounterAvailabilityImage = av.data();
        r = cuptiProfilerGetCounterAvailability(&ga);
        printf("range profiler counter availability: %s\n", err(r));
        if (r == CUPTI_SUCCESS) probe("RANGE", CUPTI_PROFILER_TYPE_RANGE_PROFILER, cn.pChipName, av.data(), re);
    }
    return 0;
}
