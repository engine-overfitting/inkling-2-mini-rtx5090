# gpuprof — what the GPU actually did during a tok/s number

Task `gpuprof` (opus-prof, 2026-11-30). Results and the verdict on the 8 gaps that motivated it:
[agent-doc/results/2026-11-30-gpuprof/README.md](../../../agent-doc/results/2026-11-30-gpuprof/README.md).

```bash
source $WS/serving-engine/scripts/env.sh
bash serving-engine/tools/gpuprof/build.sh            # -> $WS/.build/gpuprof/{libgpuprof.so,synth,pm_list}
GP="python3 serving-engine/tools/gpuprof/gpuprof.py"
gpu-run --who me --why "..." --quiet -- $GP run --out DIR [--manifest] [--overhead] -- <any CUDA command>
$GP analyze DIR                     # re-run the analysis (options: --peak-gbs --bin-us --idle-frac --counters --manifest-from)
$GP diff DIR_A DIR_B [--group N]    # per-node / per-gap attribution of B - A
gpu-run ... --mem N -- $GP counters --out DIR [--launch-skip K --launch-count N] -- <command>   # ncu, per graph node
$GP prefill DIR --print             # per-chunk component table
bash serving-engine/tools/gpuprof/fingerprint.sh ...  # numerics fingerprint per commit (see below)
```

Nothing is changed in the traced program: `gpuprof run` sets `CUDA_INJECTION64_PATH=libgpuprof.so`, so the CUDA driver
loads the tracer into every process that initializes CUDA (and only those: a wrapper shell is not traced). The first
CUDA process writes to `--out`, any further one to `--out/pid<N>/`. `LD_PRELOAD` with `GPUPROF_PRELOAD=1` also works. The engine-side manifest exists only on builds that contain `cuda::prof` and only when
`INKLING_PROF_MANIFEST` is set (`gpuprof run --manifest`).

## Overhead (measured, results/2026-11-30-gpuprof)

Engine 4k graph decode: +0.75 % (2,000 steps), +0.8-1.0 % with the manifest; chat_server +1.9 %. A program that
launches one big graph and waits pays ~0.5 us per graph node of launch latency (synthetic 624-node graph +29 %); eager
launches ~0.19 us each. `--pm-ns` adds a separate sampler process (no change in the traced process).

## Modes

### run / analyze (timeline)

Collected (one trace directory):

| file | what | source |
|---|---|---|
| `trace.tsv` | every kernel / memcpy / memset with start/end ns, grid, block, dynamic smem, graph id, **graph node id**, correlation id, bytes (copies) | CUPTI Activity `CONCURRENT_KERNEL` (no serialization: PDL overlap is preserved) |
| `host.tsv` | driver calls with enter/exit ns on the GPU records' clock and their correlation id: `cuGraphLaunch`, synchronizations, sync and async memcpy / memset, capture begin/end, instantiate, exec update, and every `cuLaunchKernel(Ex)` (`--no-launches` drops those) | CUPTI callbacks |
| `nvml.tsv` | `G` every 50 ms: GPU util, SM / memory clock, power, temperature, pstate, clock-event reasons, used MiB. `P`: per-process SM / memory util samples of every GPU client (Xorg, gnome-shell, browser, ...; ~6 per second per process). `M` once a second: device memory per process (graphics and compute) | NVML (no root needed) |
| `pm.tsv` | `--pm-ns N` only (N >= 2000): device-wide DRAM read / write bytes per N-ns sample from a separate sampler process `gpuprof_pm` (CUPTI PM sampling; same clock as trace.tsv; starts at the program's first CUDA-graph launch, `--pm-start S` for a delay in seconds instead). Device-wide: quiet holds only | `src/pm.cpp` |
| `provenance.json` | sha256, mtime and source checkout HEAD of every executable on the command line | `gpuprof run` |
| `manifest.tsv` | engine only, `--manifest`: one line per launch (first 4 captures + eager launches): kernel, grid, every pointer argument resolved to a tensor / arena region, `bytes_read` | `cuda::prof` in the runtime |
| `stdout.log`, `cmd.txt`, `meta.txt` | program output, command, record / dropped counts | |

Analysis (`analyze`, also run at the end of `run`):

- **Steps** = GPU records that completed before one host synchronization (`cuStreamSynchronize` & co). Segments with
  fewer than `--min-nodes` (50) records (sampling kernels, small copies) are folded into the next step, so the step's
  wall still contains them. Steps with the same kernel-name sequence form a **group** (`g0`, `g1`, ...; g0 = most
  frequent); e.g. rows=1 and rows=8 steps fall into different groups.
- **Node key** = `name#k` (k-th launch of that kernel in the step). Stable across runs of the same code path, so it is
  the join key for `diff` and for counters.
- **Critical path** (PDL resolved automatically): nodes in start order; `net` = how far a node advances the step's
  completion front `max(0, end - max(front, start))`; `gap` = time before the node with nothing running.
  `sum(net) + sum(gap) = span`. `overlap = dur - net` is the part hidden under earlier nodes; `overlaps` names the node
  it hid under (the PDL predecessor).

`gN/steps.tsv` — one line per step

| column | meaning |
|---|---|
| `wall_ms` | host sync exit of the previous step → host sync exit of this step (what a host timer around the step measures) |
| `span_ms` | first GPU start → last GPU end of the step |
| `host_lead_ms` | previous sync exit → first GPU start (host work before the GPU starts: append, capture, update, launch) |
| `sync_tail_ms` | last GPU end → sync exit (sync wake-up latency + host work queued behind) |
| `gaps_ms` | time inside the span with no kernel running |
| `sm_mhz`, `mem_mhz`, `power_w` | min clocks / max power of the NVML samples overlapping the step |
| `state` | `clean` or `disturbed` |
| `slow` | span > group p10 × (1 + `--slow-tol` 3 %) |
| `evidence` | `hostlate:Nus` (a gap inside the span whose next node was submitted by the host after the gap began: CPU-side), `gpustall:Nus` (a gap with the work already queued), `stretch:Nus(node+us)` (kernels > 20 us over their own p10 duration, > 100 us per step: time-slicing with another context), `smclk:` / `memclk:` (clock below the busy mode), `other:pidN:S%` (attribution only: another process had S % SM util in an NVML sample interval overlapping the step; ~1/6 s resolution, does not by itself mark the step) |
| `culprit` | slow steps only: the 3 largest excesses over the per-node medians, `(us, node|gap_before, key)` |

`gN/nodes.tsv` — one line per node, medians over clean steps

| column | meaning |
|---|---|
| `key`, `class`, `grid`, `block` | node identity; class from the kernel name (proj, moe_gemm, moe_other, router, global_attn, local_attn, small, unembed, io) |
| `dur_us`, `net_us`, `gap_before_us`, `overlap_us`, `overlaps` | see critical path |
| `bytes`, `bytes_src` | bytes read: `measured` (ncu `dram__bytes_read.sum`, from `--counters`), `manifest` (engine), `copy` (memcpy size) |
| `gbs_dur`, `gbs_net` | bytes / duration, bytes / net critical-path time |
| `tensors` | manifest: `argument=tensor+offset` |

`gN/busrate.tsv` (`t_us`, `gbs`, `measured_read_gbs`): derived = bytes of each node spread uniformly over its
[start, end], summed in `--bin-us` bins, on the median-span clean step; measured = PM-sampled DRAM reads in the same
bins (with `--pm-ns`), after the clock offset that best correlates the two (`summary.json: pm.offset_ns`, `corr`;
`pm.read_bytes_per_step` is the measured counterpart of the manifest's bytes per step). `gN/idle.tsv`: windows longer than `--min-idle-us` where the rate is below
`--idle-frac` × `--peak-gbs` (default 0.5 × 1,792 GB/s), with the nodes running in them. `summary.json` has all
group statistics (raw and clean-step median / p10 of wall and span, disturbed fraction, slow & disturbed count,
per-class raw / net ms, bytes and GB/s).

### diff

`gpuprof diff A B` joins the `g0` node tables of two traces by key and prints: wall / clean wall / span medians,
host lead, sync tail and gap totals of both; `Σ Δnet + Σ Δgap ≈ Δspan`; Δnet per class; the top nodes by |Δnet|,
with Δdur and Δgap and nodes present in only one trace. Writes `B/diff_vs_<A>.tsv`.

### counters

`gpuprof counters [--range N:M] -- CMD` runs CMD under host `ncu` (CUDA 13.0, works without root on this machine) with
`--graph-profiling node` (each graph kernel node replayed individually), `--cache-control all` (L2 flushed before
every node: bytes read are cold-cache bytes) and `--clock-control none`, and writes `counters.tsv` keyed like the
node table: DRAM read / write bytes, L2 hit rate, L2 read sectors, SM active %, warps active %, DRAM % of peak,
duration. `--range N:M` (engine builds with `cuda::prof`) profiles only graph steps N..N+M-1 via
`INKLING_PROF_RANGE` + `--profile-from-start off`; `--launch-skip/--launch-count` for other programs (slow: ncu
intercepts every skipped launch — 57k eager prefill launches took > 17 min). Pass the file to `analyze --counters`.
Metric names on GB202: `dram__bytes_op_read.sum` (ncu silently drops `dram__bytes_read.sum` here).

### prefill

`gpuprof prefill DIR` — every step (chunk) of a trace as one row: wall, span, gaps and net critical-path ms per
class, in order, i.e. the component breakdown as a function of depth.

### fingerprint

`inkling-rt fingerprint` hashes (FNV-1a 64) the output of every probe point of the forward (q, k, v, attention,
router, experts, ... for every visit) on fixed tokens through the configured fast path, then N decode steps.
`fingerprint.sh` stores one file per commit; two files that differ name the first operation whose bits changed.
