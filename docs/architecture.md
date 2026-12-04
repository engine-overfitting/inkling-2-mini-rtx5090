# Engine architecture

> Design document carried over from development. It cites task names and `agent-doc/...` paths of the private
> development log, and paths under `serving-engine/` that are now at the repository root. Numbers in it are from the date
> they were written; current numbers are in the README and in OPTIMIZATIONS.md.

Status: **proposed** by fable-main, 2026-11-23. Direction for the whole engine; each numbered lever names the
measurement that must confirm it before it is built. Session semantics are in `session.md`; this document is the
layer below it (memory, execution, process) and the plan for getting to 1M tokens.

Design rule (user, 2026-11-23): **everything is redesigned top to bottom from the problem** — interface, on-disk
formats, memory, execution, kernels, process. Existing engines and habits are not a constraint; where this
document still looks conventional, challenge it.

Every number is tagged **[m]** measured on this 5090 (`agent-doc/results/2026-11-23-vllm-5090/`),
**[d]** derived from config / weight headers / arithmetic, or **[c]** claimed (read from another engine's source).

## 0. Where the engine stands (measured, 2026-11-23)

`serving-engine/runtime` runs the full text model with resident session state. Numbers from
`agent-doc/results/2026-11-23-engine-fast/` (engine) and `2026-11-23-vllm-5090/`, `2026-11-23-decode-time-budget/` (vLLM).

| | Engine (fast, fp8 KV) | vLLM (fp8 KV) |
|---|---:|---:|
| Decode, single sequence, no speculation: 4k / 32k / 262k | **134 / – / 100 tok/s** (7.48 ms at 4k, 10.04 ms at 262k, measured 2026-11-24, `agent-doc/decisions/D-2026-11-24-drop-batch-invariance.md`; 32k not re-measured, 122 with the earlier kernels, which gave 125 / 122 / 95; 688k last measured at 57, before the current kernels) | 173 / 167 / 120 (max context 338k: about 116) |
| Verify step of 8 rows at 4k | 18.2 ms (1.69× a single row) | 11.3 (1.94×) |
| Prefill: at 4k / averaged over 262k | **5.5k / 2.7k tok/s** | 18.8k / 6.7k |
| Longest context, all experts resident | **688k tokens measured** (decode 17.5 ms); with an 8 GiB expert cache **1,048,576 measured** (28.0 ms per step, 36 tok/s; prefill 1063 tok/s; `agent-doc/results/2026-11-23-context-1m-runtime/`) | 338k |
| Fixed state besides weights | 126 MiB | 3489 MiB |
| State copies (snapshot, restore, fork, image) round-trip byte for byte | yes | not available |
| Snapshot / restore / fork | 0.13 ms / 0.12 ms / 0.1 µs | not available |

Correct and at the noise floor against the reference; twice the context of the baseline; **decode 7.48 ms per
step at 4k against vLLM's 5.79 and 10.04 ms at 262k against 8.33 [m, 2026-11-24]; prefill 2.5–3.4× slower (table above)**.
The earlier 10.8 ms step was itemized: small operations 3.25 ms (derived target
0.20), experts 3.40 (1.43), projections 2.88 (1.67), local attention 1.56 (0.39); the per-component table for the
current kernels is not yet measured. Closing the gap is task
`engine-decode-parity`; 1M with exact expert offload is `expert-offload` → `context-1m`.

## 1. What the model's structure gives us

One token is 48 layer visits in a fixed order: prelude (layers 0–5), core (layers 6–17) three times, coda (layers 18–23).
Everything below follows from four structural facts.

**F1. Weights are used at very different rates.** [d]

| Group | Expert bytes | Visits per token | GiB per visit |
|---|---:|---:|---:|
| Core, layers 6–17 (NVFP4) | 6.41 GiB | 36 | 0.18 |
| Prelude, layers 0–5 (NVFP4) | 3.20 GiB | 6 | 0.53 |
| Coda, layers 18–19 (NVFP4) | 1.07 GiB | 2 | 0.53 |
| Coda, layers 20–23 (MXFP8) | 3.92 GiB | 4 | 0.98 |

The core is 44% of expert bytes and 75% of the work. Moving a byte of coda MXFP8 weights off the GPU costs
5.4× less work per byte freed than moving a byte of core weights. This ranking is the prior for offload [d]; the measured
policy (§3) is per-expert recency, with this ranking only as the warm start.

**F2. Only 8 of 48 visits see the whole context, and 6 of those 8 are two layers repeated.** [d]
Global attention happens at layer 5 (once), layer 11 (three passes), layer 17 (three passes), layer 23 (once).
The other 40 visits use a 1024-token window and cost the same at any context length. So context length affects
memory and time only through these 8 KV streams — and three quarters of them are the *same projection weights*
applied to three successive refinements of the same token.

**F3. Persistent state has three completely different shapes.** [d]

| State | Size | Growth | Mutability |
|---|---|---|---|
| Global KV | 16 KiB/token fp8 → 16 GiB at 1M | linear | **append-only**; a position is never rewritten |
| Sliding-window KV | 80 KiB per position, 1024 positions = 80 MiB fp8 | fixed | ring, overwritten |
| Conv inputs | 624 KiB per position, 3 positions = 1.8 MiB | fixed | ring, overwritten |

Append-only is the important word: once written, global KV is immutable data, and immutable data can be shared,
checkpointed once, demoted in place, and never copied again.

**F4. The execution order is fully static.** [d] Same 48 visits, same shapes, every token; with one session and
batch size one, the only run-time variables are the context length and which 8 experts each visit picks.
There is nothing to schedule.

## 2. Where time and memory go today

All measured on vLLM on this card [m]: `agent-doc/results/2026-11-23-vllm-5090/` and
`agent-doc/results/2026-11-23-decode-time-budget/`.

**One decode step, single sequence, no draft: 5.8 ms (173 tok/s) at 4k context; 8.3 ms (120 tok/s) at 262k.**

| GPU time per step (µs) | 4k | 262k | 4k, 8-token verify step |
|---|---:|---:|---:|
| bf16 attention projections (2.4 GiB read) | 1732 | 1737 | 1732 |
| MoE (experts: 1.7 GiB read) | 1796 | 1788 | **5387** |
| conv, attn_res, norms, loop controllers | 1039 | 1031 | 1085 |
| Unembedding (0.86 GiB read) | 547 | 547 | 553 |
| Local attention (40 visits) | 392 | 386 | 439 |
| Global attention (8 visits) | 158 | **2680** | 178 |
| Sampling, input prep | 45 | 47 | 118 |
| Draft head | – | – | 1585 |
| **Step total / GPU idle** | 5820 / 110 | 8328 / 111 | 11289 / 211 |

What the numbers say:

- **A token reads 4.98 GiB of weights** (projections 2.41, experts 1.71, unembedding 0.86). The card reads
  at **1.68 TB/s** (measured plain read; 94% of spec), so the floor for this byte count is **3.27 ms**.
  Weight streaming takes 3.66 ms, 63% of the step.
- **The host is not in the way.** The step is already one captured graph; GPU idle time is 1.9%. Moving the loop
  onto the device would buy nothing.
- **The rest is small kernels.** About 750 kernels of roughly 2.8 µs each add up to 2.1 ms (36% of the step):
  per-kernel start and drain, not arithmetic. Fusion is worth up to that much.
- **Long context costs exactly its bytes.** At 262k the 8 global visits read 4.0 GiB at 1.65 TB/s: +2.5 ms.
  Extrapolated to 1M [d]: +10 ms per step. Only fewer KV bytes can change that.
- **A verify step is 1.94× a single-token step**, not 1×: dense weights and KV are read once for all 8 query
  tokens, but the 8 tokens select up to 64 different experts per visit, so expert bytes grow 3.6×. On source
  code 6.13 tokens were accepted per step → 1.84 ms/token (543 tok/s). Chat-like text is unmeasured.
  With speculation the step is dominated by expert bytes (48%); without it, by projections and experts equally.
- Prefill: 18.8k tok/s at 4k, 6.7k tok/s averaged over 262k. Fitting `t = aL + bL²/2` gives a = 53 µs and a
  quadratic term that reaches about 400 s of a 460 s prefill at 1M [d]. **A 1M context costs minutes to build
  and must never be rebuilt.**
- Memory at vLLM's limit (337,792 tokens fp8): weights 17.6 GiB, cache pool 8.56 GiB (8768 MiB) of which
  3.41 GiB (3489 MiB) is a fixed conv/SWA reservation; whole-device peak 28.65 GiB including the desktop.
  The per-token slope is already the theoretical 16 KiB.

Consequences. To go *longer*: fewer KV bytes per token, fewer resident weight bytes. To go *faster*: fewer
bytes read per accepted token and fewer, larger kernels. At 1M with speculation a step is roughly
11 ms + 10 ms of KV scan [d]; if six tokens are accepted that is about 3.5 ms per token (6.13 measured on
source code; chat measured 2.06, §6.2) — on text with high acceptance **speculation is what
keeps a 1M context interactive [d], and every KV-byte lever in §5 is also a speed lever.**

## 3. Memory: one arena, an elastic boundary

The process owns the card. It allocates one arena at start and lays it out as:

```
| always-resident weights | rings + scratch | expert slots  →     free     ←  global KV extents |
```

- **Always resident** [d]: attention projections, routers, controllers, norms, unembedding ≈ 2.2 GiB. The
  embedding table (0.86 GiB) is a row lookup and lives on the host. Vision tower and draft head load on demand.
- **Expert slots**: fixed-size slots (4.27 MiB NVFP4, 7.83 MiB MXFP8), a 128-entry pointer table per layer.
  A pointer is either a slot or "not resident".
- **Global KV** grows from the other end in **extents**.

**The boundary between expert slots and KV moves.** With a short context every expert is resident and offload
costs nothing. As the context grows, each new KV extent evicts the coldest experts, ranked by **measured decode stall saved per byte kept** — F1 gives the prior
(coda MXFP8 first, then prelude and layers 18–19, core last) and measured popularity refines it; no group is
exempt by rule, a never-used core expert is colder than a hot coda one. There is no
"1M mode": context length and weight residency trade against each other continuously, and the engine always
uses the whole card. At 1M fp8 about 5 GiB of experts are out [d]; that is the MXFP8 coda plus part of the prelude.

A non-resident expert has three ways to be served, chosen per step by measured cost:
1. **Fetch** its weights into a slot (4–8 MiB over PCIe; evicts something colder).
2. **Compute it on the CPU** — move the 2304-value activation (4.6 KB) to the weights instead of 4–8 MiB of
   weights to the activation. One expert is a 2304×2304 and a 2304×1152 GEMV, about 8M multiply-adds.
3. **Stream the whole layer** during prefill, where a chunk touches nearly all 128 experts anyway: prefill
   walks layers in order, so the next layer's experts are known and can be loaded while the current one runs.

The host tier is the safetensors file itself, memory-mapped: expert tensors are already stored as `[128, …]`
in the kernel's native format, so page cache is the host tier and the NVMe file is the cold tier, with no
second copy on disk.

**Measured costs** [m, `agent-doc/results/2026-11-23-hw-microbench/`]: host→GPU from pinned memory 45–47 GB/s
(PCIe Gen5 x16 under load), GPU→host 22 GB/s, GPU→GPU 770 GB/s, a 4.6 KB round trip 10.6 µs; NVMe read 6.4 GB/s
and write 3.5 GB/s with O_DIRECT (a cold mmap reads at only 2.6 GB/s). One expert on the CPU straight from the
NVFP4 bytes: 0.27 ms on one thread, 0.06–0.12 ms on eight.

| Serving one non-resident expert | NVFP4 | MXFP8 |
|---|---:|---:|
| Fetch from pinned host memory (derived from measured rates) | 0.09 ms | 0.17 ms |
| Fetch from warm mmap (host memcpy dominates) | 0.44 ms | 0.80 ms |
| Compute on CPU, 1 thread / 8 threads | 0.3–0.6 / 0.06–0.12 ms | not measured |
| Stream a whole layer from pinned memory | 12 ms per layer | 22 ms per layer |

What this settles: (a) the host tier must be **pinned** memory, not the bare mmap — five times cheaper per miss;
(b) a miss costs about 0.1–0.2 ms by either route, against a 5.7 ms token, so even with *no* caching at all,
serving the whole MXFP8 coda from the host (32 expert evaluations per token, 3.9 GiB freed) costs on the order
of 1–5 ms per token depending on how many run in parallel — offload is viable without skew and skew only makes
it cheaper; (c) whole-layer streaming at 12–22 ms per layer is affordable in long-context prefill, where a chunk
takes hundreds of ms, and not at short context; (d) state moves fast enough for §4 and §7: a 16 GiB context
leaves the card in under a second and loads from NVMe in about three.

**Measured routing** [m, 184k tokens of code, prose, chat, Chinese, a long document;
`agent-doc/results/2026-11-23-expert-skew/`]:

- Popularity inside a layer is only moderately skewed (58–114 "effective" experts of 128), and **a static hot
  set does not transfer between kinds of text** — ranked on code and used on chat it is worse than a random set.
- **Recency does transfer.** An online LRU over (layer, expert) with a byte budget misses 1.9 selections per
  token with 12 GiB of experts resident, **9.9 at 9.6 GiB (5 GiB out), 15.8 at 8.6 GiB**, 43 at 6 GiB. With the
  measured fetch cost that is **0.2 / 0.9 / 1.4 ms per token** [d], before any overlap with compute.
- The three passes of a looped layer pick overlapping experts for the same token (3.4–4.6 of 8 shared), which
  a per-expert cache exploits and per-layer residency does not. Whole-layer swapping is the worst policy for
  decode.
- Eight consecutive tokens select **30.5 distinct experts per visit** (8 would be identical routing, 64
  disjoint), so an 8-token verify step carries about 2.8 ms more expert time than a single-token step [d].

So the eviction policy is **per-expert, ranked online by recency**, with F1 only as the warm start; and freeing
the 5–6 GiB that 1M needs costs about 1–1.5 ms per token — the elastic boundary alone can pay for 1M without
touching output quality.

*Still to confirm:* several experts computed concurrently on different cores, an MXFP8 CPU path, and misses per
verify step under speculation (30 distinct experts per visit means more misses per step than per token).

## 4. Global KV as an append-only log of extents

An extent holds a fixed number of positions (4,096 = 64 MiB at fp8, chosen in §5; 256 extents at 1M). Inside an
extent data is plane-major: one contiguous K plane and one V plane per visit, so a scan is a linear read.
Kernels take a short array of extent pointers — at most a few dozen entries, not a per-token page table.

Because global KV is append-only (F3), **a full extent is immutable**, and everything hard becomes cheap:

- **Fork / snapshot**: full extents are shared by reference count. Copy-on-write is bounded by the one mutable
  tail extent (≤ 64 MiB at E = 4096, device-to-device).
- **Persistence**: a full extent is written to NVMe once, in idle time, and never again. At any moment only the
  tail extent and the two rings are dirty, so swap-out and crash recovery cost megabytes, not gigabytes.
  This is continuous checkpointing for free.
- **Precision tiers**: an extent is demoted (fp8 → lower precision) as a unit, in idle time; dtype is a
  property of the extent. Two demoted extents fit where one was.
- **Rollback** across extents drops or parks whole extents.

This replaces "one dense array plus preserved ranges" in the first draft of `session.md`.

## 5. Getting to 1M: four levers on KV bytes, in order of expected payoff

At 1M the budget is roughly [d]: 31 GiB usable − 2.2 always-resident − ~1.5 runtime = ~27 GiB to split between
expert slots (14.6 GiB if all resident) and global KV (16 GiB at fp8). The gap is about 3–5 GiB. Each lever
below is independent and they compose.

1. **Share KV across loop passes (F2).** *(Constraint found by gpt-w1: "the last-written pass" is not a valid
   definition — serial decode and chunked prefill would see different histories. The source pass must be chosen by
   position only, so that decode and chunked prefill compute the same function; checked at the noise floor. See
   `agent-doc/design/loop-serving/README.md`.)* Layers 11 and 17 each store three K/V streams from the same weights.
   If one stream per layer can serve all three passes (the last-written pass for earlier positions), global KV
   drops from 8 to 4 streams: **8 KiB/token, 8 GiB at 1M, and half the scan time**. Other engines expose this
   as an option for variable-loop checkpoints [c]; whether Mini tolerates it is unknown and it changes outputs,
   so it needs a quality measurement. A softer variant: keep pass 3 at fp8 and store passes 1–2 as low-bit
   differences from it — worthwhile only if the cross-pass difference is small.
   *Confirm with:* `unknown-cross-pass-kv` (similarity of K and V across passes; output quality when shared).
2. **Tiered precision by distance** (already planned): recent extents fp8, old extents 4-bit. Halves old KV
   memory *and* scan bytes. K is L2-clipped and V RMS-normalized before caching [c], which favors low-bit
   storage. *Confirm with:* `unknown-kv-4bit-quality`.
3. **Elastic expert residency** (§3): frees up to ~8 GiB of low-rate weights at a decode cost that depends on
   skew. *Confirm with:* `unknown-expert-skew`, `hw-microbench`.
4. **Read less of what is stored — measured, and minor.** Global attention is diffuse at 4k–128k
   [m, `agent-doc/results/2026-11-23-attention-concentration/`]: holding 1 − 2⁻⁸ of the mass takes 26% of the keys
   but 45% of the V rows (the union over the query heads sharing a KV head), and 80% of the mass lies more than
   1k positions back. A mass-bounded two-pass kernel would read 73% / 85% / 92% of global KV bytes at budgets
   2⁻⁸ / 2⁻¹² / 2⁻¹⁶, all within the noise floor. The sink gate never closes (median 1.0): no visit can be
   skipped. Worth at most a quarter of the scan bytes, time only; not on the critical path.

**Where the levers stand after measurement** (32k-token retrieval prompt: 32 planted facts 21–30k positions
back, 67–74% of the fact queries' attention mass on far keys; fast-mode reference; noise floor KL 6.1–6.3e-3)
[m, `agent-doc/results/2026-11-23-cross-pass-kv/` and the 4-bit KV results]:

| Lever | Result | Global KV at 1M |
|---|---|---:|
| **2. 4-bit KV (plain NVFP4, all 8 streams, every distance)** | **at the noise floor** (KL 7.1e-3, 64/64 fact digits); near-fp8 / far-NVFP4 also at the floor at every boundary | **9 GiB** (9 KiB/token with block scales) |
| 3. Elastic expert residency | confirmed; 5–6 GiB out costs about 1–1.5 ms per token, no quality effect | — |
| 1. Sharing across passes | pass-1 as source is bad (KL 11× floor, facts lost). Pass 2 or 3 for positions ≥ 4096 back: 1.35–1.6× floor, 63–64/64 facts; ≥ 1024 back: 2–2.5×. Well-defined under any chunking when the source rule is positional and chunks ≤ D. Residual coding (fp8 + 4-bit difference) is at the floor but no cheaper than plain 4-bit. | optional further halving, with a measured cost |
| 4. Selective V | minor (≤ 27% of scan bytes), not pursued | — |

**Re-run after the reference fix (c660ab8), 128k tokens of real documentation with 96 planted facts over the
whole depth, 42 answer tokens ≥ 100k back** [m, opus-xpass, branch state 77393df]: conclusions unchanged.

| Global KV representation | KL vs bf16 KV | × floor | Facts (of 192) |
|---|---:|---:|---:|
| noise floor, two seeds | 8.3–8.5e-3 | 1.00 | 192 |
| fp8, all streams | 8.0e-3 | 0.96 | 192 |
| near fp8 (< 4096 back) + far NVFP4 | 9.1e-3 | 1.08 | 192 |
| NVFP4, all 8 streams | 9.7e-3 | 1.15 | 192 |
| NVFP4 incl. the sliding-window KV | 1.3e-2 | 1.55 | 192 |
| 3-bit | 1.6e-2 | 1.9 | 192 |
| 2-bit | 1.2e-1 | 14 | 109 |

fp8 is indistinguishable from bf16; 4-bit sits 8–15% above the floor with retrieval intact; 3-bit is the edge and
2-bit is over it. 4-bit on the sliding-window KV is worse than on global KV and saves nothing, so the window
stays fp8. Sharing across passes at 32k after the fix: source pass 2, D = 4096 is 1.28× floor, pass 3 1.43×,
D = 1024 2.0–2.35×, pass 1 as source still loses facts.

**Defaults are chosen on measured speed and memory against measured quality**
(`agent-doc/decisions/D-2026-11-24-goal-only-constraints.md` item 6: the goal is 1M context with almost no loss in
reply quality, so a small measured quality cost is acceptable for a real gain; zero loss is not demanded).

| Tier | What | Effect on output | Status |
|---|---|---|---|
| 0 | Resident state, extents, snapshots; elastic expert residency; kernel fusion; verified speculation | none beyond the noise floor (same model function; speculation is verified by the target) | **default** |
| 1 | fp8 KV instead of bf16 | at the floor through 128k; at 512k the deep bands exceed both noise seeds [m, `agent-doc/open-questions.md`] | **default** at lengths where everything fits, switchable to bf16 |
| 2 | NVFP4 KV (all or far extents), or another fixed-rate lower-precision format, far context first | 1.08–1.15× floor at 128k with 192/192 facts (table above); 1M task checks not yet run | **candidate for the default 1M configuration**. Bar: the standard prompt set near the floor and the 1M task checks (retrieval fields, completion) passing; chosen on measured tok/s at 1M against that quality |
| 3 | Sharing K/V across loop passes | measurable loss (1.35–2.5× floor) | opt-in, experimental |

**The path to 1M measured so far is tier 0 + tier 1: fp8 KV with elastic expert residency** — measured arena
accounting gives 1.10M tokens with the MXFP8 coda on the host, at about 1 ms per token of expert fetches [d from
measured routing and fetch cost]. NVFP4 KV (9 GiB at 1M, everything resident, half the scan) becomes the 1M
default if it meets the bar above; it is built and measured now.
The engine needs both write quantizers and scan formats either way (task `kernel-global-attention`).

**Measured arena accounting** [m, runtime state manager, `agent-doc/results/2026-11-23-kv-manager/`]: fixed state
is 126 MiB (vLLM: 3489 MiB) and the slope exactly 16.0 KiB/token at fp8. With fp8 KV the card holds **823k
tokens beside all experts and 1.10M with the MXFP8 coda on the host**; bf16 405k / 545k (no draft head). At
9 KiB/token NVFP4 the same accounting gives about 1.46M beside all experts [d]. Snapshot 0.13 ms on the GPU
(3.9 ms to host), restore 0.12 ms (8 µs when tags prove the window is intact), fork 0.1 µs, tail copy-on-write
0.06–0.37 ms; round trips against a reference recording are bit-identical under every chunking, rollback,
restore and fork tested. Chosen parameters: extent 4096 positions, global tile 256, local tile 64.



**Not yet in this budget: the draft head's own KV.** Speculative decoding is what keeps 1M interactive (§2), and
the DSpark draft keeps one global K/V stream of its own: 4 KiB/token in bf16, **4 GiB at 1M** [d] (2 GiB if it
tolerates fp8, unmeasured; vLLM forces bf16). At 1M the draft KV is as large as the whole gap the levers are
closing, so it is subject to the same levers (precision tiers per extent) and belongs in `context-1m`'s budget.

## 6. Execution: built around byte streams, not around operators

Nothing here is inherited from existing engines. The starting point is §2: a decode step is a fixed sequence of
passes over memory (weights, then KV), and its cost is the bytes those passes touch plus the cost of starting
and synchronizing them. The design questions are therefore "how few bytes" and "how few stops", and each has
several candidate answers that must be measured against each other.

**6.1 Kernel granularity.** F4 says the step is static, and §2 shows the host already contributes nothing (1.9%
idle), so a device-resident token loop is *not* worth building. Measured with our own kernels
[m, `agent-doc/results/2026-11-23-kernel-bandwidth-bench/`]:

- Our streaming kernels (CUDA C++, real weights, launched from C) match vLLM's one for one: fused q/k/v
  projection 25.0 µs per visit at 94% of the card's read limit, 8-expert NVFP4 gather 15.7 + 8.5 µs at 83–90%,
  unembedding 545 µs at 101%. **There is nothing to win in the big kernels themselves**; what is lost is ramp-up
  and tail in 10–40 MB reads.
- A kernel's fixed cost inside a graph is 0.39 µs (2.0 µs launched directly). vLLM's 2.8 µs per small kernel is
  mostly round trips to memory inside the kernel: the same RMSNorm written in one pass over registers takes
  1.4 µs instead of 3.3.
- Fusing an epilogue into the stream is free: projection + clip/norm + fp8 KV write as one kernel costs 24.9 µs,
  the same as the GEMV alone and 5 µs less than three kernels.

**Correction (2026-11-23, opus-kern, `agent-doc/results/2026-11-23-kernel-decode-fusion/`):** the standalone
expert timings above were taken with the same 8 experts every iteration, so their bytes stayed in the L2 cache.
With a different expert set each time (as in real decoding) the full NVFP4 MoE costs **60.8 µs per visit, not
28** (MXFP8: 86 µs), against about 37 µs in vLLM including routing. The earlier derived total of 4.6 ms per
token (218 tok/s) is therefore withdrawn. With the kernels as they stand, the 48 visits excluding global
attention, projections and unembedding sum to 5.52 ms [d] against vLLM's 3.23 ms for the same parts: MoE 3.02 ms
(1.09 ms of it is the bytes themselves), small operations 1.94 ms at 4–8 µs per launch (vLLM about 2.8 µs with
programmatic dependent launch), local attention 0.55 ms. The measured engine step was 10.8 ms (93 tok/s) at 4k (2026-11-24: 7.48 ms, 134 tok/s).
The floor from bytes alone is unchanged at 3.27 ms; the honest target is vLLM's 5.79 ms (173 tok/s) first,
by a cold-stream expert kernel, dependent launches for the small operations and fused projections
(task `engine-decode-parity`).

**6.1b Arithmetic of fast mode.** The model is numerically chaotic
[m, task `reference-forward`]: a one-ulp bf16 perturbation flips 3–7% of greedy tokens (next-token agreement
93.0–96.6%, mean KL up to 5.9e-2 on four prompts; `agent-doc/results/2026-11-23-reference-forward/`), with the 4-bit activation quantizer in the experts as the
amplifier. vLLM is not batch-invariant — the same row gives different bits in a prefill batch and in a decode
step (different attention kernel and block-wise softmax; bf16 linears change with batch size) — so there,
replaying a prefix can change the tokens that follow. The reference forward *is* batch-invariant bit for bit
(one pass, N single-token calls and arbitrary chunkings agree at all 48 visits).

Batch invariance was a requirement of the engine's fast mode until 2026-11-24 and is dropped
(`agent-doc/decisions/D-2026-11-24-drop-batch-invariance.md`, `D-2026-11-24-goal-only-constraints.md`). Fast-mode
kernels may differ in reduction order, accumulation dtype and operand format between decode, verify and prefill.
They are held to per-operation tolerance and to the one-ulp noise floor end to end, and each change is judged on
whole-step ms at 4k and 262k. "Exact" in `session.md` means byte-exact for copies (snapshot, restore, fork, swap,
image); replay through another path is held to the floor. The current kernels still share one reduction order
(`canonical-order.md`, descriptive); that is a property they happen to have, not a constraint on the next kernel.

**6.1c The global scan kernel, measured** [m, `agent-doc/results/2026-11-23-kernel-global-attention/`]. One query
over extent planes, per global visit: at 256k context fp8 340 µs (94% of the read limit), NVFP4 220 µs; at 1M
fp8 1300 µs (98%), NVFP4 806 µs, mixed 1044 µs. Per step (8 visits): 256k fp8 2.72 ms — the same as vLLM's
measured +2.5–2.7 ms — and **1M: 10.4 ms at fp8, 6.45 ms at NVFP4**. An 8-query verify block costs almost the same
scan (1M fp8: 1444 µs per visit against 1300 for one query; it becomes tensor-core bound), so speculation
amortizes the long-context scan over every accepted token. The write quantizer costs 0.9 µs (fp8) / 1.3 µs
(NVFP4) per token per stream and is byte-identical to the one used in the quality experiments. Outputs match
the reference's exact attention to one bf16 rounding step (96.7–98.8% of values bit-exact) and are currently (not required) bit-identical
for a row alone, inside a block, and across extent sizes and placements. The scan is at the bandwidth limit:
at long context only fewer KV bytes make a step faster.

**6.2 How few bytes.**

- *Widen the step — with care.* Dense weights (projections, unembedding) and KV are read once per step however
  many query tokens ride along; expert bytes are not, they grow with the number of *distinct* experts the query
  tokens select (measured 3.6× for an 8-token block). So speculation amortizes about two thirds of the step.
  Its lever is acceptance per expert byte: draft blocks whose
  tokens share experts are cheap, a tree of candidate branches pays only if the branches route alike.
  Rejected tokens roll back through the ring oversize in `session.md`.
  Measured [m]: for 8 query tokens the projections cost +12% and the unembedding nothing; each additional
  distinct expert costs 2.63 µs per visit (28 µs at 8 experts, 176 µs at 64).
  **Measured acceptance on generated text** [m, 58,699 generated tokens, 24,445 verify steps, vLLM with DSpark;
  `agent-doc/results/2026-11-23-dspark-acceptance/`]. Tokens committed per verify step with a block of 7 drafts,
  greedy (temperature barely matters):

  | Generating | tokens / step | derived ms / token | vs plain 5.8 ms |
  |---|---:|---:|---|
  | Source continuation, 4k / 30k context | 5.1 / 6.4 | 2.2 / 1.75 | 2.6× / 3.3× |
  | Reasoning (thinking block) | 3.64 | 2.9 | 2.0× |
  | Code request | 3.19 | 3.4 | 1.7× |
  | Document summary | 2.8–3.0 | 3.6–3.9 | 1.5–1.6× |
  | Chat answer | 2.06 | 5.25 | 1.1× |
  | English prose | 1.92 | 5.6 | 1.0× |
  | Chinese | 1.56 | 6.8 | **0.85×, slower** |

  Break-even is about 1.85 tokens per step at short context [d]. Acceptance is close to geometric: given that
  draft j−1 was accepted, draft j is accepted with a roughly constant probability per kind (about 0.75 reasoning,
  0.7 code, 0.45–0.5 chat and prose, 0.35–0.45 Chinese), so positions 5–7 are almost never reached outside code
  and reasoning. Real verify steps touch 27–32 distinct experts per visit; the first j rows touch
  8 / 12.4 / 16.0 / 19.1 / 21.8 / 24.3 / 26.5 / 28.5.

  So **speculation is adaptive in two dimensions: whether to speculate, and how many drafts to verify.** The
  engine estimates the per-position acceptance probability of the session online and picks the block length k that
  minimizes expected time per committed token for the current context length: k = 6–7 for code, source and
  reasoning, about 4 for summaries, **k = 2 for chat and prose** (derived 4.6–4.7 ms per token instead of 5.3–5.6),
  and off when even k = 1–2 loses, as on Chinese (these block lengths are derived from vLLM's step costs at 4k
[d]; they must be re-derived from the engine's own step costs and context length). Verifying fewer rows touches fewer distinct experts, which is
  where the saving comes from; the draft's own work does not shrink, because DSpark always computes its fixed
  8-position block, so the derived gains for short blocks above are upper bounds. The policy is a state machine
  with explicit draft-state validity (`agent-doc/decisions/D-2026-11-23-adaptive-draft-session.md`); it may use live
  step timing with hysteresis, because target verification makes any policy safe, and plain speculation is
  integrated first, adaptation later (`D-2026-11-24-goal-only-constraints.md` items 4–5). At long context the scan dominates both kinds of step and the break-even falls
  (about 1.4 at 1M [d]), so longer blocks pay again. Bounding the draft's own context to save its KV (4 GiB at
  1M) does not work as a default: with a 4k–64k draft window, acceptance on far copying and retrieval collapses
  from 5.6–8.0 to about 2.2 [m, gpt-w1, `agent-doc/results/2026-11-23-draft-state-budget/`].
- *Store weights in the engine's layout, not the checkpoint's.* An offline step turns the checkpoint into an
  **engine image**: a memory-mappable file already in arena layout — each expert's two matrices and scales
  contiguous in one slot, always-resident tensors packed in execution order, alignment chosen for the kernels.
  Start-up becomes map-and-copy, the image is the host tier of §3, and lossless re-encodings cost nothing at run
  time. Lossy ones (fp8 attention projections: −1.2 GiB read per token; a two-stage unembedding that scores a
  shortlist exactly instead of all 200k rows: up to −0.8 GiB) are separate, quality-gated options.
- *Scan less KV* — levers 1, 2 and 4 of §5 are also the decode-speed levers at long context.

**6.2b Prefill attention, measured** [m, `agent-doc/results/2026-11-23-kernel-attention-prefill/`]. A separate
prefill kernel was built on the same reduction tree (`serving-engine/docs/canonical-order.md`) and reproduced the
decode kernel's bits exactly (no longer a requirement) — every recorded visit, fp8 / NVFP4 / mixed, three extent sizes, and a 2048-row
chunk over 70k keys. Its first version runs at 65 TFLOPS: 102 ms per global visit per 2048-token chunk at 262k
depth, 407 ms at 1M (NVFP4 +4–7%), i.e. 2.5k tok/s at 262k and 629 tok/s at 1M for the 8 global visits.
Derived build time for global attention alone: 52 s to reach 262k (vLLM: about 25 s of its 39 s, so we are
2× slower today) and **about 14 minutes to reach 1M**. The gap is kernel structure — each warp loads and
converts its own K/V; staging K/V once per tile in shared memory keeps the arithmetic and was expected to double the
rate [d]. The tiled version (K/V decoded once per block into shared memory; same bits as before, not a requirement) reaches 88–105 TFLOPS, 1.35–1.6× the first version
[m, `agent-doc/results/2026-11-23-kernel-prefill-tiled/`]: with 4096-row chunks, **46 s to reach 262k (vLLM 39 s)
and 9.6 minutes to reach 1M**. That is still 1.3× slower than vLLM on this work. The card's measured ceiling for
our operand format (f16 × f16 → fp32) is 222 TFLOPS; the canonical 16-key softmax step costs about 18% and the
rest is data movement. A study variant without the softmax work reaches 127 TFLOPS [m, same result], the bound for the current
operand format; beyond that a different operand format helps (f16 accumulation 446 TFLOPS, fp8 MMA about 440 [m, same
result]). That changes bits and is the next prefill candidate, judged on whole-step time plus the layer-1/layer-2
checks (`D-2026-11-24-goal-only-constraints.md` item 2). **Building a 1M context is the most expensive operation in the system by two
orders of magnitude**, which is the quantitative case for everything in §4 and §7: never rebuild, persist
extents once, load context images from disk in seconds, prefill in idle time.

**6.3 Prefill is a different program.** It needs no logits, touches nearly every expert per chunk (so it wants
whole-layer weight streaming, §3), and at long context is dominated by the quadratic global scan — which is
arithmetic-bound, not bandwidth-bound, and wants a dense tensor-core kernel over contiguous fp8 planes.
It should be interruptible at chunk boundaries so it can run in idle time and yield to a foreground request.

**6.4 Considered and set aside** (details and evidence in `agent-doc/design/loop-serving/README.md`, gpt-w1):

- *Wavefront across draft blocks in decode* — running (pass 1, block t), (pass 2, block t−1), (pass 3, block t−2)
  on one physical layer so core weights are read once for three passes. Dropped: the draft head needs the
  target's final-output feature of the previous block, which exists only after its coda, so the next block
  cannot be drafted while its predecessor is still in the core.
- *Wavefront across known chunks in prefill* — legal (dependency-checked), cuts core dispatch groups from 36C to
  12(C+2), but saves no arithmetic. Only worth building if it beats ordinary chunks three times as large at
  the same live-memory budget; to be measured on the reference, not assumed.
- Extent size is a measurement (4,096 / 8,192 / 16,384 positions), not a constant taken from anyone's kernel tiles.

## 7. Top of the stack: sessions, not requests; context as files

- **The native interface is a local session protocol**, not an HTTP request API: open a session, append tokens
  or text, generate with streaming, snapshot / fork / truncate, receive receipts (`session.md`). Transport is
  whatever is cheapest locally (in-process library, Unix socket). OpenAI-style HTTP is a thin optional adapter
  on top, kept only for existing clients. The engine may own template rendering and the conversation tree so
  that a client's "edit this earlier message" or "try another answer" maps directly to `fork` and `truncate`.
- **A prefilled context is an asset.** Because full extents are immutable and written once (§4), a prefilled
  prefix — a codebase, a long document, a system prompt with tools — is a set of files keyed by model and
  token hash. Loading 1M tokens of context is then a file read (16 GiB at the measured 6.4 GB/s is about 3 s [d]; measured
  today 33.7 s with full verification, to be cut to one cheap checksum, `D-2026-11-24-goal-only-constraints.md` item 7)
  instead of a 986 s prefill [m], and many sessions can share one such image by reference.
- **Idle time is scheduled work**: background prefill of attached material, demotion of old extents, writing
  full extents to disk, pre-loading experts. One rule: foreground tokens are never delayed.

## 7b. Implementation language and process shape: open

Not decided, and not to be decided by habit. Requirements, from the above: no interpreter or framework in the
token loop (a design choice, not a measured need: vLLM's Python host leaves the GPU idle 1.9% of a step, §2); explicit ownership of one large device arena and reference-counted extents; foreground decode,
background work and I/O running concurrently; start-up dominated by file mapping. A compiled systems language
satisfies these (C++, Rust, Zig are all acceptable; the user named Rust only as an example); measured per-launch
host cost is the same from Rust and C (`agent-doc/decisions/D-2026-11-23-runtime-host-language.md`), so the choice matters little.

Fixed regardless of that choice: **Python is the oracle and the workshop** — the reference forward, the
experiments, kernel prototyping, the engine-image builder and golden tensors for tests live in
`serving-engine/inkling/` and never sit in the serving path.

**Device code: decided by `kernel-toolchain-spike`** [m, `agent-doc/results/2026-11-23-kernel-toolchain-spike/`].
All three candidates compile ahead of time for `sm_120a`, emit the native tensor-core instructions (block-scaled
NVFP4 MMA; fp8 `QMMA` for QK) and run from a plain C program through the CUDA driver API, on real layer-6
experts, matching a float reference to 5e-7. The main path is **CUDA C++ with inline PTX built by nvcc**: one
compiler, no Python at build or run time, plain symbols, reads checkpoint bytes and scales as stored. Triton is
the prototyping path (its cubins also load from C); CuTe-DSL only if its pipelined GEMMs are needed for prefill.
Two facts to carry forward: the tensor-core NVFP4 path needs **both operands in NVFP4, so expert inputs are
quantized** — this is the model's own numerics (the checkpoint's quant config specifies it, rule
`fouroversix_mae`), costs about 9% relative error against unquantized activations (claimed: no result link found), and is reproduced
exactly by the reference forward and by exact mode; fast mode implements the same quantizer definition in whatever
order is fastest and is held to tolerance and the floor; and the target must be `sm_120a`/`sm_120f`, plain
`sm_120` and SM100 kernels do not assemble. Not yet covered: MXFP8 experts, timings, the exact quantizer.
`runtime-skeleton` proposes the host language with a measured justification.

## 8. Order of work

1. `reference-forward` — the oracle. Everything waits on it. (critical path)
2. Cheap measurements that decide §3–§6, in parallel: `measure-decode-time-budget` and `hw-microbench` (need
   no reference), then `unknown-cross-pass-kv`, `unknown-attention-concentration`, `unknown-expert-skew`,
   `unknown-kv-4bit-quality`.
3. `kernel-toolchain-spike` and `runtime-skeleton` in parallel with 2.
4. `kv-manager` (arena, extents, rings) → `snapshot-cow`, `session-swap`, plan executor, decode and prefill.
5. Levers of §5 in the order the measurements justify → `context-1m`.

## 9. What would change this design

- Cross-pass sharing and 4-bit KV both fail quality → 1M rests on expert residency alone; §3 becomes the
  critical path and the CPU path matters much more.
- Expert popularity is flat → per-expert caching is worthless; residency is decided per layer by F1 only.
- A step is still bandwidth-bound at widths far beyond one draft block → the draft tree (§6.2) becomes the main
  speed lever and deserves its own design.
