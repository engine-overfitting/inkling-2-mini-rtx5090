# Optimizations: what landed, what it bought, what was rejected

Everything below was measured on the one RTX 5090 this engine was built on. tok/s is for a single sequence at T = 1.

**How to read the numbers.** Each row gives the before / after of that change's *own* comparison: same build where
possible, alternating arms in one exclusive hold of the card, several seeds. Different rows used different texts and
chain widths, so the "after" of one row is not the "before" of the next. Contexts are nominal: "240k" includes runs at
262k, "1M" runs between ~950k and ~1.05M. Quality is KL of the next-token distribution relative to the noise floor
(a one-ulp perturbation of the embeddings = 1.0x). Rows 1 – 37 were measured on the configuration of their time, which at ~1M used NVFP4 far values (the `--fast-kv` option today); row 38 is the current default.

## Where the plain decode speed came from

Chaining each change's own ratio backwards from today's measurement reproduces the starting point, so for plain
decoding the list is complete:

| context | start (2026-11-26) | today | derived start from the chain |
|---|---:|---:|---:|
| 4k | 141.8 tok/s | 241.1 tok/s | 140.4 |
| 240k | 104.4 | 155.9 | 109.9 |
| ~1M | 72.2 | 87.2 | 78.0 |

At ~1M the chain contains one deliberate step down: moving far keys from NVFP4 back to FP8 (99.9 → 85.6 tok/s on one
build) to bring quality from 1.65x to 1.21x the noise floor. For speculative decoding the attribution is incomplete:
the plain-step optimizations also make the verify step faster, but they were not measured separately with
speculation on.

## Landed

| # | date | change | measured |
|---:|---|---|---|
| 1 | 2026-11-23 | **Session image mount**<br>A saved session (token log, KV, window and conv state) is mapped straight back into the arena instead of being prefilled again. | image mount 1M: 5.35 s |
| 2 | 2026-11-24 | **Far KV in NVFP4**<br>KV far from the current position is stored as 4-bit NVFP4 so that 1M tokens fit beside the weights. | decode 1M: 91 tok/s<br>_First 1M configuration (K and V both NVFP4, 1.51x the noise floor); superseded as the default by FP8 K + NVFP4 V._ |
| 3 | 2026-11-26 | **Prefill kernel v6**<br>A dedicated far-key attention kernel for long-context prefill. | fill time 1M: 753 → 278 s (-63.1 %) |
| 4 | 2026-11-26 | **Sampling on the device**<br>Temperature sampling moved from the host to the GPU. | step, plain: 7.2 → 5.56 ms (-22.8 %)<br>_ms per token at T = 1._ |
| 5 | 2026-11-26 | **Decode kernels rebuilt**<br>Decode kernels reworked to (and past) vLLM level at every context length. | decode 4k, plain: 141.8 → 181.8 tok/s (+28.2 %)<br>decode 240k, plain: 104.4 → 124.3 tok/s (+19.1 %)<br>decode 1M, plain: 72.2 → 86.0 tok/s (+19.1 %) |
| 6 | 2026-11-26 | **Multi-row verify scan**<br>The global-attention scan for 2-16 query rows splits work by warp, so a verify step reads the KV once for all rows. | step 1M: 25.0 → 17.1 ms (-31.6 %)<br>_8-row verify step at ~950k._ |
| 7 | 2026-11-27 | **Fused exact top-row repair**<br>Exact FP8 repair of the keys that receive most attention, fused into the scan (optional today). | quality (x noise floor) 1M: 1.55 → 1.2 x<br>decode 1M: 90.2 → 80.6 tok/s (-10.6 %)<br>_For the all-NVFP4 configuration; costs speed, buys quality._ |
| 8 | 2026-11-27 | **Prefill small-operator fix**<br>The decode small-operator path is used only for steps of <= 16 rows. | fill time 240k: 23.7 → 12.2 s (-48.5 %)<br>_Small-operator part of a 262k fill._ |
| 9 | 2026-11-27 | **DSpark speculative decoding on the device**<br>Draft, multi-row exact verify, accept / resample all run on the GPU. | First landing: 196-260 tok/s at 4k over four text kinds (plain was 180), 153-207 at 262k (plain 123), 128 at ~966k on code (plain 78.1). |
| 10 | 2026-11-27 | **Repair fixes and hot-region allocation**<br>Five defects fixed; the hot region is allocated by each layer's working set. | quality (x noise floor) 1M: 1.31 → 1.24 x<br>_Repair configuration, ~950k._ |
| 11 | 2026-11-27 | **FP8 K + NVFP4 V as the 1M default**<br>Far keys go back to FP8 while values stay 4-bit: speed traded for quality. | quality (x noise floor) 1M, plain: 1.65 → 1.21 x<br>decode 1M, plain: 99.9 → 85.6 tok/s (-14.3 %)<br>_Quality 1.65x -> 1.21x the noise floor; the tok/s pair is the two configurations on one build._ |
| 12 | 2026-11-27 | **FP8 unembedding**<br>The output layer is read as FP8; the BF16 copy is dropped. | decode 4k, plain: 184.8 → 194.2 tok/s (+5.1 %)<br>decode 240k, plain: 125.0 → 129.0 tok/s (+3.2 %) |
| 13 | 2026-11-28 | **Decode small-kernel fusion**<br>Adjacent small kernels merged, the next kernel launched early (PDL), intermediate copies removed. | decode 4k, plain: 194.2 → 210.9 tok/s (+8.6 %)<br>decode 240k, plain: 129.0 → 135.6 tok/s (+5.1 %)<br>decode 1M, plain: 78.1 → 80.8 tok/s (+3.5 %) |
| 14 | 2026-11-30 | **Lower fixed cost of multi-row verify**<br>One tile per block in local attention; the scan tail is scheduled first. | step 4k: 10.45 → 9.69 ms (-7.3 %)<br>step 240k: 13.17 → 12.01 ms (-8.8 %)<br>step 1M: 18.44 → 17.06 ms (-7.5 %)<br>decode 4k, DSpark: 259.4 → 281.3 tok/s (+8.4 %)<br>_tok/s: mean of code and chat, best width each._ |
| 15 | 2026-11-30 | **Long-context prefill speed-up**<br>Chat and benchmarks default to the fast far-key attention kernel. | fill time 240k: 79.2 → 37.7 s (-52.4 %)<br>fill time 1M: 939 → 271 s (-71.1 %) |
| 16 | 2026-11-30 | **Prefill constant part**<br>Fixed costs of small operators and MoE in prefill compressed; output bit-identical. | fill time 240k: 37.7 → 31.8 s (-15.6 %)<br>fill time 1M: 270.7 → 247.4 s (-8.6 %) |
| 17 | 2026-11-30 | **Two-term NVFP4 attention input projections**<br>Six kinds of input projection read as two-term NVFP4; output projections stay BF16. | decode 4k, plain: 209.2 → 225.9 tok/s (+8.0 %)<br>decode 240k, plain: 136.1 → 142.5 tok/s (+4.7 %)<br>decode 1M, plain: 82.5 → 84.8 tok/s (+2.8 %) |
| 18 | 2026-11-30 | **Local attention in 64-key segments**<br>Local attention of 2-8-row verify steps processes 64 keys per segment. | step 4k: 9.71 → 9.36 ms (-3.6 %)<br>step 240k: 12.01 → 11.74 ms (-2.2 %)<br>step 1M: 17.05 → 16.71 ms (-2.0 %)<br>_8-row verify step._ |
| 19 | 2026-11-30 | **Tensor-core draft kernels**<br>DSpark's in-block attention uses tensor cores; sampling scores only tokens that can win. | draft per round 4k, DSpark: 1.46 → 1.12 ms (-23.3 %)<br>draft per round 240k, DSpark: 1.69 → 1.2 ms (-29.0 %)<br>decode 4k, DSpark: 306.7 → 314.6 tok/s (+2.6 %)<br>decode 240k, DSpark: 237.1 → 240.3 tok/s (+1.3 %)<br>_tok/s on code prompts._ |
| 20 | 2026-11-30 | **FP8 draft weights**<br>DSpark query and readout weights in FP8; acceptance unchanged. | draft per round 4k, DSpark: 1.07 → 0.81 ms (-24.3 %)<br>decode 4k, DSpark: 293.4 → 305.0 tok/s (+4.0 %)<br>decode 240k, DSpark: 222.0 → 229.4 tok/s (+3.3 %)<br>decode 1M, DSpark: 145.9 → 147.7 tok/s (+1.2 %)<br>_Four text kinds, 9 seeds, same build._ |
| 21 | 2026-11-30 | **Shorter router chain + predicted-expert prefetch**<br>The router chain is shortened and the likely experts are prefetched while it runs. | decode 4k, plain: 210.7 → 220.1 tok/s (+4.5 %)<br>decode 240k, plain: 138.3 → 141.6 tok/s (+2.4 %)<br>decode 1M, plain: 83.3 → 84.6 tok/s (+1.6 %) |
| 22 | 2026-11-30 | **Draft sees the whole context up to 64k**<br>DSpark's key ring grows from 16,384 to 65,536 keys. | decode 32k, DSpark: 273.5 → 305.7 tok/s (+11.8 %)<br>_Mean of four text kinds, best width each._ |
| 23 | 2026-11-30 | **All-FP8 exact KV mode (opt-in)**<br>At 1M the KV stays FP8 and cold experts move to host memory: zero quality deviation for speed. | quality (x noise floor) 1M, exact mode, plain: 1.22 → 0 x<br>decode 1M, exact mode, plain: 82.4 → 57.6 tok/s (-30.1 %)<br>decode 1M, exact mode, DSpark: 148.4 → 88.8 tok/s (-40.2 %)<br>_Default configuration -> exact mode at ~966k (a cost, by design)._ |
| 24 | 2026-11-30 | **DFlash 2 drafter**<br>A third-party block drafter integrated as a second, optional drafter. | First landing on chat text at best width: 279 tok/s at 4k (DSpark 250), 228 at 240k (199), 161 at ~966k (140). |
| 25 | 2026-12-01 | **Adaptive expert set in exact mode**<br>Exact mode swaps experts in and out by use; the reserve shrinks from 16 segments to 2. | decode 1M, exact mode, plain: 57.5 → 60.3 tok/s (+4.9 %)<br>decode 1M, exact mode, DSpark: 88.9 → 95.9 tok/s (+7.9 %) |
| 26 | 2026-12-01 | **Short router for 2-8-row verify**<br>Multi-row verify steps use the shortened router chain; byte-identical. | decode 4k, DSpark: 334.4 → 338.1 tok/s (+1.1 %)<br>_Mean of code (width 5) and reasoning (width 3)._ |
| 27 | 2026-12-01 | **Speculative decoding in the chat**<br>The chat front ends use the same round loop as the benchmark and record acceptance. | Chat path: plain 231.9 -> DSpark 296.3 / DFlash 2 310.9 tok/s at 4k; 218.9 -> 283.5 / 293.2 at 32k; 151.9 -> 222.7 / 244.4 at 240k. |
| 28 | 2026-12-01 | **Verify step towards its floor (third pass)**<br>Loop controllers run in one wave, the bias table is read once, weights are prefetched into L2. | step 4k: 9.28 → 8.56 ms (-7.8 %)<br>step 240k: 11.69 → 11.03 ms (-5.6 %)<br>step 1M: 16.39 → 15.65 ms (-4.5 %)<br>decode 4k, DSpark: 304.9 → 324.6 tok/s (+6.5 %)<br>decode 240k, DSpark: 235.8 → 246.0 tok/s (+4.3 %)<br>decode 1M, DSpark: 161.4 → 166.0 tok/s (+2.9 %)<br>_tok/s: width 3, mean of four kinds, alternating arms in one hold._ |
| 29 | 2026-12-01 | **Automatic expert alias**<br>Only when the next allocation would fail, the coldest experts are read from host memory: the full 1,048,576 tokens fit with a drafter loaded. | max context 1M, plain: 1,040,881 → 1,048,576 tokens (+0.7 %)<br>max context 1M, DSpark: 978,929 → 1,048,576 tokens (+7.1 %)<br>max context 1M, DFlash 2: 978,929 → 1,048,576 tokens (+7.1 %) |
| 30 | 2026-12-01 | **Speculation up to 1M in the chat**<br>The chat keeps its drafters and lets the alias make room; the host copy is preloaded in the background. | max context 1M: 884,736 → 1,048,576 tokens (+18.5 %)<br>stall 1M: 6.64 → 0.68 s (-89.8 %)<br>decode 1M: 140.7 → 145.3 tok/s (+3.3 %)<br>_tok/s: DSpark width 3 at ~1.046M after the alias engaged._ |
| 31 | 2026-12-01 | **DFlash 2 default width 5 -> 3**<br>Found while testing an online width controller (which itself did not pay). | decode 4k: 327 → 339 tok/s (+3.7 %)<br>decode 32k: 316 → 334 tok/s (+5.7 %)<br>_Five-kind mix; chat default only._ |
| 32 | 2026-12-01 | **Copy proposal**<br>When the end of the session log occurred earlier, the continuation is proposed from the log instead of running the drafter, and verified exactly. | decode 4k: 338 → 348 tok/s (+3.0 %)<br>decode 4k: 358 → 381 tok/s (+6.4 %)<br>decode 240k: 247.6 → 265.8 tok/s (+7.4 %)<br>decode 240k: 279.7 → 302.6 tok/s (+8.2 %)<br>decode 1M: 163.1 → 162.7 tok/s (-0.2 %)<br>decode 1M: 189.8 → 188.5 tok/s (-0.7 %)<br>decode 4k: 490 → 634 tok/s (+29.4 %)<br>decode 4k: 391 → 588 tok/s (+50.4 %)<br>decode 240k: 397 → 681 tok/s (+71.5 %)<br>decode 1M: 234 → 383 tok/s (+63.7 %)<br>_Rows in order: DSpark / DFlash 2 at width 3. On by default in the chat, off in the benchmark._ |
| 33 | 2026-12-01 | **Benchmark aligned with the chat engine (measurement change)**<br>The benchmark used BF16 input projections while the chat used two-term NVFP4. Not an optimization. | decode 4k, plain: 215.4 → 231.9 tok/s (+7.7 %)<br>decode 32k, plain: 204.2 → 218.7 tok/s (+7.1 %)<br>decode 240k, plain: 144.8 → 151.9 tok/s (+4.9 %) |
| 34 | 2026-12-01 | **Draft-step small kernels**<br>Small kernels of the draft step merged and launched fewer times; bit-identical. | draft per round 4k, DFlash 2: 0.98 → 0.85 ms (-13.3 %)<br>decode 4k, DFlash 2: 347.6 → 352.8 tok/s (+1.5 %)<br>decode 4k, DSpark: 321.0 → 323.4 tok/s (+0.7 %)<br>decode 240k, DFlash 2: 292.6 → 296.3 tok/s (+1.3 %)<br>decode 240k, DSpark: 250.3 → 252.1 tok/s (+0.7 %) |
| 35 | 2026-12-01 | **Engine start**<br>Quantized projections cached once, weights read by 8 readers, drafter digests cached. | start to ready: 7.05 → 2.35 s (-66.7 %)<br>start to ready: 6.38 → 1.99 s (-68.8 %)<br>_Rows: both drafters loaded / none._ |
| 36 | 2026-12-01 | **Small kernels prefetch their cold inputs into L2**<br>Latency-bound kernels read their own inputs before waiting on the previous kernel; the local-attention window is prefetched. | decode 4k, plain: 231.8 → 241.1 tok/s (+4.0 %)<br>decode 240k, plain: 152.1 → 155.9 tok/s (+2.5 %)<br>decode 1M, plain: 86.0 → 87.2 tok/s (+1.4 %)<br>decode 4k, DSpark: 368.7 → 369.6 tok/s (+0.2 %)<br>decode 240k, DSpark: 264.6 → 265.3 tok/s (+0.3 %)<br>decode 1M, DSpark: 160.8 → 161.1 tok/s (+0.2 %)<br>decode 4k, DFlash 2: 364.1 → 366.2 tok/s (+0.6 %)<br>decode 240k, DFlash 2: 299.3 → 300.7 tok/s (+0.5 %)<br>decode 1M, DFlash 2: 192.4 → 192.8 tok/s (+0.2 %)<br>_Spec rows: width 3, mean of four kinds._ |
| 37 | 2026-12-02 | **Copy chains of 15**<br>After a fully accepted copy round that continues the same source, the next round proposes 15 tokens (a 16-row exact verify). | code-edit answers, vs chains of 7: +14.2 % ± 2.0 % (DSpark) and +14.1 % ± 2.2 % (DFlash 2) at ~3k (e.g. 863 → 1,015 tok/s), +21 % at ~240k, +17-18 % at ~966k<br>generic text at 4,096 tokens: +0.3 % / −0.1 %<br>_16 logit rows match two 8-row steps bit for bit._ |
| 38 | 2026-12-06 | **The default: exact KV with speculation, far KV losslessly packed**<br>FP8 keys and values for the whole session, BF16 attention projections, FP8 output layer shared by target and drafter, DFlash 2 alone with copy proposals. Past 700,000 rows the far keys and values are stored in a lossless joint packed format when experts would otherwise be cold; the draft width is 3 below that point and 5 at or above. | first reply, three seeds × eight text kinds, mean (pooled) tok/s: 438.5 (409.1) / 361.0 (325.6) / 197.5 (183.7) / 169.6 (151.9) at ~4k / ~240k / ~966k / ~1.046M<br>packed format against the same executable with it off: 174.1 → 197.5 at ~966k, 144.5 → 169.6 at ~1.046M, tokens identical; time to first token +113 – 125 ms<br>below 700,000 rows nothing changes (same tokens, same speed)<br>quality: KV and projections exact; the FP8 output layer adds 0.009x the noise floor at ~950k |

Also in the engine without a before / after pair of their own: resident sessions (a request computes only its new
suffix), experts movable to host memory, the near window reduced from 64k to 4k, the arena compacted after far KV is
sealed.

## Where a round's time goes now

A speculative round at width 3 costs 7.15 / 9.61 / 14.33 ms at 4k / 240k / ~966k. The round is GPU-bound: the GPU is
idle for 0.15 – 0.30 ms of it. What is left outside the byte floors (bytes read ÷ the measured 1.69 TB/s peak):

- the step's own distance from its bytes, 1.2 – 2.0 ms: a chain of latency-bound small kernels (router, local
  attention, combines, loop controllers) and the cold start of the experts after their router;
- verify rows that end up rejected, 0.6 – 1.1 ms per round: each row is at its byte floor, so only acceptance moves it;
- the draft step, 0.2 – 0.3 ms above its floor.

## Tried and rejected

A negative result is recorded so that it is not tried again without new information.

**KV and memory**
- Sharing K / V across loop passes: 1.16 – 2.5x the noise floor, worse than far NVFP4.
- Summarising far context by moments only; skipping attention by gate or sink: the top rows must be kept, and under
  0.5 % of attention is skippable.
- Two-term FP8 scan kernel: took the card off the bus in 4 of 6 runs. Removed.
- Trading resident experts for FP8 KV statically: 40 – 46 tok/s at ~950k against ~69, and it conflicts with speculation.
- Higher-precision V for the most recent segments, sharing one memory budget with the experts: no measurable quality change.
- Lossless recoding of weights and KV (same bits, fewer bytes): formats round-trip exactly, but decoding inside the
  scan costs more than the bytes save. A packed 7.18-bit K format is 3 – 6 % faster in the scan at ~966k and slower at
  240k; a scan with dedicated decoder warps is 23 – 39x slower. Kept as storage formats only.
- Exact skipping of expert activations that quantize to zero: 21.7 % are zero but no 32-byte sector is all zero.
- Low-rank or shared-basis structure in the weights: the projections are full rank.

**Kernels**
- Partitioning the decode scan; a prefill-style kernel for multi-row verify (wins only above ~30 rows).
- One persistent kernel per layer visit to keep the memory bus busy: slower (35.7 – 39.8 µs against 23.6 – 24.0 per
  visit), because each thread block pays its own control path; the hardware switching kernels has no such cost.
- A separate prefetch kernel on the main stream; parking expert blocks on a flag; shortening the router-to-expert
  start (it is already 0.5 µs).
- Running the small kernels of a visit as a graph instead of a line: the SMs are already full; bound ~1 %.
- Fewer instructions per operation in far-key prefill attention: the kernel is held by the board's power cap, and the
  denser shapes are the ones that took the card off the bus.

**Speculative decoding**
- Early-exit passes of the model as the draft; a degraded target (fewer loops, fewer experts, no far context) as the
  draft; a multi-level verify cascade: acceptance is good but every such draft reads more than half the target's bytes.
- Draft trees (by logits, by confidence, large trees to saturate the MoE): 0 – 6 % over the best chain in simulation
  with measured costs, within model error.
- Verify steps of 9 – 16 rows for drafter chains: the marginal row costs 0.53 ms and deep acceptance is too low.
  (Sixteen rows do pay for *copied* chains, see above.)
- Choosing the chain width per round from confidence or measured acceptance: within noise of the best fixed width
  up to 240k; the one real finding was that DFlash 2's default width was wrong.
- Using both drafters in one round (choose by confidence, per depth, or mix): 6 – 8 % slower than DFlash 2 alone; their
  errors are correlated and the second draft step costs more than it gains.
- Suffix-match drafts as a second branch next to DSpark: where a match exists DSpark is already confident. (The copy
  proposal that did land replaces the drafter for that round instead of competing with it.)
- Training a readout that sees the drafted tokens on DFlash 2's frozen features: −0.5 % derived tok/s on held-out
  text, +0.6 % in distribution. The decay with depth is "the right token is not proposed": the features are computed
  without the drafted prefix, and a backbone that sees it needs a pass per depth.
- Tightening DFlash 2's sampling at confident positions; choosing copy length from match length and source: −2 – 4 %.
- Switching to the lossless packed K format only for long sessions: the scan is faster at 700k – 950k keys, but
  converting the session costs 116 – 158 ms per returning turn, more than a chat reply saves.

**Not pursued (judged, not measured)**
- Approximations inside the target's own attention (reading 4-bit keys only, summarising far values): the verify step
  is kept exact by decision; lossy ideas belong on the draft side.
- Speculation at temperatures other than 1: exact in principle, not needed by the chat.
- Further restructuring of the small-kernel chain: changes bits, bound 1 – 3 %.
