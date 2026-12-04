# AGENTS.md: how this engine was developed

For people and coding agents who want to change this engine or build the next one for another model and card. The
engine was written in about ten days by one person coordinating several coding agents; this page keeps the rules and
techniques that made that work, and the limits that keep the hardware alive.

## Working rules

1. **Reason from the problem, not from what others did.** Start from the model's structure, the hardware and the
   arithmetic (bytes per token, bytes per expert, bandwidth, kernel shapes) and derive the design. Existing engines
   and papers are a source of ideas and a cross-check, never the reason for a decision.
2. **Measure on the target machine.** A claim becomes a fact only after it ran on this card. When a test is cheap,
   run the test instead of searching for an answer. Model cards and upstream docs are claims too.
3. **Label every number**: *measured* (here), *derived* (our own arithmetic on measured numbers or tensor sizes) or
   *claimed* (someone else says so). Designs rest on the first two.
4. **No constraint without a reason from the goal.** The goal is one user, 1M tokens, almost no loss in reply
   quality. Guarantees borrowed from training or multi-tenant serving (batch invariance, bit-reproducible replay)
   are not goals.
5. **Falsify first.** Before building a kernel, compute its upper bound from numbers already measured. Most ideas in
   [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) were rejected this way in an hour, without code. Write the stop
   rule ("under +3 % at both contexts: stop") before the experiment, and record negative results.
6. **Report absolute tok/s at stated context lengths** for a single sequence, with the kind of text and whether
   speculation is on. Ratios are a remark, not the headline.

## Techniques that paid off

- **Byte floors.** A decode step reads its weights and KV once. Bytes read ÷ the card's measured peak read rate
  (1.69 TB/s here; the 1.79 of the spec is never reached) is a floor for every kernel and for the whole step. Every
  item of a profile is put next to its floor and labelled "at floor", "excess, explained" or "excess, unexplained".
  That tells you when to stop.
- **A memory-bus timeline.** Sampling the device's read rate every 2 µs next to per-kernel records (`tools/gpuprof`)
  shows *when* the bus idles. Here it was ~300 windows of 3 – 15 µs per step at dependencies between small kernels,
  not any one slow kernel.
- **What worked against those windows:** programmatic dependent launch (the next kernel issues its reads before it
  waits for its predecessor), prefetching statically known bytes into L2 from a side stream while a latency-bound
  kernel runs, and letting small kernels prefetch their own cold inputs before they wait. **What did not:** fusing
  everything into one persistent kernel, separate prefetch kernels on the main stream.
- **Two layers of correctness, because the model is numerically chaotic.** A one-ulp perturbation of the embeddings
  flips 2 – 4 % of greedy tokens through MoE routing, so two correct implementations never agree token for token.
  (1) Per operation, teacher-forced: exact-mode kernels match the reference bit for bit. (2) End to end: KL of the
  next-token distribution against the *noise floor* that the one-ulp perturbation produces. "Within the floor" is the
  strongest claim available, and approximations are priced in multiples of it.
- **Bit-identity as the default bar for speed work.** A change that only reorders launches or moves bytes must emit
  the same tokens: compare a digest of the default path before and after, with the switch on and off. Changes that
  move bytes (snapshots, images, caches, expert transport) get a byte round-trip test instead.
- **Alternating arms in one hold.** Timings of A and B are taken in the same exclusive hold of the card, alternating,
  with several seeds; run-to-run drift between holds is larger than most effects worth keeping.
- **Speculation with exact verification.** The verifier is the full model, so a draft can only change speed. That
  makes the draft side the one place where lossy tricks are safe, and it means a draft is judged by one number:
  expected committed tokens per millisecond. The acceptance probability of a position is exactly
  `1 − TV(p, q)`, so the value of a new proposal rule can be computed offline from recorded distributions before
  anything is built.
- **Every switch defaults to the old behaviour until measured**, then the default is flipped in a separate, tested
  step. Environment switches (`INKLING_*`) remain as the way back.
- **Attribution by chained ratios.** To say what each optimization contributed, chain each one's own before / after
  ratio backwards from today's measurement; if the derived start matches the measured start, the list is complete.

## GPU safety

The card this was built on fell off the PCIe bus three times under sustained load at the power cap. Since then:

- Start every GPU job through `scripts/gpu-run`. `--mem GIB` declares VRAM and lets jobs co-run; `--quiet` runs
  alone and is for recorded timings. Heavy jobs wait for a cool-down (20 – 60 s since the last heavy job and
  ≤ 60 °C) before they start. If `nvidia-smi` finds no device it refuses to start.
- **Never build into a default or run:** the two-term FP8 far-attention kernel (`far_attn_f8q2`), prefill far kernel
  `v5`, and any 12-warp shape of the far-key prefill attention kernel (`far_attn_f8k`). The last loss came 5 s into a
  12-warp loop at 570 – 578 W and 76 – 78 °C with no warning from power or temperature readings. Variants kept in the
  source are there for the record.
- A fresh fill of ≥ 240k tokens draws 557 – 576 W for tens of seconds and reaches 80 °C. Prefer a mounted session
  image; make a long fill the only heavy thing in its hold and start it at or below 60 °C.
- A long timed loop gets a power watchdog that kills the binary's whole process group (a watchdog that killed only
  the `timeout` wrapper once left the binary running for 21 s).
- A new shape or occupancy for the far-key attention kernels, or anything meant to run at the board's power cap, is
  tried only deliberately, in short arms, with abort limits.

## Coordinating several agents

- All state lives in files (task files with a goal, a checkable done-condition and a hand-off; result directories
  with the conclusion first and the raw logs beside it; decision records). Nothing depends on anyone's conversation
  memory.
- One coordinator decides, reviews and keeps the record; workers implement and measure. A worker's report is a lead,
  not a fact: key numbers are checked against the result files before they are written down.
- One worktree per task, tests and digests on the tree merged with main before a merge, explicit paths in every
  commit.
- A brief carries its own context, the stop rule, and the hardware limits above.

## Layout notes for whoever ports this

The code is deliberately specific: tensor names, shapes, the 48-visit loop, `sm_120a` instructions and the 32 GB
budget are written into it. What transfers to another model × hardware pair is the method above and these pieces,
which are model-agnostic in spirit: the arena and loader (`runtime/src/arena.rs`, `loader.rs`), the hand-bound CUDA
driver layer (`cuda.rs`), the session / KV manager design (`docs/session.md`, `docs/kv.md`), the speculative round
loop (`spec_loop.rs`, `copy_prop.rs`), `scripts/gpu-run` and `tools/gpuprof`.
