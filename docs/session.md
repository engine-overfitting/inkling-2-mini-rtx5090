# Session state machine and API

> Design document carried over from development. It cites task names and `agent-doc/...` paths of the private
> development log, and paths under `serving-engine/` that are now at the repository root. Numbers in it are from the date
> they were written; current numbers are in the README and in OPTIMIZATIONS.md.

Status: **accepted** (coordinator fable-main, 2026-11-23, with conditions now applied;
see `agent-doc/decisions/D-2026-11-23-session-api.md`). Author gpt-w1; review
conditions applied by opus-sess.
Implements `D-2026-11-23-session-centric`; these are contracts for a new engine,
not wrappers around a vLLM scheduler. The layer below (arena, extents, kernels) is
`architecture.md`; where the two differ, `architecture.md` is authoritative.
No implementation or latency claim is implied; transfer times below are derived
from rates **measured** in `agent-doc/results/2026-11-23-hw-microbench/`.

## State and invariants

Phase 1 has one resident session and one foreground mutation at a time. Other
sessions have host/NVMe backing. The caller explicitly swaps the resident session
out before activating another. Global KV lives in fixed-size extents in the
preallocated arena (below); SWA and conv are separate rings with direct position
indexing. No request block pool, per-token page table or concurrent request
scheduler is part of this interface.

`create(model_key, capacity, kv_dtype_new, R_swa=64, R_conv=64, draft=on|off, seed,
snapshot_quota_bytes)` returns an empty resident session or a resource error.
Capacity is explicit and rounds up to whole extents; resizing/offload is a later
feature. `kv_dtype_new` is only the dtype given to *newly written* extents: dtype
is a property of each extent, never of the session. The model key is weights identity, state ABI version and KV
dtype/geometry (plus draft-head weights identity when draft state is stored).
Incompatible keys cannot share or restore cached state. Kernel builds, source
hashes and the speculation/draft policy are provenance, not part of the key: saved
state is valid for any kernel build
(`agent-doc/decisions/D-2026-11-24-goal-only-constraints.md` items 4 and 7). Tokenizer/render versions belong to the stateless adapter's fingerprint,
not to the token-only native API.

**Global KV is an append-only log of extents** (`architecture.md` §4). An extent
holds E positions of all 8 global streams, plane-major (one contiguous K plane and
one V plane per visit). A full extent is immutable and shared by reference count
between sessions, snapshots, forks and context images; only the single tail
extent is mutable, so copy-on-write is bounded by one tail extent. Kernels take a
short array of extent pointers (tens of entries), not a per-token page table.
Each extent records its dtype: precision (fp8, bf16, later 4-bit) and the number
of pass streams it stores (8, or fewer if `unknown-cross-pass-kv` admits sharing).
Two qualifications (gpt-w1): demoting an extent creates a **new version**, and a
snapshot may pin the old one, whose bytes stay charged until released; an extent
is **durable** only once its data and its manifest entry are synced, not when the
write is merely queued. E = 4096 positions (64 MiB fp8) was chosen from the `kv-manager` measurements
at 4096 / 8192 / 16384 (`kv.md` §8).

The session owns:

- `tokens: int32[]` and `revision`: committed user-supplied/generated token log.
- `computed_len = n`: all 48 visits have processed exactly `tokens[:n]`. Global KV
  is valid for `[0,n)`, and local/conv state corresponds to the boundary before
  token n. `n <= len(tokens) <= n+1`: the optional final token was emitted by
  generation but has not yet been forwarded. It is durable, but not KV-cached.
- Its extent list (references) and its tail extent.
- A per-position validity/lineage record for each ring. Logical lengths alone
  never prove overwritten state still exists. Local attention retains the last
  W=1024 positions; conv retains its last K=3 pre-conv inputs at every visit.
- Head input after the last computed token, sufficient to regenerate next-token
  logits using only the output head. A short history supports rollback. Provisional
  size is 2304 bf16 values per retained boundary; `kv-manager` confirms it against
  the reference forward. An empty session has no next logits; append a valid
  initial prompt before generating.
- **DSpark draft state** (when `draft=on`), committed-token state like the target's:
  its own KV for one global layer that grows linearly (derived 4 KiB/token bf16,
  4 GiB at 1M tokens; held in extents like target KV), two sliding-window layers
  (window 1024, `mtp_config.local_layer_ids=[0,2]`) as a ring with the same R_swa
  oversize, and any recurrent/conv state at the boundary (`markov_head_type
  rnn_hidden`, rank 256). Exact layout is to be validated by `dspark-spec-decode`.
- Sampler algorithm/version, seed/counter, and accepted-generation state. Draft
  tokens and rejected speculative state are never published as committed tokens.
- Snapshot handles, image references, residency and persistence metadata.

Every mutating call takes `expected_revision`, serializes on this session, and
returns a new revision. It may be **null** (no check) everywhere, including the
stateless adapter; if given and stale, the call fails with `REVISION_CONFLICT`
before mutation.
Capacity, snapshot quota and required preservation copies are planned before
mutation. Resource failures do not silently evict protected snapshots.

**Exactness.** Snapshot, restore, fork, swap and image attach move bytes and
round-trip bit for bit. Replay (recomputing a span, possibly through a different
kernel path) is held to the one-ulp noise floor, not to bit equality
(`agent-doc/decisions/D-2026-11-24-drop-batch-invariance.md`). The floor: one bf16
ulp on 10% of the embedding elements leaves 93.0–96.6% greedy next-token agreement
(mean KL 1.2e-2 to 5.9e-2, **measured**,
`agent-doc/results/2026-11-23-reference-forward/README.md`). Comparisons against
other implementations (vLLM, the reference) use the same floor.

Residency transitions: `RESIDENT -> SWAPPING_OUT -> HOST|NVME` and
`HOST|NVME -> SWAPPING_IN -> RESIDENT`. During a transfer mutations are rejected.
Failed transfer retains the original authoritative state. On a device fault the process
restarts and re-attaches a saved image; no poison/quarantine state machine is
required (`D-2026-11-24-goal-only-constraints.md` item 17). A token log alone is insufficient to claim
surviving KV state. `FORKED` denotes a nonresident logical child that may still
reference GPU extents or a GPU tail copy shared with its parent. It is not a durable
HOST/NVME checkpoint. Before the source arena is released, all such references
must acquire complete backing; device loss can otherwise invalidate these children too.

## Operations

The native interface is a **local session protocol** (in-process library or Unix
socket; `architecture.md` §7). OpenAI-style HTTP is an optional thin adapter on top
(below). All positions are zero-based token boundaries. Bounds and lengths are
exact token counts, not text characters. Results include the accounting fields below.

| Operation | Arguments and result | State behavior and cost |
|---|---|---|
| `append` | `new_tokens, expected_revision?` -> receipt | Materialize any pending generated token, then forward the new tokens. On success n equals log length. Recomputes zero valid cached tokens; computes pending count + input length. Writes global KV at g bytes per computed token (plus 4 KiB draft KV if on), plus conv/SWA state; opens a new tail extent when one fills. |
| `generate` | `max_new_tokens, sampling, stop, expected_revision?` -> stream + receipt | Materialize pending input if needed; use head logits, sample, forward accepted tokens as needed. Capacity bounds prompt plus output. Committed output is durable before publication; final emitted token may remain pending. Record actual target-forward and draft work separately. |
| `snapshot` | `label, expected_revision?` -> immutable handle | Capture current log/cursor, minimal local/conv state at n, draft boundary state, head input, RNG, references to all full extents and to the tail. Pending token is recorded, not silently forwarded. Copies about S bytes to the snapshot tier (policy below): fp8 S ≈ 82 MiB is 0.11 ms GPU→GPU or 3.9 ms GPU→host at measured rates. No target recomputation; full extents and the tail are shared, not copied, until a write would touch the tail. |
| `restore` | `snapshot_id, expected_revision?` -> receipt | Restore exact captured tokens, cursor, pending token, sampler, draft and ring state. No target recomputation. Copies S (host→GPU 1.9 ms at the measured 46 GB/s) plus any extents not GPU-resident; preserves the current tail first if another reference needs it. Invalidates newer active ring lineage; other snapshots remain valid. |
| `fork` | `snapshot_id, child_id` -> FORKED child | Logical child sharing all extents and the snapshot's local state by reference. No target forward, no eager copy. Activation needs no contiguous copy (kernels take extent pointers); the first write on either branch copies the shared tail, at most one extent (64 MiB fp8 at E=4096, 0.06 ms measured, `kv.md` §8). |
| `truncate` | `position, expected_revision?` -> receipt | Keep `tokens[:position]`. If position removes only the pending token, change log only. Otherwise find exact retained/snapshotted state and replay if required. Extents wholly beyond the position are dropped, or parked if referenced. Never merely shorten global length while retaining wrong local/conv state. Costs described below. |
| `swap_out` | `tier=host|nvme, preserve_rollback=true, expected_revision?` -> checkpoint | Wait for foreground state to settle, preserve protected branches, copy every extent lacking valid backing in the target tier, plus the tail, rings, draft state and metadata. Full extents already durable on NVMe are not rewritten. No target recomputation. Free GPU arena only after authoritative backing is complete and validated. Worst case (nothing persisted yet) g*n: 16 GiB fp8 at 1M is 0.78 s to host or 4.9 s to NVMe at measured rates. |
| `swap_in` | `checkpoint, expected_revision?` -> resident receipt | Requires free resident slot and compatible key. Allocate capacity, load extents (each in its recorded dtype) and ring state, check cursors and one cheap checksum during the single read (no device readback, no pre-validation pass), then publish resident. No target recomputation for a valid checkpoint. 16 GiB: 0.37 s from pinned host, 2.7 s from NVMe (O_DIRECT) at measured rates. |
| `release_snapshot` | `snapshot_id, expected_revision?` -> receipt | Release one reference. Actual backing (extents, old extent versions, parked tails) is freed only after all snapshot/session/image/transfer references vanish. Current resident state is unaffected. |
| `save_image` | `position=n, name, expected_revision?` -> image_id | Persist the prefix `tokens[:n]` as a **context image**: its immutable full extents, a frozen copy of the partial tail, and the boundary state at n (rings, conv, head input, draft state). Keyed by model key and token hash; extents keep their dtypes. Written once to NVMe (fsync only on an explicit durable save); shared by reference with the session, no GPU copy. Measured at 1M with the earlier full hashing and fsync: 19.3 s (`agent-doc/results/2026-11-23-session-image/long-v2/README.md`). Requires a computed boundary (pending token materialized or excluded). |
| `list_images` | `model_key?, token_prefix_hash?` -> image list | Name, key, length, token hash, extent dtypes, durability and size. |
| `attach_image` | `image_id, expected_revision?` -> receipt | Into an empty (or explicitly reset) session: the session becomes the image's state at its length n, byte-identical to the state that was saved. The image is valid for any kernel build; identity is weights identity + state ABI version + KV dtype/geometry, and verification is one cheap checksum during the single read (`D-2026-11-24-goal-only-constraints.md` item 7). No target recomputation; many sessions may attach one image by reference. Copies extents not GPU-resident (16 GiB from NVMe ≈ 2.7 s derived from the measured rate; measured 33.7 s at 1M with the earlier full verification, against a 986 s prefill) and the boundary state; the first append copies the image's partial tail into a new tail extent. |
| `release_image` | `image_id` -> receipt | Drop the name/reference; bytes freed when no session or snapshot references them. |

Append/generation commit at token boundaries. If cancelled, report the accepted
prefix, revision and any pending token; the next call resumes it. A partially
executed token across 48 visits is never published. Kernels may write only planned
scratch/retained slots whose prior authoritative contents remain available until
commit; overflow must stop before destroying a required rollback boundary.
The manager must preserve old values when a batch would wrap its rings. DSpark's
maximum tentative window (block 8, including anchor and bonus tokens) must fit this
budget or be split; rejected tokens roll back target and draft state alike.
An async-copy handle keeps source state alive until completion.
EOS/stop tokens count as accepted tokens and remain in the log; display code may
hide text without changing state. Changing a committed suffix requires explicit
truncate. Only accepted output consumes `max_new_tokens`; drafts are separate work.

### Generation policy

`Session::generate_default(eng, max_new, stop)` and `inkling-rt gen` sample from the full
native vocabulary at temperature 1.0 with seed 1. The fixed seed preserves the original
CLI seed for explicit temperature sampling and makes ordinary runs reproducible. Set
`--seed N` to draw a different trajectory. The position-keyed sampler uses the absolute
output position in the session log, so restoring a boundary reuses the same random draws
for the same seed and logits. No RNG cursor needs to be saved in an image.

The existing Rust `Session::generate(eng, max_new, sampling, stop)` accepts an explicit
`Sampling::Temperature { t, seed }` or `Sampling::Greedy`. Both Rust and CLI map zero
temperature to cached argmax and reject negative or nonfinite temperatures before changing
state. On the CLI, `--temp T` sets the temperature and `--greedy` explicitly selects argmax.
Use `--greedy` when rerunning older argmax generation or performance controls with a newly
built binary. The teacher-forced scoring path consumes its supplied reference tokens.

## Exact rollback and reconstruction

The windows are independent: R_swa=64 and R_conv=64 are the initial defaults,
retaining W+R_swa local positions (target and draft) and K+R_conv conv-input
positions. Head inputs and draft boundary state cover min(R_swa,R_conv)+1
boundaries. On an uninterrupted lineage at cursor n, direct rollback to
`p >= max(0,n-min(R_swa,R_conv))` is allowed if **all** required positions have
validity tags for that lineage. Changing to a new branch invalidates future tags;
the guarantee does not resurrect overwritten data from an older branch.

For direct rollback, reset logical cursors and use retained head input to rebuild
logits if needed. No transformer tokens are recomputed, and state copies are zero
except copying a shared tail. Output-head recomputation is reported
separately. Advancing the new branch may require preservation before overwriting
positions referenced by snapshots. Advancing generation after a shallow rollback
does not imply the old suffix remains restorable without its snapshot/backing.

For an older target p, first consider the optional sparse-conv tier below when
enabled and validated. Otherwise choose the newest compatible snapshot with cursor
q <= p whose token prefix matches the requested branch. Restore at q, then forward
the known tokens `[q,p)`. If none exists, reset to empty (or attach the longest
matching image) and replay. Existing global KV alone cannot reconstruct
overwritten conv/SWA/draft state or output head input, so do not report an older
full-prefix hit merely because global KV survived. Replay may reuse physical
allocation, but its compute is still charged. Replay is held to the noise
floor.

Global snapshots protect actual bytes, not only a numerical length. Appending
beyond every protected prefix is free of global copies. Full extents are never
written, so only the tail can need preservation: before a truncate, restore or
fork would write into a tail extent that another session, snapshot or image
references, copy that tail (or fail for quota before writing). Extents wholly past
the new cursor are dropped from this branch, or **parked** if still referenced.
The preservation cost of a divergent write is therefore bounded by one tail
extent (E*g bytes, plus E*4 KiB of draft KV), not by g*n; it appears in the
receipt. Where snapshots and parked tails live is a **policy**: on the GPU while
free arena space allows (GPU→GPU 770 GB/s measured: 0.35 ms per 256 MiB), on host
otherwise (22 GB/s measured: 12 ms per 256 MiB). `snapshot-cow` measures the policy
and E against real traces; neither is permission for per-token GPU indirection.

### Optional sparse-conv tier (measure before enabling)

SWA history is much cheaper per position than dense conv history. A candidate is
R_swa=4096, R_conv=64 with a conv checkpoint every C=64 computed positions.
Each checkpoint captures K=3 inputs at every visit (derived 1.828125 MiB),
head input, draft boundary state, cursor and lineage; it does not copy the SWA
ring. To rewind to p, find the newest compatible checkpoint q <= p whose complete
SWA range survives, restore conv/head state at q and global/SWA cursors, then
replay `[q,p)`. With adjacent valid checkpoints covering p, replay is <C tokens.
Checkpoints observe a committed token boundary across all visits.

The ring must cover q, not just p. Near the oldest SWA boundary, its preceding
checkpoint may be too old; fall back to a full snapshot, or allocate C-1 extra
SWA positions to guarantee the full R_swa horizon (another 4.921875 MiB FP8 for
C=64). Invalidate checkpoints on divergent writes; matching position alone is
insufficient. Preserve a shared tail before replay.

4096 extra FP8 SWA positions cost 320 MiB; 64 conv checkpoints cost 117 MiB.
Endpoint coverage can require 65 checkpoints (118.828125 MiB), plus retained dense
conv history and metadata. This is below 4096 dense conv positions (2496 MiB),
but use exact count/quota arithmetic rather than an approximate allocator budget.

Conv is FIR, but its inputs at a visit depend on lower-layer conv outputs at the
same position. Those need their preceding three inputs; tracing the dependency
without checkpoints recurses to the beginning. Global KV plus the last few tokens
does not remove this dependency. A checkpoint contains all visits' conv streams.

Before enabling this tier, `kv-manager` must show replayed K/V, ring state and
logits within the noise floor of the original state. `kv-manager` must also measure 1..63-token replay latency
at long contexts and checkpoint cost. `unknown-kv-4bit-quality` may investigate FP8
conv storage separately; this quality-changing approximation is disabled here.
Dense R_conv=64 remains default until the noise-floor and latency checks pass.

## Native and stateless-compatible input

Native callers send only tokens to append. Prompt renderers are outside the core.
For full-history compatibility, the adapter renders exactly once to token vector
P and uses the observed revision to compute L = LCP(current token log, P).

1. If the computation key changed, select a new session or explicitly reset; no
   previous computed prefix is reused. Tokenizer/template/tool/effort changes are
   handled by comparing actual rendered tokens, not heuristics about message roles.
2. Let c = min(L, n). If a pending generated token also matches P, it remains a
   token match but still needs its forward pass. Do not count it as reused KV.
3. If required state at c survives the current rings, truncate to c without
   transformer recomputation. Else restore the newest compatible snapshot at q <= c;
   else the longest matching context image; else q=0. Preserve a shared tail
   before divergent writes.
4. Forward P[q:] from restored cursor q. Charge `[q,c)` to replay of unchanged
   tokens and `[c,len(P))` to new/materialized tokens. A matching pending token is
   explicitly included in the latter count. Produce generation only after this
   operation reaches a coherent committed boundary.

If P is exactly the existing prompt or a shorter prefix, no suffix is fabricated.
If P equals the token log ending in one pending token, exactly one token forward
materializes it. For an effort/tool edit, L can be small but need not be zero:
unchanged tool/system prefixes can survive.

**The common case (assumed; no universal client rule is established,
`agent-doc/open-questions.md` Q3).** When a chat client resends history *without*
the previous turn's reasoning, L ends at the start of the previous assistant message: everything the
model generated last turn is re-prefilled as rendered text. The automatic
**pre-generation snapshot** is exactly at that boundary, so it is the hot path —
restore it and forward the re-rendered assistant message plus the new user turn.
See `agent-doc/results/2026-11-23-chat-template-reasoning/README.md` for measured
CPU token examples; re-rendered assistant text is not assumed token-identical.

**Echo recognition** (the main Phase 1 saving; **off** until measured in
`multiturn-prefill-eval`, then default-on if replies stay near the floor —
`D-2026-11-24-goal-only-constraints.md` item 18). If an incoming assistant
message's visible content equals what this session generated for that turn, keep
the session's own token log, including its reasoning, instead of the re-rendered
tokens: zero re-prefill of that turn. This changes what the model conditions on
(it sees reasoning the client dropped), so it is behavior-affecting: every receipt
that used it says so (`echo_recognized`), and it needs a quality check before any
default change, owned by `multiturn-prefill-eval`. Truncating/replaying is charged
honestly even when an API client labels its request as a continuation.

## Receipts and errors

Return `session_id, revision, model_key, residency, token_log_len, computed_len,
pending_token_count, finish_reason`. For compatibility calls also return
`token_lcp, restore_position, restore_source (ring|snapshot|image|empty),
reused_computed_tokens, replayed_tokens, newly_computed_tokens, echo_recognized`.
`reused_computed_tokens=restore_position`; distinguish
tokens computed before the call from those restored without forward computation.
Record target-prefill/decode tokens, draft proposed/accepted/rejected tokens,
output-head-only recomputations, state-copy bytes by GPU/host/NVMe direction
(tail copy-on-write separately), the dtypes of the extents read,
TTFT and wall time. Never report matching token count as compute saved when replay
was required. Copy byte counts measure real movement; shared references cost zero
until materialized. Native operations without a full-history diff use null LCP.

Typed errors: `REVISION_CONFLICT`, `NOT_RESIDENT`, `BUSY`, `CAPACITY_EXCEEDED`,
`SNAPSHOT_NOT_FOUND`, `IMAGE_NOT_FOUND`, `INCOMPATIBLE_STATE`,
`BACKING_QUOTA_EXCEEDED`, `CORRUPT_CHECKPOINT`, `DEVICE_STATE_INVALID`. A failed
validation leaves state unchanged. A cancelled computation returns a receipt for
its committed prefix; an unrecoverable device failure does not pretend to preserve
that GPU state.

## Memory budget and policy

Values are **derived** from model config and state formulas unless marked
measured; the reference forward fixes semantics, not our layout, and vLLM's padded
buffers are not our ABI.
Let g=16384 (FP8) or 32768 (BF16) bytes per global token,
s=81920 (FP8) or 163840 (BF16) bytes per local-history position, and
c=48*(1024+1024+2304+2304)*2=638976 bytes per conv-history position. Draft KV is
bf16: 4096 bytes per token for its global layer, 8192 bytes per local-history
position for its two local layers (provisional until `dspark-spec-decode`). Below,
R is shorthand for R_swa=R_conv, not a requirement that the settings remain coupled.

| Quantity | FP8 KV, bf16 conv | BF16 KV, bf16 conv |
|---|---:|---:|
| Minimal local+conv snapshot S, excluding tiny metadata | 80 + 1.828125 = 81.828125 MiB | 160 + 1.828125 = 161.828125 MiB |
| Resident local+conv at R=64 | 85 + 40.828125 = 125.828125 MiB | 170 + 40.828125 = 210.828125 MiB |
| Resident local+conv at R=4096 | 400 + 2497.828125 = 2897.828125 MiB | 800 + 2497.828125 = 3297.828125 MiB |
| Global prefix at 262144 tokens | 4 GiB | 8 GiB |
| Global prefix at 1048576 tokens | 16 GiB | 32 GiB |
| One extent, E = 4096 / 8192 / 16384 (= tail CoW bound) | 64 / 128 / 256 MiB | 128 / 256 / 512 MiB |
| DSpark draft local KV: snapshot / resident R=64 / R=4096 | 8 / 8.5 / 40 MiB | same (bf16) |
| DSpark draft global KV at 262144 / 1048576 tokens | 1 / 4 GiB | same (bf16) |

At provisional bf16 head width 2304, R+1=65 head inputs add 292.5 KiB; one snapshot
adds 4.5 KiB plus token/RNG/cursor metadata. A 1M-token int32 log is 4 MiB on host.
The draft's 4 GiB at 1M is not in the 1M budget of `architecture.md` §5; with the
draft on, the gap there grows by that much (flagged for `context-1m`). Draft weights,
alignment, execution scratch and allocation slack must be budgeted separately; no
inferred capacity claim follows from this table.

R_swa=R_conv=64 is kept; no tuning task (`D-2026-11-24-goal-only-constraints.md` item 16). It covers small speculative
windows while turn-boundary snapshots handle long regeneration. R=4096 adds
2.4375 GiB conv history alone: the earlier directional note calling this negligible
is not supported by current arithmetic. The snapshot policy creates a pre-generation
boundary (materialize a pending token first) and a post-generation boundary; retain
the newest two automatic snapshots subject to an explicit quota. Explicit
user snapshots/forks are pinned until released. Drop the oldest unpinned automatic
snapshot if necessary; if that is insufficient, report quota failure, never discard
an explicitly protected branch. Retention and placement (GPU/host) are configurable
and measured by `snapshot-cow`. Reserve both automatic boundary snapshots before
generation starts, so the expected post-generation snapshot cannot fail for quota
after output has been published.

Swap preserves the whole current state by default, including rollback history and
draft state. With `preserve_rollback=false`, persist only minimal local/conv/draft
state and report the reduced direct-rollback horizon after restore. Snapshot/branch
archives and images that outlive the active context remain separately
reference-counted. Full extents are written to NVMe once (in idle time) and then
only referenced, so a swap-out of a long session moves mostly the tail and rings.
NVMe files use versioned manifests that list each extent with its dtype, version,
length and checksum, plus the model fingerprint, with an atomic final manifest
publication; files live only inside the workspace. The checksum is a cheap one,
checked once during the single read on load; fsync happens only on an explicit
durable save, and only then is a checkpoint acknowledged durable. Background work may prepare copies but cannot mutate foreground state or
race its commit boundary.

## Validation owners

- `kv-manager`: extents (plane-major, dtype per extent), tail CoW, rings and measured
  bytes; ring wrap and rollback at 0/1/K/W/R/E/capacity boundaries, multi-token
  prefill overflow, cancellation; head-input shape against the reference forward;
  noise-floor agreement of replay, chunked prefill and single-token decode; byte
  equality of what the manager stores and returns.
- `snapshot-cow`: compare restore/fork/overwrite against the saved state byte for
  byte, and against full replay at the floor;
  preservation of snapshots beyond a truncated cursor; snapshot copy time/bytes;
  snapshot/parked-tail placement policy; auto-retention from actual multi-turn traces
  (E = 4096 and R = 64 are settled).
- `dspark-spec-decode`: draft KV/ring/recurrent-state layout, rejected-state
  rollback of target and draft, tentative-window bound and RNG semantics. Same seed
  alone does not guarantee identical samples across different algorithms/backends;
  greedy correctness is separately tested.
- `session-swap`: exact round-trip output, host/NVMe throughput, quota/partial-write
  recovery, fingerprint rejection, manifests with per-extent dtype, images, and all
  outstanding prefix references.
- `multiturn-prefill-eval`: verify receipt counters against actual forwards for
  append, pending token, divergence in ring, snapshot fallback and full replay;
  the quality check that gates echo recognition.
- `unknown-kv-4bit-quality` / `tiered-kv`: precision demotion creates new extent
  versions; snapshots may pin old ones. Phase 1 never silently changes KV precision
  when snapshotting/restoring.
