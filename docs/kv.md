# Resident state manager (kv-manager): layout and interface

> Design document carried over from development. It cites task names and `agent-doc/...` paths of the private
> development log, and paths under `serving-engine/` that are now at the repository root. Numbers in it are from the date
> they were written; current numbers are in the README and in OPTIMIZATIONS.md.

Status: **accepted as the interface** (fable-main review, 2026-11-23, additions A–E folded in).
Implemented by opus-rt (task `kv-manager`) in `serving-engine/runtime`: `src/kv.rs` (manager),
`src/arena.rs` (elastic boundary), `src/mem.rs` (memory backends), `kernels/state_kernels.cu`.
Below `session.md` (accepted), inside the arena of `architecture.md` §3–§4. Where this document and
`architecture.md` differ, `architecture.md` wins; on session semantics, `session.md` wins.

Numbers are **derived** from `00-model-facts.md` unless marked **measured**
(`agent-doc/results/2026-11-23-kv-manager/`).

## 1. What the manager owns

One resident session at a time (batch size one). Its computed state is a list of **state kinds**;
each kind is data — a global log spec and a list of ring specs — not a code path:

| Kind | Global log | Rings |
|---|---|---|
| `target` | 8 streams (visits 5, 11, 17, 23, 29, 35, 41, 47) × K, V; row 8 × 128; fp8 or bf16 per extent | `swa`: 80 streams (40 local visits × K, V), keep W = 1024, extra R_swa · `conv`: 192 streams (48 visits × k, v, attn, mlp inputs; 1024 / 1024 / 2304 / 2304 bf16), keep 3, extra R_conv · `head`: 1 stream (2304 bf16), keep 1, extra min(R_swa, R_conv) |
| `draft` (DSpark; layout provisional, owned by `dspark-spec-decode`) | 1 stream × K, V, bf16 | `draft-swa`: 4 streams, keep 1024, extra R_swa · `draft-state`: recurrent state |

`KvConfig::target(..)` and `.with_draft(..)` build these; adding a kind adds a table and rings,
nothing else. The manager also owns the computed length n, the per-slot tags, the extent references
and their claims. It does not own the token log, sampling, receipts or the snapshot policy (session
layer), the kernels, or the expert ranking (a callback, §6).

**Positions before 0 are never read.** Kernels mask them (a conv tap before position 0 is zero, an
attention window starts at 0); the manager makes no promise about the bytes of those slots.

## 2. Global KV: extents

**Extent** = E consecutive positions of all global streams of one kind. E is a per-process
constant, so position p lives in extent `p / E`, row `p % E` — no per-token table.

```
extent      = [ stream 0: K plane | V plane ] ... [ stream S-1: K | V ]      (plane-major)
plane       = [E positions][8 KV heads][128]                                (position-major rows)
row_bytes   = 1024 * elem;  plane_bytes = E * row_bytes;  extent_bytes = S * 2 * plane_bytes
address(s, kv, p) = extent[p / E] + (2s + kv) * plane_bytes + (p % E) * row_bytes
```

Position-major is decided (review): every query scans all 8 KV heads of a stream (24 query heads over
8 KV heads), so a head is never read alone; a K plane is one linear stream and a chunk append one
contiguous block per plane.

Per extent (`struct Extent`): `id` (never reused), `supersedes` (the id this is a new version of:
copy-on-write now, demotion later), dtype (fp8 = 1 B, bf16 = 2 B; 4-bit later), stream count S
(8 now; fewer if cross-pass sharing is admitted), E, its KV units, `state` ∈ {Open, Full, Durable},
and the **claims** of its holders.

**Allocation.** The KV side of the elastic region is carved in units of the smallest extent any kind
can open (with the draft: E × 4 KiB; without: one fp8 target extent). A target fp8 extent is 4 such
units, bf16 8, a draft extent 1; runs are aligned to their size.

**Ownership and claims.** An extent is shared by `Arc`; each holder — the resident session, every
snapshot, every fork, a background reader, later a context image — holds a `Held` that records how
many rows it relies on (E for full extents, n − start for a tail). Dropping a `Held` withdraws the
claim; the last reference frees the units. An extent no session uses but a snapshot still holds is
*parked*: nothing to do, it simply stays allocated.

**The write rule.** Writing rows `[a, ...)` of an extent in place is allowed iff no *other* holder
claims more than a rows, and the extent is not Durable. Otherwise the writer first copies rows
`[0, a)` of every plane into a new extent (`supersedes` = old id) and replaces its reference. So:
appending past every protected prefix never copies (the first writer at a shared frontier writes in
place; the second must copy); a full extent is never written while anyone else holds it; the only copy
is one tail, only after a divergent write (truncate / restore / fork); a durable extent's bytes never
change under its file. Truncating back into a Full extent that only the session holds reopens it.

**Background-read hook.** `read_full_extent(kind, i)` returns an `ExtentReader` for a Full (or
Durable) extent: a reference with a full claim, its location and size. While it lives the foreground
keeps appending elsewhere without copies, and any divergent write into that extent copies first —
the reader's bytes cannot change (tested). Persistence and demotion use this; neither is implemented.

**Kernel view: one device table per kind, at a fixed arena address.** CUDA graphs keep their
argument values, so kernels read the table, and the host rewrites it (a small host-to-device copy at
each state change) instead of re-instantiating graphs:

```c
struct KindTable {                // region "kv table [kind]"
  uint32_t len;                   // valid rows [0, len) (len = n + T during an append)
  uint32_t E;
  uint32_t n_extents;
  uint32_t streams;               // S (0 if the kind has no global log)
  struct { uint64_t base; uint32_t cap, keep; } ring[R];   // per ring of the kind, in spec order
  uint64_t extent[MAX_EXTENTS];   // base address of extent i, MAX_EXTENTS = capacity / E
  uint8_t  dtype[MAX_EXTENTS];    // 0 = fp8 e4m3, 1 = bf16
};
```

## 3. Rings

A ring has `cap = keep + extra` slots per stream; position p lives in slot `p % cap`. One fixed
region per ring, streams back to back: `[stream][cap][row]`, rows in the same format as an extent
plane. The ring dtype is per session.

| Ring | keep | extra (default) | cap | Bytes fp8 / bf16 |
|---|---:|---:|---:|---:|
| `swa` | 1024 | R_swa = 64 | 1088 | 85 / 170 MiB |
| `conv` | 3 | R_conv = 64 | 67 | 40.8 MiB (bf16 always) |
| `head` | 1 | 64 | 65 | 0.29 MiB |

**Tags.** Each slot has a host-side tag (position, epoch). `epoch` increases with every operation
that can make a position mean something new (truncate, restore, reset). The state at a boundary q is
present iff every slot of `[q − keep, q)` (clamped at 0) is tagged with its position; a snapshot can be
restored without copying iff, in addition, every such tag's epoch is ≤ the snapshot's.

**The wrap rule (cancellation and the rollback horizon).** Writing position x overwrites x − cap;
the state at n needs `[n − keep, n)`; so an append of T rows may write in place iff **T ≤ extra**.
- T ≤ extra (decode, DSpark verify blocks): kernels write straight into the slots
  (`ring_write_loc`); `begin_append` already drops the tags of the slots that will be overwritten,
  so a cancelled append never claims history it destroyed.
- T > extra (prefill chunks): kernels keep the chunk's ring rows in the step's own buffer (the
  **chunk staging**, sized by the start-up parameter T_max; the attention of the chunk reads ring +
  staging) and `commit` copies the last `min(T, cap)` rows of each stream into the ring.
The rollback horizon therefore never depends on the prefill chunk size. Staging bytes for the 40
local K/V streams: T_max × 80 KiB fp8 (40 MiB at 512, 160 MiB at 2048), double in bf16.

## 4. Operations

All at token boundaries; none recomputes a transformer token. Errors: `Busy` (an append is open),
`CapacityExceeded`, `TooLong` (T > T_max), `NeedsReplay{position}`, `Resource`.

| Call | Global log | Rings | Bytes moved |
|---|---|---|---|
| `begin_append(T, policy)` → plan | copy the tail if the write rule says so; open extents for `[n, n+T)` (the elastic boundary may move, §6); table len = n + T | in place (T ≤ extra) or staged per ring; drop tags of slots about to be overwritten | tail copy only |
| `commit(staged)` | n += T; claims updated; extents that reached E rows become Full | staged rows → slots; tags (x, epoch) | ≤ cap rows per stream |
| `cancel()` | extents opened by the plan are released | none (in-place slots lost their tags already) | 0 |
| `truncate(p)` | extents wholly ≥ p dropped (or parked); tail claim = p − start | if any slot of `[p − keep, p)` lacks its tag: `NeedsReplay`; else tags ≥ p dropped, epoch++ | 0 |
| `snapshot(placement)` | every extent shared, claimed up to n | copy rows `[n − keep, n)` of every ring (S = 81.8 MiB fp8 / 161.8 MiB bf16 for the target) to GPU units or pinned host | S |
| `restore(s)` | the session's references := s's | no copy if the tags prove the window survived; else copy S back, other tags dropped | 0 or S |
| `fork(s)` | a new holder of s's extents | shares s's ring copy | 0 |
| drop a snapshot / fork | claims withdrawn; units freed with the last reference | ring copy freed with the last reference | 0 |
| `read_full_extent(k, i)` | reference with a full claim | — | 0 |
| `reset()` | all references dropped | rings zeroed, tags dropped | ring bytes (zeroing) |

## 5. Snapshot placement

`Placement::Gpu` takes KV units from the elastic region (so snapshots compete with context and
experts for the same bytes); `Placement::Host` takes a block of the pinned host region fixed at start.
Both are implemented and timed; the policy is `snapshot-cow`'s.

## 6. The elastic boundary

```
| fixed regions | expert slots (4.27 MiB units, bottom up) ->   free   <- KV units (top down) |
```

`Elastic::alloc_kv(units, align, policy)` takes the free aligned run closest to the top; if none
exists it moves the boundary down. Slots in the way are handled in two steps: (1) while the slots
above the new boundary cannot all be placed in free units below it, the **policy callback**
(`EvictionPolicy::choose_victims(units, resident)`) names resident experts to evict — any of them,
not necessarily the ones in the way; (2) the slots still in the way are **relocated** below the
boundary. The result (`BoundaryMove { evicted, relocated }`) tells the caller to copy each relocated
slot's 4.27 MiB and rewrite the slot-table entries of evicted and relocated experts, stream-ordered
before the next step. A failed call changes nothing. `release_free_kv()` moves the boundary back up
over free units; the residency policy may then refill slots. Nothing is allocated from the driver
after start.

An MXFP8 expert (8,211,456 B = 1.833 units) takes two aligned units: 8.3% of those bytes are wasted,
about 325 MiB while all four MXFP8 layers are resident (derived: 8.3% of 3.92 GiB). A known cost: eviction
is per-expert recency (`architecture.md` §3), so these experts are not necessarily the first to leave; fix
with size-class slots when memory at 1M needs it
(`agent-doc/decisions/D-2026-11-24-goal-only-constraints.md` item 19).

## 7. Tiles of the current kernels (descriptive) and the extent size

Descriptive, not a requirement (`agent-doc/decisions/D-2026-11-24-drop-batch-invariance.md`): a kernel
may use another tiling if whole-step time improves and the noise-floor checks pass. In the current
attention kernels the reduction over key positions runs in **fixed absolute tiles**: tile t covers positions
`[t·T, (t+1)·T)`, tiles are combined in increasing t, positions inside a tile in increasing order, and a
window that starts or ends inside a tile uses the same partial tile in every path.

- **Global streams**: the order is the one of the measured kernel (task
  `kernel-global-attention`, `serving-engine/experiments/kernel_attention/attn_kernels.cu`;
  described in `canonical-order.md`): chunks of 1024 absolute positions, each split
  into 4 fixed sub-ranges walked in 16-key steps with an online softmax, sub-ranges merged in order,
  chunks folded in fixed groups of 32 in increasing order. It needs only 16 | E, so E = 4096 stays.
  (An earlier draft of this section said "Ta = 256"; the kernel's order replaces it.) The engine's
  fast mode calls that kernel; its exact mode reduces in fp64 and is order-independent (frozen as it is; no fp64 twin for new kernels).
- **Local window**: the current kernel uses tile Tl with **Tl | 1024 and Tl | cap** (cap = 1024 + R_swa). With Tl = 64 and
  R_swa = 64, cap = 1088 = 17 × 64: a tile never straddles the ring's wrap, and the decode path (all
  keys in ring slots) and the prefill path (older keys in the ring, the chunk's keys in staging) read
  the same bytes in the same order. `KvConfig::validate` still rejects rings whose keep or cap is not a
  multiple of their tile; that check is not a design rule and is removed when a kernel wants another
  tiling (`D-2026-11-24-goal-only-constraints.md` item 16).
- **Tested** (`kv-roundtrip`, `attn_probe` kernel): the same query rows computed through ring +
  staging before commit and through the ring after commit give identical bits; a global query through
  the extent table and through a contiguous copy of the same stream gives identical bits.

**Current choice**: E = 4096 (16 | E for the global kernel's order), Tl = 64 for the local window (§8); the two are not a required coupling.

## 8. Memory and the recommended parameters

**Measured** (`agent-doc/results/2026-11-23-kv-manager/`, quiet slot, fp8, R = 64):

| | E = 4096 | E = 8192 | E = 16384 |
|---|---:|---:|---:|
| Global KV per token (long context) | 16.0 KiB | 16.0 KiB | 16.0 KiB |
| Partial-tail waste, at most | 64 MiB | 128 MiB | 256 MiB |
| Tail copy-on-write (E − 2 rows) | 0.06 ms | 0.19 ms | 0.37 ms |
| Snapshot / restore, ring state to / from GPU units | 0.13 / 0.12 ms | same | same |
| Snapshot / restore, to / from pinned host | 3.9 / 2.3 ms | same | same |
| Table entries at 1M tokens | 256 | 128 | 64 |
| Elastic step (experts per extent) | 15 | 30 | 60 |

Fixed bytes: rings + tables 126 MiB (fp8) / 211 MiB (bf16), plus the step's chunk staging (40 / 160 MiB
at T_max = 512 / 2048, fp8) — against vLLM's measured 3489 MiB fixed conv/SWA reservation.

**Current choice: E = 4096, global order of kernel-global-attention (chunk 1024), Tl = 64, R_swa = R_conv = 64 (kept, no tuning task), T_max = 512 to start.** All costs are
small at every E; the smaller E wins on granularity (boundary steps, tail waste, snapshot units).

**Largest context** (measured free memory 30869 MiB of a fresh context; weights, rings, scratch,
staging and slots planned by the real layout; E = 4096): fp8 KV **823k tokens with all experts
resident, 1.10M with the MXFP8 coda on the host**; bf16 405k / 545k. The DSpark draft's own KV
(4 KiB/token, 4 GiB at 1M) and large-chunk activations are not included.
