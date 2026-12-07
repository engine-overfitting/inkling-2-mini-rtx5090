# Inkling 2 Mini on one RTX 5090

A serving engine written for exactly one model on exactly one card: **Inkling 2 Mini** (a looped MoE: 24 physical
layers visited 48 times, 128 experts with top-8 routing) on a single **RTX 5090 (32 GB)**, for a single local user,
with a usable **1M-token context** and almost no loss in reply quality.

This is the first project of [Engine Overfitting](https://github.com/engine-overfitting): take one model and one piece
of hardware, and fit the engine to that pair as tightly as the bytes, the bandwidth and the kernels allow, instead of
serving every model on every device through one general runtime. Nothing here is inherited from an existing engine:
the process, the memory layout, the on-disk formats and every kernel were derived from this model's structure and
measured on this card.

- One process, one CUDA context, one preallocated arena. No third-party crates, no CUDA runtime, no JIT at start:
  the device code is compiled ahead of time by `nvcc` for `sm_120a` and embedded in the binary.
- The unit of state is a **session** (token log, global KV, sliding-window KV, conv state) that stays resident on the
  GPU. A request is a diff against it, so nothing is prefilled twice. Batch size is one by design.
- 1M tokens fit beside the 18.8 GiB of weights: keys and values stay FP8 for the whole session. Past 700,000 rows
  the far ones are kept in a lossless packed format (same tokens out, fewer bytes on the card), and what still does
  not fit is covered by reading the coldest experts from pinned host memory.
- Speculative decoding with **exact** verification: a drafter proposes a few tokens, one multi-row step of the real
  model verifies them, and the output distribution is the model's own. Two drafters (DFlash 2, the default, and the
  checkpoint's own DSpark head) plus a copy proposal that reuses text already in the session.

## Where it stands (measured on this card)

Single sequence, T = 1. The default configuration: FP8 keys and values for the whole session (losslessly packed
at long context), BF16 attention projections, FP8 output layer, DFlash 2 as the drafter with copy proposals, every
proposed token verified exactly. Each number is the first reply from a freshly restored session, so nothing can be
copied from an earlier answer to the same prompt; three seeds × eight kinds of English text.

| kind of text | ~4k | ~240k | ~966k | ~1.046M |
|---|---:|---:|---:|---:|
| chat | 318.9 | 237.3 | 132.2 | 122.0 |
| prose | 347.8 | 257.0 | 142.5 | 118.3 |
| code | 369.3 | 283.0 | 161.7 | 127.3 |
| summarize | 352.2 | 299.4 | 199.7 | 132.9 |
| reasoning | 409.1 | 328.0 | 206.6 | 181.6 |
| quote | 451.3 | 318.9 | 204.5 | 154.5 |
| extract | 495.3 | 484.9 | 232.6 | 191.2 |
| edit | 750.1 | 666.4 | 316.6 | 321.2 |
| **balanced** (equal tokens per kind) | **408.8** | **323.5** | **186.2** | **152.8** |
| time to first token | 521 ms | 311 ms | 1,113 ms | 1,275 ms |

tok/s per kind is all tokens divided by all decode time over the three seeds. Quote, extract, edit and summarize
replies repeat text that is already in the session, so much of them is proposed by copying; that is why they are
faster. The balanced row is the speed of a workload with the same number of tokens from each kind. The draft width
is chosen by context length: 3 below 700,000 rows, 5 at or above (`--width N` overrides it). Run-to-run spread at the
two long contexts is several percent.

**Against vLLM** on the same inputs: the same checkpoint on the same card, vLLM with its own DSpark speculative
decoding, three seeds, the four kinds both were run on (this engine / vLLM):

| kind of text | ~4k | ~240k |
|---|---:|---:|
| chat | 286.0 / 211.2 | 249.4 / 153.6 |
| prose | 315.9 / 264.6 | 295.7 / 223.1 |
| code | 376.4 / 269.2 | 306.0 / 230.5 |
| reasoning | 408.4 / 308.5 | 292.6 / 238.8 |
| **balanced** over these four | **339.9 / 258.6** | **284.1 / 204.9** |

vLLM does not fit at ~1M tokens on this card. Its numbers are the best we could achieve locally; expert tuning may do
better. This comparison was run on a slightly earlier build, so its engine column differs a little from the table above.

- The maximum context is 1,048,576 tokens, with the drafter loaded.
- Replies that repeat text from the session (quoting, extracting, editing code) are the fastest, because copied
  tokens are verified 16 rows at a time.
- Prefill: 262k tokens in 32.0 s, 1,048,000 tokens in 247.4 s.
- Process start to ready: about 2 s (warm page cache).
- Quality: the KV and the projections are exact, and the packed format returns the same tokens as with it off. The
  FP8 output layer is the one approximation in the default: at ~950k tokens it adds **0.009x** the noise floor in KL
  of the next-token distribution (the floor is what a one-ulp perturbation of the embeddings produces; two correct
  implementations never agree better than 1.0x). `--target-head bf16` removes it.

How these numbers were taken, what each optimization contributed and what was tried and rejected:
[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md).

## How a speculative round picks its proposal

Every round makes the same check from scratch; the only thing carried over is whether the previous round was a fully
accepted copy.

```mermaid
flowchart TD
    S([Round starts]) --> M{"Tail of the session log repeats an earlier place (>= 8 tokens)<br/>and more tokens follow it there than the drafter would propose?"}
    M -- no --> D["DFlash 2 drafts a chain of 3<br/>(5 at or above 700,000 rows of context)"]
    M -- yes --> K{"Previous round was a copy from the same place,<br/>fully accepted, and >= 15 tokens are left to copy?"}
    K -- no --> C7["Copy up to 7 tokens<br/>8 verify rows"]
    K -- yes --> C15["Copy 15 tokens<br/>16 verify rows"]
    D --> V["The model verifies every proposed position<br/>(exact accept / reject, one multi-row step)"]
    C7 --> V
    C15 --> V
    V --> S
```

- The session log is everything in the session: the prompt, attached documents and all text generated so far. The
  copy check does not depend on how the drafter did in earlier rounds.
- A copy is 7 tokens by default. It is 15 only right after a copy round whose whole chain was accepted, continuing
  from the same source; a chain of 9 – 14 is cut to 7, because a verify step of 9 – 15 rows costs nearly as much as
  one of 16. Any rejection ends the streak.
- Whichever branch proposes, the model verifies every position with the same exact rule, so the output distribution
  does not change. A wrong copy only wastes that round's rows.
- The numbers shown are the defaults (`--copy`, `--copy-k`, `--copy-streak`, `--width`); the code is
  `Copier::propose` in `runtime/src/spec_loop.rs` and `Streak` in `runtime/src/copy_prop.rs`.

## Run it

Requirements: an RTX 5090, a recent NVIDIA driver, the CUDA 13.0 toolkit (`nvcc`), `rustup` (the toolchain is pinned
in `runtime/rust-toolchain.toml`), Python >= 3.11, 32 GB or more of host memory (near 1M tokens the engine pins about 15 GiB of it), and the
[Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on disk.

```bash
export INKLING_SNAPSHOT=/path/to/Inkling-2-Mini      # optional: defaults to the Hugging Face cache
export CUDA_HOME=/usr/local/cuda-13.0                # optional: this is the default
bash scripts/setup.sh                                # build, Python venv, DSpark folded readout (one time)
```

```bash
bash chat/cli.sh                                     # terminal chat
```

```bash
bash chat/run.sh                                     # desktop window (PySide6) with live tok/s and acceptance panels
```

- The engine preallocates a ~30 GiB arena, so close other GPU applications first. On a desktop the compositor and a
  browser usually hold 0.75 – 1 GiB; the engine shrinks its arena if less is free.
- The default drafter is DFlash 2, a third-party model
  ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) that nothing here downloads:
  put its `model.safetensors` at `weights/dflash2/` (or point `CHAT_DFLASH2` at it). Without that file the chat
  scripts start the engine with DSpark, from the checkpoint's own `mtp.safetensors`, and say so.
- `--drafter dflash2|dspark|alternate|none` and `--width N` choose the drafter and chain width; `--copy 0` turns the
  copy proposal off. Replies do not depend on these switches, only the speed does.
- `--target-head bf16` uses the original output layer. `--fast-kv` stores far values as 4-bit NVFP4 under memory
  pressure instead of the lossless packed format; it is lossy (1.21 – 1.24x the noise floor).
- A long session image mounted for the first time is served unpacked while a background thread writes its packed
  sidecar (about 100 s and 13.8 GB of disk for ~950k tokens); later mounts use it. `INKLING_JOINT_FP8=0` turns the
  packed format off.
- Benchmarks: `target/release/examples/dspark_loop --help` (decode, with and without speculation) and
  `verify_rows` (cost of a verify step by row count). Start GPU jobs through `scripts/gpu-run`, see below.
- More: [chat/README.md](chat/README.md).

### A warning about load

This engine runs the card at its power cap for long stretches. During development the card fell off the PCIe bus
three times. `scripts/gpu-run` is the lock and cool-down guard every job here was started through; the chat scripts
use it. Some kernel variants that remain in the source for the record are known to be unsafe on our card and are
never selected by default. Read [AGENTS.md](AGENTS.md#gpu-safety) before running anything other than the chat.

## What is in the repository

| path | what |
|---|---|
| `runtime/` | The engine (Rust, hand-bound CUDA driver API). `src/` the process: arena, loader, session, KV manager, forward, speculative loop. `kernels/` the device code (CUDA C++; `kernels/ext/` holds kernels that grew out of individual experiments). `examples/` the chat server and the benchmark programs. |
| `chat/` | Chat window and command-line chat: tokenizer, chat template, acceptance tracker. They talk to `chat_server` over a pipe. |
| `tools/` | `fold_readout.py` (derives DSpark's folded readout from the checkpoint), `gpuprof/` (the kernel-level GPU profiler built for this work). |
| `scripts/` | `env.sh`, `setup.sh`, `gpu-run`. |
| `docs/` | [architecture.md](docs/architecture.md) (the design and the reasoning from the model's structure), [session.md](docs/session.md), [kv.md](docs/kv.md), [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md). |
| `AGENTS.md` | How this was developed: the working rules, the measurement techniques, the safety limits. For humans and coding agents alike. |

Comments and documents cite task names and `agent-doc/...` paths. Those belong to the private development log this
repository was extracted from; the conclusions that matter are in `docs/`.

## Status

Working for daily use on the one machine it was built on. Not yet done: vision and audio inputs, sampling other than
T = 1 under speculation (the engine falls back to plain decoding), saving sessions to disk from the chat. The code
assumes this exact checkpoint and `sm_120a`; it will not run on another card or model without work, which is the
point. Other model and hardware pairs will get their own repositories under the same organization.

## Provenance of borrowed parts

- `chat/inkling_encoding.py` is an unmodified file of [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0); its
  header says so. It is the only code copied from another project.
- The forward pass and the DSpark draft follow the model as defined by the checkpoint and by vLLM's reference
  implementation of it; they are independent implementations (see the notes at the top of `runtime/src/fwd.rs` and
  `runtime/src/dspark_context.rs`).
- The DFlash 2 drafter is a model by incoai ([Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2),
  Apache-2.0). Its forward here was written from the published weights and configuration; the weights are not included.
- `tools/gpuprof` uses NVIDIA's CUPTI library, which comes with the CUDA toolkit.

## License

Apache-2.0, see [LICENSE](LICENSE). `chat/inkling_encoding.py` is from the vLLM project (Apache-2.0).
