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
- 1M tokens fit beside the 18.8 GiB of weights because far-away KV is stored at lower precision (FP8 keys, 4-bit
  NVFP4 values) and, only when the next allocation would otherwise fail, the coldest experts are read from host memory.
- Speculative decoding with **exact** verification: a drafter proposes a few tokens, one multi-row step of the real
  model verifies them, and the output distribution is the model's own. Two drafters (the checkpoint's DSpark head and,
  optionally, DFlash 2) plus a copy proposal that reuses text already in the session.

## Where it stands (measured on this card)

Single sequence, T = 1, tok/s. "Plain" is without speculation. The speculative columns are ranges over four kinds of
English text (chat is the slowest, code or reasoning the fastest), three seeds, best of chain width 3 / 5 per kind.
vLLM is the same checkpoint on the same card; its speculative column is vLLM's own DSpark.

| context | plain | + DSpark | + DFlash 2 | vLLM plain | vLLM + DSpark |
|---|---:|---:|---:|---:|---:|
| 4k | 241.1 | 310.7 – 411.7 | 319.6 – 439.1 | 172.0 | 212.6 – 308.3 |
| 32k | 218.7 | 266.4 – 382.7 | 317.3 – 437.0 | 166.7 | 197.3 – 305.3 |
| 240k | 155.9 | 226.1 – 278.6 | 269.0 – 346.1 | 121.4 | 153.5 – 253.2 |
| ~966k | 87.2 | 139.2 – 204.2 | 161.4 – 252.3 | does not fit | does not fit |

- At ~1.04M tokens in the chat with both drafters loaded: plain 79.5 – 81.2, DSpark 142.6 – 146.8, DFlash 2
  171.3 – 174.0 tok/s. The maximum context is 1,048,576 tokens with or without a drafter.
- Replies that repeat text from the session (quoting, extracting, editing code) are faster still, because copied
  tokens are verified 16 rows at a time: code-edit answers reach about 1,000 tok/s at ~3k of context.
- Prefill: 262k tokens in 32.0 s, 1,048,000 tokens in 247.4 s.
- Process start to ready: 2.35 s with both drafters, 1.99 s with none (warm page cache).
- Quality at ~950k tokens, as KL of the next-token distribution relative to the noise floor (what a one-ulp
  perturbation of the embeddings produces; two correct implementations never agree better than 1.0x): the default
  far format (FP8 K + NVFP4 V) is **1.21 – 1.24x**; an opt-in all-FP8 mode is at the floor and 13 – 17 % slower with
  speculation on.

How these numbers were taken, what each optimization contributed and what was tried and rejected:
[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md).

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
- `--drafter none|dspark|dflash2|both` chooses the drafter. DFlash 2 is a third-party drafter and is not downloaded
  by anything here: put its `model.safetensors` at `weights/dflash2/` (or point `CHAT_DFLASH2` at it) and it is used;
  without it the engine runs DSpark from the checkpoint's own `mtp.safetensors`.
- `--copy 0` turns the copy proposal off. Replies do not depend on any of these switches, only the speed does.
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
