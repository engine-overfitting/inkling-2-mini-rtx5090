"""Prepare the learned BF16 readout shared with the native single-user draft.

CPU-only, chunked double-precision fold, matching Inkling2MarkovHead.fold.
The fold formula follows Inkling2MarkovHead.fold in vLLM (https://github.com/vllm-project/vllm, Apache-2.0),
vllm/models/inkling2/nvidia/dspark.py; this file is an independent implementation, no code is copied.
Input is the installed, read-only Inkling 2 Mini snapshot. Only valid vocabulary
rows need a folded correction because padded rows are excluded before sampling.
"""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

VOCAB, HIDDEN, RANK = 200058, 2304, 256


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(snapshot, out):
    if out.exists():
        raise FileExistsError(out)
    draft = snapshot / "mtp.safetensors"
    target = snapshot / "model-00001-of-00001.safetensors"
    with safe_open(str(draft), framework="pt", device="cpu") as mtp, safe_open(
        str(target), framework="pt", device="cpu"
    ) as model:
        projection = mtp.get_tensor("markov_head.hidden_out.weight")
        bias = mtp.get_tensor("markov_head.hidden_out.bias")
        head = model.get_tensor("model.llm.unembed.weight")
        if (head.shape != (201024, HIDDEN) or projection.shape != (HIDDEN, RANK)
                or bias.shape != (HIDDEN,) or any(t.dtype != torch.bfloat16 for t in (head, projection, bias))):
            raise ValueError("unexpected Inkling Mini shared LM head or draft projection")
        projection, bias = projection.double(), bias.double()
        weight = torch.empty((VOCAB, RANK), dtype=torch.bfloat16)
        folded_bias = torch.empty(VOCAB, dtype=torch.bfloat16)
        for start in range(0, VOCAB, 2048):
            rows = slice(start, min(start + 2048, VOCAB))
            w = head[rows].double()
            weight[rows] = w @ projection
            folded_bias[rows] = w @ bias
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete derivation. Linking exclusively protects concurrent builders.
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".readout-") as temp:
        save_file({"fold_weight": weight, "fold_bias": folded_bias}, temp.name,
                  metadata={"draft_sha256": sha(draft), "target_sha256": sha(target),
                            "formula": "fp64 matmul, round once to BF16, valid vocabulary"})
        os.link(temp.name, out)
    print(f"{out} bytes={out.stat().st_size} sha256={sha(out)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    prepare(args.snapshot, args.out)
