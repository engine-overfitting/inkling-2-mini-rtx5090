"""Generate the two runtime PTX inputs from the block64 Triton export."""
import argparse
from pathlib import Path
import re


def portable_ptx(raw: str) -> str:
    # LLVM appends its source file table and DWARF sections after the single entry.
    # Truncate there so even paths encoded as DW_FORM_string bytes are removed.
    file_table = re.search(r"^\s*\.file\s+\d+\s", raw, re.MULTILINE)
    if file_table is None:
        raise ValueError("Expected the export to include its source file table")
    body, trailer = raw[:file_table.start()], raw[file_table.start():]
    if body.count(".visible .entry ") != 1 or not body.rstrip().endswith("}"):
        raise ValueError("Unexpected PTX entry layout")
    if re.search(r"^\s*(?:\.visible\s+)?\.(?:entry|func|global|const|extern|shared)\s", trailer, re.MULTILINE):
        raise ValueError("Found device code after the file table")
    if body.count(".version 9.3") != 1 or ".target sm_120a" not in body:
        raise ValueError("Expected the verified SM120a / PTX 9.3 export")
    # The emitted tile64 instructions assemble under CUDA 13.0's PTX 9.0 ISA.
    body = body.replace(".version 9.3", ".version 9.0")
    lines = [line for line in body.splitlines() if not re.match(r"\s*\.loc\s", line)]
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block64_export", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("split.ptx", "merge.ptx"):
        raw = (args.block64_export / name).read_text()
        (args.output / name).write_text(portable_ptx(raw))


if __name__ == "__main__":
    main()
