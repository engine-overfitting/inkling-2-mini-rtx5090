"""Generate only the additional standalone entries from the production four-row scanner."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
STOCK = HERE.parents[1] / "multirow_scan" / "scanm_kernels.cu"
STOCK_SHA = "4afddc059a49c0bde9d7c3363edd2825c74ad9f77b226a1d7a30a66ef6257ef5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"ambiguous or missing scanner source anchor {before!r}")
    return source.replace(before, after)


def four_row_source():
    if sha(STOCK) != STOCK_SHA:
        raise ValueError("unrecognized production scanner source")
    source = STOCK.read_text()
    begin = source.rindex("template <", 0, source.index("void scanM_body("))
    end = source.index("\n}\n", source.index("void scanM_body(")) + 3
    body = replace_once(source[begin:end], "void scanM_body(", "void joint_body(")
    body = replace_once(body, "  // stage cursors", """
  static_assert(SK == 64 && NS == 2 && NW == 4 && C::SMEM == 37456);
  const uint32_t records = stage0 + C::SMEM, patchbuf = records + 2400;
  const int covering = (kend-1)/extent_rows - e0 + 1;
  for (int el=0; el<covering; ++el) {
    if (td[el] == joint_type)
      load_record(reinterpret_cast<const uint8_t*>(tb[el]), X.stream, kh, records+800*el, tid);
  }
  cp_commit(); cp_wait<0>(); __syncthreads();
  // stage cursors""")
    lo = body.index("      const uint8_t *kp, *vp;")
    hi = body.index("      ik0 += SK", lo)
    body = body[:lo] + """      const uint32_t buf = stage0 + slot*C::STAGE;
      if (dt == joint_type) {
        issue_joint(reinterpret_cast<const uint8_t*>(tb[iel]), kh, ioff, buf,
                    records+iel*800, patchbuf+slot*2*patch_slot, tid);
      } else {
        const uint8_t *kp, *vp;
        scanm_kv_ptrs(tb[iel], X.E, X.stream, ioff, DT_FP8, kp, vp);
        issue_stage_kv<SK, NW*32>(buf, kp, vp, true, true, min(SK, kend-ik0), kh, tid);
      }
""" + body[hi:]
    body = replace_once(body, "    const int dt = td[cel];", """    if (td[cel] == joint_type)
      expand_joint(buf, records+cel*800, patchbuf+(s%NS)*2*patch_slot, coff, tid);
    constexpr int dt = DT_FP8;""")
    wrapper = """
extern "C" __global__ void __launch_bounds__(128, 2)
joint_fp8_kv4(Ext X, const uint16_t* __restrict__ q, const uint16_t* __restrict__ bias,
              int p0, int nq, int chunk, float* __restrict__ part) {
    joint_body<2,1,4,64,2,0>(X,q,bias,p0,nq,chunk,part);
}
"""
    # No stock entry is defined or replaced in the candidate cubin.
    reader = HERE / "reader.cuh"
    return source[:begin]+reader.read_text()+body+wrapper


def build(directory, cuda):
    directory.mkdir(parents=True, exist_ok=True)
    reader = HERE / "reader.cuh"
    generated = directory / "joint.cu"
    generated.write_text(four_row_source())
    cubin = directory / "joint.cubin"
    cmd = [str(cuda/"bin/nvcc"), "-cubin", "-arch=sm_120a", "-O3", "-Xptxas=-v",
           "-o", str(cubin), str(generated)]
    sub = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (directory/"compile.log").write_text(sub.stdout)
    print(sub.stdout, end="")
    sub.check_returncode()
    info = dict(entries=["joint_fp8_kv4", "joint_fp8_roundtrip"], block=128,
                dynamic_smem=49072, max_resident_warps=8, extent_rows=4096, max_chunk=8192,
                stock_source_sha256=sha(STOCK), generated_sha256=sha(generated), cubin_sha256=sha(cubin),
                header_sha256=sha(reader), generator_sha256=sha(Path(__file__)))
    (directory/"build.json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    args = parser.parse_args()
    build(args.directory.resolve(), args.cuda)
