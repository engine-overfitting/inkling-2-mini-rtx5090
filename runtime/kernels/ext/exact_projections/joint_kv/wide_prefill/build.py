"""Compile only a joint reader for the one-term MXFP8 far section of the stock 8-warp prefill."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
STOCK = HERE.parents[2]/"prefill_far_4bit/far_kernels.cu"
STOCK_SHA = "7c047e9b419f8e860404dafccd91a9a7e6f153f93e4396f134da7df7f9860170"
CUDA = Path("/usr/local/cuda-13.0/bin")
ENTRY = "joint_far_attn_fp8"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("ambiguous stock source anchor "+old)
    return text.replace(old,new)


def generate():
    if sha(STOCK)!=STOCK_SHA:
        raise ValueError("shipping prefill source changed")
    src=STOCK.read_text()
    begin=src.index("template <int KF, int QTERMS, int FTK, int NST>")
    end=src.index('extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_q1',begin)
    body=src[begin:end]
    after="const uint8_t* ext = reinterpret_cast<const uint8_t*>(X.base[e]);\n      const uint32_t sa = stage_addr(tile % NST);"
    body=once(body,after,after+"""
      static_assert(KF == 1 && QTERMS == 1 && FTK == 64 && NST == 4 && FW == 8);
      if (X.dtype[e] == 0x4a) {
        joint_issue_fp8_tile(ext, X.stream, kh, r0, fsm + (tile % NST) * STAGE);
      } else {""")
    body=once(body,"    }\n    cp_commit();","      }\n    }\n    cp_commit();")
    w0=src.index('extern "C" __global__ void __launch_bounds__(32 * FW) far_attn_f8(',end)
    w1=src.index("\n}",w0)+2
    wrapper=once(src[w0:w1],"far_attn_f8(",ENTRY+"(")
    return src[:begin]+(HERE/"read.cuh").read_text()+"\n"+body+wrapper+"\n"


def build(out):
    out.mkdir(parents=True,exist_ok=True)
    src=out/(ENTRY+".cu");src.write_text(generate())
    obj=src.with_suffix(".cubin")
    cmd=[str(CUDA/"nvcc"),"-cubin","-arch=sm_120a","-O3","-Xptxas=-v","--entries",ENTRY,
         "-o",str(obj),str(src)]
    run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    src.with_suffix(".log").write_text(run.stdout)
    run.check_returncode()
    syms=subprocess.check_output([CUDA/"cuobjdump","--dump-elf-symbols",obj],text=True)
    entries=re.findall(r"^STT_FUNC\s+STB_GLOBAL\s+STO_ENTRY\s+(\S+)$",syms,re.M)
    if entries != [ENTRY]:
        raise ValueError(f"unexpected device entry points {entries}")
    receipt=dict(stock_source=sha(STOCK),reader=sha(HERE/"read.cuh"),generated=sha(src),object=sha(obj),
                 cmd=cmd,entries=entries,threads=256,warps=8,stage_keys=64,stages=4,dynamic_smem=94208,
                 compiler=subprocess.check_output([CUDA/"nvcc","--version"],text=True).strip(),
                 resources=run.stdout)
    (out/"joint_far_attn_fp8.build.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    build(p.parse_args().out.resolve())
