"""Generate the exact stock-row joint readers and the standalone verification driver."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_reader import four_row_source, replace_once, sha

CUDA = Path("/usr/local/cuda-13.0")
WS = Path(os.environ.get("WS", HERE.parents[5]))
GATE = HERE.parent / "gate"
OUT = WS / ".build/exact-projections/joint-kv/verify-shapes"
SOURCE4 = "aacd07330744bc48135a6482521f8bb9a9e5375e05db7f9d318670cd1d359795"
ROWS = (2, 4, 6, 10, 13, 16)


def spec(nt):
    stages = 3 if nt == 1 else 2
    shared = max(stages * 64 * 256, nt * 8 * 130 * 4) + nt * 2048 + 592
    return dict(stock="scanm_n1" if nt == 1 else f"scanm_n{nt}u", joint=f"joint_fp8_kv{ROWS[nt-1]}",
                nt=nt, ns=stages, stock_shared=shared, joint_shared=shared+2400+stages*2*2304)


def source(nt):
    base = four_row_source()
    if hashlib.sha256(base.encode()).hexdigest() != SOURCE4:
        raise ValueError("four-row native source changed")
    sp = spec(nt)
    base = replace_once(base, "NS == 2 && NW == 4 && C::SMEM == 37456",
                        f"NS == {sp['ns']} && NW == 4 && C::SMEM == {sp['stock_shared']}")
    base = replace_once(base, "joint_fp8_kv4(Ext", sp["joint"]+"(Ext")
    return replace_once(base, "joint_body<2,1,4,64,2,0>", f"joint_body<{nt},1,4,64,{sp['ns']},0>")


def build_object(nt, out):
    sp = spec(nt)
    src = out / f"{sp['joint']}.cu"
    src.write_text(source(nt))
    obj = src.with_suffix(".cubin")
    cmd = [str(CUDA/"bin/nvcc"), "-cubin", "-arch=sm_120a", "-O3", "-Xptxas=-v", "-o", str(obj), str(src)]
    run = subprocess.run(cmd, stderr=subprocess.STDOUT, stdout=subprocess.PIPE, text=True)
    src.with_suffix(".log").write_text(run.stdout)
    run.check_returncode()
    if nt in (2, 3):
        expected = {2: "5c2e8273d51f5b5501f4cf0d5c4a43688a0146fee43c2efc83f6f02c38ddd25d",
                    3: "1ae43174ac267e037b496f1f786e7a567a0f17d7f135212709d0274bfb89d8ec"}[nt]
        if sha(obj) != expected:
            raise ValueError(f"{sp['joint']} differs from original standalone cubin")
    return dict(**sp, command=cmd, object=str(obj), sha256=sha(obj), source_sha256=sha(src))


def build_driver(out):
    # Retain the qualified fixture loader, guard, CUDA event loop, FP32 comparison and poisoned outputs.
    original = (GATE / "probe.cpp").read_text()
    code = replace_once(original, '#include "../fixture/device_fixture.hpp"', '#include "device_fixture.hpp"')
    code = replace_once(code, "argc==8", "argc==13")
    code = replace_once(code, "int ch=chunk(keys), nq=4, pos=keys-4, ny=(keys+ch-1)/ch;",
        """int ch=std::stoi(argv[8]), nq=std::stoi(argv[9]), pos=keys-nq, ny=(keys+ch-1)/ch;
    need(ch>0 && ch<=8192 && ch%64==0 && nq>=1 && nq<=16,"scan dimensions");""")
    code = replace_once(code, "int smem=compact?joint_shared:stock_shared;", "int smem=std::stoi(argv[11]);")
    code = replace_once(code, 'compact?"joint_fp8_kv4":"scanm_n2u"', "argv[10]")
    code = replace_once(code, "q.size()==4*24*128*2 && bias.size()==4*24*1024*2",
                        "q.size()==size_t(nq)*24*128*2 && bias.size()==size_t(nq)*24*1024*2")
    code = replace_once(code, "static_cast<size_t>(ny)*24*4*130", "static_cast<size_t>(ny)*24*nq*130")
    code = replace_once(code, "rows=4 chunk=", "rows=%d chunk=")
    code = replace_once(code, ",keys,pos,ch,ny,floats);", ",keys,pos,nq,ch,ny,floats);")
    code = replace_once(code, 'if(mode=="stock" || mode=="compact")',
                        'if(std::string(argv[12])=="timed")')
    src = out / "probe.cpp"
    src.write_text(code)
    binary = out / "probe"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I"+str(CUDA/"include"), "-I"+str(HERE.parent/"fixture"), str(src),
                    "-L"+str(CUDA/"lib64/stubs"), "-lcuda", "-lnvidia-ml", "-lcrypto", "-o", str(binary)], check=True)
    return dict(binary=str(binary), sha256=sha(binary), original_source_sha256=sha(GATE/"probe.cpp"),
                generated_sha256=sha(src))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--nt", type=int, choices=range(1,7), nargs="+", default=range(1,7))
    p.add_argument("--driver", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for nt in a.nt:
        record = build_object(nt,a.out)
        (a.out/f"n{nt}.json").write_text(json.dumps(record,indent=2)+"\n")
    if a.driver:
        (a.out/"probe.json").write_text(json.dumps(build_driver(a.out),indent=2)+"\n")
