// Compiles the device code ahead of time (nvcc -> sm_120a cubin, embedded in the binary) and links
// the CUDA driver library. No CUDA runtime, no PTX JIT at start-up.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda-13.0".into());
    for p in [
        "kernels",
        "kernels/ext/kernel_bandwidth/bench_kernels.cu",
        "kernels/ext/kernel_toolchain/kernels.cu",
    ] {
        println!("cargo:rerun-if-changed={}", manifest.join(p).display());
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let cubin = out.join("runtime_kernels.cubin");
    let st = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
        .arg(&cubin)
        .arg(manifest.join("kernels/runtime_kernels.cu"))
        .status()
        .expect("failed to run nvcc (set CUDA_HOME)");
    assert!(st.success(), "nvcc failed");
    // opus-kern's global attention kernel (serving-engine/experiments/kernel_attention): its own
    // cubin, so its helpers and macros stay out of the engine's translation unit
    let attn_src = manifest.join("kernels/ext/kernel_attention/attn_kernels.cu");
    println!("cargo:rerun-if-changed={}", attn_src.display());
    let st = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
        .arg(out.join("attn_kernels.cubin"))
        .arg(&attn_src)
        .status()
        .expect("nvcc");
    assert!(st.success(), "nvcc failed (attention kernels)");
    // task multirow-scan-kernel: the multi-row global decode / verify scan (own cubin)
    let scanm_src = manifest.join("kernels/ext/multirow_scan/scanm_kernels.cu");
    println!("cargo:rerun-if-changed={}", scanm_src.display());
    let st = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
        .arg(out.join("scanm_kernels.cubin"))
        .arg(&scanm_src)
        .status()
        .expect("nvcc");
    assert!(st.success(), "nvcc failed (multirow scan kernels)");
    if std::env::var_os("CARGO_FEATURE_JOINT_FP8").is_some() {
        let joint = manifest.join("kernels/ext/exact_projections/joint_kv");
        for file in ["reader.cuh", "build_reader.py", "verify_shapes/build.py"] {
            println!("cargo:rerun-if-changed={}", joint.join(file).display());
        }
        let status = Command::new("python3")
            .arg(joint.join("verify_shapes/build.py"))
            .arg("--out").arg(&out)
            .status().expect("joint FP8 build requires python3");
        assert!(status.success(), "joint FP8 cubin build failed");
    }
    if std::env::var_os("CARGO_FEATURE_JOINT_FP8_PREFILL").is_some() {
        let wide = manifest.join("kernels/ext/exact_projections/joint_kv/wide_prefill");
        for file in ["build.py", "read.cuh"] { println!("cargo:rerun-if-changed={}", wide.join(file).display()); }
        let status = Command::new("python3").arg(wide.join("build.py"))
            .arg("--out").arg(&out).status().expect("joint FP8 prefill build requires python3");
        assert!(status.success(), "joint FP8 prefill cubin build failed");
    }
    let seal = manifest.join("kernels/ext/far_nvfp4_runtime/seal_extent.cu");
    println!("cargo:rerun-if-changed={}", seal.display());
    let st = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-cubin", "-arch=sm_120a", "-O3", "--ptxas-options=-v", "-o"])
        .arg(out.join("seal_extent.cubin"))
        .arg(&seal)
        .status()
        .expect("failed to run nvcc for the FP8 extent seal");
    assert!(st.success(), "nvcc failed (FP8 extent seal)");
    // Feature dspark (task dspark-device-loop): the learned DSpark draft (gpt-w1's context / query /
    // readout kernels) and the device-side sampled verification; own cubins, no target-kernel edits.
    if env::var_os("CARGO_FEATURE_DSPARK").is_some() {
        for name in ["dspark_context", "dspark_query", "dspark_readout", "dspark_verify", "dflash2"] {
            let src = manifest.join(format!("kernels/{name}.cu"));
            let st = Command::new(format!("{cuda}/bin/nvcc"))
                .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
                .arg(out.join(format!("{name}.cubin")))
                .arg(&src)
                .status()
                .expect("nvcc");
            assert!(st.success(), "nvcc failed ({name})");
        }
    }
    // Experiment only (feature far-repair, task far-repair-native-1m): exact FP8 repair of far keys.
    if env::var_os("CARGO_FEATURE_FAR_REPAIR").is_some() {
        let src = manifest.join("kernels/ext/far_repair_native/repair_kernels.cu");
        println!("cargo:rerun-if-changed={}", src.display());
        let st = Command::new(format!("{cuda}/bin/nvcc"))
            .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
            .arg(out.join("far_repair.cubin"))
            .arg(&src)
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc failed (far repair kernels)");
        // task quality-1m-default: selection + correction fused into the single-row global scan
        let src = manifest.join("kernels/ext/far_repair_native/scan_repair.cu");
        println!("cargo:rerun-if-changed={}", src.display());
        let st = Command::new(format!("{cuda}/bin/nvcc"))
            .args(["-cubin", "-arch=sm_120a", "-O3", "--ptxas-options=-v", "-o"])
            .arg(out.join("far_repair_scan.cubin"))
            .arg(&src)
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc failed (fused scan repair)");
        // task fused-repair-default: the same repair fused into opus-scan's scanm kernels
        let src = manifest.join("kernels/ext/far_repair_native/scanm_repair.cu");
        println!("cargo:rerun-if-changed={}", src.display());
        println!("cargo:rerun-if-changed={}", manifest.join("kernels/ext/multirow_scan/scanm_kernels.cu").display());
        let st = Command::new(format!("{cuda}/bin/nvcc"))
            .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
            .arg(out.join("far_repair_scanm.cubin"))
            .arg(&src)
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc failed (fused scanm repair)");
    }
    // Prefill-width loop-controller kernels (task long-prefill-speed).
    {
        let src = manifest.join("kernels/ext/long_prefill/prefill_kernels.cu");
        println!("cargo:rerun-if-changed={}", src.display());
        let st = Command::new(format!("{cuda}/bin/nvcc"))
            .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
            .arg(out.join("prefill_kernels.cubin"))
            .arg(&src)
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc failed (prefill kernels)");
    }
    // Fast far-key prefill attention (tasks prefill-far-4bit, long-prefill-speed): always built.
    {
        let src = manifest.join("kernels/ext/prefill_far_4bit/far_kernels.cu");
        println!("cargo:rerun-if-changed={}", src.display());
        let st = Command::new(format!("{cuda}/bin/nvcc"))
            .args(["-cubin", "-arch=sm_120a", "-O3", "-o"])
            .arg(out.join("prefill_far4.cubin"))
            .arg(&src)
            .status()
            .expect("nvcc");
        assert!(st.success(), "nvcc failed (prefill far4 kernels)");
    }
    // fast decode kernels (kernel-decode-fusion): from KERNEL_DECODE_DIR, else the experiment dir
    println!("cargo:rerun-if-env-changed=KERNEL_DECODE_DIR");
    let kd = env::var("KERNEL_DECODE_DIR").map(PathBuf::from).unwrap_or_else(|_| manifest.join("kernels/ext/kernel_decode"));
    println!("cargo:rerun-if-changed={}", kd.join("decode_kernels.cu").display());
    println!("cargo:rerun-if-changed={}", manifest.join("kernels/ext/stream_kernel/stream_route.cu").display());
    let st = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-cubin", "-arch=sm_120a", "-O3", "-I"])
        .arg(&kd)
        .arg("-o")
        .arg(out.join("decode_kernels.cubin"))
        .arg(manifest.join("kernels/decode_wrapper.cu"))
        .status()
        .expect("nvcc");
    assert!(st.success(), "nvcc failed (decode kernels)");
    // Local T=1 tiles ship as PTX and use the same toolkit as the CUDA C++ kernels.
    for kernel in ["split", "merge"] {
        let source = manifest.join("ptx/local_attention_tiles").join(format!("{kernel}.ptx"));
        println!("cargo:rerun-if-changed={}", source.display());
        let status = Command::new(format!("{cuda}/bin/ptxas"))
            .args(["--gpu-name=sm_120a", "--fmad=false", "--regAllocOptLevel=2"])
            .arg(&source)
            .arg("-o")
            .arg(out.join(format!("local_tile_{kernel}.cubin")))
            .status()
            .expect("failed to run ptxas (set CUDA_HOME)");
        assert!(status.success(), "ptxas failed for {}", source.display());
    }
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=dylib=cuda");
}
