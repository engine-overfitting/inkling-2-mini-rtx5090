//! inkling-rt: slice 1 of the serving process. No model logic - the process shape:
//! one context, one arena with a fixed layout, pipelined checkpoint loading, expert slots and a
//! pinned host tier, precompiled kernels, CUDA graphs.
//!
//!   inkling-rt layout   [--arena-mib N]          plan and print the arena layout (no GPU)
//!   inkling-rt selftest [--arena-mib N]          load, check every step against the file / a CPU result
//!   inkling-rt bench    [--arena-mib N]          timings: load rates, fetch-into-slot, graphs, launches
//!   inkling-rt launch-bench                      launch / graph overhead only (pair: bench/launch_bench.c)
//!   inkling-rt dump-cubin --out PATH             write the embedded cubin (for bench/launch_bench.c)
//!   inkling-rt kv-roundtrip --data DIR [--cpu]   KV manager vs tensors recorded from the reference
//!   inkling-rt kv-bench                          KV manager timings, bytes per token, context budget
//!   inkling-rt tf --dump DIR [--layers 0-23]     engine forward teacher-forced against reference dumps
//!   inkling-rt chunks --ids-json F --n N         chunking invariance: state and final hidden per chunking
//!                    [--tol R]                   tolerance mode: final-hidden rel l2 <= R and identical next token
//!   inkling-rt gen --ids ... | --ids-json F      session operations: append, generate, snapshot, restore
//!                 [--far-kv elastic|fp8|nvfp4]  Fast FP8 gen/prefill default: elastic near16
//!                 [--far-near-extents N]       explicit nvfp4 always-seal only (default 1)
//!                 [--progress-chunks N --append-logit-dir FRESH_DIR]  last 8 inputs of each full group
//!                 [--score-ids-u32 FILE --score-logits-out NEW_FILE]   fixed continuation after timing
//!                 [--profile-restored]          eager restored-step diagnostic; first generation unchanged
//!
//! Every GPU command runs under gpu-run (see README.md).

use inkling_rt::{arena, cuda, engine, fwd, kernels, kv, kvrun, loader, model, safetensors, tf, util};

use arena::{Elastic, GIB, MIB};
use cuda::{Event, Stream};
use engine::{Config, HostTier, Runtime, SCRATCH};
use kernels::Kernels;
use loader::LoadOptions;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;
use util::{f32_to_bf16, median, percentile, Args, Rng};

const RESIDENT_LAYER_EXPERTS: usize = 6; // core layer (NVFP4), loaded into slots
const HOST_TIER_LAYER: usize = 7; // core layer (NVFP4), kept in the pinned host tier
const SPARE_SLOTS: u64 = 16;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let r = Args::parse(&argv).and_then(|a| match a.cmd.as_str() {
        "help" => { println!("{}", SERVING_HELP); Ok(()) },
        "layout" => cmd_layout(&a),
        "selftest" => cmd_selftest(&a),
        "bench" => cmd_bench(&a),
        "launch-bench" => cmd_launch_bench(&a),
        "kv-roundtrip" => cmd_kv_roundtrip(&a),
        "kv-bench" => cmd_kv_bench(&a),
        "tf" => cmd_tf(&a),
        "chunks" => cmd_chunks(&a),
        "gen" => cmd_gen(&a),
        "prefill" => cmd_prefill(&a),
        "fingerprint" => cmd_fingerprint(&a),
        "bench-fwd" => cmd_bench_fwd(&a),
        // the embedded cubin, so the C comparison program loads exactly the same device code
        "dump-cubin" => std::fs::write(a.get("out").ok_or("--out PATH")?, engine::CUBIN).map_err(|e| e.to_string()),
        _ => {
            eprintln!("usage: inkling-rt layout|selftest|bench|launch-bench [--arena-mib N] [--snapshot DIR]");
            std::process::exit(2)
        }
    });
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn config(a: &Args) -> Result<Config, String> {
    let snapshot = a
        .get("snapshot")
        .map(PathBuf::from)
        .or_else(|| std::env::var("INKLING_SNAPSHOT").ok().map(PathBuf::from))
        .ok_or("set INKLING_SNAPSHOT (source serving-engine/scripts/env.sh) or pass --snapshot")?;
    let arena_bytes = match a.get("arena-mib") {
        Some(_) => a.num("arena-mib", 0u64)? * MIB,
        None => Config::default_arena_bytes(),
    };
    Ok(Config {
        snapshot,
        arena_bytes,
        slot_units: a.num("slots", 128 + SPARE_SLOTS)?,
        extent_bytes: a.num("extent-mib", 256u64)? * MIB,
        extents: a.num("extents", 1u64)?,
        scratch_bytes: 64 * MIB,
        staging_bufs: a.num("staging-bufs", 8usize)?,
        staging_chunk: a.num("chunk-mib", 32u64)?.max(64) * MIB,
        extra_fixed: vec![],
        fp8_unembed: false,
        bf16_unembed: true,
        proj_fmt: [0; 7],
    })
}

fn load_opts(a: &Args) -> Result<LoadOptions, String> {
    Ok(LoadOptions {
        direct: !a.flag("buffered"),
        chunk_bytes: a.num("chunk-mib", 32u64)? * MIB,
        readers: a.num("readers", 4usize)?,
        merge_gap: MIB,
    })
}

fn read_file(path: &std::path::Path, off: u64, len: u64) -> Vec<u8> {
    let f = File::open(path).expect("open snapshot");
    let mut v = vec![0u8; len as usize];
    f.read_exact_at(&mut v, off).expect("read snapshot");
    v
}

fn dtoh(ptr: u64, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    cuda::memcpy_dtoh(&mut v, ptr).expect("dtoh");
    v
}
fn as_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn report_load(what: &str, s: &loader::LoadStats, opts: &LoadOptions) {
    println!(
        "load {what}: {:.3} GiB in {:.3} s = {:.2} GiB/s payload ({:.2} GB/s read, {} chunks, {} copies, \
         {} readers, {}, wait-read {:.3} s, wait-copy {:.3} s)",
        s.payload_bytes as f64 / GIB as f64,
        s.secs,
        s.gib_s(),
        s.read_gb_s(),
        s.chunks,
        s.copies,
        opts.readers,
        if opts.direct { "O_DIRECT" } else { "buffered" },
        s.wait_read_secs,
        s.wait_copy_secs
    );
    println!(
        "RESULT {{\"what\":\"load\",\"set\":\"{what}\",\"mode\":\"{}\",\"readers\":{},\"chunk_mib\":{},\"bytes\":{},\
         \"secs\":{:.4},\"gib_s\":{:.3},\"read_gb_s\":{:.3}}}",
        if opts.direct { "odirect" } else { "buffered" },
        opts.readers,
        opts.chunk_bytes / MIB,
        s.payload_bytes,
        s.secs,
        s.gib_s(),
        s.read_gb_s()
    );
}

// ------------------------------------------------------------------------------------------------
fn cmd_layout(a: &Args) -> Result<(), String> {
    let cfg = config(a)?;
    let file = cfg.snapshot.join("model-00001-of-00001.safetensors");
    let h = safetensors::Header::read(&file)?;
    let res = model::resident_tensors(&h);
    let g = model::ExpertGeometry::of(&h, 0)?;
    let g20 = model::ExpertGeometry::of(&h, 20)?;
    let unit = arena::align_up(g.bytes, arena::ALIGN);
    let spec = arena::LayoutSpec {
        arena_bytes: cfg.arena_bytes,
        resident: res.iter().map(|t| (t.name.clone(), t.bytes)).collect(),
        fixed: vec![
            (engine::SLOT_TABLES.into(), (24 * 128 * 8) as u64),
            (engine::SWA_RING.into(), 40 * 1024 * 2048),
            (engine::CONV_RING.into(), 48 * 3 * 6656 * 2),
            (SCRATCH.into(), cfg.scratch_bytes),
        ],
        slot_unit: unit,
        min_slot_units: cfg.slot_units,
        kv_unit: cfg.extent_bytes,
        min_kv_units: cfg.extents,
        fixed_align: 2 * MIB,
    };
    let l = arena::Layout::plan(&spec)?;
    let el = Elastic::new(&l);
    for _ in 0..128 {
        el.alloc_slot(1, 0).ok_or("slots")?;
    }
    println!(
        "{} resident tensors, {:.3} GiB; NVFP4 expert {} B (slot unit {} B), MXFP8 expert {} B = {:.3} units \
         (takes 2, wastes {:.1}%)",
        res.len(),
        res.iter().map(|t| t.bytes).sum::<u64>() as f64 / GIB as f64,
        g.bytes,
        unit,
        g20.bytes,
        g20.bytes as f64 / unit as f64,
        100.0 * (1.0 - g20.bytes as f64 / (2 * unit) as f64)
    );
    print!("{}", arena::dump(&l, &el.stats(), 0));
    Ok(())
}

// ------------------------------------------------------------------------------------------------
struct Checker {
    fails: usize,
}
impl Checker {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        println!("[{}] {name}: {detail}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            self.fails += 1;
        }
    }
}

fn cmd_selftest(a: &Args) -> Result<(), String> {
    let cfg = config(a)?;
    let opts = load_opts(a)?;
    let mut rt = Runtime::start(&cfg)?;
    let mut c = Checker { fails: 0 };
    let (free, total) = rt.ctx.mem_info().map_err(|e| e.to_string())?;
    println!(
        "device {}: {} MiB total, {} MiB free after arena of {} MiB",
        rt.ctx.name(),
        total / MIB as usize,
        free / MIB as usize,
        cfg.arena_bytes / MIB
    );

    // 1. resident weights, byte-exact against the file
    let s = rt.load_resident(opts)?;
    report_load("resident", &s, &opts);
    c.check("resident bytes", s.payload_bytes == rt.resident_bytes, format!("{} B", s.payload_bytes));
    let res = model::resident_tensors(&rt.header);
    let probes = [res[0].name.clone(), res[res.len() / 2].name.clone(), res[res.len() - 1].name.clone(),
                  "model.llm.layers.0.attn.wq_du.weight".to_string()];
    for name in &probes {
        let t = rt.header.get(name)?;
        let ok = dtoh(rt.tensor_ptr(name), t.bytes as usize) == read_file(&rt.file, t.offset, t.bytes);
        c.check("arena copy == file", ok, format!("{name} ({} B)", t.bytes));
    }

    // 2. one layer of experts into slots + slot table
    let s = rt.load_expert_layer(RESIDENT_LAYER_EXPERTS, opts)?;
    report_load("experts-layer6-slots", &s, &opts);
    let g = rt.geometry[RESIDENT_LAYER_EXPERTS].clone();
    for e in [0usize, 77, 127] {
        let slot = rt.slot_ptr(rt.slot_map[RESIDENT_LAYER_EXPERTS][e].unwrap());
        let mut want = Vec::new();
        for p in 0..4 {
            let (off, len) = g.file_range(p, e);
            want.extend(read_file(&rt.file, off, len));
        }
        c.check("slot == file (4 parts)", dtoh(slot, g.bytes as usize) == want, format!("layer 6 expert {e}"));
    }
    let table = dtoh(rt.region_ptr(engine::SLOT_TABLES), 24 * 128 * 8);
    let entry = |l: usize, e: usize| u64::from_le_bytes(table[(l * 128 + e) * 8..(l * 128 + e) * 8 + 8].try_into().unwrap());
    c.check(
        "device slot table",
        entry(6, 5) == rt.slot_ptr(rt.slot_map[6][5].unwrap()) && entry(7, 5) == engine::NOT_RESIDENT,
        format!("layer 6 expert 5 -> 0x{:x}, layer 7 not resident", entry(6, 5)),
    );

    // 3. pinned host tier (layer 7) and fetch-into-slot
    let tier = HostTier::alloc(&rt, HOST_TIER_LAYER)?;
    let s = tier.load(&rt, opts)?;
    report_load("experts-layer7-host-tier", &s, &opts);
    let fe = 3usize;
    let slot = rt.elastic.alloc_slot(1, (HOST_TIER_LAYER * 128 + 3) as u32).ok_or("no spare slot")?;
    tier.fetch_async(fe, rt.slot_ptr(slot), &rt.stream).map_err(|e| e.to_string())?;
    rt.stream.synchronize().map_err(|e| e.to_string())?;
    rt.slot_map[HOST_TIER_LAYER][fe] = Some(slot);
    rt.publish_slot_table(HOST_TIER_LAYER)?;
    let g7 = rt.geometry[HOST_TIER_LAYER].clone();
    let mut want = Vec::new();
    for p in 0..4 {
        let (off, len) = g7.file_range(p, fe);
        want.extend(read_file(&rt.file, off, len));
    }
    c.check("fetched slot == file", dtoh(rt.slot_ptr(slot), g7.bytes as usize) == want, "layer 7 expert 3".into());

    // 4. kernels on arena memory with real weights, against CPU results
    let k = Kernels::load(&rt.module).map_err(|e| e.to_string())?;
    let scratch = rt.region_ptr(SCRATCH);
    let (dx, dy, dxf, dexp) = (scratch, scratch + MIB, scratch + 2 * MIB, scratch + 3 * MIB);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let x: Vec<u16> = (0..2304).map(|_| f32_to_bf16(rng.uniform())).collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    cuda::memcpy_htod(dx, &xb).map_err(|e| e.to_string())?;
    let wname = "model.llm.layers.0.attn.wq_du.weight";
    let wt = rt.header.get(wname)?.clone();
    let n_rows = wt.shape[0] as usize;
    k.gemv_k2304(&rt.stream, rt.tensor_ptr(wname), dx, dy, n_rows as i32).map_err(|e| e.to_string())?;
    rt.stream.synchronize().map_err(|e| e.to_string())?;
    let y = as_f32(&dtoh(dy, n_rows * 4));
    let r = kernels::ref_gemv_bf16(&read_file(&rt.file, wt.offset, wt.bytes), &x, n_rows);
    let err = kernels::rel_err(&y, &r);
    c.check("bf16 GEMV (layer 0 wq_du, 3072x2304) vs CPU", err < 1e-5, format!("max rel err {err:.2e}"));

    // NVFP4 expert GEMV straight out of a slot (w13: N=2304 rows, K=2304)
    let xf: Vec<f32> = (0..2304).map(|_| rng.uniform()).collect();
    cuda::memcpy_htod(dxf, &xf.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    cuda::memcpy_htod(dexp, &0i32.to_le_bytes()).map_err(|e| e.to_string())?;
    for (layer, e) in [(6usize, 0usize), (6, 77), (7, 3)] {
        let gl = rt.geometry[layer].clone();
        let slot = rt.slot_ptr(rt.slot_map[layer][e].unwrap());
        let amax_t = format!("model.llm.layers.{layer}.mlp.experts.w13_weight_amax");
        let den_t = format!("model.llm.layers.{layer}.mlp.experts.w13_weight_outer_scale_denominator");
        let amax_ptr = rt.tensor_ptr(&amax_t) + 4 * e as u64;
        k.nvfp4_expert_gemv(&rt.stream, slot, slot + gl.part_offset_in_slot(1), amax_ptr, rt.tensor_ptr(&den_t),
                            dexp, dxf, dy, 2304, 2304).map_err(|e| e.to_string())?;
        rt.stream.synchronize().map_err(|e| e.to_string())?;
        let y = as_f32(&dtoh(dy, 2304 * 4));
        let at = rt.header.get(&amax_t)?;
        let amax = as_f32(&read_file(&rt.file, at.offset + 4 * e as u64, 4))[0];
        let dt = rt.header.get(&den_t)?;
        let den = as_f32(&read_file(&rt.file, dt.offset, 4))[0];
        let (wo, wl) = gl.file_range(0, e);
        let (so, sl) = gl.file_range(1, e);
        let r = kernels::ref_nvfp4_gemv(&read_file(&rt.file, wo, wl), &read_file(&rt.file, so, sl), &xf, 2304, amax, den);
        let err = kernels::rel_err(&y, &r);
        c.check("NVFP4 w13 GEMV from slot vs CPU", err < 1e-5,
                format!("layer {layer} expert {e}{}: max rel err {err:.2e}", if layer == 7 { " (fetched)" } else { "" }));
    }

    // 5. graph: capture a 48-kernel step, replay, and require bit-identical output to direct launches
    let step = StepPlan::new(&rt)?;
    step.enqueue(&k, &rt.stream).map_err(|e| e.to_string())?;
    rt.stream.synchronize().map_err(|e| e.to_string())?;
    let direct = dtoh(step.out, step.out_bytes);
    cuda::memset_d8(step.out, 0xff, step.out_bytes).map_err(|e| e.to_string())?;
    rt.stream.begin_capture().map_err(|e| e.to_string())?;
    step.enqueue(&k, &rt.stream).map_err(|e| e.to_string())?;
    let ge = rt.stream.end_capture().map_err(|e| e.to_string())?;
    for _ in 0..3 {
        ge.launch(&rt.stream).map_err(|e| e.to_string())?;
    }
    rt.stream.synchronize().map_err(|e| e.to_string())?;
    let replay = dtoh(step.out, step.out_bytes);
    c.check("graph replay == direct launches (bitwise)", replay == direct, format!("{} kernels, {} B output", step.kernels(), step.out_bytes));
    // and the step's first GEMV against the CPU (rmsnorm -> gemv on layer 0)
    let norm_w = read_file(&rt.file, rt.header.get(&step.norm[0])?.offset, 4608);
    let xn = cpu_rmsnorm(&x, &norm_w);
    let r = kernels::ref_gemv_bf16(&read_file(&rt.file, wt.offset, wt.bytes), &xn, n_rows);
    let err = kernels::rel_err(&as_f32(&replay[..n_rows * 4]), &r);
    c.check("graph step layer 0 (rmsnorm -> GEMV) vs CPU", err < 1e-3, format!("max rel err {err:.2e} (bf16 rounding of the norm output)"));

    // 6. KV units on the real arena: shared by reference, returned on the last drop
    let before = rt.elastic.stats().kv_used;
    let e1 = std::sync::Arc::new(rt.elastic.alloc_kv(1, 1, &mut arena::NoEviction)?.0);
    let fork = e1.clone();
    drop(e1);
    let mid = rt.elastic.stats().kv_used;
    drop(fork);
    let after = rt.elastic.stats().kv_used;
    c.check("KV unit refcount", mid == before + 1 && after == before, format!("used {before} -> {mid} -> {after}"));

    println!("{}", rt.dump_layout());
    let (free, _) = rt.ctx.mem_info().map_err(|e| e.to_string())?;
    println!("device free at end: {} MiB (no allocation after start: arena + context only)", free / MIB as usize);
    if c.fails > 0 {
        return Err(format!("{} check(s) failed", c.fails));
    }
    println!("selftest: all checks passed");
    Ok(())
}

fn cpu_rmsnorm(x: &[u16], w: &[u8]) -> Vec<u16> {
    let xf: Vec<f32> = x.iter().map(|v| util::bf16_to_f32(*v)).collect();
    let ss: f32 = xf.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / xf.len() as f32 + 1e-6).sqrt();
    xf.iter()
        .enumerate()
        .map(|(i, v)| f32_to_bf16(v * inv * util::bf16_to_f32(u16::from_le_bytes([w[2 * i], w[2 * i + 1]]))))
        .collect()
}

/// A stand-in decode "step" on real resident weights: for each of 24 layers, RMSNorm of the input
/// with that layer's mlp_norm gamma, then the 3072x2304 wq_du GEMV. 48 kernels, 324 MiB of weights.
struct StepPlan {
    x: u64,
    xn: Vec<u64>,
    out: u64,
    out_bytes: usize,
    norm: Vec<String>,
    w: Vec<u64>,
    gamma: Vec<u64>,
}
impl StepPlan {
    fn new(rt: &Runtime) -> Result<StepPlan, String> {
        let base = rt.region_ptr(SCRATCH) + 8 * MIB;
        let norm: Vec<String> = (0..24).map(|l| format!("model.llm.layers.{l}.mlp_norm.weight")).collect();
        Ok(StepPlan {
            x: rt.region_ptr(SCRATCH), // the bf16 test vector written by the GEMV check
            xn: (0..24).map(|l| base + l as u64 * 8192).collect(),
            out: base + MIB,
            out_bytes: 24 * 3072 * 4,
            gamma: norm.iter().map(|n| rt.tensor_ptr(n)).collect(),
            norm,
            w: (0..24).map(|l| rt.tensor_ptr(&format!("model.llm.layers.{l}.attn.wq_du.weight"))).collect(),
        })
    }
    fn kernels(&self) -> usize {
        48
    }
    fn enqueue(&self, k: &Kernels, s: &Stream) -> cuda::Result<()> {
        for l in 0..24 {
            k.rmsnorm(s, self.x, self.gamma[l], self.xn[l], 2304)?;
            k.gemv_k2304(s, self.w[l], self.xn[l], self.out + (l * 3072 * 4) as u64, 3072)?;
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------
fn cmd_bench(a: &Args) -> Result<(), String> {
    let cfg = config(a)?;
    let mut rt = Runtime::start(&cfg)?;
    let base = load_opts(a)?;
    let gpu_mib = rt.ctx.mem_info().map(|(f, t)| (t - f) / MIB as usize).unwrap_or(0);
    println!("device {} in use after arena: {} MiB", rt.ctx.name(), gpu_mib);

    // --- load rates for the always-resident set. O_DIRECT bypasses the page cache, so it is the
    // cold path by construction; buffered is measured warm (page cache hot) and cold (evicted).
    let res_ranges: Vec<(u64, u64)> = model::resident_tensors(&rt.header).iter().map(|t| (t.offset, t.bytes)).collect();
    let mut runs: Vec<(bool, usize, u64, bool)> = vec![]; // (direct, readers, chunk MiB, evict first)
    for r in [1usize, 2, 4, 8] {
        runs.push((true, r, 32, false));
    }
    runs.push((true, 4, 8, false));
    runs.push((true, 4, 64, false));
    runs.push((false, 4, 32, true)); // buffered cold
    runs.push((false, 4, 32, false)); // buffered warm (just read)
    runs.push((false, 1, 32, false));
    runs.push((false, 8, 32, false));
    for (direct, readers, chunk, evict) in runs {
        if evict {
            loader::evict(&rt.file, &res_ranges).map_err(|e| e.to_string())?;
        }
        let o = LoadOptions { direct, readers, chunk_bytes: chunk * MIB, merge_gap: MIB };
        let s = rt.load_resident(o)?;
        report_load(if evict { "resident-cold" } else if direct { "resident" } else { "resident-warm" }, &s, &o);
    }

    // --- one layer of experts into slots (core NVFP4 layer), cold (O_DIRECT)
    let s = rt.load_expert_layer(RESIDENT_LAYER_EXPERTS, base)?;
    report_load("experts-layer6-slots", &s, &base);

    // --- pinned host tier: one layer
    let tier = HostTier::alloc(&rt, HOST_TIER_LAYER)?;
    let s = tier.load(&rt, base)?;
    report_load("experts-layer7-host-tier", &s, &base);

    // --- fetch into slot from the pinned tier
    let spare: Vec<_> = (0..SPARE_SLOTS).map(|_| rt.elastic.alloc_slot(1, u32::MAX - 1).unwrap()).collect();
    let sp: Vec<u64> = spare.iter().map(|s| rt.slot_ptr(*s)).collect();
    let (ev0, ev1) = (Event::new(true).unwrap(), Event::new(true).unwrap());
    let mut wall = vec![];
    let mut gpu = vec![];
    for i in 0..256 {
        let e = (i * 37) % 128;
        let t = Instant::now();
        ev0.record(&rt.stream).unwrap();
        tier.fetch_async(e, sp[i % sp.len()], &rt.stream).unwrap();
        ev1.record(&rt.stream).unwrap();
        rt.stream.synchronize().unwrap();
        if i >= 16 {
            wall.push(t.elapsed().as_secs_f64() * 1e3);
            gpu.push(Event::elapsed_ms(&ev0, &ev1).unwrap() as f64);
        }
    }
    let eb = tier.expert_bytes as f64;
    let (wm, gm) = (median(&mut wall), median(&mut gpu));
    println!(
        "fetch one expert ({} B) pinned tier -> slot: wall {:.4} ms median (p10 {:.4}, p90 {:.4}), copy on GPU {:.4} ms = {:.1} GB/s",
        tier.expert_bytes, wm, percentile(&mut wall, 0.1), percentile(&mut wall, 0.9), gm, eb / gm / 1e6
    );
    println!("RESULT {{\"what\":\"fetch\",\"mode\":\"single\",\"bytes\":{},\"wall_ms\":{wm:.4},\"copy_ms\":{gm:.4}}}", tier.expert_bytes);
    for burst in [8usize, 16, 128] {
        let mut v = vec![];
        for rep in 0..20 {
            let t = Instant::now();
            ev0.record(&rt.stream).unwrap();
            for j in 0..burst {
                tier.fetch_async((rep * 13 + j) % 128, sp[j % sp.len()], &rt.stream).unwrap();
            }
            ev1.record(&rt.stream).unwrap();
            rt.stream.synchronize().unwrap();
            if rep >= 2 {
                v.push((t.elapsed().as_secs_f64() * 1e3, Event::elapsed_ms(&ev0, &ev1).unwrap() as f64));
            }
        }
        let mut w: Vec<f64> = v.iter().map(|x| x.0).collect();
        let mut gg: Vec<f64> = v.iter().map(|x| x.1).collect();
        let (wm, gm) = (median(&mut w), median(&mut gg));
        println!(
            "fetch burst of {burst}: wall {:.3} ms ({:.4} ms/expert), GPU {:.3} ms = {:.1} GB/s",
            wm, wm / burst as f64, gm, eb * burst as f64 / gm / 1e6
        );
        println!("RESULT {{\"what\":\"fetch\",\"mode\":\"burst\",\"n\":{burst},\"wall_ms\":{wm:.4},\"per_expert_ms\":{:.4},\"gb_s\":{:.2}}}",
                 wm / burst as f64, eb * burst as f64 / gm / 1e6);
    }

    // --- graphs
    let k = Kernels::load(&rt.module).map_err(|e| e.to_string())?;
    let mut rng = Rng(7);
    let xb: Vec<u8> = (0..2304).flat_map(|_| f32_to_bf16(rng.uniform()).to_le_bytes()).collect();
    cuda::memcpy_htod(rt.region_ptr(SCRATCH), &xb).map_err(|e| e.to_string())?;
    let step = StepPlan::new(&rt)?;
    let s = &rt.stream;
    let time_gpu = |f: &dyn Fn() -> cuda::Result<()>, reps: usize| -> f64 {
        for _ in 0..3 {
            f().unwrap();
        }
        s.synchronize().unwrap();
        let mut v = vec![];
        for _ in 0..reps {
            ev0.record(s).unwrap();
            f().unwrap();
            ev1.record(s).unwrap();
            ev1.synchronize().unwrap();
            v.push(Event::elapsed_ms(&ev0, &ev1).unwrap() as f64 * 1e3);
        }
        median(&mut v)
    };
    let direct_us = time_gpu(&|| step.enqueue(&k, s), 50);
    s.begin_capture().map_err(|e| e.to_string())?;
    step.enqueue(&k, s).map_err(|e| e.to_string())?;
    let ge = s.end_capture().map_err(|e| e.to_string())?;
    let graph_us = time_gpu(&|| ge.launch(s), 50);
    println!(
        "48-kernel step (24 x rmsnorm + 3072x2304 GEMV, 324 MiB of real weights): direct {:.1} us, graph {:.1} us, \
         saved {:.2} us/kernel",
        direct_us, graph_us, (direct_us - graph_us) / 48.0
    );
    println!("RESULT {{\"what\":\"graph\",\"mode\":\"step48\",\"direct_us\":{direct_us:.2},\"graph_us\":{graph_us:.2}}}");
    drop(ge);
    launch_overhead(&k, s, &ev0, &ev1)?;
    let _ = &mut rt;
    Ok(())
}

fn cmd_launch_bench(_a: &Args) -> Result<(), String> {
    let ctx = cuda::Context::new(0).map_err(|e| e.to_string())?;
    let m = cuda::Module::load(engine::CUBIN).map_err(|e| e.to_string())?;
    let k = Kernels::load(&m).map_err(|e| e.to_string())?;
    let s = Stream::new().map_err(|e| e.to_string())?;
    let (e0, e1) = (Event::new(true).unwrap(), Event::new(true).unwrap());
    println!("device {}", ctx.name());
    launch_overhead(&k, &s, &e0, &e1)
}

/// The language comparison. bench/launch_bench.c runs the same procedure from C.
///  - host cost of one cuLaunchKernel call (empty kernel; 100 calls per batch, then sync; median)
///  - launch + cuStreamSynchronize round trip (wall)
///  - GPU time per kernel: 1000 back-to-back direct launches vs one 1000-node... (64-node graph x 16)
///  - host cost of one cuGraphLaunch call, and GPU time per node inside a graph
fn launch_overhead(k: &Kernels, s: &Stream, e0: &Event, e1: &Event) -> Result<(), String> {
    let er = |e: cuda::CuError| e.to_string();
    for _ in 0..2000 {
        k.empty(s).map_err(er)?;
    }
    s.synchronize().map_err(er)?;
    // host cost per call
    let mut per_call = vec![];
    for _ in 0..200 {
        let t = Instant::now();
        for _ in 0..100 {
            k.empty(s).map_err(er)?;
        }
        per_call.push(t.elapsed().as_secs_f64() * 1e6 / 100.0);
        s.synchronize().map_err(er)?;
    }
    // round trip
    let mut rtt = vec![];
    for _ in 0..2000 {
        let t = Instant::now();
        k.empty(s).map_err(er)?;
        s.synchronize().map_err(er)?;
        rtt.push(t.elapsed().as_secs_f64() * 1e6);
    }
    // GPU time per directly launched kernel
    let mut direct_gpu = vec![];
    for _ in 0..20 {
        e0.record(s).map_err(er)?;
        for _ in 0..1000 {
            k.empty(s).map_err(er)?;
        }
        e1.record(s).map_err(er)?;
        e1.synchronize().map_err(er)?;
        direct_gpu.push(Event::elapsed_ms(e0, e1).map_err(er)? as f64 * 1e3 / 1000.0);
    }
    // graph of 64 empty kernels
    s.begin_capture().map_err(er)?;
    for _ in 0..64 {
        k.empty(s).map_err(er)?;
    }
    let ge = s.end_capture().map_err(er)?;
    for _ in 0..100 {
        ge.launch(s).map_err(er)?;
    }
    s.synchronize().map_err(er)?;
    let mut g_call = vec![];
    let mut g_rtt = vec![];
    for _ in 0..1000 {
        let t = Instant::now();
        ge.launch(s).map_err(er)?;
        g_call.push(t.elapsed().as_secs_f64() * 1e6);
        s.synchronize().map_err(er)?;
        g_rtt.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let mut g_gpu = vec![];
    for _ in 0..20 {
        e0.record(s).map_err(er)?;
        for _ in 0..16 {
            ge.launch(s).map_err(er)?;
        }
        e1.record(s).map_err(er)?;
        e1.synchronize().map_err(er)?;
        g_gpu.push(Event::elapsed_ms(e0, e1).map_err(er)? as f64 * 1e3 / (16.0 * 64.0));
    }
    let r = [
        ("launch_call_us", median(&mut per_call)),
        ("launch_sync_rtt_us", median(&mut rtt)),
        ("direct_gpu_us_per_kernel", median(&mut direct_gpu)),
        ("graph64_launch_call_us", median(&mut g_call)),
        ("graph64_launch_sync_rtt_us", median(&mut g_rtt)),
        ("graph_gpu_us_per_node", median(&mut g_gpu)),
    ];
    for (n, v) in r {
        println!("launch-overhead rust {n} {v:.3}");
    }
    println!(
        "RESULT {{\"what\":\"launch\",\"lang\":\"rust\",{}}}",
        r.iter().map(|(n, v)| format!("\"{n}\":{v:.3}")).collect::<Vec<_>>().join(",")
    );
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// KV manager commands
// ------------------------------------------------------------------------------------------------

fn roundtrip_cfg(e: u64) -> kv::KvConfig {
    // bf16 extents and rings: the reference stores bf16, so every byte can be compared
    kv::KvConfig::target(e, 8192, kv::Dtype::Bf16, kv::Dtype::Bf16, 64, 64, 1100, 64)
}

fn cmd_kv_roundtrip(a: &Args) -> Result<(), String> {
    let dir = PathBuf::from(a.get("data").ok_or("--data DIR (written by tools/record_reference.py)")?);
    let rec = kvrun::Recorded::open(&dir)?;
    println!("recording: {} tokens from {}", rec.n, dir.display());
    let es: Vec<u64> = match a.get("e") {
        Some(v) => v.split(',').map(|x| x.parse().map_err(|_| "--e".to_string())).collect::<Result<_, _>>()?,
        None => vec![4096, 512],
    };
    let mut fails = 0;
    for &e in &es {
        let report = |r: Result<kvrun::RoundTrip, String>, fails: &mut usize| match r {
            Ok(r) => println!(
                "[PASS] E={e} {}: {} full checks, {} rows equal to the reference state, {} tail copies, restores {} copied / {} fast, {:.1} s",
                r.name, r.checks, r.reference_rows, r.cow_copies, r.restores_copied, r.restores_fast, r.secs
            ),
            Err(er) => {
                println!("[FAIL] E={e}: {er}");
                *fails += 1;
            }
        };
        if a.flag("cpu") {
            let mut m = inkling_rt::kvtest::new_cpu(roundtrip_cfg(e), 2048, 4_478_976, 512);
            for (name, script) in kvrun::chunkings(rec.n) {
                report(kvrun::run_script(&mut m, &rec, &name, &script, 50), &mut fails);
            }
        } else {
            let mut g = kvrun::GpuKv::new(roundtrip_cfg(e), 2048 * MIB, 512 * MIB)?;
            let free0 = g.ctx.mem_info().map_err(|e| e.to_string())?.0;
            for (name, script) in kvrun::chunkings(rec.n) {
                report(kvrun::run_script(&mut g.m, &rec, &name, &script, 50), &mut fails);
            }
            match kvrun::probe_canonical(&mut g, &rec, 10, 64) {
                Ok((l, gl)) => println!(
                    "[PASS] E={e} canonical tiles: {l} local queries bit-identical between prefill path (ring + staging) and decode path (ring); \
                     {gl} global queries bit-identical between extents and a contiguous layout"
                ),
                Err(er) => {
                    println!("[FAIL] E={e} canonical tiles: {er}");
                    fails += 1;
                }
            }
            let free1 = g.ctx.mem_info().map_err(|e| e.to_string())?.0;
            println!("device free memory before / after all scripts: {} / {} MiB (no allocation after start)", free0 / MIB as usize, free1 / MIB as usize);
        }
    }
    if fails > 0 {
        return Err(format!("{fails} round trip(s) failed"));
    }
    println!("kv-roundtrip: all passed");
    Ok(())
}

fn cmd_kv_bench(a: &Args) -> Result<(), String> {
    let arena = a.num("arena-mib", 4096u64)? * MIB;
    // free device memory seen by a fresh context: the most an arena could take
    {
        let ctx = cuda::Context::new(0).map_err(|e| e.to_string())?;
        let (free, total) = ctx.mem_info().map_err(|e| e.to_string())?;
        println!("RESULT {{\"what\":\"device\",\"total_mib\":{},\"free_mib_fresh_context\":{}}}", total / MIB as usize, free / MIB as usize);
        budget(free as u64, a)?;
    }
    for e in [4096u64, 8192, 16384] {
        let r = kvrun::bench_e(e, arena)?;
        for (k, v) in &r {
            println!("kv-bench E={e} {k}: {v:.4}");
            println!("RESULT {{\"what\":\"kv\",\"e\":{e},\"metric\":\"{k}\",\"value\":{v:.4}}}");
        }
    }
    Ok(())
}

/// Largest context beside the resident weights, from the real tensor sizes, the planner's layout
/// and the device memory a fresh context sees.
fn budget(free_bytes: u64, a: &Args) -> Result<(), String> {
    let cfg = config(a)?;
    let h = safetensors::Header::read(&cfg.snapshot.join("model-00001-of-00001.safetensors"))?;
    let res = model::resident_tensors(&h);
    let unit = arena::align_up(model::ExpertGeometry::of(&h, 0)?.bytes, arena::ALIGN);
    let slot_units = |skip_mxfp8: bool| -> Result<u64, String> {
        let mut u = 0;
        for l in 0..model::N_LAYERS {
            let g = model::ExpertGeometry::of(&h, l)?;
            let per = match g.format {
                model::ExpertFormat::Nvfp4 => 1,
                model::ExpertFormat::Mxfp8 if skip_mxfp8 => 0,
                model::ExpertFormat::Mxfp8 => 2,
            };
            u += per * model::N_EXPERTS as u64;
        }
        Ok(u)
    };
    let margin = 256 * MIB; // driver / module / descriptor slack inside the process
    for (name, kvd) in [("fp8", kv::Dtype::Fp8), ("bf16", kv::Dtype::Bf16)] {
        for e in [4096u64, 16384] {
            let kc = kv::KvConfig::target(e, 1 << 20, kvd, kvd, 64, 64, 512, 64);
            let staging = 512 * 40 * 2 * 1024 * kvd.bytes(); // the step's chunk K/V of the local streams
            let mut fixed = kc.fixed_regions();
            fixed.push(("scratch".into(), 64 * MIB));
            fixed.push(("chunk staging".into(), staging));
            for (label, skip) in [("all experts resident", false), ("MXFP8 coda (layers 20-23) on the host", true)] {
                let su = slot_units(skip)?;
                let spec = arena::LayoutSpec {
                    arena_bytes: 1 << 50, // plan the fixed part only; the room is computed below
                    resident: res.iter().map(|t| (t.name.clone(), t.bytes)).collect(),
                    fixed: fixed.clone(),
                    slot_unit: unit,
                    min_slot_units: 0,
                    kv_unit: kc.kv_unit(),
                    min_kv_units: 0,
                    fixed_align: 2 * MIB,
                };
                let l = arena::Layout::plan(&spec)?;
                let kv_room = free_bytes.saturating_sub(margin).saturating_sub(l.elastic_base + su * unit);
                let ext = kc.kinds[0].global.as_ref().unwrap().extent_bytes(e, kvd);
                let tokens = kv_room / ext * e;
                println!(
                    "budget {name} E={e}, {label}: fixed {:.0} MiB (weights {:.0}, rings+tables {:.0}, scratch+staging {:.0}), slots {:.0} MiB, \
                     KV room {:.0} MiB -> {} tokens ({:.0}k)",
                    l.elastic_base as f64 / MIB as f64,
                    l.regions[0].bytes as f64 / MIB as f64,
                    kc.fixed_regions().iter().map(|r| r.1).sum::<u64>() as f64 / MIB as f64,
                    (64 * MIB + staging) as f64 / MIB as f64,
                    (su * unit) as f64 / MIB as f64,
                    kv_room as f64 / MIB as f64,
                    tokens,
                    tokens as f64 / 1024.0
                );
                println!(
                    "RESULT {{\"what\":\"budget\",\"kv\":\"{name}\",\"e\":{e},\"experts\":\"{}\",\"tokens\":{tokens},\"kv_room_mib\":{:.0},\"fixed_mib\":{:.0}}}",
                    if skip { "no-mxfp8" } else { "all" },
                    kv_room as f64 / MIB as f64,
                    l.elastic_base as f64 / MIB as f64
                );
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// engine forward: teacher forcing
// ------------------------------------------------------------------------------------------------

fn parse_layers(s: &str) -> Result<Vec<usize>, String> {
    let mut v = Vec::new();
    for part in s.split(',').filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let (a, b): (usize, usize) = (a.parse().map_err(|_| "--layers")?, b.parse().map_err(|_| "--layers")?);
            v.extend(a..=b);
        } else {
            v.push(part.parse().map_err(|_| "--layers")?);
        }
    }
    Ok(v)
}

const SERVING_HELP: &str = "inkling-rt gen|prefill --ids-u32 FILE --kv fp8 --fast all
gen samples the full vocabulary at temperature 1 with seed 1. Use --seed N for another trajectory,
--temp T for a finite nonnegative temperature, or --greedy (equivalently --temp 0) for argmax.
Fast FP8 eager gen/prefill defaults to --far-kv elastic: pressure-triggered NVFP4 batches, near 16 extents (64k) + rollback.
--far-kv fp8 disables demotion and retains exact expert offload.
--far-kv nvfp4 [--far-near-extents N] preserves the explicit always-seal experiment (N defaults to 1).
Exact, BF16, graphs and diagnostic tf/chunks defaults are unchanged. Explicit unsupported elastic requests fail.
Measured 1M deployment arguments (no automatic memory promise):
  gen --greedy --ids-u32 FILE --n 1048512 --max 64 --capacity 1048576 --t-max 2048 --arena-mib 28000 --kv fp8 --fast all --residency dma --expert-resident-mib 15309 --memory-report
All GPU commands require gpu-run admission. 28000 MiB may not hold all experts at 1M with near64k; DMA remains the fallback.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FarMode { Native, Always(u32), Elastic }

fn far_mode(a: &Args) -> Result<FarMode, String> {
    if a.flag("far-near-extents") && a.get("far-kv") != Some("nvfp4") {
        return Err("--far-near-extents requires --far-kv nvfp4 (always-seal experiment)".into());
    }
    let compatible = a.get("kv") == Some("fp8")
        && a.get("fast").unwrap_or("").split(',').any(|g| g == "all" || g == "global")
        && !a.flag("graph") && !a.flag("fill") && !a.flag("ingest");
    match a.get("far-kv") {
        None => Ok(if compatible && matches!(a.cmd.as_str(), "gen" | "prefill")
            && parse_layers(a.get("layers").unwrap_or("0-23"))? == (0..24).collect::<Vec<_>>() {
                FarMode::Elastic
            } else { FarMode::Native }),
        Some("fp8") => {
            if a.get("kv") != Some("fp8") { return Err("--far-kv fp8 requires --kv fp8".into()); }
            Ok(FarMode::Native)
        },
        Some("elastic") => {
            if !matches!(a.cmd.as_str(), "gen" | "prefill") || !compatible || parse_layers(a.get("layers").unwrap_or("0-23"))? != (0..24).collect::<Vec<_>>() {
                return Err("--far-kv elastic requires gen/prefill, real eager FP8, Fast global attention and all 24 expert layers".into());
            }
            Ok(FarMode::Elastic)
        }
        Some("nvfp4") => {
            if !compatible { return Err("--far-kv nvfp4 requires real eager FP8 and Fast global attention".into()); }
            let n = a.num("far-near-extents", 1u32)?;
            if n == 0 { return Err("--far-near-extents must be positive".into()); }
            Ok(FarMode::Always(n))
        }
        Some(other) => Err(format!("unknown --far-kv {other}; use elastic|fp8|nvfp4")),
    }
}

fn engine_from_args(a: &Args) -> Result<fwd::Engine, String> {
    let cfg = config(a)?;
    let layers = parse_layers(a.get("layers").unwrap_or("0-23"))?;
    let kvd = match a.get("kv").unwrap_or("bf16") {
        "fp8" => kv::Dtype::Fp8,
        _ => kv::Dtype::Bf16,
    };
    let arena_mib = match a.get("arena-mib") {
        Some(_) => a.num("arena-mib", 0u64)?,
        None => engine::Config::default_arena_bytes() / MIB,
    };
    let ec = fwd::full_config(cfg.snapshot, kvd, a.num("capacity", 8192u64)?, a.num("t-max", 64u32)?, layers, arena_mib);
    let t0 = Instant::now();
    let storage = far_mode(a)?;
    println!("KV_POLICY {storage:?}");
    let mut modes = fwd::Modes::exact();
    for g in a.get("fast").unwrap_or("").split(',').filter(|g| !g.is_empty()) {
        match g {
            "proj" => modes.projections = fwd::Arith::Fast,
            "experts" => modes.experts = fwd::Arith::Fast,
            "unembed" => modes.unembedding = fwd::Arith::Fast,
            "global" => modes.global_attention = fwd::Arith::Fast,
            "local" => modes.local_attention = fwd::Arith::Fast,
            "all" => modes = fwd::Modes { projections: fwd::Arith::Fast, experts: fwd::Arith::Fast, unembedding: fwd::Arith::Fast, global_attention: fwd::Arith::Fast, local_attention: fwd::Arith::Fast, small_ops: fwd::Arith::Fast },
            x => return Err(format!("--fast {x}: proj|experts|unembed|global|local|all")),
        }
    }
    let mut e = match storage {
        FarMode::Native if modes.unembedding == fwd::Arith::Exact => fwd::Engine::new_exact_unembed(ec)?,
        FarMode::Native => fwd::Engine::new(ec)?,
        FarMode::Always(near) => fwd::Engine::new_with_far_nvfp4_window(ec, near)?,
        FarMode::Elastic => fwd::Engine::new_with_elastic_far_nvfp4(ec)?,
    };
    e.modes = modes;
    e.use_graph = a.flag("graph");
    if let Some(mode) = a.get("residency") {
        use inkling_rt::residency::{ResidencyConfig, ResidencyMode};
        let mode = match mode {
            "dma" => ResidencyMode::RouteDma,
            "alias" => ResidencyMode::AliasOnly,
            _ => return Err("--residency dma|alias".into()),
        };
        if a.get("ingest").is_some() || a.flag("fill") {
            return Err("residency requires real forward; recorded ingest/fake fill is unsupported".into());
        }
        let resident_bytes = a.num("expert-resident-mib", 4096u64)?
            .checked_mul(MIB).ok_or("expert resident budget overflow")?;
        e.attach_residency(ResidencyConfig {
            resident_bytes, max_rows: e.cfg.t_max as usize, mode,
            verify_initial_payload: a.flag("expert-verify"),
            poison_released_slots: a.flag("expert-poison"),
            poison_promotions: a.flag("expert-poison"),
        })?;
        println!("RESIDENCY {:?}", e.residency_stats());
    }
    println!("engine ready in {:.1} s ({} expert layers, kv {:?}, modes {:?}, graph {})", t0.elapsed().as_secs_f64(), e.cfg.expert_layers.len(), e.cfg.kv, e.modes, e.use_graph);
    if a.flag("memory-report") { report_memory(&e, "engine-ready")?; }
    Ok(e)
}

/// Diagnostic-only device totals and the actual arena plan; no allocator changes.
fn report_memory(eng: &fwd::Engine, phase: &str) -> Result<(), String> {
    let (free, total) = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
    println!("MEMORY phase={phase} device_free_bytes={free} device_total_bytes={total} resident_weight_payload_bytes={} logical_tokens={}", eng.rt.resident_bytes, eng.kv.n);
    println!("{}", arena::dump(&eng.rt.layout, &eng.rt.elastic.stats(), eng.rt.arena.ptr));
    if let Some(stats) = eng.far_kv_stats() {
        println!("FAR_KV phase={phase} {stats:?}");
    }
    Ok(())
}

fn cmd_tf(a: &Args) -> Result<(), String> {
    let dump = PathBuf::from(a.get("dump").ok_or("--dump DIR")?);
    let mut eng = engine_from_args(a)?;
    let mut probe = tf::TfProbe::open(&dump, !a.flag("free"))?;
    if let Some(rec) = a.get("ingest") {
        // state of the skipped prefix from a record_reference.py recording of the same tokens
        let rec = kvrun::Recorded::open(std::path::Path::new(rec))?;
        let n = a.num("ingest-n", rec.n)?;
        let mut d = inkling_rt::kvtest::Driver::new(&rec, &eng.kv.cfg);
        let t = eng.kv.cfg.t_max as u64;
        let mut left = n;
        while left > 0 {
            let c = left.min(t);
            d.append(&mut eng.kv, c, 0, &mut arena::NoEviction).map_err(|e| e.to_string())?;
            left -= c;
        }
        println!("ingested {n} positions of recorded state");
    }
    let calls = probe.n_calls().min(a.num("calls", usize::MAX)?);
    let mut argmax_diff = 0usize;
    for c in 0..calls {
        probe.call = c;
        let ids = probe.ids(c)?;
        let rows = ids.len().min(fwd::SCORE_ROWS);
        let t0 = Instant::now();
        let toks = {
            let mut p: Option<&mut dyn fwd::Probe> = Some(&mut probe);
            eng.forward(&ids, rows, &mut p, &mut arena::NoEviction)?
        };
        let hl = eng.logits_host(rows)?;
        let host_am: Vec<usize> = (0..rows)
            .map(|r| {
                let row = &hl[r * fwd::VOCAB..(r + 1) * fwd::VOCAB];
                (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b })
            })
            .collect();
        println!("  host argmax of engine logits: {host_am:?}");
        let (gl, grows) = probe.golden_logits(c)?;
        let gold: Vec<u32> = (grows - rows..grows)
            .map(|r| {
                let row = &gl[r * fwd::VOCAB..(r + 1) * fwd::VOCAB];
                let mut best = 0;
                for (i, v) in row.iter().enumerate() {
                    if *v > row[best] {
                        best = i;
                    }
                }
                best as u32
            })
            .collect();
        println!("call {c}: {} tokens at {} in {:.2} s; argmax engine {:?} reference {:?}", ids.len(), eng.kv.n - ids.len() as u64, t0.elapsed().as_secs_f64(), toks, gold);
        argmax_diff += toks.iter().zip(&gold).filter(|(x, y)| x != y).count();
    }
    println!("{:<16} {:>10} {:>12} {:>12} {:>8}  worst visit (exact)", "point", "exact", "max_rel", "l2_rel", "count");
    for (p, (st, wv, we)) in probe.summary() {
        println!(
            "{:<16} {:>10.6} {:>12.3e} {:>12.3e} {:>8}  {}",
            p,
            st.exact(),
            st.max_rel(),
            st.l2_rel(),
            st.count,
            wv.map(|v| format!("v{v:02} ({we:.6})")).unwrap_or_default()
        );
    }
    if let Some(pt) = a.get("detail") {
        for ((p, v), st) in &probe.stats {
            if p == pt {
                println!("  {p} {:?}: exact {:.6} max_rel {:.3e} l2 {:.3e} n {}", v, st.exact(), st.max_rel(), st.l2_rel(), st.n);
            }
        }
    }
    if !probe.missing.is_empty() {
        println!("missing or mismatched shapes: {:?}", &probe.missing[..probe.missing.len().min(10)]);
    }
    // test mode: --expect-exact p1,p2 (every value bit-equal) and --expect-argmax (all argmax equal)
    let mut fails = Vec::new();
    if let Some(list) = a.get("expect-exact") {
        let sum = probe.summary();
        for p in list.split(',').filter(|p| !p.is_empty()) {
            match sum.get(p) {
                Some((st, _, _)) if st.count > 0 && st.exact() == 1.0 => {}
                Some((st, wv, _)) => fails.push(format!("{p}: exact {:.6} (worst visit {:?})", st.exact(), wv)),
                None => fails.push(format!("{p}: not compared")),
            }
        }
    }
    if a.flag("expect-argmax") && argmax_diff > 0 {
        fails.push(format!("{argmax_diff} argmax token(s) differ from the reference"));
    }
    if !fails.is_empty() {
        return Err(format!("tf: FAIL: {}", fails.join("; ")));
    }
    if a.get("expect-exact").is_some() || a.flag("expect-argmax") {
        println!("tf: PASS");
    }
    Ok(())
}

fn read_token_words(path: &std::path::Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 { return Err("token file requires complete little-endian u32 words".into()); }
    let ids: Vec<_> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if ids.iter().any(|&id| id as usize >= fwd::VOCAB) {
        return Err("token file contains a token outside the model vocabulary".into());
    }
    Ok(ids)
}

fn load_ids(a: &Args) -> Result<Vec<u32>, String> {
    if let Some(v) = a.get("ids") {
        return v.split(',').map(|x| x.trim().parse().map_err(|_| "--ids".to_string())).collect();
    }
    if let Some(p) = a.get("ids-u32") {
        return read_token_words(std::path::Path::new(p));
    }
    let p = a.get("ids-json").ok_or("--ids or --ids-json")?;
    let j = safetensors::parse_json(&std::fs::read(p).map_err(|e| e.to_string())?)?;
    let arr = j.get("tokens").or_else(|| j.get("ids")).ok_or("no tokens/ids in json")?;
    match arr {
        safetensors::Json::Arr(v) => Ok(v.iter().map(|x| if let safetensors::Json::Int(i) = x { *i as u32 } else { 0 }).collect()),
        _ => Err("tokens not an array".into()),
    }
}

/// Parse "200" / "64,64,72" / "1x200" / "100,1x100" into chunk sizes summing to n.
fn parse_chunking(s: &str, n: usize) -> Result<Vec<usize>, String> {
    let mut v = Vec::new();
    for part in s.split(',') {
        if let Some((k, c)) = part.split_once('x') {
            let (k, c): (usize, usize) = (k.parse().map_err(|_| "chunking")?, c.parse().map_err(|_| "chunking")?);
            v.extend(std::iter::repeat_n(k, c));
        } else {
            v.push(part.parse().map_err(|_| "chunking")?);
        }
    }
    if v.iter().sum::<usize>() != n {
        return Err(format!("chunking {s} sums to {} not {n}", v.iter().sum::<usize>()));
    }
    Ok(v)
}

fn cmd_chunks(a: &Args) -> Result<(), String> {
    let n = a.num("n", 200usize)?;
    let ids: Vec<u32> = load_ids(a)?.into_iter().take(n).collect();
    let mut eng = engine_from_args(a)?;
    let chunkings: Vec<String> = a.get("chunkings").unwrap_or("200;64,64,64,8;1x200;7,13,29,51,100;100,1x100").split(';').map(String::from).collect();
    let mut base: Option<(Vec<u8>, u64, Vec<u32>)> = None;
    let mut fails = 0;
    // --tol R: tolerance mode (multirow-scan-kernel): a chunking passes when the relative l2 of its final hidden
    // against the base chunking is <= R and the next token is identical (state digest not required). Without
    // --tol every chunking must be bit-identical.
    let tol: Option<f64> = a.get("tol").map(|v| v.parse().map_err(|_| "bad --tol")).transpose()?;
    let mut worst = 0f64;
    let graph_default = eng.use_graph;
    for ch in &chunkings {
        // "g:" prefix = this chunking runs with step graphs, "d:" = direct launches
        let (ch, g) = match ch.split_once(':') {
            Some(("g", c)) => (c.to_string(), true),
            Some(("d", c)) => (c.to_string(), false),
            _ => (ch.clone(), graph_default),
        };
        eng.use_graph = g;
        let ch = &ch;
        let sizes = parse_chunking(ch, n)?;
        eng.kv.reset()?;
        let t0 = Instant::now();
        let mut fh = Vec::new();
        let mut toks = Vec::new();
        let mut pos = 0;
        for &c in &sizes {
            let am = eng.forward(&ids[pos..pos + c], 1, &mut None, &mut arena::NoEviction)?;
            fh.extend(eng.final_hidden_host(c)?);
            toks.push(am[0]);
            pos += c;
        }
        let digest = eng.state_digest()?;
        let last = *toks.last().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        match &base {
            None => {
                println!("[base] chunking {ch}: {} chunks, {:.1} s ({:.1} tok/s), state digest {digest:016x}, next token {last}", sizes.len(), secs, n as f64 / secs);
                base = Some((fh, digest, vec![last]));
            }
            Some((bfh, bd, bl)) => {
                let same_h = *bfh == fh;
                let bf = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64;
                let (mut se, mut sr) = (0f64, 0f64);
                for (x, y) in bfh.chunks_exact(2).zip(fh.chunks_exact(2)) {
                    let (x, y) = (bf(x), bf(y));
                    se += (x - y) * (x - y);
                    sr += x * x;
                }
                let rel = (se / sr.max(1e-300)).sqrt();
                worst = worst.max(rel);
                let ok = match tol {
                    None => same_h && *bd == digest && bl[0] == last,
                    Some(t) => rel <= t && bl[0] == last,
                };
                if !ok {
                    fails += 1;
                }
                let diff = bfh.chunks_exact(2).zip(fh.chunks_exact(2)).filter(|(x, y)| x != y).count();
                println!(
                    "[{}] chunking {ch}: {} chunks, {:.1} s; final hidden of all {n} positions {} ({diff} of {} values differ, rel l2 {rel:.3e}); state digest {}; next token {}",
                    if ok { "PASS" } else { "FAIL" },
                    sizes.len(),
                    secs,
                    if same_h { "bit-identical" } else { "DIFFERENT" },
                    fh.len() / 2,
                    if *bd == digest { "identical" } else { "DIFFERENT" },
                    if bl[0] == last { "identical" } else { "DIFFERENT" }
                );
            }
        }
    }
    if fails > 0 {
        return Err(format!("{fails} chunking(s) differ"));
    }
    match tol {
        None => println!("chunks: all chunkings bit-identical"),
        Some(t) => println!("chunks: all chunkings within rel l2 {t:.1e} of the base (worst {worst:.3e}), next token identical"),
    }
    Ok(())
}

const APPEND_LOGIT_ROWS: usize = 8;
const _: () = assert!(APPEND_LOGIT_ROWS <= fwd::LOGIT_ROWS);

/// Raw rows match the canonical archive: input position p predicts token p+1.
struct AppendLogits {
    logits: BufWriter<File>,
    positions: BufWriter<File>,
    group: usize,
    rows: u64,
}

impl AppendLogits {
    fn create(dir: &std::path::Path, progress_group: Option<usize>, t_max: usize) -> Result<Self, String> {
        let group = progress_group.ok_or("--append-logit-dir requires positive --progress-chunks")?;
        if t_max < APPEND_LOGIT_ROWS {
            return Err("--append-logit-dir requires --t-max >= 8".into());
        }
        std::fs::create_dir(dir).map_err(|e| format!("create fresh append logit directory {}: {e}", dir.display()))?;
        let output = |name: &str| {
            let path = dir.join(name);
            File::create_new(&path).map(BufWriter::new).map_err(|e| format!("create {}: {e}", path.display()))
        };
        Ok(Self { logits: output("logits.f32")?, positions: output("positions.u64")?, group, rows: 0 })
    }

    fn captures(&self, submitted: usize) -> bool { submitted == self.group }

    fn write_group(&mut self, end: u64, logits: &[f32]) -> Result<(), String> {
        let start = end.checked_sub(APPEND_LOGIT_ROWS as u64).ok_or("short append logit frontier")?;
        if logits.len() != APPEND_LOGIT_ROWS * fwd::VOCAB || logits.iter().any(|v| !v.is_finite()) {
            return Err("invalid append logit row count, width or value".into());
        }
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.logits.write_all(&bytes).map_err(|e| format!("write logits.f32: {e}"))?;
        for position in start..end {
            self.positions.write_all(&position.to_le_bytes()).map_err(|e| format!("write positions.u64: {e}"))?;
        }
        self.rows += APPEND_LOGIT_ROWS as u64;
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.logits.flush().map_err(|e| format!("flush logits.f32: {e}"))?;
        self.positions.flush().map_err(|e| format!("flush positions.u64: {e}"))?;
        println!("APPEND_LOGITS rows={} vocab={} group_tokens={} logits_bytes={}", self.rows,
            fwd::VOCAB, self.group, self.rows * fwd::VOCAB as u64 * 4);
        Ok(())
    }
}

fn gen_sampling(a: &Args) -> Result<inkling_rt::session::Sampling, String> {
    use inkling_rt::session::Sampling;
    let seed = a.num("seed", Sampling::DEFAULT_SEED)?;
    let greedy = a.flag("greedy");
    let t = a.num("temp", if greedy { 0.0 } else { Sampling::DEFAULT_TEMPERATURE })?;
    // A nonzero decimal mantissa that underflowed to +/-0 is not an argmax request.
    if t == 0.0 && a.get("temp").is_some_and(|raw| {
        let mantissa = raw.split(['e', 'E']).next().unwrap_or_default();
        mantissa.bytes().any(|b| matches!(b, b'1'..=b'9'))
    }) {
        return Err("--temp is too small to represent".into());
    }
    let policy = Sampling::Temperature { t, seed }.validated()?;
    if greedy && policy != Sampling::Greedy {
        return Err("--greedy conflicts with a positive --temp".into());
    }
    Ok(policy)
}

fn cmd_gen(a: &Args) -> Result<(), String> {
    use inkling_rt::session::{Sampling, Session};
    let sampling = gen_sampling(a)?;
    let ids = load_ids(a)?;
    let ids: Vec<u32> = ids.into_iter().take(a.num("n", usize::MAX)?).collect();
    let max_new = a.num("max", 32usize)?;
    let profile_restored = a.flag("profile-restored");
    if profile_restored {
        if a.flag("graph") || !(2..=256).contains(&max_new) {
            return Err("--profile-restored requires eager execution and --max 2..256".into());
        }
        if a.get("residency").is_some_and(|m| m != "dma") {
            return Err("--profile-restored supports resident experts or --residency dma".into());
        }
    }
    // A fixed continuation lets different free-running answers be compared on identical histories.
    let score = match (a.get("score-ids-u32"), a.get("score-logits-out")) {
        (None, None) => None,
        (Some(path), Some(out)) => {
            let tokens = read_token_words(std::path::Path::new(path))?;
            let out = PathBuf::from(out);
            let end = ids.len().checked_add(tokens.len()).ok_or("score position overflow")?;
            if tokens.is_empty() || ids.is_empty() || end > a.num("capacity", 8192usize)? || out.exists() {
                return Err("score continuation requires a nonempty prefix and continuation within capacity and a new output file".into());
            }
            Some((tokens, out))
        }
        _ => return Err("--score-ids-u32 and --score-logits-out must be provided together".into()),
    };
    let t_max = a.num("t-max", 64u32)? as usize;
    let progress_chunks = a.num("progress-chunks", 0usize)?;
    let group = if progress_chunks == 0 { None } else {
        Some(progress_chunks.checked_mul(t_max).ok_or("progress chunk overflow")?)
    };
    let mut append_logits = a.get("append-logit-dir").map(|dir|
        AppendLogits::create(std::path::Path::new(dir), group, t_max)).transpose()?;
    if score.as_ref().is_some_and(|(_, path)| path.exists()) {
        return Err("continuation logit output collides with append logit outputs".into());
    }
    let mut eng = engine_from_args(a)?;
    let mut s = Session::new(&mut eng)?;
    match sampling {
        Sampling::Greedy => println!("SAMPLING mode=greedy"),
        Sampling::Temperature { t, seed } => println!("SAMPLING mode=full-vocabulary temperature={t} seed={seed}"),
    }
    let pr = |r: &inkling_rt::session::Receipt| println!("RECEIPT {r:?}");
    if let Some(group) = group {
        for chunk in ids.chunks(group) {
            if let Some(writer) = append_logits.as_mut().filter(|w| w.captures(chunk.len())) {
                let receipt = s.append_scored_tail(&mut eng, chunk, APPEND_LOGIT_ROWS)?;
                pr(&receipt);
                // Copy and write after the Session has stopped the append receipt timer.
                writer.write_group(receipt.computed_len, &eng.logits_host(APPEND_LOGIT_ROWS)?)?;
            } else {
                pr(&s.append(&mut eng, chunk)?);
            }
            println!("RESIDENCY {:?}", eng.residency_stats());
            if a.flag("memory-report") { report_memory(&eng, "append-group")?; }
        }
    } else {
        pr(&s.append(&mut eng, &ids)?);
    }
    if let Some(writer) = append_logits { writer.finish()?; }
    if a.flag("memory-report") { report_memory(&eng, "prefill-complete")?; }
    if a.flag("residency-report") { println!("RESIDENCY phase=prefill-complete {:?}", eng.residency_stats()); }
    let (snap, r) = s.snapshot(&mut eng)?;
    pr(&r);
    let (g1, r) = s.generate(&mut eng, max_new, sampling, &[])?;
    pr(&r);
    if a.flag("residency-report") { println!("RESIDENCY phase=first-generation {:?}", eng.residency_stats()); }
    if a.flag("memory-report") {
        if let Some(stats) = eng.far_kv_stats() { println!("FAR_KV phase=first-generation {stats:?}"); }
    }
    println!("GENERATED {}", g1.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    // rollback within the ring, then continue: must reproduce the same tokens (greedy / seeded)
    let back = 4.min(g1.len().saturating_sub(1));
    let keep = s.tokens.len() - back;
    pr(&s.truncate(&mut eng, keep)?);
    let (g2, r) = s.generate(&mut eng, back, sampling, &[])?;
    pr(&r);
    let same_tail = g2[..] == g1[g1.len() - back..];
    println!("[{}] truncate {back} within the ring and regenerate: {:?} vs {:?}", if same_tail { "PASS" } else { "FAIL" }, g2, &g1[g1.len() - back..]);
    // restore the pre-generation snapshot and generate again: bit-identical continuation
    pr(&s.restore(&mut eng, snap)?);
    if a.flag("residency-report") { println!("RESIDENCY phase=restored-before-generation {:?}", eng.residency_stats()); }
    let (g3, profile) = if profile_restored {
        let profile = restored_profile(&mut s, &mut eng, max_new, sampling)?;
        (profile.ids.clone(), Some(profile))
    } else {
        let (ids, r) = s.generate(&mut eng, max_new, sampling, &[])?;
        pr(&r);
        (ids, None)
    };
    if a.flag("residency-report") { println!("RESIDENCY phase=restored-generation {:?}", eng.residency_stats()); }
    let same = g3 == g1;
    println!("[{}] restore the pre-generation snapshot and regenerate: {} tokens identical", if same { "PASS" } else { "FAIL" }, if same { g3.len() } else { 0 });
    if !(same && same_tail) {
        return Err("session determinism failed".into());
    }
    // Do not publish successful profiling rows before both output replay checks pass.
    if let Some(profile) = profile { profile.print(); }
    if let Some((tokens, out)) = score {
        // Restore after all timed operations. Each recorded row predicts the current
        // reference token from the prefix and all preceding reference tokens.
        s.restore(&mut eng, snap)?;
        let mut file = File::create_new(&out).map_err(|e| e.to_string())?;
        if a.flag("residency-report") { println!("RESIDENCY phase=teacher-before {:?}", eng.residency_stats()); }
        for &token in &tokens {
            let logits = eng.logits_host(1)?;
            if logits.len() != fwd::VOCAB || logits.iter().any(|x| !x.is_finite()) {
                return Err("invalid teacher-forced scoring logits".into());
            }
            let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
            file.write_all(&bytes).map_err(|e| e.to_string())?;
            // The restored head and each single-row append select row zero. Consume every
            // reference input, including the last, so counter deltas span the full continuation.
            s.append(&mut eng, &[token])?;
        }
        if a.flag("residency-report") { println!("RESIDENCY phase=teacher-after {:?}", eng.residency_stats()); }
        file.sync_all().map_err(|e| e.to_string())?;
        println!("SCORED prefix={} rows={} vocab={} logits_bytes={}", ids.len(), tokens.len(),
                 fwd::VOCAB, tokens.len() * fwd::VOCAB * 4);
    }
    Ok(())
}

#[derive(Debug)]
struct ProfileBuckets {
    global_ms: f64,
    router_residency_ms: f64,
    other_ms: f64,
}

fn profile_buckets(computed: u64, cats: &[(&str, f64)]) -> Result<ProfileBuckets, String> {
    let expected = [fwd::C_GLOBAL, fwd::C_ROUTER, fwd::C_PROJ, fwd::C_EXPERTS,
        fwd::C_SMALL, fwd::C_UNEMBED, fwd::C_LOCAL, fwd::C_IO];
    if computed > 1 || (computed == 0 && !cats.is_empty()) ||
        (computed == 1 && (cats.len() != expected.len() ||
            expected.iter().any(|key| cats.iter().filter(|(k, _)| k == key).count() != 1))) ||
        cats.iter().any(|(_, ms)| !ms.is_finite() || *ms < 0.0) {
        return Err("invalid restored-profile category coverage/values".into());
    }
    let mut b = ProfileBuckets { global_ms: 0.0, router_residency_ms: 0.0, other_ms: 0.0 };
    for &(k, ms) in cats {
        match k {
            fwd::C_GLOBAL => b.global_ms += ms,
            fwd::C_ROUTER => b.router_residency_ms += ms,
            _ => b.other_ms += ms,
        }
    }
    if computed == 1 && (b.global_ms <= 0.0 || b.router_residency_ms <= 0.0 || b.other_ms <= 0.0) {
        return Err("missing positive restored-profile event intervals".into());
    }
    Ok(b)
}

fn profile_residency_delta(before: Option<fwd::EngineResidencyStats>,
    after: Option<fwd::EngineResidencyStats>, computed: u64)
    -> Result<Option<fwd::ResidencyCounters>, String> {
    let (b, a) = match (before, after) {
        (None, None) => return Ok(None),
        (Some(b), Some(a)) => (b, a),
        _ => return Err("residency manager changed during restored profile".into()),
    };
    if !b.ready || !a.ready || b.mode != inkling_rt::residency::ResidencyMode::RouteDma ||
        a.mode != b.mode || a.requested_budget_bytes != b.requested_budget_bytes ||
        a.pinned_bytes != b.pinned_bytes {
        return Err("invalid restored-profile residency state".into());
    }
    macro_rules! delta {
        ($field:ident) => {
            a.total.$field.checked_sub(b.total.$field)
                .ok_or(concat!("restored-profile counter decreased: ", stringify!($field)))?
        };
    }
    let d = fwd::ResidencyCounters {
        prepare_calls: delta!(prepare_calls), distinct: delta!(distinct), hits: delta!(hits),
        promotions: delta!(promotions), fallback: delta!(fallback), evictions: delta!(evictions),
        promotion_payload_bytes: delta!(promotion_payload_bytes),
        boundary_move_batches: delta!(boundary_move_batches), relocated_slots: delta!(relocated_slots),
        evicted_slots: delta!(evicted_slots), failed_appends: delta!(failed_appends),
        reconciliations: delta!(reconciliations),
    };
    let partition = d.hits.checked_add(d.promotions).and_then(|n| n.checked_add(d.fallback));
    if computed > 1 || d.prepare_calls != computed * 48 || d.distinct != computed * 384 ||
        partition != Some(d.distinct) || d.failed_appends != 0 || d.reconciliations != 0 ||
        ((d.promotions == 0) != (d.promotion_payload_bytes == 0)) ||
        (computed == 0 && [d.evictions, d.boundary_move_batches, d.relocated_slots, d.evicted_slots]
            .iter().any(|&n| n != 0)) {
        return Err("invalid restored-profile work/counter partition".into());
    }
    Ok(Some(d))
}

struct ProfileStep {
    receipt: inkling_rt::session::Receipt,
    wall_ms: f64,
    cats: Vec<(&'static str, f64)>,
    buckets: ProfileBuckets,
    delta: Option<fwd::ResidencyCounters>,
    slots: Option<u64>,
}

struct RestoredProfile {
    ids: Vec<u32>,
    steps: Vec<ProfileStep>,
    loop_wall_ms: f64,
}

/// Repeated generate(1) retains the position-keyed sampler and pending-token semantics.
/// It increments Session.revision once per emission, unlike one bulk generate call.
fn restored_profile(s: &mut inkling_rt::session::Session, eng: &mut fwd::Engine,
    count: usize, sampling: inkling_rt::session::Sampling) -> Result<RestoredProfile, String> {
    if eng.use_graph || eng.timer.borrow().is_some() || !(2..=256).contains(&count) ||
        eng.visits.len() != 48 || eng.cfg.expert_layers.len() != 24 ||
        !(0..24).all(|layer| eng.cfg.expert_layers.contains(&layer)) ||
        s.tokens.len() as u64 != eng.kv.n {
        return Err("restored profile requires full eager target, no timer and no pending token".into());
    }
    let prefix = eng.kv.n;
    *eng.timer.borrow_mut() = Some(fwd::Timer::new(4096)?);
    // One forward has fewer than 4096 marks. Take/reset after EVERY emission, outside its wall
    // interval. Timer's internal event errors are not exposed; coverage checks cannot replace
    // the separate short GPU no-op gate required before using these measurements.
    let result = (|| {
        let mut p = RestoredProfile { ids: Vec::with_capacity(count),
            steps: Vec::with_capacity(count), loop_wall_ms: 0.0 };
        let loop_start = Instant::now();
        for i in 0..count {
            let before = eng.residency_stats();
            let start = Instant::now();
            let (ids, receipt) = s.generate(eng, 1, sampling, &[])?;
            let wall_ms = start.elapsed().as_secs_f64() * 1e3;
            let cats = eng.timer.borrow_mut().as_mut().ok_or("profile timer missing")?.take();
            let after = eng.residency_stats();
            let computed = u64::from(i != 0);
            if ids.len() != 1 || receipt.newly_computed_tokens != computed ||
                receipt.computed_len != prefix + i as u64 ||
                receipt.token_log_len as u64 != prefix + i as u64 + 1 ||
                receipt.pending_token_count != 1 || !wall_ms.is_finite() || wall_ms <= 0.0 ||
                !receipt.wall_ms.is_finite() || receipt.wall_ms < 0.0 {
                return Err("invalid restored-profile emission/frontier/receipt".into());
            }
            let buckets = profile_buckets(computed, &cats)?;
            let delta = profile_residency_delta(before, after, computed)?;
            p.ids.push(ids[0]);
            p.steps.push(ProfileStep { receipt, wall_ms, cats, buckets, delta,
                slots: after.map(|a| a.reserved_slot_bytes) });
        }
        p.loop_wall_ms = loop_start.elapsed().as_secs_f64() * 1e3;
        Ok(p)
    })();
    // Keep timer teardown outside measured calls and restore the original no-timer state on error.
    eng.timer.borrow_mut().take();
    result
}

impl RestoredProfile {
    fn print(&self) {
        println!("PROFILE_RESTORED_SCOPE {{\"schema\":1,\"cache_history\":\"after g1, truncate/replay and restore; residency cache is not reset\",\"wall_scope\":\"one Session.generate(1); excludes timer creation/take, counter reads and reporting\",\"global_scope\":\"bias, global scan and fold/epilogue\",\"router_scope\":\"router arithmetic plus residency route readback, CPU policy, H2D and pointer publication; not pure DMA\",\"cuda_scope\":\"main-stream event intervals include launch gaps and waiting for host/copy-stream work; not pure kernel busy time\",\"remainder_scope\":\"signed call wall minus all event intervals; includes unmarked boundaries/sampling/host work, not pure CPU time; never clamped\",\"first_emission\":\"saved logits only; excluded from transformer-step statistics\",\"session_revision\":\"one increment per emission, unlike bulk generate\",\"timer_errors\":\"Timer does not expose individual event errors or saturation; category coverage validated\"}}");
        println!("PROFILE_RESTORED_ACCOUNTING {{\"rest_scope\":\"call wall minus global and router/residency intervals; other CUDA plus signed unmarked remainder\",\"miss_scope\":\"distinct expert selections per visit not resident: promotions plus mapped fallback\",\"h2d_scope\":\"promotion payload only; excludes route/table traffic and mapped fallback reads\"}}");
        for (i, step) in self.steps.iter().enumerate() {
            let b = &step.buckets;
            let total = b.global_ms + b.router_residency_ms + b.other_ms;
            let categories = step.cats.iter().map(|(k, v)| format!("\"{k}\":{v:.9}"))
                .collect::<Vec<_>>().join(",");
            let residency = step.delta.map(|d| format!(concat!(
                "{{\"prepare_calls\":{},\"distinct\":{},\"hits\":{},\"misses\":{},",
                "\"promotions\":{},\"fallback\":{},\"evictions\":{},\"promotion_payload_bytes\":{},",
                "\"promotion_payload_mib\":{:.9},\"boundary_move_batches\":{},",
                "\"relocated_slots\":{},\"evicted_slots\":{},\"invalidated_cached_experts\":{},",
                "\"reserved_slot_bytes\":{}}}"),
                d.prepare_calls, d.distinct, d.hits, d.promotions + d.fallback, d.promotions,
                d.fallback, d.evictions, d.promotion_payload_bytes,
                d.promotion_payload_bytes as f64 / MIB as f64, d.boundary_move_batches,
                d.relocated_slots, d.evicted_slots, step.receipt.experts_evicted, step.slots.unwrap()))
                .unwrap_or_else(|| "null".into());
            println!(concat!("PROFILE_RESTORED_STEP {{\"emission_index\":{},\"token\":{},",
                "\"computed_tokens\":{},\"computed_frontier\":{},\"token_log_len\":{},",
                "\"revision\":{},\"call_wall_ms\":{:.9},\"receipt_wall_ms\":{:.9},",
                "\"global_attention_ms\":{:.9},\"router_plus_residency_ms\":{:.9},",
                "\"rest_wall_ms\":{:.9},",
                "\"other_cuda_ms\":{:.9},\"event_interval_total_ms\":{:.9},",
                "\"wall_minus_event_intervals_ms\":{:.9},\"categories_ms\":{{{}}},\"residency\":{}}}"),
                i, self.ids[i], step.receipt.newly_computed_tokens, step.receipt.computed_len,
                step.receipt.token_log_len, step.receipt.revision, step.wall_ms, step.receipt.wall_ms,
                b.global_ms, b.router_residency_ms, step.wall_ms - b.global_ms - b.router_residency_ms,
                b.other_ms, total, step.wall_ms - total,
                categories, residency);
        }
        let n = self.steps.len() - 1;
        let walls: Vec<f64> = self.steps[1..].iter().map(|s| s.wall_ms).collect();
        let sum: f64 = walls.iter().sum();
        let mean = |f: fn(&ProfileStep) -> f64| self.steps[1..].iter().map(f).sum::<f64>() / n as f64;
        println!(concat!("PROFILE_RESTORED_SUMMARY {{\"schema\":1,\"ids_equal_g1\":true,",
            "\"truncate_replay_equal\":true,\"emissions\":{},\"computed_steps\":{},",
            "\"computed_call_wall_sum_ms\":{:.9},\"mean_computed_step_wall_ms\":{:.9},",
            "\"median_computed_step_wall_ms\":{:.9},\"mean_global_attention_ms\":{:.9},",
            "\"mean_router_plus_residency_ms\":{:.9},\"mean_other_cuda_ms\":{:.9},",
            "\"mean_rest_wall_ms\":{:.9},",
            "\"mean_wall_minus_event_intervals_ms\":{:.9},\"profile_loop_wall_ms\":{:.9},",
            "\"loop_wall_scope\":\"all emissions including first, timer take and validation; excludes timer setup/teardown and reporting\"}}"),
            self.ids.len(), n, sum, sum / n as f64, util::median(&mut walls.clone()),
            mean(|s| s.buckets.global_ms), mean(|s| s.buckets.router_residency_ms),
            mean(|s| s.buckets.other_ms),
            mean(|s| s.wall_ms - s.buckets.global_ms - s.buckets.router_residency_ms),
            mean(|s| s.wall_ms - s.buckets.global_ms - s.buckets.router_residency_ms - s.buckets.other_ms),
            self.loop_wall_ms);
    }
}

#[cfg(test)]
mod gen_output_tests {
    use super::*;

    #[test]
    fn generation_sampling_resolves_defaults_overrides_and_greedy() {
        use inkling_rt::session::Sampling;
        let parse = |cmd: &str| {
            let argv = cmd.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
            gen_sampling(&Args::parse(&argv).unwrap())
        };
        assert_eq!(parse("gen"), Ok(Sampling::default()));
        assert_eq!(parse("gen --seed 17"), Ok(Sampling::Temperature { t: 1.0, seed: 17 }));
        assert_eq!(parse("gen --temp 0.5"), Ok(Sampling::Temperature { t: 0.5, seed: 1 }));
        for cmd in ["gen --greedy", "gen --temp 0", "gen --temp -0", "gen --temp -0.0E-999",
                    "gen --greedy --temp 0 --seed 99"] {
            assert_eq!(parse(cmd), Ok(Sampling::Greedy));
        }
        for cmd in ["gen --temp NaN", "gen --temp inf", "gen --temp -1", "gen --temp -1e-100",
                    "gen --temp 1e-100", "gen --temp -1e-999", "gen --temp +1e-999", "gen --temp x",
                    "gen --greedy --temp 1", "gen --seed -1", "gen --greedy --seed invalid"] {
            assert!(parse(cmd).is_err(), "{cmd}");
        }
    }

    #[test]
    fn production_default_and_explicit_reproduction_modes() {
        let policy = |cmd: &str| {
            let argv = cmd.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
            far_mode(&Args::parse(&argv).unwrap())
        };
        assert_eq!(policy("gen --kv fp8 --fast all").unwrap(), FarMode::Elastic);
        assert_eq!(policy("prefill --kv fp8 --fast global").unwrap(), FarMode::Elastic);
        for cmd in ["gen", "gen --kv bf16 --fast all", "gen --kv fp8", "gen --kv fp8 --fast all --graph",
            "tf --kv fp8 --fast all", "chunks --kv fp8 --fast all", "gen --kv fp8 --fast all --fill"] {
            assert_eq!(policy(cmd).unwrap(), FarMode::Native, "{cmd}");
        }
        assert_eq!(policy("gen --kv fp8 --fast all --far-kv fp8").unwrap(), FarMode::Native);
        assert_eq!(policy("gen --kv fp8 --fast all --far-kv nvfp4").unwrap(), FarMode::Always(1));
        assert_eq!(policy("gen --kv fp8 --fast all --far-kv nvfp4 --far-near-extents 16").unwrap(), FarMode::Always(16));
        for cmd in ["gen --far-kv fp8", "gen --kv bf16 --far-kv fp8", "tf --kv fp8 --fast all --far-kv elastic", "gen --far-kv elastic", "gen --kv fp8 --fast all --far-kv elastic --graph",
            "gen --kv fp8 --fast all --far-kv elastic --layers 0-3", "gen --far-near-extents 16",
            "gen --kv fp8 --fast all --far-kv elastic --far-near-extents 16", "gen --far-kv unknown"] {
            assert!(policy(cmd).is_err(), "{cmd}");
        }
        for n in ["0", "-1", "no", "4294967296"] {
            assert!(policy(&format!("gen --kv fp8 --fast all --far-kv nvfp4 --far-near-extents {n}")).is_err());
        }
    }

    #[test]
    fn full_groups_write_aligned_finite_little_endian_rows_and_input_positions() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("append-logits-{}-{nonce}", std::process::id()));
        assert!(AppendLogits::create(&dir, None, 8).is_err());
        assert!(AppendLogits::create(&dir, Some(32), 7).is_err());
        let mut capture = AppendLogits::create(&dir, Some(32), 8).unwrap();
        assert!(AppendLogits::create(&dir, Some(32), 8).is_err());
        assert!(capture.captures(32));
        assert!(!capture.captures(31));
        let mut scores = vec![0.0; APPEND_LOGIT_ROWS * fwd::VOCAB];
        assert!(capture.write_group(7, &scores).is_err());
        assert!(capture.write_group(32, &scores[..scores.len()-1]).is_err());
        scores[0] = f32::NAN;
        assert!(capture.write_group(32, &scores).is_err());
        for (r, row) in scores.chunks_mut(fwd::VOCAB).enumerate() {
            row[0] = -(r as f32 + 0.25);
            row[fwd::VOCAB - 1] = r as f32 + 0.5;
        }
        capture.write_group(32, &scores).unwrap();
        capture.write_group(64, &scores).unwrap();
        capture.finish().unwrap();
        let positions_path = dir.join("positions.u64");
        let logits_path = dir.join("logits.f32");
        let positions = std::fs::read(&positions_path).unwrap();
        let expected: Vec<u8> = (24u64..32).chain(56..64).flat_map(u64::to_le_bytes).collect();
        assert_eq!(positions, expected);
        let logits = std::fs::read(&logits_path).unwrap();
        assert_eq!(logits.len(), scores.len() * 4 * 2);
        for (r, row) in logits.chunks_exact(fwd::VOCAB * 4).enumerate() {
            let i = r % APPEND_LOGIT_ROWS;
            assert_eq!(row[..4], scores[i * fwd::VOCAB].to_le_bytes());
            assert_eq!(row[row.len()-4..], scores[(i+1) * fwd::VOCAB - 1].to_le_bytes());
        }
        std::fs::remove_file(positions_path).unwrap();
        std::fs::remove_file(logits_path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}

#[cfg(test)]
mod restored_profile_tests {
    use super::*;

    fn stats(c: fwd::ResidencyCounters) -> fwd::EngineResidencyStats {
        fwd::EngineResidencyStats { mode: inkling_rt::residency::ResidencyMode::RouteDma,
            ready: true, graph_capture_supported: false, pinned_bytes: 1,
            requested_budget_bytes: 1, reserved_slot_bytes: 1, resident_payload_bytes: 1,
            total: c, last_prepare: Default::default() }
    }

    #[test]
    fn first_emission_has_no_transformer_intervals_or_residency_work() {
        assert!(profile_buckets(0, &[]).is_ok());
        assert!(profile_buckets(0, &[(fwd::C_IO, 0.1)]).is_err());
        let b = stats(Default::default());
        assert!(profile_residency_delta(Some(b), Some(b), 0).is_ok());
        let mut a = b; a.total.evictions = 1;
        assert!(profile_residency_delta(Some(b), Some(a), 0).is_err());
    }

    #[test]
    fn counters_require_full_route_partition_and_monotonic_history() {
        let b = stats(Default::default());
        let mut a = b;
        a.total = fwd::ResidencyCounters { prepare_calls: 48, distinct: 384, hits: 380,
            promotions: 3, fallback: 1, promotion_payload_bytes: 12345, ..Default::default() };
        assert_eq!(profile_residency_delta(Some(b), Some(a), 1).unwrap().unwrap().fallback, 1);
        a.total.hits += 1;
        assert!(profile_residency_delta(Some(b), Some(a), 1).is_err());
        a.total.hits -= 1; a.total.prepare_calls -= 1;
        assert!(profile_residency_delta(Some(b), Some(a), 1).is_err());
        assert!(profile_residency_delta(Some(a), Some(b), 1).is_err());
        assert!(profile_residency_delta(None, Some(b), 1).is_err());
        assert!(profile_residency_delta(None, None, 1).unwrap().is_none());
    }

    #[test]
    fn categories_partition_without_clamping_wall_remainder() {
        let mut cats = vec![(fwd::C_GLOBAL, 2.0), (fwd::C_ROUTER, 3.0),
            (fwd::C_PROJ, 1.0), (fwd::C_EXPERTS, 1.0), (fwd::C_SMALL, 1.0),
            (fwd::C_UNEMBED, 1.0), (fwd::C_LOCAL, 1.0), (fwd::C_IO, 1.0)];
        let b = profile_buckets(1, &cats).unwrap();
        assert_eq!((b.global_ms, b.router_residency_ms, b.other_ms), (2.0, 3.0, 6.0));
        cats[0].1 = f64::NAN;
        assert!(profile_buckets(1, &cats).is_err());
        cats[0] = (fwd::C_ROUTER, 2.0);
        assert!(profile_buckets(1, &cats).is_err());
    }
}

/// Prefill each `--ids-json` file (comma separated) in chunks of t_max and write the final hidden of
/// every position (bf16 [T, D]) to `<out_dir>/<name>.final_hidden.bin`.
fn cmd_prefill(a: &Args) -> Result<(), String> {
    let out = PathBuf::from(a.get("out").ok_or("--out DIR")?);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut eng = engine_from_args(a)?;
    for f in a.get("ids-json").ok_or("--ids-json")?.split(',') {
        let j = safetensors::parse_json(&std::fs::read(f).map_err(|e| e.to_string())?)?;
        let ids: Vec<u32> = match j.get("ids").or_else(|| j.get("tokens")) {
            Some(safetensors::Json::Arr(v)) => v.iter().map(|x| if let safetensors::Json::Int(i) = x { *i as u32 } else { 0 }).collect(),
            _ => return Err("no ids".into()),
        };
        eng.kv.reset()?;
        let t0 = Instant::now();
        let mut fh = Vec::new();
        for c in ids.chunks(eng.cfg.t_max as usize) {
            eng.forward(c, 1, &mut None, &mut arena::NoEviction)?;
            fh.extend(eng.final_hidden_host(c.len())?);
        }
        let secs = t0.elapsed().as_secs_f64();
        let name = std::path::Path::new(f).file_stem().unwrap().to_string_lossy().to_string();
        std::fs::write(out.join(format!("{name}.final_hidden.bin")), &fh).map_err(|e| e.to_string())?;
        println!("prefill {name}: {} tokens in {:.1} s ({:.1} tok/s)", ids.len(), secs, ids.len() as f64 / secs);
    }
    Ok(())
}

/// gpuprof fingerprint (task gpuprof): FNV-1a 64 hash of every hook-point output (the tf probe points: q, k, v,
/// attention, router, experts, ... per visit) on fixed tokens through the configured path, then `--decode N`
/// greedy steps (graph if --graph) with the hash of each step's final hidden state and its token. One line per
/// point: `chunk point visit shape hash`. Two commits with identical lines compute identical bits; the first
/// differing line names the operation where numerics changed. The probe synchronizes at each point but launches
/// the same kernels.
fn cmd_fingerprint(a: &Args) -> Result<(), String> {
    struct HashProbe { chunk: usize, lines: Vec<String> }
    fn fnv(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3)) }
    impl fwd::Probe for HashProbe {
        fn point(&mut self, name: &str, visit: Option<usize>, t: &fwd::DevTensor) {
            let mut v = vec![0u8; t.bytes()];
            let h = match cuda::memcpy_dtoh(&mut v, t.ptr) { Ok(()) => format!("{:016x}", fnv(&v)), Err(e) => format!("ERR:{e}") };
            let vis = visit.map_or("-".to_string(), |x| x.to_string());
            self.lines.push(format!("{}\t{name}\t{vis}\t{:?}\t{h}", self.chunk, t.shape));
        }
    }
    let mut eng = engine_from_args(a)?;
    let ids = load_ids(a)?;
    let n = a.num("n", ids.len())?.min(ids.len());
    let ndec = a.num("decode", 4usize)?;
    let graph = eng.use_graph;
    eng.kv.reset()?;
    let mut probe = HashProbe { chunk: 0, lines: Vec::new() };
    let mut next = 0u32;
    eng.use_graph = false;   // probes need the eager path
    for (c, ch) in ids[..n].chunks(eng.cfg.t_max as usize).enumerate() {
        probe.chunk = c;
        let mut p: Option<&mut dyn fwd::Probe> = Some(&mut probe);
        next = eng.forward(ch, 1, &mut p, &mut arena::NoEviction)?[0];
        let fh = eng.final_hidden_host(ch.len())?;
        probe.lines.push(format!("{c}\tfinal_hidden\t-\t[{}, 2304]\t{:016x}", ch.len(), fnv(&fh)));
        probe.lines.push(format!("{c}\tnext_token\t-\t[1]\t{next}"));
    }
    eng.use_graph = graph;
    for j in 0..ndec {
        next = eng.forward(&[next], 1, &mut None, &mut arena::NoEviction)?[0];
        let fh = eng.final_hidden_host(1)?;
        probe.lines.push(format!("decode{j}\tfinal_hidden\t-\t[1, 2304]\t{:016x}", fnv(&fh)));
        probe.lines.push(format!("decode{j}\tnext_token\t-\t[1]\t{next}"));
    }
    let text = format!("chunk\tpoint\tvisit\tshape\thash\n{}\n", probe.lines.join("\n"));
    match a.get("out") {
        Some(o) => std::fs::write(o, &text).map_err(|e| e.to_string())?,
        None => print!("{text}"),
    }
    println!("fingerprint: {} points, {} tokens, {} decode steps (graph {graph})", probe.lines.len(), n, ndec);
    Ok(())
}

/// v0 timings: load time, prefill tok/s at `--ctx` tokens, ms per decoded token at that context with
/// a per-component breakdown (CUDA events between component marks), peak device memory.
fn cmd_bench_fwd(a: &Args) -> Result<(), String> {
    let t_load = Instant::now();
    let mut eng = engine_from_args(a)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let ctx = a.num("ctx", 4096usize)?;
    let ndec = a.num("decode", 16usize)?;
    let ids: Vec<u32> = load_ids(a)?.into_iter().cycle().take(ctx + 8192).collect();
    let (free0, total) = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
    eng.kv.reset()?;
    let t0 = Instant::now();
    let mut next = 0;
    let fill = a.flag("fill");
    if fill {
        // timing at depth without the prefill: the context is zeros (attention cost is the same)
        eng.fake_fill(ctx as u64)?;
        next = ids[ctx];
    } else {
        for c in ids[..ctx].chunks(eng.cfg.t_max as usize) {
            next = eng.forward(c, 1, &mut None, &mut arena::NoEviction)?[0];
        }
    }
    let pre_s = t0.elapsed().as_secs_f64();
    let prefill_rate = if fill { 0.0 } else { ctx as f64 / pre_s };
    if !fill {
        println!("prefill {ctx} tokens in chunks of {}: {:.2} s = {:.1} tok/s", eng.cfg.t_max, pre_s, prefill_rate);
    }
    // Graph replays read every timer event as 0 ms, and the events break PDL edges and cost host
    // time per step: the component timer runs only for direct (eager) decode.
    if !eng.use_graph { *eng.timer.borrow_mut() = Some(fwd::Timer::new(4096)?); }
    let mut walls = Vec::new();
    let mut comp: Vec<(&'static str, f64)> = Vec::new();
    let mut tok_fnv: u64 = 0xcbf29ce484222325;  // FNV-1a of the greedy decode tokens (a no-change digest)
    for i in 0..ndec {
        let t = Instant::now();
        next = eng.forward(&[next], 1, &mut None, &mut arena::NoEviction)?[0];
        for b in next.to_le_bytes() { tok_fnv = (tok_fnv ^ b as u64).wrapping_mul(0x100000001b3); }
        walls.push(t.elapsed().as_secs_f64() * 1e3);
        if std::env::var_os("INKLING_HOST_PROF").is_some() { eprintln!("HOST_PROF wall ms {:.3}", walls.last().unwrap()); }
        let c = eng.timer.borrow_mut().as_mut().map(|t| t.take()).unwrap_or_default();
        if i > 0 {
            for (k, v) in c {
                match comp.iter_mut().find(|x| x.0 == k) {
                    Some(x) => x.1 += v,
                    None => comp.push((k, v)),
                }
            }
        }
    }
    let n = (ndec - 1).max(1) as f64;
    if eng.use_graph {
        let h = eng.host_times.get();
        let k = ndec as f64 * 1e-3;
        println!("graph step host ms: begin_append {:.3}, capture {:.3}, update+launch {:.3}, wait for GPU {:.3}, commit {:.3}", h[0] / k, h[1] / k, h[2] / k, h[3] / k, h[4] / k);
    }
    let gpu_total: f64 = comp.iter().map(|x| x.1).sum::<f64>() / n;
    let wall = util::median(&mut walls[1..].to_vec());
    println!("DECODE_TOKENS ctx={ctx} n={ndec} fnv={tok_fnv:016x} last={next}");
    println!("decode at {ctx}: {:.2} ms/token wall (median of {}), {:.2} ms GPU between marks; graph updates/instantiations {:?}", wall, ndec - 1, gpu_total, eng.graph_stats.get());
    for (k, v) in &comp {
        println!("  {:<50} {:>9.3} ms  {:>5.1}%", k, v / n, 100.0 * v / n / gpu_total);
        println!("RESULT {{\"what\":\"decode_component\",\"ctx\":{ctx},\"component\":\"{k}\",\"ms\":{:.4}}}", v / n);
    }
    // verify steps: T rows forwarded, then rolled back inside the ring (drafts from a stub)
    let mut vcomp: Vec<(&str, f64)> = Vec::new();
    for &t in &[1usize, 2, 3, 4, 5, 6, 7, 8] {
        let mut v = Vec::new();
        for rep in 0..6 {
            let toks: Vec<u32> = ids[ctx + 16..ctx + 16 + t].to_vec();
            let n = eng.kv.n;
            let s = Instant::now();
            eng.forward(&toks, t.min(fwd::SCORE_ROWS), &mut None, &mut arena::NoEviction)?;
            let ms = s.elapsed().as_secs_f64() * 1e3;
            eng.kv.truncate(n).map_err(|e| e.to_string())?;
            let c = eng.timer.borrow_mut().as_mut().map(|t| t.take()).unwrap_or_default();
            if rep > 0 {
                v.push(ms);
                for (k, x) in c {
                    match vcomp.iter_mut().find(|y: &&mut (&str, f64)| y.0 == k) {
                        Some(y) => y.1 += x / 5.0,
                        None => vcomp.push((k, x / 5.0)),
                    }
                }
            }
        }
        let m = util::median(&mut v);
        println!("verify step of {t} rows at {ctx}: {m:.2} ms (median of 5); GPU by component: {}",
                 vcomp.iter().map(|(k, x)| format!("{}={:.2}", k.split(' ').next().unwrap_or(k), x)).collect::<Vec<_>>().join(" "));
        vcomp.clear();
        println!("RESULT {{\"what\":\"verify\",\"ctx\":{ctx},\"rows\":{t},\"ms\":{m:.4}}}");
    }
    // one prefill chunk at this depth
    {
        let tm = eng.cfg.t_max as usize;
        let s = Instant::now();
        eng.forward(&ids[ctx + 32..ctx + 32 + tm], 1, &mut None, &mut arena::NoEviction)?;
        let secs = s.elapsed().as_secs_f64();
        println!("prefill chunk of {tm} tokens at depth {ctx}: {:.3} s = {:.1} tok/s", secs, tm as f64 / secs);
        let c = eng.timer.borrow_mut().as_mut().map(|t| t.take()).unwrap_or_default();
        for (k, v) in &c {
            println!("  prefill {:<50} {:>9.3} ms", k, v);
        }
        println!("RESULT {{\"what\":\"prefill_chunk\",\"ctx\":{ctx},\"rows\":{tm},\"tok_s\":{:.2}}}", tm as f64 / secs);
    }
    let used = (total - free0) as f64 / MIB as f64;
    {
        let st = eng.rt.elastic.stats();
        let mib = |b: u64| b as f64 / MIB as f64;
        let slots_end = st.highest_used_unit_end.unwrap_or(st.base);
        let kv_bytes = st.kv_used * st.kv_unit;
        let free = st.boundary.saturating_sub(slots_end) + st.kv_carved.saturating_sub(st.kv_used) * st.kv_unit;
        println!("arena accounting at n = {}: arena {:.0} MiB = fixed (weights, tables, scratch) {:.0} MiB + experts {} x {:.2} MiB + KV {} units x {:.2} MiB = {:.0} MiB, free room {:.0} MiB (elastic base {:.0}, boundary {:.0}, end {:.0} MiB)",
                 eng.kv.n, mib(eng.cfg.arena_bytes), mib(st.base), st.units_used, mib(st.unit), st.kv_used, mib(st.kv_unit), mib(kv_bytes),
                 mib(free), mib(st.base), mib(st.boundary), mib(st.end));
    }
    println!("RESULT {{\"what\":\"fwd\",\"ctx\":{ctx},\"load_s\":{load_s:.2},\"prefill_tok_s\":{:.2},\"decode_ms\":{wall:.3},\"device_used_mib\":{used:.0},\"modes\":\"{:?}\",\"kv\":\"{:?}\"}}",
             prefill_rate, eng.modes, eng.cfg.kv);
    Ok(())
}
