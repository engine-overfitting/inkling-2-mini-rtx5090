//! Run save and load in separate gpu-run processes; exact bytes and replay, no speed claim.
//! Example: --mode save --ids-u32 PATH --prefix 122 --pending 1 --image DIR --out DIR
//! Then --mode load --image DIR --expected SAVE_OUT --out NEW_DIR with matching geometry.
use inkling_rt::{
    arena::MIB,
    fwd::{self, Arith, Engine, Modes},
    kv::Dtype,
    residency::{ResidencyConfig, ResidencyMode},
    session::{Receipt, Sampling, Session},
    session_image::ImageReceipt,
};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
type Opt = BTreeMap<String, String>;
fn io<T>(x: std::io::Result<T>) -> Result<T, String> {
    x.map_err(|e| e.to_string())
}
fn quote(s: &str) -> String {
    format!(
        "\"{}\"",
        s.chars()
            .map(|c| match c {
                '"' => "\\\"".into(),
                '\\' => "\\\\".into(),
                c if c < ' ' => format!("\\u{:04x}", c as u32),
                c => c.to_string(),
            })
            .collect::<String>()
    )
}
fn args() -> Result<Opt, String> {
    let mut a = std::env::args().skip(1);
    let mut o = Opt::new();
    while let Some(k) = a.next() {
        if ![
            "--mode",
            "--ids-u32",
            "--prefix",
            "--pending",
            "--generate",
            "--image",
            "--out",
            "--expected",
            "--capacity",
            "--t-max",
            "--arena-mib",
            "--expert-budget-mib",
            "--kv",
            "--temperature",
            "--seed",
            "--empty-restore-check",
            "--measure-api",
            "--attach-cache",
            "--progress-chunks",
        ]
        .contains(&k.as_str())
        {
            return Err(format!("unknown {k}"));
        }
        if o.insert(k, a.next().ok_or("missing option value")?)
            .is_some()
        {
            return Err("duplicate option".into());
        }
    }
    Ok(o)
}
fn number(o: &Opt, k: &str, d: u64) -> Result<u64, String> {
    o.get(k)
        .map(|s| s.parse().map_err(|_| format!("bad {k}")))
        .unwrap_or(Ok(d))
}
fn required<'a>(o: &'a Opt, k: &str) -> Result<&'a str, String> {
    o.get(k)
        .map(String::as_str)
        .ok_or_else(|| format!("missing {k}"))
}
fn artifact(p: &Path, fresh: bool) -> Result<PathBuf, String> {
    let ws =
        io(PathBuf::from(std::env::var("WS").map_err(|_| "source main env.sh")?).canonicalize())?;
    let parent = io(p.parent().ok_or("missing parent")?.canonicalize())?;
    if !parent.starts_with(ws.join(".cache/artifacts")) {
        return Err("outputs must be under workspace .cache/artifacts".into());
    }
    let p = parent.join(p.file_name().ok_or("missing name")?);
    if fresh && p.exists() {
        return Err("output must be fresh".into());
    }
    if !fresh && io(fs::symlink_metadata(&p))?.file_type().is_symlink() {
        return Err("artifact cannot be a symlink".into());
    }
    Ok(p)
}
fn tokens(path: &Path) -> Result<Vec<u32>, String> {
    let real = io(path.canonicalize())?;
    let ws = PathBuf::from(std::env::var("WS").map_err(|_| "source main env.sh")?);
    if !real.starts_with(ws) {
        return Err("input tokens must be in workspace".into());
    }
    let mut f = io(fs::File::open(path))?;
    let mut b = Vec::new();
    io((&mut f).take(4 * 1_048_576 + 1).read_to_end(&mut b))?;
    if b.len() % 4 != 0 || b.len() > 4 * 1_048_576 {
        return Err("invalid bounded LE-u32 input".into());
    }
    let t = b
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect::<Vec<_>>();
    if t.iter().any(|&x| x as usize >= fwd::VOCAB) {
        return Err("token outside vocabulary".into());
    }
    Ok(t)
}
fn ids_bytes(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn check_file(out: &Path, expected: Option<&Path>, name: &str, bytes: &[u8]) -> Result<(), String> {
    io(fs::write(out.join(name), bytes))?;
    if let Some(e) = expected {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = io(fs::OpenOptions::new()
            .read(true)
            .custom_flags(0x20000 | 0x800)
            .open(e.join(name)))?;
        if !io(f.metadata())?.is_file() {
            return Err("expected artifact must be regular".into());
        }
        let mut b = Vec::new();
        io((&mut f).take(bytes.len() as u64 + 1).read_to_end(&mut b))?;
        if b != bytes {
            return Err(format!("exact mismatch: {name}"));
        }
    }
    Ok(())
}
fn write_status(out: &Path, status: &str, fields: &[(&str, String)]) -> Result<(), String> {
    let mut pairs = vec![format!("\"status\":{}", quote(status))];
    pairs.extend(fields.iter().map(|(k, v)| format!("{}:{v}", quote(k))));
    io(fs::write(
        out.join("result.partial"),
        format!("{{{}}}\n", pairs.join(",")),
    ))?;
    io(fs::rename(
        out.join("result.partial"),
        out.join("result.json"),
    ))
}
fn receipt_fields(r: &ImageReceipt) -> Vec<(&'static str, String)> {
    vec![
        ("manifest_sha256", quote(&r.manifest_sha256)),
        ("computed_len", r.computed_len.to_string()),
        ("token_log_len", r.token_log_len.to_string()),
        ("pending_token_count", r.pending_token_count.to_string()),
        ("state_bytes", r.state_bytes.to_string()),
        ("token_bytes", r.token_bytes.to_string()),
        (
            "transformer_tokens_during_image",
            r.transformer_tokens.to_string(),
        ),
        ("head_recomputations", r.head_recomputations.to_string()),
        ("payload_bytes_read", r.payload_bytes_read.to_string()),
        ("host_source_bytes_verified", r.host_source_bytes_verified.to_string()),
        ("device_bytes_verified", r.device_bytes_verified.to_string()),
        ("weights_sha256", quote(&r.weights_sha256)),
        ("config_sha256", quote(&r.config_sha256)),
        ("computation_sha256", quote(&r.computation_sha256)),
        ("arithmetic_modes", r.arithmetic_modes.to_string()),
        ("slots_moved", r.slots_moved.to_string()),
        ("experts_evicted", r.experts_evicted.to_string()),
    ]
}
// Timer boundaries deliberately stay outside library implementation and do not change its ABI.
fn reservation(n: usize, generate: usize, pending: usize, capacity: u64) -> Result<(), String> {
    let total = n
        .checked_add(generate)
        .and_then(|n| n.checked_add(pending))
        .ok_or("token reservation overflow")?;
    if n == 0 || total as u64 > capacity.min(fwd::MODEL_CONTEXT_TOKENS) {
        return Err("invalid prefix or reserved generation capacity".into());
    }
    Ok(())
}
fn progress_group(t_max: usize, chunks: u64) -> Result<Option<usize>, String> {
    if t_max == 0 {
        return Err("zero chunk size".into());
    }
    if chunks == 0 {
        return Ok(None);
    }
    let count = usize::try_from(chunks).map_err(|_| "progress chunk count overflow")?;
    Ok(Some(
        t_max
            .checked_mul(count)
            .ok_or("progress chunk count overflow")?,
    ))
}
fn phase(name: &str, eng: Option<&Engine>) -> Result<(), String> {
    if let Some(e) = eng {
        let (free, total) = e.rt.ctx.mem_info().map_err(|x| x.to_string())?;
        let kv = e.kv.elastic.stats();
        println!("IMAGE_PHASE phase={name} computed={} device_free_bytes={free} device_total_bytes={total} kv_used={} kv_carved={}",e.kv.n,kv.kv_used,kv.kv_carved);
    } else {
        println!("IMAGE_PHASE phase={name}");
    }
    io(std::io::stdout().flush())
}
fn hash_reader(mut reader: impl Read) -> Result<String, String> {
    let mut child = io(Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn())?;
    let copied = std::io::copy(
        &mut reader,
        &mut child.stdin.take().ok_or("hash stdin missing")?,
    );
    let result = io(child.wait_with_output())?;
    io(copied)?;
    let hash = String::from_utf8_lossy(&result.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    if !result.status.success() || hash.len() != 64 || !hash.bytes().all(|x| x.is_ascii_hexdigit())
    {
        return Err("SHA256 failed".into());
    }
    Ok(hash)
}
#[derive(Debug)]
struct ImageFiles {
    files: Vec<(PathBuf, u64)>,
    payload: u64,
    tokens: u64,
    manifest: u64,
}
impl ImageFiles {
    fn total(&self) -> u64 {
        self.payload + self.tokens + self.manifest
    }
}
fn regular(path: &Path) -> Result<fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt;
    let f = io(fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x20000 | 0x800)
        .open(path))?;
    if !io(f.metadata())?.is_file() {
        return Err("image entry must be regular".into());
    }
    Ok(f)
}
fn numbered_file(name: &str, prefix: &str, digits: usize) -> bool {
    name.strip_prefix(prefix)
        .and_then(|s| s.strip_suffix(".bin"))
        .is_some_and(|n| n.len() == digits && n.bytes().all(|b| b.is_ascii_digit()))
}
fn image_files(path: &Path) -> Result<ImageFiles, String> {
    let mut out = ImageFiles {
        files: vec![],
        payload: 0,
        tokens: 0,
        manifest: 0,
    };
    for entry in io(fs::read_dir(path))? {
        let entry = io(entry)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| "non-UTF8 image name")?;
        let f = regular(&entry.path())?;
        let bytes = io(f.metadata())?.len();
        if numbered_file(&name, "extent-", 6) || numbered_file(&name, "ring-", 3) {
            out.payload = out
                .payload
                .checked_add(bytes)
                .ok_or("payload size overflow")?;
        } else if name == "tokens.u32" {
            out.tokens = bytes;
        } else if name == "manifest.bin" {
            out.manifest = bytes;
        } else {
            return Err("unexpected/incomplete image entry".into());
        }
        out.files.push((entry.path(), bytes));
        if out.files.len() > 4099 + 2 || out.total() > 128 << 30 {
            return Err("image file census exceeds bound".into());
        }
    }
    if out.manifest == 0 || out.files.len() < 5 {
        return Err("incomplete image file census".into());
    }
    out.files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}
fn read_through(files: &ImageFiles) -> Result<u64, String> {
    let mut buffer = vec![0u8; 64 << 20];
    let mut total = 0;
    for (path, expected) in &files.files {
        let mut file = regular(path)?;
        let mut done = 0;
        loop {
            let count = io(file.read(&mut buffer))?;
            if count == 0 {
                break;
            }
            done += count as u64;
            if done > *expected {
                return Err("image grew during read-through".into());
            }
        }
        if done != *expected {
            return Err("image changed during read-through".into());
        }
        total += done;
    }
    Ok(total)
}
fn run(o: &Opt, out: &Path) -> Result<Vec<(&'static str, String)>, String> {
    let mode = required(o, "--mode")?;
    if !["save", "load"].contains(&mode) {
        return Err("mode must be save or load".into());
    }
    let image = artifact(Path::new(required(o, "--image")?), mode == "save")?;
    let expected = if mode == "load" {
        Some(artifact(Path::new(required(o, "--expected")?), false)?)
    } else {
        None
    };
    let capacity = number(o, "--capacity", 8192)?;
    let t = number(o, "--t-max", 256)?;
    let gen = number(o, "--generate", 64)? as usize;
    let pending = number(o, "--pending", 0)?;
    if gen > 64 || pending > 1 || t == 0 || t > 65536 {
        return Err("generate 0..64, pending 0..1, t-max 1..65536 required".into());
    }
    let measure = number(o, "--measure-api", 0)?;
    if measure > 1 {
        return Err("measure-api must be0or1".into());
    }
    if measure == 1
        && (std::env::var("INKLING_IMAGE_QUIET_ADMITTED").as_deref() != Ok("1")
            || std::env::var("GPU_RUN_MEM_MIB").is_err())
    {
        return Err("API timing requires the explicit gpu-run --quiet wrapper".into());
    }
    let cache = o
        .get("--attach-cache")
        .map(String::as_str)
        .unwrap_or("unchanged");
    if !["unchanged", "read-through"].contains(&cache) || (mode == "save" && cache != "unchanged") {
        return Err("invalid attach cache preparation".into());
    }
    let group = progress_group(t as usize, number(o, "--progress-chunks", 0)?)?;
    let prepared_ids = if mode == "save" {
        let mut ids = tokens(Path::new(required(o, "--ids-u32")?))?;
        let n = usize::try_from(number(o, "--prefix", ids.len() as u64)?)
            .map_err(|_| "prefix overflow")?;
        if n > ids.len() {
            return Err("prefix exceeds input file".into());
        }
        reservation(n, gen, pending as usize, capacity)?;
        ids.truncate(n);
        Some(ids)
    } else {
        None
    };
    let seed = number(o, "--seed", 0)?;
    let temperature = o
        .get("--temperature")
        .map(|x| x.parse::<f32>().map_err(|_| "invalid temperature"))
        .transpose()?;
    if temperature.is_some_and(|t| !t.is_finite() || t <= 0.0) {
        return Err("temperature must be finite positive".into());
    }
    let sampling = temperature
        .map(|t| Sampling::Temperature { t, seed })
        .unwrap_or(Sampling::Greedy);
    let kv = match o.get("--kv").map(String::as_str).unwrap_or("fp8") {
        "fp8" => Dtype::Fp8,
        "bf16" => Dtype::Bf16,
        _ => return Err("invalid kv".into()),
    };
    let snapshot =
        PathBuf::from(std::env::var("INKLING_SNAPSHOT").map_err(|_| "source main env.sh")?);
    let cfg = fwd::full_config(
        snapshot,
        kv,
        capacity,
        t as u32,
        (0..24).collect(),
        number(o, "--arena-mib", 24000)?,
    );
    let modes = Modes {
        projections: Arith::Fast,
        experts: Arith::Fast,
        unembedding: Arith::Fast,
        global_attention: Arith::Fast,
        local_attention: Arith::Fast,
        small_ops: Arith::Fast,
    };
    let baseline = io(Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output())?;
    if !baseline.status.success() {
        return Err("GPU baseline query failed".into());
    }
    let binary = io(std::env::current_exe())?;
    let binary_hash = io(Command::new("sha256sum").arg(&binary).output())?;
    if !binary_hash.status.success() {
        return Err("binary hash failed".into());
    }
    let binary_hash = String::from_utf8_lossy(&binary_hash.stdout)
        .split_whitespace()
        .next()
        .ok_or("missing binary hash")?
        .to_string();
    phase("engine-verified-load-start", None)?;
    let engine_start = Instant::now();
    let mut eng = Engine::new_for_images(cfg, modes)?;
    let engine_seconds = engine_start.elapsed().as_secs_f64();
    phase("engine-verified-load-complete", Some(&eng))?;
    let before = eng.rt.ctx.mem_info().map_err(|e| e.to_string())?;
    let residency_start = Instant::now();
    eng.attach_residency(ResidencyConfig {
        resident_bytes: number(o, "--expert-budget-mib", 512)? * MIB,
        max_rows: t as usize,
        mode: ResidencyMode::RouteDma,
        verify_initial_payload: true,
        poison_released_slots: false,
        poison_promotions: false,
    })?;
    let residency_seconds = residency_start.elapsed().as_secs_f64();
    phase("residency-ready", Some(&eng))?;
    let mut s = Session::new(&mut eng)?;
    let empty_check = number(o, "--empty-restore-check", 0)?;
    if empty_check > 1 {
        return Err("empty-restore-check must be 0 or 1".into());
    }
    if empty_check == 1 {
        let (empty, _) = s.snapshot_with_policy(&mut eng, fwd::SnapshotPolicy::Host)?;
        s.append(&mut eng, &[42])?;
        s.restore(&mut eng, empty)?;
        let revision = s.revision;
        if !s.tokens.is_empty() || eng.kv.n != 0 {
            return Err("empty snapshot restore retained context".into());
        }
        if !s
            .generate(&mut eng, 1, Sampling::Greedy, &[])
            .is_err_and(|e| e.contains("empty session"))
        {
            return Err("empty snapshot restored stale logits".into());
        }
        if s.revision != revision || !s.tokens.is_empty() || eng.kv.n != 0 {
            return Err("rejected empty generate mutated metadata".into());
        }
        s.release(&eng, empty)?;
    }
    let mut prefill_receipt_seconds = 0.0;
    let mut prefill_wall_seconds = 0.0;
    if let Some(ids) = prepared_ids.as_ref() {
        phase("prefill-start", Some(&eng))?;
        let start = Instant::now();
        for chunk in ids.chunks(group.unwrap_or(ids.len())) {
            let r = s.append(&mut eng, chunk)?;
            prefill_receipt_seconds += r.wall_ms / 1000.0;
            if group.is_some() {
                phase("prefill-progress", Some(&eng))?;
            }
        }
        prefill_wall_seconds = start.elapsed().as_secs_f64();
        phase("prefill-complete", Some(&eng))?;
        if pending != 0 {
            s.generate(&mut eng, 1, sampling, &[])?;
        }
    }
    let mut cache_read_bytes = 0;
    let cache_start = Instant::now();
    if mode == "load" && cache == "read-through" {
        phase("image-read-through-start", Some(&eng))?;
        cache_read_bytes = read_through(&image_files(&image)?)?;
        phase("image-read-through-complete", Some(&eng))?;
    }
    let cache_seconds = cache_start.elapsed().as_secs_f64();
    phase("image-api-start", Some(&eng))?;
    let api_start = Instant::now();
    let receipt = if mode == "save" {
        s.save_image(&mut eng, &image)?
    } else {
        s.attach_image(&mut eng, &image)?
    };
    let api_seconds = api_start.elapsed().as_secs_f64();
    phase("image-api-complete", Some(&eng))?;
    // File census and output comparisons are outside the measured API interval.
    let files = image_files(&image)?;
    if files.payload != receipt.state_bytes || files.tokens != receipt.token_bytes {
        return Err("image file byte census differs from receipt".into());
    }
    if hash_reader(regular(&image.join("manifest.bin"))?)? != receipt.manifest_sha256 {
        return Err("manifest bytes differ from API receipt".into());
    }
    reservation(receipt.token_log_len, gen, 0, capacity)?;
    if receipt.transformer_tokens != 0
        || receipt.device_bytes_verified != 0
        || (mode == "load" && (receipt.host_source_bytes_verified != receipt.state_bytes
            || receipt.payload_bytes_read != receipt.state_bytes))
    {
        return Err("image verification/no-refill invariant failed".into());
    }
    let frontier = eng.kv.n;
    let revision = s.revision;
    let contract=format!("generation={gen};temperature={temperature:?};seed={seed};modes={};weights={};config={};computation={}\n",
        receipt.arithmetic_modes,receipt.weights_sha256,receipt.config_sha256,receipt.computation_sha256);
    check_file(
        out,
        expected.as_deref(),
        "comparison-contract.txt",
        contract.as_bytes(),
    )?;
    check_file(
        out,
        expected.as_deref(),
        "token-log.u32",
        &ids_bytes(&s.tokens),
    )?;
    check_file(
        out,
        expected.as_deref(),
        "metadata-state.u64",
        &[frontier, s.tokens.len() as u64, revision]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let logits = eng.logits_host(1)?;
    if logits.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite next logits".into());
    }
    check_file(
        out,
        expected.as_deref(),
        "next-logits.f32",
        &logits
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let (generated, r) = if gen > 0 {
        s.generate(&mut eng, gen, sampling, &[])?
    } else {
        (vec![], Receipt::default())
    };
    if generated.len() != gen {
        return Err("short fixed generation".into());
    }
    check_file(
        out,
        expected.as_deref(),
        "continuation.u32",
        &ids_bytes(&generated),
    )?;
    // At most 64 newly computed rows, inside all rollback horizons. Replay is compared too.
    let (rollback, replay, rr) = if gen > 0 {
        let r = s.truncate(&mut eng, frontier as usize)?;
        let (ids, g) = s.generate(&mut eng, gen.min(8), sampling, &[])?;
        (r, ids, g)
    } else {
        (Receipt::default(), vec![], Receipt::default())
    };
    check_file(
        out,
        expected.as_deref(),
        "rollback-continuation.u32",
        &ids_bytes(&replay),
    )?;
    let checker_source_hash = hash_reader(std::io::Cursor::new(include_bytes!(
        "session_image_check.rs"
    )))?;
    let mut fields = receipt_fields(&receipt);
    fields.extend([
        ("checker_version",quote("api-v2")),("checker_source_sha256",quote(&checker_source_hash)),
        ("engine_verified_load_seconds",engine_seconds.to_string()),("residency_setup_seconds",residency_seconds.to_string()),
        ("prefill_append_receipts_seconds",prefill_receipt_seconds.to_string()),("prefill_wall_including_progress_seconds",prefill_wall_seconds.to_string()),
        ("prefill_progress_chunks",number(o,"--progress-chunks",0)?.to_string()),
        ("image_api_seconds",api_seconds.to_string()),("api_timing_quiet_requested",(measure==1).to_string()),
        ("image_api_effective_payload_gib_s",if measure==1{(receipt.state_bytes as f64/(1u64<<30)as f64/api_seconds).to_string()}else{"null".into()}),
        ("image_payload_file_bytes",files.payload.to_string()),("image_token_file_bytes",files.tokens.to_string()),
        ("image_manifest_file_bytes",files.manifest.to_string()),("image_total_file_bytes",files.total().to_string()),
        ("attach_cache_preparation",quote(cache)),("attach_cache_read_through_bytes",cache_read_bytes.to_string()),
        ("attach_cache_preparation_seconds",cache_seconds.to_string()),
        ("cache_limit",quote("read-through requests warm OS cache; cache residency and physical NVMe reads are not established")),
        ("api_timing_scope",quote(if mode=="save"{"complete Session::save_image: drain, D2H, hashes, files, per-file fsync, manifest rename and directory fsync; excludes model load, prefill and output comparisons"}else{"complete Session::attach_image: structure/identity/token validation, allocations, single payload read with actual H2D-source checksum, table publication and head; no payload pre-read or state D2H verification; excludes model load, cache preparation and comparisons"})),
        ("durability_scope",quote("save return includes library fsync of all files and publication directories; pure fsync time is not separately instrumented")),
    ]);
    fields.extend([
        ("mode", quote(mode)),
        ("empty_restore_regression", (empty_check == 1).to_string()),
        (
            "regression_transformer_tokens_before_image",
            empty_check.to_string(),
        ),
        (
            "weight_file_name",
            quote("model-00001-of-00001.safetensors"),
        ),
        ("config_file_name", quote("config.json")),
        (
            "comparison",
            quote(if mode == "load" {
                if gen == 0 {
                    "exact separate-process full-capacity logits; no generation or rollback"
                } else {
                    "exact separate-process continuation and rollback"
                }
            } else {
                "reference prepared; restart comparison pending"
            }),
        ),
        ("image_path", quote(&image.to_string_lossy())),
        ("verified_load_full_checkpoint_hashes", true.to_string()),
        ("capacity", capacity.to_string()),
        ("t_max", t.to_string()),
        ("arena_bytes", eng.cfg.arena_bytes.to_string()),
        ("generation_tokens", gen.to_string()),
        (
            "continuation_computed_tokens",
            r.newly_computed_tokens.to_string(),
        ),
        (
            "rollback_head_recomputations",
            rollback.output_head_recomputations.to_string(),
        ),
        (
            "rollback_computed_tokens",
            rr.newly_computed_tokens.to_string(),
        ),
        (
            "gpu_baseline_csv_name_driver_used_mib_total_mib",
            quote(String::from_utf8_lossy(&baseline.stdout).trim()),
        ),
        ("binary_path", quote(&binary.to_string_lossy())),
        ("binary_sha256", quote(&binary_hash)),
        ("compiled_sm", quote("sm_120a")),
        ("engine_ready_free_bytes", before.0.to_string()),
        ("device_total_bytes", before.1.to_string()),
        (
            "timing_claim",
            quote(if measure == 1 {
                "quiet API effective payload throughput only; not pure storage/DMA bandwidth"
            } else {
                "diagnostic walls only; no quiet throughput claim"
            }),
        ),
        (
            "scope",
            quote(
                "target-only native Session API; direct public kv/rt/mem mutation is unsupported",
            ),
        ),
    ]);
    // Force drain before reporting success; Engine Drop drains again before releasing ownership.
    eng.rt.ctx.synchronize().map_err(|e| e.to_string())?;
    Ok(fields)
}
fn main() {
    let result = (|| {
        let o = args()?;
        let out = artifact(Path::new(required(&o, "--out")?), true)?;
        io(fs::create_dir(&out))?;
        write_status(&out, "partial", &[("claim", quote("not yet validated"))])?;
        match run(&o, &out) {
            Ok(f) => {
                write_status(&out, "passed", &f)?;
                println!("PASS {}", out.display());
                Ok(())
            }
            Err(e) => {
                write_status(&out, "failed", &[("error", quote(&e))])?;
                Err(e)
            }
        }
    })();
    if let Err(e) = result {
        eprintln!("FAIL {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_capacity_is_prefill_only() {
        assert!(reservation(1_048_576, 0, 0, 1_048_576).is_ok());
        assert!(reservation(1_048_576, 1, 0, 1_048_576).is_err());
        assert!(reservation(1_048_576, 0, 1, 1_048_576).is_err());
        assert!(reservation(262144, 64, 0, 1_048_576).is_ok());
        assert!(reservation(usize::MAX, 1, 0, u64::MAX).is_err());
    }
    #[test]
    fn progress_preserves_original_canonical_forward_chunks() {
        for n in [1, 122, 2047, 2048, 2049, 262144, 1_048_576] {
            for t in [64, 256, 2048] {
                let direct = (0..n)
                    .step_by(t)
                    .map(|p| (n - p).min(t))
                    .collect::<Vec<_>>();
                for c in [1, 4, 16] {
                    let g = progress_group(t, c).unwrap().unwrap();
                    let mut grouped = vec![];
                    for p in (0..n).step_by(g) {
                        let len = (n - p).min(g);
                        grouped.extend((0..len).step_by(t).map(|i| (len - i).min(t)));
                    }
                    assert_eq!(grouped, direct);
                }
            }
        }
        assert_eq!(progress_group(2048, 0).unwrap(), None);
        assert!(progress_group(usize::MAX, 2).is_err());
    }
    #[test]
    fn image_census_and_read_through_reject_symlinks_and_growth_contract() {
        let root = PathBuf::from(std::env::var("WS").unwrap())
            .join(".cache/tmp")
            .join(format!("image-api-v2-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for (name, data) in [
            ("manifest.bin", vec![1; 17]),
            ("tokens.u32", vec![2; 4]),
            ("extent-000000.bin", vec![3; 19]),
            ("ring-000.bin", vec![4; 3]),
            ("ring-001.bin", vec![5; 7]),
            ("ring-002.bin", vec![6; 9]),
        ] {
            fs::write(root.join(name), data).unwrap();
        }
        let files = image_files(&root).unwrap();
        assert_eq!(files.payload, 38);
        assert_eq!(files.total(), 59);
        assert_eq!(read_through(&files).unwrap(), 59);
        fs::write(root.join("ring-002.bin"), vec![7; 10]).unwrap();
        assert!(read_through(&files).is_err());
        fs::remove_file(root.join("ring-002.bin")).unwrap();
        std::os::unix::fs::symlink(root.join("ring-001.bin"), root.join("ring-002.bin")).unwrap();
        assert!(image_files(&root).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
