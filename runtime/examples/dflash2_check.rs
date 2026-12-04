//! Task dflash2-engine: per-op check data for the device DFlash 2 draft against the PyTorch reference
//! (experiments/dflash2/check_ops.py). Teacher-forced: the ids file (document/prompt + generated text, as
//! dspark-large-tree's `ids_<i>_<name>_s<seed>_p<fed>.u32`) is fed in chunks of --chunk rows with feature taps; after
//! every chunk that ends inside the generated text the draft context takes the chunk's features and one round is
//! drafted at the frontier with anchor = the next true token. Writes taps (as dfl_taps), and per round the anchor
//! position, final hidden rows [8, 2304] BF16, candidates / unary [7, 16], selector scores [7, 16, 16] and drawn ids.
//!   dflash2_check --ids FILE --out DIR [--chunk 256] [--back 2304] [--rounds 16] [--draft model.safetensors]
use inkling_rt::dflash2::DFlash2;
use inkling_rt::fwd::{full_config, Arith, Engine, Modes};
use inkling_rt::kv::Dtype;
use inkling_rt::session::Session;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut a: HashMap<String, String> = HashMap::new();
    for kv in v.chunks(2) { a.insert(kv[0].trim_start_matches("--").to_string(), kv.get(1).cloned().unwrap_or_default()); }
    let ids_path = PathBuf::from(a.get("ids").ok_or("--ids")?);
    let out = PathBuf::from(a.get("out").ok_or("--out")?);
    let chunk: usize = a.get("chunk").map_or(Ok(256), |x| x.parse()).map_err(|e| format!("{e}"))?;
    let back: usize = a.get("back").map_or(Ok(2304), |x| x.parse()).map_err(|e| format!("{e}"))?;
    let rounds: usize = a.get("rounds").map_or(Ok(16), |x| x.parse()).map_err(|e| format!("{e}"))?;
    let ws = std::env::var("WS").map_err(|_| "source env.sh")?;
    let draft = PathBuf::from(a.get("draft").cloned().unwrap_or(format!("{ws}/.cache/artifacts/existing-drafters/dflash2/model.safetensors")));
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let stem = ids_path.file_stem().unwrap().to_string_lossy().to_string();
    let fed: usize = stem.rsplit("_p").next().ok_or("no _p")?.parse().map_err(|e| format!("{stem}: {e}"))?;
    let b = fs::read(&ids_path).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let snapshot = PathBuf::from(std::env::var_os("INKLING_SNAPSHOT").ok_or("source env")?);
    let fast = Arith::Fast;
    let modes = Modes { projections: fast, unembedding: fast, experts: fast, global_attention: fast, local_attention: fast, small_ops: fast };
    let cfg = full_config(snapshot, Dtype::Fp8, 8192, chunk as u32, (0..24).collect(), 22000);
    let mut eng = Engine::new(cfg)?;
    eng.modes = modes;
    eng.use_graph = true;
    eng.set_dspark_feature_capacity(chunk)?;
    let mut dfl = DFlash2::load(&eng, &draft, chunk)?;
    println!("READY dflash2 fmt={:?} weight_mib={:.1} state_mib={:.1}", dfl.fmt, dfl.weight_bytes() as f64 / 1048576.0,
        dfl.state_bytes() as f64 / 1048576.0);
    dfl.reset_empty(0)?;
    let first = fed.saturating_sub(back);
    let mut session = Session::new(&mut eng)?;
    let mut taps = fs::File::create(out.join(format!("taps_{stem}.bf16"))).map_err(|e| e.to_string())?;
    let mut rec = fs::File::create(out.join(format!("rounds_{stem}.bin"))).map_err(|e| e.to_string())?;
    let mut idx = String::new();
    let (mut pos, mut written, mut done) = (0usize, 0usize, 0usize);
    let mut walked = false;
    for c in ids.chunks(chunk) {
        let (_, view) = session.append_with_features(&mut eng, c)?;
        let view = view.ok_or("missing taps")?;
        if pos + c.len() > first {
            let bytes = view.read_bf16_bytes()?;
            let row = bytes.len() / c.len();
            let skip = first.saturating_sub(pos);
            taps.write_all(&bytes[skip * row..]).map_err(|e| e.to_string())?;
            written += c.len() - skip;
        }
        dfl.append(&view, c.len())?;
        drop(view);
        pos += c.len();
        if pos >= fed && pos < ids.len() && done < rounds {
            let p = dfl.propose(&eng, ids[pos], 0x5eed + pos as u64, 7)?;
            let (h, cand, unary, scores) = dfl.read_debug()?;
            rec.write_all(&(pos as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            rec.write_all(&h).map_err(|e| e.to_string())?;
            for x in &cand { rec.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?; }
            for x in &unary { rec.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?; }
            for x in &scores { rec.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?; }
            for x in &p.ids { rec.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?; }
            idx.push_str(&format!("{pos} "));
            // --walk N: re-walk this round's lattice N times (selector sampler distribution check, walk.bin)
            let walks: usize = a.get("walk").map_or(Ok(0), |x| x.parse()).map_err(|e| format!("{e}"))?;
            let row: Vec<f64> = scores[..16].iter().map(|&x| x as f64).collect();
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = row.iter().map(|x| (x - m).exp()).sum();
            let ent: f64 = -row.iter().map(|x| { let p = (x - m).exp() / z; if p > 0.0 { p * p.ln() } else { 0.0 } }).sum::<f64>();
            if walks > 0 && !walked && ent > 1.0 && done + 1 >= 1 {
                walked = true;
                println!("WALK at {pos}: row-1 entropy {ent:.3} nats, {walks} walks");
                let paths = dfl.walk_test(1 << 40, walks)?;
                let mut wb: Vec<u8> = scores.iter().flat_map(|x| x.to_le_bytes()).collect();
                for p in &paths { for x in p { wb.extend_from_slice(&x.to_le_bytes()); } }
                fs::write(out.join(format!("walk_{stem}.bin")), wb).map_err(|e| e.to_string())?;
            }
            done += 1;
        }
    }
    fs::write(out.join(format!("taps_{stem}.json")), format!("{{\"first_row\":{first},\"rows\":{written},\"fed\":{fed},\"len\":{},\"rounds\":[{}]}}\n",
        ids.len(), idx.trim().replace(' ', ","))).map_err(|e| e.to_string())?;
    println!("CHECK {stem} rounds={done} first={first} rows={written}");
    Ok(())
}
