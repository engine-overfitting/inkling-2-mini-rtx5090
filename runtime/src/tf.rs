//! Teacher forcing against dumps of the exact reference (tools/dump_reference.py): at every hook
//! point the engine's tensor is compared with the reference's and (when forcing) replaced by it, so
//! every sublayer runs on the reference's inputs.

use crate::cuda;
use crate::fwd::{DevTensor, Probe, DT};
use crate::safetensors::{parse_json, Json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct Stat {
    pub n: u64,
    pub equal: u64,
    pub max_abs: f64,
    pub max_ref: f64,
    pub sq_err: f64,
    pub sq_ref: f64,
    pub count: u64,
}
impl Stat {
    pub fn exact(&self) -> f64 {
        self.equal as f64 / self.n.max(1) as f64
    }
    pub fn max_rel(&self) -> f64 {
        self.max_abs / self.max_ref.max(1e-30)
    }
    pub fn l2_rel(&self) -> f64 {
        (self.sq_err / self.sq_ref.max(1e-300)).sqrt()
    }
    fn merge(&mut self, o: &Stat) {
        self.n += o.n;
        self.equal += o.equal;
        self.max_abs = self.max_abs.max(o.max_abs);
        self.max_ref = self.max_ref.max(o.max_ref);
        self.sq_err += o.sq_err;
        self.sq_ref += o.sq_ref;
        self.count += o.count;
    }
}

pub struct TfProbe {
    pub root: PathBuf,
    pub call: usize,
    pub force: bool,
    files: BTreeMap<String, (String, Vec<usize>)>,
    /// (point, visit) -> stat, over all calls
    pub stats: BTreeMap<(String, Option<usize>), Stat>,
    pub missing: Vec<String>,
    /// set while forcing a value the engine did not compute (layers not loaded): no statistics
    no_stats: bool,
}

fn decode(raw: &[u8], dt: &str) -> Vec<f64> {
    match dt {
        "bf16" => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64).collect(),
        "f32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "i64" => raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        _ => panic!("dtype {dt}"),
    }
}

impl TfProbe {
    pub fn open(root: &Path, force: bool) -> Result<TfProbe, String> {
        let meta = std::fs::read_to_string(root.join("meta.json")).map_err(|e| format!("{}: {e}", root.display()))?;
        let meta = parse_json(meta.as_bytes())?;
        let mut files = BTreeMap::new();
        if let Some(Json::Obj(m)) = meta.get("files") {
            for (k, v) in m {
                let dt = match v.get("dtype") {
                    Some(Json::Str(s)) => s.clone(),
                    _ => continue,
                };
                let shape = match v.get("shape") {
                    Some(Json::Arr(a)) => a.iter().map(|x| if let Json::Int(i) = x { *i as usize } else { 0 }).collect(),
                    _ => vec![],
                };
                files.insert(k.clone(), (dt, shape));
            }
        }
        Ok(TfProbe { root: root.to_path_buf(), call: 0, force, files, stats: BTreeMap::new(), missing: vec![], no_stats: false })
    }

    pub fn ids(&self, call: usize) -> Result<Vec<u32>, String> {
        let raw = std::fs::read(self.root.join(format!("call{call}/ids.bin"))).map_err(|e| e.to_string())?;
        Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect())
    }
    pub fn n_calls(&self) -> usize {
        (0..).take_while(|c| self.root.join(format!("call{c}")).exists()).count()
    }
    pub fn golden_logits(&self, call: usize) -> Result<(Vec<f64>, usize), String> {
        let key = format!("call{call}/logits.bin");
        let (dt, shape) = self.files.get(&key).ok_or("no logits")?.clone();
        let raw = std::fs::read(self.root.join(&key)).map_err(|e| e.to_string())?;
        Ok((decode(&raw, &dt), shape[0]))
    }

    /// Point name in the engine -> file name of the dump.
    fn file_for(name: &str, visit: Option<usize>) -> String {
        let f = match name {
            "visit_in" => "inputs",
            n => n,
        };
        match visit {
            Some(v) => format!("v{v:02}.{f}.bin"),
            None => format!("{f}.bin"),
        }
    }

    pub fn summary(&self) -> BTreeMap<String, (Stat, Option<usize>, f64)> {
        // per point: merged stat, the visit with the lowest exact fraction, that fraction
        let mut out: BTreeMap<String, (Stat, Option<usize>, f64)> = BTreeMap::new();
        for ((p, v), s) in &self.stats {
            let e = out.entry(p.clone()).or_insert((Stat::default(), None, 2.0));
            e.0.merge(s);
            if s.exact() < e.2 {
                e.2 = s.exact();
                e.1 = *v;
            }
        }
        out
    }
}

impl Probe for TfProbe {
    fn force_only(&mut self, name: &str, visit: Option<usize>, t: &DevTensor) {
        self.no_stats = true;
        self.point(name, visit, t);
        self.no_stats = false;
    }
    fn point(&mut self, name: &str, visit: Option<usize>, t: &DevTensor) {
        let key = format!("call{}/{}", self.call, TfProbe::file_for(name, visit));
        let Some((dt, _shape)) = self.files.get(&key).cloned() else {
            self.missing.push(key);
            return;
        };
        let raw = std::fs::read(self.root.join(&key)).expect("golden file");
        let want = decode(&raw, &dt);
        let mut got_raw = vec![0u8; t.bytes()];
        cuda::memcpy_dtoh(&mut got_raw, t.ptr).expect("dtoh");
        let got: Vec<f64> = match t.dt {
            DT::Bf16 => decode(&got_raw, "bf16"),
            DT::F32 => decode(&got_raw, "f32"),
            DT::I32 => got_raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        };
        // logits: we compute the last rows only
        let want: &[f64] = if want.len() > got.len() { &want[want.len() - got.len()..] } else { &want };
        let n = got.len().min(want.len());
        let mut st = Stat { count: 1, ..Default::default() };
        if got.len() != want.len() {
            self.missing.push(format!("{key}: size {} vs {}", got.len(), want.len()));
        }
        for i in 0..n {
            let (a, b) = (got[i], want[i]);
            st.n += 1;
            if a == b || (a.is_nan() && b.is_nan()) {
                st.equal += 1;
            }
            let d = (a - b).abs();
            st.max_abs = st.max_abs.max(d);
            st.max_ref = st.max_ref.max(b.abs());
            st.sq_err += d * d;
            st.sq_ref += b * b;
        }
        if !self.no_stats {
            self.stats.entry((name.to_string(), visit)).or_default().merge(&st);
        }
        if self.force && got.len() == want.len() && raw.len() >= t.bytes() {
            let bytes: Vec<u8> = match (t.dt, dt.as_str()) {
                (DT::I32, "i64") => want.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect(),
                (DT::Bf16, "bf16") | (DT::F32, "f32") => raw[raw.len() - t.bytes()..].to_vec(),
                (DT::F32, "bf16") => want.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect(),
                (DT::Bf16, "f32") => want.iter().flat_map(|x| crate::util::f32_to_bf16(*x as f32).to_le_bytes()).collect(),
                _ => return,
            };
            cuda::memcpy_htod(t.ptr, &bytes).expect("htod");
        }
    }
}
