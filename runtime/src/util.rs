//! Small host-side helpers: number formats for CPU references, a PRNG, statistics, argument parsing.

use std::collections::HashMap;

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
/// Round to nearest even.
pub fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}
/// OCP fp8 e4m3 (no infinities; S.1111.111 is NaN).
pub fn e4m3_to_f64(b: u8) -> f64 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f64;
    if e == 15 && m == 7.0 {
        return f64::NAN;
    }
    if e == 0 {
        s * m / 8.0 * 2f64.powi(-6)
    } else {
        s * (1.0 + m / 8.0) * 2f64.powi(e - 7)
    }
}
pub fn e2m1_to_f64(n: u8) -> f64 {
    const V: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = V[(n & 7) as usize];
    if n & 8 != 0 { -v } else { v }
}

/// xorshift64; deterministic test vectors.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as u32
    }
    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f32 {
        self.next_u32() as f32 / 2147483648.0 - 1.0
    }
}

pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
pub fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// `--key value` and `--flag` arguments after a subcommand.
pub struct Args {
    pub cmd: String,
    kv: HashMap<String, String>,
}
impl Args {
    pub fn parse(argv: &[String]) -> Result<Args, String> {
        let cmd = argv.first().cloned().unwrap_or_else(|| "help".into());
        let mut kv = HashMap::new();
        let mut i = 1;
        while i < argv.len() {
            let k = argv[i].strip_prefix("--").ok_or_else(|| format!("unexpected argument {}", argv[i]))?;
            if i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                kv.insert(k.to_string(), argv[i + 1].clone());
                i += 2;
            } else {
                kv.insert(k.to_string(), "1".into());
                i += 1;
            }
        }
        Ok(Args { cmd, kv })
    }
    pub fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    pub fn flag(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }
    pub fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, String> {
        match self.kv.get(k) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("--{k}: cannot parse {v}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_formats() {
        assert_eq!(e4m3_to_f64(0x38), 1.0); // e=7, m=0
        assert_eq!(e4m3_to_f64(0x7e), 448.0); // max normal
        assert_eq!(e4m3_to_f64(0x01), 2f64.powi(-9)); // min subnormal
        assert!(e4m3_to_f64(0x7f).is_nan());
        assert_eq!(e4m3_to_f64(0xb8), -1.0);
        assert_eq!(e2m1_to_f64(0x7), 6.0);
        assert_eq!(e2m1_to_f64(0xb), -1.5);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(f32_to_bf16(3.140625)), 3.140625);
        // ties to even: 1 + 2^-8 is halfway between two bf16 values -> rounds to 1.0
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
    }

    #[test]
    fn args() {
        let a = Args::parse(&["bench".into(), "--arena-mib".into(), "4096".into(), "--buffered".into()]).unwrap();
        assert_eq!(a.cmd, "bench");
        assert_eq!(a.num("arena-mib", 0u64).unwrap(), 4096);
        assert!(a.flag("buffered"));
        assert!(!a.flag("x"));
    }
}

/// Task engine-start-time: phase marks of the process start. With INKLING_START_LOG=1 each mark prints
/// `START <what> dt_ms=<since the previous mark> t_ms=<since the first mark>` to stderr; the first mark also prints
/// the process age (from /proc, 10 ms resolution), which covers exec, dynamic loading and the caller's setup.
pub fn start_mark(what: &str) {
    use std::sync::Mutex;
    use std::time::Instant;
    static LAST: Mutex<Option<(Instant, Instant)>> = Mutex::new(None);
    if std::env::var("INKLING_START_LOG").map_or(true, |v| v != "1") { return; }
    let now = Instant::now();
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (first, last) = g.get_or_insert_with(|| {
        eprintln!("START process_age_ms={:.0} (at the first mark)", process_age_ms().unwrap_or(-1.0));
        (now, now)
    });
    eprintln!("START {what} dt_ms={:.1} t_ms={:.1}", (now - *last).as_secs_f64() * 1e3, (now - *first).as_secs_f64() * 1e3);
    *last = now;
}

/// Milliseconds since this process started (/proc/self/stat starttime against /proc/uptime; clock ticks of 10 ms).
pub fn process_age_ms() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // fields after the command name (which may contain spaces) start at field 3
    let rest = &stat[stat.rfind(')')? + 2..];
    let start_ticks: f64 = rest.split_whitespace().nth(19)?.parse().ok()?;
    let up: f64 = std::fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse().ok()?;
    Some((up - start_ticks / 100.0) * 1e3)
}
