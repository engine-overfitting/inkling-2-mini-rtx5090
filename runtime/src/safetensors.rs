//! Safetensors header: `u64 n | n bytes of JSON | data`. Only the header is parsed here; data is read
//! by the loader at absolute file offsets. The JSON reader covers what safetensors headers use
//! (objects, arrays, strings, integers, null/bool) and nothing more.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Absolute byte offset in the file (header already added).
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct Header {
    pub data_start: u64,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl Header {
    pub fn read(path: &Path) -> Result<Header, String> {
        let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(n);
        if n > 100 << 20 {
            return Err(format!("implausible header length {n}"));
        }
        let mut buf = vec![0u8; n as usize];
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Header::parse(&buf, 8 + n)
    }

    pub fn parse(json: &[u8], data_start: u64) -> Result<Header, String> {
        let v = Parser { s: json, i: 0 }.parse_document()?;
        let Json::Obj(map) = v else { return Err("header is not an object".into()) };
        let mut tensors = BTreeMap::new();
        for (name, t) in map {
            if name == "__metadata__" {
                continue;
            }
            let get = |k: &str| match &t {
                Json::Obj(m) => m.iter().find(|(kk, _)| kk == k).map(|(_, v)| v),
                _ => None,
            };
            let dtype = match get("dtype") {
                Some(Json::Str(s)) => s.clone(),
                _ => return Err(format!("{name}: no dtype")),
            };
            let ints = |v: Option<&Json>| -> Result<Vec<u64>, String> {
                match v {
                    Some(Json::Arr(a)) => a
                        .iter()
                        .map(|x| match x {
                            Json::Int(i) => Ok(*i),
                            _ => Err(format!("{name}: non-integer")),
                        })
                        .collect(),
                    _ => Err(format!("{name}: missing array")),
                }
            };
            let shape = ints(get("shape"))?;
            let off = ints(get("data_offsets"))?;
            if off.len() != 2 || off[1] < off[0] {
                return Err(format!("{name}: bad data_offsets"));
            }
            tensors.insert(
                name.clone(),
                TensorInfo { name, dtype, shape, offset: data_start + off[0], bytes: off[1] - off[0] },
            );
        }
        Ok(Header { data_start, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors.get(name).ok_or_else(|| format!("tensor not found: {name}"))
    }
}

/// Parse a JSON document (the subset safetensors headers and our metadata files use).
pub fn parse_json(s: &[u8]) -> Result<Json, String> {
    Parser { s, i: 0 }.parse_document()
}

impl Json {
    /// Member of an object by key.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(u64),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn parse_document(mut self) -> Result<Json, String> {
        let v = self.value()?;
        self.ws();
        // safetensors pads the header with spaces; anything else after the value is an error
        if self.i != self.s.len() {
            return Err(format!("trailing bytes at {}", self.i));
        }
        Ok(v)
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("json: {what} at byte {}", self.i))
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            self.err(&format!("expected '{}'", c as char))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let mut m = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(m));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.eat(b':')?;
                    m.push((k, self.value()?));
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(m));
                        }
                        _ => return self.err("expected , or }"),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(a));
                        }
                        _ => return self.err("expected , or ]"),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'n') if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(Json::Null)
            }
            Some(b't') if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(Json::Bool(true))
            }
            Some(b'f') if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(Json::Bool(false))
            }
            Some(c) if c.is_ascii_digit() || *c == b'-' => {
                let st = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[st..self.i]).unwrap();
                if let Ok(u) = t.parse::<u64>() {
                    Ok(Json::Int(u))
                } else {
                    t.parse::<f64>().map(Json::Num).or_else(|_| self.err("bad number"))
                }
            }
            _ => self.err("unexpected byte"),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        if self.s.get(self.i) != Some(&b'"') {
            return self.err("expected string");
        }
        self.i += 1;
        let mut out = Vec::new();
        loop {
            match self.s.get(self.i) {
                None => return self.err("unterminated string"),
                Some(b'"') => {
                    self.i += 1;
                    return String::from_utf8(out).or_else(|_| self.err("invalid utf-8"));
                }
                Some(b'\\') => {
                    let c = *self.s.get(self.i + 1).ok_or("json: dangling escape")?;
                    self.i += 2;
                    match c {
                        b'"' | b'\\' | b'/' => out.push(c),
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let h = std::str::from_utf8(self.s.get(self.i..self.i + 4).ok_or("json: short \\u")?)
                                .map_err(|e| e.to_string())?;
                            let cp = u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
                            self.i += 4;
                            let ch = char::from_u32(cp).unwrap_or('\u{fffd}');
                            let mut b = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut b).as_bytes());
                        }
                        _ => return self.err("bad escape"),
                    }
                }
                Some(&c) => {
                    out.push(c);
                    self.i += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_header() {
        let j = br#"{"__metadata__":{"format":"pt"},"a.w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},
                    "b":{"dtype":"U8","shape":[],"data_offsets":[12,13]}}   "#;
        let h = Header::parse(j, 100).unwrap();
        assert_eq!(h.tensors.len(), 2);
        let a = h.get("a.w").unwrap();
        assert_eq!((a.offset, a.bytes, a.shape.clone()), (100, 12, vec![2, 3]));
        assert_eq!(h.get("b").unwrap().shape.len(), 0);
    }

    #[test]
    fn rejects_garbage() {
        assert!(Header::parse(b"{\"a\":{\"dtype\":1}}", 8).is_err());
        assert!(Header::parse(b"{\"a\" 1}", 8).is_err());
        assert!(Header::parse(b"{} x", 8).is_err());
    }

    #[test]
    fn json_escapes_and_numbers() {
        let v = Parser { s: b"[\"a\\\"b\\u00e9\", -1.5e2, 7, null, true]", i: 0 }.parse_document().unwrap();
        assert_eq!(
            v,
            Json::Arr(vec![Json::Str("a\"b\u{e9}".into()), Json::Num(-150.0), Json::Int(7), Json::Null, Json::Bool(true)])
        );
    }
}
