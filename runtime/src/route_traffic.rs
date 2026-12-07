//! Read-only, untimed attribution. The sampled verifier arms exactly one following target forward.
use super::{visits, Engine, ResidencyManager};
use crate::cuda::{self, DeviceBuffer, Stream};
use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs::{File, OpenOptions},
    io::Write,
};

const LAYERS: usize = 24;
const VISITS: usize = 48;
const ROWS: usize = 16;
const TOP: usize = 8;

pub(super) struct RouteTraffic {
    output: File,
    ids: DeviceBuffer,
    selected: BTreeSet<usize>,
    next_round: usize,
    armed: Option<usize>,
    active: Option<Sample>,
}

struct Sample {
    round: usize,
    position: u64,
    input: Vec<u32>,
    cold: Vec<usize>,
    layers: Vec<usize>,
}

fn rounds(spec: &str) -> Result<BTreeSet<usize>, String> {
    let mut out = BTreeSet::new();
    for part in spec.split(',') {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let parse = |v: &str| {
            v.parse::<usize>()
                .map_err(|_| format!("invalid route traffic round {v:?}"))
        };
        let (a, b) = (parse(a)?, parse(b)?);
        if b < a || b - a > 10000 {
            return Err(format!("invalid route traffic range {part:?}"));
        }
        out.extend(a..=b);
    }
    Ok(out)
}

impl RouteTraffic {
    pub(super) fn configured() -> Result<Option<RefCell<Self>>, String> {
        let Some(path) = std::env::var_os("INKLING_ROUTE_TRAFFIC_OUT") else {
            return Ok(None);
        };
        let spec = std::env::var("INKLING_ROUTE_TRAFFIC_ROUNDS")
            .unwrap_or_else(|_| "0-15,48-55,96-103".into());
        let selected = rounds(&spec)?;
        let ids = DeviceBuffer::alloc(VISITS * ROWS * TOP * 4).map_err(|e| e.to_string())?;
        let output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        Ok(Some(RefCell::new(Self {
            output,
            ids,
            selected,
            next_round: 0,
            armed: None,
            active: None,
        })))
    }

    pub(super) fn begin(
        &mut self,
        position: u64,
        input: &[u32],
        manager: Option<&ResidencyManager>,
    ) -> Result<(), String> {
        let Some(round) = self.armed.take() else {
            return Ok(());
        };
        if self.active.is_some() || input.is_empty() || input.len() > ROWS {
            return Err("invalid route traffic forward".into());
        }
        let cold = (0..LAYERS * 128)
            .filter(|&key| manager.is_some_and(|m| !m.is_resident(key)))
            .collect();
        self.active = Some(Sample {
            round,
            position,
            input: input.to_vec(),
            cold,
            layers: Vec::with_capacity(VISITS),
        });
        Ok(())
    }

    pub(super) fn visit(
        &mut self,
        layer: usize,
        rows: usize,
        src: u64,
        stream: &Stream,
    ) -> Result<(), String> {
        let Some(s) = &mut self.active else {
            return Ok(());
        };
        if s.layers.len() >= VISITS || rows != s.input.len() {
            return Err("route traffic visit shape mismatch".into());
        }
        let bytes = rows * TOP * 4;
        let dst = self.ids.ptr + (s.layers.len() * bytes) as u64;
        cuda::memcpy_dtod_async(dst, src, bytes, stream).map_err(|e| e.to_string())?;
        s.layers.push(layer);
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<(), String> {
        let Some(s) = self.active.take() else {
            return Ok(());
        };
        if !s
            .layers
            .iter()
            .copied()
            .eq(visits().into_iter().map(|v| v.layer))
        {
            return Err("route traffic capture did not match all 48 actual visits".into());
        }
        let mut bytes = vec![0u8; VISITS * s.input.len() * TOP * 4];
        cuda::memcpy_dtoh(&mut bytes, self.ids.ptr).map_err(|e| e.to_string())?;
        let ids: Vec<_> = bytes
            .chunks_exact(4)
            .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        if ids.iter().any(|&v| !(0..128).contains(&v)) {
            return Err("invalid selected expert in route traffic".into());
        }
        writeln!(self.output, "{{\"round\":{},\"n0\":{},\"rows\":{},\"input_ids\":{:?},\"cold_keys\":{:?},\"layers\":{:?},\"ids\":{:?}}}",
            s.round,s.position,s.input.len(),s.input,s.cold,s.layers,ids).map_err(|e|e.to_string())?;
        self.output.flush().map_err(|e| e.to_string())
    }
}

impl Engine {
    pub(crate) fn arm_route_traffic(&mut self) {
        if let Some(cell) = self.route_traffic.as_mut() {
            let trace = cell.get_mut();
            trace.armed = trace
                .selected
                .contains(&trace.next_round)
                .then_some(trace.next_round);
            trace.next_round += 1;
        }
    }
}

impl Engine {
    /// Benchmark-only cumulative counts, independent of automatic placement and its clearing schedule.
    pub fn bench_start_document_counts(&mut self) -> Result<(), String> {
        if self.kv.n != 0 || self.document_hits.is_some() {
            return Err("document counters must start exactly once on an empty engine".into());
        }
        let hits = DeviceBuffer::alloc(24 * 128 * 4).map_err(|e| e.to_string())?;
        cuda::memset_d8_async(hits.ptr, 0, hits.bytes, self.stream()).map_err(|e| e.to_string())?;
        self.document_hits = Some(hits);
        Ok(())
    }

    pub fn bench_document_counts(&self) -> Result<Vec<u32>, String> {
        let b = self
            .document_hits
            .as_ref()
            .ok_or("document counters were not enabled")?;
        self.stream().synchronize().map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; b.bytes];
        cuda::memcpy_dtoh(&mut raw, b.ptr).map_err(|e| e.to_string())?;
        Ok(raw
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    }
}
