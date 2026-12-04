//! Task dspark-device-loop: temperature-one speculative verification decided on the device.
//!
//! The decision of `session::sampled_verify::choose` (standard rejection with residual
//! resampling, fp64), computed by two kernels (`kernels/dspark_verify.cu`) over the target logits
//! of the verify forward and the actual proposal rows still on the device. Only an 80-byte
//! decision comes back to the host instead of (k+1) + k full-vocabulary rows.
use crate::cuda::{self, DeviceBuffer, Dim, Function, Module, Stream};
use crate::launch;

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dspark_verify.cubin"));
const NB: u32 = 32;
const DRAW_CTAS: u32 = 320;
/// Largest block (drafts) the device decision takes; task copy-chain-15: 15 (was 7), with kernels/dspark_verify.cu.
pub const MAXK: usize = 15;
const MAXD: usize = 2 * MAXK + 1;
const MAX_STOP: usize = 8;
// Ctrl in the kernel: 4 f64 + 4 u32 + (MAXK + 1) u32
const CTRL_BYTES: usize = 32 + 16 + 4 * (MAXK + 1);
// Decision: status, accepted, len, tokens[MAXK + 1], spare (u32)
const DECISION_BYTES: usize = 4 * (MAXK + 5);

/// The device decision, as `VerifyChoice` plus a status (0 = ok).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceDecision {
    pub status: u32,
    pub accepted: usize,
    pub len: usize,
    pub tokens: [u32; MAXK + 1],
}

impl DeviceDecision {
    pub fn status_text(&self) -> &'static str {
        match self.status {
            0 => "ok",
            1 => "invalid logit (NaN or +inf)",
            2 => "empty support",
            3 => "draft token outside its proposal support",
            4 => "empty residual",
            5 => "draft id outside the vocabulary",
            _ => "unknown",
        }
    }
}

/// The decision launches with everything but the block fixed, for the end of the verify forward
/// (task dspark-device-loop): the target forward enqueues it right after its logits, inside the
/// captured graph segment, so the decision costs no extra host synchronization. k = rows - 1 and
/// position = n0 + 1 are taken from the forward itself.
#[derive(Clone, Copy)]
pub struct DecisionTail {
    norm: Function, draw: Function,
    q: u64, ids: u64, seed: u64, stop: u64, nstop: i32,
    /// the frontier of the verify forward this tail belongs to
    pub(crate) n0: u64,
    part: u64, bad: u64, ctrl: u64, pv: u64, pi: u64, flag: u64, out: u64, counters: u64,
}
impl DecisionTail {
    pub(crate) fn enqueue(&self, stream: &Stream, p: u64, rows: usize, vocab: usize, n0: u64) -> Result<(), String> {
        let k = rows.checked_sub(1).filter(|&k| k <= MAXK).ok_or("decision tail: bad block")?;
        let (k_, v_, position) = (k as i32, vocab as i32, n0 + 1);
        let (c0, c1) = (self.counters, self.counters + 4);
        launch!(self.norm, Dim::new((NB, 2 * k as u32 + 1, 1), 256, 0), stream;
            p, self.q, self.ids, k_, v_, self.seed, position, self.stop, self.nstop, self.part, self.bad, self.ctrl, c0).map_err(e)?;
        launch!(self.draw, Dim::new((DRAW_CTAS, 1, 1), 256, 0), stream;
            p, self.q, v_, self.seed, position, self.ctrl, self.pv, self.pi, self.flag, self.out, c1).map_err(e)
    }
}

pub struct DeviceVerifier {
    norm: Function,
    draw: Function,
    part: DeviceBuffer,
    bad: DeviceBuffer,
    ctrl: DeviceBuffer,
    pv: DeviceBuffer,
    pi: DeviceBuffer,
    flag: DeviceBuffer,
    out: DeviceBuffer,
    counters: DeviceBuffer,
    stop: DeviceBuffer,
    stop_host: std::cell::Cell<([u32; MAX_STOP], usize)>,
    _module: Module,
}

fn e(x: impl std::fmt::Display) -> String { x.to_string() }

impl DeviceVerifier {
    pub fn load() -> Result<Self, String> {
        let module = Module::load(CUBIN).map_err(e)?;
        let alloc = |n: usize| -> Result<DeviceBuffer, String> {
            let b = DeviceBuffer::alloc(n).map_err(e)?;
            cuda::memset_d8(b.ptr, 0, n).map_err(e)?;
            Ok(b)
        };
        Ok(Self {
            norm: module.function("dv_norm").map_err(e)?,
            draw: module.function("dv_draw").map_err(e)?,
            part: alloc(MAXD * NB as usize * 16)?,
            bad: alloc(MAXD * 4)?,
            ctrl: alloc(CTRL_BYTES)?,
            pv: alloc(DRAW_CTAS as usize * 8)?,
            pi: alloc(DRAW_CTAS as usize * 4)?,
            flag: alloc(4)?,
            out: alloc(DECISION_BYTES)?,
            counters: alloc(8)?,
            stop: alloc(MAX_STOP * 4)?,
            stop_host: std::cell::Cell::new(([0; MAX_STOP], usize::MAX)),
            _module: module,
        })
    }

    /// Enqueue the decision on `stream` (no synchronization). p: k+1 target rows, q: k proposal
    /// rows ([k, vocab] f32, contiguous), ids: the k draft ids (device u32). `position` is the
    /// absolute index of the token predicted by p row 0 (the host verifier's `first_position`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue(&self, stream: &Stream, p: u64, q: u64, ids: u64, k: usize, vocab: usize,
                   seed: u64, position: u64, stop: &[u32]) -> Result<(), String> {
        if k > MAXK || stop.len() > MAX_STOP { return Err("device verifier: block or stop list too large".into()); }
        self.upload_stop(stop)?;
        let (k_, v_, ns) = (k as i32, vocab as i32, stop.len() as i32);
        let (c0, c1) = (self.counters.ptr, self.counters.ptr + 4);
        launch!(self.norm, Dim::new((NB, 2 * k as u32 + 1, 1), 256, 0), stream;
            p, q, ids, k_, v_, seed, position, self.stop.ptr, ns, self.part.ptr, self.bad.ptr, self.ctrl.ptr, c0).map_err(e)?;
        launch!(self.draw, Dim::new((DRAW_CTAS, 1, 1), 256, 0), stream;
            p, q, v_, seed, position, self.ctrl.ptr, self.pv.ptr, self.pi.ptr, self.flag.ptr, self.out.ptr, c1).map_err(e)?;
        Ok(())
    }

    /// The fused form of `enqueue` (see DecisionTail). The stop list is uploaded now.
    pub fn tail(&self, n0: u64, q: u64, ids: u64, seed: u64, stop: &[u32]) -> Result<DecisionTail, String> {
        if stop.len() > MAX_STOP { return Err("device verifier: stop list too large".into()); }
        self.upload_stop(stop)?;
        Ok(DecisionTail { n0, norm: self.norm, draw: self.draw, q, ids, seed, stop: self.stop.ptr, nstop: stop.len() as i32,
            part: self.part.ptr, bad: self.bad.ptr, ctrl: self.ctrl.ptr, pv: self.pv.ptr, pi: self.pi.ptr,
            flag: self.flag.ptr, out: self.out.ptr, counters: self.counters.ptr })
    }

    fn upload_stop(&self, stop: &[u32]) -> Result<(), String> {
        let (cached, n) = self.stop_host.get();
        if n != stop.len() || cached[..stop.len()] != *stop {
            let mut a = [0u32; MAX_STOP];
            a[..stop.len()].copy_from_slice(stop);
            let bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            cuda::memcpy_htod(self.stop.ptr, &bytes).map_err(e)?;
            self.stop_host.set((a, stop.len()));
        }
        Ok(())
    }

    /// Read the decision a fused tail left (the forward has synchronized its stream).
    pub fn read_done(&self) -> Result<DeviceDecision, String> {
        let mut b = [0u8; DECISION_BYTES];
        cuda::memcpy_dtoh(&mut b, self.out.ptr).map_err(e)?;
        Ok(Self::parse(&b))
    }
    fn parse(b: &[u8; DECISION_BYTES]) -> DeviceDecision {
        let w = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        let mut tokens = [0u32; MAXK + 1];
        for (i, t) in tokens.iter_mut().enumerate() { *t = w(3 + i); }
        DeviceDecision { status: w(0), accepted: w(1) as usize, len: w(2) as usize, tokens }
    }

    /// Read the decision of the last enqueue (synchronizes `stream`).
    pub fn read(&self, stream: &Stream) -> Result<DeviceDecision, String> {
        stream.synchronize().map_err(e)?;
        self.read_done()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decide(&self, stream: &Stream, p: u64, q: u64, ids: u64, k: usize, vocab: usize,
                  seed: u64, position: u64, stop: &[u32]) -> Result<DeviceDecision, String> {
        self.enqueue(stream, p, q, ids, k, vocab, seed, position, stop)?;
        self.read(stream)
    }
}
