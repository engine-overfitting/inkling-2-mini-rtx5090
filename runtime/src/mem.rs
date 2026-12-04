//! Where state bytes live and how they move. The KV manager addresses two spaces by offset:
//! `Dev` (the arena) and `Host` (one pinned host region made at start). `CpuMem` backs both with
//! host vectors so the whole manager is unit-tested without a GPU; `GpuMem` is the real thing:
//! device-to-device batches go through one `batched_copy` kernel launch, host<->device runs through
//! async copies on the same stream, and every call completes before it returns (state operations
//! happen at token boundaries, where the step is not running).

use crate::cuda::{self, Function, Stream};
use crate::launch;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Dev,
    Host,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Loc {
    pub space: Space,
    pub off: u64,
}
impl Loc {
    pub fn dev(off: u64) -> Loc {
        Loc { space: Space::Dev, off }
    }
    pub fn host(off: u64) -> Loc {
        Loc { space: Space::Host, off }
    }
    pub fn add(self, d: u64) -> Loc {
        Loc { space: self.space, off: self.off + d }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub dst: Loc,
    pub src: Loc,
    pub bytes: u64,
}

/// Merge runs that continue each other in both source and destination.
pub fn coalesce(ops: &[CopyOp]) -> Vec<CopyOp> {
    let mut out: Vec<CopyOp> = Vec::with_capacity(ops.len());
    for o in ops.iter().filter(|o| o.bytes > 0) {
        if let Some(l) = out.last_mut() {
            if l.dst.space == o.dst.space
                && l.src.space == o.src.space
                && l.dst.off + l.bytes == o.dst.off
                && l.src.off + l.bytes == o.src.off
            {
                l.bytes += o.bytes;
                continue;
            }
        }
        out.push(*o);
    }
    out
}

pub trait Mem {
    /// Absolute device address of arena offset 0 (what kernels see; 0 for the CPU backend).
    fn dev_base(&self) -> u64;
    /// Execute the copies in order; complete on return.
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String>;
    fn write(&mut self, dst: Loc, data: &[u8]) -> Result<(), String>;
    fn read(&mut self, src: Loc, out: &mut [u8]) -> Result<(), String>;
    fn zero(&mut self, dst: Loc, bytes: u64) -> Result<(), String>;
}

pub struct CpuMem {
    pub dev: Vec<u8>,
    pub host: Vec<u8>,
}
impl CpuMem {
    pub fn new(dev_bytes: usize, host_bytes: usize) -> CpuMem {
        CpuMem { dev: vec![0; dev_bytes], host: vec![0; host_bytes] }
    }
    fn buf(&mut self, s: Space) -> &mut Vec<u8> {
        match s {
            Space::Dev => &mut self.dev,
            Space::Host => &mut self.host,
        }
    }
}
impl Mem for CpuMem {
    fn dev_base(&self) -> u64 {
        0
    }
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        for o in coalesce(ops) {
            let (s, d, n) = (o.src.off as usize, o.dst.off as usize, o.bytes as usize);
            if o.src.space == o.dst.space {
                self.buf(o.src.space).copy_within(s..s + n, d);
            } else {
                let tmp = self.buf(o.src.space)[s..s + n].to_vec();
                self.buf(o.dst.space)[d..d + n].copy_from_slice(&tmp);
            }
        }
        Ok(())
    }
    fn write(&mut self, dst: Loc, data: &[u8]) -> Result<(), String> {
        let d = dst.off as usize;
        self.buf(dst.space)[d..d + data.len()].copy_from_slice(data);
        Ok(())
    }
    fn read(&mut self, src: Loc, out: &mut [u8]) -> Result<(), String> {
        let s = src.off as usize;
        out.copy_from_slice(&self.buf(src.space)[s..s + out.len()]);
        Ok(())
    }
    fn zero(&mut self, dst: Loc, bytes: u64) -> Result<(), String> {
        let d = dst.off as usize;
        self.buf(dst.space)[d..d + bytes as usize].fill(0);
        Ok(())
    }
}

/// Device descriptor of one piece of a batched copy (matches `CopyPiece` in state_kernels.cu).
#[repr(C)]
#[derive(Clone, Copy)]
struct Piece {
    dst: u64,
    src: u64,
    bytes: u64,
}
const PIECE_MAX: u64 = 256 << 10;

pub struct GpuMem {
    pub dev_base: u64,
    pub dev_bytes: u64,
    /// Pinned host region (`Space::Host` offset 0).
    pub host: *mut u8,
    pub host_bytes: u64,
    pub stream: Stream,
    /// Arena offset and capacity (in pieces) of the descriptor region used by `batched_copy`.
    pub desc_off: u64,
    pub desc_cap: usize,
    desc_host: crate::cuda::PinnedBuffer,
    batched_copy: Function,
}

impl GpuMem {
    pub fn new(
        dev_base: u64, dev_bytes: u64, host: *mut u8, host_bytes: u64, desc_off: u64, desc_bytes: u64, module: &cuda::Module,
    ) -> Result<GpuMem, String> {
        let desc_cap = (desc_bytes / std::mem::size_of::<Piece>() as u64) as usize;
        Ok(GpuMem {
            dev_base,
            dev_bytes,
            host,
            host_bytes,
            stream: Stream::new().map_err(|e| e.to_string())?,
            desc_off,
            desc_cap,
            desc_host: cuda::PinnedBuffer::alloc(desc_bytes as usize).map_err(|e| e.to_string())?,
            batched_copy: module.function("batched_copy").map_err(|e| e.to_string())?,
        })
    }
    fn hptr(&self, off: u64, n: u64) -> *mut u8 {
        assert!(off + n <= self.host_bytes, "host range out of bounds");
        unsafe { self.host.add(off as usize) }
    }
    fn dptr(&self, off: u64, n: u64) -> u64 {
        assert!(off + n <= self.dev_bytes, "device range out of bounds");
        self.dev_base + off
    }
    fn run_d2d(&mut self, pieces: &[Piece]) -> Result<(), String> {
        for batch in pieces.chunks(self.desc_cap) {
            let bytes = std::mem::size_of_val(batch);
            unsafe {
                std::ptr::copy_nonoverlapping(batch.as_ptr() as *const u8, self.desc_host.as_ptr(), bytes);
                cuda::memcpy_htod_async(self.dev_base + self.desc_off, self.desc_host.as_ptr(), bytes, &self.stream)
                    .map_err(|e| e.to_string())?;
            }
            let descs = self.dev_base + self.desc_off;
            let n = batch.len() as i32;
            launch!(self.batched_copy, cuda::Dim::new((batch.len() as u32, 1, 1), 256, 0), &self.stream; descs, n)
                .map_err(|e| e.to_string())?;
            // the descriptor buffer is reused by the next batch
            self.stream.synchronize().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

impl Mem for GpuMem {
    fn dev_base(&self) -> u64 {
        self.dev_base
    }
    fn copy(&mut self, ops: &[CopyOp]) -> Result<(), String> {
        let ops = coalesce(ops);
        let mut d2d: Vec<Piece> = Vec::new();
        // keep order between device-to-device batches and host transfers: flush d2d before a host op
        for o in ops {
            match (o.src.space, o.dst.space) {
                (Space::Dev, Space::Dev) => {
                    let mut done = 0;
                    while done < o.bytes {
                        let n = PIECE_MAX.min(o.bytes - done);
                        d2d.push(Piece { dst: self.dptr(o.dst.off + done, n), src: self.dptr(o.src.off + done, n), bytes: n });
                        done += n;
                    }
                }
                (s, d) => {
                    if !d2d.is_empty() {
                        self.run_d2d(&d2d)?;
                        d2d.clear();
                    }
                    match (s, d) {
                        (Space::Host, Space::Dev) => unsafe {
                            cuda::memcpy_htod_async(self.dptr(o.dst.off, o.bytes), self.hptr(o.src.off, o.bytes), o.bytes as usize, &self.stream)
                        }
                        .map_err(|e| e.to_string())?,
                        (Space::Dev, Space::Host) => unsafe {
                            cuda::memcpy_dtoh_async(self.hptr(o.dst.off, o.bytes), self.dptr(o.src.off, o.bytes), o.bytes as usize, &self.stream)
                        }
                        .map_err(|e| e.to_string())?,
                        _ => {
                            self.stream.synchronize().map_err(|e| e.to_string())?;
                            unsafe { std::ptr::copy(self.hptr(o.src.off, o.bytes), self.hptr(o.dst.off, o.bytes), o.bytes as usize) };
                        }
                    }
                }
            }
        }
        if !d2d.is_empty() {
            self.run_d2d(&d2d)?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())
    }
    fn write(&mut self, dst: Loc, data: &[u8]) -> Result<(), String> {
        match dst.space {
            Space::Dev => cuda::memcpy_htod(self.dptr(dst.off, data.len() as u64), data).map_err(|e| e.to_string()),
            Space::Host => {
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.hptr(dst.off, data.len() as u64), data.len()) };
                Ok(())
            }
        }
    }
    fn read(&mut self, src: Loc, out: &mut [u8]) -> Result<(), String> {
        match src.space {
            Space::Dev => cuda::memcpy_dtoh(out, self.dptr(src.off, out.len() as u64)).map_err(|e| e.to_string()),
            Space::Host => {
                unsafe { std::ptr::copy_nonoverlapping(self.hptr(src.off, out.len() as u64), out.as_mut_ptr(), out.len()) };
                Ok(())
            }
        }
    }
    fn zero(&mut self, dst: Loc, bytes: u64) -> Result<(), String> {
        match dst.space {
            Space::Dev => {
                cuda::memset_d8_async(self.dptr(dst.off, bytes), 0, bytes as usize, &self.stream).map_err(|e| e.to_string())?;
                self.stream.synchronize().map_err(|e| e.to_string())
            }
            Space::Host => {
                unsafe { std::ptr::write_bytes(self.hptr(dst.off, bytes), 0, bytes as usize) };
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_contiguous_runs_only() {
        let a = CopyOp { dst: Loc::dev(100), src: Loc::host(0), bytes: 10 };
        let b = CopyOp { dst: Loc::dev(110), src: Loc::host(10), bytes: 5 };
        let c = CopyOp { dst: Loc::dev(115), src: Loc::host(16), bytes: 5 };
        let d = CopyOp { dst: Loc::dev(120), src: Loc::dev(21), bytes: 5 };
        let r = coalesce(&[a, b, c, d]);
        assert_eq!(r.len(), 3);
        assert_eq!(r[0].bytes, 15);
    }

    #[test]
    fn cpu_mem_moves_bytes_between_spaces() {
        let mut m = CpuMem::new(64, 64);
        m.write(Loc::host(3), &[1, 2, 3, 4]).unwrap();
        m.copy(&[CopyOp { dst: Loc::dev(10), src: Loc::host(3), bytes: 4 }, CopyOp { dst: Loc::dev(12), src: Loc::dev(10), bytes: 4 }])
            .unwrap();
        let mut o = [0u8; 6];
        m.read(Loc::dev(10), &mut o).unwrap();
        assert_eq!(o, [1, 2, 1, 2, 3, 4]);
    }
}
