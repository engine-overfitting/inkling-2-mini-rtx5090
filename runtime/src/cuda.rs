//! Hand-written bindings to the CUDA driver API (libcuda), only the calls the runtime uses.
//! Symbol names are the versioned ones that cuda.h 13.0 maps to (cuMemAlloc -> cuMemAlloc_v2, ...);
//! no per-thread-default-stream variants. Wrappers turn error codes into `CuError` and own
//! resources (context, stream, event, module, graph exec) with Drop.
#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::fmt;
use std::ptr;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

// CUDA_MEMCPY2D_v2 in cuda.h. The two pointer/array fields on each side are null for D2D.
#[repr(C)]
#[derive(Default)]
struct CuMemcpy2D {
    src_x_bytes: usize, src_y: usize, src_type: c_uint, src_host: *const c_void,
    src_device: CUdeviceptr, src_array: *mut c_void, src_pitch: usize,
    dst_x_bytes: usize, dst_y: usize, dst_type: c_uint, dst_host: *mut c_void,
    dst_device: CUdeviceptr, dst_array: *mut c_void, dst_pitch: usize,
    width_bytes: usize, height: usize,
}

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
const CUDA_ERROR_NOT_READY: CUresult = 600;

#[link(name = "cuda")]
extern "C" {
    fn cuMemcpy2DAsync_v2(copy: *const CuMemcpy2D, stream: CUstream) -> CUresult;
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuGetErrorString(e: CUresult, s: *mut *const c_char) -> CUresult;
    fn cuDeviceGet(d: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, d: CUdevice) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, d: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, d: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRelease_v2(d: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    fn cuMemAlloc_v2(p: *mut CUdeviceptr, bytes: usize) -> CUresult;
    fn cuMemFree_v2(p: CUdeviceptr) -> CUresult;
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult;
    fn cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, n: usize, s: CUstream) -> CUresult;
    fn cuMemcpyDtoDAsync_v2(dst: CUdeviceptr, src: CUdeviceptr, n: usize, s: CUstream) -> CUresult;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, n: usize, s: CUstream) -> CUresult;
    fn cuMemsetD8_v2(dst: CUdeviceptr, v: u8, n: usize) -> CUresult;
    fn cuMemsetD8Async(dst: CUdeviceptr, v: u8, n: usize, s: CUstream) -> CUresult;
    fn cuStreamCreate(s: *mut CUstream, flags: c_uint) -> CUresult;
    fn cuStreamDestroy_v2(s: CUstream) -> CUresult;
    fn cuStreamSynchronize(s: CUstream) -> CUresult;
    fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> CUresult;
    fn cuEventCreate(e: *mut CUevent, flags: c_uint) -> CUresult;
    fn cuEventDestroy_v2(e: CUevent) -> CUresult;
    fn cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    fn cuEventQuery(e: CUevent) -> CUresult;
    fn cuEventSynchronize(e: CUevent) -> CUresult;
    fn cuEventElapsedTime(ms: *mut f32, a: CUevent, b: CUevent) -> CUresult;
    fn cuModuleLoadData(m: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleUnload(m: CUmodule) -> CUresult;
    fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    fn cuProfilerStart() -> CUresult;
    fn cuProfilerStop() -> CUresult;
    fn cuModuleGetGlobal_v2(p: *mut CUdeviceptr, bytes: *mut usize, m: CUmodule, name: *const c_char) -> CUresult;
    fn cuFuncSetAttribute(f: CUfunction, attr: c_int, value: c_int) -> CUresult;
    fn cuLaunchKernel(
        f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
        smem: c_uint, s: CUstream, params: *mut *mut c_void, extra: *mut *mut c_void,
    ) -> CUresult;
    fn cuLaunchKernelEx(cfg: *const LaunchConfig, f: CUfunction, params: *mut *mut c_void, extra: *mut *mut c_void) -> CUresult;
    fn cuStreamBeginCapture_v2(s: CUstream, mode: c_int) -> CUresult;
    fn cuStreamEndCapture(s: CUstream, g: *mut CUgraph) -> CUresult;
    fn cuGraphInstantiateWithFlags(ge: *mut CUgraphExec, g: CUgraph, flags: u64) -> CUresult;
    fn cuGraphDestroy(g: CUgraph) -> CUresult;
    fn cuGraphExecDestroy(ge: CUgraphExec) -> CUresult;
    fn cuGraphLaunch(ge: CUgraphExec, s: CUstream) -> CUresult;
    fn cuGraphExecUpdate_v2(ge: CUgraphExec, g: CUgraph, info: *mut UpdateInfo) -> CUresult;
    fn cuFuncGetParamInfo(f: CUfunction, index: usize, offset: *mut usize, size: *mut usize) -> CUresult;
    fn cuStreamIsCapturing(s: CUstream, status: *mut c_int) -> CUresult;
    fn cuOccupancyMaxActiveClusters(n: *mut c_int, f: CUfunction, cfg: *const LaunchConfig) -> CUresult;
}

#[derive(Debug, Clone)]
pub struct CuError {
    pub code: CUresult,
    pub call: &'static str,
}
impl fmt::Display for CuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s: *const c_char = ptr::null();
        let msg = unsafe {
            if cuGetErrorString(self.code, &mut s) == 0 && !s.is_null() {
                CStr::from_ptr(s).to_string_lossy().into_owned()
            } else {
                "unknown".into()
            }
        };
        write!(f, "{} failed: {} ({})", self.call, msg, self.code)
    }
}
impl std::error::Error for CuError {}
pub type Result<T> = std::result::Result<T, CuError>;

#[inline]
fn ck(code: CUresult, call: &'static str) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(CuError { code, call }) }
}
macro_rules! cu {
    ($f:ident ( $($a:expr),* )) => { ck(unsafe { $f($($a),*) }, stringify!($f)) };
}

/// The process's CUDA context (the device's primary context), made current on the creating thread.
pub struct Context {
    dev: CUdevice,
    ctx: CUcontext,
}
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    pub fn new(ordinal: i32) -> Result<Context> {
        cu!(cuInit(0))?;
        let mut dev = 0;
        cu!(cuDeviceGet(&mut dev, ordinal))?;
        let mut ctx = ptr::null_mut();
        cu!(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
        cu!(cuCtxSetCurrent(ctx))?;
        Ok(Context { dev, ctx })
    }
    /// Make the context current on the calling thread (each thread that issues CUDA calls does this once).
    pub fn bind(&self) -> Result<()> {
        cu!(cuCtxSetCurrent(self.ctx))
    }
    pub fn name(&self) -> String {
        let mut buf = [0 as c_char; 128];
        unsafe { cuDeviceGetName(buf.as_mut_ptr(), 128, self.dev) };
        unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
    }
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0usize, 0usize);
        cu!(cuMemGetInfo_v2(&mut f, &mut t))?;
        Ok((f, t))
    }
    pub fn synchronize(&self) -> Result<()> {
        cu!(cuCtxSynchronize())
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { cuDevicePrimaryCtxRelease_v2(self.dev) };
    }
}

/// One device allocation. The runtime makes exactly one of these (the arena).
pub struct DeviceBuffer {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
    /// Carved from a borrowed device region (see `DevicePool`): not freed on drop, the region's owner reclaims it.
    pooled: bool,
}
impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<DeviceBuffer> {
        if let Some(r) = pool_alloc(bytes) { return r; }
        let mut p = 0;
        cu!(cuMemAlloc_v2(&mut p, bytes))?;
        Ok(DeviceBuffer { ptr: p, bytes, pooled: false })
    }
    pub fn is_pooled(&self) -> bool { self.pooled }
}
impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.pooled { unsafe { cuMemFree_v2(self.ptr) }; return; }
        // freed bytes return to the pool's free list while it is installed (a loader's temporaries are reused)
        let (ptr, bytes) = (self.ptr, self.bytes);
        let _ = POOL.try_with(|g| if let Some(p) = g.borrow_mut().as_mut() {
            if ptr >= p.base && ((ptr - p.base) as usize) < p.bytes { p.free((ptr - p.base) as usize, bytes); }
        });
    }
}

/// Task chat-accept-tracker: while a `DevicePool` is installed on a thread, every `DeviceBuffer::alloc` of that thread is carved
/// (first fit over freed ranges, else from the top; 4 KiB aligned) from the given device region instead of cuMemAlloc;
/// when the region is exhausted the allocation fails (it never falls back to the device). Used to place the speculative
/// drafters inside unused arena KV units, so they can be given back to the KV when the session needs the room. Buffers
/// carved from the region must all be dropped before the region is reused.
pub struct DevicePool { pub base: CUdeviceptr, pub bytes: usize, used: usize, peak: usize, live: usize, holes: Vec<(usize, usize)> }
thread_local! { static POOL: std::cell::RefCell<Option<DevicePool>> = const { std::cell::RefCell::new(None) }; }
const POOL_ALIGN: usize = 4096;
fn pool_alloc(bytes: usize) -> Option<Result<DeviceBuffer>> {
    POOL.with(|g| pool_alloc_in(g.borrow_mut().as_mut()?, bytes))
}
fn pool_alloc_in(p: &mut DevicePool, bytes: usize) -> Option<Result<DeviceBuffer>> {
    let need = bytes.div_ceil(POOL_ALIGN).max(1) * POOL_ALIGN;
    let start = if let Some(i) = p.holes.iter().position(|&(_, len)| len >= need) {
        let (st, len) = p.holes[i];
        if len == need { p.holes.remove(i); } else { p.holes[i] = (st + need, len - need); }
        st
    } else {
        if p.used + need > p.bytes { return Some(Err(CuError { code: 2, call: "DevicePool (region exhausted)" })); }
        p.used += need;
        p.used - need
    };
    p.live += need;
    p.peak = p.peak.max(p.used);
    Some(Ok(DeviceBuffer { ptr: p.base + start as u64, bytes, pooled: true }))
}
impl DevicePool {
    fn free(&mut self, start: usize, bytes: usize) {
        let len = bytes.div_ceil(POOL_ALIGN).max(1) * POOL_ALIGN;
        self.live = self.live.saturating_sub(len);
        self.holes.push((start, len));
        self.holes.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for &(st, l) in &self.holes {
            match merged.last_mut() { Some(m) if m.0 + m.1 == st => m.1 += l, _ => merged.push((st, l)) }
        }
        if let Some(&(st, l)) = merged.last() { if st + l == self.used { self.used = st; merged.pop(); } }
        self.holes = merged;
    }
    /// Install the region [base, base + bytes) for all allocations until `uninstall`. Fails if one is installed.
    pub fn install(base: CUdeviceptr, bytes: usize) -> std::result::Result<(), String> {
        POOL.with(|g| {
            let mut g = g.borrow_mut();
            if g.is_some() { return Err("a device pool is already installed".to_string()); }
            *g = Some(DevicePool { base, bytes, used: 0, peak: 0, live: 0, holes: Vec::new() });
            Ok(())
        })
    }
    /// Remove the pool; returns (bytes live in it, highest bytes carved).
    pub fn uninstall() -> (usize, usize) {
        POOL.with(|g| g.borrow_mut().take().map_or((0, 0), |p| (p.live, p.peak)))
    }
}

/// Page-locked host memory (page aligned, so it is also a valid O_DIRECT target).
pub struct PinnedBuffer {
    ptr: *mut u8,
    pub bytes: usize,
}
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}
impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<PinnedBuffer> {
        let mut p = ptr::null_mut();
        cu!(cuMemHostAlloc(&mut p, bytes.max(1), CU_MEMHOSTALLOC_PORTABLE))?;
        Ok(PinnedBuffer { ptr: p as *mut u8, bytes })
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}
impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe { cuMemFreeHost(self.ptr as *mut c_void) };
    }
}

/// Synchronous host-to-device copy. From pageable memory the driver may return before the DMA has
/// landed, so this waits for the whole context afterwards: the bytes are on the device on return.
pub fn memcpy_htod(dst: CUdeviceptr, src: &[u8]) -> Result<()> {
    cu!(cuMemcpyHtoD_v2(dst, src.as_ptr() as *const c_void, src.len()))?;
    cu!(cuCtxSynchronize())
}
pub fn memcpy_dtoh(dst: &mut [u8], src: CUdeviceptr) -> Result<()> {
    cu!(cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len()))
}
/// Async host-to-device copy. `src` must stay valid (and, to be truly async, pinned) until the
/// stream has passed this point; callers track that with an `Event`.
pub unsafe fn memcpy_htod_async(dst: CUdeviceptr, src: *const u8, n: usize, s: &Stream) -> Result<()> {
    cu!(cuMemcpyHtoDAsync_v2(dst, src as *const c_void, n, s.raw))
}
/// Async device-to-device copy on `s`.
pub fn memcpy_dtod_async(dst: CUdeviceptr, src: CUdeviceptr, n: usize, s: &Stream) -> Result<()> {
    cu!(cuMemcpyDtoDAsync_v2(dst, src, n, s.raw))
}

/// Optional diagnostic consumers borrow target/device storage beyond one kernel. Prove
/// their reads complete before returning the borrow or releasing owned resources. The
/// caller has bound the owning context. This does not alter ordinary target execution.
/// A successful context fallback still returns the stream error so the draft stays COLD.
/// If neither drain can establish completion, exit only this worker without unwinding
/// borrowed CUDA resources (and without the large core dump of abort()).
pub(crate) fn drain_borrowed(stream: &Stream, label: &str) -> std::result::Result<(), String> {
    match stream.synchronize() {
        Ok(()) => Ok(()),
        Err(stream_error) => match cu!(cuCtxSynchronize()) {
            Ok(()) => Err(format!("{label}: stream drain failed ({stream_error}); context fallback drained")),
            Err(context_error) => {
                eprintln!("{label}: stream drain failed ({stream_error}); context drain failed ({context_error}); terminating worker before borrowed storage can be reused");
                std::process::exit(1)
            }
        },
    }
}
/// A pitched device region with the number of accessible bytes from its first row.
pub(crate) struct DeviceRows {
    pub ptr: CUdeviceptr,
    pub pitch: usize,
    pub bytes: usize,
}
impl DeviceRows {
    fn fits(&self, width: usize, height: usize) -> bool {
        let extent = height.checked_sub(1).and_then(|h| h.checked_mul(self.pitch)).and_then(|n| n.checked_add(width));
        width > 0 && self.pitch >= width && self.ptr != 0 && extent.is_some_and(|n| {
            n <= self.bytes && self.ptr.checked_add(n as u64).is_some()
        })
    }
}
/// Enqueue one rectangular D2D copy on the supplied stream.
pub(crate) fn copy_device_rows(dst: DeviceRows, src: DeviceRows, width: usize, height: usize, stream: &Stream) -> Result<()> {
    if !src.fits(width, height) || !dst.fits(width, height) {
        return Err(CuError { code: 1, call: "copy_device_rows: invalid byte range or pitch" });
    }
    if height == 1 { return memcpy_dtod_async(dst.ptr, src.ptr, width, stream); }
    const DEVICE: c_uint = 2;
    let copy = CuMemcpy2D {
        src_type: DEVICE, src_device: src.ptr, src_pitch: src.pitch,
        dst_type: DEVICE, dst_device: dst.ptr, dst_pitch: dst.pitch,
        width_bytes: width, height, ..Default::default()
    };
    cu!(cuMemcpy2DAsync_v2(&copy, stream.raw))
}

#[cfg(test)]
mod pitched_copy_tests {
    use super::*;

    #[test]
    fn last_tap_fits_exactly_and_overflow_is_rejected() {
        let width = 2304 * 2;
        let row = 4 * width;
        let mut destination = DeviceRows { ptr: 0x1000, pitch: row, bytes: 8 * row - 3 * width };
        assert!(destination.fits(width, 8));
        destination.bytes -= 1;
        assert!(!destination.fits(width, 8));
        assert!(!destination.fits(row + 1, 1));
        assert!(!destination.fits(width, 0));
        assert!(!destination.fits(width, usize::MAX));
        destination.ptr = u64::MAX - 16;
        assert!(!destination.fits(width, 1));
    }

    #[test]
    fn cuda_memcpy2d_matches_the_64bit_driver_descriptor() {
        assert_eq!(std::mem::size_of::<CuMemcpy2D>(), 128);
        assert_eq!(std::mem::offset_of!(CuMemcpy2D, src_device), 32);
        assert_eq!(std::mem::offset_of!(CuMemcpy2D, dst_device), 88);
        assert_eq!(std::mem::offset_of!(CuMemcpy2D, width_bytes), 112);
    }
}
/// Async device-to-host copy (`dst` pinned for true asynchrony).
pub unsafe fn memcpy_dtoh_async(dst: *mut u8, src: CUdeviceptr, n: usize, s: &Stream) -> Result<()> {
    cu!(cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, n, s.raw))
}
/// Stream-ordered memset (cuMemsetD8 itself may run asynchronously to the host and unordered with
/// non-blocking streams).
pub fn memset_d8_async(dst: CUdeviceptr, v: u8, n: usize, s: &Stream) -> Result<()> {
    cu!(cuMemsetD8Async(dst, v, n, s.raw))
}
pub fn memset_d8(dst: CUdeviceptr, v: u8, n: usize) -> Result<()> {
    cu!(cuMemsetD8_v2(dst, v, n))
}

pub struct Stream {
    pub raw: CUstream,
}
unsafe impl Send for Stream {}
impl Stream {
    pub fn new() -> Result<Stream> {
        let mut s = ptr::null_mut();
        cu!(cuStreamCreate(&mut s, CU_STREAM_NON_BLOCKING))?;
        Ok(Stream { raw: s })
    }
    pub fn synchronize(&self) -> Result<()> {
        cu!(cuStreamSynchronize(self.raw))
    }
    /// Work queued on this stream after the call waits for `e`'s record point.
    pub fn wait(&self, e: &Event) -> Result<()> {
        cu!(cuStreamWaitEvent(self.raw, e.raw, 0))
    }
    pub fn begin_capture(&self) -> Result<()> {
        if prof::enabled() { prof::new_capture(); }
        cu!(cuStreamBeginCapture_v2(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL))
    }
    /// Ends capture and instantiates the graph.
    pub fn end_capture(&self) -> Result<GraphExec> {
        let mut g = ptr::null_mut();
        cu!(cuStreamEndCapture(self.raw, &mut g))?;
        let mut ge = ptr::null_mut();
        let r = cu!(cuGraphInstantiateWithFlags(&mut ge, g, 0));
        unsafe { cuGraphDestroy(g) };
        r?;
        Ok(GraphExec { raw: ge })
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { cuStreamDestroy_v2(self.raw) };
    }
}

pub struct Event {
    pub raw: CUevent,
}
unsafe impl Send for Event {}
impl Event {
    pub fn new(timing: bool) -> Result<Event> {
        let mut e = ptr::null_mut();
        cu!(cuEventCreate(&mut e, if timing { CU_EVENT_DEFAULT } else { CU_EVENT_DISABLE_TIMING }))?;
        Ok(Event { raw: e })
    }
    pub fn record(&self, s: &Stream) -> Result<()> {
        cu!(cuEventRecord(self.raw, s.raw))
    }
    /// true when all work before the record point has completed.
    pub fn query(&self) -> Result<bool> {
        match unsafe { cuEventQuery(self.raw) } {
            0 => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            code => Err(CuError { code, call: "cuEventQuery" }),
        }
    }
    pub fn synchronize(&self) -> Result<()> {
        cu!(cuEventSynchronize(self.raw))
    }
    /// Milliseconds between two recorded timing events.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let mut ms = 0f32;
        cu!(cuEventElapsedTime(&mut ms, start.raw, end.raw))?;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuEventDestroy_v2(self.raw) };
    }
}

/// Profiler capture range (nsys --capture-range=cudaProfilerApi, ncu --profile-from-start off).
pub fn profiler_range(start: bool) -> Result<()> {
    ck(unsafe { if start { cuProfilerStart() } else { cuProfilerStop() } }, "cuProfiler")
}

/// A loaded cubin. Functions are looked up by their extern "C" name.
pub struct Module {
    raw: CUmodule,
}
impl Module {
    pub fn load(image: &[u8]) -> Result<Module> {
        let mut m = ptr::null_mut();
        cu!(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void))?;
        Ok(Module { raw: m })
    }
    pub fn function(&self, name: &str) -> Result<Function> {
        let c = std::ffi::CString::new(name).unwrap();
        let mut f = ptr::null_mut();
        ck(unsafe { cuModuleGetFunction(&mut f, self.raw, c.as_ptr()) }, "cuModuleGetFunction")?;
        if trace_launch_memory_enabled() || prof::enabled() {
            if let Ok(mut registry) = launch_memory_registry().lock() {
                registry.register(f as usize, self.raw as usize, name);
            }
        }
        Ok(Function { raw: f })
    }
    /// Device address and size of a module-scope __device__ variable (experiment hooks).
    pub fn global(&self, name: &str) -> Result<(CUdeviceptr, usize)> {
        let c = std::ffi::CString::new(name).unwrap();
        let (mut p, mut n) = (0 as CUdeviceptr, 0usize);
        ck(unsafe { cuModuleGetGlobal_v2(&mut p, &mut n, self.raw, c.as_ptr()) }, "cuModuleGetGlobal")?;
        Ok((p, n))
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { cuModuleUnload(self.raw) };
        if trace_launch_memory_enabled() {
            if let Ok(mut registry) = launch_memory_registry().lock() {
                registry.entries.retain(|_, entry| entry.module != self.raw as usize);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Function {
    pub raw: CUfunction,
}
unsafe impl Send for Function {}
impl Function {
    /// Allow `bytes` of dynamic shared memory (needed above 48 KiB).
    pub fn set_max_dynamic_smem(&self, bytes: i32) -> Result<()> {
        const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
        ck(unsafe { cuFuncSetAttribute(self.raw, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes) }, "cuFuncSetAttribute")
    }
}

/// Launch geometry.
#[derive(Clone, Copy, Debug)]
pub struct Dim {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub smem: u32,
}
impl Dim {
    pub fn new(grid: (u32, u32, u32), block: u32, smem: u32) -> Dim {
        Dim { grid, block: (block, 1, 1), smem }
    }
}

// Opt-in diagnostic only. No CUDA queries, registry access, logging or per-launch allocation
// when disabled. The boolean is cached once; changing the environment later has no effect.
// No synchronization is inserted: deltas can include earlier asynchronous work and other
// processes. This traces the first launch of each function, not its maximum resource demand.
fn trace_launch_memory_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("INKLING_TRACE_LAUNCH_MEMORY").is_some_and(|v| v == "1"))
}
const LAUNCH_MEMORY_FUNCTION_LIMIT: usize = 512;
struct LaunchMemoryEntry {
    module: usize,
    name: String,
    launched: bool,
}
#[derive(Default)]
struct LaunchMemoryRegistry {
    entries: BTreeMap<usize, LaunchMemoryEntry>,
}
impl LaunchMemoryRegistry {
    fn register(&mut self, function: usize, module: usize, name: &str) {
        if self.entries.contains_key(&function) || self.entries.len() >= LAUNCH_MEMORY_FUNCTION_LIMIT { return; }
        self.entries.insert(function, LaunchMemoryEntry { module, name: name.into(), launched: false });
    }
    fn first_name(&mut self, function: usize) -> Option<String> {
        let entry = self.entries.get_mut(&function)?;
        if entry.launched { return None; }
        entry.launched = true;
        Some(entry.name.clone())
    }
}
fn launch_memory_registry() -> &'static Mutex<LaunchMemoryRegistry> {
    static REGISTRY: OnceLock<Mutex<LaunchMemoryRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(LaunchMemoryRegistry::default()))
}
#[derive(Clone, Copy)]
struct LaunchMemoryQuery { code: CUresult, free: usize, total: usize }
impl LaunchMemoryQuery {
    fn take() -> Self {
        let (mut free, mut total) = (0, 0);
        let code = unsafe { cuMemGetInfo_v2(&mut free, &mut total) };
        Self { code, free, total } // Query errors are diagnostic data, never launch errors.
    }
}
struct LaunchMemoryTrace { name: String, before: LaunchMemoryQuery }
fn launch_memory_begin(f: Function) -> Option<LaunchMemoryTrace> {
    if !trace_launch_memory_enabled() { return None; }
    let name = launch_memory_registry().lock().ok()?.first_name(f.raw as usize)?;
    Some(LaunchMemoryTrace { name, before: LaunchMemoryQuery::take() })
}
fn launch_memory_end(trace: Option<LaunchMemoryTrace>, f: Function, d: Dim, pdl: bool, result: CUresult) {
    if !trace_launch_memory_enabled() || (trace.is_none() && result == 0) { return; }
    // Also report later failed launches. code=-1 means there was no pre-launch query.
    let (name, before, first) = if let Some(t) = trace { (t.name, t.before, true) } else {
        let name = launch_memory_registry().lock().ok()
            .and_then(|r| r.entries.get(&(f.raw as usize)).map(|e| e.name.clone()))
            .unwrap_or_else(|| "unregistered".into());
        (name, LaunchMemoryQuery { code: -1, free: 0, total: 0 }, false)
    };
    let after = LaunchMemoryQuery::take();
    // Ignore output failures too: optional diagnostics must not replace the launch result.
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(),
        "LAUNCH_MEMORY function={name:?} handle=0x{:x} api={} first={} grid={:?} block={:?} smem_bytes={} launch_code={} before_query_code={} before_free_bytes={} before_total_bytes={} after_query_code={} after_free_bytes={} after_total_bytes={} synchronized=false attribution=asynchronous",
        f.raw as usize, if pdl { "PDL" } else { "raw" }, first, d.grid, d.block, d.smem, result,
        before.code, before.free, before.total, after.code, after.free, after.total);
}

/// Kernel arguments: `args` holds pointers to each argument value, exactly what cuLaunchKernel wants.
/// The `launch!` macro below builds it from a list of local variables without any allocation.
#[inline]
pub unsafe fn launch_raw(f: Function, d: Dim, s: &Stream, args: &mut [*mut c_void]) -> Result<()> {
    let trace = launch_memory_begin(f);
    if prof::enabled() { prof::record(f, d, s, args, false); }
    let result = cuLaunchKernel(
            f.raw, d.grid.0, d.grid.1, d.grid.2, d.block.0, d.block.1, d.block.2, d.smem, s.raw,
            args.as_mut_ptr(), ptr::null_mut(),
        );
    launch_memory_end(trace, f, d, false, result);
    ck(result, "cuLaunchKernel")
}

#[repr(C)]
struct LaunchAttr {
    id: c_int,
    _pad: [u8; 4],
    value: [u64; 8],
}
#[repr(C)]
struct LaunchConfig {
    grid: [c_uint; 3],
    block: [c_uint; 3],
    smem: c_uint,
    stream: CUstream,
    attrs: *mut LaunchAttr,
    n_attrs: c_uint,
}
/// Launch with programmatic stream serialization (PDL): the kernel may start while the previous
/// kernel in the stream runs, once that kernel executes griddepcontrol.launch_dependents (or exits);
/// it must call griddepcontrol.wait before reading the previous kernel's results.
pub unsafe fn launch_pdl_raw(f: Function, d: Dim, s: &Stream, args: &mut [*mut c_void]) -> Result<()> {
    let mut at = LaunchAttr { id: 6, _pad: [0; 4], value: [1, 0, 0, 0, 0, 0, 0, 0] };
    let cfg = LaunchConfig {
        grid: [d.grid.0, d.grid.1, d.grid.2],
        block: [d.block.0, d.block.1, d.block.2],
        smem: d.smem,
        stream: s.raw,
        attrs: &mut at,
        n_attrs: 1,
    };
    let trace = launch_memory_begin(f);
    if prof::enabled() { prof::record(f, d, s, args, true); }
    let result = cuLaunchKernelEx(&cfg, f.raw, args.as_mut_ptr(), ptr::null_mut());
    launch_memory_end(trace, f, d, true, result);
    ck(result, "cuLaunchKernelEx")
}

/// Clusters of `f` (compile-time cluster dims) that can be resident at once with this geometry
/// (task verify-clean-floor: k_ctrl_c8 grids above it run in more than one wave).
pub fn max_active_clusters(f: Function, d: Dim) -> Result<i32> {
    let cfg = LaunchConfig {
        grid: [d.grid.0, d.grid.1, d.grid.2],
        block: [d.block.0, d.block.1, d.block.2],
        smem: d.smem,
        stream: ptr::null_mut(),
        attrs: ptr::null_mut(),
        n_attrs: 0,
    };
    let mut n: c_int = 0;
    ck(unsafe { cuOccupancyMaxActiveClusters(&mut n, f.raw, &cfg) }, "cuOccupancyMaxActiveClusters")?;
    Ok(n)
}

/// gpuprof kernel-to-tensor manifest (task gpuprof). Off unless INKLING_PROF_MANIFEST=path is set when the
/// process starts; then every kernel launch appends one line: launch order, capture id (0 = eager), kernel
/// name, geometry, every pointer argument resolved to a registered allocation (resident tensor, arena region,
/// elastic slot/KV area) and the bytes the launch reads. bytes_read is the sum of the dense weight tensors the
/// launch references, plus a byte count the launch site declared with `prof::hint` (expert weights read through
/// the slot table, KV); '?' when an argument points into data whose read size the site did not declare.
/// Nothing here changes what is launched; when disabled the cost is one cached boolean per launch.
pub mod prof {
    use super::*;
    use std::cell::Cell;
    use std::io::Write;
    struct Range { bytes: u64, label: String, weight: bool, sized: bool }
    struct State { out: std::io::BufWriter<std::fs::File>, ranges: BTreeMap<u64, Range>, seq: u64, cap: u64, capturing_cap: u64 }
    thread_local! { static HINT: Cell<Option<u64>> = const { Cell::new(None) }; }
    fn state() -> Option<&'static Mutex<State>> {
        static S: OnceLock<Option<Mutex<State>>> = OnceLock::new();
        S.get_or_init(|| {
            let p = std::env::var_os("INKLING_PROF_MANIFEST").filter(|v| !v.is_empty())?;
            let f = std::fs::File::create(&p).ok()?;
            let mut out = std::io::BufWriter::with_capacity(1 << 20, f);
            let _ = writeln!(out, "seq\tcap\tname\tgrid\tblock\tsmem\tpdl\tbytes_read\ttensors");
            Some(Mutex::new(State { out, ranges: BTreeMap::new(), seq: 0, cap: 0, capturing_cap: 0 }))
        }).as_ref()
    }
    pub fn enabled() -> bool {
        static E: OnceLock<bool> = OnceLock::new();
        *E.get_or_init(|| state().is_some())
    }
    /// Name an address range. `weight`: a dense tensor that a kernel referencing it reads in full (its bytes count
    /// toward bytes_read). `sized`: reads of it are small or declared by hints (scratch, tables) - no '?'.
    pub fn register(base: u64, bytes: u64, label: &str, weight: bool, sized: bool) {
        if let Some(s) = state() {
            if let Ok(mut g) = s.lock() { g.ranges.insert(base, Range { bytes, label: label.into(), weight, sized }); }
        }
    }
    /// Bytes the next launch on this thread reads from unsized ranges (KV, expert slots).
    pub fn hint(bytes: u64) {
        if enabled() { HINT.with(|h| h.set(Some(bytes))); }
    }
    /// INKLING_PROF_RANGE="N:M": cuProfilerStart before graph step N (0-based, counted by forward_graph) and
    /// cuProfilerStop after step N+M-1, for `ncu --profile-from-start off` (gpuprof counters --range N:M).
    /// Independent of INKLING_PROF_MANIFEST; when unset, one cached lookup per step.
    fn range() -> Option<(u64, u64)> {
        static R: OnceLock<Option<(u64, u64)>> = OnceLock::new();
        *R.get_or_init(|| {
            let v = std::env::var("INKLING_PROF_RANGE").ok()?;
            let (a, b) = v.split_once(':')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
    }
    static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    pub fn step_begin() {
        if let Some((n, _)) = range() {
            if STEP.load(std::sync::atomic::Ordering::Relaxed) == n { let _ = profiler_range(true); }
        }
    }
    pub fn step_end() {
        if let Some((n, m)) = range() {
            let s = STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if s + 1 == n + m { let _ = profiler_range(false); }
        }
    }
    pub fn new_capture() {
        if let Some(s) = state() { if let Ok(mut g) = s.lock() { g.cap += 1; g.capturing_cap = g.cap; } }
    }
    pub(super) fn record(f: Function, d: Dim, s: &Stream, args: &[*mut c_void], pdl: bool) {
        let Some(st) = state() else { return };
        // Only the first captures are described (every decode step re-captures the same graph; describing each
        // would add host time to the step). INKLING_PROF_MANIFEST_CAPTURES (default 64) sets how many.
        static MAXCAP: OnceLock<u64> = OnceLock::new();
        let maxcap = *MAXCAP.get_or_init(|| std::env::var("INKLING_PROF_MANIFEST_CAPTURES").ok().and_then(|v| v.parse().ok()).unwrap_or(64));
        let mut capst: c_int = 0;
        unsafe { cuStreamIsCapturing(s.raw, &mut capst) };
        if capst != 0 && st.lock().map_or(true, |g| g.capturing_cap > maxcap) { HINT.with(|h| h.take()); return; }
        let name = launch_memory_registry().lock().ok()
            .and_then(|r| r.entries.get(&(f.raw as usize)).map(|e| e.name.clone())).unwrap_or_else(|| "?".into());
        let hint = HINT.with(|h| h.take());
        let Ok(mut g) = st.lock() else { return };
        let mut tensors = Vec::new();
        let mut weights: Vec<(u64, u64)> = Vec::new();
        let mut unsized_ref = false;
        for (i, &a) in args.iter().enumerate() {
            let (mut off, mut size) = (0usize, 0usize);
            if unsafe { cuFuncGetParamInfo(f.raw, i, &mut off, &mut size) } != 0 || size < 8 || size % 8 != 0 || a.is_null() { continue; }
            // a pointer argument, or a by-value struct whose 8-byte words may hold pointers (segment tables)
            for w in 0..size / 8 {
                let v = unsafe { std::ptr::read_unaligned((a as *const u64).add(w)) };
                if let Some((&b, r)) = g.ranges.range(..=v).next_back() {
                    if v < b + r.bytes.max(1) {
                        tensors.push(if size == 8 { format!("{i}={}+{}", r.label, v - b) } else { format!("{i}.{w}={}+{}", r.label, v - b) });
                        if r.weight { if !weights.iter().any(|x| x.0 == b) { weights.push((b, r.bytes)); } }
                        else if !r.sized { unsized_ref = true; }
                    }
                }
            }
        }
        let wb: u64 = weights.iter().map(|w| w.1).sum();
        let bytes = match (hint, unsized_ref) { (Some(h), _) => (wb + h).to_string(), (None, false) => wb.to_string(), (None, true) => "?".into() };
        let cap = if capst != 0 { g.capturing_cap } else { 0 };
        let seq = g.seq; g.seq += 1;
        let line = format!("{seq}\t{cap}\t{name}\t{},{},{}\t{}\t{}\t{}\t{bytes}\t{}",
            d.grid.0, d.grid.1, d.grid.2, d.block.0 * d.block.1 * d.block.2, d.smem, pdl as u8, tensors.join(" "));
        let _ = writeln!(g.out, "{line}");
        let _ = g.out.flush();
    }
}

#[cfg(test)]
mod launch_memory_tests {
    use super::*;
    #[test]
    fn first_launch_identity_and_registry_are_bounded() {
        let mut r = LaunchMemoryRegistry::default();
        r.register(1, 8, "one");
        assert_eq!(r.first_name(1).as_deref(), Some("one"));
        r.register(1, 8, "duplicate lookup");
        assert!(r.first_name(1).is_none());
        assert!(r.first_name(999).is_none());
        for f in 2..=LAUNCH_MEMORY_FUNCTION_LIMIT + 1 { r.register(f, 9, "other"); }
        assert_eq!(r.entries.len(), LAUNCH_MEMORY_FUNCTION_LIMIT);
        assert!(!r.entries.contains_key(&(LAUNCH_MEMORY_FUNCTION_LIMIT + 1)));
        r.entries.retain(|_, entry| entry.module != 8);
        r.register(1, 10, "reloaded");
        assert_eq!(r.first_name(1).as_deref(), Some("reloaded"));
    }
}

/// `launch_pdl!(func, dim, stream; a, b, c)`: as launch!, with programmatic dependent launch.
#[macro_export]
macro_rules! launch_pdl {
    ($f:expr, $d:expr, $s:expr; $($a:expr),* $(,)?) => {{
        let mut __args: [*mut std::ffi::c_void; 0 $(+ { let _ = stringify!($a); 1 })*] =
            [$( &$a as *const _ as *mut std::ffi::c_void ),*];
        unsafe { $crate::cuda::launch_pdl_raw($f, $d, $s, &mut __args) }
    }};
}

/// `launch!(func, dim, stream; a, b, c)` - every argument must be an lvalue of the exact C type.
#[macro_export]
macro_rules! launch {
    ($f:expr, $d:expr, $s:expr; $($a:expr),* $(,)?) => {{
        let mut __args: [*mut std::ffi::c_void; 0 $(+ { let _ = stringify!($a); 1 })*] =
            [$( &$a as *const _ as *mut std::ffi::c_void ),*];
        unsafe { $crate::cuda::launch_raw($f, $d, $s, &mut __args) }
    }};
}

#[repr(C)]
pub struct UpdateInfo {
    result: c_int,
    error_node: *mut c_void,
    error_from_node: *mut c_void,
}

/// A captured (not yet instantiated) graph.
pub struct Graph {
    raw: CUgraph,
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { cuGraphDestroy(self.raw) };
    }
}
impl Stream {
    /// Ends capture and returns the graph without instantiating it.
    pub fn end_capture_graph(&self) -> Result<Graph> {
        let mut g = ptr::null_mut();
        cu!(cuStreamEndCapture(self.raw, &mut g))?;
        Ok(Graph { raw: g })
    }
}

pub struct GraphExec {
    raw: CUgraphExec,
}
impl GraphExec {
    pub fn instantiate(g: &Graph) -> Result<GraphExec> {
        let mut ge = ptr::null_mut();
        cu!(cuGraphInstantiateWithFlags(&mut ge, g.raw, 0))?;
        Ok(GraphExec { raw: ge })
    }
    /// Update the executable graph in place to `g` (same topology, new parameters). False if the
    /// topology differs (the caller instantiates anew).
    pub fn update(&self, g: &Graph) -> bool {
        let mut info = UpdateInfo { result: 0, error_node: ptr::null_mut(), error_from_node: ptr::null_mut() };
        unsafe { cuGraphExecUpdate_v2(self.raw, g.raw, &mut info) == 0 }
    }
    pub fn launch(&self, s: &Stream) -> Result<()> {
        cu!(cuGraphLaunch(self.raw, s.raw))
    }
}
impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe { cuGraphExecDestroy(self.raw) };
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    /// Host-only: pooled buffers never touch the driver.
    #[test]
    fn pool_reuses_freed_ranges_and_reports_peak() {
        let base: CUdeviceptr = 0x7000_0000_0000;
        DevicePool::install(base, 64 << 10).unwrap();
        let a = DeviceBuffer::alloc(10_000).unwrap(); // 3 pages
        let b = DeviceBuffer::alloc(4096).unwrap();
        assert!(a.is_pooled() && b.is_pooled());
        assert_eq!((a.ptr - base, b.ptr - base), (0, 3 * 4096));
        drop(a); // a temporary below the top: its range is reused
        let c = DeviceBuffer::alloc(8192).unwrap();
        assert_eq!(c.ptr - base, 0);
        let d = DeviceBuffer::alloc(4096).unwrap();
        assert_eq!(d.ptr - base, 2 * 4096);
        assert!(DeviceBuffer::alloc(64 << 10).is_err()); // never falls back to the device
        drop(b); drop(d); drop(c);
        let e = DeviceBuffer::alloc(16 << 10).unwrap(); // everything freed: the top came back down
        assert_eq!(e.ptr - base, 0);
        drop(e);
        assert_eq!(DevicePool::uninstall(), (0, 4 * 4096));
    }
}
