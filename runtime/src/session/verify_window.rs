//! Optional host boundaries for matching the real target verifier to CUPTI activities.
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

type Timestamp = unsafe extern "C" fn(*mut u64) -> c_int;

#[repr(C)]
struct Timespec { sec: i64, nsec: i64 }

extern "C" {
    fn clock_gettime(id: c_int, ts: *mut Timespec) -> c_int;
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

fn monotonic() -> u64 {
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // CLOCK_MONOTONIC is the time base used by the external host sampler.
    assert_eq!(unsafe { clock_gettime(1, &mut ts) }, 0);
    ts.sec as u64 * 1_000_000_000 + ts.nsec as u64
}

struct Recorder { out: File, cupti: Option<Timestamp>, next_round: usize }

impl Recorder {
    fn open() -> Option<Mutex<Self>> {
        let path = std::env::var_os("INKLING_VERIFY_WINDOWS")?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(path).expect("create verifier timing receipts");
        writeln!(out, "round\tposition\trows\tmono_start_ns\tmono_end_ns\tcupti_start_ns\tcupti_end_ns").unwrap();
        let cupti = std::env::var_os("CUDA_INJECTION64_PATH").map(|path| {
            let name = CString::new(path.as_encoded_bytes()).expect("invalid tracer path");
            // Resolve the clock from the same injected library's CUPTI dependency.
            let handle = unsafe { dlopen(name.as_ptr(), 2) };
            assert!(!handle.is_null(), "open injected CUPTI tracer");
            let symbol = unsafe { dlsym(handle, c"cuptiGetTimestamp".as_ptr()) };
            assert!(!symbol.is_null(), "resolve cuptiGetTimestamp from tracer");
            unsafe { std::mem::transmute::<*mut c_void, Timestamp>(symbol) }
        });
        Some(Mutex::new(Self { out, cupti, next_round: 0 }))
    }
    fn gpu_clock(&self) -> u64 {
        let mut t = 0;
        if let Some(clock) = self.cupti { assert_eq!(unsafe { clock(&mut t) }, 0, "CUPTI timestamp failed"); }
        t
    }
}

static RECORDER: OnceLock<Option<Mutex<Recorder>>> = OnceLock::new();

pub(super) struct Window { round: usize, position: u64, rows: usize, mono_start: u64, gpu_start: u64 }

impl Window {
    pub(super) fn begin(position: u64, rows: usize) -> Option<Self> {
        let mut recorder = RECORDER.get_or_init(Recorder::open).as_ref()?.lock().unwrap();
        let round = recorder.next_round;
        recorder.next_round += 1;
        Some(Self { round, position, rows, mono_start: monotonic(), gpu_start: recorder.gpu_clock() })
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        let mut recorder = RECORDER.get().unwrap().as_ref().unwrap().lock().unwrap();
        let gpu_end = recorder.gpu_clock();
        let mono_end = monotonic();
        writeln!(recorder.out, "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                 self.round, self.position, self.rows, self.mono_start, mono_end, self.gpu_start, gpu_end).unwrap();
    }
}
