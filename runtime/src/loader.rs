//! Checkpoint bytes -> arena (or pinned host tier), pipelined:
//!
//!   reader threads: pread (O_DIRECT or buffered) of aligned file chunks into a ring of pinned buffers
//!   main thread:    for each filled chunk, async H2D copies of every item that intersects it
//!                   (or a memcpy for host destinations), then an event; the buffer goes back to the
//!                   readers when its event has completed.
//!
//! Reads, H2D copies and the next reads overlap; with several readers the NVMe sees queue depth > 1.
//! The file is only ever opened read-only.

use crate::cuda::{self, Event, PinnedBuffer, Stream};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

const O_DIRECT: i32 = 0o40000; // x86_64 Linux
pub const IO_ALIGN: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dst {
    Dev(u64),
    Host(*mut u8),
}
unsafe impl Send for Dst {}

#[derive(Debug, Clone, PartialEq)]
pub struct CopyItem {
    pub file_off: u64,
    pub len: u64,
    pub dst: Dst,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub start: u64,
    pub len: u64,
    /// Indexes into the (sorted) item list of the items that intersect this chunk.
    pub items: Vec<usize>,
}

/// Sort `items` by file offset and cover them with aligned read chunks of at most `chunk_bytes`.
/// Items closer than `merge_gap` share a read (reading a small gap beats a second request).
pub fn plan_chunks(items: &mut [CopyItem], chunk_bytes: u64, merge_gap: u64) -> Vec<Chunk> {
    assert!(chunk_bytes % IO_ALIGN == 0 && chunk_bytes > 0);
    items.sort_by_key(|i| i.file_off);
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for it in items.iter().filter(|i| i.len > 0) {
        let (a, b) = (it.file_off / IO_ALIGN * IO_ALIGN, (it.file_off + it.len).div_ceil(IO_ALIGN) * IO_ALIGN);
        match runs.last_mut() {
            Some(r) if a <= r.1 + merge_gap => r.1 = r.1.max(b),
            _ => runs.push((a, b)),
        }
    }
    let mut chunks = Vec::new();
    for (a, b) in runs {
        let mut s = a;
        while s < b {
            let len = chunk_bytes.min(b - s);
            chunks.push(Chunk { start: s, len, items: Vec::new() });
            s += len;
        }
    }
    // attach items (both lists sorted: one sweep with a moving lower bound)
    let mut lo = 0;
    for c in chunks.iter_mut() {
        let end = c.start + c.len;
        while lo < items.len() && items[lo].file_off + items[lo].len <= c.start {
            lo += 1;
        }
        let mut i = lo;
        while i < items.len() && items[i].file_off < end {
            if items[i].len > 0 && items[i].file_off + items[i].len > c.start {
                c.items.push(i);
            }
            i += 1;
        }
    }
    chunks
}

#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    pub direct: bool,
    pub chunk_bytes: u64,
    pub readers: usize,
    pub merge_gap: u64,
}
impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { direct: true, chunk_bytes: 32 << 20, readers: 4, merge_gap: 1 << 20 }
    }
}
impl LoadOptions {
    /// Task engine-start-time: the options of the engine's start-up weight load. `INKLING_WEIGHT_READ=direct|buffered,
    /// READERS,CHUNK_MIB` overrides (`direct,4,32` = the load before this task: O_DIRECT, 4 readers, 32 MiB chunks).
    pub fn start() -> Result<Self, String> {
        let mut o = LoadOptions { direct: false, chunk_bytes: 32 << 20, readers: 8, merge_gap: 1 << 20 };
        if let Ok(v) = std::env::var("INKLING_WEIGHT_READ") {
            let p: Vec<&str> = v.split(',').collect();
            let bad = || format!("INKLING_WEIGHT_READ={v}: direct|buffered,READERS,CHUNK_MIB");
            if p.len() != 3 { return Err(bad()); }
            o.direct = match p[0] { "direct" => true, "buffered" => false, _ => return Err(bad()) };
            o.readers = p[1].parse().map_err(|_| bad())?;
            o.chunk_bytes = p[2].parse::<u64>().map_err(|_| bad())? << 20;
            if o.readers == 0 || o.chunk_bytes == 0 || o.chunk_bytes > 64 << 20 { return Err(bad()); }
        }
        Ok(o)
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoadStats {
    pub payload_bytes: u64,
    pub read_bytes: u64,
    pub chunks: usize,
    pub copies: usize,
    pub secs: f64,
    /// Seconds the main thread spent blocked waiting for a filled buffer (= read-bound time).
    pub wait_read_secs: f64,
    /// Seconds spent waiting for H2D copies to free a buffer (= copy-bound time).
    pub wait_copy_secs: f64,
}
impl LoadStats {
    pub fn gib_s(&self) -> f64 {
        self.payload_bytes as f64 / (1u64 << 30) as f64 / self.secs
    }
    pub fn read_gb_s(&self) -> f64 {
        self.read_bytes as f64 / 1e9 / self.secs
    }
}

/// Staging ring of pinned buffers, allocated once at start-up and reused by every load.
pub struct Staging {
    pub bufs: Vec<PinnedBuffer>,
    events: Vec<Event>,
    pub chunk_bytes: u64,
}
impl Staging {
    pub fn new(n: usize, chunk_bytes: u64) -> cuda::Result<Staging> {
        let bufs = (0..n).map(|_| PinnedBuffer::alloc(chunk_bytes as usize)).collect::<Result<Vec<_>, _>>()?;
        let events = (0..n).map(|_| Event::new(false)).collect::<Result<Vec<_>, _>>()?;
        Ok(Staging { bufs, events, chunk_bytes })
    }
}

struct SendPtr(*mut u8);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

pub fn open(path: &Path, direct: bool) -> std::io::Result<File> {
    let mut o = OpenOptions::new();
    o.read(true);
    if direct {
        o.custom_flags(O_DIRECT);
    }
    o.open(path)
}

fn read_full(f: &File, buf: *mut u8, len: usize, off: u64) -> std::io::Result<usize> {
    let b = unsafe { std::slice::from_raw_parts_mut(buf, len) };
    let mut done = 0;
    while done < len {
        let n = f.read_at(&mut b[done..], off + done as u64)?;
        if n == 0 {
            break; // EOF: the last aligned chunk may run past the end of the file
        }
        done += n;
    }
    Ok(done)
}

/// Run one load. `items` is reordered (sorted by file offset).
pub fn load(
    path: &Path,
    items: &mut [CopyItem],
    opts: LoadOptions,
    staging: &Staging,
    stream: &Stream,
) -> Result<LoadStats, String> {
    assert!(opts.chunk_bytes <= staging.chunk_bytes);
    let t0 = Instant::now();
    let chunks = plan_chunks(items, opts.chunk_bytes, opts.merge_gap);
    let file = open(path, opts.direct).map_err(|e| format!("open {}: {e}", path.display()))?;
    let nbuf = staging.bufs.len();
    let ptrs: Vec<SendPtr> = staging.bufs.iter().map(|b| SendPtr(b.as_ptr())).collect();
    let (free_tx, free_rx) = mpsc::channel::<usize>();
    for b in 0..nbuf {
        free_tx.send(b).unwrap();
    }
    let free_rx = Mutex::new(free_rx);
    let next = AtomicUsize::new(0);
    let (done_tx, done_rx) = mpsc::channel::<(usize, usize, std::io::Result<usize>)>();
    let mut st = LoadStats { chunks: chunks.len(), ..Default::default() };

    let result: Result<(), String> = std::thread::scope(|sc| {
        for _ in 0..opts.readers.max(1) {
            let (file, chunks, ptrs, free_rx, next, done_tx) = (&file, &chunks, &ptrs, &free_rx, &next, done_tx.clone());
            sc.spawn(move || loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= chunks.len() {
                    break;
                }
                let Ok(b) = free_rx.lock().unwrap().recv() else { break };
                let r = read_full(file, ptrs[b].0, chunks[c].len as usize, chunks[c].start);
                if done_tx.send((c, b, r)).is_err() {
                    break;
                }
            });
        }
        drop(done_tx);
        // main thread: issue copies as chunks arrive; recycle buffers whose copies are done
        let mut pending: VecDeque<usize> = VecDeque::new();
        let mut received = 0;
        let fail = |e: String| -> Result<(), String> {
            // unblock readers so the scope can end
            next.store(usize::MAX / 2, Ordering::Relaxed);
            for b in 0..nbuf {
                let _ = free_tx.send(b);
            }
            Err(e)
        };
        while received < chunks.len() {
            // recycle completed buffers without blocking
            while let Some(&b) = pending.front() {
                match staging.events[b].query() {
                    Ok(true) => {
                        pending.pop_front();
                        free_tx.send(b).unwrap();
                    }
                    Ok(false) => break,
                    Err(e) => return fail(e.to_string()),
                }
            }
            if pending.len() == nbuf {
                let tw = Instant::now();
                let b = pending.pop_front().unwrap();
                if let Err(e) = staging.events[b].synchronize() {
                    return fail(e.to_string());
                }
                free_tx.send(b).unwrap();
                st.wait_copy_secs += tw.elapsed().as_secs_f64();
                continue;
            }
            let tw = Instant::now();
            let (c, b, r) = done_rx.recv().map_err(|_| "reader threads died".to_string())?;
            st.wait_read_secs += tw.elapsed().as_secs_f64();
            received += 1;
            let got = match r {
                Ok(n) => n as u64,
                Err(e) => return fail(format!("read at {}: {e}", chunks[c].start)),
            };
            st.read_bytes += got;
            let ch = &chunks[c];
            for &i in &ch.items {
                let it = &items[i];
                let a = it.file_off.max(ch.start);
                let e = (it.file_off + it.len).min(ch.start + ch.len);
                if e > ch.start + got {
                    return fail(format!("short read: file ends before item at {}", it.file_off));
                }
                let src = unsafe { ptrs[b].0.add((a - ch.start) as usize) };
                let n = (e - a) as usize;
                let rel = a - it.file_off;
                match it.dst {
                    Dst::Dev(d) => {
                        if let Err(er) = unsafe { cuda::memcpy_htod_async(d + rel, src, n, stream) } {
                            return fail(er.to_string());
                        }
                    }
                    Dst::Host(h) => unsafe { std::ptr::copy_nonoverlapping(src, h.add(rel as usize), n) },
                }
                st.copies += 1;
            }
            if let Err(e) = staging.events[b].record(stream) {
                return fail(e.to_string());
            }
            pending.push_back(b);
        }
        Ok(())
    });
    result?;
    stream.synchronize().map_err(|e| e.to_string())?;
    st.payload_bytes = items.iter().map(|i| i.len).sum();
    st.secs = t0.elapsed().as_secs_f64();
    Ok(st)
}

/// Drop the given file ranges from the host page cache (read-only advice; the file is unchanged).
/// Used only to measure a cold buffered read.
pub fn evict(path: &Path, ranges: &[(u64, u64)]) -> std::io::Result<()> {
    extern "C" {
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let f = File::open(path)?;
    for &(a, n) in ranges {
        let r = unsafe { posix_fadvise(f.as_raw_fd(), a as i64, n as i64, POSIX_FADV_DONTNEED) };
        if r != 0 {
            return Err(std::io::Error::from_raw_os_error(r));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn it(off: u64, len: u64) -> CopyItem {
        CopyItem { file_off: off, len, dst: Dst::Dev(0) }
    }

    #[test]
    fn chunks_cover_items_and_skip_gaps() {
        let mut items = vec![it(100_000_000, 10), it(5000, 3000), it(9000, 70_000), it(1 << 20, 50 << 20)];
        let ch = plan_chunks(&mut items, 16 << 20, 1 << 20);
        assert_eq!(items[0].file_off, 5000, "sorted");
        for c in &ch {
            assert_eq!(c.start % IO_ALIGN, 0);
            assert_eq!(c.len % IO_ALIGN, 0);
            assert!(c.len <= 16 << 20);
        }
        // every byte of every item is inside exactly one chunk that lists it
        for (i, x) in items.iter().enumerate() {
            let covered: u64 = ch
                .iter()
                .filter(|c| c.items.contains(&i))
                .map(|c| (x.file_off + x.len).min(c.start + c.len) - x.file_off.max(c.start))
                .sum();
            assert_eq!(covered, x.len, "item {i}");
        }
        // the 100 MB item is far away: it gets its own one-page chunk, the gap is not read
        let last = ch.last().unwrap();
        assert_eq!(last.len, IO_ALIGN);
        let read: u64 = ch.iter().map(|c| c.len).sum();
        assert!(read < 52 << 20);
    }

    #[test]
    fn read_back_through_pipeline_on_cpu() {
        // host destinations only: exercises chunking, readers and recycling without a GPU
        // (Staging needs pinned memory, so this test uses plan_chunks + read_full directly)
        let dir = std::env::var("TMPDIR").unwrap_or_else(|_| ".".into());
        let p = std::path::PathBuf::from(dir).join(format!("inkling-rt-test-{}", std::process::id()));
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 + 3) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let mut out = vec![0u8; 50_000];
        let mut items = vec![CopyItem { file_off: 12_345, len: 50_000, dst: Dst::Host(out.as_mut_ptr()) }];
        let ch = plan_chunks(&mut items, 8192, 0);
        let f = open(&p, false).unwrap();
        let mut buf = vec![0u8; 8192];
        for c in &ch {
            let got = read_full(&f, buf.as_mut_ptr(), c.len as usize, c.start).unwrap() as u64;
            let x = &items[0];
            let a = x.file_off.max(c.start);
            let e = (x.file_off + x.len).min(c.start + got);
            out[(a - x.file_off) as usize..(e - x.file_off) as usize]
                .copy_from_slice(&buf[(a - c.start) as usize..(e - c.start) as usize]);
        }
        std::fs::remove_file(&p).unwrap();
        assert_eq!(&out[..], &data[12_345..62_345]);
    }
}
