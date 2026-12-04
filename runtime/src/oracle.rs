//! Experimental append-only BF16 history. This changes transport, never attention arithmetic.
//! Each visit owns pageable, individually allocated extents; only one visit is cached on device.
//! New rows are invisible until all eight captures and the Engine's ring commit succeed.
//! This module implements neither snapshots nor persistence. Direct public KvManager mutation
//! is outside the oracle contract. All transfers use one bounded pinned buffer and drain before
//! reusing it; a failed drain retains this owner until Engine destruction/quarantine.

use crate::cuda::{self, PinnedBuffer, Stream};
use crate::fwd::{AttnExt, KSrc, RowDst};

pub const CACHE_REGION: &str = "oracle active BF16 visit cache";
pub const TABLE_REGION: &str = "oracle active visit table";
pub const ROW_BYTES: u64 = 2048;
pub const BOUNCE_BYTES: usize = 16 << 20;
pub const MAX_EXPORT_ROWS: usize = 4096;
const STREAMS: usize = 8;

#[derive(Clone, Copy, Debug, Default)]
pub struct OracleStats {
    pub logical_len: u64,
    /// Committed payload only; not RSS or allocator metadata.
    pub history_bytes: u64,
    /// Owned extent payload including unwritten/pending padding; excludes small directories.
    pub allocated_history_bytes: u64,
    /// Reserved inside Runtime's arena, not a second cuMemAlloc.
    pub active_cache_bytes: u64,
    pub bounce_bytes: u64,
    pub prefix_h2d_bytes: u64,
    pub append_d2h_bytes: u64,
    pub successful_appends: u64,
    pub aborted_appends: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub capacity: u64,
    pub e: u64,
    pub extents: u64,
    pub extent_bytes: u64,
    pub cache_bytes: u64,
    pub table_bytes: u64,
}
impl Layout {
    pub fn new(capacity: u64, e: u64) -> Result<Self, String> {
        if capacity == 0 || capacity > 1_048_576 || e == 0 || e % 16 != 0 {
            return Err("invalid oracle capacity/extent geometry".into());
        }
        let extents = capacity.div_ceil(e);
        let extent_bytes = e
            .checked_mul(2 * ROW_BYTES)
            .ok_or("oracle extent overflow")?;
        let cache_bytes = extents
            .checked_mul(extent_bytes)
            .ok_or("oracle cache overflow")?;
        Ok(Self {
            capacity,
            e,
            extents,
            extent_bytes,
            cache_bytes,
            table_bytes: extents * 9,
        })
    }
    pub fn offset(&self, plane: usize, pos: u64) -> Result<u64, String> {
        if plane >= 2 || pos >= self.extents * self.e {
            return Err("oracle address out of bounds".into());
        }
        Ok((pos / self.e) * self.extent_bytes
            + plane as u64 * self.e * ROW_BYTES
            + (pos % self.e) * ROW_BYTES)
    }
    fn segments(
        &self,
        plane: usize,
        start: u64,
        rows: u64,
    ) -> Result<Vec<(usize, usize, usize)>, String> {
        let end = start.checked_add(rows).ok_or("oracle row range overflow")?;
        if plane >= 2 || end > self.capacity {
            return Err("oracle row range out of bounds".into());
        }
        let mut spans = Vec::new();
        let mut p = start;
        while p < end {
            let n = (end - p).min(self.e - p % self.e);
            spans.push((
                (p / self.e) as usize,
                ((plane as u64 * self.e + p % self.e) * ROW_BYTES) as usize,
                (n * ROW_BYTES) as usize,
            ));
            p += n;
        }
        Ok(spans)
    }
}

#[derive(Debug)]
struct Pending {
    n0: u64,
    t: u64,
    old_extents: usize,
    captured: u8,
}

struct History {
    layout: Layout,
    n: u64,
    // Boxed extents avoid geometrically doubling or moving the complete 32 GiB history.
    visits: [Vec<Box<[u8]>>; STREAMS],
    pending: Option<Pending>,
}
impl History {
    fn new(layout: Layout) -> Self {
        Self {
            layout,
            n: 0,
            visits: std::array::from_fn(|_| Vec::new()),
            pending: None,
        }
    }
    fn begin(&mut self, n0: u64, t: u64) -> Result<(), String> {
        if self.pending.is_some() || n0 != self.n {
            return Err("oracle append frontier mismatch/busy".into());
        }
        let end = n0.checked_add(t).ok_or("oracle append overflow")?;
        if t == 0 || end > self.layout.capacity {
            return Err("CAPACITY_EXCEEDED: oracle append".into());
        }
        let old = self.n.div_ceil(self.layout.e) as usize;
        let need = end.div_ceil(self.layout.e) as usize;
        let allocated = (|| {
            for v in &mut self.visits {
                v.try_reserve_exact(need - v.len())
                    .map_err(|e| format!("oracle extent directory: {e}"))?;
                while v.len() < need {
                    let mut bytes = Vec::new();
                    bytes
                        .try_reserve_exact(self.layout.extent_bytes as usize)
                        .map_err(|e| format!("oracle history allocation: {e}"))?;
                    bytes.resize(self.layout.extent_bytes as usize, 0);
                    v.push(bytes.into_boxed_slice());
                }
            }
            Ok::<(), String>(())
        })();
        if let Err(e) = allocated {
            for v in &mut self.visits {
                v.truncate(old);
            }
            return Err(e);
        }
        self.pending = Some(Pending {
            n0,
            t,
            old_extents: old,
            captured: 0,
        });
        Ok(())
    }
    fn pending_range(&self, visit: usize) -> Result<(u64, u64), String> {
        let p = self
            .pending
            .as_ref()
            .ok_or("oracle has no pending append")?;
        if visit >= STREAMS || p.captured & (1 << visit) != 0 {
            return Err("oracle visit invalid/already captured".into());
        }
        Ok((p.n0, p.t))
    }
    fn captured(&mut self, visit: usize) -> Result<(), String> {
        self.pending_range(visit)?;
        self.pending.as_mut().unwrap().captured |= 1 << visit;
        Ok(())
    }
    fn ready(&self) -> Result<(), String> {
        if self.pending.as_ref().is_some_and(|p| p.captured == 255) {
            Ok(())
        } else {
            Err("oracle append did not capture all eight visits".into())
        }
    }
    // Called only after ready() and successful ring commit. No allocation/copy/failure here.
    fn publish(&mut self) {
        let p = self.pending.take().expect("validated oracle append");
        debug_assert_eq!(p.captured, 255);
        self.n = p.n0 + p.t;
    }
    fn abort_after_drain(&mut self) -> bool {
        if let Some(p) = self.pending.take() {
            for v in &mut self.visits {
                v.truncate(p.old_extents);
            }
            // Unpublished bytes in the previous tail are not read and will be overwritten.
            true
        } else {
            false
        }
    }
    fn read(&self, visit: usize, plane: usize, start: u64, rows: usize) -> Result<Vec<u8>, String> {
        if visit >= STREAMS
            || rows > MAX_EXPORT_ROWS
            || start.checked_add(rows as u64).is_none_or(|e| e > self.n)
        {
            return Err("oracle export range exceeds committed/bounded state".into());
        }
        let mut out = Vec::with_capacity(rows * ROW_BYTES as usize);
        for (e, off, size) in self.layout.segments(plane, start, rows as u64)? {
            out.extend_from_slice(&self.visits[visit][e][off..off + size]);
        }
        Ok(out)
    }
}

pub(crate) struct Oracle {
    history: History,
    cache: u64,
    table: u64,
    bounce: PinnedBuffer,
    active_visit: Option<usize>,
    fail_after_capture: Option<usize>,
    stats: OracleStats,
}
impl Oracle {
    pub fn new(layout: Layout, cache: u64, table: u64) -> Result<Self, String> {
        let mut bytes = vec![0u8; layout.table_bytes as usize];
        for e in 0..layout.extents as usize {
            let p = cache
                .checked_add(e as u64 * layout.extent_bytes)
                .ok_or("oracle device address overflow")?;
            bytes[e * 8..e * 8 + 8].copy_from_slice(&p.to_le_bytes());
            bytes[layout.extents as usize * 8 + e] = 1; // BF16 storage
        }
        cuda::memcpy_htod(table, &bytes).map_err(|e| e.to_string())?;
        let bounce = PinnedBuffer::alloc(BOUNCE_BYTES).map_err(|e| e.to_string())?;
        Ok(Self {
            history: History::new(layout),
            cache,
            table,
            bounce,
            active_visit: None,
            fail_after_capture: None,
            stats: OracleStats {
                active_cache_bytes: layout.cache_bytes,
                bounce_bytes: BOUNCE_BYTES as u64,
                ..OracleStats::default()
            },
        })
    }
    pub fn layout(&self) -> Layout {
        self.history.layout
    }
    pub fn logical_len(&self) -> u64 {
        self.history.n
    }
    pub fn pending(&self) -> bool {
        self.history.pending.is_some()
    }
    pub fn stats(&self) -> OracleStats {
        OracleStats {
            logical_len: self.history.n,
            history_bytes: self.history.n * ROW_BYTES * 2 * STREAMS as u64,
            allocated_history_bytes: self
                .history
                .visits
                .iter()
                .map(|v| v.len() as u64 * self.history.layout.extent_bytes)
                .sum(),
            ..self.stats
        }
    }
    pub fn begin(&mut self, n0: u64, t: usize) -> Result<(), String> {
        self.history.begin(n0, t as u64)
    }
    pub fn inject_failure(&mut self, after: Option<usize>) -> Result<(), String> {
        if self.pending() || after.is_some_and(|n| !(1..=8).contains(&n)) {
            return Err("oracle failure gate expects idle and 1..8 captures".into());
        }
        self.fail_after_capture = after;
        Ok(())
    }
    pub fn activate(
        &mut self,
        visit: usize,
        n0: u64,
        t: usize,
        stream: &Stream,
    ) -> Result<(), String> {
        if self.history.pending_range(visit)? != (n0, t as u64) {
            return Err("oracle visit append mismatch".into());
        }
        // Reuse only after previous consumers and transfers retire. No graph capture is allowed.
        stream.synchronize().map_err(|e| e.to_string())?;
        self.active_visit = None;
        let l = self.history.layout;
        for e in 0..n0.div_ceil(l.e) as usize {
            let rows = (n0 - e as u64 * l.e).min(l.e);
            let spans = if rows == l.e {
                vec![(0, l.extent_bytes as usize)]
            } else {
                vec![
                    (0, (rows * ROW_BYTES) as usize),
                    ((l.e * ROW_BYTES) as usize, (rows * ROW_BYTES) as usize),
                ]
            };
            for (off, size) in spans {
                for b in (0..size).step_by(BOUNCE_BYTES) {
                    let count = (size - b).min(BOUNCE_BYTES);
                    self.bounce.as_mut_slice()[..count]
                        .copy_from_slice(&self.history.visits[visit][e][off + b..off + b + count]);
                    unsafe {
                        cuda::memcpy_htod_async(
                            self.cache + e as u64 * l.extent_bytes + (off + b) as u64,
                            self.bounce.as_ptr(),
                            count,
                            stream,
                        )
                    }
                    .map_err(|e| e.to_string())?;
                    stream.synchronize().map_err(|e| e.to_string())?;
                    self.stats.prefix_h2d_bytes += count as u64;
                }
            }
        }
        // Preserve finite unwritten padding for scanC's full 16-key loads and padded q8 rows.
        let end = (n0 + t as u64).div_ceil(l.e) * l.e;
        let mut p = n0;
        while p < end {
            let rows = (end - p).min(l.e - p % l.e);
            for plane in 0..2 {
                cuda::memset_d8_async(
                    self.cache + l.offset(plane, p)?,
                    0,
                    (rows * ROW_BYTES) as usize,
                    stream,
                )
                .map_err(|e| e.to_string())?;
            }
            p += rows;
        }
        self.active_visit = Some(visit);
        Ok(())
    }
    pub fn targets(&self, visit: usize, n0: u64) -> Result<(RowDst, RowDst, KSrc), String> {
        if self.active_visit != Some(visit) || self.history.pending_range(visit)?.0 != n0 {
            return Err("oracle visit cache not active/frontier mismatch".into());
        }
        let l = self.history.layout;
        let row = |plane| RowDst {
            extents: self.table,
            n0: n0 as i64,
            plane_off: plane * l.e as i64 * ROW_BYTES as i64,
            cap: l.e as i32,
            row_bytes: ROW_BYTES as i32,
            dtype: 1,
            ..Default::default()
        };
        Ok((
            row(0),
            row(1),
            KSrc {
                extents: self.table,
                k_plane: 0,
                v_plane: (l.e * ROW_BYTES) as i64,
                e: l.e as i32,
                row_bytes: ROW_BYTES as i32,
                dtype_global: 1,
                ..Default::default()
            },
        ))
    }
    pub fn attention_ext(&self) -> AttnExt {
        let l = self.history.layout;
        AttnExt {
            base: self.table,
            dtype: self.table + 8 * l.extents,
            e: l.e as i32,
            stream: 0,
            s: 1,
        }
    }
    pub fn opened_rows(&self) -> u64 {
        let p = self.history.pending.as_ref().expect("oracle append active");
        (p.n0 + p.t).div_ceil(self.history.layout.e) * self.history.layout.e
    }
    pub fn capture(&mut self, visit: usize, stream: &Stream) -> Result<(), String> {
        let (n0, t) = self.history.pending_range(visit)?;
        if self.active_visit != Some(visit) {
            return Err("oracle capture visit mismatch".into());
        }
        let l = self.history.layout;
        for plane in 0..2 {
            for (e, off, size) in l.segments(plane, n0, t)? {
                for b in (0..size).step_by(BOUNCE_BYTES) {
                    let count = (size - b).min(BOUNCE_BYTES);
                    unsafe {
                        cuda::memcpy_dtoh_async(
                            self.bounce.as_ptr(),
                            self.cache + e as u64 * l.extent_bytes + (off + b) as u64,
                            count,
                            stream,
                        )
                    }
                    .map_err(|e| e.to_string())?;
                    stream.synchronize().map_err(|e| e.to_string())?;
                    self.history.visits[visit][e][off + b..off + b + count]
                        .copy_from_slice(&self.bounce.as_slice()[..count]);
                    self.stats.append_d2h_bytes += count as u64;
                }
            }
        }
        self.history.captured(visit)?;
        self.active_visit = None;
        if self.fail_after_capture
            == Some(self.history.pending.as_ref().unwrap().captured.count_ones() as usize)
        {
            self.fail_after_capture = None;
            return Err("injected oracle failure after completed capture".into());
        }
        Ok(())
    }
    pub fn ready(&self) -> Result<(), String> {
        self.history.ready()
    }
    pub fn publish(&mut self) {
        self.history.publish();
        self.stats.successful_appends += 1;
    }
    pub fn abort_after_drain(&mut self) {
        if self.history.abort_after_drain() {
            self.stats.aborted_appends += 1;
        }
        self.active_visit = None;
    }
    pub fn read(
        &self,
        visit: usize,
        start: u64,
        rows: usize,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        Ok((
            self.history.read(visit, 0, start, rows)?,
            self.history.read(visit, 1, start, rows)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fill(h: &mut History, visit: usize, value: u8) {
        let (n, t) = h.pending_range(visit).unwrap();
        for p in 0..2 {
            for (e, off, len) in h.layout.segments(p, n, t).unwrap() {
                h.visits[visit][e][off..off + len].fill(value + p as u8);
            }
        }
        h.captured(visit).unwrap();
    }
    #[test]
    fn exact_capacity_and_cross_extent_addresses() {
        let l = Layout::new(1_048_576, 4096).unwrap();
        assert_eq!(l.cache_bytes, 4 << 30);
        assert_eq!(l.table_bytes, 256 * 9);
        assert_eq!(l.offset(0, 4096).unwrap(), 16 << 20);
        assert_eq!(l.offset(1, 4095).unwrap() + ROW_BYTES, 16 << 20);
        assert_eq!(l.offset(1, 1_048_575).unwrap() + ROW_BYTES, l.cache_bytes);
        assert!(l.offset(2, 0).is_err());
        assert!(l.offset(0, 1_048_576).is_err());
        assert!(Layout::new(u64::MAX, 4096).is_err());
        assert!(l.segments(0, u64::MAX, 2).is_err());
    }
    #[test]
    fn publish_requires_every_visit_and_preserves_raw_bytes() {
        let mut h = History::new(Layout::new(64, 16).unwrap());
        h.begin(0, 17).unwrap();
        for v in 0..8 {
            fill(&mut h, v, (v * 2) as u8);
        }
        assert!(h.read(0, 0, 0, 1).is_err());
        h.ready().unwrap();
        h.publish();
        for v in 0..8 {
            for p in 0..2 {
                assert_eq!(
                    h.read(v, p, 0, 17).unwrap(),
                    vec![(v * 2 + p) as u8; 17 * ROW_BYTES as usize]
                );
            }
        }
    }
    #[test]
    fn all_65536_bf16_words_preserved_without_float_conversion() {
        let mut h = History::new(Layout::new(32, 32).unwrap());
        h.begin(0, 32).unwrap();
        for v in 0..8 {
            fill(&mut h, v, 0);
        }
        for (i, b) in h.visits[0][0].chunks_exact_mut(2).enumerate() {
            b.copy_from_slice(&(i as u16).to_le_bytes());
        }
        h.ready().unwrap();
        h.publish();
        let mut all = h.read(0, 0, 0, 32).unwrap();
        all.extend(h.read(0, 1, 0, 32).unwrap());
        assert_eq!(all.len(), 65536 * 2);
        for (i, b) in all.chunks_exact(2).enumerate() {
            assert_eq!(u16::from_le_bytes([b[0], b[1]]) as usize, i);
        }
    }
    #[test]
    fn aborted_tail_is_hidden_and_retry_replaces_every_visit() {
        let mut h = History::new(Layout::new(64, 16).unwrap());
        h.begin(0, 15).unwrap();
        for v in 0..8 {
            fill(&mut h, v, 10);
        }
        h.ready().unwrap();
        h.publish();
        let old = h.read(0, 0, 0, 15).unwrap();
        h.begin(15, 3).unwrap();
        for v in 0..3 {
            fill(&mut h, v, 90);
        }
        assert!(h.ready().is_err());
        assert!(h.begin(15, 1).is_err());
        assert!(h.abort_after_drain());
        assert_eq!(h.n, 15);
        assert!(h.visits.iter().all(|v| v.len() == 1));
        assert_eq!(h.read(0, 0, 0, 15).unwrap(), old);
        assert!(h.read(0, 0, 15, 1).is_err());
        h.begin(15, 3).unwrap();
        for v in 0..8 {
            fill(&mut h, v, 40);
        }
        h.ready().unwrap();
        h.publish();
        for v in 0..8 {
            assert_eq!(
                h.read(v, 0, 15, 3).unwrap(),
                vec![40; 3 * ROW_BYTES as usize]
            );
        }
    }
    #[test]
    fn reject_duplicates_wrong_frontier_bounds_and_empty_append() {
        let mut h = History::new(Layout::new(17, 16).unwrap());
        assert!(h.begin(1, 1).is_err());
        assert!(h.begin(0, 0).is_err());
        assert!(h.begin(0, 18).is_err());
        assert!(h.pending.is_none());
        h.begin(0, 17).unwrap();
        fill(&mut h, 0, 1);
        assert!(h.captured(0).is_err());
        assert!(h.captured(8).is_err());
        assert!(h.ready().is_err());
        h.abort_after_drain();
        assert!(h.visits.iter().all(Vec::is_empty));
        assert!(!h.abort_after_drain());
        assert!(h.read(0, 2, 0, 0).is_err());
        assert!(h.read(0, 0, 0, MAX_EXPORT_ROWS + 1).is_err());
    }
}
