//! Dedicated placement QA only. Both intervals are measured on the device with a common origin.
//! The draft stream waits on the copy-start event, never on the actual transfer or copy-end event.
use crate::cuda::{Event, Stream};
use std::cell::Cell;

pub(super) struct Trace {
    copy_start: Event,
    copy_end: Event,
    draft_start: Event,
    draft_end: Event,
    draft_seen: Cell<bool>,
    copy_bytes: Cell<u64>,
}
impl Trace {
    pub(super) fn configured() -> Result<Option<Self>, String> {
        if !std::env::var("INKLING_ALIAS_SWAP_TRACE").is_ok_and(|s| s == "1") { return Ok(None); }
        let new = || Event::new(true).map_err(|e| e.to_string());
        Ok(Some(Self { copy_start:new()?, copy_end:new()?, draft_start:new()?, draft_end:new()?,
                       draft_seen:Cell::new(false), copy_bytes:Cell::new(0) }))
    }
    pub(super) fn before(&self, copy: &Stream) -> Result<(), String> {
        self.draft_seen.set(false);
        self.copy_start.record(copy).map_err(|e| e.to_string())
    }
    pub(super) fn submitted(&self, copy: &Stream, bytes:u64) -> Result<(), String> {
        self.copy_bytes.set(bytes);
        self.copy_end.record(copy).map_err(|e| e.to_string())
    }
    pub(super) fn mark_draft(&self, stream: &Stream, start:bool) -> Result<(), String> {
        if start {
            stream.wait(&self.copy_start).map_err(|e| e.to_string())?;
            self.draft_start.record(stream).map_err(|e| e.to_string())
        } else {
            self.draft_end.record(stream).map_err(|e| e.to_string())?;
            self.draft_seen.set(true);
            Ok(())
        }
    }
    pub(super) fn report(&self, wait_ms:f64, total_ms:f64) -> Result<(), String> {
        let elapsed = |event| Event::elapsed_ms(&self.copy_start,event).map_err(|e| e.to_string());
        let dma = elapsed(&self.copy_end)?;
        let (start,end) = if self.draft_seen.get() {
            (elapsed(&self.draft_start)?, elapsed(&self.draft_end)?)
        } else { (0.,0.) };
        let overlap = (end.min(dma)-start).max(0.);
        eprintln!("ALIAS_DMA bytes={} dma_ms={dma:.5} draft_begin_ms={start:.5} draft_end_ms={end:.5} overlap_ms={overlap:.5} residual_wait_ms={wait_ms:.5} publish_after_wait_ms={:.5}",
                  self.copy_bytes.get(),total_ms-wait_ms);
        Ok(())
    }
}
