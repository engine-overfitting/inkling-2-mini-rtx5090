use super::*;

/// Count completed target forwards. Multiple draft attempts or repeated gen slices must not advance the clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TurnPlacement {
    Disabled,
    BetweenTurns,
    Prompt,
    Reply { completed: u64, last_check: Option<u64> },
}

impl TurnPlacement {
    pub(super) fn new(enabled: bool) -> Self {
        if enabled { Self::BetweenTurns } else { Self::Disabled }
    }

    pub(super) fn in_reply(self) -> bool { matches!(self, Self::Reply { .. }) }

    pub(super) fn clear_history(&mut self, keep_open_prompt: bool) {
        if *self != Self::Disabled && !(keep_open_prompt && *self == Self::Prompt) {
            *self = Self::BetweenTurns;
        }
    }

    pub(super) fn due(self, forwards: u64, interval: u64) -> bool {
        let interval = interval.max(1);
        match self {
            Self::Disabled | Self::BetweenTurns => forwards % interval == 0,
            Self::Prompt => false,
            Self::Reply { completed, last_check } => completed != 0 && last_check != Some(completed)
                && ((completed < interval && completed.is_power_of_two()) || completed % interval == 0),
        }
    }

    pub(super) fn committed(&mut self) {
        if let Self::Reply { completed, .. } = self { *completed += 1; }
    }

    pub(super) fn checked(&mut self) {
        if let Self::Reply { completed, last_check } = self { *last_check = Some(*completed); }
    }
}

impl Engine {
    pub fn uses_turn_placement(&self) -> bool {
        self.exact_kv.as_ref().and_then(|ek| ek.adapt.as_ref())
            .is_some_and(|a| a.turn != TurnPlacement::Disabled)
    }

    #[cfg(feature = "placement-bench")]
    pub(crate) fn mark_alias_draft(&self, stream: &Stream, start: bool) -> Result<(), String> {
        if let Some(manager) = self.residency.borrow().as_ref() {
            manager.mark_alias_draft(stream, start)?;
        }
        Ok(())
    }

    /// Forget previous-turn routing evidence before appending this question. Physical placement stays in place.
    pub fn begin_placement_prompt(&mut self) -> Result<(), String> {
        let active = self.exact_hits_ptr().is_some();
        if let Some(a) = self.exact_kv.as_mut().and_then(|ek| ek.adapt.as_mut()) {
            if a.turn != TurnPlacement::Disabled {
                if active { cuda::memset_d8(a.hits.ptr, 0, a.hits.bytes).map_err(|e| e.to_string())?; }
                a.ema.fill(0.0);
                a.turn = TurnPlacement::Prompt;
            }
        }
        Ok(())
    }

    /// Apply the prompt's own evidence once. Repeated generation slices belong to the same reply.
    pub fn begin_placement_reply(&mut self) -> Result<(), String> {
        let active = self.exact_hits_ptr().is_some();
        if let Some(a) = self.exact_kv.as_mut().and_then(|ek| ek.adapt.as_mut()) {
            if a.turn == TurnPlacement::Prompt {
                a.turn = TurnPlacement::Reply { completed: 0, last_check: None };
                if active { self.update_adapt_placement(false)?; }
            }
        }
        Ok(())
    }

    /// Only the draft may use the engine until all scheduled expert copies and slot-table updates have finished.
    #[cfg(feature = "dspark")]
    pub(crate) fn with_draft_alias_swap<T>(&mut self, draft: impl FnOnce(&Engine) -> Result<T, String>) -> Result<T, String> {
        let due = self.exact_kv.as_ref().and_then(|ek| ek.adapt.as_ref()).is_some_and(|a|
            a.draft_swaps && a.turn.in_reply() && a.turn.due(a.forwards, a.interval));
        if !due || self.exact_hits_ptr().is_none() { return draft(self); }
        let copied = self.update_adapt_placement(true)?;
        let proposal = draft(self);
        if copied.0 > 0 {
            let t0 = std::time::Instant::now();
            let manager = self.residency.get_mut().as_mut().unwrap();
            let finished = manager.finish_alias_swap(&self.rt);
            self.record_adapt_placement(if finished.is_ok() { copied } else { (0, 0) });
            self.exact_kv.as_mut().unwrap().adapt.as_mut().unwrap().stats.swap_ms += t0.elapsed().as_secs_f64() * 1e3;
            finished?;
        }
        proposal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_checks_follow_completed_targets_and_run_only_once() {
        let mut turn = TurnPlacement::Reply { completed: 0, last_check: None };
        let mut checks = Vec::new();
        for i in 0..=40 {
            if turn.due(99, 16) {
                checks.push(i);
                turn.checked();
                assert!(!turn.due(99, 16));
            }
            turn.committed();
        }
        assert_eq!(checks, [1, 2, 4, 8, 16, 32]);
        assert!(!TurnPlacement::Prompt.due(16, 16));
        assert!(TurnPlacement::Disabled.due(16, 16));
    }

    #[test]
    fn reset_discards_the_previous_reply_even_without_another_append() {
        let mut turn = TurnPlacement::Reply { completed: 8, last_check: None };
        turn.clear_history(false);
        assert_eq!(turn, TurnPlacement::BetweenTurns);
        assert!(!turn.due(8, 16));
        turn = TurnPlacement::Prompt;
        turn.clear_history(true);
        assert_eq!(turn, TurnPlacement::Prompt);
        turn.clear_history(false);
        assert_eq!(turn, TurnPlacement::BetweenTurns);
        turn = TurnPlacement::Disabled;
        turn.clear_history(false);
        assert_eq!(turn, TurnPlacement::Disabled);
    }
}
