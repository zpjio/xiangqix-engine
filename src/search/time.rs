//! Search time and node budget manager.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::search::clock::MonotonicClock;
use crate::types::{Color, Move};

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u32>,
    pub mate: Option<u32>,
    pub movetime_ms: Option<u64>,
    /// Optional soft time target (ms) for budgeted analysis so stable positions
    /// can converge early via `should_stop_soft_scaled` before hitting `movetime_ms`.
    pub soft_movetime_ms: Option<u64>,
    pub nodes: Option<u64>,
    pub infinite: bool,
    pub ponder: bool,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: Option<u64>,
    pub binc_ms: Option<u64>,
    pub movestogo: Option<u32>,
    pub move_overhead_ms: u64,
    pub searchmoves: Vec<Move>,
    pub banmoves: Vec<Move>,
}

pub struct TimeManager {
    start: MonotonicClock,
    soft_ms: Option<u64>,
    hard_ms: Option<u64>,
    max_depth: u32,
    node_limit: Option<u64>,
    ponder_flag: Option<Arc<AtomicBool>>,
    ponder_offset_ms: AtomicU64,
}

impl TimeManager {
    pub fn new(
        limits: &SearchLimits,
        side: Color,
        max_default_depth: u32,
        ponder_flag: Option<Arc<AtomicBool>>,
    ) -> Self {
        let max_depth = match (limits.depth, limits.mate) {
            (Some(d), _) => d.clamp(1, 64),
            (None, Some(m)) => (m.saturating_mul(2).saturating_add(1)).clamp(1, 64),
            (None, None) => max_default_depth.clamp(1, 64),
        };
        let overhead = limits.move_overhead_ms.min(2000);

        let (soft_ms, hard_ms) = if limits.infinite {
            (None, None)
        } else if let Some(mt) = limits.movetime_ms {
            let hard = mt.saturating_sub(overhead.min(mt / 4)).max(5);
            let soft = limits
                .soft_movetime_ms
                .map(|s| s.clamp(5, hard))
                .unwrap_or(hard);
            (Some(soft), Some(hard))
        } else {
            let (rem_opt, inc_opt) = match side {
                Color::Red => (limits.wtime_ms, limits.winc_ms),
                Color::Black => (limits.btime_ms, limits.binc_ms),
            };
            if let Some(rem) = rem_opt {
                let inc = inc_opt.unwrap_or(0);
                let avail = rem.saturating_sub(overhead).max(10);
                let base = if let Some(mtg) = limits.movestogo.filter(|&m| m > 0) {
                    avail / (mtg as u64 + 2) + (inc * 3) / 4
                } else {
                    avail / 26 + (inc * 3) / 4
                };
                let soft = base.clamp(10, (avail / 2).max(10));
                let hard = (base * 3).clamp(soft, (avail * 3 / 4).max(soft));
                (Some(soft), Some(hard))
            } else {
                (None, None)
            }
        };

        Self {
            start: MonotonicClock::now(),
            soft_ms,
            hard_ms,
            max_depth,
            node_limit: limits.nodes,
            ponder_flag,
            ponder_offset_ms: AtomicU64::new(if limits.ponder { u64::MAX } else { 0 }),
        }
    }

    #[inline]
    pub fn is_pondering(&self) -> bool {
        self.ponder_flag
            .as_ref()
            .is_some_and(|p| p.load(Ordering::Relaxed))
    }

    #[inline]
    fn budget_elapsed_ms(&self) -> u64 {
        if self.is_pondering() {
            return 0;
        }
        let off = self.ponder_offset_ms.load(Ordering::Relaxed);
        if off == 0 {
            return self.elapsed_ms();
        }
        let latched = if off == u64::MAX {
            let now = self.elapsed_ms();
            match self.ponder_offset_ms.compare_exchange(
                u64::MAX,
                now,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => now,
                Err(existing) => existing,
            }
        } else {
            off
        };
        self.elapsed_ms().saturating_sub(latched)
    }

    #[inline]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    #[inline]
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed_ms()
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    #[inline]
    pub fn has_node_limit(&self) -> bool {
        self.node_limit.is_some()
    }

    #[inline]
    pub fn should_stop_hard(
        &self,
        local_nodes: u64,
        total_nodes: u64,
        stop_flag: &AtomicBool,
    ) -> bool {
        if let Some(limit) = self.node_limit {
            if total_nodes >= limit || stop_flag.load(Ordering::Relaxed) {
                return true;
            }
            if (local_nodes & 1023) == 0 && !self.is_pondering() {
                if let Some(hard) = self.hard_ms {
                    if self.budget_elapsed_ms() >= hard {
                        return true;
                    }
                }
            }
            return false;
        }
        if (local_nodes & 255) != 0 {
            return false;
        }
        if stop_flag.load(Ordering::Relaxed) {
            return true;
        }
        if (local_nodes & 1023) == 0 && !self.is_pondering() {
            if let Some(hard) = self.hard_ms {
                if self.budget_elapsed_ms() >= hard {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn should_stop_soft_scaled(
        &self,
        next_depth: u32,
        nodes: u64,
        stop_flag: &AtomicBool,
        scale_pct: u64,
    ) -> bool {
        if stop_flag.load(Ordering::Relaxed) {
            return true;
        }
        if next_depth > self.max_depth {
            return true;
        }
        if let Some(limit) = self.node_limit {
            if nodes >= limit {
                return true;
            }
        }
        if !self.is_pondering() {
            if let Some(soft) = self.soft_ms {
                let eff_soft = match self.hard_ms {
                    Some(hard) if soft < hard => {
                        ((soft * scale_pct.clamp(40, 220)) / 100).min(hard)
                    }
                    _ => soft,
                };
                if self.budget_elapsed_ms() >= eff_soft {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ponderhit_starts_time_budget_after_ponder_ends() {
        let stop = AtomicBool::new(false);
        let ponder_flag = Arc::new(AtomicBool::new(true));
        let limits = SearchLimits {
            ponder: true,
            movetime_ms: Some(40),
            ..SearchLimits::default()
        };
        let tm = TimeManager::new(&limits, Color::Red, 64, Some(Arc::clone(&ponder_flag)));

        std::thread::sleep(Duration::from_millis(60));
        assert!(!tm.should_stop_hard(0, 0, &stop));

        // Simulate `ponderhit`: clock budget starts from this moment.
        ponder_flag.store(false, Ordering::Relaxed);
        assert!(!tm.should_stop_hard(0, 0, &stop));

        std::thread::sleep(Duration::from_millis(55));
        assert!(tm.should_stop_hard(0, 0, &stop));
    }

    #[test]
    fn soft_movetime_enables_early_convergence() {
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            movetime_ms: Some(150),
            soft_movetime_ms: Some(30),
            ..SearchLimits::default()
        };
        let tm = TimeManager::new(&limits, Color::Red, 64, None);
        assert!(!tm.should_stop_soft_scaled(2, 0, &stop, 100));
        std::thread::sleep(Duration::from_millis(40));
        // Soft budget reached (30ms * 100% <= 40ms), while hard budget (150ms) is not.
        assert!(tm.should_stop_soft_scaled(4, 0, &stop, 100));
        assert!(!tm.should_stop_hard(0, 0, &stop));
    }
}
