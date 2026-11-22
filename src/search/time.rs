//! Search time and node budget manager.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::types::Color;

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u32>,
    pub movetime_ms: Option<u64>,
    pub nodes: Option<u64>,
    pub infinite: bool,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: Option<u64>,
    pub binc_ms: Option<u64>,
    pub movestogo: Option<u32>,
    pub move_overhead_ms: u64,
}

pub struct TimeManager {
    start: Instant,
    soft_ms: Option<u64>,
    hard_ms: Option<u64>,
    max_depth: u32,
    node_limit: Option<u64>,
}

impl TimeManager {
    pub fn new(limits: &SearchLimits, side: Color, max_default_depth: u32) -> Self {
        let max_depth = limits.depth.unwrap_or(max_default_depth).clamp(1, 64);
        let overhead = limits.move_overhead_ms.min(2000);

        let (soft_ms, hard_ms) = if limits.infinite {
            (None, None)
        } else if let Some(mt) = limits.movetime_ms {
            let hard = mt.saturating_sub(overhead.min(mt / 4)).max(5);
            (Some(hard), Some(hard))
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
            start: Instant::now(),
            soft_ms,
            hard_ms,
            max_depth,
            node_limit: limits.nodes,
        }
    }

    #[inline]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    #[inline]
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    #[inline]
    pub fn should_stop_hard(&self, nodes: u64, stop_flag: &AtomicBool) -> bool {
        if stop_flag.load(Ordering::Relaxed) {
            return true;
        }
        if let Some(limit) = self.node_limit {
            if nodes >= limit {
                return true;
            }
        }
        if (nodes & 2047) == 0 {
            if let Some(hard) = self.hard_ms {
                if self.elapsed_ms() >= hard {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn should_stop_soft(&self, next_depth: u32, nodes: u64, stop_flag: &AtomicBool) -> bool {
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
        if let Some(soft) = self.soft_ms {
            if self.elapsed_ms() >= soft {
                return true;
            }
        }
        false
    }
}
