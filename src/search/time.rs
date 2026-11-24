//! Search time and node budget manager.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::types::{Color, Move};

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u32>,
    pub mate: Option<u32>,
    pub movetime_ms: Option<u64>,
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
    start: Instant,
    soft_ms: Option<u64>,
    hard_ms: Option<u64>,
    max_depth: u32,
    node_limit: Option<u64>,
    ponder_flag: Option<Arc<AtomicBool>>,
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
            ponder_flag,
        }
    }

    #[inline]
    pub fn is_pondering(&self) -> bool {
        self.ponder_flag
            .as_ref()
            .is_some_and(|p| p.load(Ordering::Relaxed))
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
                    if self.elapsed_ms() >= hard {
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
                if self.elapsed_ms() >= hard {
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
                        ((soft * scale_pct.clamp(50, 180)) / 100).min(hard)
                    }
                    _ => soft,
                };
                if self.elapsed_ms() >= eff_soft {
                    return true;
                }
            }
        }
        false
    }
}
