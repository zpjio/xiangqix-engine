//! Cross-platform monotonic clock abstraction (`Instant` on native, zero-panic clock on `wasm32`).

use std::time::Duration;

#[cfg(target_arch = "wasm32")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "wasm32")]
static WASM_NOW_MS: AtomicU64 = AtomicU64::new(0);

/// Updates the monotonic millisecond clock on `wasm32` targets (e.g. from JS `performance.now()`).
/// No-op on native targets where `std::time::Instant` is used directly.
#[inline]
pub fn set_wasm_clock_ms(_now_ms: u64) {
    #[cfg(target_arch = "wasm32")]
    WASM_NOW_MS.store(_now_ms, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug)]
pub struct MonotonicClock {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    start_ms: u64,
}

impl MonotonicClock {
    #[inline]
    pub fn now() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                start: std::time::Instant::now(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                start_ms: WASM_NOW_MS.load(Ordering::Relaxed),
            }
        }
    }

    #[inline]
    pub fn elapsed_ms(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_millis() as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            WASM_NOW_MS
                .load(Ordering::Relaxed)
                .saturating_sub(self.start_ms)
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Duration::from_millis(self.elapsed_ms())
        }
    }
}
