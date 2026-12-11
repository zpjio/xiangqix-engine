//! Cross-platform monotonic clock abstraction.
//!
//! - **Native**: `std::time::Instant` (no host involvement).
//! - **`wasm32-unknown-unknown`**: `Instant` does not exist, so time comes from the host through
//!   the mandatory import `env.xiangqix_now_ms() -> f64` (milliseconds, monotonic preferred).
//!   The import is called *on every poll inside the search loop*, which is what makes
//!   `movetime`/`wtime` limits actually terminate a search in a single-threaded worker.
//!
//! `set_wasm_clock_ms()` is kept as a fallback for hosts that cannot supply the import under a
//! different name; the effective clock is `max(import, static)`, so either source works and the
//! result stays monotonic.

use std::time::Duration;

#[cfg(target_arch = "wasm32")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "wasm32")]
static WASM_NOW_MS: AtomicU64 = AtomicU64::new(0);

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Host-provided millisecond clock. Must be monotonic (e.g. `performance.now()`).
    #[link_name = "xiangqix_now_ms"]
    fn host_now_ms() -> f64;
}

/// Current monotonic time in milliseconds.
///
/// On `wasm32` this calls the `env.xiangqix_now_ms` import; on native targets it is provided for
/// symmetry only (native code paths use `Instant` directly).
#[inline]
pub fn now_ms() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the import is declared by this module; `wasm-abi.json` documents that the host
        // must supply it at instantiation time (a constant-returning stub is acceptable).
        let live = unsafe { host_now_ms() };
        let live = if live.is_finite() && live >= 0.0 {
            live as u64
        } else {
            0
        };
        live.max(WASM_NOW_MS.load(Ordering::Relaxed))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Native call sites use `Instant`; this exists so generic code can compile everywhere.
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

/// Seeds the fallback clock on `wasm32` targets (used only when the host import returns 0).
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
            Self { start_ms: now_ms() }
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
            now_ms().saturating_sub(self.start_ms)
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
