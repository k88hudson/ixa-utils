//! The [`RateFn`] trait and the [`ScaledRateFn`] scaling/shifting wrapper.
//!
//! A `RateFn` is a non-homogeneous Poisson rate (hazard) `λ(τ)` as a function of
//! local time `τ ≥ 0`, where `τ = 0` is the start of the process (infection
//! onset, importation start, ...).

/// A time-varying Poisson rate / hazard function.
///
/// The simulation hot path evaluates [`rate`](Self::rate),
/// [`cum_rate`](Self::cum_rate) and [`inverse_cum_rate`](Self::inverse_cum_rate)
/// once per event; [`max_cum_rate`](Self::max_cum_rate) and
/// [`support_end`](Self::support_end) describe the two (genuinely distinct)
/// bounds of the process.
///
/// Group several implementors into a single static-dispatch enum with
/// [`define_rate_fn_enum!`](crate::define_rate_fn_enum) (used for the built-in
/// [`Rate`](crate::Rate)); this works across crates, unlike `enum_dispatch`.
pub trait RateFn {
    /// Instantaneous rate `λ(τ)` (events per unit time). Zero outside the
    /// function's support.
    fn rate(&self, t: f64) -> f64;

    /// Cumulative rate `Λ(τ) = ∫₀^τ λ` (expected events by time `τ`). Monotonic
    /// non-decreasing, with `Λ(τ) = 0` for `τ ≤ 0`.
    fn cum_rate(&self, t: f64) -> f64;

    /// Inverse of [`cum_rate`](Self::cum_rate): the smallest `τ` with
    /// `Λ(τ) = events` (the time to accumulate `events` events), or `None` when
    /// `events` is negative or exceeds [`max_cum_rate`](Self::max_cum_rate) (the
    /// process is exhausted). `events == 0.0` returns `Some(0.0)`.
    fn inverse_cum_rate(&self, events: f64) -> Option<f64>;

    /// Total integrated area `Λ(+∞)`: the value at which
    /// [`inverse_cum_rate`](Self::inverse_cum_rate) saturates to `None`.
    /// `f64::INFINITY` for a time-unbounded positive rate; a finite curve
    /// returns its total area.
    ///
    /// Canonical identity: `max_cum_rate() == cum_rate(support_end())`.
    fn max_cum_rate(&self) -> f64;

    /// Earliest `τ` after which `λ` is identically zero (equivalently, the
    /// earliest `τ` at which [`cum_rate`](Self::cum_rate) reaches its maximum,
    /// trailing-zero tails excluded). `f64::INFINITY` for an unbounded rate.
    ///
    /// A single time-domain bound for the process: its recovery time /
    /// infectious duration. Independent of any multiplicative scale (a positive
    /// scale does not move where the cumulative peaks).
    fn support_end(&self) -> f64;
}

/// Scales and time-shifts a base [`RateFn`].
///
/// Represents observing `base` starting at base-time `elapsed`, re-zeroed so
/// local `τ = 0` corresponds to base `τ = elapsed`, with the rate multiplied by
/// `scale`. Used to advance a per-person curve by the time already spent
/// infectious and to apply a per-person / per-setting infectiousness multiplier.
pub struct ScaledRateFn<'a, T>
where
    T: RateFn + ?Sized,
{
    pub base: &'a T,
    pub scale: f64,
    pub elapsed: f64,
}

impl<'a, T: ?Sized + RateFn> ScaledRateFn<'a, T> {
    #[must_use]
    pub fn new(base: &'a T, scale: f64, elapsed: f64) -> Self {
        Self {
            base,
            scale,
            elapsed,
        }
    }
}

impl<T: ?Sized + RateFn> RateFn for ScaledRateFn<'_, T> {
    /// `λ(τ) = scale · base.rate(τ + elapsed)`.
    fn rate(&self, t: f64) -> f64 {
        self.base.rate(t + self.elapsed) * self.scale
    }

    /// Cumulative over `[elapsed, elapsed + τ]`, scaled:
    /// `scale · (base.cum_rate(τ + elapsed) − base.cum_rate(elapsed))`.
    fn cum_rate(&self, t: f64) -> f64 {
        (self.base.cum_rate(t + self.elapsed) - self.base.cum_rate(self.elapsed)) * self.scale
    }

    /// Inverts the scaled/shifted cumulative. Guards the `events == 0` and
    /// `scale <= 0` cases *before* the `events / scale` division so they cannot
    /// produce a `NaN` that slips past the base implementation's own guards.
    fn inverse_cum_rate(&self, events: f64) -> Option<f64> {
        if events < 0.0 {
            return None;
        }
        if events == 0.0 {
            return Some(0.0);
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return None;
        }
        let elapsed_cum_rate = self.base.cum_rate(self.elapsed);
        Some(
            self.base
                .inverse_cum_rate(events / self.scale + elapsed_cum_rate)?
                - self.elapsed,
        )
    }

    /// Remaining area from `elapsed` onward, scaled:
    /// `scale · (base.max_cum_rate() − base.cum_rate(elapsed))`. Propagates
    /// `f64::INFINITY` from an unbounded base.
    fn max_cum_rate(&self) -> f64 {
        (self.base.max_cum_rate() - self.base.cum_rate(self.elapsed)) * self.scale
    }

    /// Time-domain bound shifted back by `elapsed` (scale-independent). For an
    /// unbounded base this stays `f64::INFINITY`.
    fn support_end(&self) -> f64 {
        self.base.support_end() - self.elapsed
    }
}

#[cfg(test)]
mod test {
    use super::{RateFn, ScaledRateFn};
    use crate::EmpiricalRate;

    /// A flat empirical curve of height 2.0 on `[0, 5]` (rate 0 outside): a
    /// finite-support stand-in for "constant 2.0 for 5 days" that exercises the
    /// elapsed/exhaustion behavior.
    fn flat_capped() -> EmpiricalRate {
        EmpiricalRate::new(vec![[0.0, 2.0], [5.0, 2.0]], 1.0)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn scale_only() {
        let base = flat_capped();
        let s = ScaledRateFn::new(&base, 2.0, 0.0);
        assert!(close(s.rate(0.0), 4.0));
        assert!(close(s.rate(5.0), 4.0));
    }

    #[test]
    fn scale_with_elapsed() {
        let base = flat_capped();
        let s = ScaledRateFn::new(&base, 2.0, 3.0);
        assert!(close(s.rate(0.0), 4.0));
        // 3.0 elapsed + 4.0 = 7.0 is past the curve's support (ends at 5.0).
        assert!(close(s.rate(4.0), 0.0));
    }

    #[test]
    fn cum_rate_with_elapsed() {
        let base = flat_capped();
        let s = ScaledRateFn::new(&base, 2.0, 3.0);
        assert!(close(s.cum_rate(1.0), 4.0));
        assert!(close(s.cum_rate(2.0), 8.0));
        // Capped at the curve's end: only 2 days of infectiousness remain.
        assert!(close(s.cum_rate(3.0), 8.0));
    }

    #[test]
    fn inverse_cum_rate_with_elapsed() {
        let base = flat_capped();
        let s = ScaledRateFn::new(&base, 2.0, 3.0);
        assert_eq!(s.inverse_cum_rate(4.0), Some(1.0));
        assert_eq!(s.inverse_cum_rate(8.0), Some(2.0));
        assert_eq!(s.inverse_cum_rate(11.0), None);
    }

    #[test]
    fn max_cum_rate_with_elapsed() {
        let base = flat_capped();
        // Full area = 2.0 · 5.0 = 10.0.
        assert!(close(base.max_cum_rate(), 10.0));
        let s = ScaledRateFn::new(&base, 2.0, 3.0);
        // Remaining area from 3.0 = 2.0 · 2.0 = 4.0, scaled by 2.0.
        assert!(close(s.max_cum_rate(), 8.0));
    }

    #[test]
    fn support_end_shifts_back() {
        let base = flat_capped();
        let s = ScaledRateFn::new(&base, 2.0, 3.0);
        assert!(close(s.support_end(), 2.0));
    }

    // Regression: guard the events=0 / scale=0 NaN edge.
    #[test]
    fn zero_events_and_zero_scale_are_safe() {
        let base = flat_capped();
        // events == 0 short-circuits regardless of scale (no 0/0 = NaN).
        assert_eq!(
            ScaledRateFn::new(&base, 0.0, 0.0).inverse_cum_rate(0.0),
            Some(0.0)
        );
        assert_eq!(
            ScaledRateFn::new(&base, 2.0, 0.0).inverse_cum_rate(0.0),
            Some(0.0)
        );
        // scale <= 0 with positive events is unreachable, not NaN.
        assert_eq!(
            ScaledRateFn::new(&base, 0.0, 0.0).inverse_cum_rate(1.0),
            None
        );
    }
}
