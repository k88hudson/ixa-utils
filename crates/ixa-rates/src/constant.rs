//! A time-invariant rate (homogeneous Poisson hazard), optionally capped at a
//! support boundary.

use crate::RateFn;

/// A constant rate `λ(τ) = value` for `0 ≤ τ ≤ support_end`, and `0` after.
///
/// `support_end = f64::INFINITY` makes the rate unbounded in time (a true
/// homogeneous Poisson hazard whose cumulative never saturates); recovery, if
/// any, is then an independent clock owned by the model. A finite `support_end`
/// caps the process: the cumulative tops out at `value · support_end` and
/// [`inverse_cum_rate`](RateFn::inverse_cum_rate) returns `None` past it.
///
/// This single type covers both an unbounded constant hazard
/// ([`unbounded`](Self::unbounded)) and a duration-/cutoff-capped constant
/// ([`capped`](Self::capped)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantRate {
    value: f64,
    support_end: f64,
}

impl ConstantRate {
    /// A time-unbounded constant hazard. `max_cum_rate` is `∞` for a positive
    /// `value`; the cumulative never saturates.
    #[must_use]
    pub fn unbounded(value: f64) -> Self {
        Self {
            value,
            support_end: f64::INFINITY,
        }
    }

    /// A constant hazard that drops to zero after `support_end`. The total
    /// integrated area is `value · support_end`.
    #[must_use]
    pub fn capped(value: f64, support_end: f64) -> Self {
        Self { value, support_end }
    }
}

impl RateFn for ConstantRate {
    #[inline]
    fn rate(&self, t: f64) -> f64 {
        // Unbounded ⇒ support_end == INFINITY ⇒ always true (no `Option` to match).
        if t <= self.support_end {
            self.value
        } else {
            0.0
        }
    }

    #[inline]
    fn cum_rate(&self, t: f64) -> f64 {
        if t <= 0.0 {
            0.0
        } else {
            self.value * t.min(self.support_end)
        }
    }

    #[inline]
    fn inverse_cum_rate(&self, events: f64) -> Option<f64> {
        if events < 0.0 {
            return None;
        }
        if events == 0.0 {
            return Some(0.0);
        }
        if !self.value.is_finite() || self.value <= 0.0 {
            return None;
        }
        let t = events / self.value;
        // Unbounded ⇒ support_end is INFINITY ⇒ always reachable.
        (t <= self.support_end).then_some(t)
    }

    #[inline]
    fn max_cum_rate(&self) -> f64 {
        // Guard `0 · ∞ = NaN` for a zero-rate unbounded constant.
        if self.value <= 0.0 {
            0.0
        } else {
            self.value * self.support_end
        }
    }

    #[inline]
    fn support_end(&self) -> f64 {
        self.support_end
    }
}

#[cfg(test)]
mod test {
    use super::ConstantRate;
    use crate::RateFn;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    // --- unbounded -------------------------------------------------------

    #[test]
    fn unbounded_rate_is_time_invariant() {
        let r = ConstantRate::unbounded(0.7);
        assert_eq!(r.rate(0.0), 0.7);
        assert_eq!(r.rate(100.0), 0.7);
        assert_eq!(r.rate(-5.0), 0.7);
    }

    #[test]
    fn unbounded_cum_rate_is_linear() {
        let r = ConstantRate::unbounded(0.5);
        assert_eq!(r.cum_rate(0.0), 0.0);
        assert_eq!(r.cum_rate(10.0), 5.0);
        assert_eq!(r.cum_rate(-1.0), 0.0);
    }

    #[test]
    fn unbounded_inverse_roundtrips_and_never_none_for_positive() {
        let r = ConstantRate::unbounded(0.3);
        for c in [0.5, 1.0, 7.7, 1e9] {
            let t = r.inverse_cum_rate(c).unwrap();
            assert!(close(r.cum_rate(t), c));
        }
    }

    #[test]
    fn unbounded_max_cum_rate_is_infinite_when_positive() {
        assert_eq!(ConstantRate::unbounded(0.5).max_cum_rate(), f64::INFINITY);
        assert_eq!(ConstantRate::unbounded(0.0).max_cum_rate(), 0.0);
        assert_eq!(ConstantRate::unbounded(0.5).support_end(), f64::INFINITY);
    }

    #[test]
    fn zero_rate_unattainable() {
        let r = ConstantRate::unbounded(0.0);
        assert_eq!(r.inverse_cum_rate(1.0), None);
        assert_eq!(r.inverse_cum_rate(0.0), Some(0.0));
    }

    // --- capped ----------------------------------------------------------

    #[test]
    fn capped_rate_zero_past_support_end() {
        let r = ConstantRate::capped(2.0, 5.0);
        assert_eq!(r.rate(0.0), 2.0);
        assert_eq!(r.rate(5.0), 2.0);
        assert_eq!(r.rate(5.000001), 0.0);
    }

    #[test]
    fn capped_cum_rate_saturates() {
        let r = ConstantRate::capped(2.0, 5.0);
        assert_eq!(r.cum_rate(3.0), 6.0);
        assert_eq!(r.cum_rate(5.0), 10.0);
        assert_eq!(r.cum_rate(100.0), 10.0);
        assert_eq!(r.max_cum_rate(), 10.0);
        assert_eq!(r.support_end(), 5.0);
    }

    #[test]
    fn capped_inverse_none_past_total() {
        let r = ConstantRate::capped(2.0, 5.0);
        // events == value · support_end is the exact boundary, still reachable.
        assert_eq!(r.inverse_cum_rate(10.0), Some(5.0));
        assert_eq!(r.inverse_cum_rate(10.0001), None);
        assert_eq!(r.inverse_cum_rate(4.0), Some(2.0));
    }
}
