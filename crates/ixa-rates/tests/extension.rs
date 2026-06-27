//! Smoke test for the extensibility contract: a downstream crate can declare its
//! own enum (via `define_rate_fn_enum!`) mixing the built-in rates with a custom
//! variant and keep static dispatch across the crate boundary, which
//! `enum_dispatch` cannot do.

use ixa_rates::{define_rate_fn_enum, ConstantRate, EmpiricalRate, RateFn};

/// An illustrative custom rate the built-ins don't provide in closed form: a
/// linearly-increasing hazard `λ(τ) = slope·τ` for `0 ≤ τ ≤ cutoff`, then 0.
/// So `Λ(τ) = slope·τ²/2` and `inverse_cum_rate(e) = sqrt(2e/slope)`.
#[derive(Clone, Debug)]
struct RampRate {
    slope: f64,
    cutoff: f64,
}

impl RateFn for RampRate {
    fn rate(&self, t: f64) -> f64 {
        if (0.0..=self.cutoff).contains(&t) {
            self.slope * t
        } else {
            0.0
        }
    }
    fn cum_rate(&self, t: f64) -> f64 {
        let t = t.clamp(0.0, self.cutoff);
        0.5 * self.slope * t * t
    }
    fn inverse_cum_rate(&self, events: f64) -> Option<f64> {
        if events < 0.0 {
            return None;
        }
        let t = (2.0 * events / self.slope).sqrt();
        (t <= self.cutoff).then_some(t)
    }
    fn max_cum_rate(&self) -> f64 {
        0.5 * self.slope * self.cutoff * self.cutoff
    }
    fn support_end(&self) -> f64 {
        self.cutoff
    }
}

define_rate_fn_enum! {
    #[derive(Clone, Debug)]
    enum CustomRate {
        Constant(ConstantRate),
        Empirical(EmpiricalRate),
        Ramp(RampRate),
    }
}

#[test]
fn custom_enum_dispatches_statically() {
    let rates: Vec<CustomRate> = vec![
        ConstantRate::capped(0.5, 4.0).into(),
        EmpiricalRate::new(vec![[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]], 1.0).into(),
        RampRate {
            slope: 2.0,
            cutoff: 3.0,
        }
        .into(),
    ];
    // Dispatch through the custom enum for each built-in and custom variant.
    assert_eq!(rates[0].rate(1.0), 0.5);
    // Ramp: λ(1.5) = 2·1.5 = 3.0; Λ(+∞) = 2·3²/2 = 9.0.
    assert_eq!(rates[2].rate(1.5), 3.0);
    assert_eq!(rates[2].rate(3.5), 0.0);
    assert_eq!(rates[2].max_cum_rate(), 9.0);
    // The middle empirical triangle [0,0]-[2,1]-[4,0] has area = 4·1/2 = 2.0.
    assert!((rates[1].max_cum_rate() - 2.0).abs() < 1e-12);
}
