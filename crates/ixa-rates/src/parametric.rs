//! Parametric rate *shapes*: a distribution density used as a hazard kernel,
//! lowered to an empirical curve by sampling on a grid over the distribution's
//! auto-derived support.

use serde::{Deserialize, Serialize};

/// Number of grid anchors [`ParametricDist::to_points`] samples over
/// `[0, effective_support()]`. A smooth density is captured well at this
/// resolution; the per-event curve walk cost is independent of it.
pub const PARAMETRIC_GRID: usize = 128;

/// Fraction of the distribution's total mass the auto-truncation captures. The
/// support is cut at this quantile so the lowered curve is well-resolved; the
/// omitted tail is negligible and area-normalization rescales regardless.
const SUPPORT_MASS_FRACTION: f64 = 0.999;

/// Trapezoid steps used to integrate the kernel when locating the truncation
/// quantile. Setup-time only (once per distinct curve), so generous is fine.
const SUPPORT_INTEGRATION_STEPS: usize = 8192;

/// A parametric hazard shape. Each variant's [`kernel`](Self::kernel) is the
/// distribution's density **up to a multiplicative constant**: area
/// normalization cancels the normalizing constant (and any special functions,
/// e.g. `Γ`, it would need), so it never has to be computed.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(
    tag = "dist",
    rename_all = "lowercase",
    rename_all_fields = "camelCase"
)]
pub enum ParametricDist {
    /// Gamma with shape `k` and scale `θ`. Kernel `τ^(k−1)·e^(−τ/θ)`; mean `kθ`.
    Gamma { shape: f64, scale: f64 },
    /// Lognormal with log-space mean `mu` and SD `sigma` (`sigma > 0`).
    /// Kernel `(1/τ)·e^(−(ln τ − mu)² / (2·sigma²))`.
    Lognormal { mu: f64, sigma: f64 },
    /// Weibull with shape `k` and scale `λ`. Kernel `τ^(k−1)·e^(−(τ/λ)^k)`.
    Weibull { shape: f64, scale: f64 },
}

impl ParametricDist {
    /// Unnormalized density at `τ`. Zero for `τ ≤ 0` (and for any non-finite
    /// evaluation, e.g. the integrable singularity at 0 when `shape < 1`).
    #[inline]
    #[must_use]
    pub fn kernel(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        let v = match *self {
            ParametricDist::Gamma { shape, scale } => t.powf(shape - 1.0) * (-t / scale).exp(),
            ParametricDist::Lognormal { mu, sigma } => {
                let z = (t.ln() - mu) / sigma;
                (1.0 / t) * (-0.5 * z * z).exp()
            }
            ParametricDist::Weibull { shape, scale } => {
                t.powf(shape - 1.0) * (-(t / scale).powf(shape)).exp()
            }
        };
        if v.is_finite() {
            v
        } else {
            0.0
        }
    }

    /// Sample the kernel on [`PARAMETRIC_GRID`] anchors over
    /// `[0, effective_support()]`, producing the points of the lowered empirical
    /// curve. The first anchor is at `τ = 0`; anchors are strictly increasing.
    #[must_use]
    pub fn to_points(&self) -> Vec<[f64; 2]> {
        let support = self.effective_support();
        let n = PARAMETRIC_GRID;
        (0..n)
            .map(|i| {
                let t = support * (i as f64) / ((n - 1) as f64);
                [t, self.kernel(t)]
            })
            .collect()
    }

    /// Auto-truncation point: the `τ` below which [`SUPPORT_MASS_FRACTION`] of
    /// the kernel's mass lies. The lowered curve spans `[0, this]`.
    fn effective_support(&self) -> f64 {
        let hi = self.tail_bound();
        let total = self.integrate_to(hi, SUPPORT_INTEGRATION_STEPS);
        if !total.is_finite() || total <= 0.0 {
            return hi;
        }
        let target = SUPPORT_MASS_FRACTION * total;
        let h = hi / SUPPORT_INTEGRATION_STEPS as f64;
        let mut cum = 0.0;
        let mut prev = self.kernel(0.0);
        for i in 1..=SUPPORT_INTEGRATION_STEPS {
            let t = h * i as f64;
            let v = self.kernel(t);
            cum += 0.5 * (prev + v) * h;
            if cum >= target {
                return t;
            }
            prev = v;
        }
        hi
    }

    /// An upper bound past which the kernel's tail is negligible. Scans outward
    /// geometrically, tracking the peak, until the density has decayed far below
    /// it. Distribution-agnostic: the geometric growth spans many orders of
    /// magnitude, so it adapts to any scale.
    fn tail_bound(&self) -> f64 {
        const START: f64 = 1e-3;
        const GROWTH: f64 = 1.5;
        const REL: f64 = 1e-8;
        const MAX_STEPS: usize = 160;
        let mut peak = 0.0;
        let mut peak_t = 0.0;
        let mut t = START;
        for _ in 0..MAX_STEPS {
            let v = self.kernel(t);
            if v > peak {
                peak = v;
                peak_t = t;
            }
            if t > peak_t && peak > 0.0 && v < peak * REL {
                break;
            }
            t *= GROWTH;
        }
        t
    }

    /// Trapezoidal integral of the kernel over `[0, hi]` with `n` steps.
    fn integrate_to(&self, hi: f64, n: usize) -> f64 {
        let h = hi / n as f64;
        let mut cum = 0.0;
        let mut prev = self.kernel(0.0);
        for i in 1..=n {
            let v = self.kernel(h * i as f64);
            cum += 0.5 * (prev + v) * h;
            prev = v;
        }
        cum
    }

    /// Validate the distribution's parameters.
    pub fn validate(&self) -> Result<(), String> {
        let check = |name: &str, x: f64, strictly_positive: bool| {
            if !x.is_finite() || x < 0.0 || (strictly_positive && x <= 0.0) {
                Err(format!(
                    "parametric {name} must be a finite {}, got {x}",
                    if strictly_positive {
                        "positive number"
                    } else {
                        "non-negative number"
                    }
                ))
            } else {
                Ok(())
            }
        };
        match *self {
            ParametricDist::Gamma { shape, scale } | ParametricDist::Weibull { shape, scale } => {
                check("shape", shape, true)?;
                check("scale", scale, true)?;
            }
            ParametricDist::Lognormal { mu, sigma } => {
                if !mu.is_finite() {
                    return Err(format!("parametric mu must be finite, got {mu}"));
                }
                check("sigma", sigma, true)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use super::{ParametricDist, PARAMETRIC_GRID};

    #[test]
    fn kernels_match_closed_forms() {
        // Gamma(shape=1): kernel = e^{-t/scale}. At t=2, scale=2 → e^{-1}.
        let g = ParametricDist::Gamma {
            shape: 1.0,
            scale: 2.0,
        };
        assert!((g.kernel(2.0) - (-1.0_f64).exp()).abs() < 1e-12);
        // Lognormal(mu=0, sigma=1): kernel = (1/t)·e^{-(ln t)²/2}. At t=1 → 1.
        let ln = ParametricDist::Lognormal {
            mu: 0.0,
            sigma: 1.0,
        };
        assert!((ln.kernel(1.0) - 1.0).abs() < 1e-12);
        // Weibull(shape=2, scale=1): kernel = t·e^{-t²}. At t=1 → e^{-1}.
        let w = ParametricDist::Weibull {
            shape: 2.0,
            scale: 1.0,
        };
        assert!((w.kernel(1.0) - (-1.0_f64).exp()).abs() < 1e-12);
        assert_eq!(g.kernel(0.0), 0.0);
        assert_eq!(ln.kernel(-1.0), 0.0);
    }

    #[test]
    fn validate_rejects_bad_params() {
        assert!(ParametricDist::Gamma {
            shape: 0.0,
            scale: 1.0
        }
        .validate()
        .is_err());
        assert!(ParametricDist::Weibull {
            shape: 1.0,
            scale: -1.0
        }
        .validate()
        .is_err());
        assert!(ParametricDist::Lognormal {
            mu: 0.0,
            sigma: 0.0
        }
        .validate()
        .is_err());
        assert!(ParametricDist::Lognormal {
            mu: f64::NAN,
            sigma: 1.0
        }
        .validate()
        .is_err());
    }

    #[test]
    fn to_points_grid_is_sane() {
        let dist = ParametricDist::Gamma {
            shape: 2.0,
            scale: 2.0,
        };
        let points = dist.to_points();
        assert_eq!(points.len(), PARAMETRIC_GRID);
        assert_eq!(points[0][0], 0.0);
        let last = points.last().unwrap()[0];
        assert!(last.is_finite() && last > 4.0, "support = {last}");
        assert!(points.windows(2).all(|w| w[1][0] > w[0][0]));
    }

    #[test]
    fn auto_truncation_captures_most_mass() {
        let dist = ParametricDist::Weibull {
            shape: 2.0,
            scale: 5.0,
        };
        let points = dist.to_points();
        let captured: f64 = points
            .windows(2)
            .map(|w| 0.5 * (w[0][1] + w[1][1]) * (w[1][0] - w[0][0]))
            .sum();
        // Full integral to a far bound (Weibull(2, 5) ~0 well before τ=60).
        let n = 200_000;
        let hi = 60.0;
        let h = hi / n as f64;
        let mut full = 0.0;
        let mut prev = dist.kernel(0.0);
        for i in 1..=n {
            let v = dist.kernel(h * i as f64);
            full += 0.5 * (prev + v) * h;
            prev = v;
        }
        assert!(captured / full > 0.99, "captured {captured} of {full}");
    }
}
