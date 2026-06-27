//! The serde config / wire format for rate functions, and its resolution into
//! runtime [`Rate`] values.
//!
//! [`RateSpec`] is the deserialized configuration (parameter files, wasm args,
//! calibration, frontends). [`RateSpec::resolve`] turns it into the concrete
//! [`Rate`] values the hot path dispatches through;
//! [`RateSpec::resolve_normalized`] does the same after area-normalizing so
//! `scale` means R0.

use serde::{Deserialize, Serialize};

use crate::normalize::normalize_to_unit_area;
use crate::parametric::ParametricDist;
use crate::{ConstantRate, EmpiricalRate, Rate, RateFn};

fn default_scale() -> f64 {
    1.0
}

/// Per-process rate configuration, indexed by time since the process started
/// (`τ`). This is the configuration format only; the running model resolves it
/// into [`Rate`] with [`resolve`](Self::resolve) /
/// [`resolve_normalized`](Self::resolve_normalized).
///
/// - `Constant { value, support_end }`: fixed rate. `support_end = None` is
///   time-unbounded (recovery, if any, is an independent model clock);
///   `Some(t)` caps the rate to zero after `t`. `value` is an absolute hazard.
/// - `Empirical { points, scale }`: piecewise-linear curve in `τ`-space. Rate is
///   0 outside the anchor range. Point values are **relative** hazards; `scale`
///   converts them to absolute rates (defaults to 1.0).
/// - `Library { rates, scale }`: a population of empirical curves with a single
///   shared scale. Each person is assigned one curve at setup (per-person
///   heterogeneity). Empty curve list is rejected.
/// - `Parametric { dist, scale }`: distribution-shaped hazard, lowered to
///   `Empirical` at resolution over the distribution's auto-derived support.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(
    tag = "type",
    rename_all = "lowercase",
    rename_all_fields = "camelCase"
)]
pub enum RateSpec {
    Constant {
        value: f64,
        /// `None` = time-unbounded; `Some(t)` caps the rate to zero after `t`.
        #[serde(default)]
        support_end: Option<f64>,
    },
    Empirical {
        points: Vec<[f64; 2]>,
        #[serde(default = "default_scale")]
        scale: f64,
    },
    Library {
        rates: Vec<Vec<[f64; 2]>>,
        #[serde(default = "default_scale")]
        scale: f64,
    },
    Parametric {
        dist: ParametricDist,
        #[serde(default = "default_scale")]
        scale: f64,
    },
}

/// The result of resolving a [`RateSpec`]: a single rate, or a library of
/// per-person curves ([`RateSpec::Library`]).
#[derive(Clone, Debug)]
pub enum Resolved<R: RateFn = Rate> {
    Single(R),
    Library(Vec<R>),
}

impl RateSpec {
    /// Resolve into concrete runtime rate(s), taking `scale` as an absolute
    /// hazard. Use for absolute processes such as importation. `Parametric`
    /// shapes are lowered to an empirical grid here.
    #[must_use]
    pub fn resolve(&self) -> Resolved<Rate> {
        match self {
            RateSpec::Constant { value, support_end } => {
                let rate = match support_end {
                    Some(t) => ConstantRate::capped(*value, *t),
                    None => ConstantRate::unbounded(*value),
                };
                Resolved::Single(Rate::Constant(rate))
            }
            RateSpec::Empirical { points, scale } => {
                Resolved::Single(Rate::Empirical(EmpiricalRate::new(points.clone(), *scale)))
            }
            RateSpec::Library { rates, scale } => Resolved::Library(
                rates
                    .iter()
                    .map(|c| Rate::Empirical(EmpiricalRate::new(c.clone(), *scale)))
                    .collect(),
            ),
            RateSpec::Parametric { .. } => {
                let mut lowered = self.clone();
                lowered.materialize_parametric();
                lowered.resolve()
            }
        }
    }

    /// Area-normalize the shape so `scale` is the expected event count (R0 under
    /// random mixing), then [`resolve`](Self::resolve). Use for infectiousness
    /// curves. No-op normalization on `Constant` (already absolute).
    #[must_use]
    pub fn resolve_normalized(&self) -> Resolved<Rate> {
        let mut spec = self.clone();
        spec.materialize_parametric();
        normalize_to_unit_area(&mut spec);
        spec.resolve()
    }

    /// Lower a `Parametric` shape to the equivalent `Empirical` curve in place by
    /// sampling its kernel over the distribution's auto-derived support. No-op
    /// for every other variant.
    pub(crate) fn materialize_parametric(&mut self) {
        if let RateSpec::Parametric { dist, scale } = self {
            let points = dist.to_points();
            *self = RateSpec::Empirical {
                points,
                scale: *scale,
            };
        }
    }

    /// Check the configuration is well-formed.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            RateSpec::Constant { value, support_end } => {
                if !value.is_finite() || *value < 0.0 {
                    return Err(format!(
                        "rate value must be a finite non-negative number, got {value}"
                    ));
                }
                if let Some(t) = support_end {
                    if !t.is_finite() || *t <= 0.0 {
                        return Err(format!(
                            "rate support_end must be a finite positive number, got {t}"
                        ));
                    }
                }
            }
            RateSpec::Empirical { points, scale } => {
                validate_points(points)?;
                validate_scale(*scale)?;
            }
            RateSpec::Library { rates, scale } => {
                if rates.is_empty() {
                    return Err("rate library must contain at least one curve".to_string());
                }
                for (i, curve) in rates.iter().enumerate() {
                    validate_points(curve).map_err(|e| format!("rate library curve #{i}: {e}"))?;
                }
                validate_scale(*scale)?;
            }
            RateSpec::Parametric { dist, scale } => {
                dist.validate()?;
                validate_scale(*scale)?;
            }
        }
        Ok(())
    }
}

fn validate_scale(scale: f64) -> Result<(), String> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(format!(
            "rate scale must be a finite non-negative number, got {scale}"
        ));
    }
    Ok(())
}

fn validate_points(points: &[[f64; 2]]) -> Result<(), String> {
    if points.is_empty() {
        return Err("rate empirical schedule must have at least one point".to_string());
    }
    if points[0][0] < 0.0 {
        return Err(format!(
            "rate first point time must be non-negative, got {}",
            points[0][0]
        ));
    }
    let mut prev_t = f64::NEG_INFINITY;
    for [t, r] in points {
        if !t.is_finite() {
            return Err(format!("rate point time must be finite, got {t}"));
        }
        if !r.is_finite() || *r < 0.0 {
            return Err(format!(
                "rate point rate must be finite and non-negative, got {r}"
            ));
        }
        if *t < prev_t {
            return Err(format!(
                "rate points must be sorted by time, got {t} after {prev_t}"
            ));
        }
        prev_t = *t;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- validation --------------------------------------------------------

    #[test]
    fn constant_rejects_negative_value() {
        assert!(RateSpec::Constant {
            value: -1.0,
            support_end: None
        }
        .validate()
        .is_err());
    }

    #[test]
    fn constant_accepts_unbounded_and_capped() {
        RateSpec::Constant {
            value: 0.5,
            support_end: None,
        }
        .validate()
        .unwrap();
        RateSpec::Constant {
            value: 0.5,
            support_end: Some(3.0),
        }
        .validate()
        .unwrap();
    }

    #[test]
    fn constant_rejects_nonpositive_support_end() {
        assert!(RateSpec::Constant {
            value: 0.5,
            support_end: Some(0.0)
        }
        .validate()
        .is_err());
        assert!(RateSpec::Constant {
            value: 0.5,
            support_end: Some(f64::INFINITY)
        }
        .validate()
        .is_err());
    }

    #[test]
    fn empirical_validation() {
        assert!(RateSpec::Empirical {
            points: vec![],
            scale: 1.0
        }
        .validate()
        .is_err());
        assert!(RateSpec::Empirical {
            points: vec![[0.0, 0.5], [10.0, 0.2], [5.0, 0.1]],
            scale: 1.0
        }
        .validate()
        .is_err());
        assert!(RateSpec::Empirical {
            points: vec![[0.0, 0.5], [10.0, -0.1]],
            scale: 1.0
        }
        .validate()
        .is_err());
    }

    #[test]
    fn library_rejects_empty() {
        assert!(RateSpec::Library {
            rates: vec![],
            scale: 1.0
        }
        .validate()
        .is_err());
    }

    // --- resolution --------------------------------------------------------

    #[test]
    fn materialize_lowers_parametric_to_empirical() {
        let mut spec = RateSpec::Parametric {
            dist: ParametricDist::Gamma {
                shape: 2.0,
                scale: 2.0,
            },
            scale: 2.5,
        };
        spec.materialize_parametric();
        match &spec {
            RateSpec::Empirical { points, scale } => {
                assert!(points.len() > 1);
                assert_eq!(*scale, 2.5);
            }
            _ => panic!("should lower to Empirical"),
        }
    }

    #[test]
    fn resolve_constant_unbounded_vs_capped() {
        let Resolved::Single(unbounded) = (RateSpec::Constant {
            value: 0.5,
            support_end: None,
        })
        .resolve() else {
            panic!()
        };
        assert_eq!(unbounded.support_end(), f64::INFINITY);
        assert_eq!(unbounded.max_cum_rate(), f64::INFINITY);

        let Resolved::Single(capped) = (RateSpec::Constant {
            value: 2.0,
            support_end: Some(5.0),
        })
        .resolve() else {
            panic!()
        };
        assert_eq!(capped.support_end(), 5.0);
        assert_eq!(capped.max_cum_rate(), 10.0);
    }

    #[test]
    fn resolve_library_one_rate_per_curve() {
        let resolved = RateSpec::Library {
            rates: vec![vec![[0.0, 1.0], [2.0, 1.0]], vec![[0.0, 1.0], [4.0, 1.0]]],
            scale: 1.0,
        }
        .resolve();
        match resolved {
            Resolved::Library(v) => assert_eq!(v.len(), 2),
            _ => panic!(),
        }
    }

    #[test]
    fn resolve_normalized_parametric_has_unit_area() {
        // After lower + normalize, the integrated rate equals `scale`.
        let resolved = RateSpec::Parametric {
            dist: ParametricDist::Gamma {
                shape: 3.0,
                scale: 2.0,
            },
            scale: 4.0,
        }
        .resolve_normalized();
        match resolved {
            Resolved::Single(r) => assert!((r.max_cum_rate() - 4.0).abs() < 1e-9),
            _ => panic!(),
        }
    }

    #[test]
    fn resolve_keeps_absolute_rate() {
        // An importation rate stays absolute (no rescale).
        let resolved = RateSpec::Constant {
            value: 0.3,
            support_end: Some(10.0),
        }
        .resolve();
        match resolved {
            Resolved::Single(r) => assert_eq!(r.rate(1.0), 0.3),
            _ => panic!(),
        }
    }
}
