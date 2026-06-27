//! Area-normalization backing [`RateSpec::resolve_normalized`]: rescale a spec so
//! its `scale` field equals the expected event count (R0 for an infectiousness
//! curve, expected importations for a hazard).
//!
//! The contract:
//! - **Empirical**: rescale points so `∫ shape(τ) dτ = 1`, so
//!   `expected = ∫ scale · shape = scale`.
//! - **Library**: rescale every curve by the same factor so the mean curve has
//!   area 1 (per-curve heterogeneity preserved).
//! - **Constant** / **Parametric**: no-op (`Constant` is already absolute;
//!   `Parametric` is lowered to `Empirical` before this is called).

use crate::empirical::{empirical_cum_rate, empirical_curve_duration};
use crate::spec::RateSpec;

/// Total area under a piecewise-linear curve = `Λ` at its last anchor.
fn curve_area(points: &[[f64; 2]]) -> f64 {
    empirical_cum_rate(points, empirical_curve_duration(points))
}

/// Idempotent; no-op on degenerate (empty / zero-area) inputs.
pub(crate) fn normalize_to_unit_area(rate: &mut RateSpec) {
    match rate {
        RateSpec::Constant { .. } => {}
        // Parametric is lowered to Empirical before this is called.
        RateSpec::Parametric { .. } => {}
        RateSpec::Empirical { points, .. } => {
            let area = curve_area(points);
            if !area.is_finite() || area <= 0.0 {
                return;
            }
            for p in points.iter_mut() {
                p[1] /= area;
            }
        }
        RateSpec::Library { rates, .. } => {
            if rates.is_empty() {
                return;
            }
            let total: f64 = rates.iter().map(|r| curve_area(r)).sum();
            let mean = total / rates.len() as f64;
            if !mean.is_finite() || mean <= 0.0 {
                return;
            }
            for r in rates.iter_mut() {
                for p in r.iter_mut() {
                    p[1] /= mean;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EmpiricalRate, RateFn};

    fn trapezoid_area(points: &[[f64; 2]]) -> f64 {
        let mut acc = 0.0;
        for i in 0..points.len().saturating_sub(1) {
            let [ti, ri] = points[i];
            let [tj, rj] = points[i + 1];
            acc += 0.5 * (ri + rj) * (tj - ti);
        }
        acc
    }

    #[test]
    fn empirical_area_becomes_one() {
        let mut r = RateSpec::Empirical {
            points: vec![[0.0, 0.0], [2.0, 1.0], [4.0, 1.2], [6.0, 0.4], [8.0, 0.0]],
            scale: 3.0,
        };
        normalize_to_unit_area(&mut r);
        match &r {
            RateSpec::Empirical { points, scale } => {
                assert!((trapezoid_area(points) - 1.0).abs() < 1e-12);
                assert_eq!(*scale, 3.0);
            }
            _ => panic!("variant changed"),
        }
    }

    #[test]
    fn empirical_preserves_shape_ratios() {
        let raw = vec![[0.0, 0.0], [2.0, 1.0], [4.0, 1.2], [6.0, 0.4], [8.0, 0.0]];
        let mut r = RateSpec::Empirical {
            points: raw,
            scale: 1.0,
        };
        normalize_to_unit_area(&mut r);
        match &r {
            RateSpec::Empirical { points, .. } => {
                assert!((points[2][1] / points[1][1] - 1.2).abs() < 1e-12);
                assert!((points[3][1] / points[2][1] - 0.4 / 1.2).abs() < 1e-12);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn library_mean_area_becomes_one_and_preserves_heterogeneity() {
        let mut r = RateSpec::Library {
            rates: vec![
                vec![[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], // area = 2
                vec![[0.0, 0.0], [4.0, 1.0], [8.0, 0.0]], // area = 4
                vec![[0.0, 1.0], [6.0, 1.0]],             // area = 6
            ],
            scale: 3.0,
        };
        normalize_to_unit_area(&mut r);
        match &r {
            RateSpec::Library { rates, scale } => {
                let areas: Vec<f64> = rates.iter().map(|c| trapezoid_area(c)).collect();
                let mean = areas.iter().sum::<f64>() / areas.len() as f64;
                assert!((mean - 1.0).abs() < 1e-12, "mean area = {mean}");
                assert_eq!(*scale, 3.0);
                // Ratios 2:4:6 preserved.
                assert!((areas[1] / areas[0] - 2.0).abs() < 1e-12);
                assert!((areas[2] / areas[0] - 3.0).abs() < 1e-12);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn constant_is_noop() {
        let mut r = RateSpec::Constant {
            value: 0.5,
            support_end: Some(6.0),
        };
        let before = r.clone();
        normalize_to_unit_area(&mut r);
        assert_eq!(r, before);
    }

    #[test]
    fn zero_area_empirical_is_noop() {
        let mut r = RateSpec::Empirical {
            points: vec![[0.0, 0.0], [5.0, 0.0]],
            scale: 1.0,
        };
        let before = r.clone();
        normalize_to_unit_area(&mut r);
        assert_eq!(r, before);
    }

    #[test]
    fn idempotent_empirical() {
        let mut r = RateSpec::Empirical {
            points: vec![[0.0, 0.0], [2.0, 1.0], [4.0, 1.2], [6.0, 0.4], [8.0, 0.0]],
            scale: 2.5,
        };
        normalize_to_unit_area(&mut r);
        let once = r.clone();
        normalize_to_unit_area(&mut r);
        // The second pass divides by an area ≈ 1 (modulo float drift), so the
        // curve is unchanged within tolerance rather than bit-for-bit.
        match (&r, &once) {
            (
                RateSpec::Empirical {
                    points: a,
                    scale: sa,
                },
                RateSpec::Empirical {
                    points: b,
                    scale: sb,
                },
            ) => {
                assert_eq!(sa, sb);
                for (pa, pb) in a.iter().zip(b.iter()) {
                    assert!((pa[0] - pb[0]).abs() < 1e-12 && (pa[1] - pb[1]).abs() < 1e-12);
                }
            }
            _ => panic!("variant changed"),
        }
    }

    #[test]
    fn integrated_rate_equals_scale_after_normalize() {
        let mut r = RateSpec::Empirical {
            points: vec![[0.0, 0.0], [2.0, 1.0], [4.0, 1.2], [6.0, 0.4], [8.0, 0.0]],
            scale: 3.0,
        };
        normalize_to_unit_area(&mut r);
        let (points, scale) = match &r {
            RateSpec::Empirical { points, scale } => (points.clone(), *scale),
            _ => panic!(),
        };
        let total = EmpiricalRate::new(points, scale).max_cum_rate();
        assert!((total - scale).abs() < 1e-12, "total = {total}");
    }
}
