//! Parity tests: the unified types must reproduce each canonical rate-function
//! shape (an unbounded constant hazard, a duration-capped constant, and a
//! piecewise-linear empirical curve) on the domain that matters.

use ixa_rates::{ConstantRate, EmpiricalRate, RateFn, ScaledRateFn};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

// --- duration-capped constant ----------------------------------------------
// rate(t)=r if t<=dur else 0; cum_rate=r*min(t,dur); inverse=events/r if <=dur.

#[test]
fn capped_constant_rate_cum_inverse() {
    let (r, dur) = (0.7, 5.0);
    let rate = ConstantRate::capped(r, dur);
    for t in [0.0, 1.0, 2.5, 5.0, 5.5, 10.0] {
        let want_rate = if t <= dur { r } else { 0.0 };
        let want_cum = r * t.min(dur);
        assert!(close(rate.rate(t), want_rate), "rate t={t}");
        assert!(close(rate.cum_rate(t), want_cum), "cum t={t}");
    }
    for events in [0.5, 1.0, 3.5, 3.5000001 * r] {
        let want = if events / r <= dur {
            Some(events / r)
        } else {
            None
        };
        assert_eq!(
            rate.inverse_cum_rate(events),
            want,
            "inverse events={events}"
        );
    }
    assert_eq!(rate.support_end(), dur);
}

// --- capped constant: inverse caps at the cutoff ---------------------------
// inverse_cum_rate returns None past t_end; rate/cum_rate hold on [0, t_end].

#[test]
fn capped_constant_inverse_caps_at_cutoff() {
    let (r, t_end) = (0.3, 12.0);
    let rate = ConstantRate::capped(r, t_end);
    // inverse(events) = events/r if events/r <= t_end else None.
    for events in [0.1, 1.0, r * t_end, r * t_end + 1e-6] {
        let want = if events / r <= t_end {
            Some(events / r)
        } else {
            None
        };
        assert_eq!(rate.inverse_cum_rate(events), want, "events={events}");
    }
    // On the reachable domain [0, t_end], rate ≡ r and cum ≡ r·t.
    for t in [0.0, 3.0, 6.5, t_end] {
        assert!(close(rate.rate(t), r));
        assert!(close(rate.cum_rate(t), r * t));
    }
    assert_eq!(rate.support_end(), t_end);
}

// --- unbounded constant: never saturates -----------------------------------

#[test]
fn unbounded_constant_never_saturates() {
    let rate = ConstantRate::unbounded(0.5);
    assert_eq!(rate.max_cum_rate(), f64::INFINITY);
    assert_eq!(rate.support_end(), f64::INFINITY);
    // inverse never None for a positive rate.
    for events in [0.1, 100.0, 1e12] {
        assert!(rate.inverse_cum_rate(events).is_some());
    }
}

// --- support_end unification + max_cum_rate ≡ cum_rate(support_end()) -------

#[test]
fn support_end_unification() {
    // capped constant -> the cap; unbounded -> ∞; empirical tail -> last positive.
    assert_eq!(ConstantRate::capped(1.0, 7.0).support_end(), 7.0);
    assert_eq!(ConstantRate::unbounded(1.0).support_end(), f64::INFINITY);
    // Trailing-zero tail: support ends at the last positive anchor (5.0), not 10.0.
    let tail = vec![[0.0, 1.0], [5.0, 0.0], [10.0, 0.0]];
    assert_eq!(EmpiricalRate::new(tail, 1.0).support_end(), 5.0);
}

#[test]
fn max_cum_rate_identity_holds() {
    let rates: Vec<Box<dyn RateFn>> = vec![
        Box::new(ConstantRate::capped(0.4, 9.0)),
        Box::new(EmpiricalRate::new(
            vec![[0.0, 0.0], [3.0, 2.0], [6.0, 0.0], [9.0, 0.0]],
            1.7,
        )),
    ];
    for r in &rates {
        let se = r.support_end();
        assert!(se.is_finite());
        assert!(close(r.max_cum_rate(), r.cum_rate(se)));
    }
}

// --- importation pattern: ScaledRateFn(rate, 1.0, elapsed) + inverse --------
// The non-homogeneous-Poisson importation / forecast usage pattern.

#[test]
fn scaled_importation_pattern() {
    let base = ConstantRate::capped(0.5, 20.0);
    let elapsed = 4.0;
    let scaled = ScaledRateFn::new(&base, 1.0, elapsed);
    // Drawing e events from now: time is e / rate, measured from `elapsed`.
    let e = 1.5;
    let t = scaled.inverse_cum_rate(e).unwrap();
    assert!(close(t, e / 0.5));
    // Equivalent absolute time matches the base curve.
    assert!(close(
        base.cum_rate(elapsed + t) - base.cum_rate(elapsed),
        e
    ));
}

// --- forecast/thinning roundtrip on a scaled empirical wrapper --------------

#[test]
fn scaled_empirical_roundtrip() {
    let base = EmpiricalRate::new(vec![[0.0, 0.0], [4.0, 2.0], [8.0, 0.0]], 1.0);
    let scaled = ScaledRateFn::new(&base, 1.3, 2.0);
    for e in [0.1, 0.5, 1.0] {
        if let Some(t) = scaled.inverse_cum_rate(e) {
            assert!(close(scaled.cum_rate(t), e), "e={e} t={t}");
        }
    }
}
