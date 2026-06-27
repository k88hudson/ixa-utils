//! Per-event hot-path microbenchmarks: `rate` / `cum_rate` / `inverse_cum_rate`
//! for the built-in rates and a `ScaledRateFn` wrapper, confirming static
//! dispatch keeps the cost in the few-ns range.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use ixa_rates::{
    ConstantRate, EmpiricalRate, ParametricDist, Rate, RateFn, RateSpec, Resolved, ScaledRateFn,
};

fn empirical_curve() -> EmpiricalRate {
    EmpiricalRate::new(
        vec![[0.0, 0.0], [2.0, 1.0], [4.0, 1.5], [6.0, 0.8], [8.0, 0.0]],
        2.0,
    )
}

/// A 128-anchor curve, the size a `Parametric` shape lowers to. Exercises the
/// binary-search cum / inverse paths where a linear scan would be O(n).
fn large_curve() -> Rate {
    let spec = RateSpec::Parametric {
        dist: ParametricDist::Gamma {
            shape: 3.0,
            scale: 2.0,
        },
        scale: 1.0,
    };
    match spec.resolve() {
        Resolved::Single(rate) => rate,
        Resolved::Library(_) => unreachable!(),
    }
}

fn bench_hot_path(c: &mut Criterion) {
    let constant = Rate::Constant(ConstantRate::unbounded(0.5));
    let empirical = Rate::Empirical(empirical_curve());

    c.bench_function("constant_rate", |b| {
        b.iter(|| black_box(&constant).rate(black_box(3.0)))
    });
    c.bench_function("constant_inverse_cum_rate", |b| {
        b.iter(|| black_box(&constant).inverse_cum_rate(black_box(1.7)))
    });

    c.bench_function("empirical_rate", |b| {
        b.iter(|| black_box(&empirical).rate(black_box(3.7)))
    });
    c.bench_function("empirical_cum_rate", |b| {
        b.iter(|| black_box(&empirical).cum_rate(black_box(3.7)))
    });
    c.bench_function("empirical_inverse_cum_rate", |b| {
        b.iter(|| black_box(&empirical).inverse_cum_rate(black_box(1.7)))
    });

    let scaled = ScaledRateFn::new(&empirical, 1.3, 1.5);
    c.bench_function("scaled_empirical_inverse_cum_rate", |b| {
        b.iter(|| black_box(&scaled).inverse_cum_rate(black_box(1.0)))
    });

    // 128-anchor curve, evaluated deep in the curve so a linear scan would walk
    // most of the segments. Confirms the binary search keeps these flat.
    let large = large_curve();
    let deep_t = large.support_end() * 0.95;
    let deep_c = large.max_cum_rate() * 0.95;
    c.bench_function("large_empirical_cum_rate_deep", |b| {
        b.iter(|| black_box(&large).cum_rate(black_box(deep_t)))
    });
    c.bench_function("large_empirical_inverse_cum_rate_deep", |b| {
        b.iter(|| black_box(&large).inverse_cum_rate(black_box(deep_c)))
    });
}

criterion_group!(benches, bench_hot_path);
criterion_main!(benches);
