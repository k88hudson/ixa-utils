# ixa-rates

Generalized rate / hazard functions for [ixa](https://github.com/CDCgov/ixa)-based
epidemic simulations.

## Core idea

A `RateFn` is a non-homogeneous Poisson rate `λ(τ)` over local time `τ ≥ 0`:

```rust
pub trait RateFn {
    fn rate(&self, t: f64) -> f64;                          // λ(τ)
    fn cum_rate(&self, t: f64) -> f64;                      // Λ(τ) = ∫₀^τ λ
    fn inverse_cum_rate(&self, events: f64) -> Option<f64>; // smallest τ with Λ(τ)=events
    fn max_cum_rate(&self) -> f64;                          // Λ(+∞) (∞ if unbounded)
    fn support_end(&self) -> f64;                           // earliest τ after which λ≡0
}
```

`max_cum_rate()` (area saturation) and `support_end()` (time-domain bound,
unifying the legacy `recovery_time` / `infection_duration` / `duration`) are
distinct and both queryable; the identity `max_cum_rate() == cum_rate(support_end())`
holds.

## What's in the box

- **Built-ins**: `ConstantRate` (`unbounded` or `capped`) and `EmpiricalRate`
  (piecewise-linear, precomputed cumulative), unified in the static-dispatch
  `Rate` enum (a `match`-forwarding enum, no vtable in the hot path, ~1-4 ns
  per call).
- **`ScaledRateFn`**: scale + time-shift wrapper for forecasting / thinning and
  importation (`ScaledRateFn::new(base, scale, elapsed)`).
- **`ParametricDist`**: `Gamma` / `Lognormal` / `Weibull` shapes, lowered to an
  empirical curve over an auto-derived 99.9%-mass support.
- **`RateSpec`**: serde config (`Constant` / `Empirical` / `Library` /
  `Parametric`, tag `"type"`, camelCase fields) with `validate()`. It resolves to
  runtime `Rate`s via `spec.resolve()` (absolute, e.g. importation) or
  `spec.resolve_normalized()` (area-normalized so `scale` is the expected event
  count / R0). `Parametric` shapes are lowered to empirical curves during resolve.
- **ixa storage**: `define_rate_store!` generates a data plugin, a per-entity
  assignment property, and an extension trait covering both per-person
  assignment and global-by-id retrieval. The store holds the concrete enum
  (`Vec<Rate>`) so dispatch stays static.

## Usage

Per-person infectiousness (normalize so `scale` = R0):

```rust
use ixa_rates::{RateSpec, Resolved};

let spec = RateSpec::Empirical { points: vec![[0.0, 0.0], [4.0, 1.0], [8.0, 0.0]], scale: 2.5 };
let Resolved::Single(rate) = spec.resolve_normalized() else { unreachable!() };
```

Wiring into ixa: invoke `define_rate_store!` once (`Person` is an ixa entity from
`define_entity!`), then `add_rate_fn` / `set_person_rate` / `get_person_rate_fn`:

```rust
use ixa_rates::{Rate, define_rate_store};
define_rate_store!(RateStorePlugin, RateStoreExt, Rate, Person);
```

### Assignment patterns

These all use the generated extension trait above. See
[`examples/assignment.rs`](examples/assignment.rs) for a runnable version
(`cargo run -p ixa-rates --example assignment`).

**1. Per-person rates from a hyperparameter** (continuous individual heterogeneity):
each person's R0 is drawn from a hyperprior and built into a normalized curve.

```rust
let r0: f64 = ctx.sample_distr(RatesRng, hyperprior);          // e.g. LogNormal
let Resolved::Single(rate) =
    RateSpec::Empirical { points: base_shape(), scale: r0 }.resolve_normalized()
    else { unreachable!() };
let id = ctx.add_rate_fn(rate);
ctx.set_person_rate(person, id);
```

**2. Per-person rates from a library** (discrete draw; normalization preserves
per-curve heterogeneity):

```rust
let Resolved::Library(curves) =
    RateSpec::Library { rates: vec![curve_a, curve_b], scale: 2.0 }.resolve_normalized()
    else { unreachable!() };
let ids: Vec<RateFnId> = curves.into_iter().map(|c| ctx.add_rate_fn(c)).collect();
let id = ids[ctx.sample_range(RatesRng, 0..ids.len())];
ctx.set_person_rate(person, id);
```

**3. A single rate for everyone**: store it once and read it back with
`get_rate_fn(id)`. No per-person assignment is written, so there is no
redundant per-person state.

```rust
let Resolved::Single(rate) = spec.resolve_normalized() else { unreachable!() };
let id = ctx.add_rate_fn(rate);
// wherever the model needs the rate:
let rate = ctx.get_rate_fn(id);
```

**4. A rate that depends on a property (e.g. age)**: a `RateFn` sees only time, so
resolve the property to a rate at assignment time (one rate per band).

```rust
let child = ctx.add_rate_fn(Rate::Constant(ConstantRate::capped(0.8, 7.0)));
let adult = ctx.add_rate_fn(Rate::Constant(ConstantRate::capped(0.4, 7.0)));
for &p in &people {
    let id = if ctx.get_property::<_, Age>(p).0 < 18 { child } else { adult };
    ctx.set_person_rate(p, id);
}
```

For a single global hazard (e.g. importation) with no per-person assignment, keep
the `RateFnId` from `add_rate_fn` and read it back with `ctx.get_rate_fn(id)`.

### Custom rate variants

Extends the built-ins, keeps static dispatch, works across crates (unlike
`enum_dispatch`):

```rust
use ixa_rates::{define_rate_fn_enum, ConstantRate, EmpiricalRate};
define_rate_fn_enum! {
    #[derive(Clone, Debug)]
    pub enum MyRate { Constant(ConstantRate), Empirical(EmpiricalRate), /* + your own */ }
}
```

## Tests & benches

`cargo test` (unit + cross-package parity + serde + ixa storage integration),
`cargo bench` (per-event hot-path timings).
