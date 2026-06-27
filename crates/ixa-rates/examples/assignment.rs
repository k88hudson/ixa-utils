//! Four ways to give people rate functions, all through `define_rate_store!`:
//!
//! 1. per-person rates from a hyperparameter (a continuous per-person draw),
//! 2. per-person rates from a library (a discrete random draw),
//! 3. a single rate shared by everyone (stored once, read globally),
//! 4. a rate that depends on a person property (age band).
//!
//! Run with `cargo run -p ixa-rates --example assignment`. Each pattern reports
//! the per-person R0 (`max_cum_rate`) so the difference is visible.

use ixa::prelude::*;
use ixa::Context;
use ixa_rates::{ConstantRate, Rate, RateFn, RateFnId, RateSpec, Resolved};
use rand_distr::LogNormal;

define_entity!(Person);
define_rng!(RatesRng);

#[derive(Copy, Clone, Debug, PartialEq)]
struct Age(u8);
impl_property!(Age, Person, default_const = Age(0));

ixa_rates::define_rate_store!(RateStorePlugin, RateStoreExt, Rate, Person);

/// A base infectiousness shape: relative hazard over days since infection.
fn base_shape() -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [3.0, 1.0], [6.0, 0.6], [10.0, 0.0]]
}

/// (1) Per-person rates from a hyperparameter: each person's R0 is drawn from a
/// hyperprior and used to build a normalized curve, giving continuous individual
/// heterogeneity.
fn assign_from_hyperparameter(ctx: &mut Context, people: &[EntityId<Person>]) {
    let hyperprior = LogNormal::new(0.5, 0.4).unwrap();
    for &p in people {
        let r0: f64 = ctx.sample_distr(RatesRng, hyperprior);
        let Resolved::Single(rate) = (RateSpec::Empirical {
            points: base_shape(),
            scale: r0,
        })
        .resolve_normalized() else {
            unreachable!()
        };
        let id = ctx.add_rate_fn(rate);
        ctx.set_person_rate(p, id);
    }
}

/// (2) Per-person rates from a library: a fixed set of curves, each person
/// randomly assigned one (and keeping it). Normalization preserves per-curve
/// heterogeneity, so assigned R0 varies by curve.
fn assign_from_library(ctx: &mut Context, people: &[EntityId<Person>]) {
    let Resolved::Library(curves) = (RateSpec::Library {
        rates: vec![
            vec![[0.0, 0.0], [2.0, 1.0], [5.0, 0.0]],  // early, short
            vec![[0.0, 0.0], [5.0, 1.0], [12.0, 0.0]], // late, long
        ],
        scale: 2.0, // mean R0 after normalization
    })
    .resolve_normalized() else {
        unreachable!()
    };
    let ids: Vec<RateFnId> = curves.into_iter().map(|c| ctx.add_rate_fn(c)).collect();
    for &p in people {
        let pick = ctx.sample_range(RatesRng, 0..ids.len());
        ctx.set_person_rate(p, ids[pick]);
    }
}

/// (3) A single rate shared by everyone: store it once and read it back with
/// `get_rate_fn(id)`. No per-person assignment is written, so there is no
/// per-person state to store.
fn assign_single(ctx: &mut Context) -> RateFnId {
    let Resolved::Single(rate) = (RateSpec::Empirical {
        points: base_shape(),
        scale: 2.0,
    })
    .resolve_normalized() else {
        unreachable!()
    };
    ctx.add_rate_fn(rate)
}

/// (4) A rate that depends on a person property: build one rate per age band and
/// assign each person the rate for their band. A `RateFn` sees only time, so the
/// property is resolved to a rate at assignment time.
fn assign_by_age(ctx: &mut Context, people: &[EntityId<Person>]) {
    let child = ctx.add_rate_fn(Rate::Constant(ConstantRate::capped(0.8, 7.0)));
    let adult = ctx.add_rate_fn(Rate::Constant(ConstantRate::capped(0.4, 7.0)));
    for &p in people {
        let id = if ctx.get_property::<_, Age>(p).0 < 18 {
            child
        } else {
            adult
        };
        ctx.set_person_rate(p, id);
    }
}

/// Build a fresh context with a small population (alternating child / adult).
fn fresh_population() -> (Context, Vec<EntityId<Person>>) {
    let mut ctx = Context::new();
    ctx.init_random(42);
    let people = (0..6)
        .map(|i| {
            let p = ctx.add_entity(Person).unwrap();
            ctx.set_property(p, Age(if i % 2 == 0 { 8 } else { 40 }));
            p
        })
        .collect();
    (ctx, people)
}

/// Report each person's assigned R0 (for the per-person patterns).
fn report_per_person(name: &str, ctx: &Context, people: &[EntityId<Person>]) {
    let r0s: Vec<String> = people
        .iter()
        .map(|&p| format!("{:.2}", ctx.get_person_rate_fn(p).max_cum_rate()))
        .collect();
    println!("{name:>28}: per-person R0 = [{}]", r0s.join(", "));
}

fn main() {
    // Per-person patterns: each person is assigned a rate id in the store.
    for (name, assign) in [
        (
            "1. hyperparameter",
            assign_from_hyperparameter as fn(&mut Context, &[EntityId<Person>]),
        ),
        ("2. library", assign_from_library),
        ("4. by age", assign_by_age),
    ] {
        let (mut ctx, people) = fresh_population();
        assign(&mut ctx, &people);
        report_per_person(name, &ctx, &people);
    }

    // Single shared rate: no people needed, no per-person state. The model reads
    // this one rate by id wherever it needs it.
    let mut ctx = Context::new();
    let id = assign_single(&mut ctx);
    println!(
        "{:>28}: shared R0 = {:.2}",
        "3. single",
        ctx.get_rate_fn(id).max_cum_rate()
    );
}
