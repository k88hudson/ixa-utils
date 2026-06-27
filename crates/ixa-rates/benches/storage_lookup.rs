//! Per-person rate lookup: the `EntityMap`-backed store (via `define_rate_store!`)
//! vs. an equivalent ixa-property assignment. Both end in the same `Vec<Rate>`
//! index and `.rate(t)` call, so the delta is the assignment-lookup mechanism.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use ixa::prelude::*;
use ixa::Context;
use ixa_rates::{EmpiricalRate, Rate, RateFn, RateFnId};

define_entity!(BenchPerson);

// EntityMap-backed store under test.
ixa_rates::define_rate_store!(StorePlugin, StoreExt, Rate, BenchPerson);

// Property-backed comparison: a per-person index plus a plain `Vec<Rate>` plugin.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct PropAssigned(usize);
impl_property!(PropAssigned, BenchPerson, default_const = PropAssigned(0));
define_data_plugin!(PropRatesPlugin, Vec<Rate>, Vec::new());

const N: usize = 2000;

fn curves() -> Vec<Rate> {
    (0..8)
        .map(|k| {
            Rate::Empirical(EmpiricalRate::new(
                vec![[0.0, 0.0], [3.0, 1.0 + k as f64 * 0.1], [8.0, 0.0]],
                1.0,
            ))
        })
        .collect()
}

fn bench_lookup(c: &mut Criterion) {
    // EntityMap store.
    let mut ctx = Context::new();
    let ids: Vec<RateFnId> = curves().into_iter().map(|r| ctx.add_rate_fn(r)).collect();
    let people: Vec<EntityId<BenchPerson>> = (0..N)
        .map(|i| {
            let p = ctx.add_entity(BenchPerson).unwrap();
            ctx.set_person_rate(p, ids[i % ids.len()]);
            p
        })
        .collect();

    // Property store.
    let mut pctx = Context::new();
    *pctx.get_data_mut(PropRatesPlugin) = curves();
    let ppeople: Vec<EntityId<BenchPerson>> = (0..N)
        .map(|i| {
            let p = pctx.add_entity(BenchPerson).unwrap();
            pctx.set_property(p, PropAssigned(i % 8));
            p
        })
        .collect();

    c.bench_function("lookup_entitymap", |b| {
        b.iter(|| {
            let mut acc = 0.0;
            for &p in &people {
                acc += black_box(&ctx).get_person_rate_fn(p).rate(2.0);
            }
            acc
        })
    });
    c.bench_function("lookup_property", |b| {
        b.iter(|| {
            let mut acc = 0.0;
            for &p in &ppeople {
                let id = black_box(&pctx).get_property::<_, PropAssigned>(p).0;
                acc += pctx.get_data(PropRatesPlugin)[id].rate(2.0);
            }
            acc
        })
    });
}

criterion_group!(benches, bench_lookup);
criterion_main!(benches);
