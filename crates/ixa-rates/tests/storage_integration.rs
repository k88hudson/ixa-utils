//! Integration test for the ixa storage layer: `define_rate_store!` wired into a
//! `Context`, exercising both the global-by-id (importation) path and per-entity
//! assignment.

use ixa::prelude::*;
use ixa::Context;
use ixa_rates::{Rate, RateFn, RateFnId, RateSpec, Resolved};

define_entity!(Person);

ixa_rates::define_rate_store!(RateStorePlugin, RateStoreExt, Rate, Person);

#[test]
fn global_by_id_importation_path() {
    let mut ctx = Context::new();
    let Resolved::Single(rate) = RateSpec::Constant {
        value: 0.5,
        support_end: Some(10.0),
    }
    .resolve() else {
        panic!("expected single rate");
    };
    let id = ctx.add_rate_fn(rate);
    assert_eq!(ctx.rate_fn_count(), 1);
    assert_eq!(ctx.get_rate_fn(id).rate(2.0), 0.5);
    assert_eq!(ctx.get_rate_fn(id).support_end(), 10.0);
}

#[test]
fn per_person_assignment_path() {
    let mut ctx = Context::new();

    // Build a library of curves and install each, collecting its id.
    let Resolved::Library(curves) = (RateSpec::Library {
        rates: vec![
            vec![[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]],
            vec![[0.0, 0.0], [6.0, 1.0], [12.0, 0.0]],
        ],
        scale: 1.0,
    })
    .resolve_normalized() else {
        panic!("expected library");
    };
    let ids: Vec<RateFnId> = curves.into_iter().map(|c| ctx.add_rate_fn(c)).collect();
    assert_eq!(ctx.rate_fn_count(), 2);

    // Create people and assign curves round-robin (deterministic, no RNG needed).
    let mut people = Vec::new();
    for i in 0..6 {
        let p = ctx.add_entity(Person).unwrap();
        ctx.set_person_rate(p, ids[i % ids.len()]);
        people.push(p);
    }

    // Person 0 got curve 0 (last anchor 4.0); person 1 got curve 1 (12.0).
    // support_end is the time-domain bound and is unaffected by normalization.
    assert_eq!(ctx.get_person_rate_fn(people[0]).support_end(), 4.0);
    assert_eq!(ctx.get_person_rate_fn(people[1]).support_end(), 12.0);
    // Each normalized curve integrates to the shared scale on average; here both
    // curves are positive, so each person's rate function is exercisable.
    assert!(ctx.get_person_rate_fn(people[0]).max_cum_rate() > 0.0);
}
