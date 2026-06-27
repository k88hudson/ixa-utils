//! The built-in static-dispatch rate enum.

use crate::{ConstantRate, EmpiricalRate};

crate::define_rate_fn_enum! {
    /// A resolved concrete rate function. The forwarding [`RateFn`](crate::RateFn)
    /// impl is a `match` (static, inlinable dispatch, no vtable), so a `Vec<Rate>`
    /// stores rate functions contiguously and the per-event hot path stays
    /// branch-predictable.
    ///
    /// Consumers needing extra variants declare their own enum with
    /// [`define_rate_fn_enum!`](crate::define_rate_fn_enum), mixing
    /// [`ConstantRate`] / [`EmpiricalRate`] with custom types;
    /// [`RateStore`](crate::RateStore) and [`define_rate_store!`](crate::define_rate_store)
    /// are generic over the enum.
    #[derive(Clone, Debug)]
    pub enum Rate {
        Constant(ConstantRate),
        Empirical(EmpiricalRate),
    }
}
