//! The [`define_rate_fn_enum!`](crate::define_rate_fn_enum) macro.

/// Define an enum whose variants are [`RateFn`](crate::RateFn) implementors and
/// generate the forwarding `impl RateFn` (plus a `From` for each variant's
/// inner type).
///
/// This is static, inlinable dispatch (the generated impl is a `match`, exactly
/// like a hand-written one), and unlike `enum_dispatch` it works across crates,
/// so a downstream crate can mix the built-in [`ConstantRate`](crate::ConstantRate)
/// / [`EmpiricalRate`](crate::EmpiricalRate) with its own rate types and keep a
/// single concrete enum (which [`RateStore`](crate::RateStore) /
/// [`define_rate_store!`](crate::define_rate_store) store contiguously).
///
/// ```
/// use ixa_rates::{define_rate_fn_enum, ConstantRate, EmpiricalRate, RateFn};
///
/// define_rate_fn_enum! {
///     #[derive(Clone, Debug)]
///     pub enum MyRate {
///         Constant(ConstantRate),
///         Empirical(EmpiricalRate),
///     }
/// }
///
/// let r: MyRate = ConstantRate::unbounded(0.5).into();
/// assert_eq!(r.rate(2.0), 0.5);
/// ```
#[macro_export]
macro_rules! define_rate_fn_enum {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($variant:ident($inner:ty)),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis enum $name {
            $($variant($inner)),+
        }

        impl $crate::RateFn for $name {
            #[inline]
            fn rate(&self, t: f64) -> f64 {
                match self {
                    $(Self::$variant(inner) => $crate::RateFn::rate(inner, t)),+
                }
            }
            #[inline]
            fn cum_rate(&self, t: f64) -> f64 {
                match self {
                    $(Self::$variant(inner) => $crate::RateFn::cum_rate(inner, t)),+
                }
            }
            #[inline]
            fn inverse_cum_rate(&self, events: f64) -> ::core::option::Option<f64> {
                match self {
                    $(Self::$variant(inner) => $crate::RateFn::inverse_cum_rate(inner, events)),+
                }
            }
            #[inline]
            fn max_cum_rate(&self) -> f64 {
                match self {
                    $(Self::$variant(inner) => $crate::RateFn::max_cum_rate(inner)),+
                }
            }
            #[inline]
            fn support_end(&self) -> f64 {
                match self {
                    $(Self::$variant(inner) => $crate::RateFn::support_end(inner)),+
                }
            }
        }

        $(
            impl ::core::convert::From<$inner> for $name {
                #[inline]
                fn from(inner: $inner) -> Self {
                    Self::$variant(inner)
                }
            }
        )+
    };
}
