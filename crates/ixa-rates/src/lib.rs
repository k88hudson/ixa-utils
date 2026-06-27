//! Generalized rate / hazard functions for ixa-based epidemic simulations.
//!
//! A [`RateFn`] is a non-homogeneous Poisson rate `λ(τ)` over local time `τ ≥ 0`.
//! The crate provides:
//!
//! - the [`RateFn`] trait and the [`ScaledRateFn`] scale/shift wrapper,
//! - built-in rate functions [`ConstantRate`] and [`EmpiricalRate`], unified in
//!   the static-dispatch [`Rate`] enum (a `match`-forwarding enum built with
//!   [`define_rate_fn_enum!`]: no vtable in the hot path, and extensible across
//!   crates),
//! - parametric shapes ([`ParametricDist`]) lowered to empirical curves,
//! - a serde config format ([`RateSpec`]) that resolves to runtime [`Rate`]s via
//!   [`RateSpec::resolve`] (absolute) or [`RateSpec::resolve_normalized`] (so
//!   `scale` means R0),
//! - an ixa storage layer ([`RateStore`] and [`define_rate_store!`]) for
//!   per-entity assignment and global-by-id retrieval.
//!
//! The rate-math modules are free of ixa usage (only the storage layer touches
//! ixa), so the math stays inlinable and unit-testable without a `Context`.
//!
//! # Example
//! ```
//! use ixa_rates::{RateSpec, RateFn, Resolved};
//!
//! let spec = RateSpec::Empirical { points: vec![[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]], scale: 3.0 };
//! // Normalize so `scale` is the expected event count (R0).
//! if let Resolved::Single(rate) = spec.resolve_normalized() {
//!     assert!((rate.max_cum_rate() - 3.0).abs() < 1e-9);
//! }
//! ```

#[macro_use]
mod macros;
mod constant;
mod empirical;
mod normalize;
mod parametric;
mod rate;
mod rate_fn;
mod spec;
mod storage;

pub use constant::ConstantRate;
pub use empirical::EmpiricalRate;
pub use parametric::{ParametricDist, PARAMETRIC_GRID};
pub use rate::Rate;
pub use rate_fn::{RateFn, ScaledRateFn};
pub use spec::{RateSpec, Resolved};
pub use storage::{RateFnId, RateStore};

// Re-exported at the crate root so `define_rate_store!`'s `$crate::__ixa::…`
// paths resolve. Hidden from docs.
#[doc(hidden)]
pub use storage::__ixa;
