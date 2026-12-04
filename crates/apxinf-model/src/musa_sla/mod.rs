//! Standard SLA checkpoint ownership, independent of other model families.
//!
//! Initial host mapping is adapted from the in-tree MUSA PI0.5 implementation
//! at a773729; SLA owns subsequent configuration and weight validation changes.
//! BF16 computation and preparation are family-local. See `doc/sla.md` for
//! checkpoint, public policy, reference validation and execution contracts.

mod backend;
pub mod config;
mod load;
mod math;
mod model;
mod model_runner;
mod weights;
pub use backend::ImageLayout as SlaImageLayout;
pub(crate) use load::load;
pub use math::sinusoidal_time_embedding;
pub use model_runner::SlaModelRunner;

pub use config::{GemmaVariantConfig, SlaConfig};
pub use weights::*;

#[cfg(test)]
mod mlp_validation;
