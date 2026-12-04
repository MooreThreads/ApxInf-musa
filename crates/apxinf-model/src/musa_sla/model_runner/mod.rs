//! Execution lifecycle; model and weights never depend on this module.
mod prepare;
mod runner;
pub use runner::SlaModelRunner;
