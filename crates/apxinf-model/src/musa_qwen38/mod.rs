//! Native MUSA Qwen3.8 checkpoint loading, hybrid model blocks and request runner.
pub mod model;
pub mod request;
pub mod runner;
mod config;
mod weights;
pub(crate) use config::Qwen38Config;

use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{Result, Tensor};

/// Load the native MUSA Qwen3.8 runner directly.
pub fn load_eager_runner(
    path: impl AsRef<Path>,
    device_id: usize,
    capacity: usize,
) -> Result<runner::EagerRunner> {
    runner::EagerRunner::load(path, device_id, capacity)
}

/// Validate an in-memory HF tensor map without constructing a runtime.
pub fn inspect_hf_weights(tensors: HashMap<String, Tensor>) -> Result<usize> {
    let weights = weights::from_hf_map(tensors)?;
    Ok(weights.root.len() + weights.layers.iter().map(|l| l.gdn.as_ref().map_or(0, |x| x.tensors.len()) + l.attention.as_ref().map_or(0, |x| x.tensors.len())).sum::<usize>())
}
