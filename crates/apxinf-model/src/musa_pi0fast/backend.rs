//! Backend seam for π0-FAST on MUSA.
//!
//! The model code names every operator through this module instead of naming
//! `apxinf_musa` directly, so the executor and runtime read like the CUDA ones
//! and the operator set the port depends on is one list.

pub use apxinf_musa::buffer::MusaBuffer as DeviceBuffer;
pub use apxinf_musa::context::MusaContext as Context;
pub use apxinf_musa::ops;

pub type RuntimeBackend = Context;
