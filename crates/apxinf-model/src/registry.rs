//! Registry of model loaders selected by model name and device suffix.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use once_cell::sync::Lazy;
use apxinf_core::{Backend, Device, Result};

use crate::auto::{LoadOptions, LoadedModel};

pub type ModelFactory = fn(&Path, Device, Arc<dyn Backend>, &LoadOptions) -> Result<LoadedModel>;

static REGISTRY: Lazy<Mutex<HashMap<&'static str, ModelFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

/// A concrete accelerator runtime creates its own context and has no portable Backend.
pub(crate) type NativeFactory = fn(&Path, Device, &LoadOptions) -> Result<LoadedModel>;

static NATIVE: Lazy<Mutex<HashMap<&'static str, NativeFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

#[cfg(feature = "musa")]
pub(crate) fn register_native(name: &'static str, factory: NativeFactory) {
    NATIVE.lock().unwrap().insert(name, factory);
}

pub(crate) fn native(name: &str) -> Option<NativeFactory> {
    NATIVE.lock().unwrap().get(name).copied()
}

/// Register a model implementation under a stable name.
pub fn register(name: &'static str, factory: ModelFactory) {
    REGISTRY.lock().unwrap().insert(name, factory);
}
pub fn get(name: &str) -> Option<ModelFactory> {
    REGISTRY.lock().unwrap().get(name).copied()
}

pub fn list() -> Vec<&'static str> {
    let mut names = REGISTRY.lock().unwrap().keys().copied().collect::<Vec<_>>();
    names.extend(NATIVE.lock().unwrap().keys().copied());
    names.sort_unstable();
    names.dedup();
    names
}
