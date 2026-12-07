//! Registry of model loaders selected by model name and device suffix.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use once_cell::sync::Lazy;
use apxinf_core::{Backend, Device, Result};

use crate::auto::{LoadOptions, LoadedModel};

pub type ModelFactory = fn(&Path, Device, Arc<dyn Backend>, &LoadOptions) -> Result<LoadedModel>;

/// Native families construct their concrete device context in their loader.
/// They must not receive a dummy portable backend just to enter the registry.
pub type NativeModelFactory = fn(&Path, Device, &LoadOptions) -> Result<LoadedModel>;

static NATIVE_REGISTRY: Lazy<Mutex<HashMap<&'static str, NativeModelFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

pub fn register_native(name: &'static str, factory: NativeModelFactory) {
    NATIVE_REGISTRY.lock().unwrap().insert(name, factory);
}

pub fn get_native(name: &str) -> Option<NativeModelFactory> {
    NATIVE_REGISTRY.lock().unwrap().get(name).copied()
}

static REGISTRY: Lazy<Mutex<HashMap<&'static str, ModelFactory>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

/// Register a model implementation under a stable name.
pub fn register(name: &'static str, factory: ModelFactory) {
    REGISTRY.lock().unwrap().insert(name, factory);
}
pub fn get(name: &str) -> Option<ModelFactory> {
    REGISTRY.lock().unwrap().get(name).copied()
}

pub fn list() -> Vec<&'static str> {
    let mut names = REGISTRY.lock().unwrap().keys().copied().collect::<Vec<_>>();
    names.extend(NATIVE_REGISTRY.lock().unwrap().keys().copied());
    names.sort_unstable();
    names.dedup();
    names
}
