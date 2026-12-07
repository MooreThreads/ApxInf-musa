//! GEMM operator contracts.
//!
//! Shared public names mirror `apxinf-cuda`'s GEMM module, including the
//! `pub use` renames: `gemm::bf16` and `gemm::bf16_geglu_fused` are the
//! *functions* `gemm_bf16` and `gemm_bf16_geglu_fused`, not submodules. Model
//! code calls them by those names, so the rename is part of the contract.
//! MUSA-specific W8A8 activation producers are selected through model backend
//! seams; their addition does not change the shared GEMM entry points.

use std::cell::RefCell;
use std::rc::Rc;

use apxinf_core::{Error, Result, Tensor};

use crate::context::MusaContext;
use crate::tuning::{TuningDb, TuningMode, TuningPaths};

mod bf16;
mod fp8;
pub(crate) mod mp31_fp8;
#[cfg(apxinf_musa_available)]
mod tilelang;
mod w8a8;

pub use bf16::{
    gemm_bf16 as bf16, gemm_bf16_geglu_fused as bf16_geglu_fused, gemm_bf16_into,
    gemm_bf16_into_with,
};
pub use fp8::{gemm_fp8_bias_into, gemm_fp8_bias_residual_into, gemm_fp8_into};
pub use mp31_fp8::prepare_fp8_weight;
pub use w8a8::{
    adaptive_gate_residual_rms_quantize_w8a8_activation,
    adaptive_layer_norm_quantize_w8a8_activation, adaptive_rms_quantize_w8a8_activation,
    gemm_quantized_w8a8, gemm_quantized_w8a8_into, gemm_w8a8 as w8a8,
    norm_quantize_w8a8_activation, quantize_w8a8_activation, quantize_w8a8_bias_gelu_activation,
    quantize_w8a8_geglu_activation, quantize_w8a8_silu_mul_activation, W8A8Activation, W8A8Layout,
    W8A8ScaleMode, W8A8WeightView, SCALE_PAD as W8A8_SCALE_PAD,
};

/// Whether the compiled TileLang table serves a GEMM of these `(n, k)`
/// dims at any decode batch. The INT8 weights' KN prepack keys on this; an
/// empty table (the `tilelang` feature off, or no MUSA toolkit) always answers
/// false, and `APXINF_TILELANG=off` answers false with it.
#[cfg(apxinf_musa_available)]
pub fn tilelang_serves_gemm(n: usize, k: usize) -> bool {
    tilelang::serves_gemm(n, k)
}

#[cfg(not(apxinf_musa_available))]
pub fn tilelang_serves_gemm(_n: usize, _k: usize) -> bool {
    false
}

/// Observes BF16 GEMM operands for calibration.
///
/// Thread-local and single-installed, exactly as on CUDA: ordinary inference
/// pays one empty-cell check per GEMM, and concurrent model threads cannot see
/// each other's observer.
pub trait Bf16ActivationObserver {
    fn observe(&self, activation: &Tensor, weight: &Tensor) -> Result<()>;
}

thread_local! {
    static BF16_OBSERVER: RefCell<Option<Rc<dyn Bf16ActivationObserver>>> =
        const { RefCell::new(None) };
}

/// Uninstalls the observer on drop.
pub struct Bf16ObserverGuard;

impl Drop for Bf16ObserverGuard {
    fn drop(&mut self) {
        BF16_OBSERVER.with(|slot| *slot.borrow_mut() = None);
    }
}

/// Install a BF16 operand observer until the returned guard is dropped.
pub fn install_bf16_observer(
    observer: Rc<dyn Bf16ActivationObserver>,
) -> Result<Bf16ObserverGuard> {
    BF16_OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_some() {
            return Err(Error::Other(
                "a BF16 activation observer is already installed".into(),
            ));
        }
        *slot = Some(observer);
        Ok(Bf16ObserverGuard)
    })
}

/// Notify the installed observer, if any.
///
/// The `Rc` is cloned out of the cell before the call so a re-entrant observer
/// cannot panic on an already-borrowed cell.
pub(super) fn observe_bf16(activation: &Tensor, weight: &Tensor) -> Result<()> {
    let observer = BF16_OBSERVER.with(|slot| slot.borrow().clone());
    match observer {
        Some(observer) => observer.observe(activation, weight),
        None => Ok(()),
    }
}

/// Configure GEMM tuning for a model about to be prepared.
///
/// Provider-native plans are created lazily for the keys a real workload
/// reaches; with no native GEMM provider yet, this records the mode and the
/// database so the seam's callers behave identically, and plan resolution
/// stays a no-op until a native provider needs it.
pub fn configure_tuning(
    ctx: &MusaContext,
    mode: TuningMode,
    databases: &[TuningDb],
    paths: Option<TuningPaths>,
) -> Result<()> {
    crate::tuning::configure(ctx, mode, databases, paths)
}
