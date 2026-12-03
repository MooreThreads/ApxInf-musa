//! Safe MUSA seam for the backend-native Fast-WAM port.
//!
//! Family code composes these model-neutral operations. Raw FFI and provider
//! descriptors remain private to `apxinf-musa`.

use std::sync::Arc;

use apxinf_core::{Result, Tensor};
use apxinf_musa::ops;

#[derive(Clone)]
pub(crate) struct FastWamBackend {
    context: Arc<apxinf_musa::MusaContext>,
}

impl FastWamBackend {
    pub(crate) fn install_tactics(&self, options: &crate::auto::LoadOptions) -> Result<()> {
        use apxinf_musa::tuning::{TuningMode, TuningPaths};

        let ctx = self.context();
        let paths = match &options.tuning_path {
            Some(path) => TuningPaths::from_tactics(path),
            None if options.autotune => {
                return Err(apxinf_core::Error::Other(
                    "Fast-WAM autotune requires an explicit tactics output file".into(),
                ))
            }
            None => TuningPaths::resolve_for_device(
                "configs/tuning",
                ctx.caps(),
                ctx.library_versions(),
            ),
        };
        let database =
            if paths.tactics.exists() || (options.tuning_path.is_some() && !options.autotune) {
                Some(paths.load_database()?)
            } else {
                None
            };
        let mode = if options.autotune {
            TuningMode::AutoTune
        } else {
            TuningMode::Inference
        };
        apxinf_musa::kernels::gemm::configure_tuning(ctx, mode, database.as_slice(), Some(paths))?;
        if options.tuning_path.is_some()
            && !options.autotune
            && ctx.tuning().store().record_count() == 0
        {
            return Err(apxinf_core::Error::Other(
                "Fast-WAM tactics empty or incompatible; rerun autotune".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn new(device_id: usize) -> Result<Self> {
        Ok(Self {
            context: Arc::new(apxinf_musa::MusaContext::new(device_id)?),
        })
    }

    pub(crate) fn context(&self) -> &apxinf_musa::MusaContext {
        &self.context
    }

    pub(crate) fn context_arc(&self) -> Arc<apxinf_musa::MusaContext> {
        Arc::clone(&self.context)
    }

    pub(crate) fn device_id(&self) -> usize {
        self.context.device_id()
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.context.synchronize()
    }

    pub(crate) fn to_device(&self, tensor: &Tensor) -> Result<Tensor> {
        apxinf_musa::transfers::to_device(tensor, self.device_id())
    }

    /// Apply a checkpoint linear whose stored matrix is canonical `[K, N]`.
    /// Activations are matrices `[M, K]`; the returned bias add is BF16 and
    /// follows NumPy last-axis broadcasting.
    pub(crate) fn linear(&self, input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        ops::gemm_bf16_bias(&self.context, input, weight, bias)
    }
}
