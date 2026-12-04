//! One SLA dataflow: vision -> prefix/KV -> fixed-step action generation.
//! Precision, fused topology and physical weight representations live in Blocks.
//! ModelRunner and prepare own execution policy, capture, workspaces and input binding.

use super::backend::DeviceBuffer;
use apxinf_core::{Error, Result, Tensor};
use blocks::{Bf16Blocks, Bf16PrefixKvCache, Bf16StepModulation};

mod blocks;
use crate::musa_sla::backend::{self, Context};
use crate::musa_sla::weights::Bf16Weights;
use crate::musa_sla::SlaImageLayout;
use crate::musa_sla::{sinusoidal_time_embedding, SlaConfig};
use apxinf_core::DType;
pub(in crate::musa_sla) use blocks::L3Policies;
use std::sync::Arc;
/// Resource requirements supplied by a model implementation. Execution owns
/// allocation, warmup, capture and lifetime; this description allocates nothing.
pub struct WorkspaceRequirements {
    pub bytes: usize,
}
impl Bf16Blocks {
    /// RGB bytes to patch-major BF16.
    ///
    /// This checkpoint-fixed canonicalization is part of the captured model
    /// computation, after the policy has resized the public RGB input.
    fn preprocess(
        &self,
        images: &DeviceBuffer,
        patches: &Tensor,
        layout: SlaImageLayout,
    ) -> Result<()> {
        use crate::musa_sla::backend::ops;

        let config = &self.config;
        let mut patches = patches.clone();
        ops::gather(
            &self.backend,
            ops::GatherArgs::rgb_to_patches(
                images,
                &mut patches,
                ops::GatherPatchGeometry {
                    views: config.num_views,
                    image_size: config.image_size,
                    patch_size: config.patch_size,
                    nhwc: matches!(layout, SlaImageLayout::Nhwc),
                },
            ),
        )
    }
}

impl SlaModel {
    pub fn name(&self) -> &'static str {
        if self.blocks.weights.mlp_int8 {
            "mlp_int8"
        } else {
            "bf16"
        }
    }
    pub(in crate::musa_sla) fn backend(&self) -> &Arc<Context> {
        &self.blocks.backend
    }
    pub(in crate::musa_sla) fn config(&self) -> &crate::musa_sla::SlaConfig {
        &self.blocks.config
    }
    pub(in crate::musa_sla) fn workspace_requirements(
        &self,
        tokens: usize,
    ) -> Result<WorkspaceRequirements> {
        self.blocks.workspace_requirements(tokens)
    }
}

pub use blocks::bf16::{
    action_layer_bf16, language_layer_bf16, vision_layer_bf16, vision_patch_embed_bf16,
    Bf16ActionLayerOutput, Bf16LanguageLayerOutput,
};
pub type Bf16Model = std::sync::Arc<SlaModel>;

impl SlaModel {
    pub(in crate::musa_sla) fn preprocess_rgb(
        &self,
        images: &DeviceBuffer,
        patches: &Tensor,
        layout: SlaImageLayout,
    ) -> Result<()> {
        self.blocks.preprocess(images, patches, layout)
    }
}

/// Every activation, input and output of this port is BF16.
///
/// The precision lives in the linear layers' representation, not in the tensors
/// that flow between them. MLP W8A8 quantizes inside selected linear operations
/// and returns BF16; the rest of the model keeps this activation contract.
pub(in crate::musa_sla) const ACTIVATION_DTYPE: DType = DType::BF16;

pub struct SlaModel {
    blocks: Bf16Blocks,
    /// Every step's modulation, built once by [`Self::new`].
    ///
    /// The flow schedule comes from config and the projection weights from the
    /// checkpoint, so this is one of the model's own constants — not a request
    /// cache, and it cannot go stale. Holding it here is also what lets a
    /// captured graph read it: these are ordinary driver allocations, which is
    /// only safe because something owns them for the life of the graph, and the
    /// captured graph owning this model is that something.
    modulation: Vec<Bf16StepModulation>,
}

impl SlaModel {
    /// Assemble the model together with its per-step constants.
    ///
    /// This is the only place modulation is computed. It runs while the loader
    /// has no traversal workspace bound, so the tensors land in ordinary device
    /// memory — an arena allocation would not survive the reset at the head of
    /// the next traversal, and a captured graph would replay against whatever
    /// took its addresses.
    pub fn new(blocks: Bf16Blocks, embeddings: &[Tensor]) -> Result<Self> {
        let modulation = blocks.compute_all_modulation(embeddings)?;
        Ok(Self { blocks, modulation })
    }

    pub fn modulation(&self) -> &[Bf16StepModulation] {
        &self.modulation
    }

    pub fn encode_vision(&self, patches: &Tensor) -> Result<Tensor> {
        self.blocks.encode_vision(patches)
    }

    pub fn embed_prefix(
        &self,
        vision: &Tensor,
        ids: &DeviceBuffer,
        count: usize,
    ) -> Result<Tensor> {
        self.blocks.embed_prefix(vision, ids, count)
    }
    pub fn prefix_forward(&self, prefix: &Tensor) -> Result<Bf16PrefixKvCache> {
        self.blocks.prefix_forward(prefix)
    }

    pub fn denoise_all_steps(&self, noise: &Tensor, prefix: &Bf16PrefixKvCache) -> Result<Tensor> {
        let config = &self.blocks.config;
        if self.modulation.len() != config.num_flow_steps {
            return Err(Error::Other(format!(
                "SLA expected {} precomputed modulation sets, got {}",
                config.num_flow_steps,
                self.modulation.len()
            )));
        }
        let mut state = noise.clone();
        let dt = -config.flow_start_time / config.num_flow_steps as f32;
        for modulation in &self.modulation {
            state = self
                .blocks
                .denoise_step_with_modulation(&state, modulation, prefix, dt)?;
        }
        Ok(state)
    }

    fn infer_impl(
        &self,
        patches: &Tensor,
        ids: &DeviceBuffer,
        count: usize,
        noise: &Tensor,
        _native: bool,
    ) -> Result<Tensor> {
        let vision = self.blocks.encode_vision(patches)?;
        let prefix = self.blocks.embed_prefix(&vision, ids, count)?;
        let prefix = self.blocks.prefix_forward(&prefix)?;
        self.denoise_all_steps(noise, &prefix)
    }

    pub fn infer(
        &self,
        patches: &Tensor,
        ids: &DeviceBuffer,
        count: usize,
        noise: &Tensor,
    ) -> Result<Tensor> {
        self.infer_impl(patches, ids, count, noise, false)
    }

    pub fn infer_native(
        &self,
        patches: &Tensor,
        ids: &DeviceBuffer,
        count: usize,
        noise: &Tensor,
    ) -> Result<Tensor> {
        self.infer_impl(patches, ids, count, noise, true)
    }
}

pub fn build_bf16_model(
    backend: Arc<Context>,
    config: Arc<SlaConfig>,
    weights: Arc<Bf16Weights>,
    embeddings: &[Tensor],
) -> Result<Arc<SlaModel>> {
    build_bf16_model_with_policies(backend, config, weights, L3Policies::default(), embeddings)
}
pub(in crate::musa_sla) fn build_bf16_model_with_policies(
    backend: Arc<Context>,
    config: Arc<SlaConfig>,
    weights: Arc<Bf16Weights>,
    policies: L3Policies,
    embeddings: &[Tensor],
) -> Result<Arc<SlaModel>> {
    Ok(Arc::new(SlaModel::new(
        Bf16Blocks::new(backend, config, weights, policies)?,
        embeddings,
    )?))
}
pub fn upload_time_embeddings_bf16(config: &SlaConfig, context: &Context) -> Result<Vec<Tensor>> {
    (0..config.num_flow_steps)
        .map(|step| {
            let time = config.flow_start_time * (1.0 - step as f32 / config.num_flow_steps as f32);
            let values = sinusoidal_time_embedding(
                time,
                config.action_expert.width,
                config.time_min_period,
                config.time_max_period,
            )
            .into_iter()
            .map(half::bf16::from_f32)
            .collect::<Vec<_>>();
            backend::to_device(
                context,
                &Tensor::from_bf16(vec![1, config.action_expert.width], &values)?,
            )
        })
        .collect()
}
