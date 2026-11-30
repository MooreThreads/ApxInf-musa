//! Standalone native-HF BF16 eager execution.
use super::{
    config::*,
    model::{
        attention::{AttentionBlock, KvState},
        mlp::Qwen38MlpBf16,
        Qwen38GdnBf16Block, Qwen38GdnBf16State, Qwen38GdnBf16Weights,
    },
    request::RequestState,
    vision,
};
use crate::qwen38_vision::{
    rope_positions, single_image_grid, VisionWeights, IMAGE_TOKEN_ID, PATCH_WIDTH, VISION_MERGE,
    VISION_PATCH_SIZE, VISION_TEMPORAL_PATCH_SIZE,
};
use crate::{vision_preprocess::VisionContract, ImageInput};
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_musa::{kernels::qwen38, ops, transfers, MusaBuffer, MusaContext};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};

fn validate_tuning(position: usize, poisoned: bool) -> Result<()> {
    if poisoned || position != 0 {
        return Err(error(
            "tuning requires a healthy request at position zero; reset first",
        ));
    }
    Ok(())
}
const EMBED: &str = "model.language_model.embed_tokens.weight";
const NORM: &str = "model.language_model.norm.weight";
const HEAD: &str = "lm_head.weight";
const MLP: &[&str] = &[
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];
const ATTENTION: &[&str] = &[
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
];
const GDN: &[&str] = &[
    "input_layernorm.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "linear_attn.out_proj.weight",
];
fn error(message: impl Into<String>) -> Error {
    Error::Other(message.into())
}
fn skipped(name: &str) -> bool {
    ["model.visual.", "model.mtp.", "visual.", "mtp."]
        .iter()
        .any(|p| name.starts_with(p))
}
fn layer_names(layer: usize, suffixes: &[&str]) -> Vec<String> {
    suffixes
        .iter()
        .map(|s| format!("model.language_model.layers.{layer}.{s}"))
        .collect()
}
fn required_names() -> BTreeSet<String> {
    let mut names: BTreeSet<_> = [EMBED, NORM, HEAD].into_iter().map(str::to_owned).collect();
    for layer in 0..LAYERS {
        names.extend(layer_names(layer, MLP));
        names.extend(layer_names(
            layer,
            if is_full_attention(layer) {
                ATTENTION
            } else {
                GDN
            },
        ));
    }
    names
}

/// One native shard plus one block's raw tensors at a time. A boundary shard may
/// be reread; we deliberately trade I/O for bounded host memory rather than
/// retaining the entire 27B checkpoint. The native loader itself copies a shard.
struct Shards {
    locations: BTreeMap<String, PathBuf>,
    cached_path: Option<PathBuf>,
    cached: HashMap<String, Tensor>,
}
impl Shards {
    fn open(path: &Path) -> Result<Self> {
        let files = apxinf_loader::safetensors::safetensors_files(path).map_err(error)?;
        let index = if path.is_dir() {
            path.join("model.safetensors.index.json")
        } else {
            path.to_owned()
        };
        let (locations, cached_path, cached) =
            if index.extension().and_then(|e| e.to_str()) == Some("json") && index.is_file() {
                #[derive(serde::Deserialize)]
                struct Index {
                    weight_map: BTreeMap<String, String>,
                }
                let index_data: Index = serde_json::from_slice(
                    &std::fs::read(&index).map_err(|e| error(e.to_string()))?,
                )
                .map_err(|e| error(e.to_string()))?;
                let root = index.parent().unwrap_or(Path::new("."));
                let locations = index_data
                    .weight_map
                    .into_iter()
                    .map(|(n, p)| (n, root.join(p)))
                    .collect();
                (locations, None, HashMap::new())
            } else {
                if files.len() != 1 {
                    return Err(error("checkpoint requires a shard index"));
                }
                let (map, _) = apxinf_loader::safetensors::load_native(&files[0]).map_err(error)?;
                let locations = map.keys().map(|n| (n.clone(), files[0].clone())).collect();
                (locations, Some(files[0].clone()), map)
            };
        let this = Self {
            locations,
            cached_path,
            cached,
        };
        let actual: BTreeSet<_> = this
            .locations
            .keys()
            .filter(|n| !skipped(n))
            .cloned()
            .collect();
        let required = required_names();
        if actual != required {
            return Err(error(format!(
                "HF text inventory must contain exactly 851 keys; missing={:?}, unexpected={:?}",
                required.difference(&actual).collect::<Vec<_>>(),
                actual.difference(&required).collect::<Vec<_>>()
            )));
        }
        Ok(this)
    }
    fn take(&mut self, name: &str) -> Result<Tensor> {
        let path = self
            .locations
            .get(name)
            .ok_or_else(|| error(format!("missing {name}")))?
            .clone();
        if self.cached_path.as_ref() != Some(&path) {
            self.cached.clear();
            self.cached_path = None;
            let (map, _) = apxinf_loader::safetensors::load_native(&path).map_err(error)?;
            // Check actual text names against the index, not only index claims.
            for key in map.keys().filter(|n| !skipped(n)) {
                if self.locations.get(key) != Some(&path) {
                    return Err(error(format!("unindexed or misplaced tensor {key}")));
                }
            }
            for (key, assigned) in &self.locations {
                if assigned == &path && !skipped(key) && !map.contains_key(key) {
                    return Err(error(format!("missing {key} in {}", path.display())));
                }
            }
            self.cached = map;
            self.cached_path = Some(path);
        }
        self.cached
            .remove(name)
            .ok_or_else(|| error(format!("missing or duplicate consumption of {name}")))
    }
    fn layer(&mut self, layer: usize, suffixes: &[&str]) -> Result<HashMap<String, Tensor>> {
        layer_names(layer, suffixes)
            .into_iter()
            .map(|name| {
                let t = self.take(&name)?;
                Ok((name, t))
            })
            .collect()
    }
}

enum Mixer {
    Gdn {
        block: Qwen38GdnBf16Block,
        state: Qwen38GdnBf16State,
        workspace: crate::musa_qwen38::model::fixed::LayerWorkspace,
    },
    Attention {
        block: AttentionBlock,
        cache: KvState,
    },
}
struct Layer {
    mixer: Mixer,
    mlp: Qwen38MlpBf16,
}

struct ImagePrefill {
    offset: usize,
    embeddings: Tensor,
    positions: Tensor,
}

impl ImagePrefill {
    fn insert(&self, ctx: &MusaContext, hidden: &Tensor, start: usize, rows: usize) -> Result<()> {
        let first = self.offset.max(start);
        let end = (self.offset + self.embeddings.shape().dims()[0]).min(start + rows);
        if first < end {
            let row_bytes = HIDDEN * DType::BF16.size_in_bytes();
            let bytes = (end - first) * row_bytes;
            let source = MusaBuffer::from_tensor(&self.embeddings).map_err(error)?
                .view((first - self.offset) * row_bytes, bytes).map_err(error)?;
            MusaBuffer::from_tensor(hidden).map_err(error)?
                .view((first - start) * row_bytes, bytes).map_err(error)?
                .copy_from_device_async(&source, bytes, ctx.stream()).map_err(error)?;
        }
        Ok(())
    }
}

/// Single-sequence eager runner. Outputs remain on the MUSA device in BF16.
/// An execution error poisons the whole request until a successful reset.
/// Every token is synchronized before its position is committed (correctness,
/// not a performance path). No quantization or Gemma embedding scaling is used.
pub struct EagerRunner {
    greedy_token: Option<Tensor>,
    ctx: Arc<MusaContext>,
    embedding: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
    vision: Option<(VisionContract, VisionWeights)>,
    layers: Vec<Layer>,
    request: RequestState,
    rope_delta: isize,
    capacity: usize,
    prefill_chunk: usize,
    poisoned: bool,
    prefill_gdn: Option<apxinf_musa::native_gdn_prefill::NativeGdnPrefill>,
    prefill_attention: Option<apxinf_musa::native_attention::NativeAttention>,
}
fn validate_capacity(capacity: usize, maximum: usize) -> Result<()> {
    if capacity == 0 || capacity > maximum || capacity > i32::MAX as usize {
        return Err(error(format!(
            "capacity must be in 1..={maximum} and fit i32"
        )));
    }
    Ok(())
}
fn validate_forward(
    tokens: &[u32],
    start: usize,
    position: usize,
    capacity: usize,
    poisoned: bool,
) -> Result<()> {
    if poisoned {
        return Err(error("request is poisoned; reset required"));
    }
    if tokens.is_empty() {
        return Err(error("tokens must not be empty"));
    }
    if start != position {
        return Err(error("start_pos must equal current request position"));
    }
    if start
        .checked_add(tokens.len())
        .filter(|&end| end <= capacity)
        .is_none()
    {
        return Err(error("token range exceeds capacity"));
    }
    if tokens.iter().any(|&t| t as usize >= VOCAB) {
        return Err(error("token id outside vocabulary"));
    }
    Ok(())
}
fn upload_root(
    shards: &mut Shards,
    ctx: &MusaContext,
    name: &str,
    shape: &[usize],
    transpose: bool,
) -> Result<Tensor> {
    let raw = shards.take(name)?;
    if raw.dtype() != DType::BF16 || raw.shape().dims() != shape {
        return Err(error(format!("{name}: expected native BF16 {shape:?}")));
    }
    let prepared = if transpose {
        super::model::transpose_hf_bf16(&raw.reshape(vec![shape[0], shape[1..].iter().product()])?)?
    } else {
        raw
    };
    transfers::to_device(&prepared, ctx.device_id())
}
impl EagerRunner {
    pub fn load(path: impl AsRef<Path>, device_id: usize, capacity: usize) -> Result<Self> {
        Self::load_impl(path.as_ref(), device_id, capacity, None, false)
    }

    pub(super) fn load_with_tuning(
        path: impl AsRef<Path>,
        device_id: usize,
        capacity: usize,
        tuning: Option<(apxinf_musa::tuning::TuningMode, apxinf_musa::tuning::TuningPaths)>,
    ) -> Result<Self> {
        Self::load_impl(path.as_ref(), device_id, capacity, tuning, true)
    }

    fn load_impl(
        path: &Path,
        device_id: usize,
        capacity: usize,
        tuning: Option<(apxinf_musa::tuning::TuningMode, apxinf_musa::tuning::TuningPaths)>,
        serving: bool,
    ) -> Result<Self> {
        use apxinf_musa::tuning::{TuningDb, TuningMode};

        validate_capacity(capacity, i32::MAX as usize)?;
        let prefill_chunk = configured_prefill_chunk()?;
        if serving && std::env::var("APXINF_QWEN38_FFN_DOWN_NT").as_deref() == Ok("1") {
            return Err(error(
                "MUSA Qwen3.8 serving requires the qualified KN FFN down projection",
            ));
        }
        let mate_qk_norm=std::env::var("APXINF_QWEN38_MATE_QK_NORM").ok().as_deref()==Some("1");

        let root = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new("."))
        };
        let config = Qwen38Config::from_json_file(&root.join("config.json"))?;
        validate_capacity(capacity, config.text.max_seq_len)?;
        let ctx = Arc::new(MusaContext::new(device_id)?);
        let mut shards = Shards::open(path)?;
        let vision_contract = if serving && shards.locations.keys().any(|key| key.starts_with("model.visual.")) {
            let contract = VisionContract::from_dir(root, "musa_qwen38", 1, DType::BF16)?;
            if (contract.patch_size, contract.temporal_patch_size, contract.spatial_merge_size, contract.image_token_id)
                != (VISION_PATCH_SIZE, VISION_TEMPORAL_PATCH_SIZE, VISION_MERGE, IMAGE_TOKEN_ID)
            {
                return Err(error("unsupported MUSA Qwen3.8 image processor geometry or token ID"));
            }
            Some(contract)
        } else {
            None
        };
        if serving {
            let (mode, database, paths) = if let Some((mode, paths)) = tuning {
                let database = paths.tactics.is_file().then(|| paths.load_database()).transpose()?;
                (mode, database, Some(paths))
            } else {
                let database = apxinf_musa::qwen38_bundle::discover()
                    .map_err(error)?
                    .map(|bundle| TuningDb::from_json_file(bundle.tactics()))
                    .transpose()?;
                (TuningMode::Inference, database, None)
            };
            apxinf_musa::qwen38_bundle::configure_serving_tuning(
                &ctx, mode, database.as_slice(), paths,
            )?;
        } else if let Some(bundle)=apxinf_musa::qwen38_bundle::discover().map_err(error)? {
            let database=TuningDb::from_json_file(bundle.tactics())?;
            let store=database.build_store(ctx.caps(),ctx.library_versions());
            if database.record_count() != 0 && store.record_count() == database.record_count() {
                apxinf_musa::kernels::gemm::configure_tuning(&ctx, TuningMode::Inference, &[database], None)?;
            }
        }

        let embedding = upload_root(&mut shards, &ctx, EMBED, &[VOCAB, HIDDEN], false)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let mixer = if is_full_attention(layer) {
                Mixer::Attention {
                    block: AttentionBlock::from_hf_layer(
                        &ctx,
                        layer,
                        shards.layer(layer, ATTENTION)?,
                    )?,
                    cache: KvState::new(&ctx, capacity)?,
                }
            } else {
                let workspace = crate::musa_qwen38::model::fixed::LayerWorkspace::new(&ctx)?;
                let block=Qwen38GdnBf16Block::new(Qwen38GdnBf16Weights::from_hf_layer(
                    &ctx,layer,shards.layer(layer,GDN)?)?);
                let block = if mate_qk_norm || workspace.requires_raw_qk() {
                    block.with_mate_qk_norm()
                } else {
                    block
                };
                let block=if std::env::var("APXINF_QWEN38_MATE_PREFILL_BETA").ok().as_deref()==Some("1") {block.with_mate_prefill_beta()}else{block};
                Mixer::Gdn {
                    block,
                    state: Qwen38GdnBf16State::zeroed(&ctx)?,
                    workspace,
                }
            };
            let mlp = Qwen38MlpBf16::from_hf_layer(&ctx, layer, shards.layer(layer, MLP)?)?;
            layers.push(Layer { mixer, mlp });
        }
        let final_norm = upload_root(&mut shards, &ctx, NORM, &[HIDDEN], false)?;
        let lm_head = upload_root(&mut shards, &ctx, HEAD, &[VOCAB, HIDDEN], true)?;
        let vision = vision_contract.map(|contract| {
            VisionWeights::from_checkpoint(|name, shape, transpose| {
                upload_root(&mut shards, &ctx, name, shape, transpose)
            }).map(|weights| (contract, weights))
        }).transpose()?;
        ctx.synchronize()?;
        Ok(Self {
            greedy_token: None,
            ctx,
            embedding,
            final_norm,
            lm_head,
            vision,
            layers,
            request: RequestState::new(capacity)?,
            rope_delta: 0,
            capacity,
            prefill_chunk,
            poisoned: false,
            prefill_gdn: None,
            prefill_attention: None,
        })
    }
    pub fn position(&self) -> usize {
        self.request.position()
    }
    pub(super) fn context(&self) -> &Arc<MusaContext> {
        &self.ctx
    }
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    /// Replace the existing GEMM tuning session only between healthy requests.
    pub fn configure_tuning(
        &mut self,
        mode: apxinf_musa::tuning::TuningMode,
        databases: &[apxinf_musa::tuning::TuningDb],
        paths: Option<apxinf_musa::tuning::TuningPaths>,
    ) -> Result<()> {
        validate_tuning(self.position(), self.poisoned)?;
        self.poisoned = true;
        apxinf_musa::kernels::gemm::configure_tuning(&self.ctx, mode, databases, paths)?;
        self.poisoned = false;
        Ok(())
    }
    /// Native GPU argmax and four-byte token readback after batched prefill.
    pub fn prefill_greedy(&mut self,tokens:&[u32],start_pos:usize)->Result<u32> {
        validate_forward(tokens,start_pos,self.position(),self.capacity,self.poisoned)?;
        self.prepare_greedy_token()?;
        let logits=self.prefill(tokens,start_pos)?;
        self.select_greedy(&logits)
    }
    /// Consume one token eagerly and return its greedy successor without
    /// copying the vocabulary logits to CPU. Errors after execution poison
    /// the request.
    pub fn forward_greedy(&mut self,token:u32,start_pos:usize)->Result<u32> {
        validate_forward(&[token],start_pos,self.position(),self.capacity,self.poisoned)?;
        self.prepare_greedy_token()?;
        self.forward_sampled(token, start_pos, Self::select_greedy)
    }

    pub(super) fn forward_sampled<T>(
        &mut self,
        token: u32,
        start_pos: usize,
        sample: impl FnOnce(&mut Self, &Tensor) -> Result<T>,
    ) -> Result<T> {
        validate_forward(&[token],start_pos,self.position(),self.capacity,self.poisoned)?;
        self.prepare_decode_attention()?;
        let mut logits = self.ctx.allocate_output(Shape::new(vec![1, VOCAB]), DType::BF16)?;
        self.poisoned = true;
        self.decode_logits_into(token, start_pos, &mut logits)?;
        let next = sample(self, &logits)?;
        self.request.complete()?;
        self.poisoned = false;
        Ok(next)
    }
    fn prepare_greedy_token(&mut self)->Result<()> {
        if self.greedy_token.is_none() {
            self.greedy_token=Some(self.ctx.allocate_output(Shape::new(vec![1]),DType::I32)?);
        }
        Ok(())
    }
    fn select_greedy(&mut self,logits:&Tensor)->Result<u32> {
        let selected=self.greedy_token.as_mut().expect("prepared greedy token buffer");
        let result=(|| {
            qwen38::argmax_bf16(&self.ctx,logits,selected)?;
            self.ctx.synchronize()?;
            let mut bytes = [0; std::mem::size_of::<i32>()];
            MusaBuffer::from_tensor(selected).map_err(error)?.copy_to_host(&mut bytes).map_err(error)?;
            let token = i32::from_ne_bytes(bytes);
            if token<0 || token as usize>=VOCAB {return Err(error("non-finite eager greedy logits"));}
            Ok(token as u32)
        })();
        if result.is_err(){self.poisoned=true;}
        result
    }
    pub(super) fn prepare_prefill(&mut self) -> Result<()> {
        if self.prefill_gdn.is_none() {
            let path=apxinf_musa::qwen38_bundle::library(apxinf_musa::qwen38_bundle::Kernel::GdnPrefill).map_err(error)?
                .ok_or_else(||error("install a Qwen3.8 kernel bundle beside the executable or set APXINF_QWEN38_PREFILL_LIB"))?;
            let path=path.to_str().ok_or_else(||error("prefill provider path is not UTF-8"))?;
            self.prefill_gdn=Some(apxinf_musa::native_gdn_prefill::NativeGdnPrefill::load(path).map_err(error)?);
        }
        if self.prefill_attention.is_none() {
            let path=apxinf_musa::qwen38_bundle::library(apxinf_musa::qwen38_bundle::Kernel::Attention).map_err(error)?
                .ok_or_else(||error("install a Qwen3.8 kernel bundle beside the executable or set APXINF_QWEN38_ATTENTION_LIB"))?;
            let path=path.to_str().ok_or_else(||error("attention provider path is not UTF-8"))?;
            self.prefill_attention=Some(apxinf_musa::native_attention::NativeAttention::load(path).map_err(error)?);
        }
        Ok(())
    }
    pub fn prefill(&mut self, tokens: &[u32], start_pos: usize) -> Result<Tensor> {
        validate_forward(tokens,start_pos,self.position(),self.capacity,self.poisoned)?;
        self.prepare_prefill()?;
        self.poisoned=true;
        let result=self.prefill_inner(tokens, start_pos, None);
        if result.is_ok() {self.poisoned=false;}
        result
    }
    pub(super) fn vision_contract(&self) -> Option<&VisionContract> {
        self.vision.as_ref().map(|(contract, _)| contract)
    }

    pub(super) fn prefill_with_image(&mut self, tokens: &[u32], image: ImageInput<'_>) -> Result<Tensor> {
        validate_forward(tokens, 0, self.position(), self.capacity, self.poisoned)?;
        let (_, weights) = self.vision.as_ref().ok_or_else(|| error("MUSA Qwen3.8 checkpoint has no vision tower"))?;
        let pixels = image.pixel_values;
        let [patches, PATCH_WIDTH] = *pixels.shape().dims() else {
            return Err(error(format!("MUSA Qwen3.8 pixel values must be [patches, {PATCH_WIDTH}]")));
        };
        if pixels.dtype() != DType::BF16 {
            return Err(error("MUSA Qwen3.8 pixel values must be BF16"));
        }
        let (height, width) = single_image_grid(image.grid_thw, patches)?;
        let positions = rope_positions(tokens, image.grid_thw)?;
        let offset = tokens.iter().position(|&token| token == IMAGE_TOKEN_ID)
            .ok_or_else(|| error("MUSA Qwen3.8 image prompt has no image placeholders"))?;
        let next_position = positions.iter().flatten().copied().max().unwrap_or(0) as isize + 1;
        let position_values: Vec<i32> = positions.into_iter().flatten().map(|value| value as i32).collect();
        let positions = Tensor::from_i32(vec![tokens.len(), 3], &position_values)?;
        let positions = transfers::to_device(&positions, self.ctx.device_id())?;
        self.poisoned = true;
        let embeddings = vision::forward(&self.ctx, weights, pixels, height, width)?;
        let result = self.prefill_inner(tokens, 0, Some(&ImagePrefill { offset, embeddings, positions }));
        if result.is_ok() {
            self.rope_delta = next_position - tokens.len() as isize;
            self.poisoned = false;
        }
        result
    }

    fn shifted_positions(&self, start: usize, rows: usize) -> Result<Option<Tensor>> {
        if self.rope_delta == 0 {
            return Ok(None);
        }
        let start = start.checked_add_signed(self.rope_delta)
            .ok_or_else(|| error("MUSA Qwen3.8 shifted mRoPE position is out of range"))?;
        let mut positions = self.ctx.allocate_output(Shape::new(vec![rows, 3]), DType::I32)?;
        qwen38::text_positions(&self.ctx, &mut positions, start)?;
        Ok(Some(positions))
    }

    fn prefill_inner(&mut self, tokens: &[u32], start_pos: usize, image: Option<&ImagePrefill>) -> Result<Tensor> {
        self.request.begin_span(start_pos, tokens.len())?;
        let gdn = self.prefill_gdn.as_ref().unwrap();
        let attention = self.prefill_attention.as_ref().unwrap();
        let mut last_hidden = None;
        let mut chunks = tokens.chunks(self.prefill_chunk).enumerate().peekable();
        let final_layer = self.layers.len() - 1;
        while let Some((chunk_index, chunk)) = chunks.next() {
            let final_chunk = chunks.peek().is_none();
            let mut hidden = apxinf_musa::kernels::embedding::lookup_unscaled_bf16(&self.ctx, &self.embedding, chunk)?;
            let start = chunk_index * self.prefill_chunk;
            let positions = if let Some(image) = image {
                image.insert(&self.ctx, &hidden, start, chunk.len())?;
                let row_bytes = 3 * DType::I32.size_in_bytes();
                let positions = MusaBuffer::from_tensor(&image.positions).map_err(error)?
                    .view(start * row_bytes, chunk.len() * row_bytes).map_err(error)?
                    .as_tensor(Shape::new(vec![chunk.len(), 3]), DType::I32).map_err(error)?;
                Some(positions)
            } else {
                self.shifted_positions(start_pos + start, chunk.len())?
            };
            for (index, layer) in self.layers.iter_mut().enumerate() {
                hidden = match &mut layer.mixer {
                    Mixer::Gdn { block, state, .. } => block.forward_prefill(&self.ctx, &hidden, state, gdn)?,
                    Mixer::Attention { block, cache } => block.forward_positioned(
                        &self.ctx, &hidden, cache, Some(attention),
                        final_chunk && index == final_layer, positions.as_ref(),
                    )?,
                };
                hidden = layer.mlp.forward(&self.ctx, &hidden)?;
            }
            last_hidden = Some(hidden);
        }
        let hidden=last_hidden.ok_or_else(||error("empty prefill"))?;
        let n=hidden.shape().dims()[0];
        let last=MusaBuffer::from_tensor(&hidden).map_err(error)?.view((n-1)*HIDDEN*2,HIDDEN*2).map_err(error)?
            .as_tensor(Shape::new(vec![1,HIDDEN]),DType::BF16).map_err(error)?;
        let mut normalized=self.ctx.allocate_output(Shape::new(vec![1,HIDDEN]),DType::BF16)?;
        qwen38::offset_rms_bf16(&self.ctx, &last, &self.final_norm, &mut normalized, RMS_EPS)?;
        let mut logits=self.ctx.allocate_output(Shape::new(vec![1,VOCAB]),DType::BF16)?;
        ops::gemm(&self.ctx,ops::GemmArgs::new(&normalized,&self.lm_head,&mut logits))?;
        self.ctx.synchronize()?;
        self.request.complete()?;
        Ok(logits)
    }
    /// Traverse tokens sequentially and return all logits, `[tokens.len(), 248320]`.
    /// All caller errors are checked before allocation, cache or ledger mutation.
    pub fn forward(&mut self, tokens: &[u32], start_pos: usize) -> Result<Tensor> {
        validate_forward(
            tokens,
            start_pos,
            self.position(),
            self.capacity,
            self.poisoned,
        )?;
        self.poisoned = true;
        let result = self.forward_inner(tokens, start_pos);
        if result.is_ok() {
            self.poisoned = false;
        }
        result
    }
    fn prepare_decode_attention(&mut self) -> Result<()> {
        // The selected attention provider serves both batched prefill and
        // single-token decode; loading it also supports decode-only requests.
        if self.prefill_attention.is_none() {
            if let Some(path)=apxinf_musa::qwen38_bundle::library(apxinf_musa::qwen38_bundle::Kernel::Attention).map_err(error)? {
                let path=path.to_str().ok_or_else(||error("attention provider path is not UTF-8"))?;
                self.prefill_attention=Some(apxinf_musa::native_attention::NativeAttention::load(path).map_err(error)?);
            }
        }
        Ok(())
    }

    fn forward_inner(&mut self, tokens: &[u32], start: usize) -> Result<Tensor> {
        self.prepare_decode_attention()?;
        let output = self
            .ctx
            .allocate_output(Shape::new(vec![tokens.len(), VOCAB]), DType::BF16)?;
        let destination = MusaBuffer::from_tensor(&output).map_err(error)?;
        for (index, &token) in tokens.iter().enumerate() {
            let mut row = destination
                .view(index * VOCAB * 2, VOCAB * 2)
                .map_err(error)?
                .as_tensor(Shape::new(vec![1, VOCAB]), DType::BF16)
                .map_err(error)?;
            self.decode_logits_into(token, start + index, &mut row)?;
            // Async faults must not turn a partially advanced request into a reusable session.
            self.ctx.synchronize()?;
            self.request.complete()?;
        }
        Ok(output)
    }

    fn decode_logits_into(&mut self, token: u32, start: usize, logits: &mut Tensor) -> Result<()> {
        self.request.begin(start)?;
        let positions = self.shifted_positions(start, 1)?;
        let mut hidden = MusaBuffer::from_tensor(&self.embedding)
            .map_err(error)?
            .view(token as usize * HIDDEN * 2, HIDDEN * 2)
            .map_err(error)?
            .as_tensor(Shape::new(vec![1, HIDDEN]), DType::BF16)
            .map_err(error)?;
        for layer in &mut self.layers {
            hidden = match &mut layer.mixer {
                Mixer::Gdn { block, state, workspace } => {
                    workspace.forward_decode(&self.ctx, &hidden, state, block, &layer.mlp)?
                }
                Mixer::Attention { block, cache } => {
                    let mixed = block.forward_positioned(
                        &self.ctx, &hidden, cache, self.prefill_attention.as_ref(), false, positions.as_ref(),
                    )?;
                    layer.mlp.forward(&self.ctx, &mixed)?
                }
            };
        }
        let mut normalized = self.ctx.allocate_output(Shape::new(vec![1, HIDDEN]), DType::BF16)?;
        qwen38::offset_rms_bf16(&self.ctx, &hidden, &self.final_norm, &mut normalized, RMS_EPS)?;
        ops::gemm(&self.ctx, ops::GemmArgs::new(&normalized, &self.lm_head, logits))
    }
    /// Clear all GDN state and invalidate KV prefixes. Failed reset stays poisoned.
    pub fn reset(&mut self) -> Result<()> {
        self.poisoned = true;
        self.ctx.synchronize()?;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Gdn { state, .. } => {
                    for tensor in [&state.recurrent, &state.conv_window] {
                        let buffer = MusaBuffer::from_tensor(tensor).map_err(error)?;
                        buffer
                            .memset_async(0, buffer.len(), self.ctx.stream())
                            .map_err(error)?;
                    }
                }
                Mixer::Attention { cache, .. } => cache.reset(),
            }
        }
        self.ctx.synchronize()?;
        self.request.reset();
        self.rope_delta = 0;
        self.poisoned = false;
        Ok(())
    }
}

fn parse_prefill_chunk(raw:Option<&str>)->Result<usize> {
    let value=match raw {None=>10000,Some(raw)=>raw.parse::<usize>().map_err(|_|error("APXINF_QWEN38_PREFILL_CHUNK must be a positive integer"))?};
    if value==0{return Err(error("APXINF_QWEN38_PREFILL_CHUNK must be a positive integer"));}
    Ok(value)
}
fn configured_prefill_chunk()->Result<usize> {
    match std::env::var("APXINF_QWEN38_PREFILL_CHUNK") {
        Ok(value)=>parse_prefill_chunk(Some(&value)),
        Err(std::env::VarError::NotPresent)=>parse_prefill_chunk(None),
        Err(_)=>Err(error("APXINF_QWEN38_PREFILL_CHUNK must be UTF-8")),
    }
}

impl Drop for EagerRunner {
    fn drop(&mut self) {
        let _=self.ctx.synchronize();
    }
}
