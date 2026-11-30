//! Checkpoint geometry, weight layout and input positions shared by CUDA and MUSA.

use apxinf_core::{Error, Result, Tensor};

pub(crate) const IMAGE_TOKEN_ID: u32 = 248056;
pub(crate) const VISION_DEPTH: usize = 27;
pub(crate) const VISION_HIDDEN: usize = 1152;
pub(crate) const VISION_INTERMEDIATE: usize = 4304;
pub(crate) const VISION_HEADS: usize = 16;
pub(crate) const VISION_HEAD_DIM: usize = VISION_HIDDEN / VISION_HEADS;
pub(crate) const VISION_PATCH_SIZE: usize = 16;
pub(crate) const VISION_TEMPORAL_PATCH_SIZE: usize = 2;
pub(crate) const VISION_CHANNELS: usize = 3;
pub(crate) const VISION_MERGE: usize = 2;
pub(crate) const VISION_POSITION_SIDE: usize = 48;
pub(crate) const VISION_POSITIONS: usize = VISION_POSITION_SIDE * VISION_POSITION_SIDE;
pub(crate) const VISION_OUT_HIDDEN: usize = 5120;
pub(crate) const PATCH_WIDTH: usize =
    VISION_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE;

pub(crate) struct VisionBlockWeights {
    pub(crate) norm1_w: Tensor,
    pub(crate) norm1_b: Tensor,
    pub(crate) qkv_w: Tensor,
    pub(crate) qkv_b: Tensor,
    pub(crate) proj_w: Tensor,
    pub(crate) proj_b: Tensor,
    pub(crate) norm2_w: Tensor,
    pub(crate) norm2_b: Tensor,
    pub(crate) fc1_w: Tensor,
    pub(crate) fc1_b: Tensor,
    pub(crate) fc2_w: Tensor,
    pub(crate) fc2_b: Tensor,
}

pub(crate) struct VisionWeights {
    pub(crate) patch_w: Tensor,
    pub(crate) patch_b: Tensor,
    pub(crate) pos_embed: Tensor,
    pub(crate) blocks: Vec<VisionBlockWeights>,
    pub(crate) merger_norm_w: Tensor,
    pub(crate) merger_norm_b: Tensor,
    pub(crate) merger_fc1_w: Tensor,
    pub(crate) merger_fc1_b: Tensor,
    pub(crate) merger_fc2_w: Tensor,
    pub(crate) merger_fc2_b: Tensor,
}

impl VisionWeights {
    pub(crate) fn from_checkpoint(
        mut load: impl FnMut(&str, &[usize], bool) -> Result<Tensor>,
    ) -> Result<Self> {
        let hidden = VISION_HIDDEN;
        let intermediate = VISION_INTERMEDIATE;
        let merged = hidden * VISION_MERGE * VISION_MERGE;
        let output = VISION_OUT_HIDDEN;
        let patch_w = load(
            "model.visual.patch_embed.proj.weight",
            &[
                hidden,
                VISION_CHANNELS,
                VISION_TEMPORAL_PATCH_SIZE,
                VISION_PATCH_SIZE,
                VISION_PATCH_SIZE,
            ],
            true,
        )?;
        let patch_b = load("model.visual.patch_embed.proj.bias", &[hidden], false)?;
        let pos_embed = load("model.visual.pos_embed.weight", &[VISION_POSITIONS, hidden], false)?;
        let mut blocks = Vec::with_capacity(VISION_DEPTH);
        for index in 0..VISION_DEPTH {
            let mut weight = |suffix, shape: &[usize], transpose| {
                load(&format!("model.visual.blocks.{index}.{suffix}"), shape, transpose)
            };
            blocks.push(VisionBlockWeights {
                norm1_w: weight("norm1.weight", &[hidden], false)?,
                norm1_b: weight("norm1.bias", &[hidden], false)?,
                qkv_w: weight("attn.qkv.weight", &[3 * hidden, hidden], true)?,
                qkv_b: weight("attn.qkv.bias", &[3 * hidden], false)?,
                proj_w: weight("attn.proj.weight", &[hidden, hidden], true)?,
                proj_b: weight("attn.proj.bias", &[hidden], false)?,
                norm2_w: weight("norm2.weight", &[hidden], false)?,
                norm2_b: weight("norm2.bias", &[hidden], false)?,
                fc1_w: weight("mlp.linear_fc1.weight", &[intermediate, hidden], true)?,
                fc1_b: weight("mlp.linear_fc1.bias", &[intermediate], false)?,
                fc2_w: weight("mlp.linear_fc2.weight", &[hidden, intermediate], true)?,
                fc2_b: weight("mlp.linear_fc2.bias", &[hidden], false)?,
            });
        }
        Ok(Self {
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w: load("model.visual.merger.norm.weight", &[hidden], false)?,
            merger_norm_b: load("model.visual.merger.norm.bias", &[hidden], false)?,
            merger_fc1_w: load("model.visual.merger.linear_fc1.weight", &[merged, merged], true)?,
            merger_fc1_b: load("model.visual.merger.linear_fc1.bias", &[merged], false)?,
            merger_fc2_w: load("model.visual.merger.linear_fc2.weight", &[output, merged], true)?,
            merger_fc2_b: load("model.visual.merger.linear_fc2.bias", &[output], false)?,
        })
    }
}

pub(crate) fn single_image_grid(grid: &[[u32; 3]], patches: usize) -> Result<(usize, usize)> {
    match grid {
        [[1, height, width]] => {
            let (height, width) = (*height as usize, *width as usize);
            if height == 0 || width == 0 || height % VISION_MERGE != 0 || width % VISION_MERGE != 0 {
                return Err(Error::Other(format!(
                    "qwen38 image grid [1, {height}, {width}] is invalid for merge {VISION_MERGE}"
                )));
            }
            if height.checked_mul(width) != Some(patches) {
                return Err(Error::Other(format!(
                    "qwen38 image grid {height}×{width} disagrees with patch count but pixel_values has {patches} rows"
                )));
            }
            Ok((height, width))
        }
        [[frames, _, _]] => Err(Error::Other(format!(
            "qwen38 image input requires grid t = 1, got {frames}"
        ))),
        _ => Err(Error::Other(format!(
            "qwen38 image input takes one image per request, got {} grids",
            grid.len()
        ))),
    }
}

/// Qwen3.5 three-axis language positions for a multimodal image prompt.
pub(crate) fn rope_positions(token_ids: &[u32], grid: &[[u32; 3]]) -> Result<Vec<[u32; 3]>> {
    let mut positions = Vec::with_capacity(token_ids.len());
    let mut current = 0u32;
    let mut grids = grid.iter();
    let mut index = 0;
    while index < token_ids.len() {
        if token_ids[index] != IMAGE_TOKEN_ID {
            positions.push([current; 3]);
            current += 1;
            index += 1;
            continue;
        }
        let &[frames, height, width] = grids.next().ok_or_else(|| {
            Error::Other("qwen38 image prompt has more image groups than grids".into())
        })?;
        let merge = VISION_MERGE as u32;
        if frames != 1 || height == 0 || width == 0 || height % merge != 0 || width % merge != 0 {
            return Err(Error::Other("qwen38 image grid is not one merge-aligned frame".into()));
        }
        let (rows, columns) = (height / merge, width / merge);
        let count = (rows as usize).checked_mul(columns as usize)
            .ok_or_else(|| Error::Other("qwen38 image grid is too large".into()))?;
        if count > token_ids.len() - index
            || token_ids[index..index + count].iter().any(|&id| id != IMAGE_TOKEN_ID)
        {
            return Err(Error::Other(format!(
                "qwen38 image placeholder group at token {index} does not contain {count} tokens"
            )));
        }
        for row in 0..rows {
            for column in 0..columns {
                positions.push([current, current + row, current + column]);
            }
        }
        current += rows.max(columns);
        index += count;
    }
    if grids.next().is_some() {
        return Err(Error::Other("qwen38 image prompt has fewer image groups than grids".into()));
    }
    Ok(positions)
}
