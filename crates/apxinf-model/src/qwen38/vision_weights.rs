//! CUDA upload and layout preparation for the shared Qwen3.8 vision weights.

use std::collections::HashMap;

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_cuda_new::{transfers, CudaContext};

pub(crate) use crate::qwen38_vision::VisionWeights;

fn transpose_2d(tensor: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
    fn transpose<T: Copy + Default>(source: &[T], rows: usize, cols: usize) -> Vec<T> {
        let mut destination = vec![T::default(); rows * cols];
        for row in 0..rows {
            for column in 0..cols {
                destination[column * rows + row] = source[row * cols + column];
            }
        }
        destination
    }
    match tensor.dtype() {
        DType::BF16 => Tensor::from_bf16(
            vec![cols, rows],
            &transpose(tensor.as_bf16()?, rows, cols),
        ),
        DType::F32 => Tensor::from_f32(vec![cols, rows], &transpose(tensor.as_f32()?, rows, cols)),
        dtype => Err(Error::Other(format!("qwen38 vision transpose does not support {dtype}"))),
    }
}

impl VisionWeights {
    pub(crate) fn load(tensors: &HashMap<String, Tensor>, ctx: &CudaContext) -> Result<Self> {
        Self::from_checkpoint(|name, shape, transpose| {
            let tensor = tensors.get(name)
                .ok_or_else(|| Error::Other(format!("qwen38 vision weights: missing {name}")))?;
            if tensor.shape().dims() != shape || (shape.len() == 5 && tensor.dtype() != DType::BF16) {
                return Err(Error::Other(format!("qwen38 vision weights: invalid layout for {name}")));
            }
            let prepared = if transpose {
                transpose_2d(tensor, shape[0], shape[1..].iter().product())?
            } else {
                tensor.clone()
            };
            transfers::to_cuda(&prepared, ctx.device_id())
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::qwen38_vision::*;

    #[test]
    fn fixed_vision_geometry_matches_the_27b_checkpoint() {
        assert_eq!(VISION_HEAD_DIM, 72);
        assert_eq!(VISION_HIDDEN * VISION_MERGE * VISION_MERGE, 4608);
        assert_eq!(VISION_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * 16 * 16, 1536);
    }
}
