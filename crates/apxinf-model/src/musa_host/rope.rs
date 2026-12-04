//! Fixed Wan RoPE tables. Prepare once per input profile before execution.
use super::HEAD_DIM;
use apxinf_core::{Error, Result, Tensor};
use apxinf_musa::{transfers, MusaContext};

fn append_axis(values: &mut Vec<f32>, position: usize, dim: usize) {
    for i in (0..dim).step_by(2) {
        let angle = position as f64 * 10_000_f64.powf(-(i as f64) / dim as f64);
        let (sin, cos) = angle.sin_cos();
        values.extend([cos as f32, sin as f32]);
    }
}

fn upload(ctx: &MusaContext, values: Vec<f32>) -> Result<Tensor> {
    if values.is_empty() {
        return Err(Error::Other("empty HOST RoPE table".into()));
    }
    let table = Tensor::from_f32(vec![values.len() / HEAD_DIM, HEAD_DIM], &values)?;
    transfers::to_device(&table, ctx.device_id())
}

/// Ordered positions of the progress, task or agent video tokens as (frame,y,x).
pub fn video_rotations(ctx: &MusaContext, positions: &[[usize; 3]]) -> Result<Tensor> {
    let mut values = Vec::new();
    for &[frame, y, x] in positions {
        append_axis(&mut values, frame, 44);
        append_axis(&mut values, y, 42);
        append_axis(&mut values, x, 42);
    }
    upload(ctx, values)
}

/// Wan action DiT uses the full rotary width for its one-dimensional positions.
pub fn action_rotations(ctx: &MusaContext, rows: usize) -> Result<Tensor> {
    let mut values = Vec::new();
    for row in 0..rows {
        append_axis(&mut values, row, HEAD_DIM);
    }
    upload(ctx, values)
}
