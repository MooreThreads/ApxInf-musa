//! Continuous flow-matching schedules used by the BF16 HOST checkpoint.
use apxinf_core::{Error, Result, Tensor};
use apxinf_musa::{kernels::elementwise, MusaContext};

#[derive(Clone, Copy, Debug)]
pub struct FlowStep {
    /// BF16 model input represented exactly as f32.
    pub timestep: f32,
    /// BF16 difference of the adjacent FP32 warped times.
    pub delta: f32,
    sigma: f32,
    last: bool,
}

fn round_bf16(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

impl FlowStep {
    /// Upstream returns the clean sample directly on the final denoising step.
    pub fn sample(&self, ctx: &MusaContext, x: &Tensor, x0: &Tensor) -> Result<Tensor> {
        if self.last {
            return Ok(x0.clone());
        }
        elementwise::flow_step_bf16(ctx, x, x0, Some(self.sigma), self.delta)
    }

    pub fn video(&self, ctx: &MusaContext, x: &Tensor, velocity: &Tensor) -> Result<Tensor> {
        elementwise::flow_step_bf16(ctx, x, velocity, None, self.delta)
    }
}

pub struct HostSchedules {
    pub progress: Vec<FlowStep>,
    /// Action and video share the released configuration's shift of five.
    pub joint: Vec<FlowStep>,
}

impl HostSchedules {
    pub fn new(steps: usize, progress_steps: usize) -> Result<Self> {
        if steps == 0 || progress_steps == 0 {
            return Err(Error::Other(
                "HOST requires at least one inference step".into(),
            ));
        }
        Ok(Self {
            progress: schedule(progress_steps, 3.0)?,
            joint: schedule(steps, 5.0)?,
        })
    }
}

fn schedule(count: usize, shift: f32) -> Result<Vec<FlowStep>> {
    // torch.linspace computes from the nearer endpoint to reduce roundoff.
    let stride = 1.0 / count as f32;
    let warp = |i: usize| {
        let s = if i < count.div_ceil(2) {
            (-(i as f32)).mul_add(stride, 1.0)
        } else {
            (count - i) as f32 * stride
        };
        shift * s / (1.0 + (shift - 1.0) * s)
    };
    let mut steps = Vec::new();
    steps
        .try_reserve_exact(count)
        .map_err(|e| Error::Other(format!("HOST flow schedule: {e}")))?;
    for i in 0..count {
        let t = warp(i);
        let timestep = round_bf16(t * 1000.0);
        steps.push(FlowStep {
            timestep,
            delta: round_bf16(warp(i + 1) - t),
            sigma: round_bf16(timestep / 1000.0).max(round_bf16(1e-5)),
            last: i + 1 == count,
        });
    }
    Ok(steps)
}
