//! Fixed-buffer, one-token Qwen3.8 GDN + MLP experiment.
//!
//! This deliberately mirrors the eager path. It owns every transient tensor and
//! writes into those tensors on each call; it does not change kernels or claim
//! graph-capture support.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_musa::{kernels::qwen38, native_gdn::NativeGdnLauncher, ops, transfers, MusaBuffer, MusaContext};
use super::mlp::Qwen38MlpBf16;
use super::{Qwen38GdnBf16Block, Qwen38GdnBf16State};

const HIDDEN: usize = 5120;
const QKV: usize = 10240;
const Z: usize = 6144;
const AB: usize = 48;
const V_HEADS: usize = 48;
const HEAD_DIM: usize = 128;
const INTERMEDIATE: usize = 17408;
const EPSILON: f32 = 1e-6;

fn buffer_tensor(ctx: &MusaContext, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    ctx.allocate_output(Shape::new(shape), dtype)
}

fn gemm_into(ctx: &MusaContext, a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    ops::gemm(ctx, ops::GemmArgs::new(a, b, out))
}

fn view(tensor: &Tensor, offset: usize, len: usize, shape: Vec<usize>) -> Result<Tensor> {
    MusaBuffer::from_tensor(tensor)
        .map_err(Error::Other)?
        .view(offset * 2, len * 2)
        .map_err(Error::Other)?
        .as_tensor(Shape::new(shape), DType::BF16)
        .map_err(Error::Other)
}

/// All one-token GDN and MLP intermediates, allocated once at construction.
pub struct LayerWorkspace {
    normalized: Tensor,
    qkv: Tensor,
    qkvz: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    packed_ab: Tensor,
    conv: Tensor,
    decay: Tensor,
    beta: Tensor,
    readout: Tensor,
    gated: Tensor,
    gdn_output: Tensor,
    mlp_normalized: Tensor,
    packed_gate_up:Tensor,
    gate: Tensor,
    up: Tensor,
    activation: Tensor,
    output: Tensor,
    native_gdn_enabled: bool,
    native_gdn: Option<NativeGdnLauncher>,
    native_a_log: Option<Tensor>,
    native_dt_bias: Option<Tensor>,
}

impl LayerWorkspace {
    pub fn new(ctx: &MusaContext) -> Result<Self> {
        let native_gdn=NativeGdnLauncher::from_env(ctx.device_id()).map_err(Error::Other)?;
        let native_gdn_enabled=native_gdn.is_some();
        Ok(Self {
            normalized: buffer_tensor(ctx, vec![1, HIDDEN], DType::BF16)?,
            qkv: buffer_tensor(ctx, vec![QKV], DType::BF16)?,
            qkvz: buffer_tensor(ctx, vec![1,QKV+Z], DType::BF16)?,
            z: buffer_tensor(ctx, vec![1, Z], DType::BF16)?,
            a: buffer_tensor(ctx, vec![AB], DType::BF16)?,
            b: buffer_tensor(ctx, vec![AB], DType::BF16)?,
            packed_ab: buffer_tensor(ctx, vec![1, 2*AB], DType::BF16)?,
            conv: buffer_tensor(ctx, vec![QKV], DType::BF16)?,
            decay: buffer_tensor(ctx, vec![V_HEADS], DType::F32)?,
            beta: buffer_tensor(ctx, vec![V_HEADS], DType::F32)?,
            readout: buffer_tensor(ctx, vec![V_HEADS, HEAD_DIM], DType::BF16)?,
            gated: buffer_tensor(ctx, vec![V_HEADS, HEAD_DIM], DType::BF16)?,
            gdn_output: buffer_tensor(ctx, vec![1, HIDDEN], DType::BF16)?,
            mlp_normalized: buffer_tensor(ctx, vec![1, HIDDEN], DType::BF16)?,
            packed_gate_up:buffer_tensor(ctx,vec![1,INTERMEDIATE*2],DType::BF16)?,
            gate: buffer_tensor(ctx, vec![1, INTERMEDIATE], DType::BF16)?,
            up: buffer_tensor(ctx, vec![1, INTERMEDIATE], DType::BF16)?,
            activation: buffer_tensor(ctx, vec![1, INTERMEDIATE], DType::BF16)?,
            output: buffer_tensor(ctx, vec![1, HIDDEN], DType::BF16)?,
            native_gdn,
            native_a_log: None,
            native_dt_bias: None,
            native_gdn_enabled,
        })
    }

    pub(crate) fn requires_raw_qk(&self) -> bool {
        self.native_gdn_enabled
            && self.native_gdn.as_ref().is_some_and(NativeGdnLauncher::requires_raw_qk)
    }

    fn validate_gdn_policy(&self,gdn:&Qwen38GdnBf16Block)->Result<bool> {
        let raw=self.requires_raw_qk();
        if raw && !gdn.uses_mate_qk_norm() {
            return Err(Error::Other("raw-Q/K native GDN requires the prepared MATE Q/K normalization policy".into()));
        }
        Ok(raw)
    }

    fn prepare_native_constants(
        &mut self,
        ctx: &MusaContext,
        gdn: &Qwen38GdnBf16Block,
    ) -> Result<()> {
        if self.native_a_log.is_some() {
            return Ok(());
        }
        let a_log = transfers::to_cpu(&gdn.weights.a_log)?;
        let dt_bias = transfers::to_cpu(&gdn.weights.dt_bias)?;
        let a_log_values: Vec<f32> = a_log.as_bf16()?.iter().map(|v| v.to_f32()).collect();
        let dt_bias_values: Vec<f32> = dt_bias.as_bf16()?.iter().map(|v| v.to_f32()).collect();
        self.native_a_log = Some(transfers::to_device(
            &Tensor::from_f32(vec![V_HEADS], &a_log_values)?,
            ctx.device_id(),
        )?);
        self.native_dt_bias = Some(transfers::to_device(
            &Tensor::from_f32(vec![V_HEADS], &dt_bias_values)?,
            ctx.device_id(),
        )?);
        Ok(())
    }

    pub fn forward_decode(
        &mut self,
        ctx: &MusaContext,
        hidden: &Tensor,
        state: &mut Qwen38GdnBf16State,
        gdn: &Qwen38GdnBf16Block,
        mlp: &Qwen38MlpBf16,
    ) -> Result<Tensor> {
        if hidden.shape().dims() != [1, HIDDEN] || hidden.dtype() != DType::BF16 {
            return Err(Error::Other("fixed Qwen3.8 workspace expects BF16 [1, 5120]".into()));
        }
        let raw_qk=self.validate_gdn_policy(gdn)?;
        qwen38::offset_rms_bf16(ctx, hidden, &gdn.weights.input_norm, &mut self.normalized, EPSILON)?;
        let normalized = &self.normalized;
        gdn.weights.input.project_into(ctx,normalized,&mut self.qkvz,&mut self.qkv.reshape(vec![1,QKV])?,&mut self.z)?;
        let (a,b)=match &gdn.weights.ab {
            super::GdnAbProjection::Split {a,b} => {
                gemm_into(ctx,normalized,a,&mut self.a.reshape(vec![1,AB])?)?;
                gemm_into(ctx,normalized,b,&mut self.b.reshape(vec![1,AB])?)?;
                (self.a.clone(),self.b.clone())
            },
            super::GdnAbProjection::Packed(weight) | super::GdnAbProjection::PackedNt(weight) => {
                if matches!(gdn.weights.ab,super::GdnAbProjection::PackedNt(_)) {apxinf_musa::kernels::gemm::gemm_bf16_nt_into(ctx,normalized,weight,&mut self.packed_ab)?;}else{gemm_into(ctx,normalized,weight,&mut self.packed_ab)?;}
                (view(&self.packed_ab,0,AB,vec![AB])?,view(&self.packed_ab,AB,AB,vec![AB])?)
            },
        };
        gdn.causal_conv_step(ctx, &mut state.conv_window, &self.qkv, &gdn.weights.conv, &mut self.conv)?;
        if !raw_qk {gdn.normalize_qk(ctx, &mut view(&self.conv,0,4096,vec![32,HEAD_DIM])?, EPSILON)?;}
        let q = view(&self.conv, 0, 2048, vec![16, HEAD_DIM])?;
        let k = view(&self.conv, 2048, 2048, vec![16, HEAD_DIM])?;
        let v = view(&self.conv, 4096, 6144, vec![V_HEADS, HEAD_DIM])?;
        if self.native_gdn_enabled {
            self.prepare_native_constants(ctx, gdn)?;
            let launcher = self.native_gdn.as_ref().ok_or_else(|| Error::Other("native GDN enabled without launcher".into()))?;
            launcher.launch(
                ctx,
                &q,
                &k,
                &v,
                self.native_a_log.as_ref().ok_or_else(|| Error::Other("native GDN missing A_log".into()))?,
                &a,
                self.native_dt_bias.as_ref().ok_or_else(|| Error::Other("native GDN missing dt_bias".into()))?,
                &b,
                &mut state.recurrent,
                &mut self.readout,
            ).map_err(Error::Other)?;
        } else {
            qwen38::gdn_decay_beta_step(ctx, &a, &b, &gdn.weights.a_log, &gdn.weights.dt_bias, &mut self.decay, &mut self.beta)?;
            qwen38::gdn_recurrent_step(ctx, &mut state.recurrent, &q, &k, &v, &self.decay, &self.beta, &mut self.readout)?;
        }
        gdn.gated_rms(ctx, &self.readout, &gdn.weights.gdn_norm, &self.z.reshape(vec![V_HEADS, HEAD_DIM])?, &mut self.gated, EPSILON)?;
        gemm_into(ctx, &self.gated.reshape(vec![1, Z])?, &gdn.weights.out, &mut self.gdn_output)?;
        qwen38::add_into(ctx, &mut self.gdn_output, hidden)?;
        qwen38::offset_rms_bf16(ctx, &self.gdn_output, &mlp.norm, &mut self.mlp_normalized, EPSILON)?;
        match &mlp.projection {
            super::mlp::GateUpProjection::Split{gate,up}=>{
                gemm_into(ctx,&self.mlp_normalized,gate,&mut self.gate)?;
                gemm_into(ctx,&self.mlp_normalized,up,&mut self.up)?;
                mlp.swiglu_separate(ctx,&self.gate,&self.up,&mut self.activation)?;
            },
            super::mlp::GateUpProjection::Packed(weight)=>{
                gemm_into(ctx,&self.mlp_normalized,weight,&mut self.packed_gate_up)?;
                mlp.swiglu(ctx,&self.packed_gate_up,&mut self.activation)?;
            },
        }
        mlp.down_into(ctx, &self.activation, &mut self.output)?;
        qwen38::add_into(ctx, &mut self.output, &self.gdn_output)?;
        Ok(self.output.clone())
    }
}

// Keep the device check close to the experiment API without changing model code.
#[allow(dead_code)]
fn _device(ctx: &MusaContext, tensor: &Tensor) -> bool {
    tensor.device() == Device::Musa(ctx.device_id())
}
