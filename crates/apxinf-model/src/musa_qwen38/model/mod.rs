//! Native MUSA Qwen3.8 GDN decode and chunk-prefill composition.

pub mod mlp;
pub mod attention;
pub mod fixed;

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_musa::{kernels::qwen38, ops, MusaContext};
use half::bf16;

const HIDDEN: usize = 5120;
const QKV: usize = 10240;
const Z: usize = 6144;
const AB: usize = 48;
const V_HEADS: usize = 48;
const K_HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const CONV_WIDTH: usize = 4;
const EPSILON: f32 = 1e-6;

/// Cache-blocked, bit-preserving HF NK -> native KN host preparation.
pub(super) fn transpose_hf_bf16(tensor:&Tensor)->Result<Tensor> {
    let shape=tensor.shape().dims();
    if tensor.dtype()!=DType::BF16 || shape.len()!=2 {
        return Err(Error::Other("HF linear transpose requires a BF16 matrix".into()));
    }
    let (rows,cols)=(shape[0],shape[1]);
    let source=tensor.as_bf16()?;
    let mut result=vec![bf16::ZERO;source.len()];
    for row_tile in (0..rows).step_by(32) {
        for col_tile in (0..cols).step_by(32) {
            for row in row_tile..(row_tile+32).min(rows) {
                for col in col_tile..(col_tile+32).min(cols) {
                    result[col*rows+row]=source[row*cols+col];
                }
            }
        }
    }
    Tensor::from_bf16(vec![cols,rows],&result)
}

/// a/b projection storage: split KN, legacy packed KN, or one packed NK GEMM.
#[derive(Clone)]
pub enum GdnAbProjection {
    Split { a: Tensor, b: Tensor },
    Packed(Tensor),
    PackedNt(Tensor),
}

impl GdnAbProjection {
    fn project_packed(&self,ctx:&MusaContext,x:&Tensor,w:&Tensor,n:usize)->Result<Tensor> {
        if matches!(self,Self::PackedNt(_)) {
            let mut out=ctx.allocate_output(Shape::new(vec![n,2*AB]),DType::BF16)?;
            apxinf_musa::kernels::gemm::gemm_bf16_nt_into(ctx,x,w,&mut out)?;Ok(out)
        }else{gemm(ctx,x,w,vec![n,2*AB])}
    }
}

#[derive(Clone)]
pub enum GdnInputProjection {
    Split { qkv: Tensor, z: Tensor },
    PackedNt(Tensor),
}

impl GdnInputProjection {
    fn project(&self,ctx:&MusaContext,x:&Tensor)->Result<(Tensor,Tensor)> {
        let n=x.shape().dims()[0];
        if let Self::Split{qkv,z}=self {return Ok((gemm(ctx,x,qkv,vec![n,QKV])?,gemm(ctx,x,z,vec![n,Z])?));}
        let mut qkv=ctx.allocate_output(Shape::new(vec![n,QKV]),DType::BF16)?;
        let mut z=ctx.allocate_output(Shape::new(vec![n,Z]),DType::BF16)?;
        // Batched NT contractions have identical BF16 outputs for the qualified
        // real inputs. Contiguous NK row views avoid copying a large QKVZ output.
        // M=1 retains the packed contraction: splitting changes GEMV rounding.
        if n>1 {
            let Self::PackedNt(weight)=self else {unreachable!()};
            let wq=view(weight,0,QKV*HIDDEN,vec![QKV,HIDDEN])?;
            let wz=view(weight,QKV*HIDDEN,Z*HIDDEN,vec![Z,HIDDEN])?;
            apxinf_musa::kernels::gemm::gemm_bf16_nt_into(ctx,x,&wq,&mut qkv)?;
            apxinf_musa::kernels::gemm::gemm_bf16_nt_into(ctx,x,&wz,&mut z)?;
            return Ok((qkv,z));
        }
        let mut packed=ctx.allocate_output(Shape::new(vec![n,QKV+Z]),DType::BF16)?;
        self.project_into(ctx,x,&mut packed,&mut qkv,&mut z)?;Ok((qkv,z))
    }
    pub(crate) fn project_into(&self,ctx:&MusaContext,x:&Tensor,packed:&mut Tensor,qkv:&mut Tensor,z:&mut Tensor)->Result<()> {
        match self {
            Self::Split{qkv:wq,z:wz}=>{ops::gemm(ctx,ops::GemmArgs::new(x,wq,qkv))?;ops::gemm(ctx,ops::GemmArgs::new(x,wz,z))},
            Self::PackedNt(w)=>{apxinf_musa::kernels::gemm::gemm_bf16_nt_into(ctx,x,w,packed)?;qwen38::split_projection_bf16(ctx,packed,qkv,z)},
        }
    }
}

/// Device-resident mixer weights; projection enums own their physical layouts.
pub struct Qwen38GdnBf16Weights {
    /// Raw HF offset weight: the block applies (1 + input_norm).
    pub input_norm: Tensor,
    pub input: GdnInputProjection,
    pub ab: GdnAbProjection,
    pub conv: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub gdn_norm: Tensor,
    pub out: Tensor,
}

impl Qwen38GdnBf16Weights {
    /// Consume raw official HF tensors for one GDN mixer and upload them.
    /// Other layers and the MLP are not part of this mixer API.
    pub fn from_hf_layer(
        ctx: &MusaContext,
        layer: usize,
        mut tensors: std::collections::HashMap<String, Tensor>,
    ) -> Result<Self> {
        if layer >= 64 || (layer + 1) % 4 == 0 {
            return Err(Error::Other(format!("layer {layer} is not a supported GDN layer")));
        }
        // One deployment selector enables the qualified vLLM-compatible family
        // atomically; individual selectors remain for isolated diagnostics.
        let vllm_profile=std::env::var("APXINF_QWEN38_VLLM_PROFILE").as_deref()==Ok("1");
        let vllm_projections=vllm_profile || std::env::var("APXINF_QWEN38_VLLM_PROJECTIONS").as_deref()==Ok("1");
        let packed_ab = if vllm_projections || std::env::var("APXINF_QWEN38_PACKED_AB").as_deref() == Ok("1") {
            let mut values = Vec::with_capacity(2 * AB * HIDDEN);
            for suffix in ["linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"] {
                let key = format!("model.language_model.layers.{layer}.{suffix}");
                let tensor = tensors.remove(&key).ok_or_else(|| Error::Other(format!("missing {key}")))?;
                if tensor.dtype() != DType::BF16 || tensor.shape().dims() != [AB, HIDDEN] {
                    return Err(Error::Other(format!("{key}: expected BF16 [{AB},{HIDDEN}]")));
                }
                values.extend_from_slice(tensor.as_bf16()?);
            }
            let nk = Tensor::from_bf16(vec![2 * AB, HIDDEN], &values)?;
            Some(apxinf_musa::transfers::to_device(&if vllm_projections {nk}else{transpose_hf_bf16(&nk)?}, ctx.device_id())?)
        } else { None };
        let packed_qkvz=if vllm_projections {
            let mut values=Vec::with_capacity((QKV+Z)*HIDDEN);
            for suffix in ["linear_attn.in_proj_qkv.weight","linear_attn.in_proj_z.weight"] {
                let key=format!("model.language_model.layers.{layer}.{suffix}");let t=tensors.remove(&key).ok_or_else(||Error::Other(format!("missing {key}")))?;
                if t.dtype()!=DType::BF16 || t.shape().dims()!=[if suffix.contains("qkv") {QKV}else{Z},HIDDEN] {return Err(Error::Other(format!("invalid {key}")));}
                values.extend_from_slice(t.as_bf16()?);
            }
            Some(apxinf_musa::transfers::to_device(&Tensor::from_bf16(vec![QKV+Z,HIDDEN],&values)?,ctx.device_id())?)
        } else {None};
        let mut take = |suffix: &str, shape: &[usize], transpose: bool| -> Result<Tensor> {
            let key = format!("model.language_model.layers.{layer}.{suffix}");
            let tensor = tensors.remove(&key).ok_or_else(|| Error::Other(format!("missing {key}")))?;
            if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
                return Err(Error::Other(format!("{key}: expected BF16 {shape:?}, got {:?} {:?}", tensor.dtype(), tensor.shape().dims())));
            }
            let tensor = if transpose {
                transpose_hf_bf16(&tensor)?
            } else { tensor };
            apxinf_musa::transfers::to_device(&tensor, ctx.device_id())
        };
        Ok(Self {
            input_norm: take("input_layernorm.weight", &[HIDDEN], false)?,
            input: match packed_qkvz {Some(t)=>GdnInputProjection::PackedNt(t),None=>GdnInputProjection::Split {
                qkv: take("linear_attn.in_proj_qkv.weight", &[QKV, HIDDEN], true)?,
                z: take("linear_attn.in_proj_z.weight", &[Z, HIDDEN], true)?,
            }},
            ab: match packed_ab {
                Some(weight) => if vllm_projections {GdnAbProjection::PackedNt(weight)}else{GdnAbProjection::Packed(weight)},
                None => GdnAbProjection::Split {
                    a: take("linear_attn.in_proj_a.weight", &[AB, HIDDEN], true)?,
                    b: take("linear_attn.in_proj_b.weight", &[AB, HIDDEN], true)?,
                },
            },
            conv: take("linear_attn.conv1d.weight", &[QKV, 1, CONV_WIDTH], false)?.reshape(vec![QKV, CONV_WIDTH])?,
            a_log: take("linear_attn.A_log", &[V_HEADS], false)?,
            dt_bias: take("linear_attn.dt_bias", &[V_HEADS], false)?,
            gdn_norm: take("linear_attn.norm.weight", &[HEAD_DIM], false)?,
            out: take("linear_attn.out_proj.weight", &[HIDDEN, Z], true)?,
        })
    }
}

/// Mutable F32 recurrent and convolution state for one GDN layer.
pub struct Qwen38GdnBf16State {
    pub recurrent: Tensor,
    pub conv_window: Tensor,
}

/// Eager first-layer GDN block. It allocates intermediates per call and does
/// not capture graphs or own a session. This is the GDN mixer plus residual,
/// not a complete transformer layer (no MLP). `forward_prefill` uses batched
/// projections and a standalone native GPU chunk provider.
pub struct Qwen38GdnBf16Block {
    pub weights: Qwen38GdnBf16Weights,
    fused_prefill_conv: bool,
    mate_qk_norm: bool,
    mate_prefill_beta: bool,
    vllm_gated_rms: bool,
    vllm_conv: bool,
}

fn zero_f32(ctx: &MusaContext, dims: Vec<usize>) -> Result<Tensor> {
    let host = Tensor::from_f32(dims.clone(), &vec![0.0; dims.iter().product()])?;
    apxinf_musa::transfers::to_device(&host, ctx.device_id())
}

impl Qwen38GdnBf16State {
    pub fn zeroed(ctx: &MusaContext) -> Result<Self> {
        Ok(Self {
            recurrent: zero_f32(ctx, vec![V_HEADS, HEAD_DIM, HEAD_DIM])?,
            conv_window: zero_f32(ctx, vec![QKV, CONV_WIDTH])?,
        })
    }
}

impl Qwen38GdnBf16Block {
    pub fn new(weights: Qwen38GdnBf16Weights) -> Self {
        let vllm_profile = std::env::var("APXINF_QWEN38_VLLM_PROFILE").as_deref() == Ok("1");
        let vllm_conv = vllm_profile || std::env::var("APXINF_QWEN38_VLLM_CONV").as_deref() == Ok("1");
        Self {
            weights,
            vllm_conv,
            vllm_gated_rms: vllm_profile || std::env::var("APXINF_QWEN38_VLLM_GATED_RMS").as_deref() == Ok("1"),
            mate_prefill_beta: false,
            mate_qk_norm: vllm_conv,
            fused_prefill_conv: std::env::var("APXINF_QWEN38_FUSED_PREFILL_CONV").as_deref() == Ok("1"),
        }
    }

    /// Batched projections and GPU 64-token chunk GDN, including convolution
    /// history and final recurrent state for subsequent prefill/decode calls.
    /// A device error invalidates the caller's request state.
    /// Select MATE's FP32 norm equations in both prefill and decode.
    /// Fused prefill, when selected, retains this FP32 reduction policy.
    pub fn with_mate_qk_norm(mut self)->Self {self.mate_qk_norm=true;self}
    pub fn with_mate_prefill_beta(mut self)->Self {self.mate_prefill_beta=true;self}
    pub(crate) fn causal_conv_step(&self,ctx:&MusaContext,window:&mut Tensor,input:&Tensor,weight:&Tensor,out:&mut Tensor)->Result<()> {
        if self.vllm_conv {qwen38::gdn_causal_conv_step_vllm(ctx,window,input,weight,out)}
        else {qwen38::gdn_causal_conv_step(ctx,window,input,weight,out)}
    }
    pub(crate) fn gated_rms(&self,ctx:&MusaContext,input:&Tensor,weight:&Tensor,gate:&Tensor,out:&mut Tensor,eps:f32)->Result<()> {
        if self.vllm_gated_rms {qwen38::gated_rms_f32_bf16(ctx,input,weight,gate,out,eps)}
        else {qwen38::gated_rms_bf16(ctx,input,weight,gate,out,eps)}
    }
    pub(crate) fn uses_mate_qk_norm(&self)->bool {self.mate_qk_norm}
    pub(crate) fn normalize_qk(&self,ctx:&MusaContext,data:&mut Tensor,eps:f32)->Result<()> {
        if self.mate_qk_norm {qwen38::gdn_l2_normalize_heads_mate(ctx,data,eps)}
        else {qwen38::gdn_l2_normalize_heads(ctx,data,eps)}
    }
    pub fn forward_prefill(
        &self, ctx: &MusaContext, hidden: &Tensor, state: &mut Qwen38GdnBf16State,
        provider: &apxinf_musa::native_gdn_prefill::NativeGdnPrefill,
    ) -> Result<Tensor> {
        let dims=hidden.shape().dims();
        if dims.len()!=2 || dims[0]==0 || dims[1]!=HIDDEN || hidden.dtype()!=DType::BF16
            || hidden.device()!=apxinf_core::Device::Musa(ctx.device_id()) {
            return Err(Error::Other("GDN prefill requires BF16 [tokens,5120] on context device".into()));
        }
        let n=dims[0];
        let mut normalized = ctx.allocate_output(Shape::new(vec![n, HIDDEN]), DType::BF16)?;
        qwen38::offset_rms_bf16(ctx, hidden, &self.weights.input_norm, &mut normalized, EPSILON)?;
        let (qkv,z)=self.weights.input.project(ctx,&normalized)?;

        let mut q=ctx.allocate_output(Shape::new(vec![1,n,K_HEADS,HEAD_DIM]),DType::BF16)?;
        let mut k=ctx.allocate_output(q.shape().clone(),DType::BF16)?;
        let mut v=ctx.allocate_output(Shape::new(vec![1,n,V_HEADS,HEAD_DIM]),DType::BF16)?;
        if self.fused_prefill_conv || self.vllm_conv {
            let fused=if self.vllm_conv {qwen38::gdn_conv_split_normalize_vllm}else if self.mate_qk_norm {qwen38::gdn_conv_split_normalize_mate}else{qwen38::gdn_conv_split_normalize};
            fused(ctx,&qkv,&self.weights.conv,&mut state.conv_window,&mut q,&mut k,&mut v,EPSILON)?;
        }else {
            let mut conv=ctx.allocate_output(Shape::new(vec![n,QKV]),DType::BF16)?;
            qwen38::gdn_conv_chunk(ctx,&qkv,&self.weights.conv,&mut state.conv_window,&mut conv)?;
            if self.mate_qk_norm {
                qwen38::gdn_split_sequence(ctx,&conv,&mut q,&mut k,&mut v)?;
                self.normalize_qk(ctx,&mut q.reshape(vec![n*K_HEADS,HEAD_DIM])?,EPSILON)?;
                self.normalize_qk(ctx,&mut k.reshape(vec![n*K_HEADS,HEAD_DIM])?,EPSILON)?;
            }else {qwen38::gdn_split_normalize_sequence(ctx,&conv,&mut q,&mut k,&mut v,EPSILON)?;}

        }
        let mut decay=ctx.allocate_output(Shape::new(vec![n,V_HEADS]),DType::F32)?;
        let mut beta=ctx.allocate_output(decay.shape().clone(),DType::F32)?;
        match &self.weights.ab {
            GdnAbProjection::Split { a, b } => {
                let a=gemm(ctx,&normalized,a,vec![n,AB])?;
                let b=gemm(ctx,&normalized,b,vec![n,AB])?;
                let gates=if self.mate_prefill_beta {qwen38::gdn_decay_beta_sequence_fp32}else{qwen38::gdn_decay_beta_sequence};
                gates(ctx,&a,&b,&self.weights.a_log,&self.weights.dt_bias,&mut decay,&mut beta)?;
            },
            GdnAbProjection::Packed(weight) | GdnAbProjection::PackedNt(weight) => {
                let ab=self.weights.ab.project_packed(ctx,&normalized,weight,n)?;
                let gates=if self.mate_prefill_beta {qwen38::gdn_decay_beta_packed_sequence_fp32}else{qwen38::gdn_decay_beta_packed_sequence};
                gates(ctx,&ab,&self.weights.a_log,&self.weights.dt_bias,&mut decay,&mut beta)?;
            },
        }
        let mut readout=ctx.allocate_output(Shape::new(vec![1,n,V_HEADS,HEAD_DIM]),DType::BF16)?;
        let mut final_state=ctx.allocate_output(Shape::new(vec![1,V_HEADS,HEAD_DIM,HEAD_DIM]),DType::F32)?;
        provider.run(ctx,&q,&k,&v,&decay.reshape(vec![1,n,V_HEADS])?,
            &beta.reshape(vec![1,n,V_HEADS])?,&state.recurrent.reshape(vec![1,V_HEADS,HEAD_DIM,HEAD_DIM])?,
            &mut readout,&mut final_state).map_err(Error::Other)?;
        let mut gated=ctx.allocate_output(Shape::new(vec![n*V_HEADS,HEAD_DIM]),DType::BF16)?;
        self.gated_rms(ctx,&readout.reshape(vec![n*V_HEADS,HEAD_DIM])?,&self.weights.gdn_norm,
            &z.reshape(vec![n*V_HEADS,HEAD_DIM])?,&mut gated,EPSILON)?;
        let mut out=gemm(ctx,&gated.reshape(vec![n,Z])?,&self.weights.out,vec![n,HIDDEN])?;
        qwen38::add_into(ctx, &mut out, hidden)?;
        state.recurrent = final_state.reshape(vec![V_HEADS, HEAD_DIM, HEAD_DIM])?;
        Ok(out)
    }

    /// State is advanced in place; discard it after a device execution error.
    pub fn forward_decode(
        &self,
        ctx: &MusaContext,
        hidden: &Tensor,
        state: &mut Qwen38GdnBf16State,
    ) -> Result<Tensor> {
        if hidden.dtype() != DType::BF16 || hidden.shape().dims() != [1, HIDDEN] {
            return Err(Error::Other(format!(
                "Qwen3.8 GDN hidden must be BF16 [1, {HIDDEN}], got {:?} {:?}",
                hidden.dtype(),
                hidden.shape().dims()
            )));
        }
        for (name, tensor, shape, dtype) in [
            ("hidden", hidden, vec![1, HIDDEN], DType::BF16),
            (
                "input_norm",
                &self.weights.input_norm,
                vec![HIDDEN],
                DType::BF16,
            ),
            (
                "conv",
                &self.weights.conv,
                vec![QKV, CONV_WIDTH],
                DType::BF16,
            ),
            ("a_log", &self.weights.a_log, vec![V_HEADS], DType::BF16),
            ("dt_bias", &self.weights.dt_bias, vec![V_HEADS], DType::BF16),
            (
                "gdn_norm",
                &self.weights.gdn_norm,
                vec![HEAD_DIM],
                DType::BF16,
            ),
            ("out", &self.weights.out, vec![Z, HIDDEN], DType::BF16),
            (
                "recurrent",
                &state.recurrent,
                vec![V_HEADS, HEAD_DIM, HEAD_DIM],
                DType::F32,
            ),
            (
                "conv_window",
                &state.conv_window,
                vec![QKV, CONV_WIDTH],
                DType::F32,
            ),
        ] {
            if tensor.shape().dims() != shape
                || tensor.dtype() != dtype
                || tensor.device() != apxinf_core::Device::Musa(ctx.device_id())
            {
                return Err(Error::Other(format!(
                    "Qwen3.8 GDN invalid {name}: expected {dtype:?} {shape:?} on context device"
                )));
            }
        }
        let mut normalized = ctx.allocate_output(Shape::new(vec![1, HIDDEN]), DType::BF16)?;
        qwen38::offset_rms_bf16(ctx, hidden, &self.weights.input_norm, &mut normalized, EPSILON)?;
        let (qkv,z)=self.weights.input.project(ctx,&normalized)?;
        let qkv=qkv.reshape(vec![QKV])?;
        let (a,b) = match &self.weights.ab {
            GdnAbProjection::Split {a,b} => (
                gemm(ctx,&normalized,a,vec![1,AB])?.reshape(vec![AB])?,
                gemm(ctx,&normalized,b,vec![1,AB])?.reshape(vec![AB])?,
            ),
            GdnAbProjection::Packed(weight) | GdnAbProjection::PackedNt(weight) => {
                let ab=self.weights.ab.project_packed(ctx,&normalized,weight,1)?;
                (view(&ab,0,AB,vec![AB])?,view(&ab,AB,AB,vec![AB])?)
            },
        };
        let mut conv = ctx.allocate_output(Shape::new(vec![QKV]), DType::BF16)?;
        self.causal_conv_step(
            ctx,
            &mut state.conv_window,
            &qkv,
            &self.weights.conv,
            &mut conv,
        )?;
        let mut q = view(&conv, 0, K_HEADS * HEAD_DIM, vec![K_HEADS, HEAD_DIM])?;
        let mut k = view(
            &conv,
            K_HEADS * HEAD_DIM,
            K_HEADS * HEAD_DIM,
            vec![K_HEADS, HEAD_DIM],
        )?;
        let v = view(
            &conv,
            2 * K_HEADS * HEAD_DIM,
            V_HEADS * HEAD_DIM,
            vec![V_HEADS, HEAD_DIM],
        )?;
        self.normalize_qk(ctx, &mut q, EPSILON)?;
        self.normalize_qk(ctx, &mut k, EPSILON)?;
        let mut decay = ctx.allocate_output(Shape::new(vec![V_HEADS]), DType::F32)?;
        let mut beta = ctx.allocate_output(Shape::new(vec![V_HEADS]), DType::F32)?;
        qwen38::gdn_decay_beta_step(
            ctx,
            &a,
            &b,
            &self.weights.a_log,
            &self.weights.dt_bias,
            &mut decay,
            &mut beta,
        )?;
        let mut readout = ctx.allocate_output(Shape::new(vec![V_HEADS, HEAD_DIM]), DType::BF16)?;
        qwen38::gdn_recurrent_step(
            ctx,
            &mut state.recurrent,
            &q,
            &k,
            &v,
            &decay,
            &beta,
            &mut readout,
        )?;
        let mut gated = ctx.allocate_output(Shape::new(vec![V_HEADS, HEAD_DIM]), DType::BF16)?;
        self.gated_rms(ctx, &readout, &self.weights.gdn_norm,
            &z.reshape(vec![V_HEADS, HEAD_DIM])?, &mut gated, EPSILON)?;
        let mut output = gemm(
            ctx,
            &gated.reshape(Shape::new(vec![1, Z]))?,
            &self.weights.out,
            vec![1, HIDDEN],
        )?;
        qwen38::add_into(ctx, &mut output, hidden)?;
        Ok(output)
    }
}

pub(super) fn gemm(ctx: &MusaContext, a: &Tensor, b: &Tensor, out_shape: Vec<usize>) -> Result<Tensor> {
    let mut out = ctx.allocate_output(Shape::new(out_shape), DType::BF16)?;
    ops::gemm(ctx, ops::GemmArgs::new(a, b, &mut out))?;
    Ok(out)
}

fn view(tensor: &Tensor, offset: usize, len: usize, shape: Vec<usize>) -> Result<Tensor> {
    apxinf_musa::MusaBuffer::from_tensor(tensor)
        .map_err(Error::Other)?
        .view(
            offset * DType::BF16.size_in_bytes(),
            len * DType::BF16.size_in_bytes(),
        )
        .map_err(Error::Other)?
        .as_tensor(Shape::new(shape), DType::BF16)
        .map_err(Error::Other)
}
