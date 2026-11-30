//! Batched BF16 MLP with HF offset RMSNorm and native SwiGLU.
use super::{gemm, HIDDEN, EPSILON};
use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_musa::{kernels, transfers, MusaContext};
const INTERMEDIATE: usize = 17408;

pub enum GateUpProjection {
    Split {gate:Tensor,up:Tensor},
    Packed(Tensor),
}
pub struct Qwen38MlpBf16 {
    /// Raw HF post_attention_layernorm offset weight.
    pub norm: Tensor,
    pub projection: GateUpProjection,
    pub down: Tensor,
    /// FP32 activation/multiply as in vLLM MUSA swish_glu; sampled at load.
    pub vllm_swiglu: bool,
    /// Original HF [N,K] down weights; native NT backend, no duplicate.
    pub down_nt: bool,
}
impl Qwen38MlpBf16 {
    /// Upload the four raw HF MLP tensors; GEMM weights are transposed to KN.
    pub fn from_hf_layer(ctx: &MusaContext, layer: usize, tensors: std::collections::HashMap<String, Tensor>) -> Result<Self> {
        if layer >= 64 { return Err(Error::Other("MLP layer index out of range".into())); }
        Self::from_hf_prefix(ctx, &format!("model.language_model.layers.{layer}"), tensors)
    }

    pub(in crate::musa_qwen38) fn from_hf_prefix(ctx: &MusaContext, prefix: &str, mut tensors: std::collections::HashMap<String, Tensor>) -> Result<Self> {
        let packed=if std::env::var("APXINF_QWEN38_PACKED_GATE_UP").as_deref()==Ok("1") {
            let mut prepared=Vec::new();
            for suffix in ["mlp.gate_proj.weight","mlp.up_proj.weight"] {
                let name=format!("{prefix}.{suffix}");
                let raw=tensors.remove(&name).ok_or_else(||Error::Other(format!("missing {name}")))?;
                if raw.dtype()!=DType::BF16 || raw.shape().dims()!=[INTERMEDIATE,HIDDEN] {return Err(Error::Other(format!("invalid BF16 shape for {name}")));}
                prepared.push(super::transpose_hf_bf16(&raw)?);
            }
            let gate=prepared[0].as_bf16()?;let up=prepared[1].as_bf16()?;
            let mut values=Vec::with_capacity(HIDDEN*INTERMEDIATE*2);
            for row in 0..HIDDEN {
                values.extend_from_slice(&gate[row*INTERMEDIATE..(row+1)*INTERMEDIATE]);
                values.extend_from_slice(&up[row*INTERMEDIATE..(row+1)*INTERMEDIATE]);
            }
            Some(transfers::to_device(&Tensor::from_bf16(vec![HIDDEN,INTERMEDIATE*2],&values)?,ctx.device_id())?)
        }else{None};
        let mut take = |suffix: &str, shape: &[usize], transpose: bool| -> Result<Tensor> {
            let key = format!("{prefix}.{suffix}");
            let tensor = tensors.remove(&key).ok_or_else(|| Error::Other(format!("missing {key}")))?;
            if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
                return Err(Error::Other(format!("{key}: expected BF16 {shape:?}")));
            }
            let tensor = if transpose {
                super::transpose_hf_bf16(&tensor)?
            } else { tensor };
            transfers::to_device(&tensor,ctx.device_id())
        };
        let down_nt=std::env::var("APXINF_QWEN38_FFN_DOWN_NT").ok().as_deref()==Some("1");
        Ok(Self {
            down_nt,
            vllm_swiglu:std::env::var("APXINF_QWEN38_VLLM_PROFILE").ok().as_deref()==Some("1") || std::env::var("APXINF_QWEN38_VLLM_SWIGLU").ok().as_deref()==Some("1"),
            norm: take("post_attention_layernorm.weight", &[HIDDEN], false)?,
            projection:match packed {Some(weight)=>GateUpProjection::Packed(weight),None=>GateUpProjection::Split {
                gate:take("mlp.gate_proj.weight", &[INTERMEDIATE,HIDDEN], true)?,
                up:take("mlp.up_proj.weight", &[INTERMEDIATE,HIDDEN], true)?,
            }},
            down: take("mlp.down_proj.weight", &[HIDDEN,INTERMEDIATE], !down_nt)?,
        })
    }
    pub(crate) fn down_into(&self,ctx:&MusaContext,input:&Tensor,out:&mut Tensor)->Result<()> {
        if self.down_nt {kernels::gemm::gemm_bf16_nt_into(ctx,input,&self.down,out)}
        else {apxinf_musa::ops::gemm(ctx,apxinf_musa::ops::GemmArgs::new(input,&self.down,out))}
    }
    fn down_project(&self,ctx:&MusaContext,input:&Tensor)->Result<Tensor> {
        let mut out=ctx.allocate_output(Shape::new(vec![input.shape().dims()[0],HIDDEN]),DType::BF16)?;
        self.down_into(ctx,input,&mut out)?;Ok(out)
    }
    pub(crate) fn swiglu(&self,ctx:&MusaContext,input:&Tensor,out:&mut Tensor)->Result<()> {
        if self.vllm_swiglu {kernels::qwen38::swiglu_f32_bf16(ctx,input,out)} else {kernels::qwen38::swiglu_bf16(ctx,input,out)}
    }
    pub(crate) fn swiglu_separate(&self,ctx:&MusaContext,gate:&Tensor,up:&Tensor,out:&mut Tensor)->Result<()> {
        if self.vllm_swiglu {kernels::qwen38::swiglu_separate_f32_bf16(ctx,gate,up,out)} else {kernels::qwen38::swiglu_separate_bf16(ctx,gate,up,out)}
    }
    pub fn forward(&self, ctx: &MusaContext, input: &Tensor) -> Result<Tensor> {
        let dims = input.shape().dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] != HIDDEN {
            return Err(Error::Other("Qwen3.8 MLP expects nonempty [tokens,5120]".into()));
        }
        let tokens = dims[0];
        let mut checks=vec![
            ("input",input,vec![tokens,HIDDEN]),
            ("norm",&self.norm,vec![HIDDEN]),
            ("down",&self.down,if self.down_nt {vec![HIDDEN,INTERMEDIATE]}else{vec![INTERMEDIATE,HIDDEN]}),
        ];
        match &self.projection {
            GateUpProjection::Split{gate,up}=>{checks.push(("gate",gate,vec![HIDDEN,INTERMEDIATE]));checks.push(("up",up,vec![HIDDEN,INTERMEDIATE]));},
            GateUpProjection::Packed(weight)=>checks.push(("gate_up",weight,vec![HIDDEN,INTERMEDIATE*2])),
        }
        for (name,tensor,shape) in checks {
            if tensor.dtype()!=DType::BF16 || tensor.shape().dims()!=shape || tensor.device()!=Device::Musa(ctx.device_id()) {
                return Err(Error::Other(format!("Qwen3.8 MLP invalid {name}: expected BF16 {shape:?} on context device")));
            }
        }
        let mut normalized=ctx.allocate_output(Shape::new(vec![tokens,HIDDEN]),DType::BF16)?;
        kernels::qwen38::offset_rms_bf16(ctx, input, &self.norm, &mut normalized, EPSILON)?;
        let mut activation=ctx.allocate_output(Shape::new(vec![tokens,INTERMEDIATE]),DType::BF16)?;
        match &self.projection {
            GateUpProjection::Split{gate,up}=>{
                let gate=gemm(ctx,&normalized,gate,vec![tokens,INTERMEDIATE])?;
                let up=gemm(ctx,&normalized,up,vec![tokens,INTERMEDIATE])?;
                self.swiglu_separate(ctx,&gate,&up,&mut activation)?;
            },
            GateUpProjection::Packed(weight)=>{
                let packed=gemm(ctx,&normalized,weight,vec![tokens,INTERMEDIATE*2])?;
                self.swiglu(ctx,&packed,&mut activation)?;
            },
        }
        let mut out = self.down_project(ctx, &activation)?;
        kernels::qwen38::add_into(ctx, &mut out, input)?;
        Ok(out)
    }
}
