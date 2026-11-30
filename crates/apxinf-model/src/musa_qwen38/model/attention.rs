//! Fixed-capacity, single-sequence KV storage for eager Qwen attention.
use apxinf_core::{DType,Device,Error,Result,Shape,Tensor};
use apxinf_musa::{MusaBuffer,MusaContext};

pub struct KvState {
    keys: MusaBuffer,
    values: MusaBuffer,
    capacity: usize,
    valid: usize,
    poisoned: bool,
    device: usize,
}
impl KvState {
    pub fn new(ctx:&MusaContext,capacity:usize)->Result<Self> {
        let bytes=capacity.checked_mul(4*256*2).filter(|&b|b>0)
            .ok_or_else(||Error::Other("KV capacity must be positive and fit address space".into()))?;
        Ok(Self {keys:MusaBuffer::alloc(bytes,ctx.device_id()).map_err(Error::Other)?,
            values:MusaBuffer::alloc(bytes,ctx.device_id()).map_err(Error::Other)?,
            capacity,valid:0,poisoned:false,device:ctx.device_id()})
    }
    pub fn len(&self)->usize {self.valid}
    pub fn is_empty(&self)->bool {self.valid==0}
    /// Old bytes remain allocated but are never exposed until overwritten.
    pub fn reset(&mut self){self.valid=0;self.poisoned=false;}
    pub(in crate::musa_qwen38) fn truncate(&mut self, len: usize) -> Result<()> {
        if self.poisoned || len > self.valid {
            return Err(Error::Other("cannot roll back invalid Qwen3.8 attention cache".into()));
        }
        self.valid = len;
        Ok(())
    }
    pub fn append(&mut self,ctx:&MusaContext,key:&Tensor,value:&Tensor)->Result<()> {
        let shape=key.shape().dims();
        if shape.len()!=3 || shape[0]==0 || shape[1..]!=[4,256] {
            return Err(Error::Other("KV append expects nonempty [tokens,4,256]".into()));
        }
        let tokens=shape[0];
        if self.poisoned || ctx.device_id()!=self.device || self.valid.checked_add(tokens).filter(|&n|n<=self.capacity).is_none() {
            return Err(Error::Other("KV context mismatch or capacity exhausted".into()));
        }
        for t in [key,value] {
            if t.dtype()!=DType::BF16 || t.shape().dims()!=shape || t.device()!=Device::Musa(self.device) {
                return Err(Error::Other("KV append expects matching BF16 [tokens,4,256] on cache device".into()));
            }
        }
        self.poisoned=true;
        let bytes=tokens*4*256*2;
        for (destination,source) in [(&self.keys,key),(&self.values,value)] {
            let source=MusaBuffer::from_tensor(source).map_err(Error::Other)?;
            destination.view(self.valid*4*256*2,bytes).map_err(Error::Other)?
                .copy_from_device_async(&source,bytes,ctx.stream()).map_err(Error::Other)?;
        }
        self.valid+=tokens;
        self.poisoned=false;
        Ok(())
    }
    // Execute the actual post-append region under a persistent failure marker.
    fn with_appended<T>(&mut self,ctx:&MusaContext,key:&Tensor,value:&Tensor,
        operation:impl FnOnce(&Self)->Result<T>)->Result<T> {
        self.append(ctx,key,value)?;
        let result=operation(self);
        if result.is_err(){self.poisoned=true;}
        result
    }
    pub fn prefix(&self)->Result<(Tensor,Tensor)> {
        if self.poisoned || self.valid==0 {return Err(Error::Other("KV cache is empty".into()));}
        let as_tensor=|buffer:&MusaBuffer| -> Result<Tensor> {
            buffer.view(0,self.valid*4*256*2).map_err(Error::Other)?
                .as_tensor(Shape::new(vec![1,self.valid,4,256]),DType::BF16).map_err(Error::Other)
        };
        Ok((as_tensor(&self.keys)?,as_tensor(&self.values)?))
    }
}

/// Eager full-attention mixer plus residual (MLP is separate).
/// Linear weights use KN layout; normalization weights are raw HF offsets.
pub struct AttentionBlock {
    pub input_norm: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

fn offset_norm(ctx:&MusaContext,input:&Tensor,weight:&Tensor)->Result<Tensor> {
    let mut out=ctx.allocate_output(input.shape().clone(),DType::BF16)?;
    apxinf_musa::kernels::qwen38::offset_rms_bf16(ctx,input,weight,&mut out,1e-6)?;
    Ok(out)
}

impl AttentionBlock {
    /// Load the seven native HF BF16 attention tensors, transposing linear weights.
    pub fn from_hf_layer(ctx: &MusaContext, layer: usize, tensors: std::collections::HashMap<String,Tensor>) -> Result<Self> {
        if layer >= 64 || (layer + 1) % 4 != 0 { return Err(Error::Other("not a full-attention layer".into())); }
        Self::from_hf_prefix(ctx, &format!("model.language_model.layers.{layer}"), tensors)
    }

    pub(in crate::musa_qwen38) fn from_hf_prefix(ctx: &MusaContext, prefix: &str, mut tensors: std::collections::HashMap<String,Tensor>) -> Result<Self> {
        let mut take = |suffix: &str, shape: &[usize], transpose: bool| -> Result<Tensor> {
            let key=format!("{prefix}.{suffix}");
            let tensor=tensors.remove(&key).ok_or_else(||Error::Other(format!("missing {key}")))?;
            if tensor.dtype()!=DType::BF16 || tensor.shape().dims()!=shape {
                return Err(Error::Other(format!("{key}: expected BF16 {shape:?}")));
            }
            let tensor=if transpose {
                super::transpose_hf_bf16(&tensor)?
            } else {tensor};
            apxinf_musa::transfers::to_device(&tensor,ctx.device_id())
        };
        Ok(Self {
            input_norm:take("input_layernorm.weight",&[5120],false)?,
            q:take("self_attn.q_proj.weight",&[12288,5120],true)?,
            k:take("self_attn.k_proj.weight",&[1024,5120],true)?,
            v:take("self_attn.v_proj.weight",&[1024,5120],true)?,
            o:take("self_attn.o_proj.weight",&[5120,6144],true)?,
            q_norm:take("self_attn.q_norm.weight",&[256],false)?,
            k_norm:take("self_attn.k_norm.weight",&[256],false)?,
        })
    }
    /// Append one rotated K/V token; a returned post-append error poisons the cache until reset.
    /// Asynchronous device faults require discarding the request state.
    pub fn forward_decode(&self,ctx:&MusaContext,input:&Tensor,cache:&mut KvState)->Result<Tensor> {
        if input.shape().dims()!=[1,5120] {return Err(Error::Other("attention decode expects [1,5120]".into()));}
        self.forward_positioned(ctx, input, cache, None, false, None)
    }
    pub fn forward_decode_with_provider(&self,ctx:&MusaContext,input:&Tensor,cache:&mut KvState,
        provider:&apxinf_musa::native_attention::NativeAttention)->Result<Tensor> {
        if input.shape().dims()!=[1,5120] {return Err(Error::Other("attention decode expects [1,5120]".into()));}
        self.forward_positioned(ctx, input, cache, Some(provider), false, None)
    }
    /// Batched attention with suffix-aligned causal masking against the entire
    /// existing KV prefix. No token-wise decode traversal or host KV transfer.
    pub fn forward_prefill(&self,ctx:&MusaContext,input:&Tensor,cache:&mut KvState,
        provider:&apxinf_musa::native_attention::NativeAttention)->Result<Tensor> {
        self.forward_positioned(ctx, input, cache, Some(provider), false, None)
    }
    pub(in crate::musa_qwen38) fn forward_positioned(
        &self,
        ctx: &MusaContext,
        input: &Tensor,
        cache: &mut KvState,
        provider: Option<&apxinf_musa::native_attention::NativeAttention>,
        last_query_only: bool,
        positions: Option<&Tensor>,
    ) -> Result<Tensor> {
        use apxinf_musa::kernels::qwen38;
        let dims=input.shape().dims();
        if dims.len()!=2 || dims[0]==0 || dims[1]!=5120 {return Err(Error::Other("attention expects nonempty [tokens,5120]".into()));}
        let n=dims[0];
        if cache.poisoned || cache.device!=ctx.device_id() || cache.valid.checked_add(n).filter(|&x|x<=cache.capacity && x<=262144).is_none() {
            return Err(Error::Other("attention cache device mismatch or exhausted".into()));
        }
        for (name,t,shape) in [
            ("input",input,vec![n,5120]),("input_norm",&self.input_norm,vec![5120]),
            ("q",&self.q,vec![5120,12288]),("k",&self.k,vec![5120,1024]),
            ("v",&self.v,vec![5120,1024]),("o",&self.o,vec![6144,5120]),
            ("q_norm",&self.q_norm,vec![256]),("k_norm",&self.k_norm,vec![256]),
        ] {
            if t.dtype()!=DType::BF16 || t.shape().dims()!=shape || t.device()!=Device::Musa(ctx.device_id()) {
                return Err(Error::Other(format!("invalid attention {name}: expected BF16 {shape:?} on context device")));
            }
        }
        let normalized = offset_norm(ctx, input, &self.input_norm)?;
        let queries = if last_query_only { 1 } else { n };
        let last_query = (queries != n).then(|| last_row(&normalized, n, 5120)).transpose()?;
        let query_source = last_query.as_ref().unwrap_or(&normalized);
        let fused=super::gemm(ctx,query_source,&self.q,vec![queries,12288])?.reshape(vec![queries*24,512])?;
        let mut query=ctx.allocate_output(Shape::new(vec![queries*24,256]),DType::BF16)?;
        let mut gate=ctx.allocate_output(Shape::new(vec![queries*24,256]),DType::BF16)?;
        qwen38::split_query_and_gate(ctx,&fused,&mut query,&mut gate)?;
        let key=super::gemm(ctx,&normalized,&self.k,vec![n,1024])?.reshape(vec![n*4,256])?;
        let value=super::gemm(ctx,&normalized,&self.v,vec![n,1024])?.reshape(vec![n,4,256])?;
        let mut query=offset_norm(ctx,&query,&self.q_norm)?.reshape(vec![queries,24,256])?;
        let mut key=offset_norm(ctx,&key,&self.k_norm)?.reshape(vec![n,4,256])?;
        let mut generated_positions;
        let positions = if let Some(positions) = positions {
            positions
        } else {
            generated_positions = ctx.allocate_output(Shape::new(vec![n, 3]), DType::I32)?;
            qwen38::text_positions(ctx, &mut generated_positions, cache.valid)?;
            &generated_positions
        };
        let last_position = (queries != n).then(|| last_row(positions, n, 3)).transpose()?;
        let query_positions = last_position.as_ref().unwrap_or(positions);
        qwen38::rope(ctx, &mut query, query_positions, 64, [11, 11, 10], super::super::config::ROPE_THETA)?;
        qwen38::rope(ctx, &mut key, positions, 64, [11, 11, 10], super::super::config::ROPE_THETA)?;
        cache.with_appended(ctx, &key, &value, |cache| {
            let (keys, values) = cache.prefix()?;
            let mut attended = ctx.allocate_output(Shape::new(vec![1, queries, 24, 256]), DType::BF16)?;
            let query = query.reshape(vec![1, queries, 24, 256])?;
            if let Some(provider) = provider {
                provider.run(ctx, &query, &keys, &values, &mut attended).map_err(Error::Other)?;
            } else {
                qwen38::sdpa_bf16(ctx, &query, &keys, &values, &mut attended, false)?;
            }
            let mut attended = attended.reshape(vec![queries * 24, 256])?;
            qwen38::apply_output_gate(ctx, &mut attended, &gate)?;
            let mut out = super::gemm(ctx, &attended.reshape(vec![queries, 6144])?, &self.o, vec![queries, 5120])?;
            let last_residual = (queries != n).then(|| last_row(input, n, 5120)).transpose()?;
            qwen38::add_into(ctx, &mut out, last_residual.as_ref().unwrap_or(input))?;
            Ok(out)
        })
    }

}

fn last_row(input: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
    let bytes = cols * input.dtype().size_in_bytes();
    MusaBuffer::from_tensor(input).map_err(Error::Other)?
        .view((rows - 1) * bytes, bytes).map_err(Error::Other)?
        .as_tensor(Shape::new(vec![1, cols]), input.dtype()).map_err(Error::Other)
}
