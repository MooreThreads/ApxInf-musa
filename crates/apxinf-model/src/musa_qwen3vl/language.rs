use super::{
    kv_cache::{append, LayerCache},
    weights::NativeQwenWeights,
    NativeVisionOutput,
};
use apxinf_core::{Error, Result, Tensor};
use apxinf_musa::{
    kernels::{activation, elementwise, embedding, gemm, norm, rope},
    MusaBuffer, MusaContext,
};

fn merge_primary(
    ctx: &MusaContext,
    text: &Tensor,
    rows: &elementwise::PreparedRowIndices,
    primary: &Tensor,
) -> Result<Tensor> {
    elementwise::scatter_rows_bf16_prepared(ctx, text, rows, primary, false)
}

pub(super) fn gate_up(ctx:&MusaContext,x:&Tensor,l:&super::text_weights::Qwen3VLLayer,mode:u8)->Result<(Tensor,Tensor)>{
    if mode==0 {return Ok((gemm::bf16(ctx,x,&l.w_gate)?,gemm::bf16(ctx,x,&l.w_up)?));}
    let weight=l.w_gate_up_nt.as_ref().ok_or_else(||Error::Other("missing packed gate/up".into()))?;
    let half=|t:&Tensor,shape:Vec<usize>,second:bool| {let bytes=shape.iter().product::<usize>()*2; MusaBuffer::from_tensor(t).and_then(|b|b.view(if second{bytes}else{0},bytes)).and_then(|b|b.as_tensor(shape.into(),apxinf_core::DType::BF16)).map_err(Error::Other)};
    let n=weight.shape().dims()[0]/2;let k=weight.shape().dims()[1];
    if mode==1 {return Ok((gemm::bf16_gemv_nt(ctx,x,&half(weight,vec![n,k],false)?)?,gemm::bf16_gemv_nt(ctx,x,&half(weight,vec![n,k],true)?)?));}
    let joined=gemm::bf16_gemv_nt(ctx,x,weight)?;Ok((half(&joined,vec![1,n],false)?,half(&joined,vec![1,n],true)?))
}

fn select_fused_qkv(_packed: bool, fused: bool, graph: bool, rows: usize, heads: usize, kv_heads: usize, dim: usize) -> bool {
    fused && graph && rows == 1 && heads == 32 && kv_heads == 8 && dim == 128
}

fn select_qkv_nt(packed: bool, graph: bool, rows: usize) -> bool {
    packed && graph && rows == 1
}

pub(super) fn merged_qkv(
    ctx: &MusaContext, x: &Tensor, packed: &Tensor, q: usize, kv: usize,
) -> Result<[Tensor; 3]> {
    let joined = gemm::bf16_gemv_nt(ctx, x, packed)?;
    let buffer = MusaBuffer::from_tensor(&joined).map_err(Error::Other)?;
    let view = |start: usize, width: usize| buffer.view(start * 2, width * 2)
        .and_then(|b| b.as_tensor(vec![1, width].into(), apxinf_core::DType::BF16))
        .map_err(Error::Other);
    Ok([view(0, q)?, view(q, kv)?, view(q + kv, kv)?])
}

pub(super) fn forward(
    ctx: &MusaContext,
    w: &NativeQwenWeights,
    cache: &mut [Option<LayerCache>],
    start: usize,
    cap: usize,
    ids: &[u32],
    positions: &[u32],
    image: Option<(&[usize], &NativeVisionOutput)>,
) -> Result<Tensor> {
    let tc = &w.config.text;
    let n = ids.len();
    let upload = |p: &[u32]| -> Result<MusaBuffer> {
        let bytes = p.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
        let b = MusaBuffer::alloc_on(ctx, bytes.len()).map_err(Error::Other)?;
        b.copy_from_host(&bytes).map_err(Error::Other)?;
        Ok(b)
    };
    let table = &w.text.token_embedding;
    if table.shape().dims() != [tc.vocab_size, tc.hidden_size]
        || ids.iter().any(|&id| id as usize >= tc.vocab_size)
        || positions.len() != 3 * n
    {
        return Err(Error::Other("invalid embedding input".into()));
    }
    let id_buf = upload(ids)?;
    let pos = upload(positions)?;
    forward_prepared(ctx, w, cache, start, cap, n, &id_buf, &pos, None, image)
}

pub(super) fn forward_prepared(
    ctx: &MusaContext,
    w: &NativeQwenWeights,
    cache: &mut [Option<LayerCache>],
    start: usize,
    cap: usize,
    n: usize,
    id_buf: &MusaBuffer,
    pos: &MusaBuffer,
    graph_position: Option<&MusaBuffer>,
    image: Option<(&[usize], &NativeVisionOutput)>,
) -> Result<Tensor> {
    let tc = &w.config.text;
    let (h, kh, d) = (tc.n_heads, tc.n_kv_heads, tc.head_dim);
    let table = &w.text.token_embedding;
    let mut x = embedding::lookup(ctx, table, id_buf, n)?;
    let rows = image
        .map(|(rows, _)| elementwise::prepare_row_indices(ctx, rows, n))
        .transpose()?;
    if let (Some(indices), Some((_, vision))) = (&rows, image) {
        x = merge_primary(ctx, &x, indices, &vision.primary)?;
    }
    for (i, l) in w.text.layers.iter().enumerate() {
        let z = norm::rms_bf16(ctx, &x, &l.attn_norm_weight, tc.rms_norm_eps)?;
        let normalize_rotate = |projection: Tensor, scale: &Tensor, heads: usize| -> Result<Tensor> {
            let a = projection.reshape(vec![n * heads, d])?;
            let a = norm::rms_bf16(ctx, &a, scale, tc.rms_norm_eps)?.reshape(vec![n, heads, d])?;
            rope::apply_mrope(ctx, &a, heads, d, tc.rope_theta, tc.mrope_section, pos)
        };
        let a = if let Some(meta) = graph_position.filter(|_| select_fused_qkv(
            l.w_qkv_nt.is_some(), w.text.fused_post, true, n, h, kh, d)) {
            let [q,k,v] = match &l.w_qkv_nt {
                Some(packed) => merged_qkv(ctx, &z, packed, h*d, kh*d)?,
                None => [gemm::bf16(ctx,&z,&l.wq)?,gemm::bf16(ctx,&z,&l.wk)?,gemm::bf16(ctx,&z,&l.wv)?],
            };
            let layer = cache[i].as_ref().ok_or_else(||Error::Other("graph requires prefilled KV".into()))?;
            let (keys, values) = layer.full_views(cap, kh, d)?;
            apxinf_musa::kernels::attention::graph_post_gqa(ctx,&q,&k,&v,&l.q_norm_weight,&l.k_norm_weight,
                &keys,&values,meta,pos,tc.rms_norm_eps,tc.rope_theta,tc.mrope_section)?
        } else {
        let (q, k, v) = if let Some(packed) = l.w_qkv_nt.as_ref()
            .filter(|_| select_qkv_nt(true, graph_position.is_some(), n)) {
            let [q, k, v] = merged_qkv(ctx, &z, packed, h * d, kh * d)?;
            (normalize_rotate(q, &l.q_norm_weight, h)?, normalize_rotate(k, &l.k_norm_weight, kh)?, v)
        } else {
            let q = normalize_rotate(gemm::bf16(ctx, &z, &l.wq)?, &l.q_norm_weight, h)?;
            let k = normalize_rotate(gemm::bf16(ctx, &z, &l.wk)?, &l.k_norm_weight, kh)?;
            (q, k, gemm::bf16(ctx, &z, &l.wv)?)
        };
        let v = v.reshape(vec![n, kh, d])?;
        if let Some(meta) = graph_position {
            let layer = cache[i]
                .as_ref()
                .ok_or_else(|| Error::Other("graph requires prefilled KV".into()))?;
            let (keys, values) = layer.full_views(cap, kh, d)?;
            apxinf_musa::kernels::attention::decode_graph_gqa_bf16(
                ctx, &q, &k, &v, &keys, &values, meta,
            )?
        } else {
            let (k, v) = append(&mut cache[i], ctx, start, cap, &k, &v)?;
            // Full prefill has equal query and KV lengths; decode attends a longer prefix.
            if start == 0 && n > 1 {
                apxinf_musa::kernels::attention::causal_gqa_prefill_bf16(ctx, &q, &k, &v)?
                    .ok_or_else(|| Error::Other("MUSA causal GQA prefill unavailable".into()))?
            } else {
                apxinf_musa::kernels::attention::decode_gqa_bf16(ctx, &q, &k, &v)?
            }
        }
        }.reshape(vec![n, h * d])?;
        let ao=match (&l.wo_nt,graph_position,l.use_wo_nt){(Some(weight),Some(_),true)=>gemm::bf16_gemv_nt(ctx,&a,weight)?,_=>gemm::bf16(ctx,&a,&l.wo)?};
        x=elementwise::add(ctx,&x,&ao)?;
        let z = norm::rms_bf16(ctx, &x, &l.ffn_norm_weight, tc.rms_norm_eps)?;
        let (gate,up)=gate_up(ctx,&z,l,if graph_position.is_some() && n==1 {l.gate_up_mode}else{0})?;
        let gate=activation::bias_silu_bf16(ctx,&gate,None)?;
        let product = elementwise::mul(ctx, &gate, &up)?;
        let mlp = match (&l.w_down_nt, graph_position, n) {
            (Some(nt), Some(_), 1) => gemm::bf16_gemv_nt(ctx, &product, nt)?,
            _ => gemm::bf16(ctx, &product, &l.w_down)?,
        };
        x = elementwise::add(ctx, &x, &mlp)?;
        if let (Some(indices), Some((_, vision))) = (&rows, image) {
            if let Some(ds) = vision.deepstack.get(i) {
                x = elementwise::scatter_rows_bf16_prepared(ctx, &x, indices, ds, true)?;
            }
        }
    }
    let last = apxinf_musa::MusaBuffer::from_tensor(&x)
        .and_then(|b| b.view((n - 1) * tc.hidden_size * 2, tc.hidden_size * 2))
        .and_then(|b| b.as_tensor(vec![1, tc.hidden_size].into(), apxinf_core::DType::BF16))
        .map_err(Error::Other)?;
    let last = norm::rms_bf16(ctx, &last, &w.text.output_norm_weight, tc.rms_norm_eps)?;
    match (&w.text.head_nt,graph_position,w.text.use_head_nt){(Some(weight),Some(_),true)=>gemm::bf16_gemv_nt(ctx,&last,weight),_=>gemm::bf16(ctx,&last,&w.lm_head)}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qkv_selection_is_exclusive_to_opted_in_single_token_graph() {
        for packed in [false, true] {
            for graph in [false, true] {
                for rows in [1, 128] {
                    assert_eq!(select_qkv_nt(packed, graph, rows), packed && graph && rows == 1);
                }
            }
        }
    }

    #[test]
    fn fused_qkv_selection_requires_8b_single_token_graph() {
        assert!(select_fused_qkv(false, true, true, 1, 32, 8, 128));
        assert!(select_fused_qkv(true, true, true, 1, 32, 8, 128));
        for (enabled, graph, rows, heads) in [(false,true,1,32),(true,false,1,32),(true,true,128,32),(true,true,1,16)] {
            assert!(!select_fused_qkv(true, enabled, graph, rows, heads, 8, 128));
        }
    }

    #[test]
    #[ignore = "requires M1000"]
    fn primary_replaces_image_pad_rows_and_preserves_text() -> Result<()> {
        let ctx = MusaContext::new(0)?;
        let upload = |values: &[f32]| {
            let data: Vec<_> = values.iter().copied().map(half::bf16::from_f32).collect();
            apxinf_musa::transfers::to_device(&Tensor::from_bf16(vec![values.len(), 1], &data)?, 0)
        };
        let rows = elementwise::prepare_row_indices(&ctx, &[1, 2], 4)?;
        let out = merge_primary(
            &ctx,
            &upload(&[3., 9., 9., 7.])?,
            &rows,
            &upload(&[2., 4.])?,
        )?;
        ctx.synchronize()?;
        assert_eq!(
            apxinf_musa::transfers::to_cpu(&out)?.to_f32_vec()?,
            [3., 2., 4., 7.]
        );
        Ok(())
    }
}
