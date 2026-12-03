use super::*;

pub fn kv_with_prefix(ctx: &MusaContext, key: &Tensor, value: &Tensor, suffix: usize) -> Result<(Tensor, Tensor)> {
    require_bf16_rank(ctx, key, "KV prefix", "key", 4)?;
    require_bf16_rank(ctx, value, "KV prefix", "value", 4)?;
    let invalid = || Error::Other("invalid KV prefix geometry".into());
    let &[1, heads, prefix, depth] = key.shape().dims() else { return Err(invalid()) };
    let total = prefix.checked_add(suffix).ok_or_else(invalid)?;
    if suffix == 0 || prefix == 0 || heads == 0 || depth == 0 || key.shape() != value.shape() || total > i32::MAX as usize / depth / heads { return Err(invalid()); }
    #[cfg(apxinf_musa_available)]
    {
        let alloc = || ctx.allocate_output(Shape::new(vec![1, heads, total, depth]), DType::BF16);
        let outputs = (alloc()?, alloc()?);
        let status = unsafe { ffi::custom::apxinf_musa_kv_prefix_bf16(device_ptr(key)?, device_ptr(value)?,
            device_ptr(&outputs.0)?, device_ptr(&outputs.1)?, heads as i32, prefix as i32, total as i32, depth as i32, ctx.stream().handle()) };
        crate::kernels::check_native(status, "BF16 KV prefix")?;
        Ok(outputs)
    }
    #[cfg(not(apxinf_musa_available))]
    Err(crate::kernels::native_unavailable("BF16 KV prefix"))
}

pub fn qkv_post(ctx: &MusaContext, projection: &Tensor, weights: [&Tensor; 2], cosine: &Tensor,
                sine: &Tensor, eps: f32, joined: Option<&(Tensor, Tensor)>) -> Result<(Tensor, Tensor, Tensor)> {
    require_bf16_rank(ctx, projection, "QKV post", "projection", 2)?;
    let invalid = || Error::Other("invalid QKV post geometry or dtype".into());
    let &[tokens, stride] = projection.shape().dims() else { return Err(invalid()) };
    let &[rows, pairs] = cosine.shape().dims() else { return Err(invalid()) };
    if stride % 3 != 0 { return Err(invalid()); }
    let width = stride / 3;
    let depth = pairs.checked_mul(2).ok_or_else(invalid)?;
    let matches = |tensor: &Tensor, dtype, dims: &[usize]| tensor.device() == projection.device() && tensor.dtype() == dtype && tensor.shape().dims() == dims;
    if tokens == 0 || width == 0 || depth == 0 || width % depth != 0 || tokens != rows || !eps.is_finite() || eps <= 0.
        || tokens.checked_mul(stride).is_none_or(|size| size > i32::MAX as usize)
        || ![cosine, sine].into_iter().all(|tensor| matches(tensor, DType::F32, &[rows, pairs]))
        || !weights.iter().all(|tensor| matches(tensor, DType::BF16, &[width])) {
        return Err(invalid());
    }
    let prefix = if let Some((key, value)) = joined {
        let &[1, heads, total, head_dim] = key.shape().dims() else { return Err(invalid()) };
        if total < tokens || total > i32::MAX as usize / width || heads != width / depth || head_dim != depth ||
            ![key, value].into_iter().all(|tensor| matches(tensor, DType::BF16, key.shape().dims())) { return Err(invalid()); }
        total - tokens
    } else { 0 };
    #[cfg(apxinf_musa_available)]
    {
        let allocate = || ctx.allocate_output(Shape::new(vec![1, width / depth, tokens, depth]), DType::BF16);
        let query_out = allocate()?;
        let (key_out, value_out) = match joined { Some(pair) => pair.clone(), None => (allocate()?, allocate()?) };
        let outputs = (query_out, key_out, value_out);
        let base = device_ptr(projection)?.cast::<u16>();
        let key = base.wrapping_add(width).cast();
        let value = base.wrapping_add(2 * width).cast();
        let status = unsafe { ffi::custom::apxinf_musa_qkv_post_bf16(base.cast(), key, value,
            device_ptr(weights[0])?, device_ptr(weights[1])?, device_ptr(cosine)?, device_ptr(sine)?,
            device_ptr(&outputs.0)?, device_ptr(&outputs.1)?, device_ptr(&outputs.2)?, tokens as i32,
            width as i32, stride as i32, pairs as i32, eps, prefix as i32, ctx.stream().handle()) };
        crate::kernels::check_native(status, "BF16 QKV post")?;
        Ok(outputs)
    }
    #[cfg(not(apxinf_musa_available))]
    Err(crate::kernels::native_unavailable("BF16 QKV post"))
}

pub enum Epilogue<'a> {
    RmsRope {
        weight: &'a Tensor,
        cosine: &'a Tensor,
        sine: &'a Tensor,
        eps: f32,
    },
    LayerMod {
        scale: &'a Tensor,
        shift: &'a Tensor,
        eps: f32,
    },
    GateAdd {
        gate: &'a Tensor,
        residual: &'a Tensor,
    },
    JoinHeads {
        suffix: &'a Tensor,
    },
}

pub fn apply(ctx: &MusaContext, input: &Tensor, op: Epilogue<'_>) -> Result<Tensor> {
    use Epilogue::*;
    require_bf16(ctx, input, "block epilogue", "input")?;
    let dims = input.shape().dims();
    let invalid = || {
        Error::Other(format!(
            "unsupported MUSA block epilogue geometry for {dims:?}"
        ))
    };
    let check = |arg: &Tensor, dtype: DType, shape: &[usize]| -> Result<()> {
        if arg.device() != input.device() || arg.dtype() != dtype || arg.shape().dims() != shape {
            return Err(invalid());
        }
        Ok(())
    };
    let (mode, aux, third, fourth, rows, cols, aux_extent, eps, shape) = match (op, dims) {
        (
            RmsRope {
                weight,
                cosine,
                sine,
                eps,
            },
            &[rows, width],
        ) => {
            let &[_, pairs_per_head] = cosine.shape().dims() else {
                return Err(invalid());
            };
            let head_dim = pairs_per_head.checked_mul(2).ok_or_else(invalid)?;
            if rows == 0 || head_dim == 0 || width == 0 || width % head_dim != 0 {
                return Err(invalid());
            }
            check(weight, DType::BF16, &[width])?;
            check(cosine, DType::F32, &[rows, pairs_per_head])?;
            check(sine, DType::F32, &[rows, pairs_per_head])?;
            (
                0,
                weight,
                Some(cosine),
                Some(sine),
                rows,
                width,
                pairs_per_head,
                eps,
                vec![1, width / head_dim, rows, head_dim],
            )
        }
        (LayerMod { scale, shift, eps }, &[rows, cols]) => {
            check(scale, DType::BF16, &[1, cols])?;
            check(shift, DType::BF16, &[1, cols])?;
            (
                1,
                scale,
                Some(shift),
                None,
                rows,
                cols,
                1,
                eps,
                dims.to_vec(),
            )
        }
        (GateAdd { gate, residual }, &[rows, cols]) => {
            let gate_rows = if gate.shape().dims() == [1, cols] {
                1
            } else {
                rows
            };
            check(gate, DType::BF16, &[gate_rows, cols])?;
            check(residual, DType::BF16, dims)?;
            (
                2,
                gate,
                Some(residual),
                None,
                rows,
                cols,
                gate_rows,
                1.0,
                dims.to_vec(),
            )
        }
        (JoinHeads { suffix }, &[1, 24, first, 128]) => {
            let &[1, 24, second, 128] = suffix.shape().dims() else {
                return Err(invalid());
            };
            check(suffix, DType::BF16, &[1, 24, second, 128])?;
            let total = first.checked_add(second).ok_or_else(invalid)?;
            (
                3,
                suffix,
                None,
                None,
                first,
                second,
                1,
                1.0,
                vec![1, 24, total, 128],
            )
        }
        _ => return Err(invalid()),
    };
    if !eps.is_finite()
        || eps <= 0.0
        || cols == 0
        || shape
            .iter()
            .try_fold(1_i32, |acc, &dim| acc.checked_mul(i32::try_from(dim).ok()?))
            .is_none()
    {
        return Err(invalid());
    }
    #[cfg(apxinf_musa_available)]
    {
        let output = ctx.allocate_output(Shape::new(shape), DType::BF16)?;
        let optional = |arg: Option<&Tensor>| -> Result<*mut c_void> {
            Ok(arg
                .map(device_ptr)
                .transpose()?
                .unwrap_or(std::ptr::null_mut()))
        };
        let status = unsafe {
            ffi::custom::apxinf_musa_block_epilogue(
                mode,
                device_ptr(input)?,
                device_ptr(aux)?,
                optional(third)?,
                optional(fourth)?,
                device_ptr(&output)?,
                rows as i32,
                cols as i32,
                aux_extent as i32,
                eps,
                ctx.stream().handle(),
            )
        };
        crate::kernels::check_native(status, "BF16 block epilogue")?;
        Ok(output)
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = (mode, aux, third, fourth, rows, aux_extent);
        Err(crate::kernels::native_unavailable("BF16 block epilogue"))
    }
}
