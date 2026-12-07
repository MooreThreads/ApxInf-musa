//! Shared host matrix packing for device weight construction.
use apxinf_core::{Error, Result, Tensor};
pub(in crate::musa_sla) fn concat_host_2d(tensors: &[&Tensor]) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::Other("empty tensor concatenation".into()))?;
    let dims = first.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!("expected 2D weight, got {dims:?}")));
    }
    let rows = dims[0];
    let widths = tensors
        .iter()
        .map(|tensor| {
            let dims = tensor.shape().dims();
            if dims.len() != 2 || dims[0] != rows {
                return Err(Error::Other("packed linear input dimensions differ".into()));
            }
            Ok(dims[1])
        })
        .collect::<Result<Vec<_>>>()?;
    let total_cols = widths.iter().sum::<usize>();
    let sources = tensors
        .iter()
        .map(|tensor| tensor.to_f32_vec())
        .collect::<Result<Vec<_>>>()?;
    let mut output = vec![0.0f32; rows * total_cols];
    for row in 0..rows {
        let mut output_col = 0;
        for (source, width) in sources.iter().zip(&widths) {
            output[row * total_cols + output_col..row * total_cols + output_col + width]
                .copy_from_slice(&source[row * width..(row + 1) * width]);
            output_col += width;
        }
    }
    Tensor::from_f32(vec![rows, total_cols], &output)
}

/// Pad a vision MLP pair at load time. FC1 remains BF16 and emits zero extra
/// channels, so GELU leaves them zero and FC2 can consume a tile-aligned input.
/// This is an alternative to a per-inference activation padding kernel, not a
/// change to the logical MLP width. The caller must benchmark the larger FC1.
pub(in crate::musa_sla) fn pad_bf16_mlp_pair(
    up: &Tensor,
    bias: &Tensor,
    down: &Tensor,
    padded_width: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    use apxinf_core::DType;
    let u = up.shape().dims();
    let d = down.shape().dims();
    if u.len() != 2
        || d.len() != 2
        || u.contains(&0)
        || d.contains(&0)
        || u[1] != d[0]
        || bias.shape().dims() != [u[1]]
        || [up, bias, down].iter().any(|t| t.dtype() != DType::BF16)
        || padded_width < u[1]
        || padded_width % 64 != 0
    {
        return Err(Error::Other(
            "SLA MLP padding requires matching BF16 matrices/bias and a nonshrinking tile width"
                .into(),
        ));
    }
    let up_len = u[0]
        .checked_mul(padded_width)
        .ok_or_else(|| Error::Other("SLA padded FC1 size overflow".into()))?;
    let down_len = padded_width
        .checked_mul(d[1])
        .ok_or_else(|| Error::Other("SLA padded FC2 size overflow".into()))?;
    let convert = |t: &Tensor| -> Result<Vec<half::bf16>> {
        let values = t.to_f32_vec()?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::Other(
                "SLA MLP padding rejects nonfinite weights".into(),
            ));
        }
        Ok(values.into_iter().map(half::bf16::from_f32).collect())
    };
    let up_values = convert(up)?;
    let mut padded_up = vec![half::bf16::ZERO; up_len];
    for row in 0..u[0] {
        padded_up[row * padded_width..row * padded_width + u[1]]
            .copy_from_slice(&up_values[row * u[1]..(row + 1) * u[1]]);
    }
    let mut padded_bias = convert(bias)?;
    padded_bias.resize(padded_width, half::bf16::ZERO);
    let mut padded_down = convert(down)?;
    padded_down.resize(down_len, half::bf16::ZERO);
    Ok((
        Tensor::from_bf16(vec![u[0], padded_width], &padded_up)?,
        Tensor::from_bf16(vec![padded_width], &padded_bias)?,
        Tensor::from_bf16(vec![padded_width, d[1]], &padded_down)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(shape: Vec<usize>, values: &[f32]) -> Tensor {
        Tensor::from_bf16(
            shape,
            &values
                .iter()
                .copied()
                .map(half::bf16::from_f32)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    }
    #[test]
    fn paired_padding_preserves_logical_channels_and_zero_bias() {
        let up = tensor(vec![2, 3], &[1., 2., 3., 4., 5., 6.]);
        let bias = tensor(vec![3], &[1., -1., 2.]);
        let down = tensor(vec![3, 2], &[2., 3., 4., 5., 6., 7.]);
        let (pu, pb, pd) = pad_bf16_mlp_pair(&up, &bias, &down, 64).unwrap();
        let pu = pu.to_f32_vec().unwrap();
        let pb = pb.to_f32_vec().unwrap();
        let pd = pd.to_f32_vec().unwrap();
        assert_eq!(&pu[..3], &[1., 2., 3.]);
        assert_eq!(&pu[64..67], &[4., 5., 6.]);
        assert!(pu[3..64].iter().chain(pu[67..].iter()).all(|x| *x == 0.));
        assert_eq!(&pb[..3], &[1., -1., 2.]);
        assert!(pb[3..].iter().all(|x| *x == 0.));
        assert_eq!(&pd[..6], &[2., 3., 4., 5., 6., 7.]);
        assert!(pd[6..].iter().all(|x| *x == 0.));
        assert!(pad_bf16_mlp_pair(&up, &bias, &down, 2).is_err());
        assert!(pad_bf16_mlp_pair(&up, &tensor(vec![2], &[1., 2.]), &down, 64).is_err());
    }
}
