//! Fixed flow timestep embeddings prepared during model loading.

use std::f64::consts::TAU;

/// OpenPI's float64-generated sinusoidal flow timestep embedding.
pub fn sinusoidal_time_embedding(
    time: f32,
    dimension: usize,
    min_period: f32,
    max_period: f32,
) -> Vec<f32> {
    assert_eq!(dimension % 2, 0);
    let half = dimension / 2;
    let mut sin = Vec::with_capacity(half);
    let mut cos = Vec::with_capacity(half);
    for i in 0..half {
        let fraction = if half == 1 {
            0.0
        } else {
            i as f64 / (half - 1) as f64
        };
        let period = min_period as f64 * (max_period as f64 / min_period as f64).powf(fraction);
        let phase = time as f64 * TAU / period;
        sin.push(phase.sin() as f32);
        cos.push(phase.cos() as f32);
    }
    sin.extend(cos);
    sin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_embedding_matches_endpoints() {
        let emb = sinusoidal_time_embedding(0.0, 8, 4e-3, 4.0);
        assert_eq!(&emb[..4], &[0.0; 4]);
        assert_eq!(&emb[4..], &[1.0; 4]);
    }
}
