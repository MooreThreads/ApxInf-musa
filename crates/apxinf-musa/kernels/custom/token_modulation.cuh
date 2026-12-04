#pragma once

__device__ inline float round_to_bf16(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

// 0 broadcasts, 1 indexes by token, and a negative value encodes a two-row boundary.
__device__ inline int64_t modulation_row(int mode, int64_t row) {
  return mode < 0 ? int64_t(row >= -(int64_t(mode) + 1)) : (mode ? row : 0);
}

// The parameter rows contain groups of shift, scale and gate. Preserve BF16
// rounding at each operation, as in eager BF16 pointwise PyTorch execution.
__global__ void token_modulation_kernel(const __mt_bfloat16* input,
    const __mt_bfloat16* residual, const __mt_bfloat16* base,
    const __mt_bfloat16* step, __mt_bfloat16* output, int rows,
    int width, int groups, int offset, int per_token) {
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t step_base = modulation_row(per_token, row) * groups * width;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < width;
         col += gridDim.x * blockDim.x) {
      const int64_t i = row * width + col;
      const int64_t b = static_cast<int64_t>(offset) * width + col;
      const int64_t t = step_base + b;
      const float value = __bfloat162float(input[i]);
      const float first = round_to_bf16(__bfloat162float(base[b]) + __bfloat162float(step[t]));
      float result;
      if (residual) {
        result = __bfloat162float(residual[i]) + round_to_bf16(value * first);
      } else {
        const float scale = round_to_bf16(__bfloat162float(base[b + width]) +
                                          __bfloat162float(step[t + width]));
        result = round_to_bf16(value * round_to_bf16(1.0f + scale)) + first;
      }
      output[i] = __float2bfloat16(result);
    }
  }
}

// Rotate adjacent real/imaginary channels using a shared table per token.
// Each thread processes eight adjacent BF16 channels with the original rounding sequence.
template <bool Gated>
__global__ void token_modulation8(const uint4 *input, const uint4 *update,
                                  const uint4 *base, const uint4 *time,
                                  uint4 *output, int rows, int packs,
                                  int groups, int offset, int per_token) {
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t t0 = modulation_row(per_token, row) * groups * packs + offset * packs;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < packs;
         c += blockDim.x * gridDim.x) {
      const int64_t i = row * packs + c;
      union Channels {
        uint4 bits;
        __mt_bfloat16 lanes[8];
      };
      Channels x, u, b, t, b2, t2, out;
      x.bits = input[i];
      b.bits = base[offset * packs + c];
      t.bits = time[t0 + c];
      if (Gated)
        u.bits = update[i];
      else {
        b2.bits = base[(offset + 1) * packs + c];
        t2.bits = time[t0 + packs + c];
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float a = __bfloat162float(x.lanes[j]);
        float f = round_to_bf16(__bfloat162float(b.lanes[j]) +
                                __bfloat162float(t.lanes[j]));
        if (Gated)
          out.lanes[j] = __float2bfloat16(__bfloat162float(u.lanes[j]) +
                                          round_to_bf16(f * a));
        else {
          float scale = round_to_bf16(__bfloat162float(b2.lanes[j]) +
                                      __bfloat162float(t2.lanes[j]));
          out.lanes[j] = __float2bfloat16(
              round_to_bf16(a * round_to_bf16(1.f + scale)) + f);
        }
      }
      output[i] = out.bits;
    }
  }
}

__global__ void interleaved_rope_kernel(const __mt_bfloat16 *input,
                                        const float *table,
                                        __mt_bfloat16 *output, int rows,
                                        int heads, int dim) {
  const int pairs_per_row = heads * (dim / 2);
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    for (int pair = blockIdx.x * blockDim.x + threadIdx.x; pair < pairs_per_row;
         pair += gridDim.x * blockDim.x) {
      const int64_t i = (row * pairs_per_row + pair) * 2;
      const int64_t t = row * dim + (pair % (dim / 2)) * 2;
      const float a = __bfloat162float(input[i]), b = __bfloat162float(input[i + 1]);
      const float c = table[t], s = table[t + 1];
      output[i] = __float2bfloat16(a*c - b*s);
      output[i+1] = __float2bfloat16(a*s + b*c);
    }
  }
}

__global__ void sigmoid_group_gate_kernel(const __mt_bfloat16* input,
    const __mt_bfloat16* logits, __mt_bfloat16* output, int64_t n, int group_width) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const float logit = __bfloat162float(logits[i / group_width]);
    output[i] = __float2bfloat16(__bfloat162float(input[i]) *
        round_to_bf16(1.0f / (1.0f + expf(-logit))));
  }
}
