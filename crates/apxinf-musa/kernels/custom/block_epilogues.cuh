namespace block_epilogues {
using Bf = __mt_bfloat16;
constexpr int lanes = 256;

__device__ float rounded(float value) { return __bfloat162float(__float2bfloat16(value)); }

__device__ float row_sum(float value, float* scratch) {
  int lane = threadIdx.x;
  scratch[lane] = value;
  __syncthreads();
  for (int stride = lanes / 2; stride; stride >>= 1) {
    if (lane < stride) scratch[lane] += scratch[lane + stride];
    __syncthreads();
  }
  float result = scratch[0];
  __syncthreads();
  return result;
}

__device__ __forceinline__ void rms_rope_row(const Bf* input, const Bf* weight, const float* cosine,
                         const float* sine, Bf* output, int tokens, unsigned width,
                         unsigned pairs_per_head, float eps, unsigned row_stride, float* scratch, unsigned prefix = 0) {
  int token = blockIdx.x;
  const Bf* row = input + token * row_stride;
  float sum = 0.f;
  for (unsigned col = threadIdx.x; col < width; col += lanes) {
    float val = __bfloat162float(row[col]);
    sum += val * val;
  }
  float inverse = rsqrtf(row_sum(sum, scratch) / static_cast<float>(width) + eps);
  for (unsigned pair = threadIdx.x; pair < width / 2; pair += lanes) {
    unsigned col = pair * 2, head = pair / pairs_per_head, local = pair % pairs_per_head;
    float even = rounded(rounded(__bfloat162float(row[col]) * inverse) * __bfloat162float(weight[col]));
    float odd = rounded(rounded(__bfloat162float(row[col + 1]) * inverse) * __bfloat162float(weight[col + 1]));
    float cosv = cosine[token * pairs_per_head + local], sinv = sine[token * pairs_per_head + local];
    unsigned dst = ((head * (tokens + prefix) + prefix + token) * pairs_per_head + local) * 2;
    output[dst] = __float2bfloat16(__fmul_rn(even, cosv) - __fmul_rn(odd, sinv));
    output[dst+1] = __float2bfloat16(__fmul_rn(even, sinv) + __fmul_rn(odd, cosv));
  }
}

__global__ void rms_rope(const Bf* input, const Bf* weight, const float* cosine,
                         const float* sine, Bf* output, int tokens, unsigned width,
                         unsigned pairs_per_head, float eps, unsigned row_stride) {
  __shared__ float scratch[lanes];
  rms_rope_row(input, weight, cosine, sine, output, tokens, width, pairs_per_head, eps, row_stride, scratch);
}

__global__ void qkv_post(const Bf* query, const Bf* key, const Bf* value,
                         const Bf* query_weight, const Bf* key_weight, const float* cosine, const float* sine,
                         Bf* query_out, Bf* key_out, Bf* value_out, int tokens, int width, int stride, int pairs, float eps, int prefix) {
  if (blockIdx.y == 2) {
    int token = blockIdx.x, depth = 2 * pairs;
    for (int col = threadIdx.x; col < width; col += lanes)
      value_out[((col / depth) * (tokens + prefix) + prefix + token) * depth + col % depth] = value[token * stride + col];
    return;
  }
  __shared__ float scratch[lanes];
  bool is_key = blockIdx.y == 1;
  rms_rope_row(is_key ? key : query, is_key ? key_weight : query_weight, cosine, sine,
               is_key ? key_out : query_out, tokens, width, pairs, eps, stride, scratch, is_key ? prefix : 0);
}

__global__ void kv_prefix(const Bf* key, const Bf* value, Bf* key_out, Bf* value_out,
                          int elements, int head_elements, int joined_head_elements) {
  unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    unsigned dest = index / head_elements * joined_head_elements + index % head_elements;
    key_out[dest] = key[index];
    value_out[dest] = value[index];
  }
}

__global__ void layer_mod(const Bf* input, const Bf* scale, const Bf* shift, Bf* output, int width, float eps) {
  __shared__ float scratch[lanes];
  int base = blockIdx.x * width;
  float sum = 0.f;
  for (int col = threadIdx.x; col < width; col += lanes) sum += __bfloat162float(input[base+col]);
  float avg = row_sum(sum, scratch) / width;
  float squares = 0.f;
  for (int col = threadIdx.x; col < width; col += lanes) {
    float diff = __bfloat162float(input[base+col]) - avg;
    squares += diff * diff;
  }
  float inverse = rsqrtf(row_sum(squares, scratch) / width + eps);
  for (int col = threadIdx.x; col < width; col += lanes) {
    float norm = rounded((__bfloat162float(input[base+col]) - avg) * inverse);
    float gain = rounded(1.f + __bfloat162float(scale[col]));
    output[base+col] = __float2bfloat16(rounded(norm * gain) + __bfloat162float(shift[col]));
  }
}

__global__ void gate_add(const Bf* input, const Bf* gate, const Bf* residual, Bf* output, int total, int width, int gate_rows) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < total) output[index] = __float2bfloat16(rounded(__bfloat162float(input[index]) * __bfloat162float(gate[gate_rows == 1 ? index % width : index])) + __bfloat162float(residual[index]));
}

__global__ void join(const uint4* prefix, const uint4* suffix, uint4* output, int first, int second) {
  int row = blockIdx.x, head = row / (first + second), token = row % (first + second);
  const uint4* source = token < first ? prefix + (head * first + token) * 16 : suffix + (head * second + token - first) * 16;
  output[row * 16 + threadIdx.x] = source[threadIdx.x];
}

}
