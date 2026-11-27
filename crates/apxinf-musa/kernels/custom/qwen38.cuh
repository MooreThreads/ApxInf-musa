// qwen38 (Qwen3.8-27B) device kernels for the MUSA backend — M1 batch 1.
//
// Ground truth for every kernel's math is the CUDA-side f64 oracle in
// crates/apxinf-cuda-new/tests/qwen38_gdn.rs (recurrence, conv, l2-norm) and
// crates/apxinf-cuda-new/native/kernels/custom/gdn_ops.cu:227-229 (decay and
// beta formulas). The Rust contract tests in
// crates/apxinf-musa/tests/qwen38_contracts.rs restate those oracles.
//
// Layout note: sequence-tensor kernels are BATCH-FIRST [tokens, channels]
// rows, matching the repo's descriptor convention (see the SDPA probe in
// devlocal/qwen38-musa/phase0/probes/ for the transposition trap that
// motivated pinning this down in writing).

// ── helpers ───────────────────────────────────────────────────────────────

__device__ __forceinline__ float qwen38_softplus(float x) {
  // gdn_ops.cu:227-228: x > 20 ? x : log1pf(expf(x))
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float qwen38_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// MUSA BF16 SiLU materializes a BF16 sigmoid before multiplying by x.
// Keep this distinct from the FP32 SiLU used by gated RMSNorm.
__device__ __forceinline__ float qwen38_silu_bf16(float x) {
  const float sigmoid = __bfloat162float(__float2bfloat16(qwen38_sigmoid(x)));
  return x * sigmoid;
}

// ── GDN: fused recurrent step ─────────────────────────────────────────────
//
// state   [v_heads, v_dim, k_dim] F32, read-modify-write in place
// q, k    [k_heads, k_dim] BF16        (single token)
// v       [v_heads, v_dim] BF16        (single token)
// decay, beta [v_heads] F32            (already exponentiated inputs? NO:
//         `decay` is the LOG-space value; the kernel applies exp, per
//         reference_step: head_decay = decay[head].exp())
// out     [v_heads, v_dim] BF16
//
// Math per v-head h (k_head = h / (v_heads/k_heads)):
//   for each v_index: s *= exp(decay_h); p = <s, k>; s += (v - p) * beta_h * k;
//   out = <s, q> / sqrt(k_dim)
__global__ void qwen38_gdn_recurrent_step_kernel(
    float* state, const __mt_bfloat16* q, const __mt_bfloat16* k,
    const __mt_bfloat16* v, const float* decay, const float* beta,
    __mt_bfloat16* out, int v_heads, int k_heads, int v_dim, int k_dim) {
  const int head = blockIdx.x;        // one block per v-head
  const int v_index = threadIdx.x;    // one thread per v_index
  if (v_index >= v_dim) return;
  const int group = v_heads / k_heads;
  const int k_head = head / group;
  const float head_decay = expf(decay[head]);
  const float head_beta = beta[head];
  const __mt_bfloat16* q_row = q + (size_t)k_head * k_dim;
  const __mt_bfloat16* k_row = k + (size_t)k_head * k_dim;
  float* s = state + (size_t)head * v_dim * k_dim + (size_t)v_index * k_dim;

  float predicted = 0.0f;
  for (int i = 0; i < k_dim; ++i) {
    s[i] *= head_decay;
    predicted += s[i] * __bfloat162float(k_row[i]);
  }
  const float delta =
      (__bfloat162float(v[(size_t)head * v_dim + v_index]) - predicted) * head_beta;
  float readout = 0.0f;
  for (int i = 0; i < k_dim; ++i) {
    s[i] += delta * __bfloat162float(k_row[i]);
    readout += s[i] * __bfloat162float(q_row[i]);
  }
  out[(size_t)head * v_dim + v_index] =
      __float2bfloat16(readout / sqrtf((float)k_dim));
}

// ── GDN: decay & beta (single token) ──────────────────────────────────────
//
// a, b, a_log, dt_bias [heads] BF16 -> decay, beta [heads] F32
// gdn_ops.cu:226-229: decay = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b)
__global__ void qwen38_gdn_decay_beta_step_kernel(
    const __mt_bfloat16* a, const __mt_bfloat16* b, const __mt_bfloat16* a_log,
    const __mt_bfloat16* dt_bias, float* decay, float* beta, int heads) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= heads) return;
  const float shifted = __bfloat162float(a[h]) + __bfloat162float(dt_bias[h]);
  decay[h] = -expf(__bfloat162float(a_log[h])) * qwen38_softplus(shifted);
  // sigmoid(b) retains the BF16 projection dtype before FP32 recurrence.
  beta[h] = __bfloat162float(__float2bfloat16(qwen38_sigmoid(__bfloat162float(b[h]))));
}

// Sequence variant: a, b [tokens, heads] BF16 (batch-first rows) ->
// decay, beta [tokens, heads] F32.
template<bool RoundBeta>
__global__ void qwen38_gdn_decay_beta_sequence_kernel(
    const __mt_bfloat16* a, const __mt_bfloat16* b, const __mt_bfloat16* a_log,
    const __mt_bfloat16* dt_bias, float* decay, float* beta, int tokens,
    int heads, int stride) {
  for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       index < (long long)tokens * heads; index += (long long)gridDim.x * blockDim.x) {
    const int h = index % heads;
    const long long source = (index / heads) * stride + h;
    const float shifted =
        __bfloat162float(a[source]) + __bfloat162float(dt_bias[h]);
    if constexpr (RoundBeta) {
      decay[index] = -expf(__bfloat162float(a_log[h])) * qwen38_softplus(shifted);
      beta[index] = __bfloat162float(__float2bfloat16(qwen38_sigmoid(__bfloat162float(b[source]))));
    } else {
      // vLLM Triton fused_gdn_gating: exp lowers to exp2, but log stays log.
      // log1p and log2(x)*ln(2) have different FP32 rounding.
      const float sp=shifted<=20.f ? logf(1.f+exp2f(shifted*1.4426950408889634f)) : shifted;
      decay[index]=-exp2f(__bfloat162float(a_log[h])*1.4426950408889634f)*sp;
      beta[index]=1.f/(1.f+exp2f(-__bfloat162float(b[source])*1.4426950408889634f));
    }
  }
}

// ── GDN: causal conv, whole sequence ──────────────────────────────────────
//
// input  [tokens, channels] BF16 (batch-first)
// weight [channels, width]  BF16 (HF conv1d [C, 1, W] viewed as [C, W])
// out    [tokens, channels] BF16
// Zero left-padding: out[t][c] = silu(sum_i w[c][i] * x[t - W + 1 + i][c]).
// The shift-register semantics are the causal_conv_window test's rotate_left.
__global__ void qwen38_gdn_causal_conv_forward_kernel(
    const __mt_bfloat16* input, const __mt_bfloat16* weight, __mt_bfloat16* out,
    int tokens, int channels, int width) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float w[8];
  for (int i = 0; i < width && i < 8; ++i)
    w[i] = __bfloat162float(weight[(size_t)c * width + i]);
  for (int t = 0; t < tokens; ++t) {
    float acc = 0.0f;
    for (int i = 0; i < width && i < 8; ++i) {
      const int src = t - width + 1 + i;
      if (src >= 0) acc += w[i] * __bfloat162float(input[(size_t)src * channels + c]);
    }
    out[(size_t)t * channels + c] = __float2bfloat16(qwen38_silu_bf16(__bfloat162float(__float2bfloat16(acc))));
  }
}

// Decode variant: window [channels, width] F32 is the rolling state
// (rotate_left shift register); advances it in place with the new token and
// writes the gated output for this token only.
template<bool VllmActivation=false, bool RoundProducts=false>
__global__ void qwen38_gdn_causal_conv_step_kernel(
    float* window, const __mt_bfloat16* input, const __mt_bfloat16* weight,
    __mt_bfloat16* out, int channels, int width) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float* w_row = window + (size_t)c * width;
  for (int i = 0; i < width - 1; ++i) w_row[i] = w_row[i + 1];
  w_row[width - 1] = __bfloat162float(input[c]);
  float acc = 0.0f;
  for (int i = 0; i < width; ++i) {
    const float product=w_row[i] * __bfloat162float(weight[(size_t)c * width + i]);
    if constexpr(RoundProducts)acc+=__bfloat162float(__float2bfloat16(product));
    else acc+=product;
  }
  if constexpr(VllmActivation)out[c]=__float2bfloat16(acc/(1.f+exp2f(-acc*1.4426950408889634f)));
  else out[c] = __float2bfloat16(qwen38_silu_bf16(__bfloat162float(__float2bfloat16(acc))));
}

// ── GDN: per-head L2 normalization, in place ──────────────────────────────
__global__ void qwen38_gdn_l2_warp_kernel(__mt_bfloat16* data,int heads,float eps) {
 const int head=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 const int lane=threadIdx.x&31;
 if(head>=heads)return;
 auto* row=data+(size_t)head*128;
 float sum=0.f;
 for(int d=lane;d<128;d+=32){float v=__bfloat162float(row[d]);sum+=__bfloat162float(__float2bfloat16(v*v));}
 sum=warp_sum(sum);
 float rounded=__bfloat162float(__float2bfloat16(sum));
 float denom=__bfloat162float(__float2bfloat16(rounded+eps));
 float inverse=__shfl_sync(0xffffffffu,__bfloat162float(__float2bfloat16(rsqrtf(denom))),0);
 for(int d=lane;d<128;d+=32)row[d]=__float2bfloat16(__bfloat162float(row[d])*inverse);
}

__global__ void qwen38_gdn_l2_normalize_heads_kernel(__mt_bfloat16* data,
                                                     int heads, int head_dim,
                                                     float eps) {
  const int head = blockIdx.x;
  __mt_bfloat16* row = data + (size_t)head * head_dim;
  __shared__ float per_thread[1024];
  __shared__ float inverse;
  float square_sum = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float value = __bfloat162float(row[d]);
    square_sum += __bfloat162float(__float2bfloat16(value * value));
  }
  per_thread[threadIdx.x] = square_sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int t = 0; t < blockDim.x; ++t) sum += per_thread[t];
    // BF16 tensor stages in HF l2norm: square -> sum -> add eps -> rsqrt.
    const float rounded_sum = __bfloat162float(__float2bfloat16(sum));
    const float denominator = __bfloat162float(__float2bfloat16(rounded_sum + eps));
    inverse = __bfloat162float(__float2bfloat16(rsqrtf(denominator)));
  }
  __syncthreads();
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    row[d] = __float2bfloat16(__bfloat162float(row[d]) * inverse);
}

// ── trivial vector kernels ────────────────────────────────────────────────

// dst[i] += src[i] over numel BF16 elements (residual accumulate).
__global__ void qwen38_add_into_kernel(__mt_bfloat16* dst, const __mt_bfloat16* src,
                                       long long numel) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < numel; i += (long long)gridDim.x * blockDim.x) {
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
  }
}

// Fused q|gate projection split: fused [rows, 2 * cols] BF16 ->
// q [rows, cols], gate [rows, cols]. The gate occupies the SECOND half of
// each row (matches the CUDA split_query_and_gate contract: q_proj width is
// 2 * HEADS * HEAD_DIM = q then gate).
__global__ void qwen38_split_query_gate_256_kernel(const __mt_bfloat16* fused,
 __mt_bfloat16* q,__mt_bfloat16* gate) {
 const size_t source=(size_t)blockIdx.x*512+threadIdx.x;
 const size_t target=(size_t)blockIdx.x*256+threadIdx.x;
 q[target]=fused[source];gate[target]=fused[source+256];
}

__global__ void qwen38_split_query_and_gate_kernel(const __mt_bfloat16* fused,
                                                   __mt_bfloat16* q,
                                                   __mt_bfloat16* gate,
                                                   long long rows, long long cols) {
  const long long numel = rows * cols;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < numel; i += (long long)gridDim.x * blockDim.x) {
    const long long row = i / cols;
    const long long col = i % cols;
    q[i] = fused[row * 2 * cols + col];
    gate[i] = fused[row * 2 * cols + cols + col];
  }
}

// out[i] *= sigmoid(gate[i]) over numel BF16 elements.
__global__ void qwen38_apply_output_gate_kernel(__mt_bfloat16* out,
                                                const __mt_bfloat16* gate,
                                                long long numel) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < numel; i += (long long)gridDim.x * blockDim.x) {
    const float sigmoid = __bfloat162float(__float2bfloat16(
        qwen38_sigmoid(__bfloat162float(gate[i]))));
    out[i] = __float2bfloat16(__bfloat162float(out[i]) * sigmoid);
  }
}


// ── qwen38 sectioned mRoPE ────────────────────────────────────────────────
//
// data [tokens, heads, head_dim] BF16 in place; positions [tokens, 3] I32.
// Half-split pairing (element i with i + rotary_dim/2; the ABI name's
// "interleaved" refers to the AXES, not element pairing). Axes cycle
// T/H/W round-robin over pairs within the section budgets — the Qwen3.5
// convention checked by qwen38_attention.rs::partial_mrope_selects_qwen35_
// interleaved_axes: pair%3==1 && pair < 3*section_h -> H (axis 1);
// pair%3==2 && pair < 3*section_w -> W (axis 2); else T (axis 0).
__global__ void qwen38_rope_kernel(__mt_bfloat16* data, const int* positions,
                                   int heads, int head_dim, int rotary_dim,
                                   float theta, int section_h, int section_w) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int half = rotary_dim / 2;
  const int pair = threadIdx.x;
  if (pair >= half) return;
  const float freq = powf(theta, -2.0f * (float)pair / (float)rotary_dim);
  int axis = 0;
  if (pair % 3 == 1 && pair < section_h * 3) axis = 1;
  else if (pair % 3 == 2 && pair < section_w * 3) axis = 2;
  const float angle = (float)positions[t * 3 + axis] * freq;
  // HF BF16 RoPE materializes coefficients and products before addition.
  const float ca = __bfloat162float(__float2bfloat16(cosf(angle)));
  const float sa = __bfloat162float(__float2bfloat16(sinf(angle)));
  __mt_bfloat16* row = data + ((size_t)t * heads + h) * head_dim;
  const float low = __bfloat162float(row[pair]);
  const float high = __bfloat162float(row[pair + half]);
  const float lc = __bfloat162float(__float2bfloat16(low * ca));
  const float hs = __bfloat162float(__float2bfloat16(high * sa));
  const float hc = __bfloat162float(__float2bfloat16(high * ca));
  const float ls = __bfloat162float(__float2bfloat16(low * sa));
  row[pair] = __float2bfloat16(lc - hs);
  row[pair + half] = __float2bfloat16(hc + ls);
}

// Device argmax over one BF16 row. Non-finite values are rejected by writing
// -1; equal finite values retain the lowest index, matching HF/PyTorch argmax.
__global__ void qwen38_argmax_bf16_kernel(const __mt_bfloat16* values, int count,
                                          int* output) {
  __shared__ float best_value[256];
  __shared__ int best_index[256];
  __shared__ int saw_nonfinite;
  if (threadIdx.x == 0) saw_nonfinite = 0;
  __syncthreads();
  float value = -INFINITY;
  int index = count;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    float candidate = __bfloat162float(values[i]);
    if (!isfinite(candidate)) atomicExch(&saw_nonfinite, 1);
    if (isfinite(candidate) && (candidate > value ||
        (candidate == value && i < index))) {
      value = candidate;
      index = i;
    }
  }
  best_value[threadIdx.x] = value;
  best_index[threadIdx.x] = index;
  __syncthreads();
  if (threadIdx.x == 0) {
    float best = -INFINITY;
    int winner = count;
    for (int i = 0; i < blockDim.x; ++i) {
      if (best_index[i] < count && (best_value[i] > best ||
          (best_value[i] == best && best_index[i] < winner))) {
        best = best_value[i];
        winner = best_index[i];
      }
    }
    *output = saw_nonfinite ? -1 : winner;
  }
}

extern "C" musaError_t apxinf_musa_qwen38_argmax_bf16(
    const void* values, int count, void* output, musaStream_t stream) {
  if (!values || !output || count <= 0) return musaErrorInvalidValue;
  qwen38_argmax_bf16_kernel<<<1, 256, 0, stream>>>(
      static_cast<const __mt_bfloat16*>(values), count,
      static_cast<int*>(output));
  return musaGetLastError();
}

struct Qwen38RankedLogit {
  float value;
  int token;
};

constexpr int QWEN38_SAMPLE_THREADS = 256;
constexpr int QWEN38_SAMPLE_TILE = 1024;
constexpr int QWEN38_SAMPLE_MAX_K = 32;

__device__ bool qwen38_ranks_before(Qwen38RankedLogit left, Qwen38RankedLogit right) {
  if (left.token < 0) return false;
  if (right.token < 0 || left.value > right.value) return true;
  if (left.value != right.value) return false;
  if (left.value == 0.0f && signbit(left.value) != signbit(right.value))
    return !signbit(left.value);
  return left.token < right.token;
}

__device__ Qwen38RankedLogit qwen38_next_rank(
    const __mt_bfloat16* logits, const Qwen38RankedLogit* candidates,
    int start, int end, float temperature, Qwen38RankedLogit upper) {
  Qwen38RankedLogit best{-INFINITY, -1};
  for (int index = start + threadIdx.x; index < end; index += blockDim.x) {
    Qwen38RankedLogit current;
    if (logits) {
      float value = __bfloat162float(logits[index]);
      if (isnan(value) || value == -INFINITY) continue;
      if (value == INFINITY) value = __int_as_float(0x7f7fffff);
      current = {value / temperature, index};
    } else {
      current = candidates[index];
    }
    if ((upper.token < 0 || qwen38_ranks_before(upper, current)) &&
        qwen38_ranks_before(current, best)) best = current;
  }
  return best;
}

__device__ void qwen38_rank_tile(
    const __mt_bfloat16* logits, const Qwen38RankedLogit* candidates,
    int start, int end, float temperature, int top_k,
    Qwen38RankedLogit* ranked, Qwen38RankedLogit* reduce) {
  auto next = qwen38_next_rank(logits, candidates, start, end, temperature, {-INFINITY, -1});
  for (int rank = 0; rank < top_k; ++rank) {
    reduce[threadIdx.x] = next;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (threadIdx.x < stride && qwen38_ranks_before(reduce[threadIdx.x + stride], reduce[threadIdx.x]))
        reduce[threadIdx.x] = reduce[threadIdx.x + stride];
      __syncthreads();
    }
    auto winner = reduce[0];
    if (threadIdx.x == 0) ranked[rank] = winner;
    __syncthreads();
    if (winner.token >= 0 && next.token == winner.token)
      next = qwen38_next_rank(logits, candidates, start, end, temperature, winner);
  }
}

__global__ void qwen38_sample_tiles(const __mt_bfloat16* logits, int count,
                                    float temperature, int top_k, Qwen38RankedLogit* output) {
  __shared__ Qwen38RankedLogit reduce[QWEN38_SAMPLE_THREADS];
  const int start = blockIdx.x * QWEN38_SAMPLE_TILE;
  qwen38_rank_tile(logits, nullptr, start, start + min(count - start, QWEN38_SAMPLE_TILE),
                   temperature, top_k, output + blockIdx.x * top_k, reduce);
}

__global__ void qwen38_sample_top_p(const Qwen38RankedLogit* candidates, int count,
                                    int top_k, float top_p, float draw, int* output) {
  __shared__ Qwen38RankedLogit reduce[QWEN38_SAMPLE_THREADS];
  __shared__ Qwen38RankedLogit ranked[QWEN38_SAMPLE_MAX_K];
  qwen38_rank_tile(nullptr, candidates, 0, count, 1.0f, top_k, ranked, reduce);
  if (threadIdx.x != 0) return;
  output[0] = -1;
  if (ranked[0].token < 0 || !isfinite(ranked[0].value)) return;
  float weights[QWEN38_SAMPLE_MAX_K];
  float total = 0.0f;
  int valid = 0;
  while (valid < top_k && ranked[valid].token >= 0) {
    weights[valid] = expf(ranked[valid].value - ranked[0].value);
    total += weights[valid++];
  }
  float retained = 0.0f;
  int nucleus = 0;
  const float cutoff = top_p * total;
  do {
    retained += weights[nucleus++];
  } while (nucleus < valid && retained < cutoff);
  const float target = draw * retained;
  float cumulative = 0.0f;
  int selected = 0;
  while (selected + 1 < nucleus) {
    cumulative += weights[selected];
    if (target < cumulative) break;
    ++selected;
  }
  output[0] = ranked[selected].token;
  output[1] = __float_as_int(logf(weights[selected] / retained));
}

extern "C" musaError_t apxinf_musa_qwen38_sample_bf16(
    const void* values, int count, float temperature, int top_k,
    float top_p, float draw, void* scratch, void* output, musaStream_t stream) {
  if (!values || !scratch || !output || count <= 0 || top_k <= 0 ||
      top_k > QWEN38_SAMPLE_MAX_K || top_k > count) return musaErrorInvalidValue;
  const int tiles = (count - 1) / QWEN38_SAMPLE_TILE + 1;
  auto* candidates = static_cast<Qwen38RankedLogit*>(scratch);
  qwen38_sample_tiles<<<tiles, QWEN38_SAMPLE_THREADS, 0, stream>>>(
      static_cast<const __mt_bfloat16*>(values), count, temperature, top_k, candidates);
  const auto status = musaGetLastError();
  if (status != musaSuccess) return status;
  qwen38_sample_top_p<<<1, QWEN38_SAMPLE_THREADS, 0, stream>>>(
      candidates, tiles * top_k, top_k, top_p, draw, static_cast<int*>(output));
  return musaGetLastError();
}

// HF Qwen RMSNorm: form (1 + raw offset) in F32, round only final output.
__global__ void qwen38_offset_rms_kernel(const __mt_bfloat16* x,
 const __mt_bfloat16* weight, __mt_bfloat16* out, int cols, float eps) {
 __shared__ float partial[256];
 const int row=blockIdx.x;
 float sum=0.f;
 for(int c=threadIdx.x;c<cols;c+=blockDim.x){float v=__bfloat162float(x[(size_t)row*cols+c]);sum+=v*v;}
 const float total=block_sum_parallel_unsafe(sum,partial);
 const float inverse=rsqrtf(total/cols+eps);
 for(int c=threadIdx.x;c<cols;c+=blockDim.x){size_t i=(size_t)row*cols+c;out[i]=__float2bfloat16(__bfloat162float(x[i])*inverse*(1.f+__bfloat162float(weight[c])));}
}

// Cache the fixed hidden row across reduction, preserving the generic
// 256-thread accumulation order exactly.
template<int Cols>
__global__ void qwen38_offset_rms_cached_kernel(
    const __mt_bfloat16* x,const __mt_bfloat16* weight,__mt_bfloat16* out,
    int rows,float eps) {
  constexpr int Threads=256;
  constexpr int Items=Cols/Threads;
  __shared__ float sums[Threads];
  const size_t row=(size_t)blockIdx.x*Cols;
  float values[Items],sum=0.f;
  #pragma unroll
  for(int i=0;i<Items;++i) {
    const float value=__bfloat162float(x[row+threadIdx.x+i*Threads]);
    values[i]=value;sum+=value*value;
  }
  const float inverse=rsqrtf(block_sum_parallel_unsafe(sum,sums)/Cols+eps);
  #pragma unroll
  for(int i=0;i<Items;++i) {
    const int col=threadIdx.x+i*Threads;
    out[row+col]=__float2bfloat16(values[i]*inverse*(1.f+__bfloat162float(weight[col])));
  }
}

// A 32-lane shuffle group owns each small head. The tail predicate removes
// complete groups, so all participating lanes reach the shuffle collectives.
template<bool Gated>
__global__ void qwen38_rms_warp_kernel(const __mt_bfloat16* x,const __mt_bfloat16* w,
 const __mt_bfloat16* z,__mt_bfloat16* out,int rows,int cols,float eps) {
 const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 const int lane=threadIdx.x&31;
 if(row>=rows)return;
 const size_t base=(size_t)row*cols;
 float sum=0.f;
 for(int c=lane;c<cols;c+=32){float v=__bfloat162float(x[base+c]);sum+=v*v;}
 sum=warp_sum(sum);
 const float inverse=__shfl_sync(0xffffffffu,rsqrtf(sum/cols+eps),0);
 for(int c=lane;c<cols;c+=32){
   const float normalized=__bfloat162float(x[base+c])*inverse;
   if constexpr(Gated){
     const float n=__bfloat162float(__float2bfloat16(normalized));
     const float weighted=__bfloat162float(__float2bfloat16(n*__bfloat162float(w[c])));
     const float gate=__bfloat162float(z[base+c]);
     out[base+c]=__float2bfloat16(weighted*(gate/(1.f+expf(-gate))));
   }else out[base+c]=__float2bfloat16(normalized*(1.f+__bfloat162float(w[c])));
 }
}

template<bool Fp32> __device__ __forceinline__ float qwen38_swiglu_product(float gate,float up) {
  if constexpr(Fp32)return (gate/(1.f+expf(-gate)))*up;
  else return qwen38_silu_bf16(gate)*up;
}
// Contiguous separate GEMMs need no row/column division. Keep the exact HF
// BF16 SiLU rounding point used by the strided packed variant below.
// Eight BF16 elements per thread keep large activations in wide memory
// transactions. Inputs are consumed once; MP31 can bypass the small SLC.
struct __align__(16) Qwen38Bf16x8 { __mt_bfloat16 value[8]; };
__device__ __forceinline__ Qwen38Bf16x8 qwen38_load_bf16x8(const __mt_bfloat16* source) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310
  Qwen38Bf16x8 result;
  asm volatile("LSU.LD.B128 %0, %1, _, 16, 1, 1, inner_persist=0, outer_persist=2, chrnt=l2_l3, slc=byp, persist=0, stride_add_first=0" : "=R"(result) : "R"(source));
  return result;
#else
  return *reinterpret_cast<const Qwen38Bf16x8*>(source);
#endif
}
template<bool Fp32=false>
__global__ void qwen38_swiglu_vec8_bf16_kernel(
    const __mt_bfloat16* gate,const __mt_bfloat16* up,__mt_bfloat16* out,long long vectors) {
  const long long vector=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  if(vector>=vectors)return;
  const auto gates=qwen38_load_bf16x8(gate+vector*8);
  const auto ups=qwen38_load_bf16x8(up+vector*8);
  Qwen38Bf16x8 result;
  #pragma unroll
  for(int i=0;i<8;++i) {
    const float g=__bfloat162float(gates.value[i]);
    result.value[i]=__float2bfloat16(qwen38_swiglu_product<Fp32>(g,__bfloat162float(ups.value[i])));
  }
  *reinterpret_cast<Qwen38Bf16x8*>(out+vector*8)=result;
}

template<bool Fp32=false>
__global__ void qwen38_swiglu_flat_bf16_kernel(const __mt_bfloat16* gate,
 const __mt_bfloat16* up,__mt_bfloat16* out,long long elements) {
 const long long idx=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
 if(idx>=elements)return;
 const float g=__bfloat162float(gate[idx]);
 const float u=__bfloat162float(up[idx]);
 out[idx]=__float2bfloat16(qwen38_swiglu_product<Fp32>(g,u));
}

// HF eager gated RMSNorm cast points: norm -> BF16, weight product ->
// BF16, multiply by F32 SiLU(z), final BF16 output.
__global__ void qwen38_gated_rms_kernel(const __mt_bfloat16* x,
 const __mt_bfloat16* w,const __mt_bfloat16* z,__mt_bfloat16* out,int cols,float eps) {
 __shared__ float partial[256]; __shared__ float inverse;
 size_t base=(size_t)blockIdx.x*cols;float sum=0.f;
 for(int c=threadIdx.x;c<cols;c+=blockDim.x){float v=__bfloat162float(x[base+c]);sum+=v*v;}
 partial[threadIdx.x]=sum;__syncthreads();
 if(threadIdx.x==0){float total=0.f;for(int i=0;i<blockDim.x;i++)total+=partial[i];inverse=rsqrtf(total/cols+eps);}
 __syncthreads();
 for(int c=threadIdx.x;c<cols;c+=blockDim.x){
 float n=__bfloat162float(__float2bfloat16(__bfloat162float(x[base+c])*inverse));
 float weighted=__bfloat162float(__float2bfloat16(n*__bfloat162float(w[c])));
 float gate=__bfloat162float(z[base+c]);
 out[base+c]=__float2bfloat16(weighted*(gate/(1.f+expf(-gate))));
 }
}

// HF eager SiLU materializes BF16 before the multiply by up.
template<bool Fp32=false>
__global__ void qwen38_swiglu_rounded_bf16_kernel(
    const __mt_bfloat16* input, const __mt_bfloat16* up_input,
    __mt_bfloat16* output, int rows, int cols, long long stride) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<long long>(rows) * cols) return;
  const long long row = index / cols;
  const int col = index % cols;
  const long long base = row * stride;
  const float gate = __bfloat162float(input[base + col]);
  const float up = __bfloat162float(up_input[base + col]);
  output[index] = __float2bfloat16(qwen38_swiglu_product<Fp32>(gate,up));
}

// Chunk convolution reads the old window without mutating it. Separate launch
// updates the window only after every output has consumed the old prefix.
__global__ void qwen38_gdn_conv_chunk4_tiled_kernel(
 const __mt_bfloat16* input,const __mt_bfloat16* weight,const float* window,
 __mt_bfloat16* output,int tokens,int channels) {
 const int c=blockIdx.x*blockDim.x+threadIdx.x;
 if(c>=channels)return;
 const int base=blockIdx.y*4;
 float a=base>=3?__bfloat162float(input[(size_t)(base-3)*channels+c]):window[(size_t)c*4+base+1];
 float b=base>=2?__bfloat162float(input[(size_t)(base-2)*channels+c]):window[(size_t)c*4+base+2];
 float d=base>=1?__bfloat162float(input[(size_t)(base-1)*channels+c]):window[(size_t)c*4+base+3];
 const float w0=__bfloat162float(weight[(size_t)c*4]);
 const float w1=__bfloat162float(weight[(size_t)c*4+1]);
 const float w2=__bfloat162float(weight[(size_t)c*4+2]);
 const float w3=__bfloat162float(weight[(size_t)c*4+3]);
 #pragma unroll
 for(int i=0;i<4;i++) {
   const int t=base+i;
   if(t>=tokens)break;
   const float e=__bfloat162float(input[(size_t)t*channels+c]);
   float acc=0.f;
   acc+=a*w0;acc+=b*w1;acc+=d*w2;acc+=e*w3;
   output[(size_t)t*channels+c]=__float2bfloat16(qwen38_silu_bf16(__bfloat162float(__float2bfloat16(acc))));
   a=b;b=d;d=e;
 }
}

__global__ void qwen38_gdn_conv_chunk_kernel(
    const __mt_bfloat16* input, const __mt_bfloat16* weight,
    const float* window, __mt_bfloat16* output, int tokens, int channels, int width) {
  for (size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < (size_t)tokens * channels; index += (size_t)gridDim.x * blockDim.x) {
    const int t = index / channels, c = index % channels;
    float acc = 0.0f;
    for (int j = 0; j < width; ++j) {
      const int src = t - width + 1 + j;
      const float value = src < 0 ? window[(size_t)c * width + width + src]
          : __bfloat162float(input[(size_t)src * channels + c]);
      acc += value * __bfloat162float(weight[(size_t)c * width + j]);
    }
    output[index] = __float2bfloat16(qwen38_silu_bf16(__bfloat162float(__float2bfloat16(acc))));
  }
}
__global__ void qwen38_gdn_conv_chunk_state_kernel(
    const __mt_bfloat16* input, float* window, int tokens, int channels, int width) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  // Increasing j preserves source values when fewer than width tokens arrive.
  for (int j = 0; j < width; ++j) {
    const int src = tokens - width + j;
    window[(size_t)c * width + j] = src < 0
        ? window[(size_t)c * width + width + src]
        : __bfloat162float(input[(size_t)src * channels + c]);
  }
}
__global__ void qwen38_gdn_split_sequence_tiled_kernel(const __mt_bfloat16* input,
 __mt_bfloat16* q,__mt_bfloat16* k,__mt_bfloat16* v) {
 const int c=blockIdx.x*256+threadIdx.x;
 const size_t t=blockIdx.y;
 const auto value=input[t*10240+c];
 if(c<2048)q[t*2048+c]=value;
 else if(c<4096)k[t*2048+c-2048]=value;
 else v[t*6144+c-4096]=value;
}

__global__ void qwen38_gdn_split_sequence_kernel(
    const __mt_bfloat16* input, __mt_bfloat16* q, __mt_bfloat16* k,
    __mt_bfloat16* v, int tokens) {
  for (size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < (size_t)tokens * 10240; index += (size_t)gridDim.x * blockDim.x) {
    const int t = index / 10240, c = index % 10240;
    if (c < 2048) q[(size_t)t * 2048 + c] = input[index];
    else if (c < 4096) k[(size_t)t * 2048 + c - 2048] = input[index];
    else v[(size_t)t * 6144 + c - 4096] = input[index];
  }
}

__global__ void qwen38_gdn_mate_step_kernel(
    float* state, const __mt_bfloat16* q, const __mt_bfloat16* k,
    const __mt_bfloat16* v, const float* a_log, const __mt_bfloat16* a,
    const float* dt_bias, const __mt_bfloat16* b, __mt_bfloat16* out,
    int v_heads, int k_heads, int v_dim, int k_dim) {
  const int head=blockIdx.x, row=threadIdx.x; if(row>=v_dim)return;
  const int kh=head/(v_heads/k_heads);
  const float x=__bfloat162float(a[head])+dt_bias[head];
  const float bx=1.0f*x;
  const float sp=(bx>20.0f)?x:log1pf(expf(bx));
  const float alpha=expf(-expf(a_log[head])*sp);
  const float beta=1.0f/(1.0f+expf(-__bfloat162float(b[head])));
  float* h=state+(size_t)head*v_dim*k_dim+(size_t)row*k_dim;
  const __mt_bfloat16* kr=k+(size_t)kh*k_dim; const __mt_bfloat16* qr=q+(size_t)kh*k_dim;
  float hk=0.0f,hq=0.0f,kq=0.0f;
  for(int i=0;i<k_dim;i++){float kk=__bfloat162float(kr[i]),qq=__bfloat162float(qr[i]),hh=h[i]; hk+=hh*kk; hq+=hh*qq; kq+=kk*qq;}
  float vnew=(__bfloat162float(v[(size_t)head*v_dim+row])-hk*alpha)*beta;
  for(int i=0;i<k_dim;i++) h[i]=h[i]*alpha+__bfloat162float(kr[i])*vnew;
  out[(size_t)head*v_dim+row]=__float2bfloat16((hq*alpha+kq*vnew)/sqrtf((float)k_dim));
}

// One 32-lane group per Q/K head; the same threads copy V. This removes
// separate split and normalization passes without changing BF16 rounding.
__global__ void qwen38_gdn_split_normalize_sequence_kernel(
 const __mt_bfloat16* input,__mt_bfloat16* query,__mt_bfloat16* key,
 __mt_bfloat16* value,int tokens,float eps) {
 const int lane=threadIdx.x%32,head=blockIdx.x*8+threadIdx.x/32;
 const int token=head/32,within=head%32;
 const size_t base=(size_t)token*10240+within*128;
 float values[4],sum=0.f;
 #pragma unroll
 for(int i=0;i<4;++i) {
  const float x=__bfloat162float(input[base+lane+i*32]);values[i]=x;
  sum+=__bfloat162float(__float2bfloat16(x*x));
 }
 sum=warp_sum(sum);
 const float rounded=__bfloat162float(__float2bfloat16(sum));
 const float denom=__bfloat162float(__float2bfloat16(rounded+eps));
 const float inverse=__shfl_sync(0xffffffffu,__bfloat162float(__float2bfloat16(rsqrtf(denom))),0);
 auto* out=(within<16?query:key)+((size_t)token*16+within%16)*128;
 #pragma unroll
 for(int i=0;i<4;++i)out[lane+i*32]=__float2bfloat16(values[i]*inverse);
 const int local=(blockIdx.x%4)*256+threadIdx.x;
 #pragma unroll
 for(int i=0;i<6;++i) {
  const int channel=local+i*1024;
  value[(size_t)token*6144+channel]=input[(size_t)token*10240+4096+channel];
 }
}

template<bool SplitNormalize, bool MateNormalize=false, bool VllmActivation=false>
__global__ void qwen38_gdn_conv_chunk4_vec8_kernel(const __mt_bfloat16* input,const __mt_bfloat16* weight,
 const float* window,__mt_bfloat16* output,int tokens,int channels,
 __mt_bfloat16* query,__mt_bfloat16* key,__mt_bfloat16* value,float eps){
 __shared__ float mate_values[MateNormalize ? 1024 : 1];
 int channel=(blockIdx.x*blockDim.x+threadIdx.x)*8;
 if(channel>=channels)return;
 int start=blockIdx.y*8;
 Qwen38Bf16x8 packed_weights[4];
 #pragma unroll
 for(int i=0;i<4;++i)packed_weights[i]=*reinterpret_cast<const Qwen38Bf16x8*>(weight+(size_t)channel*4+i*8);
 float w[4][8],history[3][8];
 #pragma unroll
 for(int h=0;h<4;++h){
  #pragma unroll
  for(int j=0;j<8;++j)w[h][j]=__bfloat162float(packed_weights[(j*4+h)/8].value[(j*4+h)%8]);
 }
 #pragma unroll
 for(int h=0;h<3;++h){
  int source=start+h-3;
  if(source>=0){
   auto row=qwen38_load_bf16x8(input+(size_t)source*channels+channel);
   #pragma unroll
   for(int j=0;j<8;++j)history[h][j]=__bfloat162float(row.value[j]);
  }else{
   #pragma unroll
   for(int j=0;j<8;++j)history[h][j]=window[(size_t)(channel+j)*4+(source+4)];
  }
 }
 #pragma unroll
 for(int t=0;t<8;++t){
  int token=start+t;
  if(token<tokens){
   auto current=qwen38_load_bf16x8(input+(size_t)token*channels+channel);
   Qwen38Bf16x8 result;
   #pragma unroll
   for(int j=0;j<8;++j){
    float x=__bfloat162float(current.value[j]);
    float sum=0.f;
    #pragma unroll
    for(int h=0;h<3;++h)sum+=history[h][j]*w[h][j];
    sum+=x*w[3][j];
    if constexpr(VllmActivation)result.value[j]=__float2bfloat16(sum/(1.f+exp2f(-sum*1.4426950408889634f)));
    else {float rounded=__bfloat162float(__float2bfloat16(sum));
    result.value[j]=__float2bfloat16(qwen38_silu_bf16(rounded));}
    history[0][j]=history[1][j];history[1][j]=history[2][j];history[2][j]=x;
   }
   if constexpr (SplitNormalize) {
    if(channel<4096) {
     if constexpr (MateNormalize) {
      #pragma unroll
      for(int j=0;j<8;++j)mate_values[threadIdx.x*8+j]=__bfloat162float(result.value[j]);
      __syncwarp();
      const int local=threadIdx.x&15;
      float sum=0.f;
      if(local<4) {
       const int base=(threadIdx.x&~15)*8;
       #pragma unroll
       for(int i=0;i<32;++i) {
        float x=mate_values[base+local*32+i];sum+=x*x;
       }
      }
      // All lanes participate; lane zero of each group reproduces MATE's
      // four-lane FP32 reduction. Only the final normalized value is BF16.
      sum+=__shfl_down_sync(0xffffffffu,sum,2);
      sum+=__shfl_down_sync(0xffffffffu,sum,1);
      float inverse=rsqrtf(sum+eps);
      inverse=__shfl_sync(0xffffffffu,inverse,(threadIdx.x&31)&16);
      __syncwarp();
      #pragma unroll
      for(int j=0;j<8;++j)result.value[j]=__float2bfloat16(__bfloat162float(result.value[j])*inverse);
     }else {
     // Emulate the original 32-lane, four-values-per-lane sum exactly.
     // Each physical 16-lane group owns eight adjacent channels per lane.
     // Gather paired BF16 squares into two virtual lanes before reducing.
     Qwen38Bf16x8 squared;
     #pragma unroll
     for(int j=0;j<8;++j) {float x=__bfloat162float(result.value[j]);squared.value[j]=__float2bfloat16(x*x);}
     const int local=threadIdx.x&15,head_base=(threadIdx.x&31)&16;
     float fast_sum=0.f;
     #pragma unroll
     for(int j=0;j<8;++j)fast_sum+=__bfloat162float(squared.value[j]);
     #pragma unroll
     for(int offset=8;offset>0;offset/=2)fast_sum+=__shfl_xor_sync(0xffffffffu,fast_sum,offset);
     fast_sum=__shfl_sync(0xffffffffu,fast_sum,head_base);
     // Both trees add the same 128 nonnegative BF16 squares. Their
     // forward-error bounds have depths 11 and 8: less than 20 FP32
     // ulps apart. A conservative 128-ulp guard around each BF16
     // rounding midpoint therefore retains identical BF16 sums.
     unsigned low=__float_as_uint(fast_sum)&0xffffu;
     int repair=low>=0x7f80u&&low<=0x8080u;
     repair|=__shfl_xor_sync(0xffffffffu,repair,16);
     float inverse=0.f;
     if(repair) {
      const uint4 square_bits=*reinterpret_cast<const uint4*>(&squared);
     float even=0.f,odd=0.f;
     #pragma unroll
     for(int j=0;j<4;++j) {
      int source=head_base+(local>>2)+j*4;
      unsigned p0=__shfl_sync(0xffffffffu,square_bits.x,source);
      unsigned p1=__shfl_sync(0xffffffffu,square_bits.y,source);
      unsigned p2=__shfl_sync(0xffffffffu,square_bits.z,source);
      unsigned p3=__shfl_sync(0xffffffffu,square_bits.w,source);
      union {unsigned bits;__mt_bfloat16 value[2];} pair;
      pair.bits=(local&3)==0?p0:(local&3)==1?p1:(local&3)==2?p2:p3;
      even+=__bfloat162float(pair.value[0]);odd+=__bfloat162float(pair.value[1]);
     }
     #pragma unroll
     for(int offset=8;offset>0;offset/=2) {
      even+=__shfl_down_sync(0xffffffffu,even,offset,16);
      odd+=__shfl_down_sync(0xffffffffu,odd,offset,16);
     }
     if(local==0) {
      float rounded=__bfloat162float(__float2bfloat16(even+odd));
      float denom=__bfloat162float(__float2bfloat16(rounded+eps));
      inverse=__bfloat162float(__float2bfloat16(rsqrtf(denom)));
     }
     }else if(local==0) {
      float rounded=__bfloat162float(__float2bfloat16(fast_sum));
      float denom=__bfloat162float(__float2bfloat16(rounded+eps));
      inverse=__bfloat162float(__float2bfloat16(rsqrtf(denom)));
     }
     inverse=__shfl_sync(0xffffffffu,inverse,head_base);
     #pragma unroll
     for(int j=0;j<8;++j)result.value[j]=__float2bfloat16(__bfloat162float(result.value[j])*inverse);
     }
     auto* dest=(channel<2048?query:key)+(size_t)token*2048+channel%2048;
     *reinterpret_cast<Qwen38Bf16x8*>(dest)=result;
    }else {
     *reinterpret_cast<Qwen38Bf16x8*>(value+(size_t)token*6144+channel-4096)=result;
    }
   }else {
   *reinterpret_cast<Qwen38Bf16x8*>(output+(size_t)token*channels+channel)=result;
   }
  }
 }
}

__global__ void qwen38_positions_kernel(int* out, int start, int tokens) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t<tokens) {
    int position=start+t;
    out[3*t]=position; out[3*t+1]=position; out[3*t+2]=position;
  }
}

template<bool Fp32=false>
__global__ void qwen38_swiglu_packed_vec8_bf16_kernel(
 const __mt_bfloat16* input,__mt_bfloat16* out,long long vectors,int cols) {
 const long long vector=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(vector>=vectors)return;
 const long long row=vector/(cols/8),column=vector%(cols/8);
 const auto gates=qwen38_load_bf16x8(input+(row*cols*2+column*8));
 const auto ups=qwen38_load_bf16x8(input+(row*cols*2+cols+column*8));
 Qwen38Bf16x8 result;
 #pragma unroll
 for(int i=0;i<8;i++) {
  float g=__bfloat162float(gates.value[i]);
  result.value[i]=__float2bfloat16(qwen38_swiglu_product<Fp32>(g,__bfloat162float(ups.value[i])));
 }
 *reinterpret_cast<Qwen38Bf16x8*>(out+vector*8)=result;
}

// MATE GDN l2norm: four lanes per 128-value head, FP32 squares/sum/rsqrt,
// BF16 storage only. The sum order matches the TileLang vec_y=32 path.
__global__ void qwen38_gdn_l2_mate_kernel(__mt_bfloat16* data,int rows,float eps) {
 const int row=(blockIdx.x*blockDim.x+threadIdx.x)/4;
 const int lane=threadIdx.x&3;
 if(row>=rows)return;
 float values[32];float sum=0.f;
 #pragma unroll
 for(int i=0;i<32;++i){float x=__bfloat162float(data[(size_t)row*128+lane*32+i]);values[i]=x;sum+=x*x;}
 sum+=__shfl_down_sync(0xffffffffu,sum,2);
 sum+=__shfl_down_sync(0xffffffffu,sum,1);
 float inverse=rsqrtf(sum+eps);
 inverse=__shfl_sync(0xffffffffu,inverse,(threadIdx.x&31)&~3);
 #pragma unroll
 for(int i=0;i<32;++i)data[(size_t)row*128+lane*32+i]=__float2bfloat16(values[i]*inverse);
}
