#include <cmath>
#include <musa_bf16.h>
#include <musa_runtime.h>

namespace {
using bf16 = __mt_bfloat16;
__device__ float rounded(float value) { return __bfloat162float(__float2bfloat16(value)); }

// The upstream UMT5 uses eager, unscaled QK, additive per-head relative bias,
// and BF16 probabilities. Four warps cooperate over keys for each query/head.
__global__ void relative_attention(const bf16* q, const bf16* k, const bf16* v, const bf16* bias,
                                   bf16* out, int tokens) {
    __shared__ float scores[512];
    __shared__ float reduce[128];
    int h = blockIdx.x % 64, query = blockIdx.x / 64, tid = threadIdx.x;
    int lane = tid % 32;
    int qoff = (query * 64 + h) * 64 + lane;
    float q0 = __bfloat162float(q[qoff]), q1 = __bfloat162float(q[qoff + 32]);
    for (int j = tid / 32; j < tokens; j += 4) {
        int koff = (j * 64 + h) * 64 + lane;
        float dot = q0 * __bfloat162float(k[koff]) + q1 * __bfloat162float(k[koff + 32]);
        for (int step = 16; step; step /= 2)
            dot += __shfl_xor_sync(0xffffffffu, dot, step);
        if (lane == 0) {
            int distance = abs(j - query);
            int bucket =
                (j > query ? 16 : 0) +
                (distance < 8 ? distance
                              : min(15, 8 + int(logf(float(distance) / 8.f) * (8.f / logf(16.f)))));
            scores[j] = rounded(rounded(dot) + __bfloat162float(bias[bucket * 64 + h]));
        }
    }
    __syncthreads();
    float max_score = -INFINITY;
    for (int j = tid; j < tokens; j += 128)
        max_score = fmaxf(max_score, scores[j]);
    reduce[tid] = max_score;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
        if (tid < s)
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + s]);
        __syncthreads();
    }
    max_score = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int j = tid; j < tokens; j += 128) {
        scores[j] = expf(scores[j] - max_score);
        sum += scores[j];
    }
    reduce[tid] = sum;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
        if (tid < s)
            reduce[tid] += reduce[tid + s];
        __syncthreads();
    }
    for (int j = tid; j < tokens; j += 128)
        scores[j] = rounded(scores[j] / reduce[0]);
    __syncthreads();
    if (tid < 64) {
        float value = 0.f;
        for (int j = 0; j < tokens; j++)
            value += scores[j] * __bfloat162float(v[(j * 64 + h) * 64 + tid]);
        out[(query * 64 + h) * 64 + tid] = __float2bfloat16(value);
    }
}

// Wan's GELU is written in BF16 elementary operations, with a rounding at
// each addition and multiplication, followed by the gated feed-forward product.
__global__ void gelu_gate(const bf16* gate, const bf16* up, bf16* out, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    float x = __bfloat162float(gate[i]);
    float x3 = rounded(x * x * x);
    float inner = rounded(0.7978845608028654f * rounded(x + rounded(0.044715f * x3)));
    float gelu = rounded(rounded(0.5f * x) * rounded(1.f + rounded(tanhf(inner))));
    out[i] = __float2bfloat16(gelu * __bfloat162float(up[i]));
}
} // namespace

extern "C" int apxinf_umt5_attention(const bf16* q, const bf16* k, const bf16* v, const bf16* bias,
                                     bf16* out, int tokens, musaStream_t stream) {
    relative_attention<<<tokens * 64, 128, 0, stream>>>(q, k, v, bias, out, tokens);
    return musaGetLastError();
}
extern "C" int apxinf_umt5_gelu_gate(const bf16* gate, const bf16* up, bf16* out, int size,
                                     musaStream_t stream) {
    gelu_gate<<<(size - 1) / 256 + 1, 256, 0, stream>>>(gate, up, out, size);
    return musaGetLastError();
}
