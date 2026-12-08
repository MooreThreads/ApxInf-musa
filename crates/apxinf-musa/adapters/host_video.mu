#include <cmath>
#include <musa_bf16.h>
#include <musa_runtime.h>

namespace {
using bf16 = __mt_bfloat16;
__device__ float f(bf16 x) { return __bfloat162float(x); }
__device__ float rounded(float x) { return f(__float2bfloat16(x)); }

__global__ void sinusoid(float time, bf16* out) {
    int i = threadIdx.x;
    float angle = rounded(time) * powf(10000.f, -float(i) / 128.f);
    out[i] = __float2bfloat16(cosf(angle));
    out[128 + i] = __float2bfloat16(sinf(angle));
}

__global__ void time_rows(const bf16* first, const bf16* rest, bf16* out, int width, int first_rows,
                          int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = (i / width < first_rows ? first : rest)[i % width];
}

__global__ void head_modulate(const bf16* norm, const bf16* base, const bf16* time, bf16* out,
                              int tokens, int frames, int time_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * 3072)
        return;
    int token = i / 3072, c = i % 3072;
    int frame = token / (tokens / frames);
    int row = time_count == tokens
                  ? token
                  : (time_count == 1 ? 0 : (time_count == 2 ? min(frame, 1) : frame));
    float step = f(time[row * 3072 + c]);
    float shift = rounded(f(base[c]) + step);
    float scale = rounded(1.f + rounded(f(base[3072 + c]) + step));
    out[i] = __float2bfloat16(rounded(f(norm[i]) * scale) + shift);
}
int blocks(int n) { return (n - 1) / 256 + 1; }
} // namespace

extern "C" int apxinf_host_sinusoid(float step, bf16* out, musaStream_t s) {
    sinusoid<<<1, 128, 0, s>>>(step, out);
    return musaGetLastError();
}
extern "C" int apxinf_host_time_rows(const bf16* first, const bf16* rest, bf16* out, int width,
                                     int first_rows, int rows, musaStream_t s) {
    int n = width * rows;
    time_rows<<<blocks(n), 256, 0, s>>>(first, rest, out, width, first_rows, n);
    return musaGetLastError();
}
extern "C" int apxinf_host_head_modulate(const bf16* norm, const bf16* base, const bf16* time,
                                         bf16* out, int tokens, int frames, int time_count,
                                         musaStream_t s) {
    head_modulate<<<blocks(tokens * 3072), 256, 0, s>>>(norm, base, time, out, tokens, frames,
                                                        time_count);
    return musaGetLastError();
}
