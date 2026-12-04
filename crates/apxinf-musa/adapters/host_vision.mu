#include <musa_bf16.h>
#include <musa_runtime.h>
#include <stdint.h>

namespace {
using bf16 = __mt_bfloat16;

__device__ float pixel(const uint8_t* x, int i) {
    return __bfloat162float(__float2bfloat16(__fsub_rn(__fdiv_rn(float(x[i]), 127.5f), 1.f)));
}
__device__ float pixel(const bf16* x, int i) { return __bfloat162float(x[i]); }
__device__ float pixel(const float* x, int i) { return __bfloat162float(__float2bfloat16(x[i])); }

// Vertically stacked camera crops. One thread writes one input element for
// each backbone's patch projection in [patch_y,patch_x,channel,dy,dx] order.
template <typename T>
__global__ void dual_patches(const T* x, bf16* dino, bf16* siglip, int cam, int h, int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * 224 * 224)
        return;
    const int patch = i / (3 * 14 * 14);
    const int c = (i / (14 * 14)) % 3;
    const int y = (patch / 16) * 14 + (i / 14) % 14;
    const int col = (patch % 16) * 14 + i % 14;
    const float fy = fmaxf(0.f, (y + .5f) * h / 224.f - .5f);
    const float fx = fmaxf(0.f, (col + .5f) * w / 224.f - .5f);
    const int ya = min(int(fy), h - 1), yb = min(ya + 1, h - 1);
    const int xa = min(int(fx), w - 1), xb = min(xa + 1, w - 1);
    const float dy = fy - ya, dx = fx - xa;
    x += (c * 2 + cam) * h * w;
    const float upper = (1.f - dx) * pixel(x, ya * w + xa) + dx * pixel(x, ya * w + xb);
    const float lower = (1.f - dx) * pixel(x, yb * w + xa) + dx * pixel(x, yb * w + xb);
    const float resized = __bfloat162float(__float2bfloat16((1.f - dy) * upper + dy * lower));
    const float unit = fminf(1.f, fmaxf(0.f, (resized + 1.f) * .5f));
    const float mean[] = {.485f, .456f, .406f};
    const float stddev[] = {.229f, .224f, .225f};
    dino[i] = __float2bfloat16((unit - mean[c]) / stddev[c]);
    siglip[i] = __float2bfloat16(2.f * (unit - .5f));
}
} // namespace

extern "C" int apxinf_host_vision_patches(const void* image, int bytes, bf16* dino, bf16* siglip,
                                          int camera, int height, int width, musaStream_t stream) {
    constexpr int blocks = (3 * 224 * 224 + 255) / 256;
    if (bytes == 1)
        dual_patches<<<blocks, 256, 0, stream>>>((const uint8_t*)image, dino, siglip, camera,
                                                 height, width);
    else if (bytes == 2)
        dual_patches<<<blocks, 256, 0, stream>>>((const bf16*)image, dino, siglip, camera, height,
                                                 width);
    else
        dual_patches<<<blocks, 256, 0, stream>>>((const float*)image, dino, siglip, camera, height,
                                                 width);
    return musaGetLastError();
}
