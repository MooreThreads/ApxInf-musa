#include <cmath>
#include <cstdint>
#include <musa_bf16.h>
#include <musa_runtime.h>

namespace {
using bf16 = __mt_bfloat16;
inline int blocks(int n) { return (n - 1) / 256 + 1; }
__device__ float fp(bf16 x) { return __bfloat162float(x); }
__device__ bf16 bf(float x) { return __float2bfloat16(x); }

// Wan patchify packs channel, horizontal offset, vertical offset in that order.
template <typename T>
__global__ void patch(const T *x, bf16 *out, int t, int h, int w, int f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3 * h * w)
    return;
  int c = i % 12, col = (i / 12) % (w / 2), row = i / (12 * (w / 2));
  int pos =
      (((c / 4) * t + f) * h + row * 2 + c % 2) * w + col * 2 + (c / 2) % 2;
  if constexpr (sizeof(T) == 1)
    out[i] = bf(__fsub_rn(__fdiv_rn(float(x[pos]), 127.5f), 1.0f));
  else
    out[i] = x[pos];
}

// Each matrix row is a receptive field with [dt,dy,dx,channel] columns.
// Leading temporal and spatial zeros implement causal or right/bottom padding.
__global__ void unfold(const bf16 *oldest, const bf16 *previous,
                       const bf16 *current, bf16 *out, int h, int w, int c,
                       int kt, int ks, int stride, int pad, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int inner = kt * ks * ks * c;
  int column = i % (inner + 8);
  if (column >= inner) {
    out[i] = bf(column == inner ? 1.0f : 0.0f);
    return;
  }
  int j = column / c;
  int dx = j % ks;
  j /= ks;
  int dy = j % ks;
  j /= ks;
  int dt = j % kt;
  j = i / (inner + 8);
  int x = (j % (w / stride)) * stride - pad + dx;
  int y = (j / (w / stride)) * stride - pad + dy;
  const bf16 *src = dt == kt - 1 ? current : (dt == kt - 2 ? previous : oldest);
  out[i] = (src && x >= 0 && x < w && y >= 0 && y < h)
               ? src[(y * w + x) * c + column % c]
               : bf(0);
}

// One block writes a complete patch row. Copy eight adjacent BF16 channels
// at once so the index divisions and address calculations are amortized.
__global__ void unfold8(const bf16 *oldest, const bf16 *previous,
                        const bf16 *current, bf16 *out, int h, int w, int c,
                        int kt, int ks, int stride, int pad) {
  int row = blockIdx.x;
  int x0 = row % (w / stride) * stride - pad;
  int y0 = row / (w / stride) * stride - pad;
  int packs = c / 8;
  int count = kt * ks * ks * packs;
  uint4 *dst = reinterpret_cast<uint4 *>(out) + row * (count + 1);
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    int tap = i / packs;
    int x = x0 + tap % ks;
    int y = y0 + tap / ks % ks;
    int dt = tap / (ks * ks);
    const bf16 *src = dt == kt - 1 ? current : (dt == kt - 2 ? previous : oldest);
    dst[i] = src && x >= 0 && x < w && y >= 0 && y < h
        ? reinterpret_cast<const uint4 *>(src)[(y * w + x) * packs + i % packs]
        : uint4{};
  }
  if (threadIdx.x == 0) dst[count] = make_uint4(0x3f80u, 0, 0, 0);
}

__global__ void group_mean(const bf16 *previous, const bf16 *current, bf16 *out,
                           int w, int c, int oc, int ft, int fs, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int ox = (i / oc) % (w / fs), oy = i / (oc * (w / fs));
  int group = c * ft * fs * fs / oc;
  float sum = 0;
  for (int j = 0; j < group; ++j) {
    int k = (i % oc) * group + j;
    int dx = k % fs;
    k /= fs;
    int dy = k % fs;
    k /= fs;
    const bf16 *src = k % ft == ft - 1 ? current : previous;
    if (src)
      sum += fp(src[((oy * fs + dy) * w + ox * fs + dx) * c + k / ft]);
  }
  out[i] = bf(sum / group);
}

// torch.nn.functional.normalize first rounds the channel norm, then the
// division, scale, and gamma product separately when the model runs in BF16.
__global__ void channel_norm(const bf16 *x, const bf16 *gamma, bf16 *out, int c,
                             bool silu) {
  __shared__ float sums[256];
  int lane = threadIdx.x, offset = blockIdx.x * c;
  float sum = 0;
  for (int k = lane; k < c; k += 256) {
    float v = fp(x[offset + k]);
    sum += v * v;
  }
  sums[lane] = sum;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (lane < step)
      sums[lane] += sums[lane + step];
    __syncthreads();
  }
  float denom = fmaxf(fp(bf(sqrtf(sums[0]))), 1e-12f);
  float scale = sqrtf(float(c));
  for (int k = lane; k < c; k += 256) {
    float unit = fp(bf(fp(x[offset + k]) / denom));
    float v = fp(bf(fp(bf(unit * scale)) * fp(gamma[k])));
    out[offset + k] = silu ? bf(v / (1 + expf(-v))) : bf(v);
  }
}

__global__ void write_frame(const bf16 *x, bf16 *out, int t, int pixels, int c,
                            int f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pixels * c)
    out[((i % c) * t + f) * pixels + i / c] = x[i];
}
} // namespace

extern "C" int apxinf_vae_patch(const void *x, bf16 *out, int u8, int t, int h,
                                int w, int f, musaStream_t s) {
  if (u8)
    patch<<<blocks(3 * h * w), 256, 0, s>>>((const uint8_t *)x, out, t, h, w,
                                            f);
  else
    patch<<<blocks(3 * h * w), 256, 0, s>>>((const bf16 *)x, out, t, h, w, f);
  return musaGetLastError();
}

extern "C" int apxinf_vae_unfold(const bf16 *a, const bf16 *b, const bf16 *x,
                                 bf16 *out, int h, int w, int c, int kt, int ks,
                                 int stride, int pad, int n, musaStream_t s) {
  if (c % 8 == 0 && ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
      reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15) == 0) {
    unfold8<<<(h / stride) * (w / stride), 128, 0, s>>>(a, b, x, out, h, w, c, kt, ks, stride, pad);
  } else {
  unfold<<<blocks(n), 256, 0, s>>>(a, b, x, out, h, w, c, kt, ks, stride, pad,
                                   n);
  }
  return musaGetLastError();
}

extern "C" int apxinf_vae_group_mean(const bf16 *p, const bf16 *x, bf16 *out,
                                     int w, int c, int oc, int ft, int fs,
                                     int n, musaStream_t s) {
  group_mean<<<blocks(n), 256, 0, s>>>(p, x, out, w, c, oc, ft, fs, n);
  return musaGetLastError();
}

extern "C" int apxinf_vae_norm(const bf16 *x, const bf16 *gamma, bf16 *out,
                               int rows, int c, int silu, musaStream_t s) {
  channel_norm<<<rows, 256, 0, s>>>(x, gamma, out, c, silu != 0);
  return musaGetLastError();
}

extern "C" int apxinf_vae_write_frame(const bf16 *x, bf16 *out, int t,
                                      int pixels, int c, int f,
                                      musaStream_t s) {
  write_frame<<<blocks(pixels * c), 256, 0, s>>>(x, out, t, pixels, c, f);
  return musaGetLastError();
}

namespace {
// Flat patch rows and channel-first video latents with a 1x2x2 patch.
// The projection's feature dimension is [dy,dx,channel] for both directions.
template <bool Pack>
__global__ void latent_patches(const bf16 *src, bf16 *out, int frames, int h,
                               int w, int c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= frames * h * w * c)
    return;
  int patch = i / c;
  int dx = patch % 2, dy = (patch / 2) % 2, spatial = patch / 4;
  int x = 2 * (spatial % (w / 2)) + dx,
      y = 2 * ((spatial / (w / 2)) % (h / 2)) + dy;
  int frame = spatial / ((h / 2) * (w / 2));
  int pos = (((i % c) * frames + frame) * h + y) * w + x;
  if constexpr (Pack)
    out[i] = src[pos];
  else
    out[pos] = src[i];
}

__global__ void replace_frame_zero(const bf16 *src, const bf16 *image,
                                   bf16 *out, int frames, int pixels, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = (i / pixels) % frames == 0
                 ? image[(i / (frames * pixels)) * pixels + i % pixels]
                 : src[i];
}
} // namespace

extern "C" int apxinf_latent_patches(const bf16 *src, bf16 *out, int pack,
                                     int frames, int h, int w, int c,
                                     musaStream_t s) {
  if (pack)
    latent_patches<true>
        <<<blocks(frames * h * w * c), 256, 0, s>>>(src, out, frames, h, w, c);
  else
    latent_patches<false>
        <<<blocks(frames * h * w * c), 256, 0, s>>>(src, out, frames, h, w, c);
  return musaGetLastError();
}

extern "C" int apxinf_replace_first_frame(const bf16 *src, const bf16 *image,
                                          bf16 *out, int frames, int pixels,
                                          int n, musaStream_t s) {
  replace_frame_zero<<<blocks(n), 256, 0, s>>>(src, image, out, frames, pixels,
                                               n);
  return musaGetLastError();
}
