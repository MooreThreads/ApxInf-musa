// SPDX-License-Identifier: Apache-2.0
// Derived from vLLM MUSA rmsnorm.mu (vllm-project contributors).
// Modified: BF16 Gemma RMS subset; C ABI replaces TVM FFI dispatch.
#include <musa_runtime.h>
#include <cstdint>
#include <cstring>


#include <cstdint>
#include <cstring>
#include <type_traits>

#include <musa_bf16.h>
#include <musa_fp16.h>


namespace apxinf_vllm_norm {
template <typename T> __device__ __forceinline__ float to_float(T value) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(value);
  } else if constexpr (std::is_same_v<T, __mt_bfloat16>) {
    return __bfloat162float(value);
  } else {
    return static_cast<float>(value);
  }
}

template <typename T> __device__ __forceinline__ T from_float(float value) {
  if constexpr (std::is_same_v<T, half>) {
    return __float2half_rn(value);
  } else if constexpr (std::is_same_v<T, __mt_bfloat16>) {
    return __float2bfloat16_rn(value);
  } else {
    return static_cast<T>(value);
  }
}


constexpr int kWarpSize=32;
template <typename T>
struct __align__(16) Vec8Storage {
  T elem[8];
};

struct __align__(32) Float8Storage {
  float elem[8];
};

template <typename T>
struct __align__(16) Vec8 {
  union {
    Vec8Storage<T> storage;
    T elem[8];
  } val;

  __device__ __forceinline__ Vec8() {}

  template <typename Offset>
  static __device__ __forceinline__ Vec8 load(const T* ptr, Offset idx) {
    return *(const Vec8*)(ptr + idx);
  }

  template <typename Offset>
  static __device__ __forceinline__ Vec8 load_byp_slc(const T* ptr, Offset idx) {
#if ((defined __MUSA_ARCH__) && (__MUSA_ARCH__ == 310))
    Vec8 dst;
    const T* addr = ptr + idx;
    asm volatile(
        "LSU.LD.B128 %0, %1, _, 16, 1, 1, inner_persist=0, outer_persist=2, "
        "chrnt=l2_l3, slc=byp, persist=0, stride_add_first=0"
        : "=R"(dst)
        : "R"(addr));
    return dst;
#else
    return *(const Vec8*)(ptr + idx);
#endif
  }
};

struct __align__(32) Float8 {
  union {
    Float8Storage storage;
    float elem[8];
  } val;

  __device__ __forceinline__ Float8() {}
};

__device__ __forceinline__ float fast_rsqrt(float value) {
#if ((defined __MUSA_ARCH__) && (__MUSA_ARCH__ == 310))
  const float half_value = 0.5f * value;
  float y = __frsqrt_rn(value);
  y = y * (1.5f - half_value * y * y);
  return y;
#else
  return rsqrtf(value);
#endif
}

__device__ __forceinline__ float block_sum(float value, float* warp_sums) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int num_warps = ((int)blockDim.x + 31) >> 5;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset, 32);
  }
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads_lm();

  value = tid < num_warps ? warp_sums[lane] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffff, value, offset, 32);
    }
    if (lane == 0) {
      warp_sums[0] = value;
    }
  }
  __syncthreads_lm();
  return warp_sums[0];
}

template <typename T, bool GEMMA, bool CACHE>
__launch_bounds__(1024, 1)
__global__ void rmsnorm_vec8_kernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int rows,
    int hidden,
    int64_t input_row_stride,
    int64_t out_row_stride,
    float inv_hidden,
    float eps) {
  constexpr int kVec = 8;
  extern __shared__ __align__(16) float smem[];
  float* cached = smem;
  float* warp_sums = smem + (CACHE ? hidden : 0);

  const int row = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int vec_count = hidden / kVec;
  const int64_t input_base = (int64_t)row * input_row_stride;
  const int64_t out_base = (int64_t)row * out_row_stride;
  float sum = 0.0f;

  for (int vec_idx = tid; vec_idx < vec_count; vec_idx += (int)blockDim.x) {
    const int col = vec_idx * kVec;
    Vec8<T> x = Vec8<T>::load(input + input_base, col);
    Float8 x_float;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float value = to_float<T>(x.val.elem[i]);
      sum += value * value;
      x_float.val.elem[i] = value;
    }
    if constexpr (CACHE) {
      *(Float8*)(cached + col) = x_float;
    }
  }

  sum = block_sum(sum, warp_sums);

  const float scale = fast_rsqrt(sum * inv_hidden + eps);
  for (int vec_idx = tid; vec_idx < vec_count; vec_idx += (int)blockDim.x) {
    const int col = vec_idx * kVec;
    Float8 x_float;
    if constexpr (CACHE) {
      x_float = *(Float8*)(cached + col);
    } else {
      Vec8<T> x = Vec8<T>::load(input + input_base, col);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        x_float.val.elem[i] = to_float<T>(x.val.elem[i]);
      }
    }
    Vec8<T> w = Vec8<T>::load(weight, col);
    Vec8<T> dst;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float weight_value = to_float<T>(w.val.elem[i]) + (GEMMA ? 1.0f : 0.0f);
      dst.val.elem[i] = from_float<T>(x_float.val.elem[i] * scale * weight_value);
    }
    *(Vec8<T>*)(out + out_base + col) = dst;
  }
}

}
extern "C" musaError_t apxinf_musa_vllm_gemma_rms(const void* x,const void* weight,void* output,int rows,int cols,float eps,musaStream_t stream) {
 uint32_t bits;std::memcpy(&bits,&eps,sizeof(bits));
 if((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(weight)|reinterpret_cast<uintptr_t>(output))&15u)return musaErrorInvalidValue;
 if(!x||!weight||!output||rows<1||(bits&0x80000000u)||(bits&0x7fffffffu)==0||(bits&0x7f800000u)==0x7f800000u||(cols!=128&&cols!=256&&cols!=5120))return musaErrorInvalidValue;
 int threads=cols<=512?64:512;
 apxinf_vllm_norm::rmsnorm_vec8_kernel<__mt_bfloat16,true,true><<<rows,threads,(cols+threads/32)*sizeof(float),stream>>>(
 static_cast<const __mt_bfloat16*>(x),static_cast<const __mt_bfloat16*>(weight),static_cast<__mt_bfloat16*>(output),rows,cols,cols,cols,1.0f/cols,eps);
 return musaGetLastError();
}
