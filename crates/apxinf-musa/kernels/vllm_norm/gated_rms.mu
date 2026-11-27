// SPDX-License-Identifier: Apache-2.0
// Derived from vLLM MUSA jit_kernel/tilelang/layernorm_gated.py.
// Native BF16 width-128/256 subset; no engine or Python runtime dependency.
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>
#include <cstring>
namespace {
template<int Cols>
__global__ void gated_rms(const __mt_bfloat16* x,const __mt_bfloat16* w,
 const __mt_bfloat16* z,__mt_bfloat16* y,int rows,float eps) {
 const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
 if(row>=rows)return;
 constexpr int Vec=Cols/32;
 float values[Vec],sum=0.f;
 #pragma unroll
 for(int i=0;i<Vec;++i){values[i]=__bfloat162float(x[(size_t)row*Cols+lane*Vec+i]);sum+=values[i]*values[i];}
 #pragma unroll
 for(int mask=16;mask;mask>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,mask);
 const float inverse=rsqrtf(sum/float(Cols)+eps);
 #pragma unroll
 for(int i=0;i<Vec;++i){const size_t offset=(size_t)row*Cols+lane*Vec+i;
  const float gate=__bfloat162float(z[offset]);
  const float value=values[i]*inverse*__bfloat162float(w[lane*Vec+i])*gate/(1.f+exp2f(-gate*1.4426950408889634f));
  y[offset]=__float2bfloat16_rn(value);
 }
}
}
extern "C" musaError_t apxinf_musa_vllm_gated_rms(const void* x,const void* w,const void* z,void* y,int rows,int cols,float eps,musaStream_t stream){
 uint32_t bits;std::memcpy(&bits,&eps,sizeof(bits));
 if(!x||!w||!z||!y||rows<=0||(cols!=128&&cols!=256)||(bits>>31)||!(bits&0x7fffffffU)||(bits&0x7f800000U)==0x7f800000U)return musaErrorInvalidValue;
 if(cols==128)gated_rms<128><<<(rows+7LL)/8,256,0,stream>>>(static_cast<const __mt_bfloat16*>(x),static_cast<const __mt_bfloat16*>(w),static_cast<const __mt_bfloat16*>(z),static_cast<__mt_bfloat16*>(y),rows,eps);
 else gated_rms<256><<<(rows+7LL)/8,256,0,stream>>>(static_cast<const __mt_bfloat16*>(x),static_cast<const __mt_bfloat16*>(w),static_cast<const __mt_bfloat16*>(z),static_cast<__mt_bfloat16*>(y),rows,eps);
 return musaGetLastError();
}
