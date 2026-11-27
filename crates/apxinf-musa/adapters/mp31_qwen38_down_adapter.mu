#include "custom/mp31_qwen38_down.cuh"

namespace {
MUresult encode_matrix(MUtensorDescriptor &descriptor, const void *data,
                       uint64_t width, uint64_t rows) {
  const uint64_t dimensions[] = {width, rows};
  const uint64_t strides[] = {width * sizeof(mutlass::bfloat16_t)};
  return muTensorDescriptorEncode(&descriptor, MU_TENSOR_DESCRIPTOR_DATA_TYPE_BFLOAT16, 2,
                                  const_cast<void *>(data), dimensions, strides,
                                  MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE, 0);
}
}

extern "C" musaError_t apxinf_musa_mp31_qwen38_decode_down(
    const void *input, const void *weight, void *output, musaStream_t stream) {
  using namespace apxinf_qwen38_down;
  MUtensorDescriptor weight_map{}, input_map{};
  if (encode_matrix(weight_map, weight, hidden, inner) != MUSA_SUCCESS ||
      encode_matrix(input_map, input, inner, 1) != MUSA_SUCCESS)
    return musaErrorInvalidValue;
  project<<<hidden / tile_output, threads, stages * stage_elements * sizeof(Bf16), stream>>>(
      weight_map, input_map, static_cast<__mt_bfloat16 *>(output));
  return musaGetLastError();
}
