#pragma once

#include <musa.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <mute/arch/copy_mp31_tme.hpp>
#include <mute/tensor.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>

namespace apxinf_qwen38_down {
namespace tme = mute::TME;
using Bf16 = mutlass::bfloat16_t;

constexpr int hidden = 5120;
constexpr int inner = 17408;
constexpr int tile_output = 32;
constexpr int tile_rows = 32;
constexpr int depth = 64;
constexpr int stages = 2;
constexpr int consumer_threads = 128;
constexpr int threads = 2 * consumer_threads;
constexpr int stage_elements = (tile_output + tile_rows) * depth;
constexpr int iterations = inner / depth;
constexpr int accum_count = tile_output * tile_rows / consumer_threads;

using Shape = mute::Shape<mute::Int<tile_output>, mute::Int<tile_rows>, mute::Int<depth>>;
using OutputTile = mute::Shape<mute::Int<tile_output>, mute::Int<tile_rows>>;
using Op = decltype(mute::MP31::SQMMA::ss_op_selector<
    Bf16, Bf16, float, Shape, mute::TCE::Major::MN, mute::TCE::Major::K>());
using Mma = decltype(mute::make_tiled_mma(Op{}));
using AtomA = decltype(mutlass::gemm::collective::detail::ss_smem_selector_A<
    mute::TCE::Major::MN, Bf16, Op, Shape>());
using AtomB = decltype(mutlass::gemm::collective::detail::ss_smem_selector_B<
    mute::TCE::Major::K, Bf16, Op, Shape>());
using LayoutA = decltype(mute::tile_to_shape(
    AtomA{}, mute::Shape<mute::Int<tile_output>, mute::Int<depth>, mute::_1>{}));
using LayoutB = decltype(mute::tile_to_shape(
    AtomB{}, mute::Shape<mute::Int<tile_rows>, mute::Int<depth>, mute::_1>{}));
using LoadWeight = mute::MP31_TME_LOAD_2D<
    tme::SmemSwizzleGranularity::B32, tme::SmemSwizzleStride::B256, tme::SmemSwizzleLine::B256,
    tme::CacheHint::CACHE_ONCE, tme::CacheHint::CACHE_NONE, mute::PrefetchSize::NONE>;
using LoadInput = mute::MP31_TME_LOAD_2D<
    tme::SmemSwizzleGranularity::B16, tme::SmemSwizzleStride::B256, tme::SmemSwizzleLine::B256,
    tme::CacheHint::CACHE_PERSIST, tme::CacheHint::CACHE_PERSIST, mute::PrefetchSize::NONE>;

__global__ __launch_bounds__(threads) void project(
    __attribute__((grid_constant)) const MUtensorDescriptor weight,
    __attribute__((grid_constant)) const MUtensorDescriptor input, __mt_bfloat16 *output) {
  extern __shared__ __align__(4096) unsigned char memory[];
  auto *tiles = reinterpret_cast<Bf16 *>(memory);
  __musa_async_bar_record(2 * stages);
  if (threadIdx.x == 0) {
    for (int index = 1; index <= 2 * stages; ++index)
      __musa_async_init_arrival(index, 4, 0);
  }
  __syncthreads_lm();

  if (threadIdx.x >= consumer_threads) {
    for (int step = 0; step < iterations; ++step) {
      const int stage = step % stages, parity = (step / stages) & 1;
      __musa_async_wait(stage + stages + 1, parity ^ 1);
      if (threadIdx.x == consumer_threads) {
        auto *tile = tiles + stage * stage_elements;
        __musa_async_add_trans(stage + 1, stage_elements * sizeof(Bf16));
        LoadWeight::copy(&weight, stage + 1, tile, blockIdx.x * tile_output, step * depth,
                         tile_output, depth);
        LoadInput::copy(&input, stage + 1, tile + tile_output * depth, step * depth, 0,
                        depth, tile_rows);
      }
      __musa_async_arrive(stage + 1);
    }
    for (int stage = 0; stage < stages; ++stage) {
      const int last = iterations - 1 - (iterations - 1 - stage) % stages;
      __musa_async_wait(stage + stages + 1, (last / stages) & 1);
    }
  } else {
    float accum[accum_count]{};
    Mma mma;
    auto thread = mma.get_thread_slice(threadIdx.x);
    auto fragment = mute::make_tensor(mute::make_rmem_ptr(accum),
                                      mute::partition_shape_C(mma, OutputTile{}));
    for (int step = 0; step < iterations; ++step) {
      const int stage = step % stages, parity = (step / stages) & 1;
      __musa_async_wait(stage + 1, parity);
      auto *tile = tiles + stage * stage_elements;
      auto weights = mute::make_tensor(mute::make_smem_ptr(tile), LayoutA{});
      auto activation = mute::make_tensor(mute::make_smem_ptr(tile + tile_output * depth), LayoutB{});
      auto weights_fragment = thread.make_fragment_A(thread.partition_A(weights));
      auto input_fragment = thread.make_fragment_B(thread.partition_B(activation));
      mute::gemm(mma, weights_fragment(mute::_, mute::_, 0, 0),
                 input_fragment(mute::_, mute::_, 0, 0), fragment);
      __musa_sqmma_wait();
      __musa_async_arrive(stage + stages + 1);
    }
    auto index = thread.partition_C(mute::make_identity_tensor(OutputTile{}));
    #pragma unroll
    for (int entry = 0; entry < accum_count; ++entry) {
      const int row = mute::get<0>(index(entry)), col = mute::get<1>(index(entry));
      if (col == 0)
        output[blockIdx.x * tile_output + row] = __float2bfloat16_rn(accum[entry]);
    }
  }
}
}
