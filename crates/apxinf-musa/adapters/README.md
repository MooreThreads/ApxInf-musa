# MUSA host adapters

This directory is the MUSA/C++ host boundary consumed by Rust FFI. It mirrors
`crates/apxinf-cuda/adapters/` in structure and responsibility; the toolchain
underneath is `mcc` instead of `nvcc`.

- `mublas_adapter.mu` owns the mublas handle and the stable C ABI for the BF16
  GEMM operator. It is the one adapter that documents why it uses the API it
  does: `mublasLtMatmul` paired every launch with a `copyMatrixColMajorTiled`
  kernel, and `mublasGemmEx` does not.
- `mutlass_fa_adapter.mu` is the boundary for the vendored mp_31 FMHA in
  `kernels/mutlass_fmha/`: the two `cu_seqlens` arrays those kernels take, the
  LSE buffer their epilogue writes, and a capture guard, because the first touch
  of a shape allocates.
- `mudnn_adapter.mu` owns the muDNN handles and the BF16/FP8 GEMM entry points.
- `custom_kernels.mu` carries the MUSA-C kernels that have no vendor library
  entry point: the BF16 GEMV, the activation and elementwise producers, and the
  W8A8 quantizers.
- `adapter_common.h` is what the adapters share: the per-thread failure message
  the `..._last_error()` accessors return, the capture guard they ask before
  their first allocation for a shape, and the two device questions — which card
  a stream belongs to, and how to select one before allocating on it — that
  every cache in this directory is keyed by.

The FMHA adapter carries a capture guard, for the same reason: it allocates its
metadata on the first touch of a shape, and an allocation inside a capture
either fails with no attribution or bakes a pointer the graph will outlive.

`rope_frequency` in `custom_kernels.mu` has the same hazard and answers it the
other way: it allocates a frequency table on the first call for a
`(theta, half_dim)` pair, and instead of refusing during capture it **never
frees a superseded table**. Refusing would need a message surface this adapter
does not have, and retaining is affordable here in a way it is not for the
FMHA adapter — its buffers are per shape, this one is per model config. The
function carries the reasoning.

Rust safe kernel contracts call the symbols defined here directly through the
private `src/ffi/` declarations. Operator implementation files do not export C
ABI symbols.

Unlike CUDA's build script, this crate's does not carry an explicit list of
adapter files: `build.rs` walks `KERNEL_INPUT_TREES` and compiles each file
whose extension its tree names, so a new adapter is picked up by being placed
here. Those trees are not all read the same way:

| tree | hashed / watched | `mcc` compiles |
|---|---|---|
| `adapters` | top level | `*.mu` |
| `kernels/custom` | top level | nothing — `.cuh` headers, pulled in by `#include` |
| `kernels/mutlass_fmha` | **recursive** | `*.mu`, with the vendor's flags |

The last row is the one exception to this crate's own build rules. Its sources
are four levels deep, which is why that tree alone is walked recursively for the
hash, the rerun watch and the compile; and its translation units are compiled
with **MATE's** device flags rather than the repo's, because the frozen kernels
were rendered and measured with them. `VENDOR_FMHA_FLAGS` in `build.rs` holds the
list and the reasons.

A file stem must still be unique across the trees that are compiled, because
objects are named after it.

Compilation of `mutlass_fa_adapter.mu` is tied to the vendored FMHA being built
at all — `only_with_vendor_fmha` in the tree table — so an mp_22 build does not
carry an object whose only content is a reference to an mp_31 kernel.

Every adapter is compiled with an explicit `-x musa` rather than leaving the
language to the extension. Host-only translation units are the normal case for
an adapter, and they take the same flag.
