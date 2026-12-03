# apxinf-musa

MUSA backend for ApxInf, with an independent Moore Threads runtime derived
from the former `apxinf-cuda` backend.

Installing the MUSA driver and SDK on an M1000 is covered by Moore Threads'
[environment setup guide](https://docs.mthreads.com/vllm-musa-m1000/vllm-musa-m1000-doc-online/AIModule/AIModule1.4.1+vllm1.4.2/environment_setup/).

| Piece | State |
|---|---|
| Build contract (`build.rs`, `MUSA_PATH`, optional toolkit) | in place |
| `musa` / `mttx` features | in place |
| Device runtime (context, stream, buffer, transfers, workspace, graph) | in place |
| Native kernel facades and W8A8 GEMM | in place |
| Typed-operator facade (`ops`) | in place |
| PI0.5 BF16 port | in place (`crates/apxinf-model/src/musa_pi05/`) |
| π0-FAST BF16 port | in place (`crates/apxinf-model/src/musa_pi0fast/`): prepared/captured prefix + decode, eager stop-token path |
| PI0.5 INT8 (W8A8) routes | in place: `int8_dynamic` and `int8_dynamic_no_encode`, fused GeGLU quantization, NN/NT decode images |
| PI0.5 FP8 (static E4M3) route | in place on mp_31: muDNN FP8 MatMul, calibration and `uniform:<scale>` bring-up; mp_22 reports the gap |
| GR00T N1.7 BF16 port | in place (`crates/apxinf-model/src/musa_gr00t/`), mp_22 and mp_31 |
| GR00T N1.7 static FP8 route | in place on mp_31 |
| Qwen3-VL 2B BF16 | experimental, module-only bring-up on mp_22 (`Qwen3VlMusaExecutor`); no AutoModel, CLI or Python entry; graph capture and GPU token sampling are not supported |
| Fixed-shape preparation and capture | in place: per-stream vendor handles, same-stream warm-up, per-session shape coverage |
| Shipped tactics | `configs/tuning/musa/m1000-mp22/tactics.json` (8 records); `configs/tuning/musa/mtt-s5000-mp31/tactics.json` (48 records) |

This file is the status summary. The architecture, the relationship to the
current CUDA runtime and its predecessor, the INT8/FP8 routes, capture, the
tuning database, serving, performance and the accuracy gate live in
[the backend document](../../doc/musa-backend.md#performance).

Capture is the contract to read before changing any operator: vendor state is
created on first use per shape and per stream, and only outside capture. An
`ExecutionSession::prepare` traversal is what creates it; `ExecutionSession::run`
refuses a GEMM or attention shape the prepare pass did not reach, and
`prepared_shapes()` lists what that pass covered.

`cargo run -p apxinf-musa --example device_report` reports the target the
build produced and round-trips a buffer through the device.

## Where the numbers in these files come from

Kernel comments cite measurements taken on the device the comment names — an
M1000, or an MTT S5000 for the FP8 route — with probe programs that are not
part of this repository. They state the shape, the device and the result, and
they stop there: a comment never carries a path to an unpublished artifact. A
check that has to be repeatable belongs in a `#[test]` or a committed tool, not
in a comment.
