"""Build the MP31 MATE VK decode kernel behind ApxInf's native GDN ABI.

Requires the TileLang-MUSA Python environment. All source dependencies are read
in place; only --output-dir is written. Does not launch or import a vLLM engine.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel-source', type=Path, required=True)
    parser.add_argument('--tilelang-include', type=Path, required=True)
    parser.add_argument('--mutlass-include', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--internal-qk-norm', action='store_true', help='normalize raw Q/K inside kernel; use a separate fail-closed entrypoint')
    parser.add_argument('--bf16-beta', action='store_true',
                        help='round sigmoid(b) to BF16 for ApxInf/HF recurrence parity')
    parser.add_argument('--mcc', type=Path, default=Path('/usr/local/musa/bin/mcc'))
    args = parser.parse_args()
    for path in (args.kernel_source, args.tilelang_include / 'tl_templates/musa/common.h',
                 args.mutlass_include / 'mutlass/numeric_types.h', args.mcc):
        if not path.exists():
            parser.error(f'missing build dependency: {path}')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_source = args.kernel_source
    if args.bf16_beta:
        text = args.kernel_source.read_text()
        old = 'beta_reg[0] = 1.0 / (1.0 + _exp2_f32(-b_val))'
        new = 'beta_reg[0] = T.cast(T.cast(1.0 / (1.0 + _exp2_f32(-b_val)), "bfloat16"), "float32")'
        if text.count(old) != 1:
            parser.error('unsupported MATE source: expected one sigmoid assignment')
        build_source = out / 'gdn_decode_bf16_beta.py'
        build_source.write_text(text.replace(old, new))
    spec = importlib.util.spec_from_file_location('apxinf_mate_export', build_source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Q/K are normalized by the ApxInf caller. Keep the exported kernel unfused.
    kernel = module._get_decode_fp32_vk_kernel(
        16, 48, 128, 128, 'bfloat16', 'bfloat16', 'float32', 'bfloat16',
        args.internal_qk_norm, 8, 8, 2)
    source = out / 'device_kernel.cu'
    kernel.export_sources(str(source))
    launcher = out / 'launcher.mu'
    launcher.write_text('''#include <musa_runtime.h>
#include "device_kernel.cu"
// ABI: normalized q/k; raw checkpoint A_log; raw a/b; FP32 VK state.
extern "C" int mate_native_launch(const void* q,const void* k,const void* v,
 const void* A,const void* a,const void* dt,const void* b,void* state,void* o,
 int32_t mask,void* stream) {
 if(mask!=1 || !q || !k || !v || !A || !a || !dt || !b || !state || !o)
   return (int)musaErrorInvalidValue;
 gated_deltanet_decode_fp32_vk_kernel<<<dim3(8,48,1),128,16384,(musaStream_t)stream>>>(
 (const float*)A,(const bfloat16_t*)a,(const bfloat16_t*)b,(const float*)dt,
 (const bfloat16_t*)k,(bfloat16_t*)o,(const bfloat16_t*)q,(float*)state,
 (const bfloat16_t*)v,48,1,48,1,1,2048,128,1,6144,128,1,2048,128,1,
 0.0883883476f,6144,128,1);
 return (int)musaGetLastError();
}
''')
    if args.internal_qk_norm:
        launcher.write_text(launcher.read_text().replace('mate_native_launch(', 'mate_native_launch_raw_qk(').replace('ABI: normalized q/k;', 'ABI: raw q/k, FP32 internal normalization;'))
    cmd = [str(args.mcc.resolve()), str(launcher), '-std=c++17', '-O3',
           '--shared', '-fPIC', '--offload-arch=mp_31',
           '-D__MUSA_ARCH_LIST__=310',
           '-Wno-error=address-of-temporary', '-Wno-error=c++11-narrowing',
           '-I' + str(args.tilelang_include.resolve()),
           '-I' + str(args.mutlass_include.resolve()),
           '-o', str(out / 'libmate_direct.so')]
    subprocess.run(cmd, check=True)
    (out / 'manifest.json').write_text(json.dumps({
        'kernel_source': str(args.kernel_source.resolve()),
        'kernel_sha256': hashlib.sha256(args.kernel_source.read_bytes()).hexdigest(),
        'generated_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'build_command': cmd, 'target': 'mp_31', 'batch': 1,
        'qk_shape': [16, 128], 'state_shape': [48, 128, 128],
        'qk_normalized_by_caller': not args.internal_qk_norm,
        'entrypoint': 'mate_native_launch_raw_qk' if args.internal_qk_norm else 'mate_native_launch', 'bf16_beta': args.bf16_beta,
        'correctness_acceptance': 'requires independent operator and model validation',
    }, indent=2) + '\n')
    print(out / 'libmate_direct.so')


if __name__ == '__main__':
    main()
