"""Export installed MATE MP31 KKT + fused GDN prefill to the ApxInf C ABI.

Dependencies are read in place. Only --output-dir is written. No Python,
PyTorch, TVM or vLLM runtime is linked into the resulting provider.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess


def fence_chunks(code: str, period: int) -> tuple[str, int]:
    """Rendezvous all eight MATE worker groups before ring-slot reuse.

    This MP31 specialization has 960 workers and 64 otherwise idle threads.
    A named barrier supports the groups' distinct control-flow locations.
    Reject unfamiliar generated layouts instead of emitting an unsafe kernel.
    """
    if period not in (1, 2) or not re.search(r'__launch_bounds__\(1024', code):
        raise RuntimeError('unsupported chunk fence launch layout')
    if ('if (896 <= ((int)threadIdx.x)) {' not in code
            or 'if (((int)threadIdx.x) < 960) {' not in code):
        raise RuntimeError('unsupported G/B worker range')
    loops = list(re.finditer(
        r'for \(int (\w+) = 0; \1 < num_iters; \+\+\1\) \{', code))
    if len(loops) != 8:
        raise RuntimeError(f'expected eight MATE chunk loops, got {len(loops)}')
    barrier = max(map(int, re.findall(r'__musa_async_init_arrival\((\d+),', code))) + 1
    if barrier >= 64:
        raise RuntimeError('no named barrier available for chunk fence')
    insertions = []
    for loop in loops:
        depth, end = 1, loop.end()
        while depth:
            if end >= len(code):
                raise RuntimeError('unbalanced generated chunk loop')
            depth += (code[end] == '{') - (code[end] == '}')
            end += 1
        index = loop.group(1)
        fence = (f'tl::lma_wait(); __musa_async_arrive({barrier}); '
                 f'__musa_async_wait({barrier},(({index}/{period})&1));')
        if period == 2:
            fence = f'if(({index}&1)==1) {{{fence}}}'
        insertions.append((end - 1, fence + '\n'))
    for offset, text in sorted(insertions, reverse=True):
        code = code[:offset] + text + code[offset:]
    tail = (f'if((int)threadIdx.x>=960) {{for(int step={period-1};'
            f'step<num_iters;step+={period}){{__musa_async_arrive({barrier});'
            f'__musa_async_wait({barrier},((step/{period})&1));}}}}\n')
    offset = code.rfind('}')
    code = code[:offset] + tail + code[offset:]
    code, count = re.subn(r'__musa_async_bar_record\(\d+\);',
                          f'__musa_async_bar_record({barrier});', code)
    if count != 1 or code.count('  tl::fence_barrier_init();') != 1:
        raise RuntimeError('unsupported named barrier initialization layout')
    code = code.replace('  tl::fence_barrier_init();',
        f'  if(threadIdx.x==0) __musa_async_init_arrival({barrier},32,0);\n'
        '  tl::fence_barrier_init();')
    return code, barrier


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', type=int, default=5)
    p.add_argument('--mate-compile-flags', action='store_true',
                   help='compile KKT and prefill separately with their MATE compiler flags')
    p.add_argument('--ordered-w',action='store_true',help='rendezvous W writers before shared-tile MMA')
    p.add_argument('--ordered-gb',action='store_true',help='experimental wait for shared G/B loads before ring release')
    p.add_argument('--fp32-a',action='store_true',help='preserve solved FP32 inverse until Ag multiplication (ABI v2)')
    p.add_argument('--fp32-kkt', action='store_true',
                   help='keep MATE inverse subblocks/products in FP32 until final BF16 store')
    p.add_argument('--chunk-fence', choices=('none', 'pair', 'all'), default='pair',
        help='rendezvous worker groups before reusing chunk ring slots')
    args = p.parse_args()
    if args.fp32_a: args.fp32_kkt=True
    if args.chunk_fence != 'none':
        args.ordered_gb = args.ordered_w = True
    import torch
    import tilelang.env as env
    import mate.gdn_kernels.tilelang.gdn_prefill as prefill
    import mate.gdn_kernels.tilelang.gdn_kkt_solve as kkt
    torch.musa.set_device(args.device)
    if torch.musa.get_device_capability(args.device) != (3, 1):
        p.error('requires MP31')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    original_kkt = Path(kkt.__file__).resolve()
    original_prefill = Path(prefill.__file__).resolve()
    if args.fp32_kkt:
        text = original_kkt.read_text()
        if args.fp32_a:
            needle='a: T.Tensor(a_shape, dtype=qkva_dtype)'
            if text.count(needle)!=2: raise RuntimeError('unsupported KKT A storage layout')
            text=text.replace(needle,'a: T.Tensor(a_shape, dtype="float32")')
        for name in ('a32i0_shared','a32i1_shared','a32o1_shared','a32o2_shared'):
            old=f'{name} = T.alloc_shared((32, 32), dtype=qkva_dtype)'
            if text.count(old)!=1:
                raise RuntimeError('unsupported MATE KKT shared subblock declaration')
            text=text.replace(old,f'{name} = T.alloc_shared((32, 32), dtype=accum_dtype)')
        start=text.index('        T.gemm(a32i1_shared, a32o1_shared, a32o_fragment,')
        end=text.index('\n    if is_varlen:',start)
        text=text[:start]+'''
        # ApxInf precision compatibility: avoid repeated BF16 rounding of the
        # diagonal inverses and off-diagonal matrix products. The exported
        # inverse is still BF16, with the same MATE layout and consumer.
        for row, col in T.Parallel(32, 32):
            value = T.alloc_var("float32")
            value = 0.0
            for inner in T.serial(32):
                value += a32i1_shared[row, inner] * a32o1_shared[inner, col]
            a32o2_shared[row, col] = value
        T.sync_threads()
        for row, col in T.Parallel(32, 32):
            value = T.alloc_var("float32")
            value = 0.0
            for inner in T.serial(32):
                value += a32o2_shared[row, inner] * a32i0_shared[inner, col]
            if row < valid_seqs:
                a[data_batch_idx, left + row, bh, col] = a32i0_shared[row, col]
                a[data_batch_idx, left + row, bh, 32 + col] = 0
            if 32 + row < valid_seqs:
                a[data_batch_idx, left + 32 + row, bh, col] = value
                a[data_batch_idx, left + 32 + row, bh, 32 + col] = a32i1_shared[row, col]
''' + text[end:]
        compatibility_source=out/'gdn_kkt_fp32.py'
        compatibility_source.write_text(text)
        spec=importlib.util.spec_from_file_location('apxinf_mate_kkt_fp32',compatibility_source)
        kkt=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kkt)
    if args.ordered_gb or args.ordered_w or args.fp32_a:
        text=Path(prefill.__file__).read_text()
        if args.ordered_gb:
            pattern=r'(?m)^(\s*)T\.barrier_arrive\(gb_is_free\[i_s % 2\]\)'
            text,count=re.subn(pattern,
                r'\1T.lma_wait()\n\1T.barrier_arrive(gb_is_free[i_s % 2])',text)
            if count != 3:
                raise RuntimeError(f'unsupported G/B ring release layout: {count}')
        if args.ordered_w:
            marker='                    # Vd = Ag @ W'
            if text.count(marker)!=1:
                raise RuntimeError('unsupported W producer/consumer layout')
            text=text.replace(marker, '                    T.sync_threads(3, 128)\n'+marker)
        if args.fp32_a:
            needle='a: T.Tensor(a_shape, dtype=qkva_dtype)'
            if text.count(needle)!=1: raise RuntimeError('unsupported prefill A storage layout')
            text=text.replace(needle,'a: T.Tensor(a_shape, dtype="float32")')
            needle='* pa_shared[i_s % 2, j_s, j_t]'
            if text.count(needle)!=1: raise RuntimeError('unsupported Ag coefficient expression')
            text=text.replace(needle,'* T.if_then_else(load_left + j_s < seq_end_idx, a[batch_idx, load_left + j_s, bh, j_t], 0.0)')
            needle="""                        if tx == 832:
                            T.tma_copy(
                                a[batch_idx, load_left:load_right, bh, 0:block_S],
                                pa_shared[i_s % 2, :, :],
                                barrier=a_is_ready[i_s % 2],
                            )"""
            if text.count(needle)!=1: raise RuntimeError('unsupported A producer layout')
            text=text.replace(needle,'                        T.evaluate(0)')
        local_source=out/'gdn_prefill_ordered.py';local_source.write_text(text)
        spec=importlib.util.spec_from_file_location('apxinf_mate_prefill_ordered',local_source)
        prefill=importlib.util.module_from_spec(spec);spec.loader.exec_module(prefill)
    pk = prefill.tilelang_fused_chunk_gdn_prefill(
        48, 16, 128, 128, 64, 128**-.5, accum_dtype='float32',
        qkva_dtype=torch.bfloat16, g_dtype=torch.float32, b_dtype=torch.float32,
        h0_dtype=torch.float32, ht_dtype=torch.float32, o_dtype=torch.bfloat16,
        seqlen_dtype=torch.int32, use_initial_state=True, store_final_state=True,
        is_varlen=False, is_log_space=True, contiguous_states=True)
    kk = kkt.tilelang_kkt_solve(48, 16, 128, 64, 'float32',
                               torch.bfloat16, torch.float32, torch.int32, False)
    pc, kc = pk.get_kernel_source(), kk.get_kernel_source()
    # TileLang may lower shared.partial rendezvous after allocating the named
    # barrier table. Those barriers then have waits/arrivals but no init, which
    # races when a recycled CTA starts the long recurrence. Both rendezvous in
    # this MATE specialization contain exactly 512 participating threads.
    partial_ids = sorted(set(int(x) for x in re.findall(
        r"__musa_async_wait\((\d+), __partial_barrier_sync_phase_\d+\)", pc)))
    missing_ids = [i for i in partial_ids if not re.search(
        rf"__musa_async_init_arrival\({i},", pc)]
    if missing_ids:
        if len(partial_ids) != 2 or not all(i < 32 for i in partial_ids):
            raise RuntimeError("unrecognized partial barrier layout")
        marker = "  tl::fence_barrier_init();"
        if pc.count(marker) != 1:
            raise RuntimeError("cannot initialize missing partial barriers")
        initializers = "  if (threadIdx.x == 0) {\n" + "".join(
            f"    __musa_async_init_arrival({i}, 16, 0);\n" for i in missing_ids) + "  }\n"
        pc = pc.replace(marker, initializers + marker)

    # MP31's generated BF16 store otherwise wraps at the 2 GiB byte boundary.
    if pc.count('(store_left * 6144)') != 1:
        raise RuntimeError('unsupported prefill output index layout')
    pc = pc.replace('(store_left * 6144)', '((int64_t)store_left * 6144)')
    chunk_barrier = None
    if args.chunk_fence != 'none':
        pc, chunk_barrier = fence_chunks(pc, 2 if args.chunk_fence == 'pair' else 1)

    # Host lowering exposes the compiler-computed dynamic shared-memory size.
    sizes=re.findall(r'\[10\]\.v_int64\) = \(\(int64_t\)(\d+)\);',kk.adapter.get_host_source())
    if len(sizes)!=1:
        raise RuntimeError('unsupported KKT shared-memory launch metadata')
    kkt_smem=int(sizes[0])
    symbols = set(re.findall(r'void (tilelang_fused_chunk_gdn_prefill_\w+)\(', pc))
    if len(symbols) != 1:
        raise RuntimeError('unsupported MATE prefill symbol')
    symbol = symbols.pop()
    expected = ('const MUtensorDescriptor a_desc_3', 'const MUtensorDescriptor k_desc_0',
                'const MUtensorDescriptor k_desc_2', 'const MUtensorDescriptor q_desc_1',
                'const MUtensorDescriptor v_desc_4', 'int batch_size, int num_tokens)')
    if args.fp32_a:
        expected=('float* __restrict__ a', 'const MUtensorDescriptor k_desc_0',
                  'const MUtensorDescriptor k_desc_2','const MUtensorDescriptor q_desc_1',
                  'const MUtensorDescriptor v_desc_3','int batch_size, int num_tokens)')
    if not all(s in pc for s in expected):
        raise RuntimeError('unsupported MATE prefill device signature')
    if 'int data_batch_size, int num_chunks, int num_tokens)' not in kc:
        raise RuntimeError('unsupported MATE KKT device signature')
    (out/'prefill.cu').write_text(pc.replace(symbol, 'apxinf_mate_prefill_device'))
    (out/'kkt.cu').write_text(kc.replace('tilelang_kkt_solve_kernel_kernel', 'apxinf_mate_kkt_device'))
    source = out/'launcher.mu'
    launcher=r'''
#include <musa_runtime.h>
#include <musa.h>
#include "prefill.cu"
#include "kkt.cu"
static int descriptor(MUtensorDescriptor* d,const void* ptr,int n,int h,int width) {
  muuint64_t dims[4]={(muuint64_t)width,(muuint64_t)h,(muuint64_t)n,1};
  muuint64_t strides[3]={(muuint64_t)width*2,(muuint64_t)h*width*2,(muuint64_t)n*h*width*2};
  return (int)muTensorDescriptorEncode(d,MU_TENSOR_DESCRIPTOR_DATA_TYPE_BFLOAT16,
    4,const_cast<void*>(ptr),dims,strides,MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,0);
}
extern "C" int apxinf_qwen38_prefill_abi_version() {return 1;}
extern "C" int apxinf_qwen38_prefill_launch(
 const void* q,const void* k,const void* v,const void* g,const void* b,
 const void* initial,void* a,void* unused,void* o,void* final_state,int n,void* raw_stream) {
 if(!q||!k||!v||!g||!b||!initial||!a||!o||!final_state||n<1||n>262144)
   return (int)musaErrorInvalidValue;
 MUtensorDescriptor qd,kd,vd,ad;
 int rc=descriptor(&qd,q,n,16,128);if(rc)return rc;
 rc=descriptor(&kd,k,n,16,128);if(rc)return rc;
 rc=descriptor(&vd,v,n,48,128);if(rc)return rc;
 rc=descriptor(&ad,a,n,48,64);if(rc)return rc;
 auto stream=(musaStream_t)raw_stream;
 auto status=musaFuncSetAttribute(apxinf_mate_prefill_device,
   musaFuncAttributeMaxDynamicSharedMemorySize,163840);
 if(status!=musaSuccess)return (int)status;
 apxinf_mate_kkt_device<<<((n+63)/64)*48,128,KKT_SMEM,stream>>>(
   (bfloat16_t*)a,(const float*)b,kd,1,(n+63)/64,n);
 status=musaGetLastError();if(status!=musaSuccess)return (int)status;
 apxinf_mate_prefill_device<<<48,1024,163840,stream>>>(ad,(float*)b,
   (const float*)g,(const float*)initial,(float*)final_state,kd,kd,
   (bfloat16_t*)o,qd,vd,1,n);
 return (int)musaGetLastError();
}
'''
    if args.fp32_a:
        launcher=launcher.replace('abi_version() {return 1;}','abi_version() {return 2;}')
        launcher=launcher.replace(' rc=descriptor(&ad,a,n,48,64);if(rc)return rc;','')
        launcher=launcher.replace('(bfloat16_t*)a,(const float*)b,kd','(float*)a,(const float*)b,kd')
        launcher=launcher.replace('stream>>>(ad,(float*)b,','stream>>>((float*)a,(float*)b,')
    source.write_text(launcher.replace('KKT_SMEM',str(kkt_smem)))
    command = ['/usr/local/musa/bin/mcc',str(source),'-std=c++17','-shared','-fPIC',
               '--offload-arch=mp_31','-D__MUSA_ARCH_LIST__=310','-Od3',
               '-fno-signed-zeros','-fmusa-flush-denormals-to-zero',
               '-I'+env.TILELANG_TEMPLATE_PATH,'-I'+env.MUTLASS_INCLUDE_DIR,
               '-L/usr/local/musa/lib','-lmusart','-lmusa',
               '-o',str(out/'libapxinf_mate_prefill.so')]
    build_commands = []
    if args.mate_compile_flags:
        # These kernels have different scheduling/denormal policies upstream.
        # Keep separate translation units instead of merging their flags.
        declarations = '#include <tl_templates/musa/common.h>\n'
        for name, kernel in [('prefill', pk), ('kkt', kk)]:
            kernel_source = (out / (name + '.cu')).read_text()
            prototypes = re.findall(r'extern "C" __global__[^;{]+;', kernel_source)
            if len(prototypes) != 1:
                raise RuntimeError(f'unsupported {name} kernel declaration')
            declarations += prototypes[0] + '\n'
            flags = list(kernel.compile_flags or [])
            if not flags or not all(isinstance(flag, str) for flag in flags):
                raise RuntimeError(f'missing {name} MATE compiler flags')
            unit = out / (name + '_unit.mu')
            unit.write_text('#include "' + name + '.cu"\n')
            compile_command = [command[0], str(unit), '-std=c++17', '-c', '-fPIC',
                '--offload-arch=mp_31', '-D__MUSA_ARCH_LIST__=310',
                '-mllvm', '-mtgpu-alloc-shared-memory-from-zero=1', *flags,
                '-I'+env.TILELANG_TEMPLATE_PATH, '-I'+env.MUTLASS_INCLUDE_DIR,
                '-o', str(out / (name + '.o'))]
            subprocess.run(compile_command, check=True)
            build_commands.append(compile_command)
        source.write_text(source.read_text().replace(
            '#include "prefill.cu"\n#include "kkt.cu"', declarations))
        command[-2:-2] = [str(out / 'prefill.o'), str(out / 'kkt.o')]
    subprocess.run(command,check=True)
    build_commands.append(command)
    (out/'manifest.json').write_text(json.dumps({
        'sources':{str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                   for m in (prefill,kkt)}, 'command':command,
        'build_commands':build_commands,'mate_compile_flags':args.mate_compile_flags,
        'original_kkt_source':str(original_kkt),
        'original_kkt_sha256':hashlib.sha256(original_kkt.read_bytes()).hexdigest(),
        'original_prefill_source':str(original_prefill),
        'original_prefill_sha256':hashlib.sha256(original_prefill.read_bytes()).hexdigest(),
        'fp32_kkt':args.fp32_kkt,'ordered_gb':args.ordered_gb,'ordered_w':args.ordered_w,'chunk_fence':args.chunk_fence,
        'chunk_fence_barrier':chunk_barrier,'output_index_bits':64,'kkt_shared_memory':kkt_smem,
        'partial_barrier_ids':partial_ids,'initialized_missing_partial_barriers':missing_ids,
        'abi':2 if args.fp32_a else 1,'fp32_a':args.fp32_a,'state_layout':'VK','qk_normalized_by_caller':True,
        'log_decay':'natural log; fused scan inside MATE',
    },indent=2)+'\n')
    print(out/'libapxinf_mate_prefill.so')


if __name__ == '__main__':
    main()
