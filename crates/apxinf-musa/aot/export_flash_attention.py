"""Build MATE MP31 FlashAttention for ApxInf's contiguous BF16 GQA cache.

Reads the installed MATE template and headers in place, generates a raw-pointer
launcher without its TVM/Python wrapper, and writes only --output-dir.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--decode-splits', type=int, default=1, choices=[1, 2, 4, 8, 16, 32, 64])
    args = p.parse_args()
    from jinja2 import Template, StrictUndefined
    from mate.jit import env
    from mate.jit.attention.fmha.fmha_utils import _get_fwd_kernel_config
    from mate.jit.attention.fmha.fmha_fwd import _get_fmha_fwd_extra_cuda_cflags
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    template_path = env.MATE_TEMPLATE_DIR/'attention/fmha/fwd_kern.j2'
    template = template_path.read_text()
    functions = []
    configs = []
    for name, nq in [('prefill',10000),('decode',1)]:
        tm,tn,sk,sv,dk,dv,cq,cv,td,pack = _get_fwd_kernel_config(
            nq,6,256,256,2,None,False,False,False)
        keys = ['has_qv','only_qv','has_max_logits','has_cu_seqlens_q','has_cu_seqlens_k',
                'has_seqused_q','has_seqused_k','has_cu_seqlens_k_new','has_kv_batch_idx',
                'has_leftpad_k','has_q_descale','has_k_descale','has_v_descale','paged_kv',
                'has_softcap','is_append_kv','has_learnable_sink','is_local','use_lsu_load_k',
                'use_lsu_load_v','is_rotary','is_rotary_interleaved','has_seqlens_rotary',
                'has_metadata','enable_cp','has_attention_chunk']
        cfg = dict.fromkeys(keys,False)
        cfg.update(func_name='unused',head_ratio=6,is_causal=True,tile_m=tm,tile_n=tn,
                   head_dim_qk=dk,head_dim_vo=dv,stages_k=sk,stages_v=sv,
                   consumers_qk=cq,consumers_pv=cv,tile_head_dim=td,is_packgqa=pack,
                   is_even_headdim=True,element='mutlass::bfloat16_t')
        cfg['has_metadata'] = name == 'decode' and args.decode_splits > 1
        rendered = Template(template,undefined=StrictUndefined).render(**cfg)
        types = rendered[rendered.index('  // FMHA config'):rendered.index('  ffi::MUSADeviceGuard')]
        types = types.replace('int num_split = IsSplit ? num_splits : 1;', 'int num_split = 1;')
        body = rendered[rendered.index('  int seqlen_q_mainloop'):rendered.index('  return ffi::Array',rendered.index('  int seqlen_q_mainloop'))]
        body = body.replace('IsRotary ? static_cast<int>(rotary_cos.value().size(0)) : 0','0')
        body = body.replace('HasMaxLogits ? static_cast<float*>(max_logits.value().data_ptr()) : nullptr','nullptr')
        body = body.replace('(IsSplit && HasMaxLogits) ? static_cast<float*>(max_logits_accum.data_ptr()) : nullptr','nullptr')
        body = body.replace('cp_tot_seqused_k.has_value()\n                        ? static_cast<uint32_t const*>(cp_tot_seqused_k.value().data_ptr())\n                        : nullptr','nullptr')
        body = body.replace('  musaStream_t stream = static_cast<musaStream_t>(TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));','')
        body = body.replace('  MATE_CHECK_MUSA_KERNEL_LAUNCH();','  return (int)musaGetLastError();')
        if name == 'decode' and args.decode_splits > 1:
            body = body.replace('  return (int)musaGetLastError();', '''  int launch_status = (int)musaGetLastError();
  if (launch_status) return launch_status;
  if (params.num_splits > 1) combine_decode<<<24,256,0,stream>>>(partial_o,partial_lse,static_cast<mutlass::bfloat16_t*>(o),lse,params.num_splits);
  return (int)musaGetLastError();''')

        split_setup = ''
        if name == 'decode' and args.decode_splits > 1:
            split_setup = f'''
  params.num_splits = std::min({args.decode_splits}, (nk + TileN - 1) / TileN);
  int* metadata=reinterpret_cast<int*>(lse + 24);
  num_splits_dynamic_ptr=metadata; batch_table_ptr=metadata+1; num_m_blocks_ptr=metadata+2;
  init_decode_metadata<<<1,1,0,stream>>>(metadata,params.num_splits);
  float* partial_o = lse + 28;
  float* partial_lse = partial_o + 24 * params.num_splits * 256;
  params.oaccum_ptr = partial_o; params.softmax_lseaccum_ptr = partial_lse;
  params.oaccum_split_stride=256; params.oaccum_head_stride=params.num_splits*256;
  params.oaccum_batch_stride=24*params.num_splits*256; params.oaccum_row_stride=256;
  params.lseaccum_split_stride=1; params.lseaccum_head_stride=params.num_splits;
  params.lseaccum_batch_stride=24*params.num_splits;
'''
        # Only the raw kernel types/arguments are reused. No ffi allocations,
        # tensor wrappers, scheduler modules, or external engine are executed.
        functions.append('static int run_'+name+r'''(const void* q,const void* k,const void* v,
 void* o,float* lse,int nq,int nk,musaStream_t stream) {
'''+types+r'''
  int mp_count=0,device=0;
  auto status=musaGetDevice(&device);if(status!=musaSuccess)return (int)status;
  status=musaDeviceGetAttribute(&mp_count,musaDevAttrMultiProcessorCount,device);
  if(status!=musaSuccess)return (int)status;
  int window_size_left=nk-1,window_size_right=0,attention_chunk=0,cp_world_size=1,cp_rank=0;
  int32_t *num_splits_dynamic_ptr=nullptr,*batch_table_ptr=nullptr,*num_m_blocks_ptr=nullptr;
  mate::attention::fmha::FmhaFwdParams params{};
  params.q_ptr=const_cast<void*>(q);params.k_ptr=const_cast<void*>(k);params.v_ptr=const_cast<void*>(v);
  params.o_ptr=o;params.softmax_lse_ptr=lse;
  params.q_batch_stride=(int64_t)nq*24*256;params.k_batch_stride=(int64_t)nk*4*256;
  params.v_batch_stride=params.k_batch_stride;params.o_batch_stride=params.q_batch_stride;
  params.q_row_stride=24*256;params.k_row_stride=4*256;params.v_row_stride=4*256;
  params.q_head_stride=256;params.k_head_stride=256;params.v_head_stride=256;
  params.v_dim_stride=1;params.o_row_stride=24*256;params.o_head_stride=256;
  params.lse_batch_stride=24*nq;params.lse_head_stride=nq;
  params.h=24;params.h_k=4;params.b=1;params.b_k=1;
  params.seqlen_q=nq;params.seqlen_k=nk;params.total_q=nq;params.total_k=nk;
  params.d=256;params.d_rounded=256;params.dv=256;params.dv_rounded=256;
  params.scale_softmax=0.0625f;params.num_mp=mp_count;params.num_splits=1;
  params.is_causal=true;params.window_size_left=nk-1;params.window_size_right=0;
'''+split_setup+body+'}\n')
        configs.append(cfg)
    includes = template[:template.index('ffi::Array')]
    includes = '\n'.join(line for line in includes.splitlines()
                         if 'tvm/' not in line and 'op_utils.hpp' not in line and 'using namespace tvm' not in line)
    combine = r'''
__global__ void init_decode_metadata(int* metadata,int splits) {
 metadata[0]=splits;metadata[1]=0;metadata[2]=1;
}
// Stable softmax merge of independently normalized KV partitions.
__global__ void combine_decode(const float* partial,const float* scores,
 mutlass::bfloat16_t* out,float* lse,int splits) {
 const int h=blockIdx.x,d=threadIdx.x;
 float maximum=-INFINITY;
 for(int s=0;s<splits;++s)maximum=fmaxf(maximum,scores[h*splits+s]);
 float denominator=0.f,value=0.f;
 for(int s=0;s<splits;++s){
   const float score=scores[h*splits+s];
   const float weight=isfinite(score)?expf(score-maximum):0.f;
   denominator+=weight;
   if(weight>0.f)value+=weight*partial[(h*splits+s)*256+d];
 }
 out[h*256+d]=mutlass::bfloat16_t(denominator>0.f?value/denominator:0.f);
 if(d==0)lse[h]=denominator>0.f?maximum+logf(denominator):-INFINITY;
}
'''
    code = '#include <musa_runtime.h>\n#include <algorithm>\n'+includes+'\n'+combine+''.join(functions)+r'''
extern "C" int apxinf_qwen38_attention_abi_version(){return 2;}
extern "C" int apxinf_qwen38_attention_launch_v2(const void* q,const void* k,const void* v,
 void* o,void* lse,int nq,int nk,void* stream) {
 if(!q||!k||!v||!o||!lse||nq<1||nk<nq||nk>262144)return (int)musaErrorInvalidValue;
 return nq==1 ? run_decode(q,k,v,o,(float*)lse,nq,nk,(musaStream_t)stream)
              : run_prefill(q,k,v,o,(float*)lse,nq,nk,(musaStream_t)stream);
}
'''
    if args.decode_splits > 1:
        code = code.replace('abi_version(){return 2;}', 'abi_version(){return 3;}')
        code = code.replace('apxinf_qwen38_attention_launch_v2(', 'apxinf_qwen38_attention_launch_v3(')
        code += f'\nextern \"C\" unsigned long long apxinf_qwen38_attention_scratch_floats(int nq,int nk){{return nq==1 ? 28ULL+24ULL*{args.decode_splits}*257 : 24ULL*nq;}}\n'
    source = out/'flash_attention.mu'
    source.write_text(code)
    command = ['/usr/local/musa/bin/mcc',str(source),'-std=c++17','-shared','-fPIC',
               '--offload-arch=mp_31','-D__MUSA_ARCH_LIST__=310',
               *_get_fmha_fwd_extra_cuda_cflags(configs[0]),
               '-I'+str(env.MATE_INCLUDE_DIR),'-I'+str(env.MUTLASS_INCLUDE_DIR),
               '-L/usr/local/musa/lib','-lmusart','-lmusa',
               '-o',str(out/'libapxinf_mate_attention.so')]
    subprocess.run(command,check=True)
    (out/'manifest.json').write_text(json.dumps({
        'template':str(template_path),'template_sha256':hashlib.sha256(template.encode()).hexdigest(),
        'command':command,'configs':configs,'abi':3 if args.decode_splits > 1 else 2,'decode_splits':args.decode_splits,'kv_layout':'contiguous BSHD',
        'mask':'suffix-aligned causal','runtime':'MUSA only; no Python/TVM/vLLM',
    },indent=2)+'\n')
    print(out/'libapxinf_mate_attention.so')


if __name__ == '__main__':
    main()
