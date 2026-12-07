"""CPU-only validation for the fixed-condition OpenWAM benchmark bundle."""
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 2
CONTRACT = {"video_tokens":1080,"action_tokens":32,"context_tokens":513,
            "video_dim":3072,"action_dim":1024,"heads":24,"head_dim":128,
            "layers":30,"dtype":"bfloat16","linear_weight_layout":"in_out_contiguous"}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def tree_digest(path):
    root=Path(path)/'openwam'; h=hashlib.sha256()
    if not root.is_dir(): raise ValueError('reference source lacks openwam package')
    for p in sorted(root.rglob('*.py')):
        if p.relative_to(root).parts[0]=='train': continue
        h.update(str(p.relative_to(root)).encode()); h.update(bytes.fromhex(sha256(p)))
    return h.hexdigest()

def checked_path(root, relative, *, allow_external=False):
    p=Path(relative)
    if p.is_absolute() or '..' in p.parts: raise ValueError('unsafe resource path: '+str(p))
    out=(Path(root)/p).resolve()
    if not allow_external and not out.is_relative_to(Path(root).resolve()): raise ValueError('resource escapes bundle')
    return out

def native_specs():
    specs={}
    def add(key,shape,dtype='torch.bfloat16'):
        width={'torch.bfloat16':2,'torch.float32':4,'torch.bool':1}[dtype]
        specs[key]={'shape':list(shape),'dtype':dtype,'bytes':math.prod(shape)*width}
    for i in range(30):
        for side,dim,mlp in [('v',3072,14336),('a',1024,4096)]:
            def weight(name,shape):
                add(f'layer_{i:02d}/weights/{side}_{name.replace(".","_")}.bin',shape[::-1] if len(shape)==2 else shape)
            for kind in ['self_attn','cross_attn']:
                for proj in ['q','k','v','o']:
                    weight(f'{kind}.{proj}.weight',(dim,3072) if proj=='o' else (3072,dim))
                    weight(f'{kind}.{proj}.bias',(dim if proj=='o' else 3072,))
                for name in ['norm_q','norm_k']:weight(f'{kind}.{name}.weight',(3072,))
            weight('modulation',(1,6,dim))
            norm='norm3' if side=='v' else 'context_attn_norm'
            for suffix in ['weight','bias']:weight(norm+'.'+suffix,(dim,))
            for index,ni,no in [('0',dim,mlp),('2',mlp,dim)]:
                weight(f'ffn.{index}.weight',(no,ni));weight(f'ffn.{index}.bias',(no,))
    for name,shape in {'v_context':(513,3072),'a_context':(513,1024),'v_ones':(3072,),'v_zeros':(3072,),'a_ones':(1024,),'a_zeros':(1024,)}.items():
        add('shared/'+name+'.bin',shape)
    for side,tokens in [('v',1080),('a',32)]:
        for kind in ['cos','sin']:add(f'shared/{side}_'+('rope_' if side=='v' else '')+kind+'.bin',(tokens,64),'torch.float32')
        add(f'shared/{side}_context_mask.bin',(tokens,513),'torch.bool')
    add('shared/joint_mask.bin',(1112,1112),'torch.bool')
    return specs

def native_sizes():
    return {k:v['bytes'] for k,v in native_specs().items()}

def validate(bundle, *, checkpoint_dir, config, input_dir, reference_source):
    bundle=Path(bundle); m=json.loads((bundle/'manifest.json').read_text())
    if m.get('schema')!=SCHEMA or m.get('contract')!=CONTRACT:
        raise ValueError('unsupported bundle schema/shape/dtype contract')
    if m.get('weight_verification',{}).get('verified') is not True:
        raise ValueError('bundle lacks checkpoint tensor verification')
    inv=m.get('inventory',{})
    specs=native_specs()
    for rel,n in native_sizes().items():
        if rel not in inv or inv[rel].get('bytes')!=n:
            raise ValueError('missing or invalid native tensor: '+rel)
        spec=specs.get(rel)
        if spec and any(inv[rel].get(k)!=spec[k] for k in ('dtype','shape')):
            raise ValueError('native dtype/shape mismatch: '+rel)
    for rel,item in inv.items():
        p=checked_path(bundle,rel)
        if not p.is_file() or p.stat().st_size!=item['bytes'] or sha256(p)!=item['sha256']:
            raise ValueError('bundle integrity mismatch: '+rel)
    ck=checked_path(checkpoint_dir,m['checkpoint_name'],allow_external=True)
    checks={'checkpoint_sha256':ck, 'checkpoint_config_sha256':Path(checkpoint_dir)/'config.yaml',
            'config_sha256':Path(config), 'conditions_sha256':Path(input_dir)/'conditions.json',
            'first_frame_sha256':Path(input_dir)/'first_frame.png'}
    for key,path in checks.items():
        if not path.is_file() or sha256(path)!=m.get(key): raise ValueError('identity mismatch: '+key)
    if tree_digest(reference_source)!=m.get('reference_source_sha256'):
        raise ValueError('reference source changed since export')
    nm=m.get('normalizer',{})
    if nm.get('mode')=='none':
        if nm.get('output')!='raw_model_actions': raise ValueError('raw action contract missing')
    elif nm.get('mode')=='checkpoint':
        p=Path(checkpoint_dir)/'normalization_stats.npy'
        if not p.is_file() or sha256(p)!=nm.get('sha256'): raise ValueError('normalizer mismatch')
    else: raise ValueError('unknown normalizer contract')
    return m


def validate_benchmark_request(modes, warmup, repeats):
    selected = [m.strip() for m in modes.split(",") if m.strip()]
    allowed = {"baseline", "deploy_nocache", "deploy_cache"}
    if not selected or len(selected) != len(set(selected)) or set(selected) - allowed:
        raise ValueError("--modes must contain unique supported modes")
    if warmup < 0 or repeats < 1:
        raise ValueError("--warmup must be nonnegative and --repeats must be positive")
    return selected
