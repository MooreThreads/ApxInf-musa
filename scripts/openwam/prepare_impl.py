"""GPU resource preparation, imported only after argument parsing."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from tensor_layout import checkpoint_weight_to_native
import torch
from PIL import Image
from omegaconf import OmegaConf
from safetensors import safe_open
from resources import CONTRACT, SCHEMA, checked_path, native_sizes, native_specs, sha256, tree_digest

def prepare(args):
    out=args.out.resolve()
    if out.exists(): raise ValueError('output must be a new directory: '+str(out))
    checkpoint_dir=args.checkpoint_dir.resolve()
    checkpoint=checked_path(checkpoint_dir,args.checkpoint_name,allow_external=True)
    saved_cfg=OmegaConf.load(checkpoint_dir/'config.yaml')
    mode=OmegaConf.select(saved_cfg,'dataloader.normalize_mode')
    if mode in (None,'none') and not args.allow_raw_actions:
        raise ValueError('checkpoint has no root normalizer; explicitly use --allow-raw-actions for numerical validation only')
    stats=checkpoint_dir/'normalization_stats.npy'
    if mode not in (None,'none') and not stats.is_file(): raise ValueError('enabled normalizer requires normalization_stats.npy')
    sys.path.insert(0,str(args.reference_source.resolve()))
    from openwam.deploy.model_loader import load_from_checkpoint_dir
    from openwam.deploy.engine import JointInferenceEngine
    _, model=load_from_checkpoint_dir(str(checkpoint_dir),device=args.device,ckpt_name=args.checkpoint_name)
    cfg=OmegaConf.load(args.config)
    if 'optimization' not in cfg or cfg.optimization is None:
        cfg.optimization=OmegaConf.create({})
    cfg.optimization.enable_compile=False
    cfg.inference.num_inference_steps=10
    cfg.inference.shift=5.
    cfg.inference.shift_video=5.
    model.eval()
    engine=JointInferenceEngine(cfg=cfg,architecture=model)
    cond=json.loads((args.input_dir/'conditions.json').read_text())
    if len(model.video_backbone.dit.blocks)!=30 or len(model.action_backbone.blocks)!=30:
        raise ValueError('native path requires exactly 30 blocks')
    from common import to_u16, build_joint_mask
    import hashlib
    inventory={}; comparisons=[]
    out.mkdir(parents=True)
    def write_tensor(rel,tensor,source=None):
        tensor=tensor.detach().contiguous()
        if tensor.dtype==torch.bfloat16: arr=to_u16(tensor)
        elif tensor.dtype==torch.bool: arr=tensor.cpu().numpy().astype(np.uint8)
        elif tensor.dtype==torch.float32: arr=tensor.cpu().numpy()
        else: raise ValueError('unsupported exported dtype: '+str(tensor.dtype))
        p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);arr.tofile(p)
        inventory[rel]={'bytes':p.stat().st_size,'sha256':sha256(p),'shape':list(tensor.shape),'dtype':str(tensor.dtype),'source':source}
    with safe_open(str(checkpoint),framework='pt',device='cpu') as sf:
        for i in range(30):
            for side,block,prefix in [('v',model.video_backbone.dit.blocks[i],f'video_backbone.dit.blocks.{i}.'),('a',model.action_backbone.blocks[i],f'action_backbone.blocks.{i}.')]:
                for name,t in block.state_dict().items():
                    key=prefix+name
                    raw=sf.get_tensor(key).to(torch.bfloat16).contiguous()
                    actual=t.detach().to(device='cpu',dtype=torch.bfloat16).contiguous()
                    if raw.shape!=actual.shape or not torch.equal(raw.view(torch.uint8),actual.view(torch.uint8)):
                        raise ValueError('checkpoint/model tensor mismatch: '+key)
                    rel=f'layer_{i:02d}/weights/{side}_{name.replace(chr(46),chr(95))}.bin'
                    write_tensor(rel,checkpoint_weight_to_native(actual),key)
                    inventory[rel]['source_shape']=list(actual.shape)
                    inventory[rel]['transform']='transpose_2d' if actual.ndim==2 else 'identity'
                    comparisons.append(key)
            print('Verified checkpoint block',i,flush=True)
    original=model.forward; captured=False
    class Captured(Exception): pass
    driver=getattr(model,"_mot_driver",None) or model.build_mot_driver()
    def capture(action_latents, action_timestep, *, proprio=None, **pipeline_inputs):
        nonlocal captured
        pipeline_inputs=model._append_proprio_context_token(dict(pipeline_inputs),proprio)
        context=pipeline_inputs.get("context")
        context_mask=pipeline_inputs.get("context_mask")
        if context is not None and context_mask is None and pipeline_inputs.get("seq_lens") is not None:
            seq_lens=pipeline_inputs["seq_lens"].to(device=context.device)
            positions=torch.arange(context.shape[1],device=context.device)
            context_mask=positions.unsqueeze(0)<seq_lens.unsqueeze(1)
        pipeline_inputs.setdefault("force_per_token_t_mod",True)
        pipeline_inputs.setdefault("zero_clean_prefix_t_mod",True)
        vs=model.video_backbone.prepare(use_gradient_checkpointing=False,use_gradient_checkpointing_offload=False,**pipeline_inputs)
        ac=model.action_backbone.prepare_state(action_latents,action_timestep,context=context,context_mask=context_mask)
        payload=ac.payload
        if list(vs.hidden_states.shape)!=[1,1080,3072] or list(payload.x_action.shape)!=[1,32,1024]:
            raise ValueError('unsupported token shape')
        vct,act=vs.context,payload.context
        if list(vct.shape)!=[1,513,3072] or list(act.shape)!=[1,513,1024]: raise ValueError('unsupported context shape')
        freq=vs.rope_freqs.squeeze(1);cr=freq.real.float();si=freq.imag.float()
        vc=vs.context_mask;am=payload.context_mask
        if vc is None: vm=torch.ones((1080,513),dtype=torch.bool)
        else:
            vm=vc[0] if vc.dim()==3 else vc[0].unsqueeze(0).expand(1080,-1)
        if am is None: amask=torch.ones((32,513),dtype=torch.bool)
        else: amask=am[0] if am.dim()==3 else am[0].unsqueeze(0).expand(32,-1)
        mask=build_joint_mask(driver,vs,ac,{})
        shared={'v_context':vct[0].to(torch.bfloat16),'a_context':act[0].to(torch.bfloat16),'v_rope_cos':cr,'v_rope_sin':si,
                'a_cos':payload.action_freqs.real.float(),'a_sin':payload.action_freqs.imag.float(),
                'v_context_mask':vm.bool(),'a_context_mask':amask.bool(),'joint_mask':mask.bool(),
                'v_ones':torch.ones(3072,dtype=torch.bfloat16),'v_zeros':torch.zeros(3072,dtype=torch.bfloat16),
                'a_ones':torch.ones(1024,dtype=torch.bfloat16),'a_zeros':torch.zeros(1024,dtype=torch.bfloat16)}
        for name,t in shared.items(): write_tensor('shared/'+name+'.bin',t)
        captured=True
        raise Captured()
    model.forward=capture
    image=Image.open(args.input_dir/'first_frame.png').convert('RGB')
    inputs={'first_frame_image':[image],'prompt':cond['prompt'],'proprio':torch.tensor(cond['proprio'],dtype=torch.float32),
            'seed':args.seed,'height':image.height,'width':image.width,'decode_video':False}
    try:
        with torch.inference_mode(): engine.generate(inputs)
    except Captured: pass
    finally: model.forward=original
    if not captured: raise ValueError('model forward capture not reached')
    specs=native_specs()
    for rel,size in native_sizes().items():
        if rel not in inventory or inventory[rel]['bytes']!=size: raise ValueError('native resource layout mismatch: '+rel)
        spec=specs[rel]
        if any(inventory[rel].get(k)!=spec[k] for k in ('shape','dtype')): raise ValueError('native dtype/shape mismatch: '+rel)
    try: revision=subprocess.check_output(['git','-C',str(args.reference_source),'rev-parse','HEAD'],text=True).strip()
    except subprocess.CalledProcessError: revision='unknown'
    m={'schema':SCHEMA,'contract':CONTRACT,'checkpoint_name':args.checkpoint_name,
       'checkpoint_sha256':sha256(checkpoint),'checkpoint_config_sha256':sha256(checkpoint_dir/'config.yaml'),
       'config_sha256':sha256(args.config),'conditions_sha256':sha256(args.input_dir/'conditions.json'),
       'first_frame_sha256':sha256(args.input_dir/'first_frame.png'),'reference_revision':revision,
       'reference_source_sha256':tree_digest(args.reference_source),'seed':args.seed,
       'normalizer':({'mode':'none','output':'raw_model_actions'} if mode in (None,'none') else {'mode':'checkpoint','sha256':sha256(stats)}),
       'input_provenance':cond.get('provenance',{'task':'unknown','episode':'unknown','frame':'unknown'}),
       'weight_verification':{'verified':True,'tensor_count':len(comparisons),'comparison':'checkpoint cast to BF16 vs loaded model byte-exact; then transpose all 2D tensors for native storage','keys':comparisons},'inventory':inventory}
    source_dir=Path(__file__).resolve().parent
    try:
        generator_revision=subprocess.check_output(['git','-C',str(source_dir),'rev-parse','HEAD'],text=True).strip()
    except subprocess.CalledProcessError:
        generator_revision='unknown'
    m['generator']={'revision':generator_revision,'sources':{name:sha256(source_dir/name) for name in ['prepare.py','prepare_impl.py','resources.py','tensor_layout.py','common.py']}}
    m['reference_digest_scope']='openwam Python sources excluding openwam/train'
    m['resolved_optimization']=OmegaConf.to_container(cfg.optimization,resolve=True)
    (out/'manifest.json').write_text(json.dumps(m,indent=2))
    print(json.dumps({'bundle':str(out),'verified_tensors':len(comparisons),'normalizer':m['normalizer'],'contract':CONTRACT},indent=2))
