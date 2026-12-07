"""Validate resource identity before importing GPU libraries, then benchmark."""
import argparse
import sys
from pathlib import Path
from resources import validate, validate_benchmark_request

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['resources','checkpoint-dir','config','input-dir','reference-source','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--library',type=Path,help='Required for cand/both; optional for reference-only gold')
    p.add_argument('--path',choices=['both','ref','cand'],default='both')
    p.add_argument('--modes',default='baseline,deploy_nocache,deploy_cache')
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--graph',choices=['off','on'],default='off')
    p.add_argument('--alloc-cache',choices=['on','off'],default='on')
    p.add_argument('--trace-cache',action='store_true')
    p.add_argument('--steps',type=int,default=10)
    p.add_argument('--shift',type=float,default=5.)
    p.add_argument('--shift-video',type=float,default=5.)
    a=p.parse_args()
    try: validate_benchmark_request(a.modes, a.warmup, a.repeats)
    except ValueError as exc: p.error(str(exc))
    if a.path!='ref' and (a.library is None or not a.library.is_file()): p.error('candidate requires an existing --library')
    if a.steps!=10 or a.shift!=5. or a.shift_video!=5.: p.error('validated schedule is 10 steps, shift=5/5')
    if a.out.exists(): p.error('--out must be a new directory')
    m=validate(a.resources,checkpoint_dir=a.checkpoint_dir,config=a.config,input_dir=a.input_dir,reference_source=a.reference_source)
    sys.path.insert(0,str(a.reference_source.resolve()))
    import common as base
    base.CKPT=str(a.checkpoint_dir.resolve());base.SRC=a.input_dir.resolve();base.CHAIN_WEIGHTS=a.resources.resolve();base.DEVICE='musa:0'
    base.RESOURCE_MANIFEST = m
    base.RESOURCE_MANIFEST_PATH = a.resources.resolve() / 'manifest.json'
    import runtime as hybrid
    hybrid.INPROC_LIB=a.library.resolve() if a.library else Path('/nonexistent/reference-only-library')
    import benchmark_impl as bench
    sys.argv=[sys.argv[0],'--out',str(a.out),'--config',str(a.config),'--checkpoint-name',m['checkpoint_name'],
              '--seed',str(m['seed']),'--path',a.path,'--modes',a.modes,'--warmup',str(a.warmup),'--repeats',str(a.repeats),
              '--steps',str(a.steps),'--shift',str(a.shift),'--shift-video',str(a.shift_video),'--graph',a.graph,'--alloc-cache',a.alloc_cache]
    if a.trace_cache: sys.argv.append('--trace-cache')
    raise SystemExit(bench.main())

if __name__=='__main__': main()
