"""Prepare a verified fixed-condition bundle; --help never imports torch."""
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint-dir','config','input-dir','reference-source','out']:
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--checkpoint-name',required=True)
    p.add_argument('--device',default='musa:0')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--allow-raw-actions',action='store_true',help='Explicitly accept absent normalizer; output is not an executable robot command')
    args=p.parse_args()
    from prepare_impl import prepare
    prepare(args)

if __name__=='__main__': main()
