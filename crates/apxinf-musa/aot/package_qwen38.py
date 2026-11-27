#!/usr/bin/env python3
"""Package validated AOT providers and GEMM tactics as relocatable runtime assets.

Compile with the existing export scripts; this packaging step uses no GPU and
never copies model weights or reference source trees. Inference needs no Python.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(args):
    sources = {
        'gdn_decode': args.gdn_decode.resolve(),
        'gdn_prefill': args.gdn_prefill.resolve(),
        'attention': args.attention.resolve(),
    }
    for path in [*sources.values(), args.tactics, args.qualification]:
        if not path.is_file():
            raise ValueError(f'missing input: {path}')
    qualification = json.loads(args.qualification.read_text())
    if qualification.get('passed') is not True or qualification.get('greedy_matches') != 32:
        raise ValueError('package requires a successful independent 32-step oracle report')
    limit=qualification.get('max_relative_l2_limit')
    if not isinstance(limit,(int,float)) or not 0 < limit <= 0.03:
        raise ValueError('package requires the original relative-L2 limit of at most 0.03')
    # Bind the oracle to its measured tactics rather than merely accepting any
    # successful report from a different provider policy.
    oracle_manifest = json.loads((args.qualification.parent/'manifest.json').read_text())
    if oracle_manifest.get('tactics_sha256') != sha256(args.tactics):
        raise ValueError('GEMM tactics do not match the independent oracle manifest')
    db = json.loads(args.tactics.read_text())
    if not db.get('kernel_build_id') or not db.get('records'):
        raise ValueError('expected nonempty tactics with a kernel build fingerprint')
    for record in db['records']:
        if record['m'] == 1 and (record['k'],record['n']) == (17408,5120):
            if record['backend'] != 'mublas':
                raise ValueError('qualified decode down projection must retain muBLAS')
    destination = args.output_dir.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f'refusing to overwrite an existing bundle: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    names = {'gdn_decode':'libmate_direct.so',
             'gdn_prefill':'libapxinf_mate_prefill.so',
             'attention':'libapxinf_mate_attention.so'}
    for key, source in sources.items():
        shutil.copy2(source, destination/names[key])
    shutil.copy2(args.tactics, destination/'tactics.json')
    manifest = {'schema':1,'target':'mp31','libraries':names,'tactics':'tactics.json',
                'kernel_build_id':db['kernel_build_id'],
                'qualification_sha256':sha256(args.qualification),
                'sha256':{name:sha256(destination/name) for name in [*names.values(),'tactics.json']}}
    # Publish the discovery marker last, after every library has been copied.
    (destination/'bundle.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gdn-decode',type=Path,required=True)
    parser.add_argument('--gdn-prefill',type=Path,required=True)
    parser.add_argument('--attention',type=Path,required=True)
    parser.add_argument('--tactics',type=Path,required=True)
    parser.add_argument('--qualification',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    package(parser.parse_args())


if __name__=='__main__':
    main()
