"""Reproducible, setting-level difficulty proxies; no model dependencies.

All local IDs are annotated. Equal rank bands are sampling strata, not proofs
of semantic minimality or empirically calibrated LLM difficulty.
"""
from functools import lru_cache
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'benchmark_difficulty_v1'
CATALOG = ROOT/'datasets/benchmarks/difficulty_catalog.json'

from tasks.benchmarks import get_task_module

SCHEMES = {name: get_task_module(name).DIFFICULTY_SCHEME for name in
           ('cryptography', 'list_functions', 'instruction_induction', 'scan', 'ilp')}


def build_catalog():
    entries=[]; fingerprints={}
    for definition in (Path(__file__),):
        fingerprints[str(definition.relative_to(ROOT))]=hashlib.sha256(definition.read_bytes()).hexdigest()
    def read(path):
        raw=path.read_bytes();fingerprints[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
        return raw.decode()
    def add(task,ident,level,features):
        entries.append({'task':task,'id':ident,'tier':f'L{level}','level':level,
                        'levels':SCHEMES[task]['levels'],'axis':SCHEMES[task]['axis'],
                        'proxy':True,'features':features})
    for task in SCHEMES:
        module = get_task_module(task)
        read(Path(module.__file__))
        for ident, level, features in module.difficulty_entries(read):
            add(task, ident, level, features)
    entries.sort(key=lambda e:(e['task'],e['level'],e['id']))
    if len({(e['task'],e['id']) for e in entries})!=len(entries):raise ValueError('Duplicate setting IDs')
    return {'version':VERSION,'scope':'active_setting_IDs_runtime_GT_data_crypto_list_scan_ILP','empirically_calibrated':False,
            'schemes':SCHEMES,'source_sha256':fingerprints,
            'counts':{task:dict(sorted(Counter(e['tier'] for e in entries if e['task']==task).items())) for task in SCHEMES},
            'settings':entries}


@lru_cache(maxsize=1)
def catalog():
    return json.loads(CATALOG.read_text())


@lru_cache(maxsize=1)
def _lookup():
    return {(e['task'],e['id']):e for e in catalog()['settings']}


def annotation(task,ident):
    if task=='cryptography' and ':' not in ident:ident+=':0'
    entry=_lookup().get((task,ident))
    if entry is None:raise ValueError(f'Missing difficulty metadata: {task}/{ident}; regenerate benchmarks.difficulty')
    return {'catalog_version':VERSION,**{k:v for k,v in entry.items() if k!='task'}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(CATALOG))
    args=parser.parse_args(argv)
    result=build_catalog();path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'settings':len(result['settings']),'counts':result['counts'],'output':str(path)},ensure_ascii=False))


if __name__=='__main__':main()
