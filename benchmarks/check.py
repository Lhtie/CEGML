"""Read-only benchmark readiness checks; never load weights or call a model API."""
import argparse
import hashlib
import importlib.util
import json
import sys

from .run_suite import TASKS, settings


def environment_issues(tasks, mkey, runner='icl_gen'):
    required = {'torch','transformers','openai','tiktoken'}
    if mkey == 'gpt-oss':
        required.add('vllm')
    if runner != 'icl' and set(tasks) & {'cryptography','list_functions','ilp'}:
        required.add('cvc5')
    missing = sorted(name for name in required if importlib.util.find_spec(name) is None)
    issues = [f'Missing Python packages in {sys.executable}: '+', '.join(missing)] if missing else []
    if mkey == 'gpt-oss' and 'torch' not in missing:
        try:
            import torch
            count = torch.cuda.device_count()
            if count < 2:
                issues.append(f'gpt-oss-120b uses tensor_parallel_size=2; CUDA-visible GPUs: {count}')
        except Exception as exc:
            issues.append(f'CUDA runtime check failed: {type(exc).__name__}: {exc}')
    provider = ('together' if mkey.startswith(('gpt-oss-api','qw3-235b')) else
                'openai' if mkey.startswith('gpt') and mkey!='gpt-oss' else
                'deepseek' if mkey.startswith('ds') else
                'google' if mkey.startswith('gm') else 'claude' if mkey.startswith('cl') else None)
    if provider:
        try:
            from keysecrets import api_key
            configured = api_key.get(provider) if isinstance(api_key,dict) else api_key
            if not configured:
                issues.append(f'API credential is missing for provider {provider}')
        except (ImportError,AttributeError):
            issues.append(f'Cannot load API credential configuration for provider {provider}')
    return issues


def require_environment(tasks,mkey,runner='icl_gen'):
    issues = environment_issues(tasks,mkey,runner)
    if issues:
        raise RuntimeError('Benchmark preflight failed:\n- '+'\n- '.join(issues))


def catalog_issues():
    from .difficulty import CATALOG, ROOT, VERSION
    data = json.loads(CATALOG.read_text())
    issues = []
    if data['version'] != VERSION:
        issues.append('Difficulty catalog version is stale; run python -m benchmarks.difficulty')
    for name,digest in data['source_sha256'].items():
        path = ROOT/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            issues.append(f'Difficulty source changed: {name}; run python -m benchmarks.difficulty')
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mkey',default='gpt-oss')
    parser.add_argument('--runner',choices=('icl','icl_gen','both'),default='icl_gen')
    parser.add_argument('--task',nargs='+',choices=TASKS,default=list(TASKS))
    parser.add_argument('--data-only',action='store_true',help='Skip Python/model environment checks')
    args = parser.parse_args(argv)
    issues = []
    try:
        inventory = settings('all',args.task)
        issues.extend(catalog_issues())
        print('Task inventory: '+json.dumps({task:sum(t==task for t,_ in inventory) for task in args.task}))
    except (OSError,ValueError,KeyError) as exc:
        issues.append(f'Dataset/catalog validation failed: {exc}')
    if not args.data_only:
        issues.extend(environment_issues(args.task,args.mkey,args.runner))
    print('Python: '+sys.executable)
    for issue in issues:
        print('FAIL: '+issue)
    if not issues:
        print('PASS: dataset inventory/catalog checked.' if args.data_only else
              'PASS: local prerequisites checked; model weights/API requests were not executed.')
    return int(bool(issues))


if __name__=='__main__':
    raise SystemExit(main())
