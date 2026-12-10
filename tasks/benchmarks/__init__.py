"""Task-owned benchmark implementations with a stable shared public entry point."""
from importlib import import_module
from ._base import BenchmarkTask, OracleResult

TASK_MODULES = {
    'cryptography': ('cryptography', 'CryptographyTask'),
    'list_functions': ('list_functions', 'ListFunctionsTask'),
    'instruction_induction': ('instruction_induction', 'InstructionInductionTask'),
    'scan': ('scan', 'ScanTask'),
    'ilp': ('ilp', 'ILPTask'),
}


def get_task_class(kind):
    if kind not in TASK_MODULES:
        raise ValueError(f'Unknown benchmark: {kind}')
    return getattr(get_task_module(kind), TASK_MODULES[kind][1])


def get_task_module(kind):
    if kind not in TASK_MODULES:
        raise ValueError(f'Unknown benchmark: {kind}')
    return import_module(f'{__name__}.{TASK_MODULES[kind][0]}')


def default_benchmark_ids():
    return {kind: get_task_class(kind).default_id for kind in TASK_MODULES}


__all__ = ['BenchmarkTask', 'OracleResult', 'get_task_class', 'get_task_module', 'default_benchmark_ids']
