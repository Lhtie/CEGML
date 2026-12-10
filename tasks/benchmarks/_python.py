"""Shared Python extraction, execution and per-input timeout utilities."""
import ast
import re
import signal
from contextlib import contextmanager
from functools import lru_cache
from modeling.response import all_tags

@contextmanager
def _time_limit(seconds=1):
    def timeout(_signum, _frame):
        raise TimeoutError("Candidate execution timed out")
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

def extract_program(response):
    response = response or ''
    sources = all_tags(response, 'ans')
    sources = sources or [response.split('assistantfinal')[-1].strip()]
    for source in reversed(sources):
        fences = re.findall(r'```(?:python)?\s*\n(.*?)```', source, re.S)
        source = (fences[-1] if fences else source).strip()
        try:
            program_function(source)
        except (ValueError, SyntaxError):
            continue
        return source
    return None

def program_function(source):
    tree = ast.parse(source)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    name = 'fn' if 'fn' in functions else 'transform'  # historical log compatibility
    if name not in functions:
        raise ValueError('Expected Python function fn(x)')
    function = functions[name]
    if len(function.args.posonlyargs) + len(function.args.args) != 1:
        raise ValueError('Expected a function taking one positional input')
    if function.decorator_list or function.args.defaults or function.args.kw_defaults:
        raise ValueError('Expected an undecorated function without default arguments')
    return tree, name

@lru_cache(maxsize=128)
def compiled_code(source):
    tree, name = program_function(source)
    return compile(tree, '<list-function-candidate>', 'exec'), name

def execute_program(source, x):
    """Normal Python execution, like the author executor; caller enforces timeout.

    No task-language allowlist. This is not a security sandbox. Create a fresh
    namespace on each call to avoid state leaking between independent examples.
    """
    code, name = compiled_code(source)
    namespace = {}
    exec(code, namespace)
    return namespace[name](x)

def extract_candidates(response, extractor, multiple=False):
    if not multiple:
        return extractor(response)
    sources = all_tags(response, "ans")
    if not sources:
        sources = re.findall(r"```(?:python)?\s*\n(.*?)```", response or "", re.S)
    return [program for source in sources if (program := extractor(source)) is not None]
