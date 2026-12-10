"""Paper-style Cryptography: blind Python program induction, not cipher selection.

Task/prompt reference: HKUST-KnowComp/Robust-Rule-Induction,
  prompts/crypto_prompt.py and tasks/base.py (n_train=10, n_test=10).
The CE method and bounded oracle are this project's extensions.
"""

from modeling.response import all_tags
import ast
import builtins
from functools import lru_cache
import re
import string
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from ._base import BenchmarkTask, DATA_ROOT, _pairs, _read_jsonl
from ._python import _time_limit, extract_candidates
from ._smt import _smt_solver
from dataclasses import dataclass
from itertools import combinations

PAPER_PROMPT = '''Please generate a rule that maps the following inputs to their corresponding outputs using a Python function. The input is a string. The output is a string.

{examples}

Please format your Python function as follows:

```python
def fn(x):
    # Your code here
```

Include the complete function definition, without a function call, inside the requested <ans> tags.
{feedback}'''


def extract_program(response):
    """Accept the author's fenced/bare fn(x) output, or our explicit ans wrapper."""
    response = response or ''
    answers = all_tags(response, 'ans')
    choices = answers[-1:] or re.findall(r'```(?:python)?\s*\n(.*?)```', response, re.S)
    if not choices:
        # vLLM may include a separate analysis channel before the final code.
        choices = [response.split('assistantfinal')[-1].strip()]
    for source in reversed(choices):
        fences = re.findall(r'```(?:python)?\s*\n(.*?)```', source, re.S)
        source = (fences[-1] if fences else source).strip()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        if any(isinstance(n, ast.FunctionDef) and n.name == 'fn' for n in tree.body):
            return source
    return None


@lru_cache(maxsize=128)
def compile_program(source):
    """Bounded, allowlisted execution of common string-transformation programs.

    Python is not an OS security sandbox: keep imports/calls restricted rather
    than enabling unrestricted execution of model-generated code.
    """
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or funcs[0].name != 'fn':
        raise ValueError('Expected one Python function named fn')
    if len(funcs[0].args.args) != 1 or funcs[0].args.args[0].arg != 'x':
        raise ValueError('Expected fn(x)')
    if any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body):
        raise ValueError('Only the function definition and optional string imports are supported')
    calls = {'ord', 'chr', 'len', 'range', 'str', 'list', 'dict', 'tuple', 'set', 'zip',
             'enumerate', 'int', 'bool', 'abs', 'min', 'max', 'sum', 'reversed', 'sorted', 'all', 'any'}
    methods = {'append', 'extend', 'join', 'index', 'find', 'lower', 'upper', 'isupper', 'islower',
               'isalpha', 'isdigit', 'isalnum', 'isspace', 'replace', 'get', 'maketrans', 'translate',
               'split', 'strip', 'startswith', 'endswith', 'items', 'keys', 'values',
               'ascii_lowercase', 'ascii_uppercase', 'ascii_letters', 'digits', 'punctuation'}
    local = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    blocked = (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.Lambda,
               ast.Try, ast.With, ast.Raise, ast.Delete, ast.Yield, ast.YieldFrom, ast.Await)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name != 'string' for a in node.names):
                raise ValueError('Only import string is supported')
        if isinstance(node, ast.ImportFrom):
            if node.module != 'string' or node.level or any(a.name not in methods for a in node.names):
                raise ValueError('Only string constants may be imported')
        if isinstance(node, blocked) or (isinstance(node, ast.Name) and node.id.startswith('__')):
            raise ValueError('Unsupported Python syntax')
        if isinstance(node, ast.Attribute) and node.attr not in methods:
            raise ValueError('Unsupported string operation')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in calls | local:
                raise ValueError('Unsupported function call')
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError('Unsupported call')
    def import_string(name, globals=None, locals=None, fromlist=(), level=0):
        if name != 'string' or level:
            raise ValueError('Only string imports are supported')
        return string
    safe = {name: getattr(builtins, name) for name in calls}
    safe['__import__'] = import_string
    scope = {'__builtins__': safe}
    exec(compile(tree, '<crypto-candidate>', 'exec'), scope)
    return scope['fn']


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets/cryptography'
GENERATED = DATA / 'coverage_v1.json'
ACTIVE = DATA / 'representative_50.json'
SELECTION_PROTOCOL = 'crypto_representative_50_v1'
PROTOCOL = 'crypto_coverage_v1'
TRAINING_PROTOCOL = 'crypto_random_coverage_v1'
EVAL_PROTOCOL = 'crypto_fixed_GT_eval_1000_v1'
DEFAULT_EVAL_SIZE = 1000
DEFAULT_TRAIN_SIZE = 384
INITIAL_TRAIN_SIZE = 8
SEED = 43
FAMILIES = ('caesar', 'atbash', 'keyboard')
# Equal increments of 6.25 letters; integer mixtures are exact within each family.
TARGET_LETTERS = (26, 19.75, 13.5, 7.25, 1)


def transform(text, family, shift=None):
    if family == 'caesar':
        table = string.ascii_lowercase[shift:] + string.ascii_lowercase[:shift]
    elif family == 'atbash':
        table = string.ascii_lowercase[::-1]
    elif family == 'keyboard':
        table = 'qwertyuiopasdfghjklzxcvbnm'
    else:
        raise ValueError(f'Unknown cipher family: {family}')
    return text.translate(str.maketrans(string.ascii_letters, table + table.upper()))


def generate_io(count, *, family, shift=None, seed=43, min_length=1,
                max_length=10, alphabet=string.ascii_letters, exclude=()):
    """Sample unique inputs and label them with the specified ground-truth cipher.

    Sampling is uniform over all strings in the bounded alphabet/length domain.
    It uses a local RNG and does not change any stored train/eval dataset.
    This does not impose the coverage tiers' exact letter-count constraints.
    """
    if family not in FAMILIES:
        raise ValueError('Unknown cipher family')
    if family == 'caesar' and (type(shift) is not int or not 0 <= shift < 26):
        raise ValueError('Caesar shift must be an integer in 0..25')
    if type(count) is not int or count < 0:
        raise ValueError('count must be a non-negative integer')
    if (type(min_length) is not int or type(max_length) is not int
            or not 0 <= min_length <= max_length):
        raise ValueError('Require integer lengths with 0 <= min_length <= max_length')
    if (not isinstance(alphabet, str) or not alphabet
            or len(set(alphabet)) != len(alphabet)
            or any(c not in string.ascii_letters for c in alphabet)):
        raise ValueError('alphabet must contain distinct ASCII letters')
    base = len(alphabet)
    sizes = [base ** length for length in range(min_length, max_length + 1)]
    capacity = sum(sizes)
    excluded = set()
    digits = {c: i for i, c in enumerate(alphabet)}
    for text in exclude:
        if (not isinstance(text, str) or not min_length <= len(text) <= max_length
                or any(c not in digits for c in text)):
            continue
        rank = sum(sizes[:len(text) - min_length])
        value = 0
        for c in text:
            value = value * base + digits[c]
        excluded.add(rank + value)
    excluded = sorted(excluded)
    available = capacity - len(excluded)
    if count > available:
        raise ValueError(f'Requested {count} unique inputs, but the remaining domain contains only {available}')
    rng = random.Random(seed)
    # Floyd sampling avoids rejection loops near capacity and supports domains
    # larger than sys.maxsize, where random.sample(range(capacity), ...) fails.
    chosen = set()
    ranks = []
    for upper in range(available - count, available):
        rank = rng.randrange(upper + 1)
        if rank in chosen:
            rank = upper
        chosen.add(rank)
        ranks.append(rank)
    rng.shuffle(ranks)
    examples = []
    for rank in ranks:
        for blocked in excluded:
            if blocked > rank:
                break
            rank += 1
        for length, size in zip(range(min_length, max_length + 1), sizes):
            if rank < size:
                break
            rank -= size
        chars = []
        for _ in range(length):
            rank, digit = divmod(rank, base)
            chars.append(alphabet[digit])
        text = ''.join(reversed(chars))
        examples.append({'input': text, 'output': transform(text, family, shift)})
    return examples


def training_inputs(letter_count, rng, count=10, input_length=10,
                    alphabet=string.ascii_letters, exclude=()):
    """Generate a prefix with exact case-normalized letter coverage."""
    available = list(dict.fromkeys(c.lower() for c in alphabet))
    if not 1 <= letter_count <= len(available):
        raise ValueError('Requested coverage exceeds the available alphabet')
    selected = rng.sample(available, letter_count)
    choices = ([c for c in selected if c in alphabet]
               + [c.upper() for c in selected if c.upper() in alphabet])
    slots = count * input_length
    if slots < letter_count:
        raise ValueError(f'{count} inputs of length {input_length} cannot cover {letter_count} letters')
    if count > len(choices) ** input_length:
        raise ValueError('Not enough distinct inputs for the requested prefix')
    required = choices
    excluded = set(exclude)
    if slots < len(required):
        required = [next(c for c in choices if c.lower() == letter) for letter in selected]
    for _ in range(1000):
        chars = required + rng.choices(choices, k=slots - len(required))
        rng.shuffle(chars)
        inputs = [''.join(chars[i:i+input_length]) for i in range(0, slots, input_length)]
        if len(set(inputs)) == count and not excluded.intersection(inputs):
            return inputs
    raise RuntimeError('Could not generate distinct coverage inputs')


def generate_training_io(count, *, family, shift=None, covered_letters, seed=43,
                         min_length=1, max_length=10, alphabet=string.ascii_letters, exclude=()):
    """Generate GT-labeled training IO with a shared coverage-controlled prefix.

    The first min(8, count) examples expose all selected letters; every later
    example uses exactly that same alphabet. Prefixes are independent of the
    requested total, so std and CE share their initial examples for a given seed.
    """
    if type(count) is not int or count < 0:
        raise ValueError('count must be a non-negative integer')
    generate_io(0, family=family, shift=shift, min_length=min_length,
                max_length=max_length, alphabet=alphabet)
    if type(covered_letters) is not int or not 1 <= covered_letters <= len({c.lower() for c in alphabet}):
        raise ValueError('covered_letters must fit the available alphabet')
    if count == 0:
        return []
    if max_length == 0:
        raise ValueError('Nonzero letter coverage requires nonempty inputs')
    excluded = tuple(exclude)
    prefix = training_inputs(covered_letters, random.Random(seed),
                             count=min(INITIAL_TRAIN_SIZE, count), input_length=max_length,
                             alphabet=alphabet, exclude=excluded)
    selected = {c.lower() for x in prefix for c in x}
    allowed = ''.join(c for c in alphabet if c.lower() in selected)
    initial = [{'input': x, 'output': transform(x, family, shift)} for x in prefix]
    remainder = generate_io(count - len(prefix), family=family, shift=shift,
                            seed=f'{seed}:continuation', min_length=min_length,
                            max_length=max_length, alphabet=allowed, exclude=(*prefix,*excluded))
    return initial + remainder


def build_evaluation(row, published):
    """Retain ten source pairs; add fixed GT pairs spanning every length and case."""
    if len(published) != 10 or len({pair['input'] for pair in published}) != 10:
        raise ValueError(f'{row["id"]}: expected ten unique original eval inputs')
    if any(pair['output'] != transform(pair['input'],row['family'],row['shift']) for pair in published):
        raise ValueError(f'{row["id"]}: original eval differs from GT')
    extra = []
    remaining = DEFAULT_EVAL_SIZE-len(published)
    for length in range(1,11):
        excluded = [pair['input'] for pair in published+extra]
        available = 52**length-sum(len(text)==length for text in excluded)
        count = min(available,remaining//(11-length))
        extra.extend(generate_io(count,family=row['family'],shift=row['shift'],
                     seed=f'{SEED}:crypto:eval1000:{row["id"]}:length{length}',
                     min_length=length,max_length=length,exclude=excluded))
        remaining -= count
    if remaining:
        raise ValueError(f'{row["id"]}: failed to fill evaluation pool')
    random.Random(f'{SEED}:crypto:eval1000:{row["id"]}:order').shuffle(extra)
    return published+extra


def build_dataset():
    settings = []
    sources = {}
    for family in FAMILIES:
        path = DATA / 'raw' / f'{family}.jsonl'
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        if len(rows) != 100:
            raise ValueError(f'Expected 100 settings for {family}')
        ids = list(range(len(rows)))
        random.Random(f'{SEED}:coverage:assignment:{family}').shuffle(ids)
        for level, target in enumerate(TARGET_LETTERS, 1):
            lower = int(target)
            counts = [lower + 1] * round((target - lower) * 20)
            counts += [lower] * (20 - len(counts))
            random.Random(f'{SEED}:coverage:counts:{family}:{level}').shuffle(counts)
            for index, count in zip(ids[(level-1)*20:level*20], counts):
                ident = f'{family}:{index}'
                shift = None
                if family == 'caesar':
                    pair = rows[index]['train']['normal'][0]
                    shift = (ord(pair['output'][0].lower()) - ord(pair['input'][0].lower())) % 26
                inputs = training_inputs(count, random.Random(f'{SEED}:coverage:inputs:{ident}'))
                settings.append({
                    'id': ident, 'family': family, 'shift': shift,
                    'level': level, 'target_expected_letters': target,
                    'target_expected_coverage': target / 26,
                    'covered_letters': count, 'coverage': count / 26,
                    'train': [{'input': x, 'output': transform(x, family, shift)} for x in inputs],
                })
    random.Random(f'{SEED}:coverage:order').shuffle(settings)
    return {'protocol': PROTOCOL, 'seed': SEED,
            'coverage_unit': 'unique lowercase-normalized ASCII input letters across ten examples / 26',
            'training_entries': 10, 'input_length': 10,
            'target_expected_letters': list(TARGET_LETTERS),
            'source_sha256': sources, 'settings': settings}


@lru_cache(maxsize=1)
def source_dataset():
    """Archived 300-setting provenance; not the active benchmark inventory."""
    data = json.loads(GENERATED.read_text())
    if data['protocol'] != PROTOCOL:
        raise ValueError('Unexpected Crypto coverage protocol; regenerate dataset')
    return data


def build_representative_selection(source):
    """Pick ten per level with every actual cipher rule and near-target coverage."""
    selected, tiers = [], []
    anchors = {'caesar:0', 'atbash:0', 'keyboard:0'}
    fields = ('id', 'family', 'shift', 'level', 'target_expected_letters',
              'target_expected_coverage', 'covered_letters', 'coverage')
    for level, target in enumerate(TARGET_LETTERS, 1):
        rows = [row for row in source['settings'] if row['level'] == level]
        groups = [(f'caesar:{shift}', [r for r in rows if r['family'] == 'caesar' and r['shift'] == shift], 1)
                  for shift in range(1, 6)]
        atbash_count = 3 if level % 2 else 2
        groups += [('atbash', [r for r in rows if r['family'] == 'atbash'], atbash_count),
                   ('keyboard', [r for r in rows if r['family'] == 'keyboard'], 5-atbash_count)]
        # Keep one seeded representative combination per achievable coverage sum.
        # This avoids enumerating the cross-product of all groups' choices.
        totals = {0: []}
        for name, pool, count in groups:
            pool = list(pool)
            random.Random(f'{SEED}:representative:{level}:{name}').shuffle(pool)
            required = {r['id'] for r in pool} & anchors
            options = {}
            for combo in combinations(pool, count):
                if not required <= {r['id'] for r in combo}:
                    continue
                options.setdefault(sum(r['covered_letters'] for r in combo), list(combo))
            if not options:
                raise ValueError(f'No representative selection for L{level}/{name}')
            updated = {}
            for previous, picked in totals.items():
                for covered, combo in options.items():
                    updated.setdefault(previous + covered, picked + combo)
            totals = updated
        target_sum = target * 10
        best = min(totals, key=lambda total: (abs(total-target_sum), abs(total-round(target_sum)), total))
        chosen = [{key: row[key] for key in fields} for row in totals[best]]
        selected.extend(chosen)
        tiers.append({'level': level, 'ids': [r['id'] for r in chosen],
                      'target_expected_letters': target, 'actual_mean_letters': best / 10,
                      'target_expected_coverage': target / 26, 'actual_mean_coverage': best / 260,
                      'families': dict(Counter(r['family'] for r in chosen))})
    originals = {family:_read_jsonl(DATA/'raw'/f'{family}.jsonl') for family in FAMILIES}
    for row in selected:
        published = originals[row['family']][int(row['id'].split(':')[1])]['test']
        row.update(eval=build_evaluation(row,published),eval_protocol=EVAL_PROTOCOL,
                   eval_source='original_10_plus_fixed_GT_generated_990',eval_seed=SEED)
    return {'protocol': SELECTION_PROTOCOL, 'seed': SEED, 'source_population': len(source['settings']),
            'evaluation_protocol':EVAL_PROTOCOL,'default_eval_entries':DEFAULT_EVAL_SIZE,
            'source_file': str(GENERATED.relative_to(ROOT)),
            'source_sha256': hashlib.sha256(GENERATED.read_bytes()).hexdigest(),
            'selection_basis': 'Per tier: one Caesar for each shift 1..5; Atbash/Keyboard alternate 3/2 and 2/3; preserve :0 IDs; minimize coverage-mean deviation; no model results used.',
            'tiers': tiers, 'settings': selected}


@lru_cache(maxsize=1)
def dataset():
    """The active 50 representative settings, grouped by tier."""
    data = json.loads(ACTIVE.read_text())
    ids = [row['id'] for row in data['settings']]
    if (data['protocol'] != SELECTION_PROTOCOL or len(ids) != 50 or len(set(ids)) != 50
            or Counter(row['level'] for row in data['settings']) != {level: 10 for level in range(1, 6)}
            or any(row.get('eval_protocol') != EVAL_PROTOCOL or len(row.get('eval',[])) != DEFAULT_EVAL_SIZE
                   for row in data['settings'])):
        raise ValueError('Invalid active Crypto selection; regenerate the representative dataset')
    return data


@lru_cache(maxsize=1)
def _lookup():
    return {row['id']: row for row in dataset()['settings']}


def setting(ident):
    if ident not in _lookup():
        raise ValueError(f'Crypto setting {ident!r} is outside the active 50; see {ACTIVE}')
    return _lookup()[ident]


def coverage_main():
    data = build_dataset()
    GENERATED.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    columns = ['id', 'family', 'shift', 'level', 'target_expected_letters',
               'target_expected_coverage', 'covered_letters', 'coverage']
    with (DATA / 'coverage_settings.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in sorted(data['settings'], key=lambda r: (r['level'], r['family'], int(r['id'].split(':')[1]))):
            writer.writerow({key: row[key] for key in columns})
    selection = build_representative_selection(data)
    ACTIVE.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + '\n')
    with (DATA / 'representative_50.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns+['n_eval','evaluation_protocol'])
        writer.writeheader()
        for row in selection['settings']:
            writer.writerow({**{key: row[key] for key in columns},'n_eval':len(row['eval']),
                             'evaluation_protocol':EVAL_PROTOCOL})
    source_dataset.cache_clear()
    dataset.cache_clear()
    _lookup.cache_clear()
    print(json.dumps({'active_output': str(ACTIVE), 'active_settings': 50,
                      'source_settings': len(data['settings']),
                      'counts': dict(Counter(row['level'] for row in selection['settings']))}))


# Bounded symbolic execution and equivalence oracle.


# Keep term ownership alive across repeated queries and Python closure collection.
_TERM_MANAGER = None
cvc5 = K = None


def _load_cvc5():
    """Keep the optional solver dependency lazy for data/prompt-only callers."""
    global cvc5, K, _TERM_MANAGER
    if cvc5 is None:
        import cvc5 as solver_api
        cvc5 = solver_api
        K = solver_api.Kind
        _TERM_MANAGER = solver_api.TermManager()


class Unsupported(ValueError):
    pass


class RuntimeFault(Exception):
    pass


@dataclass(frozen=True)
class Text:
    chars: tuple | None
    sequence: object = None
    ascii: bool = True


@dataclass
class State:
    env: dict
    pc: object
    status: str = 'running'
    value: object = None


def clone(value, memo=None):
    memo = {} if memo is None else memo
    if isinstance(value, tuple):
        if id(value) not in memo:
            memo[id(value)] = tuple(clone(v, memo) for v in value)
        return memo[id(value)]
    if isinstance(value, (list, dict)):
        if id(value) in memo:
            return memo[id(value)]
        result = [] if isinstance(value, list) else {}
        memo[id(value)] = result
        if isinstance(value, list):
            result.extend(clone(v, memo) for v in value)
        else:
            result.update((k, clone(v, memo)) for k, v in value.items())
        return result
    return value


class SymbolicProgram:
    def __init__(self, solver):
        _load_cvc5()
        self.s = solver
        self.errors = []
        self.steps = 0

    def term(self, value):
        if isinstance(value, bool): return self.s.mkBoolean(value)
        if isinstance(value, int): return self.s.mkInteger(value)
        if isinstance(value, cvc5.Term): return value
        raise Unsupported('Expected a symbolic integer or Boolean')

    def op(self, kind, *values):
        term = self.s.simplify(self.s.mkTerm(kind, *(self.term(v) for v in values)))
        if term.isBooleanValue(): return term.getBooleanValue()
        if term.isIntegerValue(): return term.getIntegerValue()
        return term

    def both(self, *values):
        if not values: return True
        if len(values) == 1: return values[0]
        return self.op(K.AND, *values)

    def either(self, *values):
        if not values: return False
        if len(values) == 1: return values[0]
        return self.op(K.OR, *values)

    def not_(self, value): return self.op(K.NOT, value)

    def text(self, value):
        if any(ord(c) > 127 for c in value):
            raise Unsupported('Only ASCII literal string operations are supported')
        return Text(tuple(ord(c) for c in value))

    def seq(self, value):
        if not isinstance(value, Text): raise Unsupported('Expected a string result')
        if value.chars is None: return value.sequence
        pieces = [self.s.mkTerm(K.SEQ_UNIT, self.term(c)) for c in value.chars]
        if not pieces: return self.s.mkEmptySequence(self.s.getIntegerSort())
        if len(pieces) == 1: return pieces[0]
        return self.s.mkTerm(K.SEQ_CONCAT, *pieces)

    def concat(self, a, b):
        if isinstance(a, Text) and isinstance(b, Text):
            if a.chars is not None and b.chars is not None:
                return Text(a.chars + b.chars, ascii=a.ascii and b.ascii)
            return Text(None, self.s.mkTerm(K.SEQ_CONCAT, self.seq(a), self.seq(b)), a.ascii and b.ascii)
        if isinstance(a, list) and isinstance(b, list): return a + b
        return self.op(K.ADD, a, b)

    def merge(self, condition, yes, no):
        if condition is True: return yes
        if condition is False: return no
        if isinstance(yes, Text) and isinstance(no, Text):
            if yes.chars is not None and no.chars is not None and len(yes.chars) == len(no.chars):
                return Text(tuple(self.op(K.ITE, condition, a, b) for a,b in zip(yes.chars,no.chars)),
                            ascii=yes.ascii and no.ascii)
            raise Unsupported('Conditional expression changes symbolic string length')
        if isinstance(yes, list) and isinstance(no, list) and len(yes) == len(no):
            return [self.merge(condition,a,b) for a,b in zip(yes,no)]
        if isinstance(yes, dict) and isinstance(no, dict) and yes.keys() == no.keys():
            return {key:self.merge(condition,yes[key],no[key]) for key in yes}
        if yes is None and no is None: return None
        if isinstance(yes, (int,bool,cvc5.Term)) and isinstance(no,(int,bool,cvc5.Term)):
            return self.op(K.ITE,condition,yes,no)
        if isinstance(yes,str) and isinstance(no,str) and yes==no: return yes
        raise Unsupported('Cannot merge these Python values across symbolic branches')

    def truth(self, value):
        if isinstance(value, Text):
            return bool(value.chars) if value.chars is not None else self.op(K.GT,self.s.mkTerm(K.SEQ_LENGTH,self.seq(value)),0)
        if isinstance(value,(list,dict,tuple,range)): return bool(value)
        if value is None: return False
        if isinstance(value,cvc5.Term) and value.getSort().isBoolean(): return value
        if isinstance(value,bool): return value
        return self.op(K.DISTINCT,value,0)

    def equal(self,a,b):
        if isinstance(a,str): a=self.text(a)
        if isinstance(b,str): b=self.text(b)
        if isinstance(a,Text) and isinstance(b,Text):
            if a.chars is not None and b.chars is not None:
                if len(a.chars) != len(b.chars): return False
                return self.both(*(self.op(K.EQUAL,x,y) for x,y in zip(a.chars,b.chars)))
            return self.op(K.EQUAL,self.seq(a),self.seq(b))
        if isinstance(a,(int,bool,cvc5.Term)) and isinstance(b,(int,bool,cvc5.Term)):
            return self.op(K.EQUAL,a,b)
        if a is None or b is None: return a is None and b is None
        raise Unsupported('Unsupported equality operands')

    def require(self,state,condition):
        failure=self.both(state.pc,self.not_(condition))
        if failure is not False: self.errors.append(failure)
        state.pc=self.both(state.pc,condition)
        if state.pc is False: raise RuntimeFault()

    def iterable(self,value):
        if isinstance(value,Text) and value.chars is not None:
            return [Text((c,),ascii=value.ascii) for c in value.chars]
        if isinstance(value,(list,tuple,range)):
            if len(value)>256: raise Unsupported('Loop exceeds bounded unrolling limit')
            return list(value)
        raise Unsupported('Iteration requires a statically bounded sequence')

    def key(self,value):
        if isinstance(value,Text) and value.chars is not None and all(isinstance(c,int) for c in value.chars):
            return ''.join(chr(c) for c in value.chars)
        if isinstance(value,(str,int,bool)): return value
        raise Unsupported('Dictionary construction requires concrete keys')

    def assign(self,target,value,state):
        if isinstance(target,ast.Name): state.env[target.id]=value; return
        if isinstance(target,(ast.Tuple,ast.List)):
            values=self.iterable(value)
            if len(values)!=len(target.elts): self.require(state,False)
            for t,v in zip(target.elts,values): self.assign(t,v,state)
            return
        if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name):
            container=state.env[target.value.id]; index=self.expr(target.slice,state)
            if isinstance(container,list) and isinstance(index,int):
                self.require(state,-len(container)<=index<len(container));container[index]=value;return
            if isinstance(container,dict):container[self.key(index)]=value;return
        raise Unsupported('Unsupported assignment target')

    def choice(self,node,condition,state,yes,no):
        if isinstance(condition,bool): return yes(state) if condition else no(state)
        a=State(clone(state.env),self.both(state.pc,condition))
        b=State(clone(state.env),self.both(state.pc,self.not_(condition)))
        va=vb=None
        try: va=yes(a)
        except RuntimeFault: a.pc=False
        try: vb=no(b)
        except RuntimeFault: b.pc=False
        state.pc=self.either(a.pc,b.pc)
        if state.pc is False: raise RuntimeFault()
        if a.pc is False:return vb
        if b.pc is False:return va
        return self.merge(condition,va,vb)

    def expr(self,node,state):
        self.steps+=1
        if self.steps>50000: raise Unsupported('Symbolic translation instruction budget exceeded')
        if isinstance(node,ast.Constant):
            if isinstance(node.value,str):return self.text(node.value)
            if node.value is None or isinstance(node.value,(int,bool)):return node.value
            raise Unsupported('Unsupported literal')
        if isinstance(node,ast.Name):
            if node.id in state.env:return state.env[node.id]
            if node.id in ('str','string'):return node.id
            raise Unsupported('Unbound or unsupported name: '+node.id)
        if isinstance(node,ast.Attribute):
            base=self.expr(node.value,state)
            if isinstance(base,str) and base=='string' and node.attr in ('ascii_lowercase','ascii_uppercase','ascii_letters'):
                return self.text(getattr(string,node.attr))
            raise Unsupported('Unsupported attribute')
        if isinstance(node,(ast.List,ast.Tuple)):
            values=[self.expr(v,state) for v in node.elts]
            return tuple(values) if isinstance(node,ast.Tuple) else values
        if isinstance(node,ast.Dict):
            return {self.key(self.expr(k,state)):self.expr(v,state) for k,v in zip(node.keys,node.values)}
        if isinstance(node,ast.IfExp):
            condition=self.truth(self.expr(node.test,state))
            return self.choice(node,condition,state,lambda st:self.expr(node.body,st),lambda st:self.expr(node.orelse,st))
        if isinstance(node,ast.UnaryOp):
            value=self.expr(node.operand,state)
            if isinstance(node.op,ast.Not):return self.not_(self.truth(value))
            if isinstance(node.op,ast.USub):return self.op(K.NEG,value)
            if isinstance(node.op,ast.UAdd):return value
        if isinstance(node,ast.BinOp):
            a,b=self.expr(node.left,state),self.expr(node.right,state)
            if isinstance(node.op,ast.Add):return self.concat(a,b)
            if isinstance(node.op,ast.Sub):return self.op(K.SUB,a,b)
            if isinstance(node.op,ast.Mult):
                if isinstance(a,(list,Text)) or isinstance(b,(list,Text)):
                    sequence,count=(a,b) if isinstance(a,(list,Text)) else (b,a)
                    if not isinstance(count,int) or abs(count)>256:raise Unsupported('Unbounded repetition')
                    result=[] if isinstance(sequence,list) else self.text('')
                    for _ in range(max(count,0)):result=self.concat(result,sequence)
                    return result
                return self.op(K.MULT,a,b)
            if isinstance(node.op,(ast.Mod,ast.FloorDiv)):
                if not isinstance(b,int):raise Unsupported('Only constant divisors are supported')
                if b==0:self.require(state,False)
                if b<0:raise Unsupported('Negative divisors are not translated')
                return self.op(K.INTS_MODULUS if isinstance(node.op,ast.Mod) else K.INTS_DIVISION,a,b)
        if isinstance(node,ast.BoolOp):
            value=self.expr(node.values[0],state)
            for next_node in node.values[1:]:
                condition=self.truth(value);previous=value
                if isinstance(node.op,ast.And):
                    value=self.choice(node,condition,state,lambda st:self.expr(next_node,st),lambda st:previous)
                else:value=self.choice(node,condition,state,lambda st:previous,lambda st:self.expr(next_node,st))
            return value
        if isinstance(node,ast.Compare):
            if len(node.ops)>1:
                # ASCII range tests are supported; avoid eager evaluation of
                # error-producing chained comparators with Python short circuit.
                if not all(isinstance(v,(ast.Constant,ast.Name)) for v in [node.left]+node.comparators):
                    raise Unsupported('Complex chained comparison')
            a=self.expr(node.left,state);conditions=[]
            for op,rhs in zip(node.ops,node.comparators):
                b=self.expr(rhs,state)
                if isinstance(op,(ast.In,ast.NotIn)):
                    if isinstance(a,Text) and isinstance(b,Text):
                        if a.chars is None or b.chars is None: raise Unsupported('Variable-length substring test')
                        width=len(a.chars)
                        condition=self.either(*(self.equal(a,Text(b.chars[i:i+width],ascii=b.ascii)) for i in range(len(b.chars)-width+1)))
                    elif isinstance(b,dict):condition=self.either(*(self.equal(a,k) for k in b))
                    else:condition=self.either(*(self.equal(a,v) for v in self.iterable(b)))
                    if isinstance(op,ast.NotIn):condition=self.not_(condition)
                elif isinstance(op,(ast.Eq,ast.NotEq)):
                    condition=self.equal(a,b)
                    if isinstance(op,ast.NotEq):condition=self.not_(condition)
                else:
                    if isinstance(a,Text) and isinstance(b,Text):
                        if a.chars is None or b.chars is None or len(a.chars)!=1 or len(b.chars)!=1:
                            raise Unsupported('Only single-character ordering is translated')
                        left,right=a.chars[0],b.chars[0]
                    else:left,right=a,b
                    kinds={ast.Lt:K.LT,ast.LtE:K.LEQ,ast.Gt:K.GT,ast.GtE:K.GEQ}
                    if type(op) not in kinds:raise Unsupported('Unsupported comparison')
                    condition=self.op(kinds[type(op)],left,right)
                conditions.append(condition);a=b
            return self.both(*conditions)
        if isinstance(node,ast.Subscript):
            value=self.expr(node.value,state)
            if isinstance(node.slice,ast.Slice):
                if not isinstance(value,(Text,list,tuple)):raise Unsupported('Unsupported slice')
                indices=[self.expr(v,state) if v else None for v in (node.slice.lower,node.slice.upper,node.slice.step)]
                if any(i is not None and not isinstance(i,int) for i in indices):raise Unsupported('Symbolic slice bounds')
                if indices[2]==0:self.require(state,False)
                if isinstance(value,Text):
                    if value.chars is None:raise Unsupported('Slice of a variable-length symbolic result')
                    return Text(value.chars[slice(*indices)],ascii=value.ascii)
                return value[slice(*indices)]
            index=self.expr(node.slice,state)
            if isinstance(value,dict):return self.lookup(value,index,state)
            values=self.iterable(value);n=len(values)
            if isinstance(index,int):
                self.require(state,-n<=index<n);return values[index]
            self.require(state,self.both(self.op(K.GEQ,index,-n),self.op(K.LT,index,n)))
            pos=self.op(K.ITE,self.op(K.LT,index,0),self.op(K.ADD,index,n),index)
            result=values[-1]
            for i in reversed(range(n-1)):result=self.merge(self.op(K.EQUAL,pos,i),values[i],result)
            return result
        if isinstance(node,(ast.GeneratorExp,ast.ListComp,ast.DictComp)):
            values=[]
            def visit(index,st):
                if index==len(node.generators):
                    if isinstance(node,ast.DictComp):values.append((self.key(self.expr(node.key,st)),self.expr(node.value,st)))
                    else:values.append(self.expr(node.elt,st))
                    return
                generator=node.generators[index]
                for value in self.iterable(self.expr(generator.iter,st)):
                    child=State(clone(st.env),st.pc);self.assign(generator.target,value,child)
                    for test in generator.ifs:
                        flag=self.truth(self.expr(test,child))
                        if not isinstance(flag,bool):raise Unsupported('Symbolically filtered comprehension')
                        if not flag:break
                    else:visit(index+1,child)
                    st.pc=child.pc
            visit(0,state)
            return dict(values) if isinstance(node,ast.DictComp) else values
        if isinstance(node,ast.Call):return self.call(node,state)
        raise Unsupported('Unsupported expression: '+type(node).__name__)

    def lookup(self,mapping,key,state,default=None,has_default=False):
        try:concrete=self.key(key)
        except Unsupported:concrete=None
        if concrete is not None:
            if concrete in mapping:return mapping[concrete]
            if has_default:return default
            self.require(state,False)
        matches=[(self.equal(key,k),v) for k,v in mapping.items()]
        if not has_default:self.require(state,self.either(*(cond for cond,_ in matches)))
        if not matches:
            if has_default:return default
            self.require(state,False)
        result=default if has_default else matches[-1][1]
        for condition,value in reversed(matches):result=self.merge(condition,value,result)
        return result

    def call(self,node,state):
        if node.keywords:raise Unsupported('Keyword arguments are not translated')
        args=[self.expr(a,state) for a in node.args]
        if isinstance(node.func,ast.Name):
            name=node.func.id
            if name in state.env and not (name=='str' and state.env[name]=='str'):
                raise Unsupported('Calling a shadowed builtin')
            if name=='ord' and len(args)==1:
                self.require(state,isinstance(args[0],Text) and args[0].chars is not None and len(args[0].chars)==1)
                return args[0].chars[0]
            if name=='chr' and len(args)==1:
                self.require(state,self.both(self.op(K.GEQ,args[0],0),self.op(K.LEQ,args[0],0x10ffff)))
                return Text((args[0],),ascii=isinstance(args[0],int) and 0<=args[0]<128)
            if name=='len' and len(args)==1:
                if isinstance(args[0],Text):
                    return len(args[0].chars) if args[0].chars is not None else self.s.mkTerm(K.SEQ_LENGTH,self.seq(args[0]))
                return len(args[0])
            if name in ('list','tuple','reversed') and len(args)==1:
                values=self.iterable(args[0])
                if name=='reversed': raise Unsupported('reversed iterator is not translated')
                return tuple(values) if name=='tuple' else values
            if name=='range' and all(isinstance(a,int) for a in args):
                try:r=range(*args)
                except ValueError:self.require(state,False)
                if len(r)>256: raise Unsupported('Range exceeds unrolling budget')
                return r
            if name=='enumerate' and 1<=len(args)<=2:
                start=args[1] if len(args)==2 else 0
                if not isinstance(start,int):raise Unsupported('Symbolic enumerate start')
                return list(enumerate(self.iterable(args[0]),start))
            if name=='zip':return list(zip(*(self.iterable(a) for a in args)))
            if name=='dict' and len(args)==1:return {self.key(k):v for k,v in self.iterable(args[0])}
            if name in ('all','any') and len(args)==1:
                values=[self.truth(v) for v in self.iterable(args[0])]
                return self.both(*values) if name=='all' else self.either(*values)
            if name=='bool' and len(args)==1:return self.truth(args[0])
            if name=='int' and len(args)==1 and isinstance(args[0],(int,bool,cvc5.Term)):return args[0]
            if name=='str' and len(args)==1 and isinstance(args[0],int):return self.text(str(args[0]))
            if name=='sum' and len(args)==1:
                result=0
                for v in self.iterable(args[0]):result=self.op(K.ADD,result,v)
                return result
            raise Unsupported('Unsupported function: '+name)
        if not isinstance(node.func,ast.Attribute):raise Unsupported('Unsupported callable')
        obj=self.expr(node.func.value,state);name=node.func.attr
        if name=='maketrans' and obj=='str' and len(args)==2:
            a,b=self.iterable(args[0]),self.iterable(args[1]);self.require(state,len(a)==len(b))
            return {ord(self.key(x)):ord(self.key(y)) for x,y in zip(a,b)}
        if isinstance(obj,dict) and name=='get' and 1<=len(args)<=2:
            return self.lookup(obj,args[0],state,args[1] if len(args)==2 else None,True)
        if not isinstance(obj,Text):raise Unsupported('Unsupported method: '+name)
        if name=='join' and len(args)==1:
            result=self.text('')
            for i,value in enumerate(self.iterable(args[0])):
                if i:result=self.concat(result,obj)
                if not isinstance(value,Text):self.require(state,False)
                result=self.concat(result,value)
            return result
        if name in ('upper','lower','isupper','islower','isalpha') and not args:
            if obj.chars is None or not obj.ascii:raise Unsupported('Case operations require known ASCII strings')
            uppers=[self.both(self.op(K.GEQ,c,65),self.op(K.LEQ,c,90)) for c in obj.chars]
            lowers=[self.both(self.op(K.GEQ,c,97),self.op(K.LEQ,c,122)) for c in obj.chars]
            if name=='isalpha':return self.both(bool(obj.chars),*(self.either(u,l) for u,l in zip(uppers,lowers)))
            if name=='isupper':return self.both(self.either(*uppers),*(self.not_(l) for l in lowers))
            if name=='islower':return self.both(self.either(*lowers),*(self.not_(u) for u in uppers))
            flags=lowers if name=='upper' else uppers;delta=-32 if name=='upper' else 32
            return Text(tuple(self.op(K.ITE,flag,self.op(K.ADD,c,delta),c) for flag,c in zip(flags,obj.chars)))
        if name in ('index','find') and len(args)==1:
            values=self.iterable(obj);needle=args[0]
            if not isinstance(needle,Text) or needle.chars is None or len(needle.chars)!=1:
                raise Unsupported('Only single-character string search is translated')
            matches=[self.equal(v,needle) for v in values]
            if name=='index':self.require(state,self.either(*matches))
            result=-1
            for i in reversed(range(len(values))):result=self.op(K.ITE,matches[i],i,result)
            return result
        if name=='translate' and len(args)==1 and isinstance(args[0],dict):
            result=self.text('');mapping=args[0]
            for char in self.iterable(obj):
                replacement=char
                for key,value in mapping.items():
                    if not isinstance(key,int):raise Unsupported('Translation keys must be code points')
                    if value is None:converted=self.text('')
                    elif isinstance(value,int):converted=Text((value,),ascii=0<=value<128)
                    elif isinstance(value,Text):converted=value
                    else:raise Unsupported('Unsupported translation entry')
                    replacement=self.merge(self.op(K.EQUAL,char.chars[0],key),converted,replacement)
                result=self.concat(result,replacement)
            return result
        raise Unsupported('Unsupported string method: '+name)

    def stmt(self,node,state):
        if isinstance(node,ast.Return):
            state.value=self.expr(node.value,state) if node.value else None;state.status='return';return [state]
        if isinstance(node,ast.Assign):
            value=self.expr(node.value,state)
            for target in node.targets:self.assign(target,value,state)
            return [state]
        if isinstance(node,ast.AugAssign):
            old=self.expr(node.target,state);value=self.expr(node.value,state)
            if isinstance(node.op,ast.Add):new=self.concat(old,value)
            elif isinstance(node.op,ast.Sub):new=self.op(K.SUB,old,value)
            else:raise Unsupported('Unsupported augmented assignment')
            # += on a list is in-place in Python (aliases must see the update).
            if isinstance(old,list) and isinstance(node.op,ast.Add):old.extend(value)
            else:self.assign(node.target,new,state)
            return [state]
        if isinstance(node,ast.Expr):
            if isinstance(node.value,ast.Constant):return [state]  # docstring
            call=node.value
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr in ('append','extend'):
                obj=self.expr(call.func.value,state)
                if not isinstance(obj,list) or len(call.args)!=1:raise Unsupported('Expected list append/extend')
                value=self.expr(call.args[0],state)
                if call.func.attr=='append':obj.append(value)
                else:obj.extend(self.iterable(value))
                return [state]
            self.expr(node.value,state);return [state]
        if isinstance(node,ast.If):
            condition=self.truth(self.expr(node.test,state))
            if isinstance(condition,bool):return self.block(node.body if condition else node.orelse,[state])
            yes=self.block(node.body,[State(clone(state.env),self.both(state.pc,condition))])
            no=self.block(node.orelse,[State(clone(state.env),self.both(state.pc,self.not_(condition)))])
            if len(yes)==len(no)==1 and yes[0].status==no[0].status:
                a,b=yes[0],no[0]
                # Avoid losing Python alias relationships at a branch merge.
                def aliases(env):
                    seen=set()
                    def visit(value):
                        if isinstance(value,(dict,list)):
                            if id(value) in seen:return True
                            seen.add(id(value))
                            return any(visit(v) for v in (value.values() if isinstance(value,dict) else value))
                        if isinstance(value,tuple):return any(visit(v) for v in value)
                        return False
                    return any(visit(v) for v in env.values())
                if a.env.keys()==b.env.keys() and not aliases(a.env) and not aliases(b.env):
                    try:
                        env={k:self.merge(condition,a.env[k],b.env[k]) for k in a.env}
                        value=self.merge(condition,a.value,b.value)
                        return [State(env,self.either(a.pc,b.pc),a.status,value)]
                    except Unsupported:pass
            return yes+no
        if isinstance(node,ast.For):
            container=self.expr(node.iter,state)
            if isinstance(container,list):
                aliases={name for name,value in state.env.items() if value is container}
                for part in ast.walk(node):
                    if isinstance(part,(ast.Assign,ast.AugAssign)) or (isinstance(part,ast.Call) and isinstance(part.func,ast.Attribute) and part.func.attr in ('append','extend')):
                        if any(isinstance(v,ast.Name) and v.id in aliases for v in ast.walk(part)):
                            raise Unsupported('Mutation or aliasing of an iterated list')
                if any(isinstance(v,(list,dict)) for v in container):raise Unsupported('Loop over mutable elements')
            values=self.iterable(container);states=[state];finished=[]
            for value in values:
                next_states=[]
                for st in states:
                    if st.status=='return':finished.append(st);continue
                    self.assign(node.target,value,st)
                    for child in self.block(node.body,[st]):
                        if child.status=='break':child.status='running';finished.append(child)
                        else:
                            if child.status=='continue':child.status='running'
                            next_states.append(child)
                states=next_states
            return finished+self.block(node.orelse,states)
        if isinstance(node,(ast.Break,ast.Continue)):
            state.status='break' if isinstance(node,ast.Break) else 'continue';return [state]
        if isinstance(node,ast.Pass):return [state]
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            if isinstance(node,ast.Import):
                if any(n.name!='string' for n in node.names):raise Unsupported('Unsupported import')
                for n in node.names:state.env[n.asname or n.name]='string'
            else:
                if node.module!='string' or node.level:raise Unsupported('Unsupported import')
                for n in node.names:
                    if n.name not in ('ascii_lowercase','ascii_uppercase','ascii_letters'):raise Unsupported('Unsupported string constant')
                    state.env[n.asname or n.name]=self.text(getattr(string,n.name))
            return [state]
        raise Unsupported('Unsupported statement: '+type(node).__name__)

    def block(self,nodes,states):
        for node in nodes:
            updated=[]
            for state in states:
                if state.pc is False:continue
                if state.status!='running':updated.append(state);continue
                try:updated.extend(self.stmt(node,state))
                except RuntimeFault:pass
            states=updated
            if len(states)>1024:raise Unsupported('Symbolic path budget exceeded')
        return states

    def translate(self,source,chars):
        tree=ast.parse(source)
        parents={child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if isinstance(node,ast.GeneratorExp):
                parent=parents.get(node)
                if not (isinstance(parent,ast.Call) and isinstance(parent.func,ast.Attribute) and parent.func.attr=='join'):
                    raise Unsupported('Generators are supported only directly inside join')
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('enumerate','zip'):
                parent=parents.get(node)
                if not (isinstance(parent,(ast.For,ast.comprehension)) and parent.iter is node):
                    raise Unsupported('Iterator must be consumed directly by a loop')
        fn=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fn'),None)
        if fn is None:raise Unsupported('Expected fn(x)')
        state=State({'str':'str'},True)
        imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        states=self.block(imports,[state])
        state=states[0];state.env['x']=Text(tuple(chars))
        states=self.block(fn.body,[state])
        results=[]
        for st in states:
            if st.status=='return' and isinstance(st.value,Text):results.append((st.pc,st.value))
            else:self.errors.append(st.pc)  # implicit None/non-string return
        return results


def reference_char(engine,c,spec):
    upper=engine.both(engine.op(K.GEQ,c,65),engine.op(K.LEQ,c,90))
    if spec['cipher']=='caesar':
        base=engine.op(K.ITE,upper,65,97)
        return engine.op(K.ADD,engine.op(K.INTS_MODULUS,engine.op(K.ADD,engine.op(K.SUB,c,base),int(spec['shift'])),26),base)
    if spec['cipher']=='atbash':return engine.op(K.SUB,engine.op(K.ITE,upper,155,219),c)
    if spec['cipher']=='keyboard':
        keys='qwertyuiopasdfghjklzxcvbnm'
        table={ord(ch):ord(keys[i]) for i,ch in enumerate(string.ascii_lowercase)}
        table.update({ord(ch):ord(keys[i].upper()) for i,ch in enumerate(string.ascii_uppercase)})
        result=c
        for key,value in table.items():result=engine.op(K.ITE,engine.op(K.EQUAL,c,key),value,result)
        return result
    raise ValueError('Unknown reference cipher')


def search(source,spec,*,limit=8,max_length=10,timeout_ms=10000,replay=None):
    """Return (witness strings, verdict, metadata) using only symbolic search."""
    _load_cvc5()
    details={'policy':'bounded_symbolic_python_crypto_v1','backend':'cvc5_python_api',
             'guarantee':'equivalent_on_bounded_domain_only',
             'domain':{'alphabet':'ASCII A-Z/a-z','min_length':0,'max_length':max_length},
             'timeout_ms_per_check':timeout_ms,'queries':0,'lengths_proved':[],
             'lengths_searched':[],'fallback':None}
    if limit<1 or max_length<0 or timeout_ms<1:raise ValueError('Invalid crypto SMT search bounds')
    compile_program(source)  # preserve the task's execution allowlist
    witnesses=[]
    for length in range(max_length+1):
        solver=cvc5.Solver(_TERM_MANAGER);solver.setLogic('ALL')
        solver.setOption('produce-models','true');solver.setOption('incremental','true')
        solver.setOption('tlimit-per',str(timeout_ms))
        engine=SymbolicProgram(solver)
        chars=[solver.mkConst(solver.getIntegerSort(),f'c{i}') for i in range(length)]
        for char in chars:
            solver.assertFormula(engine.term(engine.either(
                engine.both(engine.op(K.GEQ,char,65),engine.op(K.LEQ,char,90)),
                engine.both(engine.op(K.GEQ,char,97),engine.op(K.LEQ,char,122)))))
        try:
            outputs=engine.translate(source,chars)
            expected=Text(tuple(reference_char(engine,c,spec) for c in chars))
            mismatch=engine.either(*engine.errors,*(engine.both(pc,engine.not_(engine.equal(value,expected))) for pc,value in outputs))
            solver.assertFormula(engine.term(mismatch))
        except Unsupported as exc:
            details.update(status='unsupported',reason=str(exc))
            return witnesses,False if witnesses else None,details
        details['lengths_searched'].append(length)
        while len(witnesses)<limit:
            result=solver.checkSat();details['queries']+=1
            if result.isUnsat():
                if not witnesses:details['lengths_proved'].append(length)
                break
            if not result.isSat():
                details.update(status='unknown',reason=str(result))
                return witnesses,False if witnesses else None,details
            word=''.join(chr(solver.getValue(c).getIntegerValue()) for c in chars)
            if replay is not None and not replay(word):
                details.update(status='translation_mismatch',reason='SMT witness did not reproduce in Python')
                return witnesses,False if witnesses else None,details
            witnesses.append(word)
            if not chars:break
            solver.assertFormula(engine.term(engine.either(*(engine.op(K.DISTINCT,c,ord(v)) for c,v in zip(chars,word)))))
        if len(witnesses)>=limit:
            details['status']='counterexample';return witnesses,False,details
    details['status']='counterexample' if witnesses else 'bounded_unsat'
    return witnesses,not witnesses,details


def _crypto_smt(reference, candidate, limit):
    """Prove or refute equality of two finite alphabet substitutions with QF_LIA."""
    from cvc5 import Kind

    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    def mapping(spec):
        return [ord(apply_cipher(spec, ch)) for ch in alphabet]
    left, right = mapping(reference), mapping(candidate)
    def expression(values):
        expr = str(values[-1])
        for i in range(len(values) - 2, -1, -1):
            expr = f"(ite (= i {i}) {values[i]} {expr})"
        return expr
    solver, terms = _smt_solver([
        "(set-logic QF_LIA)", "(declare-const i Int)",
        f"(assert (and (<= 0 i) (< i {len(alphabet)})))",
        f"(assert (not (= {expression(left)} {expression(right)})))",
    ])
    witnesses = []
    for _ in range(limit):
        result = solver.checkSat()
        if result.isUnsat():
            return witnesses, not witnesses
        if not result.isSat():
            raise RuntimeError("cvc5 returned unknown: " + str(result))
        index = solver.getValue(terms["i"]).getIntegerValue()
        witnesses.append(alphabet[index])
        solver.assertFormula(solver.mkTerm(
            Kind.DISTINCT, terms["i"], solver.mkInteger(index)))
    return witnesses, False if witnesses else None

def apply_cipher(spec, ch):
    alpha = "abcdefghijklmnopqrstuvwxyz"
    if ch.lower() not in alpha:
        return ch
    index = alpha.index(ch.lower())
    family = spec["cipher"]
    if family == "caesar":
        out = alpha[(index + int(spec["shift"])) % 26]
    elif family == "atbash":
        out = alpha[25-index]
    elif family == "keyboard":
        out = "qwertyuiopasdfghjklzxcvbnm"[index]
    else:
        raise ValueError("Unknown cipher")
    return out.upper() if ch.isupper() else out

LEGACY_PROMPT = """Please generate a rule that maps the following inputs to their corresponding outputs using a Python function. The input is a string. The output is a string.
{feedback}
{examples}
Return a Python function named fn(x), without the function call.
"""
ICL_INSTRUCTION = "Infer the same character substitution used in the examples. Preserve letter case."

class CryptographyTask(BenchmarkTask):
    default_id = 'caesar:0'
    oracle_name = "cvc5_QF_LIA"
    evaluate_all = True
    prompt_template = LEGACY_PROMPT
    icl_instruction = ICL_INSTRUCTION

    icl_ce_seed_examples = True

    def generate_examples(self, count, *, seed=None, min_length=1, max_length=10,
                          alphabet=string.ascii_letters):
        """Generate IO from this setting's GT and coverage tier, without stored train IO."""
        seed = self.seed if seed is None else seed
        return _pairs(generate_training_io(
            count, family=self.family, shift=self.shift, covered_letters=self.covered_letters,
            seed=f'{seed}:crypto:training:{self.generation_id}', min_length=min_length,
            max_length=max_length, alphabet=alphabet, exclude=self._excluded_eval_inputs))

    def _load(self, benchmark_id, eval_size, crypto_setting, crypto_ood_ratio, train_size=None):
        family, row = benchmark_id.split(':') if ':' in benchmark_id else (benchmark_id, '0')
        if family not in FAMILIES:
            raise ValueError('Unknown cipher family')
        if crypto_setting not in {'paper', 'legacy'}:
            raise ValueError('crypto_setting must be paper or legacy')
        if crypto_ood_ratio != 0:
            raise ValueError('Published OOD training is disabled; Crypto training is generated from GT')
        if train_size is not None and type(train_size) is not int:
            raise ValueError('train_size must be an integer or None')
        self.generation_id = f'{family}:{int(row)}'
        coverage = setting(self.generation_id)
        self.family, self.shift = family, coverage['shift']
        self.covered_letters = coverage['covered_letters']
        self.crypto_setting = crypto_setting
        self._excluded_eval_inputs = [pair['input'] for pair in coverage['eval']]
        self.eval = _pairs(coverage['eval'])[:eval_size if eval_size and eval_size > 0 else None]
        count = train_size if train_size is not None and train_size > 0 else DEFAULT_TRAIN_SIZE
        self.train = self.generate_examples(count)
        initial_size = min(INITIAL_TRAIN_SIZE, count)
        self.episode_defaults = {'start_size': initial_size, 'ce_start_size': initial_size}
        self.shuffle_training = False
        self.allow_regularization = False
        self.prompt_template = PAPER_PROMPT if crypto_setting == 'paper' else LEGACY_PROMPT
        self.oracle_name = 'cvc5_bounded_symbolic_Python' if crypto_setting == 'paper' else 'cvc5_QF_LIA'
        self.log_suffix = f"__{TRAINING_PROTOCOL}_{EVAL_PROTOCOL}_L{coverage['level']}_seed{self.seed}_{crypto_setting}"
        self.task_settings = {
            'crypto_setting': crypto_setting, 'n_train': count, 'n_test': len(self.eval),
            'selection_protocol': SELECTION_PROTOCOL, 'active_settings': 50, 'source_settings': 300,
            'noise_ratio': 0.0, 'ood_ratio': 0.0,
            'hypothesis': 'Python_fn_x' if crypto_setting == 'paper' else 'closed_cipher_JSON',
            'paper_task_protocol': False, 'training_protocol': TRAINING_PROTOCOL,
            'training_source': 'runtime_GT_generator', 'generation_seed': self.seed,
            'evaluation_source':coverage['eval_source'],'evaluation_protocol':EVAL_PROTOCOL,
            'evaluation_seed':coverage['eval_seed'],'n_test_available':len(coverage['eval']),
            'eval_inputs_excluded_from_training':True,
            'eval_sha256':hashlib.sha256(json.dumps(self.eval,ensure_ascii=False).encode()).hexdigest(),
            'initial_training_examples': initial_size,
            'covered_letters': self.covered_letters, 'training_coverage': self.covered_letters / 26,
            'target_expected_coverage': coverage['target_expected_coverage'],
            'generation_length_range': [1, 10],
            'training_sha256': hashlib.sha256(json.dumps(self.train, ensure_ascii=False).encode()).hexdigest(),
            'method': 'shared_CE_pipeline_not_paper_SRR', 'regularization_applied': False,
            'prompt_variant': 'base_with_reasoning_and_ans',
            'oracle_policy': 'bounded_symbolic_python_crypto_v1' if crypto_setting == 'paper' else 'legacy_substitution',
            'oracle_domain': {'alphabet': 'ASCII A-Z/a-z', 'min_length': 0, 'max_length': 10},
        }

    def annotate_difficulty(self):
        self.task_settings['Difficulty']['basis_config_matches'] = True
        difficulty = self.task_settings['Difficulty']
        letters = {c for x, _ in self.train for c in x}
        difficulty.update(training_protocol=TRAINING_PROTOCOL,
                          training_entries=len(self.train),
                          initial_training_entries=self.episode_defaults['ce_start_size'],
                          covered_letters=len({c.lower() for c in letters}),
                          coverage=len({c.lower() for c in letters}) / 26,
                          missing_lowercase_letters=26-len({c.lower() for c in letters}),
                          missing_case_sensitive_letters=52-len(letters))

    def extract_candidate(self, response, default_extractor, multiple=False):
        if self.crypto_setting == 'legacy':
            return default_extractor(response)
        return extract_candidates(response, extract_program, multiple)

    def format_pair(self, x, y):
        if self.crypto_setting == 'paper':
            return f"Input: {x}\nOutput: {y}"
        return super().format_pair(x, y)

    def predict(self, candidate, x):
        if self.crypto_setting == 'legacy':
            spec = json.loads(candidate)
            return ''.join((apply_cipher(spec, ch) for ch in x))
        with _time_limit():
            output = compile_program(candidate)(x)
        if not isinstance(output, str):
            raise ValueError('fn(x) must return a string')
        return output

    def reference_output(self, x):
        spec = {'cipher': self.family}
        if self.shift is not None:
            spec['shift'] = self.shift
        return ''.join((apply_cipher(spec, ch) for ch in x))

    @property
    def oracle_guarantee(self):
        return 'equivalent_on_bounded_domain_only' if self.crypto_setting == 'paper' else 'finite_domain_equivalence'

    def _counterexamples(self, candidate, limit, llm_call=None):
        if self.crypto_setting == 'paper':
            reference = {"cipher": self.family, "shift": self.shift}

            def replay(word):
                try:
                    return self.predict(candidate, word) != self.reference_output(word)
                except Exception:
                    return True

            words, equivalent, details = search(candidate, reference, limit=limit, replay=replay)
            self.last_oracle_details = details
            return [(word, self.reference_output(word)) for word in words], equivalent
        reference = {"cipher": self.family}
        if self.shift is not None:
            reference["shift"] = self.shift
        letters, equivalent = _crypto_smt(reference, json.loads(candidate), limit)
        return [(ch, self.reference_output(ch)) for ch in letters], equivalent


# Task-local difficulty definition and complete setting discovery.
DIFFICULTY_SCHEME = {
    'levels': 5,
    'axis': 'training_information_coverage',
    'basis': 'Fixed 50-setting representative selection from 300 archived IDs: five levels, ten each. Each level covers Caesar shifts 1..5 plus Atbash and Keyboard; extra Atbash/Keyboard replicas alternate 3/2. Closest feasible coverage means are selected without using model results. Generate a shared eight-example initial prefix and a runtime std pool with expected unique-letter counts 26, 19.75, 13.5, 7.25, 1 (uniform steps of 6.25); higher levels expose fewer mappings. Integer mixtures approximate the original targets; ten-setting tier means may differ by 0.05 letters.',
    'limitations': 'Controlled information coverage, not measured model difficulty. Caesar shifts and the two fixed mappings are unchanged; family priors may solve even one-letter coverage. Applies to runtime GT generation using the coverage_v1 setting assignments: all std samples stay in one selected alphabet, and std/CE share a coverage-complete initial prefix. Published training/OOD examples are not used.',
}

def setting_ids():
    return [row['id'] for row in dataset()['settings']]


def difficulty_entries(read):
    entries = []
    def add(ident, level, features):
        entries.append((ident, level, features))
    coverage_data=json.loads(read(ACTIVE))
    read(GENERATED)
    for family in ('caesar','atbash','keyboard'):
        read(DATA / 'raw' / f'{family}.jsonl')
    for row in coverage_data['settings']:
        covered = row['covered_letters']
        add(row['id'],row['level'],{
            'training_protocol':TRAINING_PROTOCOL, 'coverage_assignment_protocol':PROTOCOL, 'selection_protocol':SELECTION_PROTOCOL, 'family':row['family'],
            'shift':row['shift'], 'training_entries':DEFAULT_TRAIN_SIZE,
            'eval_entries':len(row['eval']),'evaluation_protocol':EVAL_PROTOCOL,
            'initial_training_entries':INITIAL_TRAIN_SIZE, 'initial_input_length':10,
            'input_length_min':1, 'input_length_max':10,
            'target_expected_letters':row['target_expected_letters'],
            'target_expected_coverage':row['target_expected_coverage'],
            'covered_letters':covered,
            'coverage':covered/26,
            'missing_lowercase_letters':26-covered,
            'missing_case_sensitive_letters':52-2*covered})
    return entries


if __name__ == '__main__':
    coverage_main()
