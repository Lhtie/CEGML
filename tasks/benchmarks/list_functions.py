"""List Functions data, prompts, execution, bounded equivalence and CE search."""

import ast
import csv
import hashlib
import json
from functools import lru_cache
import random
from copy import deepcopy
from ._base import BenchmarkTask, DATA_ROOT, _pairs, _read_jsonl
from ._python import (_time_limit, extract_candidates, extract_program, program_function,
                      execute_program)
from ._smt import _smt_solver, _smt_choice

DATA = DATA_ROOT / 'list_functions'
SOURCE = DATA / 'raw/list_functions.jsonl'
ACTIVE = DATA / 'extended_50.json'
GENERATED = DATA / 'generated'
BASE_SELECTION_PROTOCOL = 'list_representative_30_3tiers_v1'
SELECTION_PROTOCOL = 'list_extended_50_5tiers_v1'
SYNTHETIC_EVAL_PROTOCOL = 'list_synthetic_fixed_eval_v1'
SYNTHETIC_EVAL_POOL_SIZE = 512
EVAL_PROTOCOL = 'list_fixed_GT_eval_1000_v1'
DEFAULT_EVAL_SIZE = 1000
SOURCE_TO_ACTIVE_TIER = {1:1, 2:1, 3:2, 4:3, 5:3}
TIER_COUNTS = (10, 10, 10, 10, 10)
# Extend L3's inclusive score span (36..173) upward by the same width, 138.
EXTENSION_SCORE_BANDS = {4: (174, 311), 5: (312, 449)}
SYNTHETIC_COMPOSITIONS = {
    4: (('c144', 'c200'), ('c152', 'c144'), ('c200', 'c166'),
        ('c166', 'c152'), ('c144', 'c180'), ('c200', 'c180'),
        ('c227', 'c144'), ('c166', 'c227'), ('c152', 'c227'), ('c180', 'c227')),
    5: (('c144', 'c166', 'c227'), ('c200', 'c227', 'c144'),
        ('c152', 'c144', 'c227'), ('c166', 'c200', 'c227'),
        ('c227', 'c166', 'c152'), ('c180', 'c227', 'c144'),
        ('c227', 'c180', 'c166'), ('c152', 'c227', 'c200'),
        ('c227', 'c200', 'c180'), ('c180', 'c152', 'c227')),
}
TRAINING_PROTOCOL = 'list_random_GT_v1'
SEED = 43
DEFAULT_TRAIN_SIZE = 384
INITIAL_TRAIN_SIZE = 8
INPUT_MIN_LENGTH, INPUT_MAX_LENGTH = 3, 10
INPUT_MIN_VALUE, INPUT_MAX_VALUE = 0, 999
MAX_OUTPUT_ITEMS = 512
SAMPLING_MODES = ('uniform', 'small_alphabet', 'zero_markers', 'ascending',
                  'descending', 'constant', 'alternating', 'boundary_values', 'constant_markers')


@lru_cache(maxsize=1)
def source_dataset():
    """Archived original 250 tasks; no source training IO enters runtime learning."""
    return _read_jsonl(SOURCE)


def operation_tags(source):
    tags = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                tags.add('call:' + node.func.id)
            elif isinstance(node.func, ast.Attribute):
                tags.add('method:' + node.func.attr)
        elif isinstance(node, (ast.For, ast.While, ast.If, ast.IfExp, ast.comprehension,
                               ast.Slice, ast.Subscript, ast.BinOp, ast.Compare)):
            tags.add(type(node).__name__)
        elif isinstance(node, (ast.operator, ast.cmpop)):
            tags.add(type(node).__name__)
    return sorted(tags)


def _build_original_representatives():
    """Select ten per merged AST tier from the previous 50 representatives."""
    ranked = sorted(source_dataset(), key=lambda r: (ast_features(r['function'])['score'], r['id']))
    previous = []
    for source_level in range(1, 6):
        band = ranked[(source_level-1)*50:source_level*50]
        used = set()
        for slot in range(10):
            pool = list(band[slot*5:slot*5+5])
            random.Random(f'{SEED}:list:representative:{source_level}:{slot}').shuffle(pool)
            anchor = next((r for r in pool if r['id'] in {'c102', 'c170'}), None)
            row = anchor or (band[0] if slot == 0 else band[-1] if slot == 9 else
                             max(pool, key=lambda r: len(set(operation_tags(r['function'])) - used)))
            tags = operation_tags(row['function']);used.update(tags)
            rank = (source_level-1)*50 + band.index(row) + 1
            previous.append({'id': row['id'], 'level': SOURCE_TO_ACTIVE_TIER[source_level],
                             'source_level':source_level,'source_population_rank': rank,
                             'source_rank_slice': [(source_level-1)*50+slot*5+1, (source_level-1)*50+slot*5+5],
                             'ast_features': ast_features(row['function']), 'operation_tags': tags,
                             'function': row['function'], 'eval': row['test']})
    selected = []
    for level, count in enumerate(TIER_COUNTS[:3], 1):
        band = [row for row in previous if row['level'] == level]
        used = set()
        width = len(band) // count
        for slot in range(count):
            pool = band[slot*width:(slot+1)*width]
            candidates = list(pool)
            random.Random(f'{SEED}:list:representative30:{level}:{slot}').shuffle(candidates)
            anchor = next((row for row in candidates if row['id'] in {'c102', 'c106', 'c170'}), None)
            row = anchor or (band[0] if slot == 0 else band[-1] if slot == count-1 else
                             max(candidates, key=lambda r: len(set(r['operation_tags']) - used)))
            used.update(row['operation_tags'])
            selected.append({**row, 'selection_rank_slice':
                             [pool[0]['source_rank_slice'][0], pool[-1]['source_rank_slice'][1]]})
    tiers = [{'level':level,'source_levels':[old for old,new in SOURCE_TO_ACTIVE_TIER.items() if new==level],
              'ids':[row['id'] for row in selected if row['level']==level]} for level in range(1,4)]
    return {'protocol': BASE_SELECTION_PROTOCOL, 'seed': SEED, 'source_population': len(ranked),
            'source_file': str(SOURCE.relative_to(DATA_ROOT.parent)),
            'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'candidate_population': len(previous),
            'selection_basis': 'Select 30 tasks from the previous 50 weighted-AST representatives. '
                               'Keep merged tiers: old L1/L2 into L1, old L3 into L2, old L4/L5 into L3. '
                               'Select one of each adjacent pair in L1/L3 (10 each); keep all ten in L2. '
                               'Within each slice prefer new operation tags, with fixed-seed tie breaking; '
                               'preserve tier endpoints and documented anchors c102/c106/c170. '
                               'GT, original eval and 250-task source ranks are preserved. No model outcomes used.',
            'tiers': tiers, 'settings': selected}


def compose_reference(stages):
    """Inline each existing rule into one fn(x); all stages contribute executable code."""
    originals = {row['id']: row['function'] for row in source_dataset()}
    body = ast.parse('x = x[:]').body
    for index, ident in enumerate(stages, 1):
        function = ast.parse(originals[ident]).body[0]
        returns = [node for node in ast.walk(function) if isinstance(node, ast.Return)]
        if len(returns) != 1 or returns[0] is not function.body[-1]:
            raise ValueError(f'{ident} must have a single final return for composition')
        locals_ = {node.id for node in ast.walk(function)
                   if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)} - {'x'}

        class RenameLocals(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id in locals_:
                    node.id = f's{index}_{node.id}'
                return node

        function = RenameLocals().visit(function)
        body.extend(function.body[:-1])
        body.append(ast.Assign(targets=[ast.Name(id='x', ctx=ast.Store())],
                               value=function.body[-1].value))
    body.append(ast.Return(value=ast.Name(id='x', ctx=ast.Load())))
    function = ast.FunctionDef(name='fn', args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg='x')], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body, decorator_list=[])
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    return ast.unparse(tree) + '\n'


def _reference(source):
    functions = [node.name for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
    name = 'fn' if 'fn' in functions else functions[0]
    namespace = {};exec(source, namespace)
    return name, namespace[name]


def _generation_constants(source):
    return tuple(sorted({node.value for node in ast.walk(ast.parse(source))
                         if isinstance(node, ast.Constant) and type(node.value) is int
                         and INPUT_MIN_VALUE <= node.value <= INPUT_MAX_VALUE}))


def _synthetic_evaluation(stages, source, seed):
    """Keep ten fixed pairs, covering a witness against omission of every stage."""
    _, reference = _reference(source)
    pool = generate_io(reference, SYNTHETIC_EVAL_POOL_SIZE, seed=seed,
                       constants=_generation_constants(source))
    ablated = [_reference(compose_reference(stages[:index] + stages[index+1:]))[1]
               for index in range(len(stages))]
    coverage = [{index for index, predict in enumerate(ablated)
                 if predict(deepcopy(row['input'])) != row['output']} for row in pool]
    remaining = set(range(len(stages)))
    selected = []
    while remaining:
        index = max(range(len(pool)), key=lambda i: len(coverage[i] & remaining))
        if not coverage[index] & remaining:
            raise ValueError(f'No evaluation witness for composition stages {sorted(remaining)}: {stages}')
        selected.append(index)
        remaining -= coverage[index]
    selected.extend(index for index in range(len(pool)) if index not in selected)
    return [{'input': pool[index]['input'], 'output': pool[index]['output']} for index in selected[:10]]


def build_representatives():
    """Preserve the selected original 30 and add ten compositional tasks per new tier."""
    data = _build_original_representatives()
    synthetic = []
    for level, compositions in SYNTHETIC_COMPOSITIONS.items():
        low, high = EXTENSION_SCORE_BANDS[level]
        for index, stages in enumerate(compositions, 1):
            ident = f'synthetic_l{level}_{index:02d}'
            source = compose_reference(stages)
            features = ast_features(source)
            if not low <= features['score'] <= high:
                raise ValueError(f'{ident} score {features["score"]} outside L{level} [{low}, {high}]')
            eval_seed = f'{SEED}:list:synthetic_eval:{ident}'
            evaluation = _synthetic_evaluation(stages, source, eval_seed)
            synthetic.append({'id': ident, 'level': level, 'source_level': None,
                'source_population_rank': None, 'source_rank_slice': None,
                'selection_rank_slice': None, 'origin': 'synthetic_composition',
                'composition': list(stages), 'ast_features': features,
                'operation_tags': operation_tags(source), 'function': source,
                'eval_source': 'fixed_GT_generated', 'eval_protocol': SYNTHETIC_EVAL_PROTOCOL,
                'eval_seed': eval_seed, 'eval_candidate_pool_size': SYNTHETIC_EVAL_POOL_SIZE,
                'eval_stage_coverage': 'witness_against_omission_of_each_stage', 'eval': evaluation})
    data.update(protocol=SELECTION_PROTOCOL, synthetic_population=len(synthetic),
                active_population=sum(TIER_COUNTS),
                extension_score_bands={f'L{level}': list(bounds)
                                       for level, bounds in EXTENSION_SCORE_BANDS.items()},
                selection_basis=data['selection_basis'] + ' Preserve these 30 tasks in L1-L3. '
                    'Add ten two-stage compositions in L4 and ten three-stage compositions in L5. '
                    'Inline all stages into one function, without unused helpers or padding. '
                    'Extend the inclusive L3 AST span (36..173) upward by 138: L4 174..311, L5 312..449. '
                    'New tasks have ten fixed, independently seeded GT-generated eval pairs selected '
                    'from a 512-pair pool to witness omission of every composition stage.')
    data['settings'].extend(synthetic)
    for row in data['settings']:
        original = row['eval']
        if len(original) != 10 or len({tuple(pair['input']) for pair in original}) != 10:
            raise ValueError(f'{row["id"]}: expected ten unique original eval inputs')
        _, reference = _reference(row['function'])
        if any(reference(deepcopy(pair['input'])) != pair['output'] for pair in original):
            raise ValueError(f'{row["id"]}: original eval differs from GT')
        eval_seed = f'{SEED}:list:eval1000:{row["id"]}'
        extra = generate_io(reference,DEFAULT_EVAL_SIZE-len(original),seed=eval_seed,
                            exclude=[pair['input'] for pair in original],
                            constants=_generation_constants(row['function']))
        row.update(eval_original_source=row.get('eval_source','original_dataset'),
                   eval_original_protocol=row.get('eval_protocol'),
                   eval_original_seed=row.get('eval_seed'),
                   eval_protocol=EVAL_PROTOCOL,eval_seed=SEED,eval_augmentation_seed=eval_seed,
                   eval_source=('synthetic_10_plus_fixed_GT_generated_990' if row['level']>3
                                else 'original_10_plus_fixed_GT_generated_990'),
                   eval=original+[{'input':pair['input'],'output':pair['output']} for pair in extra])
    data.update(evaluation_protocol=EVAL_PROTOCOL,default_eval_entries=DEFAULT_EVAL_SIZE)
    data['selection_basis'] += ' Preserve the original ten eval pairs as a prefix and append 990 independently seeded GT pairs per task.'
    data['tiers'].extend({'level': level, 'source_levels': [],
                         'ast_score_band': list(EXTENSION_SCORE_BANDS[level]),
                         'ids': [row['id'] for row in synthetic if row['level'] == level]}
                        for level in EXTENSION_SCORE_BANDS)
    return data


@lru_cache(maxsize=1)
def dataset():
    data = json.loads(ACTIVE.read_text())
    rows = data['settings']
    if (data['protocol'] != SELECTION_PROTOCOL or len(rows) != sum(TIER_COUNTS)
            or len({r['id'] for r in rows}) != sum(TIER_COUNTS)
            or any(sum(r['level'] == level for r in rows) != count for level,count in enumerate(TIER_COUNTS,1))
            or any(SOURCE_TO_ACTIVE_TIER.get(r.get('source_level')) != r['level']
                   for r in rows if r['level'] <= 3)
            or any(r.get('eval_protocol') != EVAL_PROTOCOL or len(r['eval']) != DEFAULT_EVAL_SIZE for r in rows)
            or any(r.get('origin') != 'synthetic_composition'
                   or not EXTENSION_SCORE_BANDS[r['level']][0] <= r['ast_features']['score'] <= EXTENSION_SCORE_BANDS[r['level']][1]
                   for r in rows if r['level'] > 3)):
        raise ValueError('Invalid List Functions representative inventory')
    return data


@lru_cache(maxsize=1)
def _lookup():
    return {row['id']: row for row in dataset()['settings']}


def prepare_data():
    data = build_representatives()
    ACTIVE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    with ACTIVE.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'tier', 'source_population_rank', 'ast_score', 'operation_tags',
                         'origin', 'composition', 'n_train', 'n_eval'])
        for row in data['settings']:
            writer.writerow([row['id'], 'L'+str(row['level']), row['source_population_rank'],
                             row['ast_features']['score'], '|'.join(row['operation_tags']),
                             row.get('origin', 'original_dataset'), '|'.join(row.get('composition', [])),
                             DEFAULT_TRAIN_SIZE, len(row['eval'])])
    dataset.cache_clear();_lookup.cache_clear()
    GENERATED.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in data['settings']:
        if row['level'] <= 3:
            continue
        exported = generate_dataset(row['id'])
        path = GENERATED / (row['id'] + '.json')
        path.write_text(json.dumps(exported, ensure_ascii=False, indent=2) + '\n')
        manifest.append({'id': row['id'], 'tier': f'L{row["level"]}', 'file': path.name,
                         'ast_score': row['ast_features']['score'],
                         'n_train': len(exported['train']), 'n_eval': len(exported['eval']),
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (GENERATED / 'manifest.json').write_text(json.dumps({
        'protocol': SELECTION_PROTOCOL, 'seed': SEED, 'settings': manifest}, indent=2) + '\n')
    print('Prepared 50 List Functions tasks in 5 tiers (10 each); exported 20 new train/eval datasets. Original inventories retained.')


def _sample_input(rng, mode, min_length, max_length, min_value, max_value, constants=()):
    length = rng.randint(min_length, max_length)
    values = [rng.randint(min_value, max_value) for _ in range(length)]
    if mode == 'constant_markers' and constants and length:
        for index in rng.sample(range(length), min(len(constants), length)):
            values[index] = rng.choice(constants)
    elif mode == 'small_alphabet':
        pool = [rng.randint(min_value, max_value) for _ in range(rng.randint(2, 4))]
        values = [rng.choice(pool) for _ in range(length)]
    elif mode == 'zero_markers' and min_value <= 0 <= max_value and length:
        for index in rng.sample(range(length), min(2, length)):
            values[index] = 0
    elif mode == 'ascending':
        values.sort()
    elif mode == 'descending':
        values.sort(reverse=True)
    elif mode == 'constant':
        values = [rng.randint(min_value, max_value)] * length
    elif mode == 'alternating':
        a, b = rng.randint(min_value, max_value), rng.randint(min_value, max_value)
        values = [a if i % 2 == 0 else b for i in range(length)]
    elif mode == 'boundary_values':
        pool = sorted({min_value, max_value} | {v for v in (0,1,2,9,10,11,99,100,101,999) if min_value <= v <= max_value})
        values = [rng.choice(pool) for _ in range(length)]
    return values


def generate_io(reference, count, *, seed=43, min_length=INPUT_MIN_LENGTH,
                max_length=INPUT_MAX_LENGTH, min_value=INPUT_MIN_VALUE,
                max_value=INPUT_MAX_VALUE, exclude=(), max_output_items=MAX_OUTPUT_ITEMS, constants=()):
    """Seeded mixed-pattern sampling, labeled by GT; reject invalid or oversized outputs."""
    if type(count) is not int or count < 0:
        raise ValueError('count must be a non-negative integer')
    if any(type(v) is not int for v in (min_length,max_length,min_value,max_value,max_output_items)):
        raise ValueError('Generation bounds must be integers')
    if not 0 <= min_length <= max_length or min_value > max_value or max_output_items < 1:
        raise ValueError('Invalid list generation bounds')
    constants = tuple(v for v in constants if type(v) is int and min_value <= v <= max_value)
    seen = {tuple(x) for x in exclude}
    capacity = sum((max_value-min_value+1)**n for n in range(min_length,max_length+1))
    excluded_count = sum(min_length <= len(x) <= max_length and all(min_value <= v <= max_value for v in x) for x in seen)
    if count > capacity - excluded_count:
        raise ValueError('Requested more unique inputs than the remaining generation domain contains')
    rng = random.Random(seed);result = [];modes = [];attempts = 0
    while len(result) < count:
        attempts += 1
        if attempts > max(1000,count*100):
            raise RuntimeError(f'Generated only {len(result)}/{count} valid unique IO after {attempts-1} attempts')
        if not modes:
            modes = list(SAMPLING_MODES);rng.shuffle(modes)
        mode = modes.pop()
        x = _sample_input(rng, mode, min_length,max_length,min_value,max_value, constants)
        key = tuple(x)
        if key in seen:
            continue
        seen.add(key)
        try:
            with _time_limit(1):
                y = reference(deepcopy(x))
            if (not isinstance(y,list) or any(type(v) is not int for v in y)
                    or len(y) > max_output_items):
                continue
        except Exception:
            continue
        result.append({'input':x, 'output':y, 'sampling_mode':mode})
    return result


def generate_dataset(benchmark_id, *, seed=SEED, train_size=DEFAULT_TRAIN_SIZE, eval_size=None):
    """Export the runtime GT training pool and the task's fixed ten-pair eval."""
    if train_size is not None and type(train_size) is not int:
        raise ValueError('train_size must be an integer or None')
    count = train_size if train_size is not None and train_size > 0 else DEFAULT_TRAIN_SIZE
    item = _lookup()[benchmark_id]
    _, reference = _reference(item['function'])
    training = generate_io(reference, count, seed=f'{seed}:list:training:{benchmark_id}',
                           exclude=[row['input'] for row in item['eval']],
                           constants=_generation_constants(item['function']))
    return {'id': benchmark_id, 'level': item['level'],
            'origin': item.get('origin', 'original_dataset'),
            'protocol': SELECTION_PROTOCOL, 'training_protocol': TRAINING_PROTOCOL,
            'training_seed': seed, 'function': item['function'],
            'composition': item.get('composition', []),
            'eval_source': item.get('eval_source', 'original_dataset'),
            'eval_protocol': item.get('eval_protocol'), 'eval_seed': item.get('eval_seed'),
            'eval_augmentation_seed': item.get('eval_augmentation_seed'),
            'eval_original_source': item.get('eval_original_source'),
            'eval_candidate_pool_size': item.get('eval_candidate_pool_size'),
            'eval_stage_coverage': item.get('eval_stage_coverage'),
            'train': training,
            'eval': deepcopy(item['eval'][:eval_size if eval_size and eval_size > 0 else None])}


PROMPT = '''Please generate a rule that maps the following inputs to their corresponding outputs using a Python function. The input is a list of integers. The output is also a list of integers.

{examples}

Please format your Python function as follows:

```python
def fn(x):
    # Your code here
```

Include the complete function definition, without a function call, inside the requested <ans> tags.
{feedback}'''

def execute(source, x):
    output = execute_program(source, x)
    if not isinstance(output, list) or any(type(v) is not int for v in output):
        raise ValueError('fn(x) must return a list of integers')
    return output

def _seq_expr(node):
    """Translate a useful subset of list expressions to SMT sequence theory."""
    if isinstance(node, ast.Name) and node.id == "x":
        return "x"
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f"(- {_seq_expr(node.operand)})"
    if isinstance(node, ast.List):
        if not node.elts:
            return "(as seq.empty (Seq Int))"
        parts = [f"(seq.unit {_seq_expr(item)})" for item in node.elts]
        return parts[0] if len(parts) == 1 else "(seq.++ " + " ".join(parts) + ")"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return f"(seq.++ {_seq_expr(node.left)} {_seq_expr(node.right)})"
    if isinstance(node, ast.Subscript):
        base = _seq_expr(node.value)
        sub = node.slice
        if isinstance(sub, ast.Slice):
            if sub.step is not None:
                if isinstance(sub.step, ast.UnaryOp) and isinstance(sub.step.op, ast.USub) and isinstance(sub.step.operand, ast.Constant) and sub.step.operand.value == 1 and sub.lower is None and sub.upper is None:
                    return f"(seq.rev {base})"
                raise ValueError("Unsupported slice step")
            def pos(value, default):
                if value is None:
                    return default
                v = _seq_expr(value)
                return f"(+ (seq.len {base}) {v})" if v.startswith("(- ") else v
            lo = pos(sub.lower, "0")
            hi = pos(sub.upper, f"(seq.len {base})")
            return f"(seq.extract {base} {lo} (- {hi} {lo}))"
        index = _seq_expr(sub)
        if index.startswith("(- "):
            index = f"(+ (seq.len {base}) {index})"
        return f"(seq.nth {base} {index})"
    raise ValueError("Function is outside the SMT sequence subset")

def _return_seq(source):
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    function = next((node for node in functions if node.name == "fn"),
                    next((node for node in functions if node.name == "transform"), functions[0]))
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return):
        raise ValueError("Function is outside the SMT sequence subset")
    return _seq_expr(function.body[0].value)

def _list_sequence_smt(reference, candidate, *, excluded_inputs=()):
    """Search bounded lengths with symbolic list elements in cvc5 sequence theory."""
    left, right = _return_seq(reference), _return_seq(candidate)
    for length in range(INPUT_MIN_LENGTH, INPUT_MAX_LENGTH + 1):
        names = [f"v{i}" for i in range(length)]
        xexpr = "(seq.++ " + " ".join(f"(seq.unit {v})" for v in names) + ")"
        script = ["(set-logic ALL)"]
        script += [f"(declare-const {v} Int)" for v in names]
        script += [f"(assert (and (<= {INPUT_MIN_VALUE} {v}) (<= {v} {INPUT_MAX_VALUE})))" for v in names]
        for excluded in excluded_inputs:
            if len(excluded) == length:
                equalities = ' '.join(f'(= {name} {value})' for name,value in zip(names,excluded))
                script.append(f'(assert (not (and {equalities})))')
        script += [f"(define-fun x () (Seq Int) {xexpr})",
                   f"(assert (not (= {left} {right})))"]
        solver, terms = _smt_solver(script)
        result = solver.checkSat()
        if result.isSat():
            return [solver.getValue(terms[name]).getIntegerValue() for name in names]
        if not result.isUnsat():
            raise RuntimeError("cvc5 returned unknown: " + str(result))
    return None

ICL_INSTRUCTION = "Infer the same transformation of integer lists used in the examples."

class ListFunctionsTask(BenchmarkTask):
    default_id = 'c102'
    oracle_name = "cvc5_sequence_or_bounded_Python"
    oracle_guarantee = "heuristic_not_global_proof"
    evaluate_all = True
    prompt_template = PROMPT
    icl_instruction = ICL_INSTRUCTION

    icl_ce_seed_examples = True

    def _load(self, benchmark_id, eval_size, train_size=None, **_):
        if benchmark_id not in _lookup():
            raise ValueError(f'List Functions {benchmark_id!r} is outside the active {sum(TIER_COUNTS)}; see {ACTIVE}')
        item = _lookup()[benchmark_id]
        self.eval = _pairs(item['eval'])[:eval_size if eval_size and eval_size > 0 else None]
        self._excluded_eval_inputs = [row['input'] for row in item['eval']]
        self.reference_source = item['function']
        self.generation_constants = _generation_constants(self.reference_source)
        self.reference_name, self.reference = _reference(self.reference_source)
        if train_size is not None and type(train_size) is not int:
            raise ValueError('train_size must be an integer or None')
        count = train_size if train_size is not None and train_size > 0 else DEFAULT_TRAIN_SIZE
        self.train = self.generate_examples(count)
        initial_size = min(INITIAL_TRAIN_SIZE,count)
        self.episode_defaults = {'start_size':initial_size, 'ce_start_size':initial_size}
        self.shuffle_training = False;self.allow_regularization = False
        self.log_suffix = f'__{TRAINING_PROTOCOL}_{EVAL_PROTOCOL}_seed{self.seed}'
        self.task_settings = {
            'list_setting':'generated_GT', 'training_protocol':TRAINING_PROTOCOL,
            'selection_protocol':SELECTION_PROTOCOL, 'training_source':'runtime_GT_generator',
            'source_population':250, 'active_population':sum(TIER_COUNTS),
            'task_origin':item.get('origin', 'original_dataset'),
            'composition':item.get('composition', []),
            'evaluation_source':item.get('eval_source', 'original_dataset'),
            'evaluation_protocol':item.get('eval_protocol'), 'evaluation_seed':item.get('eval_seed'),
            'evaluation_augmentation_seed':item['eval_augmentation_seed'],
            'evaluation_original_source':item['eval_original_source'],
            'n_test_available':len(item['eval']),
            'eval_sha256':hashlib.sha256(json.dumps(self.eval).encode()).hexdigest(),
            'evaluation_stage_coverage':item.get('eval_stage_coverage'),
            'n_train':count, 'n_test':len(self.eval), 'generation_seed':self.seed,
            'initial_training_examples':initial_size, 'sampling_modes':list(SAMPLING_MODES),
            'gt_marker_values':list(self.generation_constants),
            'generation_domain':{'length_min':INPUT_MIN_LENGTH, 'length_max':INPUT_MAX_LENGTH,
                                 'value_min':INPUT_MIN_VALUE, 'value_max':INPUT_MAX_VALUE,
                                 'max_output_items':MAX_OUTPUT_ITEMS},
            'training_sha256':hashlib.sha256(json.dumps(self.train).encode()).hexdigest(),
            'noise_ratio':0.0, 'hypothesis':'Python_fn_x', 'python_syntax':'standard_Python',
            'method':'shared_CE_pipeline_not_paper_SRR', 'regularization_applied':False,
            'eval_inputs_excluded_from_training':True,
        }

    def generate_examples(self, count, *, seed=None, **bounds):
        seed = self.seed if seed is None else seed
        return _pairs(generate_io(self.reference,count,
                                 seed=f'{seed}:list:training:{self.benchmark_id}',
                                 exclude=self._excluded_eval_inputs,
                                 constants=self.generation_constants, **bounds))

    def annotate_difficulty(self):
        self.task_settings['Difficulty']['training_protocol'] = TRAINING_PROTOCOL
        self.task_settings['Difficulty']['training_entries'] = len(self.train)

    def extract_candidate(self, response, default_extractor, multiple=False):
        return extract_candidates(response, extract_program, multiple)

    def format_pair(self, x, y):
        return f"Input: {x}\nOutput: {y}"

    def predict(self, candidate, x):
        with _time_limit(10):
            return execute(candidate, deepcopy(x))

    def reference_output(self, x):
        return self.reference(deepcopy(x))

    @staticmethod
    def equal_prediction(predicted, expected):
        return isinstance(predicted, list) and predicted == expected

    def _list_pool(self, size=512):
        # Eval inputs and labels are never added to the CE search pool.
        fresh = self.generate_examples(size,seed=self.rng.randrange(2**64))
        unique = {tuple(x):x for x,_ in self.train + fresh}
        return list(unique.values())

    def supplemental_examples(self, seen, limit):
        additions = []
        for x in self._list_pool(limit):
            try:
                pair = (deepcopy(x), self.reference_output(x))
            except Exception:
                continue
            if pair not in seen and pair not in additions:
                additions.append(pair)
            if len(additions) >= limit:
                break
        return additions

    def _counterexamples(self, candidate, limit, llm_call=None):
        program_function(candidate)
        symbolic_pairs = []
        symbolic_status = "no_witness"
        symbolic_error = None
        try:
            witness = _list_sequence_smt(self.reference_source, candidate, excluded_inputs=self._excluded_eval_inputs)
            if witness is not None:
                symbolic_pairs = [(witness, self.reference_output(witness))]
                symbolic_status = "witness"
        except ValueError:
            # Unsupported translation uses the concrete-search oracle.
            symbolic_status = "unsupported"
        except RuntimeError as exc:
            symbolic_status = "unknown_or_error"
            symbolic_error = str(exc)
        pool = []
        for x in self._list_pool():
            try:
                pool.append((x, self.reference_output(x)))
            except Exception:
                continue
        disagreements = []
        for i, (x, y) in enumerate(pool):
            try:
                if self.predict(candidate, x) != y:
                    disagreements.append(i)
            except Exception:
                disagreements.append(i)
        indices = _smt_choice(disagreements, limit)
        # Operational, noisy equivalence: accept after a completed search
        # finds no witness, not a proof about arbitrary Python inputs.
        equivalent = (True if pool and not disagreements and symbolic_error is None
                      else None)
        self.last_oracle_details = {
            "policy": "generated_search_no_eval_reuse_v1",
            "guarantee": "heuristic_not_global_proof",
            "symbolic_status": symbolic_status,
            "symbolic_domain": {"length_min": INPUT_MIN_LENGTH, "length_max": INPUT_MAX_LENGTH,
                                "element_min": INPUT_MIN_VALUE, "element_max": INPUT_MAX_VALUE},
            "eval_examples_used": False,
            "concrete_sampling": {"modes": list(SAMPLING_MODES), "max_output_items": MAX_OUTPUT_ITEMS},
            "concrete_examples_checked": len(pool),
            "concrete_disagreements": len(disagreements),
            "symbolic_error": symbolic_error,
        }
        pairs = symbolic_pairs
        for index in indices:
            if pool[index] not in pairs:
                pairs.append(pool[index])
            if len(pairs) >= limit:
                break
        pairs = pairs[:limit]
        return pairs, False if pairs else equivalent


# Task-local difficulty definition and complete setting discovery.
DIFFICULTY_SCHEME = {
    'levels': 5,
    'axis': 'reference_syntax_complexity',
    'basis': 'Weighted AST score: nodes +8*loops +4*conditions +3*calls +2*subscripts '
             '+5*comprehensions. Preserve original 250-task ranks and merge source '
             'L1/L2 into active L1, L3 into L2, L4/L5 into L3. Select ten tasks per tier '
             'from the previous 50, using rank slices and operation-tag diversity; '
             'keep GT and original eval for every selected task. Extend L3 score span '
             '36..173 upward with equal width 138: L4 174..311, L5 312..449. '
             'Ten inlined two-stage compositions in L4, ten three-stage compositions in L5.',
    'extension_score_bands': {f'L{level}': list(bounds) for level, bounds in EXTENSION_SCORE_BANDS.items()},
    'limitations': 'Representation-dependent syntax proxy, not empirically calibrated LLM difficulty or a proof of minimal semantic complexity. Original equal scores may cross level boundaries.',
}

def ast_features(source):
    nodes=list(ast.walk(ast.parse(source)))
    counts={'nodes':len(nodes),'loops':sum(isinstance(n,(ast.For,ast.While)) for n in nodes),
            'conditions':sum(isinstance(n,(ast.If,ast.IfExp)) for n in nodes),
            'calls':sum(isinstance(n,ast.Call) for n in nodes),
            'subscripts':sum(isinstance(n,ast.Subscript) for n in nodes),
            'comprehensions':sum(isinstance(n,ast.comprehension) for n in nodes)}
    counts['score']=counts['nodes']+8*counts['loops']+4*counts['conditions']+3*counts['calls']+2*counts['subscripts']+5*counts['comprehensions']
    return counts

def setting_ids():
    return [row['id'] for row in dataset()['settings']]


def difficulty_entries(read):
    data = json.loads(read(ACTIVE))
    read(SOURCE)
    return [(row['id'],row['level'],{**row['ast_features'],
             'source_level':row['source_level'],
             'population_rank':row['source_population_rank'], 'source_population':250,
             'origin':row.get('origin', 'original_dataset'),
             'composition':row.get('composition', []),
             'evaluation_source':row.get('eval_source', 'original_dataset'),
             'eval_entries':len(row['eval']),'evaluation_protocol':EVAL_PROTOCOL,
             'selection_protocol':SELECTION_PROTOCOL, 'training_protocol':TRAINING_PROTOCOL,
             'training_entries':DEFAULT_TRAIN_SIZE, 'operation_tags':row['operation_tags']})
            for row in data['settings']]


if __name__ == '__main__':
    prepare_data()
