"""SCAN partial-rule tasks, disjoint generated IO and task-domain oracle."""

import argparse
import ast
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import random
import re
import time
import urllib.request
import zipfile

from ._base import BenchmarkTask, DATA_ROOT
from ._python import _time_limit, extract_candidates, extract_program, execute_program

SCAN_DATA = DATA_ROOT / 'scan'
ACTIVE = SCAN_DATA / 'representative_50.json'
GENERATED = SCAN_DATA / 'generated'
SELECTION_PROTOCOL = 'scan_partial_rule_tasks_50_v1'
TRAINING_PROTOCOL = 'scan_partial_rules_io_v1'
SPLIT_PROTOCOL = 'scan_partial_rules_80_20_v1'
DEFAULT_TRAIN_SIZE = 384
INITIAL_TRAIN_SIZE = 8
SEED = 43
COMPOSITION_RULES = ('left', 'right', 'opposite_left', 'opposite_right',
                     'around_left', 'around_right', 'twice', 'thrice', 'and', 'after')
LEXICAL_ACTIONS = ('walk', 'look', 'run', 'jump', 'turn_left', 'turn_right')
TIER_RULE_TARGETS = (4, 5.5, 7, 8.5, 10)
EVAL_FILE = SCAN_DATA / 'raw/tasks_test_simple.txt'


@lru_cache(maxsize=1)
def grammar_commands():
    """Enumerate the original finite SCAN grammar, without reading train IO."""
    verbs = ('walk', 'look', 'run', 'jump')
    phrases = list(verbs)
    phrases.extend(f'{verb} {modifier}{direction}'
                   for verb in (*verbs, 'turn')
                   for modifier in ('', 'opposite ', 'around ')
                   for direction in ('left', 'right'))
    clauses = [phrase + repeat for phrase in phrases for repeat in ('', ' twice', ' thrice')]
    return tuple(sorted(clauses + [f'{a} {connector} {b}' for connector in ('and', 'after')
                                   for a in clauses for b in clauses]))


def _translate(command):
    if ' and ' in command:
        a, b = command.split(' and ')
        return _translate(a) + _translate(b)
    if ' after ' in command:
        a, b = command.split(' after ')
        return _translate(b) + _translate(a)
    words = command.split()
    repeat = {'twice': 2, 'thrice': 3}.get(words[-1], 1)
    if repeat != 1:
        words.pop()
    action = [] if words[0] == 'turn' else ['I_' + words[0].upper()]
    turn = ['I_TURN_' + words[-1].upper()] if len(words) > 1 else []
    if 'around' in words:
        actions = (turn + action) * 4
    elif 'opposite' in words:
        actions = turn * 2 + action
    else:
        actions = turn + action
    return actions * repeat


@lru_cache(maxsize=1)
def generated_outputs():
    return {command: ' '.join(_translate(command)) for command in grammar_commands()}


def reference_output(command):
    """Execute the GT interpreter on a valid command in the original grammar."""
    try:
        return generated_outputs()[command]
    except (KeyError, TypeError):
        raise ValueError(f'Not an original SCAN command: {command!r}') from None


def _command_features(command):
    """Parse semantic operators, keeping the six atomic lexical actions separate.

    Bare turn left/right are lexical actions. Plain direction composition applies
    to walk/look/run/jump. Opposite/around also apply to turn, using SCAN's special
    turn semantics. Repetition binds a whole clause; and/after bind two clauses.
    """
    rules, actions = 0, 0
    connector = 'and' if ' and ' in command else 'after' if ' after ' in command else None
    clauses = command.split(f' {connector} ') if connector else [command]
    if connector:
        rules |= 1 << COMPOSITION_RULES.index(connector)
    for clause in clauses:
        words = clause.split()
        if words[-1] in ('twice', 'thrice'):
            rules |= 1 << COMPOSITION_RULES.index(words.pop())
        action = 'turn_'+words[-1] if words[0] == 'turn' else words[0]
        actions |= 1 << LEXICAL_ACTIONS.index(action)
        if 'opposite' in words:
            rule = 'opposite_'+words[-1]
        elif 'around' in words:
            rule = 'around_'+words[-1]
        elif len(words) > 1 and words[0] != 'turn':
            rule = words[-1]
        else:
            continue
        rules |= 1 << COMPOSITION_RULES.index(rule)
    return rules, actions


def composition_rules(command):
    """Return every compositional rule used by a valid original SCAN command."""
    if command not in generated_outputs():
        raise ValueError(f'Not an original SCAN command: {command!r}')
    mask, _ = _command_features(command)
    return frozenset(name for i, name in enumerate(COMPOSITION_RULES) if mask & (1 << i))


def coverage_details(commands):
    rules, actions = 0, 0
    for command in commands:
        rmask, amask = _command_features(command)
        rules |= rmask
        actions |= amask
    observed = [name for i, name in enumerate(COMPOSITION_RULES) if rules & (1 << i)]
    return {'observed_rules': observed, 'observed_rule_count': len(observed),
            'rule_coverage': len(observed)/len(COMPOSITION_RULES),
            'observed_lexical_actions': [name for i, name in enumerate(LEXICAL_ACTIONS)
                                         if actions & (1 << i)]}


def _read_pairs(path):
    return tuple(tuple(line.removeprefix('IN: ').split(' OUT: '))
                 for line in path.read_text().splitlines())


@lru_cache(maxsize=1)
def fixed_evaluation():
    """Original simple test, used only to preserve the existing task selection."""
    return _read_pairs(EVAL_FILE)


@lru_cache(maxsize=1)
def source_examples():
    return _read_pairs(SCAN_DATA / 'raw/tasks.txt')


@lru_cache(maxsize=1)
def _training_domains():
    # Frozen selection reference, not the new runtime train/eval partition.
    excluded = {x for x, _ in fixed_evaluation()}
    return tuple((x, *_command_features(x)) for x in grammar_commands() if x not in excluded)


@lru_cache(maxsize=1024)
def _allowed_pool(mask):
    """Original feasibility pool; retain the selected task IDs/rule subsets."""
    return tuple(row for row in _training_domains() if not row[1] & ~mask)


@lru_cache(maxsize=1024)
def task_domain(mask):
    """Every original SCAN command legal under this task's partial rule set."""
    rows = ((x, *_command_features(x)) for x in grammar_commands())
    return tuple(row for row in rows if not row[1] & ~mask)


@lru_cache(maxsize=256)
def _split_pools(mask, replicate):
    """Fixed 80/20 partition, independent of requested counts and training seed."""
    domain = list(task_domain(mask))
    random.Random(f'{SEED}:scan:{SPLIT_PROTOCOL}:rep{replicate}:mask{mask}').shuffle(domain)
    boundary = len(domain)*4//5
    return tuple(domain[:boundary]), tuple(domain[boundary:])


@lru_cache(maxsize=1)
def _replicate_rule_orders():
    """Feasible nested subsets, rotating supervision over every rule, not one verb.

    Greedily balance use of rules in the ten smallest subsets. Feasibility is
    only a finite-domain capacity constraint, never a second difficulty score.
    Larger tiers extend the same rule order, so their allowed input sets nest.
    """
    masks = [mask for mask in range(1 << len(COMPOSITION_RULES))
             if mask.bit_count() == 4 and len(_allowed_pool(mask)) >= DEFAULT_TRAIN_SIZE]
    if len(masks) < 10:
        raise ValueError('Not enough distinct feasible full-rule SCAN conditions')
    orders, used = [], [0]*len(COMPOSITION_RULES)
    for replicate in range(1, 11):
        rng = random.Random(f'{SEED}:scan:rule_selection:{replicate}')
        rng.shuffle(masks)
        mask = min(masks, key=lambda m: sum(used[i] for i in range(len(used)) if m & (1 << i)))
        masks.remove(mask)
        selected = [i for i in range(len(used)) if mask & (1 << i)]
        remaining = [i for i in range(len(used)) if not mask & (1 << i)]
        for i in selected:
            used[i] += 1
        rng.shuffle(selected)
        rng.shuffle(remaining)
        orders.append(tuple(selected+remaining))
    return tuple(orders)


def rule_configuration(level, replicate=1):
    if not isinstance(level, int) or isinstance(level, bool) or not 1 <= level <= 5:
        raise ValueError('level must be an integer from 1 to 5')
    if not isinstance(replicate, int) or isinstance(replicate, bool) or not 1 <= replicate <= 10:
        raise ValueError('replicate must be an integer from 1 to 10')
    target = TIER_RULE_TARGETS[level-1]
    count = int(target) + int(target != int(target) and replicate % 2 == 1)
    indices = _replicate_rule_orders()[replicate-1][:count]
    return {'rule_count': count, 'rule_coverage': count/len(COMPOSITION_RULES),
            'tier_target_coverage': target/len(COMPOSITION_RULES),
            'rule_mask': sum(1 << i for i in indices),
            'allowed_rules': [name for i, name in enumerate(COMPOSITION_RULES) if i in indices],
            'out_of_scope_rules': [name for i, name in enumerate(COMPOSITION_RULES) if i not in indices]}


@lru_cache(maxsize=256)
def _ordered_split(mask, replicate, seed, split):
    pool = list(_split_pools(mask, replicate)[0 if split == 'train' else 1])
    random.Random(f'{seed}:scan:{TRAINING_PROTOCOL}:{split}:rep{replicate}:mask{mask}').shuffle(pool)
    prefix, unseen, unlex = [], mask, (1 << len(LEXICAL_ACTIONS))-1
    for _ in range(min(INITIAL_TRAIN_SIZE, len(pool))):
        best = max(range(len(pool)), key=lambda i:
                   (pool[i][1] & unseen).bit_count()+(pool[i][2] & unlex).bit_count()) if unseen or unlex else 0
        command, rmask, amask = pool.pop(best)
        prefix.append(command)
        unseen &= ~rmask
        unlex &= ~amask
    if unseen or unlex:
        raise ValueError(f'Could not cover task rules/actions in eight {split} witnesses')
    return tuple(prefix+[row[0] for row in pool])


def generate_io(count=None, *, level, replicate=1, seed=SEED, split='train'):
    """Generate train or eval IO in exactly the same partial command language.

    Both use GT labels and a fixed 80/20 partition, like official simple SCAN.
    seed controls order inside a split, never membership; changing counts/seeds
    cannot leak eval into training. None requests the entire selected split.
    Each first eight cover every in-scope rule/action; shorter prefixes report
    their actual coverage. Budgets beyond finite capacity fail rather than repeat.
    """
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 0):
        raise ValueError('count must be a nonnegative integer or None')
    if split not in {'train', 'eval'}:
        raise ValueError('split must be train or eval')
    mask = rule_configuration(level, replicate)['rule_mask']
    capacity = len(_split_pools(mask, replicate)[0 if split == 'train' else 1])
    if count is not None and count > capacity:
        raise ValueError(f'Request exceeds unique SCAN {split} capacity at L{level}: '
                         f'need {count}, available {capacity} with these rules')
    if count == 0:
        return []
    commands = _ordered_split(mask, replicate, seed, split)
    if count is not None:
        commands = commands[:count]
    return [{'input': command, 'output': reference_output(command)} for command in commands]


def build_representatives():
    """Ten paired nested rule subsets per tier; no model-based selection."""
    settings, tiers = [], []
    for level, target in enumerate(TIER_RULE_TARGETS, 1):
        ids = []
        for replicate in range(1, 11):
            config = rule_configuration(level, replicate)
            ident = f'rules_k{config["rule_count"]}_rep{replicate:02d}'
            ids.append(ident)
            initial = generate_io(INITIAL_TRAIN_SIZE, level=level, replicate=replicate)
            eval_preview = generate_io(INITIAL_TRAIN_SIZE, level=level, replicate=replicate, split='eval')
            train_pool, eval_pool = _split_pools(config['rule_mask'], replicate)
            settings.append({'id': ident, 'level': level, **config,
                             'replicate': replicate, 'initial_examples': initial,
                             'eval_examples_preview': eval_preview,
                             'unique_training_capacity': len(train_pool),
                             'eval_entries': len(eval_pool),
                             'oracle_domain_size': len(train_pool)+len(eval_pool)})
        tiers.append({'level': level, 'target_rule_coverage': target/len(COMPOSITION_RULES),
                      'mean_rule_coverage': sum(r['rule_coverage'] for r in settings if r['level'] == level)/10,
                      'ids': ids})
    return {'protocol': SELECTION_PROTOCOL, 'training_protocol': TRAINING_PROTOCOL,
            'split_protocol': SPLIT_PROTOCOL,
            'seed': SEED, 'source_population': len(official_setting_ids()),
            'active_population': len(settings), 'initial_training_entries': INITIAL_TRAIN_SIZE,
            'default_training_entries': DEFAULT_TRAIN_SIZE,
            'composition_rules': list(COMPOSITION_RULES), 'lexical_actions': list(LEXICAL_ACTIONS),
            'selection_basis': 'Select 50 fixed nested rule subsets, ten per tier. '
                               'Order tiers by increasing rule count: 4, 5/6, 7, 8/9, 10. '
                               'Rules define each task legal input language for train/eval/oracle alike. '
                               'Use fixed disjoint 80/20 splits with protocol seed 43.',
            'evaluation': {'protocol': SPLIT_PROTOCOL, 'split_seed': SEED,
                           'train_fraction': 0.8, 'eval_fraction': 0.2,
                           'scope': 'same_partial_rule_domain_as_train_and_oracle',
                           'shared_across_all_settings': False,
                           'reference_original_simple_counts': {'train': 16728, 'eval': 4182},
                           'reference_eval_file': str(EVAL_FILE.relative_to(DATA_ROOT.parent)),
                           'reference_eval_sha256': hashlib.sha256(EVAL_FILE.read_bytes()).hexdigest()},
            'tiers': tiers, 'settings': settings}


@lru_cache(maxsize=1)
def dataset():
    data = json.loads(ACTIVE.read_text())
    rows = data['settings']
    expected = {f'rules_k{rule_configuration(level, rep)["rule_count"]}_rep{rep:02d}': (level, rep)
                for level in range(1, 6) for rep in range(1, 11)}
    if (data['protocol'] != SELECTION_PROTOCOL or len(rows) != 50
            or {row['id'] for row in rows} != set(expected)
            or any((row['level'], row['replicate']) != expected[row['id']]
                   or any(row[key] != value for key, value in
                          rule_configuration(row['level'], row['replicate']).items()) for row in rows)):
        raise ValueError('Invalid SCAN representative inventory; regenerate tasks.benchmarks.scan')
    if data['evaluation']['reference_eval_sha256'] != hashlib.sha256(EVAL_FILE.read_bytes()).hexdigest():
        raise ValueError('Original SCAN selection reference differs from representative manifest')
    return data


@lru_cache(maxsize=1)
def _settings():
    return {row['id']: row for row in dataset()['settings']}


PROMPT = 'Infer a compositional interpreter for SCAN commands. Write Python function transform(x) taking a command string and returning its action sequence as a space-separated string. Use Python standard syntax only. Wrap the complete function in <ans> tags.\n{feedback}\nExamples (JSON input => JSON output):\n{examples}\n'
ICL_INSTRUCTION = "Translate each SCAN command into its compositional sequence of actions."

def _validate_function(source):
    """Accept a small Python subset; never import or expose process APIs to model code."""
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "transform":
        raise ValueError("Expected one function named transform")
    if len(tree.body[0].args.args) != 1 or tree.body[0].args.args[0].arg != "x":
        raise ValueError("Expected transform(x)")
    blocked = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
               ast.AsyncFunctionDef, ast.Lambda, ast.Try, ast.With, ast.Raise,
               ast.Delete, ast.Yield, ast.YieldFrom, ast.Await, ast.While)
    allowed_calls = {"len", "range", "sum", "min", "max", "sorted", "reversed", "list", "int",
                     "str", "abs", "enumerate", "zip", "all", "any", "set", "tuple"}
    local_functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    allowed_methods = {"append", "extend", "insert", "count", "index", "copy", "sort", "reverse",
                       "split", "join", "strip", "lower", "upper", "startswith", "endswith", "get"}
    for node in ast.walk(tree):
        if isinstance(node, blocked) or (isinstance(node, ast.Name) and node.id.startswith("__")):
            raise ValueError("Unsupported Python syntax")
        if isinstance(node, ast.Attribute) and (node.attr not in allowed_methods or node.attr.startswith("__")):
            raise ValueError("Unsupported method")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in allowed_calls | local_functions:
                raise ValueError("Unsupported function call")
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError("Unsupported call")
    import builtins
    safe = {name: getattr(builtins, name) for name in allowed_calls if hasattr(builtins, name)}
    scope = {"__builtins__": safe}
    exec(compile(tree, "<candidate>", "exec"), scope)
    return scope["transform"]

class ScanTask(BenchmarkTask):
    default_id = 'rules_k10_rep01'
    oracle_name = "exhaustive_enumeration"
    prompt_template = PROMPT
    icl_instruction = ICL_INSTRUCTION
    evaluate_all = True
    stage_time_budget = 30

    def progress(self, stage, count=None):
        if stage == 'validate':
            print('[SCAN] validating candidate on initial example', flush=True)
        elif stage == 'train':
            print(f'[SCAN] scoring training entries: {count}', flush=True)
        elif stage == 'eval':
            print(f'[SCAN] scoring evaluation entries: {count}', flush=True)

    def configure_historical_verifier(self):
        # Match the old backfill tool's restricted compiler and one-second limit.
        compile_candidate = lru_cache(maxsize=4)(_validate_function)
        def predict(candidate, x):
            with _time_limit():
                return compile_candidate(candidate)(x)
        self.predict = predict

    def configure_historical_full_domain(self):
        """Backfill older full-GT logs without silently changing their oracle scope."""
        self.all_examples = list(source_examples())
        self.task_settings['oracle_domain'] = 'all_public_commands_including_test'
        self.task_settings['oracle_domain_size'] = len(self.all_examples)

    def _load(self, benchmark_id, eval_size, train_size=None, **_):
        if benchmark_id in _settings():
            row = _settings()[benchmark_id]
            self.level, self.replicate = row['level'], row['replicate']
            self.rule_configuration = rule_configuration(self.level, self.replicate)
            count = train_size if train_size is not None and train_size > 0 else DEFAULT_TRAIN_SIZE
            self.train = self.generate_examples(count)
            self.eval = self.generate_evaluation(eval_size if eval_size is not None and eval_size > 0 else None)
            self.all_examples = [(x, reference_output(x)) for x, _, _ in task_domain(row['rule_mask'])]
            self.prompt_template = PROMPT.replace('for SCAN commands.',
                'for this SCAN task. Only this task\'s command language is evaluated; '
                'behavior on constructions outside it is not evaluated.')
            initial_size = min(INITIAL_TRAIN_SIZE, count)
            self.episode_defaults = {'start_size': initial_size, 'ce_start_size': initial_size}
            self.shuffle_training = False
            self.icl_ce_seed_examples = True
            self.log_suffix = f'__{TRAINING_PROTOCOL}_seed{self.seed}'
            self.task_settings = {
                'scan_setting': 'generated_GT_partial_rule_task',
                'training_protocol': TRAINING_PROTOCOL, 'selection_protocol': SELECTION_PROTOCOL,
                'split_protocol': SPLIT_PROTOCOL, 'split_seed': SEED,
                'training_source': 'runtime_GT_grammar_generator',
                'source_population': len(official_setting_ids()), 'active_population': 50,
                'composition_rule_universe': list(COMPOSITION_RULES),
                'lexical_action_universe': list(LEXICAL_ACTIONS),
                **self.rule_configuration,
                'replicate': self.replicate, 'generation_seed': self.seed,
                'n_train': count, 'n_test': len(self.eval),
                'initial_training_examples': initial_size,
                'initial_coverage': coverage_details(x for x, _ in self.train[:initial_size]),
                'training_coverage': coverage_details(x for x, _ in self.train),
                'unique_training_capacity': row['unique_training_capacity'],
                'legal_domain_size': len(self.all_examples),
                'coverage_guaranteed_from_examples': INITIAL_TRAIN_SIZE,
                'training_sha256': hashlib.sha256(json.dumps(self.train).encode()).hexdigest(),
                'evaluation': 'generated_partial_rule_heldout_exact_match',
                'eval_generation_seed': SEED,
                'eval_sha256': hashlib.sha256(json.dumps(self.eval).encode()).hexdigest(),
                'eval_available': row['eval_entries'], 'eval_inputs_excluded_from_training': True,
                'eval_coverage': coverage_details(x for x, _ in self.eval),
                'hypothesis': 'Python_transform_x', 'python_syntax': 'standard_Python',
                'oracle_domain': 'task_legal_commands_including_generated_eval',
                'oracle_domain_size': len(self.all_examples),
                'method': 'shared_CE_pipeline_not_original_seq2seq',
            }
            return
        self._load_official(benchmark_id)

    def generate_examples(self, count, seed=None):
        return [(row['input'], row['output']) for row in generate_io(
            count, level=self.level, replicate=self.replicate,
            seed=self.seed if seed is None else seed)]

    def generate_evaluation(self, count=None):
        capacity = len(_split_pools(self.rule_configuration['rule_mask'], self.replicate)[1])
        if count is not None:
            count = min(count, capacity)
        return [(row['input'], row['output']) for row in generate_io(
            count, level=self.level, replicate=self.replicate, seed=SEED, split='eval')]

    def difficulty_annotation(self):
        if hasattr(self, 'level'):
            return super().difficulty_annotation()
        # Explicit historical IDs still load, but never enter the active tiers.
        return {'id': self.benchmark_id, 'tier': None, 'axis': 'official_split',
                'archived': True, 'proxy': False}

    def annotate_difficulty(self):
        if hasattr(self, 'level'):
            self.task_settings['Difficulty']['features'].update(
                training_entries=len(self.train),
                initial_training_entries=self.episode_defaults['ce_start_size'],
                training_observed_rule_coverage=self.task_settings['training_coverage']['rule_coverage'],
                initial_observed_rule_coverage=self.task_settings['initial_coverage']['rule_coverage'],
                evaluation_entries=len(self.eval),
                evaluation_observed_rule_coverage=self.task_settings['eval_coverage']['rule_coverage'])

    def _load_official(self, benchmark_id):
        base = DATA_ROOT / 'scan/raw'
        if not re.fullmatch('[A-Za-z0-9_]+', benchmark_id) or not (base / f'tasks_train_{benchmark_id}.txt').is_file() or (not (base / f'tasks_test_{benchmark_id}.txt').is_file()):
            raise ValueError(f'Unknown SCAN split: {benchmark_id}')
        def load(name):
            return [tuple(line.strip().split(' OUT: ')) for line in (base / name).read_text().splitlines()]
        self.train = [(x.removeprefix('IN: '), y) for x, y in load(f'tasks_train_{benchmark_id}.txt')]
        self.eval = [(x.removeprefix('IN: '), y) for x, y in load(f'tasks_test_{benchmark_id}.txt')]
        self.all_examples = [(x.removeprefix('IN: '), y) for x, y in load('tasks.txt')]
        self.task_settings = {
            'scan_setting': 'official_split_program_induction',
            'split': benchmark_id,
            'n_train_available': len(self.train),
            'n_test': len(self.eval),
            'hypothesis': 'Python_transform_x',
            'python_syntax': 'standard_Python',
            'evaluation': 'full_split_exact_match',
            'oracle_domain': 'all_public_commands_including_test',
            'oracle_domain_size': len(self.all_examples),
            'method': 'shared_CE_pipeline_not_original_seq2seq',
        }

    def extract_candidate(self, response, default_extractor, multiple=False):
        return extract_candidates(response, extract_program, multiple)

    @staticmethod
    def equal_prediction(predicted, expected):
        return isinstance(predicted, str) and predicted.split() == expected.split()

    def reference_output(self, x):
        return dict(self.all_examples)[x]

    def predict(self, candidate, x):
        if getattr(self, '_scan_candidate', None) != candidate:
            self._scan_candidate, self._scan_cache = (candidate, {})
        if x not in self._scan_cache:
            try:
                with _time_limit(10):
                    output = execute_program(candidate, x)
                if not isinstance(output, str):
                    raise ValueError('transform(x) must return an action sequence string')
                self._scan_cache[x] = (True, output)
            except Exception as exc:
                self._scan_cache[x] = (False, str(exc))
        valid, output = self._scan_cache[x]
        if not valid:
            raise RuntimeError(output)
        return output

    def _counterexamples(self, candidate, limit, llm_call=None):
        started = time.monotonic()
        pairs, checked = [], 0
        print(f"[SCAN oracle] checking {len(self.all_examples)} commands", flush=True)
        for x, expected in self.all_examples:
            if time.monotonic() - started >= 30:
                break
            try:
                wrong = self.predict(candidate, x) != expected
            except Exception:
                wrong = True
            checked += 1
            if wrong and (x, expected) not in pairs:
                pairs.append((x, expected))
            if len(pairs) >= limit:
                break
        complete = checked == len(self.all_examples)
        verdict = False if pairs else True if complete else None
        self.last_oracle_details = {
            "backend": "exhaustive_enumeration",
            "policy": ('scan_partial_task_commands_v1' if self.task_settings['oracle_domain'] ==
                       'task_legal_commands_including_generated_eval' else 'scan_all_public_commands_v1'),
            "guarantee": "finite_domain_equivalence", "domain": self.task_settings['oracle_domain'],
            "domain_size": len(self.all_examples), "examples_checked": checked,
            "counterexamples_found": len(pairs), "search_complete": complete,
            "stop_reason": "counterexample_limit" if len(pairs) >= limit else "complete" if complete else "time_budget",
            "time_budget_seconds": 30, "elapsed_seconds": time.monotonic() - started,
        }
        print(f"[SCAN oracle] checked={checked}, CE={len(pairs)}, equivalent={verdict}", flush=True)
        return pairs, verdict


def restore_data(archive_path=None):
    manifest = json.loads((SCAN_DATA/'source_manifest.json').read_text())
    raw = Path(archive_path).read_bytes() if archive_path else urllib.request.urlopen(
        'https://codeload.github.com/brendenlake/SCAN/zip/'+manifest['revision'], timeout=120).read()
    archive = zipfile.ZipFile(io.BytesIO(raw))
    expected = {row['source_path']: row for row in manifest['files']}
    found = {}
    for info in archive.infolist():
        relative = '/'.join(info.filename.split('/')[1:])
        if relative in expected:
            data = archive.read(info)
            if hashlib.sha256(data).hexdigest() != expected[relative]['sha256']:
                raise ValueError('Official data hash mismatch: '+relative)
            found[relative] = data
    if set(found) != set(expected):
        raise ValueError('Incomplete SCAN archive')
    (SCAN_DATA/'raw').mkdir(exist_ok=True)
    for relative, data in found.items():
        dest = SCAN_DATA/'raw'/expected[relative]['local_file']
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError('Existing data differs: '+str(dest))
        dest.write_bytes(data)
    print(f'Restored {len(found)} official SCAN text files, 104 paired splits.')


# Only rule coverage controls difficulty. Official split files remain archived.
DIFFICULTY_SCHEME = {
    'levels': 5,
    'axis': 'partial_task_compositional_rule_count',
    'basis': 'Keep existing 50 IDs/replicates/rule subsets and order by increasing '
             'rule count: L1=4, L2=5/6, L3=7, L4=8/9, L5=10; mean fractions '
             '40%, 55%, 70%, 85%, 100%. These define each task legal input '
             'language for generated train, generated eval and exhaustive oracle. '
             'Same grammar/GT as original SCAN, with fixed disjoint 80/20 splits. '
             'Initial eight cover every in-scope operator and all lexical actions.',
    'limitations': 'Increasing level means increasing rule count and task scope; '
                   'rule count is a structural proxy, not calibrated LLM difficulty. '
                   'Out-of-scope behavior is not checked, including by oracle CE.',
}

def official_setting_ids():
    ids = []
    for path in sorted((SCAN_DATA / 'raw').glob('tasks_train_*.txt')):
        ident = path.stem.removeprefix('tasks_train_')
        if not path.with_name(f'tasks_test_{ident}.txt').is_file():
            raise ValueError(f'Missing SCAN test split {ident}')
        ids.append(ident)
    return ids


def difficulty_entries(read):
    read(ACTIVE)
    read(EVAL_FILE)
    read(SCAN_DATA / 'raw/tasks.txt')
    read(SCAN_DATA / 'source_manifest.json')
    read(GENERATED / 'manifest.json')
    return [(row['id'], row['level'], {
        'rule_coverage': row['rule_coverage'], 'rule_count': row['rule_count'],
        'tier_target_coverage': row['tier_target_coverage'],
        'allowed_rules': row['allowed_rules'], 'out_of_scope_rules': row['out_of_scope_rules'],
        'replicate': row['replicate'],
        'training_protocol': TRAINING_PROTOCOL, 'selection_protocol': SELECTION_PROTOCOL,
        'default_training_entries': DEFAULT_TRAIN_SIZE,
        'initial_training_entries': INITIAL_TRAIN_SIZE,
        'unique_training_capacity': row['unique_training_capacity'],
        'lexical_actions_covered': list(LEXICAL_ACTIONS),
        'eval_entries': row['eval_entries'], 'oracle_domain_size': row['oracle_domain_size'],
        'split_protocol': SPLIT_PROTOCOL,
        'archived_official_splits': len(official_setting_ids()),
        'shared_interpreter': True, 'shared_GT_domain': False, 'shared_eval': False,
    }) for row in dataset()['settings']]


def setting_ids():
    return [row['id'] for row in dataset()['settings']]


def prepare_data(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore', action='store_true', help='Restore pinned official files before building representatives')
    parser.add_argument('--archive', help='Restore from a local codeload zip instead of downloading')
    args = parser.parse_args(argv)
    if args.restore or args.archive:
        restore_data(args.archive)
        fixed_evaluation.cache_clear()
        source_examples.cache_clear()
        _training_domains.cache_clear()
        _allowed_pool.cache_clear()
        _replicate_rule_orders.cache_clear()
        task_domain.cache_clear()
        _split_pools.cache_clear()
        _ordered_split.cache_clear()
    expected = dict(source_examples())
    if generated_outputs() != expected:
        raise ValueError('Generated SCAN grammar/GT differs from the original 20,910 IO pairs')
    data = build_representatives()
    ACTIVE.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    with ACTIVE.with_suffix('.csv').open('w', newline='') as stream:
        fields = ('id', 'level', 'rule_count', 'rule_coverage', 'tier_target_coverage',
                  'replicate', 'allowed_rules', 'out_of_scope_rules', 'unique_training_capacity',
                  'eval_entries', 'oracle_domain_size')
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in data['settings']:
            writer.writerow({**row, 'allowed_rules': '|'.join(row['allowed_rules']),
                             'out_of_scope_rules': '|'.join(row['out_of_scope_rules'])})
    dataset.cache_clear()
    _settings.cache_clear()
    GENERATED.mkdir(parents=True,exist_ok=True)
    exports = []
    for row in data['settings']:
        level,replicate = row['level'],row['replicate']
        training = generate_io(DEFAULT_TRAIN_SIZE,level=level,replicate=replicate)
        evaluation = generate_io(None,level=level,replicate=replicate,split='eval')
        train_pool,eval_pool = _split_pools(row['rule_mask'],replicate)
        split_hashes = {name:hashlib.sha256(json.dumps([command for command,_,_ in pool]).encode()).hexdigest()
                        for name,pool in (('train',train_pool),('eval',eval_pool))}
        exported = {'id':row['id'],'level':level,'selection_protocol':SELECTION_PROTOCOL,
                    'training_protocol':TRAINING_PROTOCOL,'split_protocol':SPLIT_PROTOCOL,
                    'split_seed':SEED,'generation_seed':SEED,
                    'rule_configuration':rule_configuration(level,replicate),
                    'replicate':replicate,'train_capacity':len(train_pool),'eval_capacity':len(eval_pool),
                    'partition_sha256':split_hashes,'train':training,'eval':evaluation}
        path = GENERATED / (row['id']+'.json')
        path.write_text(json.dumps(exported,ensure_ascii=False,separators=(',',':'))+'\n')
        exports.append({'id':row['id'],'level':level,'rule_count':row['rule_count'],
                        'file':path.name,'train_entries':len(training),'eval_entries':len(evaluation),
                        'train_capacity':len(train_pool),'partition_sha256':split_hashes,
                        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    (GENERATED/'manifest.json').write_text(json.dumps({
        'selection_protocol':SELECTION_PROTOCOL,'training_protocol':TRAINING_PROTOCOL,
        'split_protocol':SPLIT_PROTOCOL,'split_seed':SEED,'generation_seed':SEED,
        'train_fraction':.8,'eval_fraction':.2,'default_train_entries':DEFAULT_TRAIN_SIZE,
        'settings':exports},ensure_ascii=False,indent=2)+'\n')
    eval_sizes = [row['eval_entries'] for row in data['settings']]
    print(f'Prepared and exported 50 SCAN tasks in ascending rule-count tiers (10 each), '
          f'{DEFAULT_TRAIN_SIZE} train / {min(eval_sizes)}..{max(eval_sizes)} eval IO per task.')


if __name__ == '__main__':
    prepare_data()
