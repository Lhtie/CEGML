"""ILP data generation, Horn execution, finite SMT oracle and task adapter.

All benchmark-owned ILP behavior is defined here. Vendored author sources and
serialized train/eval datasets remain under datasets/ilp.
"""
import argparse
import ast
import csv
from collections import defaultdict
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import importlib.util
from itertools import product, count
import json
from pathlib import Path
import random
import re
from time import monotonic

from ._base import BenchmarkTask, DATA_ROOT

DATA = DATA_ROOT / 'ilp'
GENERATED = DATA / 'generated'
SYNTHETIC_DATA = DATA / 'synthetic'
GENERATION_PROTOCOL = 'ilp_GT_train_original_eval_v1'
SYNTHETIC_GENERATION_PROTOCOL = 'ilp_synthetic_GT_train_fixed_eval_v1'
LEGACY_GENERATION_PROTOCOL = 'ilp_GT_random_contexts_v1'
DEFAULT_TRAIN_SIZE = 384
INITIAL_TRAIN_SIZE = 8
DEFAULT_SEED = 43
EVAL_SEED = 1043
ICL_INSTRUCTION = 'Infer the Boolean truth of target ground atoms given relational background knowledge.'

# Execution and grounding budgets.
_deadline = ContextVar("ilp_execution_deadline", default=None)


@contextmanager
def execution_deadline(deadline):
    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


class ResourceLimit(TimeoutError):
    pass


class Budget:
    def __init__(self, seconds=20, max_work=10_000_000, max_facts=300_000, max_bindings=200_000):
        self.deadline = min(monotonic()+seconds, _deadline.get() or float("inf"))
        self.max_work, self.max_facts, self.max_bindings = max_work, max_facts, max_bindings
        self.work = 0

    def check(self):
        if monotonic() >= self.deadline:
            raise ResourceLimit('ILP wall-time budget exhausted')

    def step(self):
        self.work += 1
        if self.work > self.max_work:
            raise ResourceLimit('ILP grounding/join work budget exhausted')
        if self.work % 256 == 0:
            self.check()

    def facts(self, number):
        self.check()
        if number > self.max_facts:
            raise ResourceLimit('ILP relation/ground-support budget exhausted')


# Task inventory and deterministic scaleup construction.
SPECS = {
    'adj_to_red': ('AdjToRed',1,'The node has a red neighbor.'),
    'two_children': ('TwoChildren',1,'The node has at least two distinct outgoing neighbors.'),
    'relatedness': ('Relatedness',2,'The people are connected by an undirected parent path.'),
    'member': ('Member',2,'The first value occurs in the list starting at the second node.'),
    'son': ('Son',2,'The first person is a son of the second, under the author generator.'),
    'even_odd': ('EvenOdd',1,'The author EvenOdd configuration; shares parity target with EvenSucc.'),
    'grandparent_nlm': ('Grandparent_NLM',2,'Grandparent with additional son/daughter backgrounds.'),
    'graph_coloring': ('GraphColoring', 1, 'The node has an outgoing neighbor with the same color.'),
    'length': ('Length', 2, 'The second constant is the length of the list starting at the first.'),
    'even_succ': ('EvenSucc', 1, 'Accept even-index constants.'),
    'predecessor': ('Predecessor', 2, 'The first constant immediately succeeds the second.'),
    'less_than': ('LessThan', 2, 'The first constant is smaller than the second.'),
    'fizz': ('Fizz', 1, 'Accept multiples of three, including zero.'),
    'buzz': ('Buzz', 1, 'Accept multiples of five, including zero.'),
    'connectedness': ('Connectedness', 2, 'A nonempty directed path connects the first node to the second.'),
    'cyclic': ('Cyclic', 1, 'The node lies on a directed cycle.'),
    'undirected_edge': ('UndirectedEdge', 2, 'An edge exists in either direction between the nodes.'),
    'grandparent': ('Grandparent', 2, 'The first person is a grandparent of the second.'),
    'has_father': ('HasFather', 1, 'The person has a father.'),
}
REFERENCES = {
    'adj_to_red': 'isred(X) :- color(X,Y), red(Y).\ntarget(X) :- edge(X,Y), isred(Y).',
    'two_children': 'other(X,Y) :- edge(X,Z), neq(Z,Y).\ntarget(X) :- edge(X,Y), other(X,Y).',
    'relatedness': 'target(X,Y) :- parent(X,Y).\ntarget(X,Y) :- parent(Y,X).\ntarget(X,Y) :- target(X,Z), target(Z,Y).',
    'member': 'target(X,Y) :- value(Y,X).\ntarget(X,Y) :- const(Y,Z), target(X,Z).',
    'son': 'male(X) :- father(X,Y).\nmale(X) :- brother(X,Y).\ntarget(X,Y) :- father(Y,X), male(X).',
    'even_odd': 'target(X) :- zero(X).\nodd(Y) :- target(X), succ(X,Y).\ntarget(Y) :- odd(X), succ(X,Y).',
    'grandparent_nlm': 'parent(X,Y) :- father(X,Y).\nparent(X,Y) :- mother(X,Y).\ntarget(X,Y) :- parent(X,Z), parent(Z,Y).',
    'graph_coloring': 'same(X,Y) :- color(X,Z), color(Y,Z).\ntarget(X) :- edge(X,Y), same(X,Y).',
    'length': 'target(X,X) :- zero(X).\naux(X,Y) :- target(X,Z), succ(Z,Y).\ntarget(X,Y) :- const(X,Z), aux(Z,Y).',
    'predecessor': 'target(X,Y) :- succ(Y,X).',
    'less_than': 'target(X,Y) :- succ(X,Y).\ntarget(X,Y) :- succ(X,Z), target(Z,Y).',
    'fizz': 'step2(X,Y) :- succ(X,Z), succ(Z,Y).\nstep3(X,Y) :- step2(X,Z), succ(Z,Y).\ntarget(X) :- zero(X).\ntarget(Y) :- target(X), step3(X,Y).',
    'buzz': 'step5(X,Y) :- pred1(X,Z), pred3(Z,Y).\ntarget(X) :- zero(X).\ntarget(Y) :- target(X), step5(X,Y).',
    'connectedness': 'target(X,Y) :- edge(X,Y).\ntarget(X,Y) :- edge(X,Z), target(Z,Y).',
    'cyclic': 'path(X,Y) :- edge(X,Y).\npath(X,Y) :- edge(X,Z), path(Z,Y).\ntarget(X) :- path(X,X).',
    'undirected_edge': 'target(X,Y) :- edge(X,Y).\ntarget(X,Y) :- edge(Y,X).',
    'grandparent': 'parent(X,Y) :- father(X,Y).\nparent(X,Y) :- mother(X,Y).\ntarget(X,Y) :- parent(X,Z), parent(Z,Y).',
    'has_father': 'target(X) :- father(Y,X).',
}

NATIVE_SPECS = dict(SPECS)
# Minimal-length addition chains for these strides; each pair defines its sum.
ADDITION_CHAINS = {
    5: ((1,1),(2,1),(3,2)), 6: ((1,1),(2,1),(3,3)),
    8: ((1,1),(2,2),(4,4)), 7: ((1,1),(2,1),(3,2),(5,2)),
    9: ((1,1),(2,2),(4,4),(8,1)),
    11: ((1,1),(2,1),(3,2),(5,5),(10,1)),
    13: ((1,1),(2,1),(3,2),(5,3),(8,5)),
}
SYNTHETIC_SPECS = {}
for _level, _strides in ((4,(5,6,8)), (5,(7,9,11,13))):
    for _stride in _strides:
        SYNTHETIC_SPECS[f'synthetic_l{_level}_multiples{_stride}'] = {
            'level':_level,'domain':'numeric','stride':_stride,
            'meaning':f'Accept zero and all nodes reachable in repeated blocks of {_stride} successor steps.'}
for _level, _domain, _words in (
    (4,'graph',('aabba','abacc')), (5,'graph',('aabbcca','abacbbc')),
    (4,'family',('ffmmf','mmffm')), (5,'family',('ffmmggf','mmffggm'))):
    _predicates = {'a':'arc_a','b':'arc_b','c':'arc_c'} if _domain=='graph' else {
        'f':'father','m':'mother','g':'guardian'}
    for _word in _words:
        _relations = [_predicates[c] for c in _word]
        SYNTHETIC_SPECS[f'synthetic_l{_level}_{_domain}_{_word}'] = {
            'level':_level,'domain':_domain,'relations':_relations,
            'meaning':'An exact-length path follows these relations in order: '+', '.join(_relations)+'.'}
for _level, _name, _colors, _value in (
    (4,'rb',('red','blue',None),False), (4,'br',('blue','red',None),False),
    (4,'rgb',('red','green','blue'),False),
    (5,'value_rgb',('red','green','blue'),True),
    (5,'value_grb',('green','red','blue'),True)):
    SYNTHETIC_SPECS[f'synthetic_l{_level}_list_{_name}'] = {
        'level':_level,'domain':'list','colors':list(_colors),'value_output':_value,
        'meaning':('The first value occurs at the third successor of the second node; '
                   if _value else 'The second node is the third successor of the first; ')+
                  'successor node colors in order are '+', '.join(c or 'any' for c in _colors)+'.'}


def _synthetic_reference(spec):
    """Canonical useful Horn rules, within the existing two-body/three-variable DSL."""
    clauses = []
    if spec['domain'] == 'numeric':
        name = lambda stride: 'succ' if stride == 1 else f'step{stride}'
        for left,right in ADDITION_CHAINS[spec['stride']]:
            clauses.append(f'{name(left+right)}(X,Y) :- {name(left)}(X,Z), {name(right)}(Z,Y).')
        clauses.extend(('target(X) :- zero(X).',
                        f'target(Y) :- target(X), {name(spec["stride"])}(X,Y).'))
        return '\n'.join(clauses)
    if spec['domain'] == 'list':
        relations = []
        for i,color in enumerate(spec['colors'],1):
            if color:
                clauses.append(f'hop{i}(X,Y) :- next(X,Y), {color}(Y).')
            relations.append(f'hop{i}' if color else 'next')
    else:
        relations = spec['relations']
    left = relations[0]
    for i,right in enumerate(relations[1:],2):
        head = 'target' if i == len(relations) and not spec.get('value_output') else f'path{i}'
        clauses.append(f'{head}(X,Y) :- {left}(X,Z), {right}(Z,Y).')
        left = head
    if spec.get('value_output'):
        clauses.append(f'target(X,Y) :- {left}(Y,Z), value(Z,X).')
    return '\n'.join(clauses)


for _ident, _spec in SYNTHETIC_SPECS.items():
    SPECS[_ident] = ('SyntheticExtension',1 if _spec['domain']=='numeric' else 2,_spec['meaning'])
    REFERENCES[_ident] = _synthetic_reference(_spec)


def _source_path(ident):
    return (SYNTHETIC_DATA if ident in SYNTHETIC_SPECS else DATA)/(ident+'.json')


def reference_program(ident):
    if ident not in SPECS:
        raise ValueError('Unknown ILP task: '+ident)
    return REFERENCES[ident] if ident in REFERENCES else REFERENCE_PROGRAM


def structural_difficulty(ident):
    program = reference_program(ident)
    rules = parse_program(program, target_arity=SPECS[ident][1])
    score = sum(len(body) for _, body in rules)
    if not 1 <= score <= 13:
        raise ValueError(f'{ident}: body-atom score outside defined tiers: {score}')
    return {'body_atoms': score, 'level': 1 if score <= 3 else 2 if score == 4 else 3 if score <= 7 else 4 if score <= 10 else 5,
            'clauses': len(rules), 'reference_sha256': hashlib.sha256(program.encode()).hexdigest(),
            'basis': 'shortest_known_correct_Horn_program_not_proven_global_minimum'}


def closure(edges, n):
    # Independent graph reachability ground truth, not the Horn interpreter.
    adjacency = {i: set() for i in range(n)}
    for a, b in edges:
        adjacency[a].add(b)
    result = set()
    for start in range(n):
        todo = list(adjacency[start]); seen = set()
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node); todo.extend(adjacency[node] - seen)
        result.update((start, end) for end in seen)
    return result


def make_split(ident, n, seed, limit=None):
    arity = SPECS[ident][1]
    rng = random.Random(seed)
    if ident in {'predecessor', 'less_than', 'fizz', 'buzz'}:
        bg = {'zero': [[0]], 'succ': [[i,i+1] for i in range(n-1)]}
        if ident == 'buzz':
            bg.update(pred1=[[i,i+2] for i in range(n-2)], pred3=[[i,i+3] for i in range(n-3)])
        def label(t):
            if ident == 'predecessor': return t[0] == t[1]+1
            if ident == 'less_than': return t[0] < t[1]
            return t[0] % (3 if ident == 'fizz' else 5) == 0
    elif ident == 'length':
        nodes = list(range(1,n)); rng.shuffle(nodes); nodes.append(0)
        bg = {'zero':[[0]], 'succ':[[i,i+1] for i in range(n-1)],
              'const':[[a,b] for a,b in zip(nodes,nodes[1:])]}
        lengths = {node:n-1-i for i,node in enumerate(nodes)}
        def label(t): return lengths[t[0]] == t[1]
    elif ident in {'connectedness', 'cyclic', 'undirected_edge', 'graph_coloring'}:
        # Disconnected small blocks retain both positive and negative labels,
        # including cyclic and acyclic nodes, without huge dense closures.
        edges = set()
        for base in range(0,n,8):
            nodes = list(range(base,min(base+8,n)))
            for a,b in product(nodes,repeat=2):
                if a != b and rng.random() < .16: edges.add((a,b))
            if len(nodes)>=5:
                edges.update([(nodes[0],nodes[1]),(nodes[1],nodes[2]),(nodes[2],nodes[0])])
                edges = {(a,b) for a,b in edges if a != nodes[-1] and b != nodes[-1]}
        bg = {'edge': [list(t) for t in sorted(edges)]}
        reach = closure(edges,n)
        colors = [rng.randrange(2) for _ in range(n)]
        if ident == 'graph_coloring':
            bg['color'] = [[i,c] for i,c in enumerate(colors)]
        def label(t):
            if ident == 'graph_coloring': return any(a==t[0] and colors[a]==colors[b] for a,b in edges)
            if ident == 'connectedness': return t in reach
            if ident == 'cyclic': return (t[0],t[0]) in reach
            return t in edges or t[::-1] in edges
    else:
        father, mother = set(), set()
        for base in range(0,n,8):
            # Three generations with missing parent links and isolated people.
            for a,b in [(0,2),(0,3),(2,5),(3,6)]:
                if base+b<n and rng.random()<.85: father.add((base+a,base+b))
            for a,b in [(1,2),(1,3),(4,5),(4,6)]:
                if base+b<n and rng.random()<.85: mother.add((base+a,base+b))
        bg = {'father': [list(t) for t in sorted(father)], 'mother': [list(t) for t in sorted(mother)]}
        if ident == 'has_father':
            # Additional paper background predicates; child -> parent.
            bg.update(son=[list(t[::-1]) for t in sorted(father|mother) if t[1]%2==0],
                      daughter=[list(t[::-1]) for t in sorted(father|mother) if t[1]%2==1])
        parent = father|mother
        grandparents = {(a,c) for a,b in parent for x,c in parent if b==x}
        def label(t):
            return t in grandparents if ident=='grandparent' else any(b==t[0] for a,b in father)
    atoms = list(product(range(n),repeat=arity))
    rng.shuffle(atoms)
    # Start with both labels and retain sparse relational positives in every
    # geometric prefix. All remaining atoms still appear in full evaluation.
    positive = [t for t in atoms if label(t)]
    negative = [t for t in atoms if not label(t)]
    ordered = []
    for i in range(max(len(positive),len(negative))):
        if i<len(positive): ordered.append(positive[i])
        if i<len(negative): ordered.append(negative[i])
    if limit: ordered = ordered[:limit]
    return {'num_constants':n, 'inference_steps':None, 'background':bg,
            'examples':[{'input':{'num_constants':n,'atom':'target('+','.join(map(str,t))+')'},
                         'output':bool(label(t))} for t in ordered]}


# Pinned author generators (optional NumPy/Torch dependencies).
AUTHOR_ROOT = DATA / 'source/HRI/utils'
AUTHOR_CONFIGS={
 'adj_to_red':('AdjToRedDataset',('red','edge','color'),1),
 'two_children':('TwoChildrenDataset',('neq','edge'),1),
 'relatedness':('RelatednessDataset',('parent',),2),
 'member':('MemberDataset',('const','value'),2),
 'son':('SonDataset',('father','brother','sister'),2),
 'even_odd':('EvenOddDataset',('zero','succ'),1),
 'grandparent_nlm':('GrandparentNLMDataset',('father','mother','son','daughter'),2),
}


@lru_cache(maxsize=1)
def generators():
 import numpy as np
 import torch
 modules={}
 for name in ('Graph','Family'):
  spec=importlib.util.spec_from_file_location('_ilp_author_'+name,AUTHOR_ROOT/(name+'.py'))
  mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  if name=='Family':
   # NumPy choice rejects the author's heterogeneous [None, (man,woman),...].
   # Uniformly choosing an index preserves the intended sampling operation.
   class SequenceRandom:
    def __getattr__(self,key):return getattr(np.random,key)
    def choice(self,values,*args,**kwargs):
     if isinstance(values,list) and any(v is None or isinstance(v,tuple) for v in values):
      return values[int(np.random.randint(len(values)))]
     return np.random.choice(values,*args,**kwargs)
   mod.random=SequenceRandom()
  modules[name]=mod
 ns={'np':np,'torch':torch,'random':np.random,'rnd':random,'Variable':lambda value:value,
     'product':__import__('itertools').product,
     'get_random_graph_generator':modules['Graph'].get_random_graph_generator,
     'Family':modules['Family'].Family,'randomly_generate_family':modules['Family'].randomly_generate_family}
 tree=ast.parse((AUTHOR_ROOT/'Dataset.py').read_text())
 classes={v[0] for v in AUTHOR_CONFIGS.values()}
 body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in classes or isinstance(n,ast.FunctionDef) and n.name=='gen_graph']
 exec(compile(ast.Module(body=body,type_ignores=[]),str(AUTHOR_ROOT/'Dataset.py'),'exec'),ns)
 return ns


def author_split(ident,n,seed,limit=None):
 import numpy as np
 import torch
 cls,predicates,arity=AUTHOR_CONFIGS[ident]
 old_np=np.random.get_state();old_py=random.getstate()
 try:
  np.random.seed(seed);random.seed(seed)
  valuations,target=generators()[cls]().getData(n)
 finally:
  np.random.set_state(old_np);random.setstate(old_py)
 background={}
 unary={'zero','red'}
 for pred,val in zip(predicates,valuations):
  facts=torch.nonzero(val.reshape(-1)).tolist() if pred in unary else torch.nonzero(val).tolist()
  background[pred]=facts
 from itertools import product
 atoms=list(product(range(n),repeat=arity));rng=random.Random(seed);rng.shuffle(atoms)
 def label(args):return bool(target.reshape(-1)[args[0]]) if arity==1 else bool(target[args])
 pos=[t for t in atoms if label(t)];neg=[t for t in atoms if not label(t)]
 ordered=[]
 for i in range(max(len(pos),len(neg))):
  if i<len(pos):ordered.append(pos[i])
  if i<len(neg):ordered.append(neg[i])
 if limit:ordered=ordered[:limit]
 return {'num_constants':n,'inference_steps':None,'background':background,
         'examples':[{'input':{'num_constants':n,'atom':'target('+','.join(map(str,t))+')'},'output':label(t)} for t in ordered]}


# Horn parsing and least-fixed-point execution.

PROMPT = '''Induce a positive function-free Horn program defining the target predicate from background knowledge and labeled ground atoms. The target's intended meaning is hidden; infer it from the examples.
{background}
Return clauses using lowercase predicate names and uppercase variables, e.g. head(X,Y) :- body1(X,Z), body2(Z,Y).
Each clause has one head and one or two body atoms, at most three distinct variables, and ends with a period. The target arity is declared with the background below; invented predicates may be unary or binary. Recursive and mutually recursive definitions are allowed. Background predicates are immutable. true and false are nullary Boolean atoms. Use the given relational predicates declared in the background. Do not use Python, arithmetic, numeric constants in rules, function terms, negation, disjunction inside clauses, cuts or external calls. Multiple clauses express alternative derivations. Practical parser budgets are 32 clauses and 12 invented predicates; these are our resource limits, not the HRI hierarchy constraint.
Inference is synchronous Boolean forward chaining from empty invented/target relations until the finite least fixed point. There is no fixed six/eight-round cutoff in this scaleup setting. Each IO input specifies N and a ground target atom. Output only the Horn program inside the requested ans block, with a concise reasoning summary.
{feedback}
Labeled ground atoms (JSON input => Boolean target truth):
{examples}
'''


def strip_fences(source):
    source = (source or '').strip()
    blocks = re.findall(r'```(?:prolog|datalog|horn|text)?\s*\n(.*?)```', source, re.S)
    return blocks[-1].strip() if blocks else source


def extract_candidate(response, default_extractor, multiple=False):
    if multiple:
        return [strip_fences(s) for s in default_extractor(response)]
    result = default_extractor(response)
    return strip_fences(result) if result is not None else None


def _atom(text):
    text = text.strip()
    if text in ('true', 'false'):
        return text, ()
    match = re.fullmatch(r'([a-z][a-z0-9_]*)\(\s*([A-Z][A-Za-z0-9_]*(?:\s*,\s*[A-Z][A-Za-z0-9_]*)?)\s*\)', text)
    if not match:
        raise ValueError('Expected a unary/binary atom with variables; arithmetic and numeric rule constants are not allowed')
    return match[1], tuple(v.strip() for v in match[2].split(','))


@lru_cache(maxsize=128)
def parse_program(source, schema=(), target_arity=1):
    source = strip_fences(source)
    source = re.sub(r'%[^\n]*|#[^\n]*', '', source).strip()
    if not source.endswith('.'):
        raise ValueError('Every Horn clause must end with a period')
    clauses = source.split('.')[:-1]
    if not 1 <= len(clauses) <= 32:
        raise ValueError('Expected 1..32 Horn clauses')
    arities = dict(schema) if schema else {'zero':1, 'succ':2}
    background = set(arities) | {'true','false'}
    arities.update({'true':0, 'false':0, 'target':target_arity})
    rules = []
    for clause in clauses:
        if clause.count(':-') != 1:
            raise ValueError('Expected head :- body. Ground facts and empty bodies are not used in this rule language')
        head, body = clause.split(':-')
        head = _atom(head)
        if head[0] in background:
            raise ValueError('Cannot redefine a background predicate')
        # Split at commas outside argument lists, rejecting leftovers explicitly.
        atoms = re.split(r',\s*(?![^()]*\))', body.strip())
        body = tuple(_atom(atom) for atom in atoms)
        if not 1 <= len(body) <= 2:
            raise ValueError('Expected one or two body atoms')
        variables = {v for _,args in (head,)+body for v in args}
        if len(variables) > 3:
            raise ValueError('A clause may use at most three variables')
        for pred,args in (head,)+body:
            if pred in arities and arities[pred] != len(args):
                raise ValueError(f'Inconsistent arity for {pred}')
            arities[pred] = len(args)
        rules.append((head, body))
    invented = set(arities)-background-{'target'}
    if len(invented) > 12:
        raise ValueError('At most 12 invented predicates')
    if not any(head[0] == 'target' for head,_ in rules):
        raise ValueError('Define the target predicate (use a false body for an empty relation)')
    return tuple(rules)


def _join(bindings, atom, relations, budget=None):
    pred, variables = atom
    results = []
    # Index the relation on already bound arguments: a successor join should
    # not scan the whole relation for every binding at every recursive round.
    rows = relations.get(pred, ())
    indexes = {}
    for binding in bindings:
        positions = tuple(i for i, v in enumerate(variables) if v in binding)
        if len(positions)==len(variables):
            row=tuple(binding[v] for v in variables)
            if budget is not None: budget.step()
            if row in rows: results.append(dict(binding))
            continue
        if positions not in indexes:
            index = {}
            for row in sorted(rows):
                if budget is not None: budget.step()
                index.setdefault(tuple(row[i] for i in positions), []).append(row)
            indexes[positions] = index
        key = tuple(binding[variables[i]] for i in positions)
        for row in indexes[positions].get(key, ()):
            if budget is not None: budget.step()
            updated = dict(binding)
            for variable,value in zip(variables,row):
                if variable in updated and updated[variable] != value:
                    break
                updated[variable] = value
            else:
                results.append(updated)
                if budget is not None and len(results)>budget.max_bindings:
                    raise ResourceLimit("ILP intermediate binding budget exhausted")
    return results


def background_schema(background, declared=()):
    # Schema must survive an empty relation. Known task predicates have fixed
    # signatures; arbitrary callers can supply an explicit declaration.
    known = {'zero':1,'succ':2,'pred1':2,'pred3':2,'edge':2,'color':2,
             'father':2,'mother':2,'son':2,'daughter':2,'const':2,'red':1,'neq':2,'parent':2,'value':2,'brother':2,'sister':2,
             'guardian':2,'arc_a':2,'arc_b':2,'arc_c':2,'next':2,'green':1,'blue':1}
    known.update(dict(declared))
    schema = []
    for pred,rows in background:
        arity = known.get(pred, len(rows[0]) if rows else None)
        if arity is None:
            raise ValueError(f'Empty background {pred} needs an explicit arity')
        if any(len(row)!=arity for row in rows):
            raise ValueError(f'Invalid background arity for {pred}')
        schema.append((pred,arity))
    return tuple(schema)


def _acyclic_rules(rules,edb):
    # Explicit dependency graph; no rule evaluation occurs here.
    graph={p:set() for (p,_),_ in rules}
    for (p,_),body in rules:graph[p].update(q for q,_ in body if q not in edb)
    visiting=set();done=set()
    def visit(p):
        if p in visiting:return False
        if p in done:return True
        visiting.add(p)
        if not all(visit(q) for q in graph.get(p,())):return False
        visiting.remove(p);done.add(p);return True
    return all(visit(p) for p in list(graph))


def _infer_acyclic(rules,n,background,arity,budget):
    # Independent backward interpreter for nonrecursive rules. In particular,
    # existential neq joins need not materialize every auxiliary pair.
    from functools import lru_cache
    edb={p:set(rows) for p,rows in background};edb.update(true={()},false=set())
    by_head={p:[] for (p,_),_ in rules}
    for head,body in rules:by_head[head[0]].append((head,body))
    @lru_cache(maxsize=100000)
    def holds(pred,args):
        budget.step()
        if pred in edb:return args in edb[pred]
        for (_,head),body in by_head.get(pred,()):
            initial={}
            for var,value in zip(head,args):
                if var in initial and initial[var]!=value:break
                initial[var]=value
            else:
                bindings=[initial]
                for atom in body:
                    if atom[0] in edb:bindings=_join(bindings,atom,edb,budget)
                variables={v for _,av in body for v in av}
                for binding in bindings:
                    free=sorted(variables-binding.keys())
                    for values in product(range(n),repeat=len(free)):
                        budget.step();env={**binding,**dict(zip(free,values))}
                        if all(holds(p,tuple(env[v] for v in av)) for p,av in body):return True
        return False
    return frozenset(args[0] if arity==1 else args for args in product(range(n),repeat=arity) if holds('target',args))


@lru_cache(maxsize=128)
def infer(source, num_constants, steps=None, background=None, target_arity=1, schema=()):
    if not 1 <= num_constants <= 512 or (steps is not None and not 1 <= steps <= 1024):
        raise ValueError('Unsupported finite ILP domain/inference budget')
    if background is None:
        background = (('zero', ((0,),)), ('succ', tuple((i,i+1) for i in range(num_constants-1))))
    schema = background_schema(background, schema)
    budget = Budget()
    rules = parse_program(source, schema, target_arity)
    if steps is None and _acyclic_rules(rules,{p for p,_ in background}|{'true','false'}):
        return _infer_acyclic(rules,num_constants,background,target_arity,budget)
    domain = range(num_constants)
    relations = {pred:set(rows) for pred,rows in background}
    relations.update({'true':{()}, 'false':set()})
    for _ in (count() if steps is None else range(steps)):
        budget.check()
        additions = {}
        for (pred,variables),body in rules:
            bindings = [{}]
            for atom in body:
                bindings = _join(bindings, atom, relations, budget)
            head_rows = additions.setdefault(pred,set())
            for binding in bindings:
                free = sorted(set(variables)-binding.keys())
                for values in product(domain,repeat=len(free)):
                    budget.step()
                    grounded = {**binding, **dict(zip(free,values))}
                    head_rows.add(tuple(grounded[v] for v in variables))
        changed = False
        for pred,rows in additions.items():
            previous = relations.setdefault(pred,set())
            if not rows <= previous:
                previous.update(rows); changed = True
        budget.facts(sum(map(len,relations.values())))
        if not changed:
            break
    return frozenset(row[0] if target_arity==1 else row for row in relations.get('target',set()))


def _compose(left, right):
    index = defaultdict(set)
    for a, b in right:
        index[a].add(b)
    return {(a, c) for a, b in left for c in index[b]}


def _synthetic_truth(spec, n, bg):
    """Independent bounded traversal of supplied relations, without Horn execution."""
    if spec['domain'] == 'numeric':
        following = defaultdict(set)
        for a,b in bg['succ']:
            following[a].add(b)
        seen = {x for x, in bg['zero']}
        todo = list(seen)
        while todo:
            frontier = {todo.pop()}
            for _ in range(spec['stride']):
                frontier = {b for a in frontier for b in following[a]}
            fresh = frontier-seen
            seen.update(fresh);todo.extend(fresh)
        return {(x,) for x in seen}
    if spec['domain'] == 'list':
        relations = ['next']*3
        colors = spec['colors']
    else:
        relations = spec['relations']
        colors = [None]*len(relations)
    adjacency = {}
    for name in set(relations):
        index = defaultdict(set)
        for a,b in bg[name]:
            index[a].add(b)
        adjacency[name] = index
    values = defaultdict(set)
    if spec.get('value_output'):
        for node,value in bg['value']:
            values[node].add(value)
    positive = set()
    for start in range(n):
        frontier = {start}
        for name,color in zip(relations,colors):
            frontier = {b for a in frontier for b in adjacency[name][a]
                        if color is None or (b,) in bg[color]}
        if spec.get('value_output'):
            positive.update((value,start) for node in frontier for value in values[node])
        else:
            positive.update((start,end) for end in frontier)
    return positive


def ground_truth(ident, context):
    """Independent GT algorithms, not execution of the learner/Horn interpreter.

    Return positive argument tuples; missing ground atoms are false. Operate on
    supplied background relations so labels cannot silently refer to another graph.
    """
    if ident not in SPECS:
        raise ValueError('Unknown ILP task: '+ident)
    n = context['num_constants']
    bg = {p: {tuple(row) for row in rows} for p, rows in context['background'].items()}
    if ident in SYNTHETIC_SPECS:
        return _synthetic_truth(SYNTHETIC_SPECS[ident],n,bg)
    unary = lambda values: {(x,) for x in values}
    if ident == 'predecessor':
        return {(b, a) for a, b in bg['succ']}
    if ident == 'less_than':
        return closure(bg['succ'], n)
    if ident in {'even_succ', 'even_odd', 'fizz', 'buzz'}:
        if ident == 'buzz':
            step = _compose(bg['pred1'], bg['pred3'])
        else:
            step = bg['succ']
            for _ in range((3 if ident == 'fizz' else 2)-1):
                step = _compose(step, bg['succ'])
        adjacency = defaultdict(set)
        for a, b in step:
            adjacency[a].add(b)
        seen = {x for x, in bg['zero']}
        todo = list(seen)
        while todo:
            for node in adjacency[todo.pop()] - seen:
                seen.add(node)
                todo.append(node)
        return unary(seen)
    if ident == 'member':
        successor, values = defaultdict(set), defaultdict(set)
        for a, b in bg['const']:
            successor[a].add(b)
        for node, value in bg['value']:
            values[node].add(value)
        positive = set()
        for start in range(n):
            seen, todo = set(), [start]
            while todo:
                node = todo.pop()
                if node in seen:
                    continue
                seen.add(node)
                positive.update((value, start) for value in values[node])
                todo.extend(successor[node]-seen)
        return positive
    if ident == 'length':
        previous, successor = defaultdict(set), defaultdict(set)
        for head, tail in bg['const']:
            previous[tail].add(head)
        for a, b in bg['succ']:
            successor[a].add(b)
        positive = {(x, x) for x, in bg['zero']}
        todo = list(positive)
        while todo:
            tail, length = todo.pop()
            for head, next_length in product(previous[tail], successor[length]):
                if (head, next_length) not in positive:
                    positive.add((head, next_length))
                    todo.append((head, next_length))
        return positive
    if ident in {'grandparent', 'grandparent_nlm'}:
        parent = bg['father'] | bg['mother']
        return _compose(parent, parent)
    if ident == 'has_father':
        return unary(b for _, b in bg['father'])
    if ident == 'son':
        male = {a for a, _ in bg['father'] | bg['brother']}
        return {(child, father) for father, child in bg['father'] if child in male}
    if ident == 'relatedness':
        parent = bg['parent']
        return closure(parent | {(b, a) for a, b in parent}, n)
    if ident == 'undirected_edge':
        return bg['edge'] | {(b, a) for a, b in bg['edge']}
    if ident == 'connectedness':
        return closure(bg['edge'], n)
    if ident == 'cyclic':
        return unary(a for a, b in closure(bg['edge'], n) if a == b)
    if ident == 'two_children':
        neighbors = defaultdict(set)
        for a, b in bg['edge']:
            neighbors[a].add(b)
        return unary(a for a, nodes in neighbors.items()
                     if any((b, c) in bg['neq'] for b, c in product(nodes, repeat=2)))
    colors = defaultdict(set)
    for node, color in bg['color']:
        colors[node].add(color)
    if ident == 'graph_coloring':
        return unary(a for a, b in bg['edge'] if colors[a] & colors[b])
    if ident == 'adj_to_red':
        red = {value for value, in bg['red']}
        return unary(a for a, b in bg['edge'] if colors[b] & red)
    raise ValueError('Missing ILP GT: '+ident)


def _family_background(n, rng, ident):
    """Python adaptation of the vendored chronological family sampler."""
    ids = list(range(n))
    rng.shuffle(ids)
    singles = [[], []]
    couples = [None]
    fathers, mothers = {}, {}
    father, mother, sons, daughters = set(), set(), set(), set()

    def same_parent(x, y):
        return x in fathers and y in fathers and fathers[x] == fathers[y]

    def can_marry(man, woman):
        if man not in fathers or woman not in fathers:
            return True
        if fathers[man] == fathers[woman]:
            return False
        return not any(same_parent(man, y) or same_parent(woman, x) or same_parent(x, y)
                       for x in (fathers[man], mothers[man])
                       for y in (fathers[woman], mothers[woman]))

    while ids:
        child = ids.pop()
        gender = rng.randrange(2)
        parents = rng.choice(couples)
        singles[gender].append(child)
        if parents is not None:
            f, m = parents
            fathers[child], mothers[child] = f, m
            father.add((f, child))
            mother.add((m, child))
            (sons if gender == 0 else daughters).update(((child, f), (child, m)))
        if rng.random() < (0.9 if ident == 'relatedness' else 0.8) and all(singles):
            man, woman = rng.choice(singles[0]), rng.choice(singles[1])
            if can_marry(man, woman):
                couples.append((man, woman))
                singles[0].remove(man)
                singles[1].remove(woman)
    if ident == 'relatedness':
        relations = {'parent': father | mother}
    elif ident == 'grandparent_nlm':
        relations = {'father': father, 'mother': mother, 'son': sons, 'daughter': daughters}
    else:
        brothers = {(a,b) for a,b in _compose(sons,father) if a != b}
        sisters = {(a,b) for a,b in _compose(daughters,father) if a != b}
        relations = {'father': father, 'brother': brothers, 'sister': sisters}
    return {p: [list(row) for row in sorted(rows)] for p, rows in relations.items()}


def _synthetic_background(spec, n, rng):
    if spec['domain'] == 'numeric':
        return {'zero':[[0]],'succ':[[i,i+1] for i in range(n-1)]}
    nodes = list(range(n));rng.shuffle(nodes)
    if spec['domain'] == 'list':
        colors = [rng.choice(('red','green','blue')) for _ in range(n)]
        start = rng.randrange(n-3)
        for i,color in enumerate(spec['colors'],1):
            if color:
                colors[nodes[start+i]] = color
        return {'next':[[a,b] for a,b in zip(nodes,nodes[1:])],
                'value':[[i,rng.randrange(n)] for i in range(n)],
                **{color:[[i] for i in range(n) if colors[i]==color] for color in ('red','green','blue')}}
    word = spec['relations']
    names = ('arc_a','arc_b','arc_c') if spec['domain']=='graph' else ('father','mother','guardian')
    edges = {name:set() for name in names}
    if spec['domain'] == 'graph':
        # Sparse labeled edges; leave an isolated node when the planted path fits.
        active = nodes[:-1] if n > len(word)+1 else nodes
        for name in names:
            edges[name] = {(a,b) for a,b in product(active,repeat=2)
                           if a!=b and rng.random() < 1.3/n}
    else:
        # Chronological family DAG; at most one father/mother/guardian per child.
        gender = {node:rng.randrange(2) for node in nodes}
        for node,name in zip(nodes,word):
            if name in {'father','mother'}:
                gender[node] = 0 if name=='father' else 1
        for i,child in enumerate(nodes):
            for name in names:
                candidates = [parent for parent in nodes[:i]
                              if name=='guardian' or gender[parent]==(0 if name=='father' else 1)]
                if candidates and rng.random() < .65:
                    edges[name].add((rng.choice(candidates),child))
    for i,name in enumerate(word):
        if spec['domain'] == 'family':
            edges[name] = {(a,b) for a,b in edges[name] if b!=nodes[i+1]}
        edges[name].add((nodes[i],nodes[i+1]))
    return {name:[list(row) for row in sorted(rows)] for name,rows in edges.items()}


def _random_background(ident, n, rng):
    if ident in SYNTHETIC_SPECS:
        return _synthetic_background(SYNTHETIC_SPECS[ident],n,rng)
    if ident in {'even_succ', 'even_odd', 'predecessor', 'less_than', 'fizz', 'buzz'}:
        bg = {'zero': [[0]], 'succ': [[i,i+1] for i in range(n-1)]}
        if ident == 'buzz':
            bg.update(pred1=[[i,i+2] for i in range(n-2)], pred3=[[i,i+3] for i in range(n-3)])
        return bg
    if ident in {'son', 'relatedness', 'grandparent_nlm'}:
        return _family_background(n, rng, ident)
    if ident == 'member':
        nodes = list(range(1,n))
        rng.shuffle(nodes)
        nodes.append(0)
        return {'const': [[a,b] for a,b in zip(nodes,nodes[1:])],
                'value': [[i,rng.randrange(n)] for i in range(n)]}
    if ident == 'adj_to_red':
        # Same spatial-nearest-neighbor construction as the author DNC generator.
        p = rng.random()*0.3
        positions = [(rng.random(),rng.random()) for _ in range(n)]
        upper = min(n-1,max(1,int(n*p)))
        edges = set()
        for a in range(n):
            nearest = sorted((b for b in range(n) if a != b), key=lambda b:
                             sum((positions[a][j]-positions[b][j])**2 for j in (0,1)))
            for b in nearest[:rng.randint(1,upper)]:
                edges.update(((a,b),(b,a)))
        return {'red': [[rng.randrange(2)]], 'edge': [list(t) for t in sorted(edges)],
                'color': [[i,rng.randrange(2)] for i in range(n)]}
    if ident == 'two_children':
        # Defer the dense neq relation until the sampled graph has both labels.
        for _ in range(256):
            p = rng.random()*0.3
            edges = {(a,b) for a,b in product(range(n),repeat=2) if a != b and rng.random() < p}
            degrees = defaultdict(int)
            for a,b in edges:
                degrees[a] += 1
            if 0 < sum(degrees[a] >= 2 for a in range(n)) < n:
                return {'edge': [list(t) for t in sorted(edges)],
                        'neq': [[a,b] for a,b in product(range(n),repeat=2) if a != b]}
        raise ValueError('Could not sample a two_children graph with both labels')
    # Preserve the existing sparse graph/family and randomized-list adaptations.
    return make_split(ident,n,rng.getrandbits(64))['background']


def generate_io(ident, count=None, *, context, seed=DEFAULT_SEED):
    """Sample unique GT-labeled queries on an explicitly supplied background.

    Shuffle each label class, then interleave until the minority is exhausted.
    Do not duplicate sparse positives to pretend every task is label-balanced.
    """
    if ident not in SPECS:
        raise ValueError('Unknown ILP task: '+ident)
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError('count must be a nonnegative integer or None')
    n = context['num_constants']
    capacity = n**SPECS[ident][1]
    if count is not None and count > capacity:
        raise ValueError(f'{ident}: requested {count} unique queries, capacity is {capacity}')
    truth = ground_truth(ident,context)
    atoms = list(product(range(n),repeat=SPECS[ident][1]))
    rng = random.Random(f'{seed}:ilp:queries:{ident}:{n}')
    rng.shuffle(atoms)
    pos = [args for args in atoms if args in truth]
    neg = [args for args in atoms if args not in truth]
    ordered = []
    for i in range(max(len(pos),len(neg))):
        if i < len(pos): ordered.append(pos[i])
        if i < len(neg): ordered.append(neg[i])
    if count is not None:
        ordered = ordered[:count]
    return [{'input': {'num_constants':n,'atom':'target('+','.join(map(str,args))+')'},
             'output': args in truth} for args in ordered]


def generate_context(ident, num_constants, *, seed=DEFAULT_SEED, count=None):
    """Fresh background and GT IO for native and synthetic task definitions."""
    if ident not in SPECS:
        raise ValueError('Unknown ILP task: '+ident)
    if type(num_constants) is not int or not 8 <= num_constants <= 512:
        raise ValueError('ILP context size must be an integer from 8 to 512')
    rng = random.Random(f'{seed}:ilp:background:{ident}:{num_constants}')
    for attempt in range(256):
        context = {'num_constants':num_constants,'inference_steps':None,
                   'background':_random_background(ident,num_constants,rng)}
        truth = ground_truth(ident,context)
        if 0 < len(truth) < num_constants**SPECS[ident][1]:
            context['examples'] = generate_io(ident,count,context=context,seed=seed)
            context['generation_attempts'] = attempt+1
            return context
    raise ValueError(f'{ident}: could not generate a context with both labels')


@lru_cache(maxsize=64)
def _original_evaluation(ident):
    """Published native eval or the persisted independently generated synthetic eval."""
    return json.loads(_source_path(ident).read_text())['scaleup']['eval']


def generate_dataset(ident, *, seed=DEFAULT_SEED, train_size=DEFAULT_TRAIN_SIZE,
                     eval_size=None, _legacy_eval_seed=None):
    """GT-generated train with the original dataset's eval background/IO/order.

    The private legacy option only reconstructs logs from the previous protocol.
    New dataset generation never resamples, relabels or shuffles original eval.
    """
    if ident not in SPECS:
        raise ValueError('Unknown ILP task: '+ident)
    synthetic = ident in SYNTHETIC_SPECS
    if synthetic and _legacy_eval_seed is not None:
        raise ValueError('New synthetic ILP tasks have no legacy generated-eval protocol')
    train_n, eval_n = (384,512) if SPECS[ident][1] == 1 else (20,24)
    if train_size is not None and type(train_size) is not int:
        raise ValueError('train_size must be an integer or None')
    count = DEFAULT_TRAIN_SIZE if train_size is None or train_size <= 0 else train_size
    if eval_size is not None and type(eval_size) is not int:
        raise ValueError('eval_size must be an integer or None')
    evaluation = (generate_context(ident,eval_n,seed=_legacy_eval_seed)
                  if _legacy_eval_seed is not None else deepcopy(_original_evaluation(ident)))
    if eval_size is not None and eval_size > 0:
        evaluation['examples'] = evaluation['examples'][:eval_size]
    return {'id':ident,'generation_protocol':(LEGACY_GENERATION_PROTOCOL if _legacy_eval_seed is not None else
                                            SYNTHETIC_GENERATION_PROTOCOL if synthetic else GENERATION_PROTOCOL),
            'generation_seed':seed,'eval_generation_seed':EVAL_SEED if synthetic else _legacy_eval_seed,
            'evaluation_source':('legacy_GT_generated_eval' if _legacy_eval_seed is not None else
                                 'synthetic_fixed_GT_eval' if synthetic else 'original_dataset_scaleup_eval'),
            'difficulty':structural_difficulty(ident),
            'reference_program':reference_program(ident),
            'train':generate_context(ident,train_n,seed=seed,count=count),
            'eval':evaluation}


class ILPProblem:
    def __init__(self, ident, *, seed=DEFAULT_SEED, train_size=DEFAULT_TRAIN_SIZE,
                 eval_size=None, eval_seed=EVAL_SEED, archived=False, legacy_generated=False):
        if ident not in SPECS:
            raise ValueError('Unknown ILP setting: '+ident)
        if archived and ident in SYNTHETIC_SPECS:
            raise ValueError('Synthetic ILP tasks require their logged generated-context protocol')
        self.ident = ident
        self.arity = SPECS[ident][1]
        self.data = json.loads(_source_path(ident).read_text())
        runtime = self.data['scaleup'] if archived else generate_dataset(
            ident,seed=seed,train_size=train_size,eval_size=eval_size,
            _legacy_eval_seed=eval_seed if legacy_generated else None)
        self.contexts = {runtime[k]['num_constants']:runtime[k] for k in ('train','eval')}
        self.backgrounds = {n:tuple((pred,tuple(tuple(row) for row in rows))
                                    for pred,rows in sorted(ctx['background'].items()))
                            for n,ctx in self.contexts.items()}
        self.train = [(row['input'],row['output']) for row in runtime['train']['examples']]
        self.eval = [(row['input'],row['output']) for row in runtime['eval']['examples']]
        self.oracle_train = self.train if archived else [(r['input'],r['output']) for r in
            generate_io(ident,context=runtime['train'],seed=seed)]
        self.oracle_eval = ([(r['input'],r['output']) for r in generate_io(ident,context=runtime['eval'],seed=eval_seed)]
                            if legacy_generated else [(r['input'],r['output'])
                            for r in self.data['scaleup']['eval']['examples']])
        self.labels = {json.dumps(x,sort_keys=True):y for x,y in self.oracle_train+self.oracle_eval}
        train_n, eval_n = (runtime[k]['num_constants'] for k in ('train','eval'))
        if ident in {'even_succ','even_odd','predecessor','less_than','fizz','buzz'} or (
                ident in SYNTHETIC_SPECS and SYNTHETIC_SPECS[ident]['domain']=='numeric'):
            background = ('For each input N, constants are 0..N-1. zero(0) holds; '
                          'succ(i,j) holds exactly when j=i+1 and both are in the domain.')
            if ident == 'buzz':
                background += ' pred1(i,j) holds exactly when j=i+2; pred3(i,j) holds exactly when j=i+3, within the domain.'
        else:
            background = 'Closed-world background facts for each input num_constants value: '+json.dumps(
                {n:{pred:rows for pred,rows in ctx['background'].items() if pred!='neq'} for n,ctx in self.contexts.items()},separators=(',',':'))
            if ident=='two_children':
                background += ' For each domain, neq(i,j) holds exactly when i and j are distinct constants.'
        background += f' Target arity: target/{self.arity}. Training N={train_n}; evaluation/CE N={eval_n}. Background facts supply no target labels.'
        self.prompt = PROMPT.replace('{background}',background)
        self.icl_instruction = 'Infer Boolean truth of target ground atoms from the labeled examples.\n'+background
        self.settings = {k:self.data[k] for k in ('paper_url','author_repository','author_revision','author_task','method','paper_max_depth','paper_num_runs')}
        self.settings.update(oracle_policy='finite_Horn_ranked_smt_v1', oracle_backend='cvc5_python_api',
                             oracle_contexts=['train','eval'],oracle_semantics='finite_least_fixed_point',
                             oracle_timeout_ms_per_check=10000,oracle_wall_seconds=30,
                             setting=ident+'_scaleup',train_num_constants=train_n,eval_num_constants=eval_n,
                             train_examples=len(self.train),eval_examples=len(self.eval),target_arity=self.arity,
                             train_inference_steps=None,eval_inference_steps=None,
                             sample_schedule='shared_regex_geometric_scaling',
                             default_start_size=3 if archived else min(INITIAL_TRAIN_SIZE,len(self.train)),
                             default_ce_start_size=3 if archived else min(INITIAL_TRAIN_SIZE,len(self.train)),
                             clean_labels=True,hypothesis='positive_function_free_unary_binary_Horn',
                             data_sampling=self.data.get('data_sampling','deterministic_author_numeric_extension'),
                             hierarchy_bias='HRI_R_star_layer_parameterization_not_enforced',paper_optimizer_reproduced=False,
                             inference='synchronous_boolean_least_fixed_point',
                             parser_resource_limits={'max_clauses':32,'max_invented_predicates':12})
        self.settings.update(
            context_sha256=hashlib.sha256(json.dumps(
                {'backgrounds':self.backgrounds,'labels':self.labels},sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            oracle_train_examples=len(self.oracle_train),oracle_eval_examples=len(self.oracle_eval))
        if not archived:
            self.settings.update(training_protocol=runtime['generation_protocol'],generation_seed=seed,
                eval_generation_seed=runtime['eval_generation_seed'],
                evaluation_source=runtime['evaluation_source'],training_source='runtime_GT_context_generator',
                eval_source_file=str(_source_path(ident).relative_to(DATA_ROOT.parent)) if not legacy_generated else None,
                eval_source_sha256=hashlib.sha256(_source_path(ident).read_bytes()).hexdigest() if not legacy_generated else None,
                data_sampling='stdlib_seeded_task_specific_adaptations_not_bitwise_author_sampler',
                initial_training_examples=min(INITIAL_TRAIN_SIZE,len(self.train)),
                train_positive_examples=sum(y for x,y in self.train),eval_positive_examples=sum(y for x,y in self.eval),
                training_sha256=hashlib.sha256(json.dumps(self.train,sort_keys=True).encode()).hexdigest(),
                eval_sha256=hashlib.sha256(json.dumps(self.eval,sort_keys=True).encode()).hexdigest(),
                reference_sha256=structural_difficulty(ident)['reference_sha256'],
                oracle_domain=('all_ground_atoms_on_generated_train_and_eval_contexts' if legacy_generated or ident in SYNTHETIC_SPECS
                               else 'generated_train_context_and_original_eval_context'))
        if ident in SYNTHETIC_SPECS:
            self.settings.update(task_origin='synthetic_domain_extension',
                                 synthetic_spec=deepcopy(SYNTHETIC_SPECS[ident]))

    def _query(self, x):
        if not isinstance(x,dict) or set(x) != {'num_constants','atom'}:
            raise ValueError('Expected {num_constants: N, atom: "target(...)"}')
        n = x['num_constants']
        if type(n) is not int or n not in self.contexts:
            raise ValueError('Unknown finite ILP background context')
        match = re.fullmatch(r'target\((\d+(?:,\d+)*)\)',x['atom']) if isinstance(x['atom'],str) else None
        args = tuple(map(int,match[1].split(','))) if match else ()
        if len(args)!=self.arity or any(i>=n for i in args):
            raise ValueError('Invalid ground target atom or arity')
        return n,args[0] if self.arity==1 else args

    def predict(self, source, x):
        n,atom = self._query(x)
        return atom in infer(source,n,None,self.backgrounds[n],self.arity)

    def reference_output(self, x):
        self._query(x)
        return self.labels[json.dumps(x,sort_keys=True)]

    def counterexamples(self, source, limit):
        return search(source, self, limit=limit)


# Exact finite-context SMT oracle.
# Shared ownership, matching the Crypto symbolic oracle: terms must not outlive their manager.
_TERM_MANAGER = None
cvc5 = K = None


def _load_cvc5():
    """Load the optional solver only for symbolic encoding or verification."""
    global cvc5, K, _TERM_MANAGER
    if cvc5 is None:
        import cvc5 as solver_api
        manager = solver_api.TermManager()
        K = solver_api.Kind
        _TERM_MANAGER = manager
        cvc5 = solver_api


def _acyclic(rules, edb):
    graph=defaultdict(set)
    for (head,_),body in rules:
        graph[head].update(p for p,_ in body if p not in edb)
    visiting=set();done=set()
    def visit(p):
        if p in visiting:return False
        if p in done:return True
        visiting.add(p)
        if not all(visit(q) for q in graph.get(p,())):return False
        visiting.remove(p);done.add(p);return True
    return all(visit(p) for p in list(graph))


def _query_ground(rules,n,background,roots,budget):
    # Nonrecursive rules can be grounded backward from target queries. This
    # avoids materializing every auxiliary pair in neq/color joins.
    relations={p:set(rows) for p,rows in background};relations.update(true={()},false=set())
    indexes={};by_head=defaultdict(list)
    for head,body in rules:by_head[head[0]].append((head,body))
    supports={};todo=list(roots)
    def join(bindings,atom):
        pred,variables=atom;out=[];rows=relations[pred]
        for binding in bindings:
            positions=tuple(i for i,v in enumerate(variables) if v in binding)
            key=tuple(binding[variables[i]] for i in positions)
            if len(positions)==len(variables): candidates=(key,) if key in rows else ()
            else:
                cache_key=(pred,positions)
                if cache_key not in indexes:
                    index=defaultdict(list)
                    for row in rows:
                        budget.step();index[tuple(row[i] for i in positions)].append(row)
                    indexes[cache_key]=index
                candidates=indexes[cache_key].get(key,())
            for row in candidates:
                budget.step();updated=dict(binding)
                for var,value in zip(variables,row):
                    if var in updated and updated[var]!=value:break
                    updated[var]=value
                else:out.append(updated)
                if len(out)>budget.max_bindings:raise ResourceLimit('ILP intermediate binding budget exhausted')
        return out
    edb=set(relations)
    while todo:
        budget.step();atom=todo.pop()
        if atom in supports:continue
        pred,args=atom;supports[atom]=set()
        for (_,head_args),body in by_head.get(pred,()):
            initial={}
            for var,value in zip(head_args,args):
                if var in initial and initial[var]!=value:break
                initial[var]=value
            else:
                bindings=[initial]
                for item in body:
                    if item[0] in edb:bindings=join(bindings,item)
                all_vars={v for _,av in body for v in av}
                for binding in bindings:
                    free=sorted(all_vars-binding.keys())
                    for values in product(range(n),repeat=len(free)):
                        budget.step();env={**binding,**dict(zip(free,values))}
                        deps=tuple(sorted(set((p,tuple(env[v] for v in av)) for p,av in body if p not in edb)))
                        supports[atom].add(deps)
                        todo.extend(d for d in deps if d not in supports)
        budget.facts(sum(map(len,relations.values()))+len(supports)+sum(map(len,supports.values())))
    return supports


def ground(source, n, background, arity, budget, roots=()):
    schema = background_schema(background)
    rules = parse_program(source, schema, arity)
    edb = {p for p,_ in background} | {'true','false'}
    if roots and _acyclic(rules,edb):
        return _query_ground(rules,n,background,roots,budget)
    possible = {p:set(rows) for p,rows in background}
    possible.update(true={()}, false=set())
    supports = defaultdict(set)
    # Positive relevance closure: impossible IDB tuples need not be encoded.
    # Keep *all* surviving ground rule supports, including recursive edges;
    # candidate truth is still represented by SMT Booleans and rank proofs.
    while True:
        budget.check()
        additions = defaultdict(set)
        for (pred,args),body in rules:
            bindings = [{}]
            for atom in body:
                bindings = _join(bindings,atom,possible,budget)
            for binding in bindings:
                free = sorted(set(args)-binding.keys())
                for values in product(range(n),repeat=len(free)):
                    budget.step()
                    env = {**binding,**dict(zip(free,values))}
                    row = tuple(env[v] for v in args)
                    deps = tuple(sorted(set((p,tuple(env[v] for v in av)) for p,av in body if p not in edb)))
                    supports[(pred,row)].add(deps)
                    additions[pred].add(row)
        changed = False
        for pred,rows in additions.items():
            current = possible.setdefault(pred,set())
            if not rows<=current:
                current.update(rows); changed=True
        budget.facts(sum(len(rows) for rows in possible.values())+sum(len(v) for v in supports.values()))
        if not changed:
            return supports


def encode(solver, supports, tag, budget):
    _load_cvc5()
    boolean = solver.getBooleanSort(); integer=solver.getIntegerSort()
    atoms = {atom:solver.mkConst(boolean,f'{tag}_a{i}') for i,atom in enumerate(supports)}
    ranks = {atom:solver.mkConst(integer,f'{tag}_r{i}') for i,atom in enumerate(supports)}
    def conjunction(terms):
        return solver.mkBoolean(True) if not terms else terms[0] if len(terms)==1 else solver.mkTerm(K.AND,*terms)
    def disjunction(terms):
        return solver.mkBoolean(False) if not terms else terms[0] if len(terms)==1 else solver.mkTerm(K.OR,*terms)
    for head,alternatives in supports.items():
        budget.step()
        proofs=[]
        for deps in alternatives:
            budget.step()
            body=conjunction([atoms[d] for d in deps])
            solver.assertFormula(solver.mkTerm(K.IMPLIES,body,atoms[head]))
            proofs.append(conjunction([body]+[solver.mkTerm(K.GT,ranks[head],ranks[d]) for d in deps]))
        solver.assertFormula(solver.mkTerm(K.IMPLIES,atoms[head],disjunction(proofs)))
        solver.assertFormula(solver.mkTerm(K.GEQ,ranks[head],solver.mkInteger(0)))
        solver.assertFormula(solver.mkTerm(K.LEQ,ranks[head],solver.mkInteger(len(atoms))))
    return atoms


def search(source, problem, *, limit=8, timeout_ms=10_000, wall_seconds=30,
           max_work=10_000_000, max_facts=300_000):
    if limit<1 or timeout_ms<1 or wall_seconds<=0:
        raise ValueError('Invalid ILP SMT search budget')
    _load_cvc5()
    details={'backend':'cvc5_python_api','policy':'finite_Horn_ranked_smt_v1',
             'encoding':'ground_Horn_closure_plus_well_founded_derivation_ranks',
             'grounding':'acyclic_query_grounding_or_recursive_positive_support_closure',
             'guarantee':'finite_least_fixed_point_on_declared_contexts',
             'domain':'all_target_atoms_on_declared_training_and_evaluation_contexts',
             'unbounded_rule_equivalence_proved':False,'contexts':[],
             'timeout_ms_per_check':timeout_ms,'wall_seconds':wall_seconds,
             'max_work':max_work,'max_facts_and_supports':max_facts,
             'queries':0,'complete':False,'fallback':None}
    witnesses=[]; started=monotonic()
    budget=Budget(wall_seconds,max_work,max_facts)
    try:
        solver=cvc5.Solver(_TERM_MANAGER)
        solver.setLogic('QF_LIA')
        solver.setOption('produce-models','true');solver.setOption('incremental','true')
        checks=[]
        for tag,pairs in (('train',getattr(problem,'oracle_train',problem.train)),
                          ('eval',getattr(problem,'oracle_eval',problem.eval))):
            n=pairs[0][0]['num_constants']
            roots=[]
            for x,_ in pairs:
                _,value=problem._query(x)
                roots.append(('target',(value,) if problem.arity==1 else value))
            supports=ground(source,n,problem.backgrounds[n],problem.arity,budget,roots)
            # Query-directed slicing avoids encoding irrelevant auxiliary
            # atoms (e.g. every same-color pair in a 512-node graph).
            relevant=set(); todo=[]
            for x,_ in pairs:
                _,value=problem._query(x)
                args=(value,) if problem.arity==1 else value
                todo.append(('target',args))
            while todo:
                budget.step()
                head=todo.pop()
                if head in relevant or head not in supports: continue
                relevant.add(head)
                for deps in supports[head]: todo.extend(deps)
            sliced={head:alts for head,alts in supports.items() if head in relevant}
            atoms=encode(solver,sliced,tag,budget)
            details['contexts'].append({'split':tag,'num_constants':n,'target_atoms_checked':len(pairs),
                                        'ground_atoms':len(supports),'encoded_atoms':len(sliced),'ground_supports':sum(map(len,supports.values()))})
            for x,y in pairs:
                _,value=problem._query(x)
                args=(value,) if problem.arity==1 else value
                actual=atoms.get(('target',args),solver.mkBoolean(False))
                mismatch=solver.mkTerm(K.NOT,actual) if y else actual
                checks.append((mismatch,x,y))
        differences=[t for t,_,_ in checks]
        solver.assertFormula(solver.mkTerm(K.OR,*differences) if len(differences)>1 else differences[0])
        while len(witnesses)<limit:
            budget.check()
            remaining=max(1,int((budget.deadline-monotonic())*1000))
            solver.setOption('tlimit-per',str(min(timeout_ms,remaining)))
            result=solver.checkSat();details['queries']+=1
            if result.isUnsat():
                details.update(status='counterexample' if witnesses else 'finite_unsat',complete=True)
                return witnesses,False if witnesses else True,details
            if not result.isSat():
                details.update(status='unknown',reason=str(result))
                return witnesses,False if witnesses else None,details
            # Extract several distinct mismatching ground atoms per SAT model.
            batch=[]
            for mismatch,x,y in checks:
                budget.step()
                if solver.getValue(mismatch).getBooleanValue():
                    batch.append((mismatch,x,y))
                    if len(batch)>=limit-len(witnesses):break
            if not batch:
                details.update(status='translation_mismatch',reason='SAT model has no differing target atom')
                return witnesses,False if witnesses else None,details
            for mismatch,x,y in batch:
                budget.check()
                # Execution is used only to validate solver witnesses, never
                # as a fallback verdict when SMT is unknown.
                with execution_deadline(budget.deadline):
                    replay_ok = problem.predict(source,x)!=y and problem.reference_output(x)==y
                if not replay_ok:
                    details.update(status='translation_mismatch',reason='SMT counterexample did not replay')
                    return witnesses,False if witnesses else None,details
                witnesses.append((x,y))
                solver.assertFormula(solver.mkTerm(K.NOT,mismatch))
        details['status']='counterexample'
        return witnesses,False,details
    except ResourceLimit as exc:
        details.update(status='resource_limit',reason=str(exc))
        return witnesses,False if witnesses else None,details
    finally:
        details['elapsed_seconds']=round(monotonic()-started,6)


# Shared runner adapter.
class ILPTask(BenchmarkTask):
    default_id = 'even_succ'
    oracle_name = 'cvc5_finite_Horn_least_fixed_point'
    evaluate_all = True
    resource_timeout_inconclusive = True

    def skip_execution_after_oracle(self, verdict):
        return verdict.equivalent is None and (verdict.details or {}).get('status') == 'resource_limit'

    def _load(self, benchmark_id, eval_size=None, train_size=None, **options):
        self.ilp = ILPProblem(benchmark_id,seed=self.seed,train_size=train_size,eval_size=eval_size)
        self.train, self.eval = self.ilp.train, self.ilp.eval
        self.prompt_template = self.ilp.prompt
        self.icl_instruction = self.ilp.icl_instruction
        initial = min(INITIAL_TRAIN_SIZE,len(self.train))
        self.episode_defaults = {'start_size':initial,'ce_start_size':initial}
        self.shuffle_training = False
        self.icl_ce_seed_examples = True
        self.task_settings = self.ilp.settings
        self.log_suffix = f'__{self.task_settings["training_protocol"]}_seed{self.seed}'

    def generate_examples(self, count, seed=None):
        n = self.task_settings['train_num_constants']
        return [(r['input'],r['output']) for r in generate_io(self.benchmark_id,count,
            context=self.ilp.contexts[n],seed=self.seed if seed is None else seed)]

    def generate_evaluation(self, count=None):
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError('count must be a nonnegative integer or None')
        return deepcopy(self.ilp.oracle_eval if count is None else self.ilp.oracle_eval[:count])

    def configure_logged_contexts(self, settings):
        """Reconstruct actual log backgrounds, never regenerate them from search seed."""
        if settings.get('training_protocol') in {GENERATION_PROTOCOL,LEGACY_GENERATION_PROTOCOL,SYNTHETIC_GENERATION_PROTOCOL}:
            self.seed = settings['generation_seed']
            self.ilp = ILPProblem(self.benchmark_id,seed=self.seed,
                eval_seed=settings.get('eval_generation_seed',EVAL_SEED),
                train_size=settings.get('train_examples',DEFAULT_TRAIN_SIZE),
                eval_size=settings.get('eval_examples'),
                legacy_generated=settings['training_protocol'] == LEGACY_GENERATION_PROTOCOL)
        else:
            self.ilp = ILPProblem(self.benchmark_id,archived=True)
        if settings.get('context_sha256') and settings['context_sha256'] != self.ilp.settings['context_sha256']:
            raise ValueError('Logged ILP context fingerprint differs from reconstructed data')
        self.train,self.eval = self.ilp.train,self.ilp.eval
        self.prompt_template,self.icl_instruction = self.ilp.prompt,self.ilp.icl_instruction
        self.task_settings = self.ilp.settings
        self.task_settings['Difficulty'] = self.difficulty_annotation()
        self.annotate_difficulty()

    def annotate_difficulty(self):
        self.task_settings['Difficulty']['features'].update(
            train_examples=len(self.train),eval_examples=len(self.eval),
            train_num_constants=self.task_settings['train_num_constants'],
            eval_num_constants=self.task_settings['eval_num_constants'])

    def extract_candidate(self, response, default_extractor, multiple=False):
        return extract_candidate(response, default_extractor, multiple)

    def predict(self, candidate, x):
        return self.ilp.predict(candidate, x)

    def reference_output(self, x):
        return self.ilp.reference_output(x)

    def validate_candidate(self, candidate, example):
        self._validate_nonempty(candidate)
        n, _ = self.ilp._query(example)
        parse_program(candidate, background_schema(self.ilp.backgrounds[n]), self.ilp.arity)

    @staticmethod
    def equal_prediction(predicted, expected):
        return type(predicted) is bool and predicted == expected

    def _counterexamples(self, candidate, limit, llm_call=None):
        pairs, equivalent, self.last_oracle_details = self.ilp.counterexamples(candidate, limit)
        return pairs, equivalent

    def evaluation_details(self, correct, total):
        mse = (total - correct) / total
        self.last_evaluation_details.update(mse=mse, paper_success_threshold=1e-4,
                                            paper_symbolic_success=mse < 1e-4)


# Dataset preparation.
REVISION = '1a3a0465a5a5305ad8fec958901710dc6ead76e4'
REFERENCE_PROGRAM = '''target(X) :- zero(X).
aux(X,Y) :- succ(X,Z), succ(Z,Y).
target(X) :- target(Y), aux(Y,X).'''


def even_succ_split(n, steps):
    return {'num_constants': n, 'inference_steps': steps,
            'background': {'zero': [[0]], 'succ': [[i, i+1] for i in range(n-1)]},
            'examples': [{'input': {'num_constants': n, 'atom': f'target({i})'},
                          'output': i % 2 == 0} for i in range(n)]}


def prepare_archive_data():
    data = {'id': 'even_succ', 'paper': 'Glanois et al., ICML 2022',
            'paper_url': 'https://proceedings.mlr.press/v162/glanois22a.html',
            'author_repository': 'https://github.com/claireaoi/hierarchical-rule-induction',
            'author_revision': REVISION, 'author_task': 'EvenSucc',
            'train': even_succ_split(11, 6), 'eval': even_succ_split(15, 8),
            'reference_program': REFERENCE_PROGRAM,
            'paper_max_depth': 4, 'paper_num_runs': 10,
            'method': 'LLM_CE_adaptation_not_HRI_optimizer',
            'source_files': {str(p.relative_to(DATA/'source')): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted((DATA/'source').rglob('*')) if p.is_file() and '__pycache__' not in str(p)}}
    data['scaleup'] = {'train': even_succ_split(384, None), 'eval': even_succ_split(512, None),
                       'inference': 'finite_least_fixed_point',
                       'paper_setting': False}
    (DATA/'even_succ.json').write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    for ident, (author_task, arity, meaning) in NATIVE_SPECS.items():
        if ident == 'even_succ':
            continue
        item = {k:v for k,v in data.items() if k not in {'train','eval','scaleup','id','reference_program','author_task'}}
        train_n, eval_n = (384,512) if arity==1 else (20,24)
        generator = author_split if ident in AUTHOR_CONFIGS else make_split
        item.update(id=ident,author_task=author_task,target_meaning=meaning,
                    reference_program=REFERENCES[ident],
                    data_sampling=('pinned_author_generator_seeded_scaleup' if ident in AUTHOR_CONFIGS else 'seeded_sparse_scaleup_adaptation_not_author_random_sampler'),
                    scaleup={'train':generator(ident,train_n,43),
                             'eval':generator(ident,eval_n,1043),
                             'inference':'finite_least_fixed_point','paper_setting':False})
        # Root markers retain compatibility with suite data discovery.
        item['train'] = item['scaleup']['train']
        item['eval'] = item['scaleup']['eval']
        (DATA/f'{ident}.json').write_text(json.dumps(item,ensure_ascii=False,indent=2)+'\n')
    print(f'Prepared {len(NATIVE_SPECS)} native ILP scaleup configurations; full training pools.')


DIFFICULTY_SCHEME = {'levels': 5,
 'axis': 'shortest_known_GT_Horn_body_atom_count',
 'basis': 'One scalar: total body atoms in a shortest-known correct reference '
          'Horn program, including auxiliary definitions. L1 1..3, L2 =4, L3 5..7, '
          'L4 8..10, L5 11..13. All 19 native tasks retained as 6/8/5; add ten '
          'synthetic tasks per L4/L5 across numeric, graph, family and list domains. '
          'Relatedness uses its equivalent '
          'three-clause/four-body-atom form. No graph-size or LLM-score weights.',
 'limitations': 'Structural proxy relative to supplied background and allowed '
                'Horn language, not a proved minimum or calibrated LLM difficulty. '
                'Native variants may share semantics. Dataset sampling does not change tier.'}
DIFFICULTY_TIERS = tuple(tuple(ident for ident in SPECS if structural_difficulty(ident)['level'] == level)
                        for level in range(1,6))

def setting_ids():
    for path in sorted(DATA.glob('*.json')):
        if path.stem not in NATIVE_SPECS:
            raise ValueError(f'Unregistered ILP dataset: {path.name}')
    for ident in SPECS:
        if not _source_path(ident).is_file():
            raise ValueError(f'Missing ILP dataset: {_source_path(ident)}; run python -m tasks.benchmarks.ilp')
    return sorted(SPECS)


def difficulty_entries(read):
    actual = set()
    for ident in setting_ids():
        path = _source_path(ident)
        read(path)
        actual.add(ident)
    annotated = [ident for tier in DIFFICULTY_TIERS for ident in tier]
    if len(set(annotated)) != len(annotated) or set(annotated) != actual:
        raise ValueError(f'ilp: difficulty annotations do not match local IDs: {actual ^ set(annotated)}')
    if (GENERATED/'manifest.json').is_file():
        read(GENERATED/'manifest.json')
    return [(ident, level, {**structural_difficulty(ident),
             'origin':'synthetic_domain_extension' if ident in SYNTHETIC_SPECS else 'native_author_task',
             'domain':SYNTHETIC_SPECS[ident]['domain'] if ident in SYNTHETIC_SPECS else None,
             'training_protocol':SYNTHETIC_GENERATION_PROTOCOL if ident in SYNTHETIC_SPECS else GENERATION_PROTOCOL,
             'default_training_entries':DEFAULT_TRAIN_SIZE,
             'initial_training_entries':INITIAL_TRAIN_SIZE,
             'default_eval_entries':512 if SPECS[ident][1] == 1 else 576,
             'target_arity':SPECS[ident][1]})
            for level, tier in enumerate(DIFFICULTY_TIERS, 1) for ident in tier]


def prepare_synthetic_evaluations():
    """Persist new GT eval at the native 512-unary/576-binary sizes and fixed seed."""
    SYNTHETIC_DATA.mkdir(parents=True,exist_ok=True)
    for ident,spec in SYNTHETIC_SPECS.items():
        score = structural_difficulty(ident)
        if score['level'] != spec['level']:
            raise ValueError(f'{ident}: reference score does not match requested tier')
        evaluation = generate_context(ident,512 if SPECS[ident][1]==1 else 24,seed=EVAL_SEED)
        source = {'id':ident,'origin':'synthetic_domain_extension','synthetic_spec':spec,
                  'paper_url':None,'author_repository':None,'author_revision':None,
                  'author_task':None,'method':'LLM_CE_synthetic_ILP_extension',
                  'paper_max_depth':None,'paper_num_runs':None,
                  'target_meaning':spec['meaning'],'reference_program':reference_program(ident),
                  'difficulty':score,'eval_generation_seed':EVAL_SEED,
                  'data_sampling':'stdlib_GT_synthetic_domain_generator',
                  'scaleup':{'eval':evaluation}}
        _source_path(ident).write_text(json.dumps(source,ensure_ascii=False,separators=(',',':'))+'\n')
    _original_evaluation.cache_clear()


def prepare_data(*, seed=DEFAULT_SEED, train_size=DEFAULT_TRAIN_SIZE,
                 eval_size=None, output_dir=GENERATED):
    """Export reviewable default GT datasets; never replace archived source IO."""
    destination = Path(output_dir)
    destination.mkdir(parents=True,exist_ok=True)
    prepare_synthetic_evaluations()
    records = []
    for ident in setting_ids():
        data = generate_dataset(ident,seed=seed,
                                train_size=train_size,eval_size=eval_size)
        path = destination/(ident+'.json')
        path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n')
        train, ev = data['train'],data['eval']
        records.append({'id':ident,**data['difficulty'],'train_entries':len(train['examples']),
            'eval_entries':len(ev['examples']),'train_num_constants':train['num_constants'],
            'eval_num_constants':ev['num_constants'],
            'train_positive':sum(r['output'] for r in train['examples']),
            'eval_positive':sum(r['output'] for r in ev['examples']),
            'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'origin':'synthetic_domain_extension' if ident in SYNTHETIC_SPECS else 'native_author_task',
            'domain':SYNTHETIC_SPECS[ident]['domain'] if ident in SYNTHETIC_SPECS else None,
            'evaluation_source':data['evaluation_source'],
            'source_file':str(_source_path(ident).relative_to(DATA_ROOT.parent)),
            'original_sha256':(hashlib.sha256(_source_path(ident).read_bytes()).hexdigest()
                               if ident in NATIVE_SPECS else None),
            'eval_source_sha256':hashlib.sha256(_source_path(ident).read_bytes()).hexdigest(),
            'initial_train_examples':train['examples'][:INITIAL_TRAIN_SIZE],
            'eval_examples_preview':ev['examples'][:INITIAL_TRAIN_SIZE]})
        print(f'[ILP generate] {ident}: L{data["difficulty"]["level"]}, '
              f'{len(train["examples"])} train / {len(ev["examples"])} eval',flush=True)
    manifest = {'protocol':GENERATION_PROTOCOL,'generation_seed':seed,
                'synthetic_protocol':SYNTHETIC_GENERATION_PROTOCOL,
                'evaluation_source':'original_dataset_scaleup_eval_for_native_fixed_GT_eval_for_synthetic',
                'tiers':{f'L{i}':len(tier) for i,tier in enumerate(DIFFICULTY_TIERS,1)},
                'GT_labels':'independent_task_algorithms_not_learner_execution',
                'label_sampling':'shuffled_positive_negative_interleaving_without_duplication',
                'sampler':'stdlib_adaptation_of_original_task_generators_not_bitwise_author_reproduction',
                'settings':records}
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with (destination/'settings.csv').open('w',newline='') as stream:
        fields = ('id','level','body_atoms','clauses','train_entries','eval_entries',
                  'train_num_constants','eval_num_constants','train_positive','eval_positive',
                  'origin','domain','evaluation_source','file')
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    print(f'Generated {len(records)} ILP train/eval datasets under {destination}')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate data for 19 native + 20 synthetic ILP tasks.')
    parser.add_argument('--seed',type=int,default=DEFAULT_SEED)
    parser.add_argument('--train-size',type=int,default=DEFAULT_TRAIN_SIZE)
    parser.add_argument('--eval-size',type=int)
    parser.add_argument('--output-dir',type=Path,default=GENERATED)
    parser.add_argument('--rebuild-archive',action='store_true',help='Explicitly rebuild original archive (requires NumPy/Torch)')
    args = parser.parse_args(argv)
    if args.rebuild_archive:
        prepare_archive_data()
    else:
        prepare_data(seed=args.seed,train_size=args.train_size,
                     eval_size=args.eval_size,output_dir=args.output_dir)


if __name__ == '__main__':
    main()
