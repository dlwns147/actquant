"""E-0062 step 1 (CPU, one task per process): rebuild the E-0022 P1 panel items on gs15 and check the prompts byte-identical
(input_sha256 vs E-0022's stored p1 rows), plus the configuration list.
Item rebuild = tests/rloop/e0013_prep.py (read-only logic, as E-0060 code/build_inputs.py): the task's whole HELMET 16K pool loaded
as pred_helmet does (seed 42, max_test_samples 1e9), one item per cluster key (family | normalized question), the FIRST pool row
with that key. The P1 panel file is not on gs15: its keys and rank order are the stored rows' `cluster` field (checked equal
across all 42 E-0022 configurations). Prompt = utils/helmet._tokenize(item, load(task, 1), tok, 16384, gen) as e0013_score2.py
(panel mode). Item serialization = e0013_prep.py (json.dumps(..., default=str)), so the scorer sees the same item dict.
Writes <asset>/panel_<task>.jsonl and results/sanity/prompt_<task>.json.
  cd /SSD/actquant_rloop/work/search_tf5 && python3 -u build_inputs.py <asset dir> <task>
  python3 -u build_inputs.py <asset dir> --cfgs      (writes results/inputs/cfgs.json: fp16 + the 42 E-0022 configs, no GPU/CPU-heavy work)"""
import csv, hashlib, json, os, random, re, sys
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0062'
E22 = '/SSD/actquant_rloop/work/rloop/experiments/E-0022/results'
ASSET = sys.argv[1]; os.makedirs(ASSET, exist_ok=True)
for d in ('results/sanity', 'results/inputs'): os.makedirs(f'{E}/{d}', exist_ok=True)
FAMILY = {'kilt_nq': 'nq', 'kilt_triviaqa': 'triviaqa', 'kilt_hotpotqa': 'hotpotqa', 'json_kv': 'jsonkv', 'icl_banking77': 'banking77', 'icl_clinic150': 'clinic150'}
CFGS22 = sorted(f[:-6] for f in os.listdir(f'{E22}/p1') if f.endswith('.jsonl'))
h8 = lambda a: hashlib.sha256(json.dumps(a, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:8]

if sys.argv[2] == '--cfgs':
    ARCH = {}
    for f in sorted(os.listdir(f'{E22}/cfgs')):
        for c in json.load(open(f'{E22}/cfgs/{f}')):
            if not c['name'].endswith(('_rep', '_rep1')) and c['name'] in CFGS22: ARCH.setdefault(c['name'], c['arch'])
    miss = [c for c in CFGS22 if c not in ARCH]
    fp16 = json.loads(next(r for r in csv.DictReader(open('/SSD/actquant_rloop/E-0053/archs/axis_impact_archs.csv')) if r['idx'] == '0')['arch_json'])
    assert all(b == 16 for v in fp16['q']['w'].values() for b in v) and all(x[0] == 16 for x in fp16['q']['k'] + fp16['q']['v']), 'fp16 arch not all-16'
    # order: fp16, knapsacks, then the bands alternating budgets (so partial runs cover both budgets)
    b1 = [c for c in CFGS22 if c.startswith('band_5.155')]; b2 = [c for c in CFGS22 if c.startswith('band_5.762')]
    order = ['fp16', 'knap7', 'knap13'] + [x for p in zip(b1, b2) for x in p]
    assert sorted(order) == sorted(['fp16'] + CFGS22), (order, CFGS22)
    mem = {c: json.loads(open(f'{E22}/p1/{c}.jsonl').readline())['memory_bytes'] for c in CFGS22}
    out = [dict(name=n, arch=(fp16 if n == 'fp16' else ARCH[n]), arch_sha8=h8(fp16 if n == 'fp16' else ARCH[n]),
                budget=('fp16' if n == 'fp16' else '5.155' if ('5.155' in n or n == 'knap7') else '5.762'), e22_memory_bytes=mem.get(n)) for n in order]
    json.dump(out, open(f'{E}/results/inputs/cfgs.json', 'w'))
    print('[build] cfgs', len(out), 'missing', miss, [(c['name'], c['budget'], c['arch_sha8']) for c in out[:4]], flush=True)
    sys.exit(1 if miss else 0)

TASK = sys.argv[2]
import utils.helmet as UH
UH.HELMET_DIR = os.environ.get('E0062_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
import datasets
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
def norm(s):
    s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
def item_key(task, it): return FAMILY[task] + '|' + norm(it.get('question', it.get('query', '')))
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[16384]
def load(task, S):  # = e0013_score2.load (seed 42, num_proc dropped)
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, int(c['generation_max_length'])

S22 = {c: [json.loads(x) for x in open(f'{E22}/p1/{c}.jsonl')] for c in CFGS22}
orders = {c: [r['cluster'] for r in S22[c] if r['task'] == TASK] for c in CFGS22}
keys = orders['knap7']
stored = {c: {r['cluster']: r['input_sha256'] for r in S22[c] if r['task'] == TASK} for c in CFGS22}
same_order = all(orders[c] == keys for c in CFGS22); same_hash = all(stored[c] == stored['knap7'] for c in CFGS22)
pool, gen = load(TASK, 10 ** 9); first = {}
for it in pool['data']:
    k = item_key(TASK, it)
    if k not in first: first[k] = dict(it)
data1, gen1 = load(TASK, 1)
n_eq = 0; bad = []; miss = [k for k in keys if k not in first]
tmp = f'{ASSET}/panel_{TASK}.jsonl.tmp'
with open(tmp, 'w') as fo:
    for j, k in enumerate(keys):
        if k not in first: continue
        it = json.loads(json.dumps(first[k], default=str))      # = the panel file's round trip (e0013_prep default=str)
        h = hashlib.sha256(UH._tokenize(dict(it), data1, tok, 16384, gen1).input_ids.numpy().tobytes()).hexdigest()
        ok = h == stored['knap7'][k]; n_eq += ok
        if not ok and len(bad) < 5: bad.append(dict(rank=j, cluster=k, rebuilt=h, stored=stored['knap7'][k]))
        fo.write(json.dumps(dict(task=TASK, rank=j, cluster=k, item=it, input_sha256=h)) + '\n')
os.replace(tmp, f'{ASSET}/panel_{TASK}.jsonl')
REP = dict(task=TASK, n=len(keys), missing_in_pool=len(miss), hash_equal=n_eq, cluster_order_equal_across_42_cfgs=same_order,
           stored_hash_equal_across_42_cfgs=same_hash, mismatches=bad, gen=gen1, helmet_dir=UH.HELMET_DIR,
           panel_sha256=hashlib.sha256(open(f'{ASSET}/panel_{TASK}.jsonl', 'rb').read()).hexdigest())
REP['ok'] = n_eq == len(keys) == 100 and same_order and same_hash
json.dump(REP, open(f'{E}/results/sanity/prompt_{TASK}.json', 'w'), indent=1)
print('[build]', json.dumps({k: v for k, v in REP.items() if k != 'mismatches'}), flush=True)
sys.exit(0 if REP['ok'] else 1)
