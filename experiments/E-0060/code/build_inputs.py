"""E-0060 r1 step 1 (CPU): rebuild the stored items' prompts on gs15 and check them byte-identical (input_sha256).
Stored outputs (prereg r1):
  E-0022 p1/<cfg>.jsonl (A100-SXM4-80GB, tf4.51.3, e0013_score2.py --w_method awq --seed 0) for knap7, band_5.762_00/01/02 on
    json_kv, kilt_hotpotqa, kilt_nq, icl_banking77 (100 items each, rows carry the cluster key, gen_ids, top-20 logits, input_sha256).
  E-0053 copy /SSD/actquant_rloop/E-0053/a100/fp16_50/{icl_banking77,icl_clinic150}.jsonl (A100 HELMET-200 FP16 run, first 50 rows,
    rows carry i, output, score, input_sha256; no gen_ids / logits).
Item rebuild = the item selection of the code that made them (read-only):
  E-0022 P1 items: tests/rloop/e0013_prep.py: the task's whole HELMET 16K pool loaded as pred_helmet does (seed 42, max_test_samples 1e9),
    one item per cluster key (item_key = family | normalized question), the FIRST pool row with that key. The P1 panel file itself is not on
    gs15; its keys are the stored rows' `cluster` field (rank order = stored row order, checked equal across the 4 configs).
  FP16 HELMET-200 items: tests/rloop/e0013_score2.py --replay path: load(task, 200), then the 200-row subsample rule, rows i = 0..49.
Prompt = utils/helmet._tokenize(item, data(task, S), tok, 16384, gen) exactly as e0013_score2.py builds it in the scoring job
(panel mode loads templates with S = 1). Writes:
  <asset dir>/panel_e22.jsonl, panel_fp16.jsonl  (e0013_score2 panel format: task, rank, cluster, item)
  results/sanity/prompt_check.json (per task / source: n, n hash equal, first mismatches)
  code-side cfgs: results/inputs/cfgs_<name>.json ({name, arch}) + hash check against results/inventory.json.
Run from the tf5 tree:  cd /SSD/actquant_rloop/work/search_tf5 && python3 -u <this> <asset dir>"""
import csv, hashlib, json, os, random, re, sys, collections
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0060'
E22 = '/SSD/actquant_rloop/work/rloop/experiments/E-0022/results'
F16 = '/SSD/actquant_rloop/E-0053/a100/fp16_50'
ASSET = sys.argv[1]; os.makedirs(ASSET, exist_ok=True); os.makedirs(f'{E}/results/sanity', exist_ok=True); os.makedirs(f'{E}/results/inputs', exist_ok=True)
import utils.helmet as UH
UH.HELMET_DIR = os.environ.get('E0060_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
import datasets
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
TASKS22 = ['json_kv', 'kilt_hotpotqa', 'kilt_nq', 'icl_banking77']; TASKS16 = ['icl_banking77', 'icl_clinic150']
CFG22 = ['knap7', 'band_5.762_00', 'band_5.762_01', 'band_5.762_02']
FAMILY = {'kilt_nq': 'nq', 'kilt_triviaqa': 'triviaqa', 'kilt_hotpotqa': 'hotpotqa', 'json_kv': 'jsonkv', 'icl_banking77': 'banking77', 'icl_clinic150': 'clinic150'}
def norm(s):
    s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
def item_key(task, it): return FAMILY[task] + '|' + norm(it.get('question', it.get('query', '')))
h8 = lambda a: hashlib.sha256(json.dumps(a, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:8]
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[16384]
def load(task, S):  # = e0013_score2.load / e0013_prep (seed 42, num_proc dropped)
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, int(c['generation_max_length'])
def phash(item, data, gen): return hashlib.sha256(UH._tokenize(dict(item), data, tok, 16384, gen).input_ids.numpy().tobytes()).hexdigest()

# ---- configurations (E-0022's own cfgs files / finals archs.csv / E-0053 axis_impact row 0) and hash check vs inventory
inv = json.load(open(f'{E}/results/inventory.json'))['cfg_hash']
ARCH = {}
for f in sorted(os.listdir(f'{E22}/cfgs')):
    if f.startswith('p1_'):
        for c in json.load(open(f'{E22}/cfgs/{f}')):
            if c['name'] in CFG22: ARCH[c['name']] = c['arch']
KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
knap7 = json.loads(next(r for r in csv.DictReader(open(KN)) if r['idx'] == '7')['arch_json'])
ARCH.setdefault('knap7', knap7)
ARCH['fp16'] = json.loads(next(r for r in csv.DictReader(open('/SSD/actquant_rloop/E-0053/archs/axis_impact_archs.csv')) if r['idx'] == '0')['arch_json'])
fp16_sha8 = json.loads(open(f'{F16}/icl_banking77.jsonl').readline())['arch_sha8']
CHK = {n: dict(sha8=h8(ARCH[n]), expected=(inv.get(n) if n != 'fp16' else fp16_sha8)) for n in CFG22 + ['fp16']}
CHK['knap7']['equals_finals_archs_csv_idx7'] = h8(knap7) == h8(ARCH['knap7'])
for n, v in CHK.items(): v['ok'] = v['sha8'] == v['expected']
for n in CFG22 + ['fp16']:
    json.dump([dict(name=n, arch=ARCH[n])], open(f'{E}/results/inputs/cfgs_{n}.json', 'w'))

# ---- E-0022 P1 items
S22 = {c: [json.loads(x) for x in open(f'{E22}/p1/{c}.jsonl')] for c in CFG22}
REP = dict(cfg_hash=CHK, e22={}, fp16={})
with open(f'{ASSET}/panel_e22.jsonl', 'w') as fo:
    for t in TASKS22:
        orders = {c: [r['cluster'] for r in S22[c] if r['task'] == t] for c in CFG22}
        same_order = all(orders[c] == orders['knap7'] for c in CFG22)
        stored_h = {c: {r['cluster']: r['input_sha256'] for r in S22[c] if r['task'] == t} for c in CFG22}
        same_hash = all(stored_h[c] == stored_h['knap7'] for c in CFG22)
        pool, gen = load(t, 10 ** 9); first = {}
        for it in pool['data']:
            k = item_key(t, it)
            if k not in first: first[k] = dict(it)
        data1, gen1 = load(t, 1)          # e0013_score2 panel mode: templates from load(task, 1)
        keys = orders['knap7']; miss = [k for k in keys if k not in first]
        n_eq = 0; bad = []
        for j, k in enumerate(keys):
            if k not in first: continue
            h = phash(first[k], data1, gen1); ok = h == stored_h['knap7'][k]; n_eq += ok
            if not ok and len(bad) < 5: bad.append(dict(rank=j, cluster=k, rebuilt=h, stored=stored_h['knap7'][k]))
            fo.write(json.dumps(dict(task=t, rank=j, cluster=k, item=first[k]), default=str) + '\n')
        REP['e22'][t] = dict(n=len(keys), missing_in_pool=len(miss), hash_equal=n_eq, cluster_order_equal_across_cfgs=same_order,
                             stored_hash_equal_across_cfgs=same_hash, mismatches=bad, gen=gen1)
        print('[build] e22', t, json.dumps({k: v for k, v in REP['e22'][t].items() if k != 'mismatches'}), flush=True)

# ---- FP16 HELMET-200 items 0..49
with open(f'{ASSET}/panel_fp16.jsonl', 'w') as fo:
    for t in TASKS16:
        data, gen = load(t, 200); items = data['data']
        if len(items) > 200:
            b = len(items) // 200; sel = [j * b + j % b for j in range(200)]; items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
        st = [json.loads(x) for x in open(f'{F16}/{t}.jsonl')]
        data1, gen1 = load(t, 1); n_eq = n_eq200 = 0; bad = []
        for r in st:
            it = dict(items[r['i']]); h = phash(it, data1, gen1); h200 = phash(it, data, gen)
            n_eq += h == r['input_sha256']; n_eq200 += h200 == r['input_sha256']
            if h != r['input_sha256'] and len(bad) < 5: bad.append(dict(i=r['i'], rebuilt=h, rebuilt_S200=h200, stored=r['input_sha256']))
            fo.write(json.dumps(dict(task=t, rank=int(r['i']), cluster=f'h200:{r["i"]}', item=it), default=str) + '\n')
        REP['fp16'][t] = dict(n=len(st), hash_equal=n_eq, hash_equal_with_S200_templates=n_eq200, mismatches=bad, gen=gen1)
        print('[build] fp16', t, json.dumps({k: v for k, v in REP['fp16'][t].items() if k != 'mismatches'}), flush=True)
REP['panel_sha256'] = {f: hashlib.sha256(open(f'{ASSET}/{f}', 'rb').read()).hexdigest() for f in ('panel_e22.jsonl', 'panel_fp16.jsonl')}
REP['helmet_dir'] = UH.HELMET_DIR
REP['all_ok'] = all(v['ok'] for v in CHK.values()) and all(v['hash_equal'] == v['n'] and v['cluster_order_equal_across_cfgs'] for v in REP['e22'].values()) \
    and all(v['hash_equal'] == v['n'] for v in REP['fp16'].values())
json.dump(REP, open(f'{E}/results/sanity/prompt_check.json', 'w'), indent=1)
print('[build] cfg hashes', json.dumps(CHK), flush=True)
print('[build] ALL_OK' if REP['all_ok'] else '[build] NOT_OK', flush=True)
sys.exit(0 if REP['all_ok'] else 1)
