"""E-0060 step 1b (CPU): rebuild the FP16 stored items (E-0053 copy of the A100 'm_helmet50_a100' run, rows i = 0..49 per ICL task).
build_inputs.py assumed HELMET-200 rows 0..49 (e0013_score2 --replay selection): 0/50 hashes matched, so that run drew its own 50 rows.
The stored run is utils/helmet.pred_helmet(max_test_samples=S, rows_per_task=R): load_data with max_test_samples S (seed 42), then, if
len > R, rows j * b + j % b with b = len // R. Candidates tried in this fixed order, the FIRST with 50/50 input_sha256 equal on BOTH
tasks is used (no partial match is accepted): (S=50, R=0), (S=None -> task default, R=50), (S=200, R=50), (S=100, R=50), (S=500, R=50).
Prompt per row = _tokenize(item, data(task, S), ...) as pred_helmet; also checked with templates from load(task, 1) (how e0013_score2's
panel mode builds it). Writes <asset>/panel_fp16.jsonl (rank = i) and results/sanity/prompt_check_fp16.json.
    cd <tf5 tree> && python3 -u fp16_items.py <asset dir>"""
import hashlib, json, os, random, sys
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0060'; F16 = '/SSD/actquant_rloop/E-0053/a100/fp16_50'; ASSET = sys.argv[1]
import utils.helmet as UH
UH.HELMET_DIR = os.environ.get('E0060_HELMET_DIR', '/SSD/actquant_rloop/E-0038/HELMET')
import datasets
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[16384]; TASKS16 = ['icl_banking77', 'icl_clinic150']
def load(task, S):
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S or n_default, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, int(c['generation_max_length'])
def phash(item, data, gen): return hashlib.sha256(UH._tokenize(dict(item), data, tok, 16384, gen).input_ids.numpy().tobytes()).hexdigest()
ST = {t: [json.loads(x) for x in open(f'{F16}/{t}.jsonl')] for t in TASKS16}
REP = dict(tried=[]); chosen = None
for S, R in [(50, 0), (None, 50), (200, 50), (100, 50), (500, 50)]:
    res = {}; items_t = {}
    for t in TASKS16:
        data, gen = load(t, S); items = data['data']
        if R and len(items) > R:
            b = len(items) // R; sel = [j * b + j % b for j in range(R)]; items = items.select(sel) if hasattr(items, 'select') else [items[j] for j in sel]
        n_eq = sum(i < len(items) and phash(items[i], data, gen) == r['input_sha256'] for i, r in enumerate(ST[t]))
        res[t] = dict(n_pool=len(data['data']), n_rows=len(items), hash_equal=int(n_eq)); items_t[t] = (items, gen)
    REP['tried'].append(dict(S=S, R=R, result=res)); print('[fp16]', S, R, json.dumps(res), flush=True)
    if all(v['hash_equal'] == 50 for v in res.values()): chosen = (S, R, items_t); break
if chosen:
    S, R, items_t = chosen; REP['chosen'] = dict(S=S, R=R); REP['hash_equal_with_S1_templates'] = {}
    with open(f'{ASSET}/panel_fp16.jsonl', 'w') as fo:
        for t in TASKS16:
            d1, g1 = load(t, 1); items, gen = items_t[t]
            REP['hash_equal_with_S1_templates'][t] = sum(phash(items[i], d1, g1) == r['input_sha256'] for i, r in enumerate(ST[t]))
            for i, r in enumerate(ST[t]):
                fo.write(json.dumps(dict(task=t, rank=i, cluster=f'h50:{i}', item=dict(items[i])), default=str) + '\n')
    REP['panel_sha256'] = hashlib.sha256(open(f'{ASSET}/panel_fp16.jsonl', 'rb').read()).hexdigest()
REP['all_ok'] = bool(chosen) and all(v == 50 for v in REP.get('hash_equal_with_S1_templates', {}).values())
json.dump(REP, open(f'{E}/results/sanity/prompt_check_fp16.json', 'w'), indent=1)
print('[fp16]', 'ALL_OK' if REP['all_ok'] else 'NOT_OK', json.dumps({k: v for k, v in REP.items() if k != 'tried'}), flush=True)
sys.exit(0 if REP['all_ok'] else 1)
