"""E-0013 (rloop iter 26, S7): frozen hash split + panel item rebuild for the six fresh tasks (CPU).
Input: fresh_keys.json (tests/rloop/e0013_fresh_keys.py: the verified-fresh cluster keys, E-0001 v3 inventory logic).
Split: within each task, fresh cluster keys are ordered by sha256('E-0013-split|' + key); the first floor(n/3) keys are panel-eligible,
the remaining n - floor(n/3) >= 2n/3 are RESERVED for the final verdict and never scored here. The panel for any m is the first m
panel-eligible keys in that order (so the m=10 pilot and the m=1 smoke are prefixes of every panel).
Items: each task's whole HELMET 16K pool is loaded exactly as utils/helmet.pred_helmet does (same master mapping, seed 42) but with
max_test_samples = 10**9 (no subsampling). HELMET builds every prompt from the item alone (QA demos seeded by sha256(question), ICL demos and
label map seeded by sha256(text) + seed, json_kv has no demos), so the item is the one any selection would show. One item per cluster: the
first pool row whose cluster key (inventory item_key: family | normalized question) matches.
    python3 -u tests/rloop/e0013_prep.py <fresh_keys.json> <out_dir> [--max_m 100]"""
import os, sys, json, hashlib, random, re, argparse
from types import SimpleNamespace
sys.path.insert(0, '.')
import utils.helmet as UH
import datasets
ap = argparse.ArgumentParser(); ap.add_argument('fresh'); ap.add_argument('out'); ap.add_argument('--max_m', type=int, default=100)
ap.add_argument('--tasks', nargs='+', default=None)   # attempt 3: one task per CPU job (same per-task logic), merged by e0013_prep_merge.py
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
FAMILY = {'kilt_nq': 'nq', 'kilt_triviaqa': 'triviaqa', 'kilt_hotpotqa': 'hotpotqa', 'json_kv': 'jsonkv', 'icl_banking77': 'banking77', 'icl_clinic150': 'clinic150'}
def norm(s):
    s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
def item_key(task, it): return FAMILY[task] + '|' + norm(it.get('question', it.get('query', '')))
def split_hash(k): return hashlib.sha256(('E-0013-split|' + k).encode()).hexdigest()
fresh = json.load(open(a.fresh))
hdata, mm = UH.load_helmet(UH.HELMET_DIR); lk = UH.LENGTH_KEY[16384]
SPLIT, PANEL_ITEMS = {}, {}
RUN = a.tasks or TASKS
for task in RUN:
    keys = sorted(fresh[task], key=split_hash); n = len(keys); ne = n // 3
    SPLIT[task] = dict(n_fresh=n, n_panel_eligible=ne, n_reserved=n - ne, reserved_share=(n - ne) / n,
                       panel_order=keys[:ne], reserved_sha256=hashlib.sha256(json.dumps(sorted(keys[ne:])).encode()).hexdigest())
    want = keys[:min(ne, a.max_m)]
    cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=10 ** 9, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    first = {}
    for it in data['data']:
        k = item_key(task, it)
        if k not in first: first[k] = dict(it)
    miss = [k for k in want if k not in first]
    assert not miss, f'{task}: {len(miss)} panel keys not found in the loaded pool, e.g. {miss[:3]}'
    nf = sum(k in first for k in keys)
    print(f'[prep] {task}: fresh {n}, panel-eligible {ne}, reserved {n - ne} ({100 * (n - ne) / n:.1f}%), pool clusters {len(first)}, '
          f'fresh found in pool {nf}/{n}, saved {len(want)} panel items', flush=True)
    assert nf == n, f'{task}: fresh keys missing from the pool'
    PANEL_ITEMS[task] = [dict(cluster=k, item=first[k]) for k in want]
json.dump(SPLIT, open(os.path.join(a.out, 'split.json'), 'w'), indent=0)
with open(os.path.join(a.out, 'panel_items.jsonl'), 'w') as f:
    for task in RUN:
        for j, r in enumerate(PANEL_ITEMS[task]):
            f.write(json.dumps(dict(task=task, rank=j, cluster=r['cluster'], item=r['item']), default=str) + '\n')
print('[prep] done', flush=True)
