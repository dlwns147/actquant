"""E-0128 p43 (gs15 aqrl_main, cwd E-0128, E-0067 env python, CPU): HUMAN-written MATH calibration text = MATH-train reference solutions (problem + solution), packed to 32 x 2048 tokens.
Pool = E-0118 screen118 mathtrain items (maps to EleutherAI/hendrycks_math train via id mathtrain|<subject>|<row>), minus every id AND problem text in E-0132/E-0137 items, pilot118 (same exclusion as p35_items; p12/p26/e137/pilot118 never used).
Seeded shuffle (seed 43). Rows: raw text 'problem\\n\\nsolution' pieces joined by '\\n\\n\\n', no chat template, tokenised, packed greedily (a piece is appended whole until the row reaches 2048 tokens, last piece truncated). Writes p43/calib_mh_ids.pt [32,2048], p43/corpus_mh_stats.json."""
import json, glob, random, os, torch
from datasets import load_dataset
from transformers import AutoTokenizer
X = '/SSD/actquant_rloop'; L = 2048; os.makedirs('p43', exist_ok=True)
ex_id, ex_tx = set(), set()
def walk(o):
    if isinstance(o, dict):
        if 'id' in o: ex_id.add(str(o['id']))
        for k in ('user', 'problem', 'question'):
            if isinstance(o.get(k), str): ex_tx.add(o[k].strip())
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
fs = glob.glob(f'{X}/E-0132/items/*.json') + glob.glob(f'{X}/E-0137/items/*.json') + glob.glob(f'{X}/E-0118/items/pilot118*.json')
for f in fs: walk(json.load(open(f)))
pool = []
for f in sorted(glob.glob(f'{X}/E-0118/items/screen118_*.json')): pool += json.load(open(f))
pool = [x for x in pool if x['id'].startswith('mathtrain|')]; n0 = len(pool)
pool = [x for x in pool if x['id'] not in ex_id and x['user'].strip() not in ex_tx]
random.Random(43).shuffle(pool)
DS = {}
def get(sub, i):
    if sub not in DS: DS[sub] = load_dataset('EleutherAI/hendrycks_math', sub, split='train')
    return DS[sub][int(i)]
tok = AutoTokenizer.from_pretrained(f'{X}/models/Qwen/Qwen3.5-4B')
rows, used, k = [], [], 0
while len(rows) < 32:
    cur = []
    while len(cur) < L:
        x = pool[k]; k += 1; _, sub, i = x['id'].split('|'); r = get(sub, i)
        assert x['user'].startswith(r['problem'].strip()[:60]), x['id']
        assert r['problem'].strip() not in ex_tx
        cur += tok(r['problem'].strip() + '\n\n' + r['solution'].strip() + '\n\n\n', add_special_tokens=False).input_ids; used.append(x['id'])
    rows.append(cur[:L])
torch.save(torch.tensor(rows), 'p43/calib_mh_ids.pt')
st = dict(n_excluded_ids=len(ex_id), n_excluded_texts=len(ex_tx), pool0=n0, pool=len(pool), n_items_used=k, used=used)
json.dump(st, open('p43/corpus_mh_stats.json', 'w')); print(json.dumps({a: b for a, b in st.items() if a != 'used'}))
