"""E-0119 held-out MATH pool (rule fixed before any measurement; prereg 'Pilot (frozen)').
Held-out = hendrycks_math TEST rows (prep111 row order over mathitems.SUBJ = idx; boxed gold present; ALL levels) MINUS Suite v1 MATH
(E-0100 short200 + E-0090 items + E-0097 new200, by idx and by problem text) MINUS E-0111 pool111_math (by idx and text).
Prompt = problem + SUF (E-0097 / E-0111 rule). Output: <out>/held119.json (item list, run111b format) + held119_info.json.
usage: python prep119.py <out_dir>"""
import collections, json, os, sys
import mathitems as I, mathscore as M
from datasets import load_dataset
OUT = sys.argv[1]; X = '/SSD/actquant_rloop/work/rloop/experiments/'
key = lambda t: ''.join(t.split())
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
rows = []
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
s200 = json.load(open('/SSD/actquant_rloop/E-0100/short200.json')); i100 = {x['idx'] for x in s200}
i90 = {x['idx'] for x in json.load(open(X + 'E-0090/results/items/items.json')) if x.get('bench', 'math') == 'math'}
i97 = {x['idx'] for x in json.load(open(X + 'E-0097/results/items/new200.json'))}
pm = json.load(open('/SSD/actquant_rloop/E-0111/items/pool111_math.json')); ipm = {x['idx'] for x in pm}
suite = i100 | i90 | i97
ex_idx = suite | ipm
ex_txt = {key(rows[i][1]) for i in ex_idx if i < len(rows)} | {key(x['user'].replace(SUF, '')) for x in pm}
held = [r for r in rows if r[2] is not None and r[0] not in ex_idx and key(r[1]) not in ex_txt]
mk = lambda x: dict(id=f'math|{x[0]}', bench='math', idx=x[0], user=x[1] + SUF, gold=x[2], level=x[4], subject=x[3])
items = [mk(r) for r in held]
os.makedirs(OUT, exist_ok=True)
json.dump(items, open(f'{OUT}/held119.json', 'w'))
cnt = lambda L, f: dict(sorted(collections.Counter(f(x) for x in L).items()))
info = dict(test_rows=len(rows), boxed=sum(r[2] is not None for r in rows), suite_v1=dict(short200=len(i100), e90=len(i90), new200=len(i97), union=len(suite)),
            pool111_math=len(ipm), held_out=len(items), levels=cnt(items, lambda x: x['level']))
json.dump(info, open(f'{OUT}/held119_info.json', 'w'), indent=1); print(json.dumps(info))
