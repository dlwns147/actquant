"""E-0089 items -> results/items/{math,smoke}.json. MATH TEST, level 3-5, boxed gold, text not in MATH-500 / E-0078 / E-0085 / E-0087,
random.Random(89089).sample(.., 200). Smoke (never in the full run): 3 MATH TRAIN dev items (E-0074 dev_ids[10:13]), idx + 500000.
idx seeds the per-item sampler stream (shared by every arm)."""
import collections, json, os, random
import mathitems as I, mathscore as M
from datasets import load_dataset
X = '/SSD/actquant_rloop/work/rloop/experiments/'; D = os.environ['E89'] + '/results/items'; key = lambda t: ''.join(t.split()); rows = []
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
m5 = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}
i78 = json.load(open(X + 'E-0078/results/items.json'))['ids']; i85 = [x['idx'] for x in json.load(open(X + 'E-0085/results/items/math.json'))]
i87 = [x['idx'] for x in json.load(open(X + 'E-0087/results/items/items.json')) if x['bench'] == 'math']
used = m5 | {key(rows[i][1]) for i in i78 + i85 + i87}; prev = set(i78 + i85 + i87)
el = [r[0] for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in used and r[0] not in prev]
mk = lambda x: dict(id=f'math|{x[0]}', task='math', idx=x[0], problem=x[1], gold=x[2], subject=x[3], level=x[4])
ids = sorted(random.Random(89089).sample(el, 200)); full = [mk(rows[i]) for i in ids]
smoke = [dict(mk(x), id=f'smoke|{x[0]}', idx=x[0] + 500000) for x in I.load(I.dev_ids()[10:13])]
assert len({x['idx'] for x in full}) == 200 and not set(ids) & prev
json.dump(full, open(f'{D}/math.json', 'w')); json.dump(smoke, open(f'{D}/smoke.json', 'w'))
info = dict(seed=89089, math_test=len(rows), eligible=len(el), excluded=dict(math500_texts=len(m5), e78=len(i78), e85=len(i85), e87=len(i87)),
            levels=collections.Counter(x['level'] for x in full), subjects=collections.Counter(x['subject'] for x in full), smoke_ids=[x['id'] for x in smoke])
json.dump(info, open(f'{D}/info.json', 'w'), indent=1); print(info)
