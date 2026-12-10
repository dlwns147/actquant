"""E-0090 items -> results/items/{items,smoke}.json. MATH TEST level 3-5, boxed gold, text not in MATH-500 and index/text not in
E-0078 / E-0085 / E-0087 / E-0089; random.Random(90090).sample(.., 200). Prompt = E-0087's (problem + SUF). Smoke (never in the
full run): 2 MATH TRAIN dev items (E-0074 dev_ids[13:15]), idx + 600000. idx seeds the per-item sampler stream (shared by arms)."""
import collections, json, os, random
import mathitems as I, mathscore as M
from datasets import load_dataset
X = '/SSD/actquant_rloop/work/rloop/experiments/'; D = os.environ['E90'] + '/results/items'; key = lambda t: ''.join(t.split()); rows = []
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
m5 = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}
i78 = json.load(open(X + 'E-0078/results/items.json'))['ids']; i85 = [x['idx'] for x in json.load(open(X + 'E-0085/results/items/math.json'))]
i87 = [x['idx'] for x in json.load(open(X + 'E-0087/results/items/items.json')) if x['bench'] == 'math']
i89 = [x['idx'] for x in json.load(open(X + 'E-0089/results/items/math.json'))]
prev = set(i78 + i85 + i87 + i89); used = m5 | {key(rows[i][1]) for i in prev}
el = [r[0] for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in used and r[0] not in prev]
mk = lambda x: dict(id=f'math|{x[0]}', bench='math', idx=x[0], user=x[1] + SUF, gold=x[2], level=x[4], subject=x[3])
ids = sorted(random.Random(90090).sample(el, 200)); full = [mk(rows[i]) for i in ids]
smoke = [dict(mk(x), id=f'smoke|{x[0]}', idx=x[0] + 600000) for x in I.load(I.dev_ids()[13:15])]
assert len({x['idx'] for x in full}) == 200 and not set(ids) & prev and not {key(rows[i][1]) for i in ids} & used
json.dump(full, open(f'{D}/items.json', 'w')); json.dump(smoke, open(f'{D}/smoke.json', 'w'))
info = dict(seed=90090, math_test=len(rows), eligible=len(el), excluded=dict(math500_texts=len(m5), e78=len(i78), e85=len(i85), e87=len(i87), e89=len(i89)),
            levels=collections.Counter(x['level'] for x in full), subjects=collections.Counter(x['subject'] for x in full), smoke_ids=[x['id'] for x in smoke])
json.dump(info, open(f'{D}/info.json', 'w'), indent=1); print(info)
