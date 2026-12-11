"""E-0097 new200: continuation of E-0090 prep90's sampler. Same pool (MATH test, level 3-5, boxed gold), same exclusions as prep90 (MATH-500 texts, E-0078/85/87/89
idx+texts) PLUS E-0090's own 200 (idx + texts) and every E-0094 calibration-candidate problem text; then random.Random(90091).sample(eligible, 200) (prep90: Random(90090),
no stratification, so level mix = the pool's). Item fields, idx, per-item seed (64000+idx, in run96) as in E-0090."""
import collections, json, os, random
import mathitems as I, mathscore as M
from datasets import load_dataset
X = '/SSD/actquant_rloop/work/rloop/experiments/'; D = X + 'E-0097/results/items'; key = lambda t: ''.join(t.split()); rows = []
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
m5 = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}
i78 = json.load(open(X + 'E-0078/results/items.json'))['ids']; i85 = [x['idx'] for x in json.load(open(X + 'E-0085/results/items/math.json'))]
i87 = [x['idx'] for x in json.load(open(X + 'E-0087/results/items/items.json')) if x['bench'] == 'math']
i89 = [x['idx'] for x in json.load(open(X + 'E-0089/results/items/math.json'))]
old = json.load(open(X + 'E-0090/results/items/items.json')); i90 = [x['idx'] for x in old]
cal = {key(x['problem']) for x in json.load(open(X + 'E-0094/results/calib_candidates.json'))['items']}
prev = set(i78 + i85 + i87 + i89 + i90); used = m5 | {key(rows[i][1]) for i in prev} | cal
el = [r[0] for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in used and r[0] not in prev]
mk = lambda x: dict(id=f'math|{x[0]}', bench='math', idx=x[0], user=x[1] + SUF, gold=x[2], level=x[4], subject=x[3])
ids = sorted(random.Random(90091).sample(el, 200)); full = [mk(rows[i]) for i in ids]
assert len({x['idx'] for x in full}) == 200 and not set(ids) & prev and not {key(rows[i][1]) for i in ids} & used
assert all(mk(rows[x['idx']])['user'] == x['user'] for x in old)  # same prompt rule as E-0090
smoke = [dict(x) for x in full[:2]]
json.dump(full, open(f'{D}/new200.json', 'w'))
cnt = lambda L, k: dict(sorted(collections.Counter(x[k] for x in L).items()))
info = dict(seed=90091, eligible=len(el), calib_texts_excluded=len(cal), excluded=dict(math500=len(m5), e78=len(i78), e85=len(i85), e87=len(i87), e89=len(i89), e90=len(i90)),
            new200=dict(levels=cnt(full, 'level'), subjects=cnt(full, 'subject')), e90_200=dict(levels=cnt(old, 'level'), subjects=cnt(old, 'subject')))
json.dump(info, open(f'{D}/new200_info.json', 'w'), indent=1); print(json.dumps(info, indent=1))
