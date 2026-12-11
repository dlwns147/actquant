"""E-0097 exec_3: calib48 = 48 MATH-train items, level 3-5, boxed gold, disjoint (whitespace-stripped problem text) from MATH-500, E-0090's 200, new200 and E-0094's 48 calibration
candidates. random.Random(97003).sample(eligible, 48). idx = 100000 + row index in the concatenated train rows (so the per-item seed 64000+idx never meets a test item's)."""
import collections, json, random
import mathitems as I, mathscore as M
from datasets import load_dataset
X = '/SSD/actquant_rloop/work/rloop/experiments/'; key = lambda t: ''.join(t.split())
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'; rows = []
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='train'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
m5 = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}
e90 = {key(x['user'][:-len(SUF)]) for x in json.load(open(X + 'E-0090/results/items/items.json'))}
n200 = {key(x['user'][:-len(SUF)]) for x in json.load(open(X + 'E-0097/results/items/new200.json'))}
c94 = {key(x['problem']) for x in json.load(open(X + 'E-0094/results/calib_candidates.json'))['items']}
used = m5 | e90 | n200 | c94
el = [r for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in used]
pick = random.Random(97003).sample(el, 48); pick.sort(key=lambda r: r[0])
full = [dict(id=f'mathtrain|{r[0]}', bench='math', idx=100000 + r[0], user=r[1] + SUF, gold=r[2], level=r[4], subject=r[3]) for r in pick]
assert len({x['id'] for x in full}) == 48 and not {key(r[1]) for r in pick} & used
cnt = lambda k: dict(sorted(collections.Counter(x[k] for x in full).items()))
info = dict(seed=97003, train_rows=len(rows), eligible=len(el), excluded=dict(math500=len(m5), e90=len(e90), new200=len(n200), e94calib=len(c94)), levels=cnt('level'), subjects=cnt('subject'),
            overlap_check={k: sum(key(r[1]) in s for r in pick) for k, s in dict(math500=m5, e90=e90, new200=n200, e94calib=c94).items()})
D = X + 'E-0097/results/items'; json.dump(full, open(f'{D}/calib48.json', 'w')); json.dump(info, open(f'{D}/calib48_info.json', 'w'), indent=1); print(json.dumps(info, indent=1))
