"""E-0113 items from MATH TRAIN (EleutherAI/hendrycks_math train split, /SSD/huggingface/datasets): disjoint from every E-0111 item (test split;
also checked by problem text against E-0111 pool111_math / short200 / e90). Prompt = problem + E-0100 suffix; gold = last \\boxed{} of the solution.
  calib113.json   60 items Level 4-5 (calibration set; NOT run in exec_1)
  smoke113.json    2 items Level 5 (smoke (b)), disjoint from calib
  thr113.json    128 items Level 3-5 (throughput smoke (c)), disjoint from both
idx = 200000 + position in the shuffled pool (seed 113) -> sampler seeds never collide with test items."""
import glob, json, random, sys
import pyarrow as pa
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; d = 1; o = j
    while j < len(s) and d:
        d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[o:j - 1] if d == 0 else None
rows = []
for f in sorted(glob.glob('/SSD/huggingface/datasets/EleutherAI___hendrycks_math/*/0.0.0/*/hendrycks_math-train.arrow')):
    sub = f.split('/')[-4]
    t = pa.ipc.open_stream(open(f, 'rb')).read_all().to_pylist()
    for i, r in enumerate(t): rows.append(dict(sub=sub, i=i, problem=r['problem'], level=r['level'], gold=boxed(r['solution'])))
X = '/SSD/actquant_rloop'
used = set()
for fi in (f'{X}/E-0111/items/pool111_math.json', f'{X}/E-0100/short200.json', f'{X}/work/rloop/experiments/E-0090/results/items/items.json'):
    for x in json.load(open(fi)): used.add(x['user'].replace(SUF, '').strip())
el = [r for r in rows if r['gold'] and r['problem'].strip() not in used]
random.Random(113).shuffle(el)
def mk(r, n): return dict(id=f"mathtrain|{r['sub']}|{r['i']}", bench='math_train', idx=200000 + n, user=r['problem'] + SUF, gold=r['gold'], level=r['level'], subject=r['sub'])
L45 = [(n, r) for n, r in enumerate(el) if r['level'] in ('Level 4', 'Level 5')]
calib = [mk(r, n) for n, r in L45[:60]]
smoke = [mk(r, n) for n, r in L45[60:] if r['level'] == 'Level 5'][:2]
taken = {x['id'] for x in calib + smoke}
thr = [mk(r, n) for n, r in enumerate(el) if r['level'] in ('Level 3', 'Level 4', 'Level 5') and mk(r, n)['id'] not in taken][:128]
out = sys.argv[1]
for n, v in (('calib113', calib), ('smoke113', smoke), ('thr113', thr)): json.dump(v, open(f'{out}/{n}.json', 'w'), indent=0)
print(len(rows), 'train rows;', len(el), 'eligible; calib', len(calib), {l: sum(x['level'] == l for x in calib) for l in ('Level 4', 'Level 5')}, 'smoke', [x['id'] for x in smoke], 'thr', len(thr))
