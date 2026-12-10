"""E-0087 items -> results/items/{items,smoke}.json (both models read these). Seed 87087.
MATH: TEST level 3-5, boxed gold, text not in MATH-500 / E-0078 / E-0085, 40. GPQA-Diamond: 40 of 198 (row ids saved), options shuffled with
Random(87000 + row). AIME 2024: all 30. Smoke (never in the full run): 2 MATH TRAIN, 2 other GPQA rows, 2 AIME 2025. idx seeds the samplers."""
import collections, json, os, random, re
from datasets import Dataset, load_dataset
import mathitems as I, mathscore as M
X = '/SSD/actquant_rloop/work/rloop/experiments/'; HF = '/SSD/huggingface/'
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
SUFG = '\nPlease reason step by step, and put the letter of your final answer (A, B, C or D) within \\boxed{}.'
key = lambda t: ''.join(t.split()); rows = []
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'): rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
used = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}; n500 = len(used)
i78 = json.load(open(X + 'E-0078/results/items.json'))['ids']; i85 = [x['idx'] for x in json.load(open(X + 'E-0085/results/items/math.json'))]
used |= {key(rows[i][1]) for i in i78 + i85}
el = [r[0] for r in rows if r[4] in ('Level 3', 'Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in used]
mk = lambda x: dict(id=f'math|{x[0]}', bench='math', idx=x[0], user=x[1] + SUF, gold=x[2], level=x[4], subject=x[3])
math = [mk(rows[i]) for i in sorted(random.Random(87087).sample(el, 40))]
g = Dataset.from_file(HF + 'hf_home/datasets/dakopi___gpqa_diamond/default/0.0.0/a8c65b877e2c481c2ad38a22366068e48f8dbdcd/gpqa_diamond-train.arrow')
def gp(i):
    q, o = g[i]['query'].rsplit('Choices:\n', 1); m = re.fullmatch(r'\s*A: (.*?)\nB: (.*?)\nC: (.*?)\nD: (.*?)\s*', o, re.S); assert m, (i, o)
    p = random.Random(87000 + i).sample(range(4), 4); src = 'ABCD'.index(g[i]['solution'])
    return dict(id=f'gpqa|{i}', bench='gpqa', idx=100000 + i, user=q + 'Choices:\n' + '\n'.join(f'{l}: {m.group(k + 1)}' for l, k in zip('ABCD', p)) + SUFG, gold='ABCD'[p.index(src)],
                level=None, subject=None, source_gold=g[i]['solution'], perm=p)
pool = random.Random(87087).sample(range(len(g)), 42); gpqa = [gp(i) for i in sorted(pool[:40])]
def am(y, pth, base):
    return [dict(id=f'aime{y}|{r["id"]}', bench='aime', idx=base + k, user=r['problem'] + SUF, gold=str(int(r['answer'])), level=None, subject=None) for k, r in enumerate(Dataset.from_file(pth))]
aime = am(2024, HF + 'datasets/HuggingFaceH4___aime_2024/default/0.0.0/2fe88a2f1091d5048c0f36abc874fb997b3dd99a/aime_2024-train.arrow', 200000)
a25 = am(2025, HF + 'datasets/yentinglin___aime_2025/default/0.0.0/6f71d77b0b89b9dabe07ab466c51df33f514df7f/aime_2025-train.arrow', 300000)
D = os.environ['E87'] + '/results/items'; full = math + gpqa + aime
smoke = [dict(x, idx=x['idx'] + 400000) for x in map(mk, I.load(I.dev_ids()[:2]))] + [gp(i) for i in pool[40:]] + a25[:2]
assert len({x['idx'] for x in full}) == len(full) == 110
json.dump(full, open(D + '/items.json', 'w')); json.dump(smoke, open(D + '/smoke.json', 'w'))
info = dict(seed=87087, math_eligible=len(el), math500_texts=n500, gpqa_rows=sorted(pool[:40]), gpqa_smoke_rows=pool[40:], math_levels=collections.Counter(x['level'] for x in math), gpqa_gold=collections.Counter(x['gold'] for x in gpqa),
            gpqa_remaining=len(g) - 40)
json.dump(info, open(D + '/info.json', 'w')); print(info); print(gpqa[0]['user'][-600:], gpqa[0]['gold'], gpqa[0]['source_gold'], gpqa[0]['perm'])
