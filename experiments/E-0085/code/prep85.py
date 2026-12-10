"""E-0085 items -> results/items/{math,vt,json_kv}.json and smoke_*.json. MATH: E-0078's rule (TEST, level 4-5, boxed gold, not in
MATH-500), minus E-0078's 120, random.Random(85085).sample(.., 100). Long: E-0083's generators at 32K, seeds 85020 / 85050 (E-0083: 83xxx)."""
import json, os, random
import mathitems as I, mathscore as M, tasks85 as T
from datasets import load_dataset
from transformers import AutoTokenizer
E = os.environ['E85']; D = f'{E}/results/items'; key = lambda t: ''.join(t.split())
rows = []
for s in I.SUBJ:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='test'):
        rows.append((len(rows), r['problem'], M.last_boxed(r['solution']), s, r['level']))
m5 = {key(r['problem']) for r in load_dataset('HuggingFaceH4/MATH-500', split='test')}
e78 = set(json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0078/results/items.json'))['ids'])
t78 = {key(rows[i][1]) for i in e78}
el = [r[0] for r in rows if r[4] in ('Level 4', 'Level 5') and r[2] is not None and key(r[1]) not in m5 and r[0] not in e78 and key(r[1]) not in t78]
ids = sorted(random.Random(85085).sample(el, 100))
mk = lambda x: dict(id=f'math|{x[0]}', task='math', idx=x[0], problem=x[1], gold=x[2], subject=x[3], level=x[4])
json.dump([mk(rows[i]) for i in ids], open(f'{D}/math.json', 'w'))
json.dump([mk(x) for x in I.load(I.dev_ids()[:2])], open(f'{D}/smoke_math.json', 'w'))
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
info = dict(math_test=len(rows), math500_matched=len({key(r[1]) for r in rows} & m5), eligible=len(el))
for t, sd in (('vt', 85020), ('json_kv', 85050)):
    for nm, n, s in ((t, 50, sd), (f'smoke_{t}', 2, sd + 5000)):
        its = T.build(t, 32768, n, tok, s); json.dump(its, open(f'{D}/{nm}.json', 'w'))
        info[nm] = [len(its), min(T.ntok(tok, x['u']) for x in its), max(T.ntok(tok, x['u']) for x in its)]
json.dump(info, open(f'{D}/info.json', 'w')); print(info)
