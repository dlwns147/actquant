"""scoreex187.py RESULTS_DIR : step4_exact.md scorer (written before any full EE output was read). Grades out/ex/ex_0?.jsonl (EE) with score169 as
score187fresh does, joins pu_{HX,Q9}_{task}.jsonl of r32 by item, paired bootstrap 10,000 (rng 0). Run in the container (cwd E-0187)."""
import sys, os, json, glob, subprocess
import numpy as np
sys.path.insert(0, 'code'); import score187fresh as S
A = [a for a in open('code/score187fresh.py').read().split("'") if 'score169' in a and a.endswith('.py')]; od = sys.argv[1]; S169 = A[0]
from transformers import AutoTokenizer
TK = [a for a in open('code/score187fresh.py').read().split("'") if 'Qwen3.5-4B' in a][0]; T = AutoTokenizer.from_pretrained(TK)
R = {}
for f in sorted(glob.glob('out/ex/ex_0?.jsonl')):
    for r in map(json.loads, open(f)): assert r['group'] not in R; R[r['group']] = r
assert len(R) == 634, len(R)
sc = {}
for task in ('math', 'zebra'):
    L = [dict(model='hybrid', bench=task, task=task, arm='EE', seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'],
              prompt_len=len(r['prompt_ids']), n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False)) for k, r in sorted(R.items()) if r['meta']['task'] == task]
    fn = f'{od}/rows_EE_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); subprocess.run([sys.executable, S169, fn, '--task', task, '--out', f'{od}/pu_EE_{task}.jsonl'], check=True)
    for a in ('HX', 'Q9', 'EE'):
        for u in map(json.loads, open(f'{od}/pu_{a}_{task}.jsonl')): sc[a, u['id']] = (float(u['value']), float(u['hit_cap']), u['n_gen'], task, u['seed'])
for k in R: assert sc['EE', k][4] == sc['HX', k][4] == sc['Q9', k][4]
out = {}
for name in ('pooled', 'math', 'zebra'):
    ids = [k for k in sorted(R) if name in ('pooled', sc['EE', k][3])]; v = {a: np.array([sc[a, k][:3] for k in ids]) for a in ('HX', 'Q9', 'EE')}; o = dict(n=len(ids))
    for a in v: o[a] = dict(acc=v[a][:, 0].mean() * 100, cap=v[a][:, 1].mean() * 100, finished_wrong=(1 - v[a][:, 0] - v[a][:, 1]).mean() * 100, median_len=float(np.median(v[a][:, 2])))
    for a, b in (('Q9', 'EE'), ('HX', 'EE'), ('Q9', 'HX')):
        o[f'{a}-{b}'] = dict(acc=S.ci(v[a][:, 0] - v[b][:, 0]), cap=S.ci(v[a][:, 1] - v[b][:, 1]), cap_only=[int(((v[a][:, 1] > v[b][:, 1])).sum()), int((v[a][:, 1] < v[b][:, 1]).sum())])
    out[name] = o
q, h = out['pooled']['Q9-EE']['cap'], out['pooled']['HX-EE']['cap']
out['reading'] = 'Q9_ADDS_CAPS' if q['lo'] > 0 else ('FIDELITY_EXPLAINS_CAPS' if q['lo'] <= 0 <= q['hi'] and h['hi'] < 0 else 'UNRESOLVED')
json.dump(out, open(f'{od}/exact_fresh.json', 'w'), indent=1); print(json.dumps(out, indent=1))
