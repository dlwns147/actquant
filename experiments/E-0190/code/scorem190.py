"""scorem190.py: stage 4 replicate (plan.md): 88 MATH items, two NEW seeds, arms EE RSR DBR F3 (F2 RH2 when present). Values from E-0169 score169; item-clustered bootstrap 10,000 rng 0. container, cwd D/E-0190; results/m/"""
import json, os, subprocess, sys
import numpy as np
from transformers import AutoTokenizer
B = '/SSD/actquant_rloop'; od = 'results/m'; os.makedirs(od, exist_ok=True); T = AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16'); A = ['EE', 'RSR', 'DBR', 'F3'] + (['F2', 'RH2'] if all(os.path.exists(f'out/m/{a}_{k}.jsonl.info.json') for a in ('F2', 'RH2') for k in (1, 2)) else []); P = []
for a in A:
    for k in (1, 2):
        fn = f'{od}/rows_{a}_{k}.jsonl'; R = [json.loads(l) for l in open(f'out/m/{a}_{k}.jsonl')]; assert len(R) == 88 and all(r['meta']['arm'] == a and r['meta']['rep'] == k and r['n_end'] == 16384 for r in R), (a, k)
        N = {x['rid']: len(x['prompt_ids']) for x in json.load(open(f'specs/m{a}_{k}.json'))['rows']}
        with open(fn, 'w') as h:
            for r in R: h.write(json.dumps(dict(model='hybrid', bench='math', task='math', arm=a, seed=r['seed'], id=r['group'], idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=N[r['rid']], n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False))) + '\n')
        P.append(subprocess.Popen([sys.executable, f'{B}/E-0169/p3/score169.py', fn, '--task', 'math', '--out', f'{od}/pu_{a}_{k}.jsonl']))
assert all(p.wait() == 0 for p in P)
old = dict(EE=f'{B}/E-0187/results/pu_EE_math.jsonl', RSR='results/s2/pu_RSR_math.jsonl', DBR='results/s3/pu_DBR_math.jsonl', F3='results/s4/pu_F3_math.jsonl', F2='results/s4/pu_F2_math.jsonl', RH2='results/s4/pu_RH2_math.jsonl')
L = lambda f: {u['idx']: (100 * float(u['value']), 100 * float(u['hit_cap']), min(u['n_gen'], 16384)) for u in map(json.loads, open(f))}
S = {a: [L(old[a])] + [L(f'{od}/pu_{a}_{k}.jsonl') for k in (1, 2)] for a in A}; I = sorted(S['EE'][0]); assert len(I) == 88
M = {a: np.array([[s[i] for i in I] for s in S[a]]) for a in A}; ix = np.random.default_rng(0).integers(0, 88, (10000, 88))
def ci(d): b = d[ix].mean(1); return [round(float(v), 1) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
o = {a: dict(acc_by_seed=M[a][:, :, 0].mean(1).round(1).tolist(), new_cap=round(float(M[a][1:, :, 1].mean()), 1), new_len=round(float(M[a][1:, :, 2].mean()))) for a in A}
pr = [('F3', 'EE'), ('RSR', 'EE'), ('RSR', 'DBR'), ('RSR', 'F3'), ('DBR', 'EE')] + ([('F2', 'F3'), ('RH2', 'RSR'), ('RH2', 'F2')] if 'F2' in A else [])
for a, b in pr: o[f'{a} - {b}'] = dict(new_acc=ci((M[a] - M[b])[1:, :, 0].mean(0)), all3_acc=ci((M[a] - M[b])[:, :, 0].mean(0)), new_cap=ci((M[a] - M[b])[1:, :, 1].mean(0)), new_len=ci((M[a] - M[b])[1:, :, 2].mean(0)))
if 'F2' in A: o['interaction (RH2-RSR)-(F2-F3)'] = dict(new_acc=ci((M['RH2'] - M['RSR'] - M['F2'] + M['F3'])[1:, :, 0].mean(0)), all3_acc=ci((M['RH2'] - M['RSR'] - M['F2'] + M['F3'])[:, :, 0].mean(0)))
json.dump(o, open(f'{od}/m_{len(A)}arms.json', 'w'), indent=1)
for k, v in o.items(): print(k, v)
