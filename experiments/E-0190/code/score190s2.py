"""score190s2.py RESULTS_DIR ARM...: stage 2 scorer (plan.md, written before any output). cwd /SSD/actquant_rloop/E-0190, container. Grades out/s2/ARM_00..07 with score169 (as score189), pairs with pu_{HX,EE}
of E-0187. Item bootstrap 10,000, rng 0."""
import sys, os, json, glob, subprocess
import numpy as np
od = sys.argv[1]; AR = sys.argv[2:]; S169 = '/SSD/actquant_rloop/E-0169/p3/score169.py'; CAP = 16384; E7 = '/SSD/actquant_rloop/E-0187/results'
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); act = dict(RSR='rsr', BDR='bdr')
for a in AR:
    R = {}; W = {}
    for f in [f'out/s2/{a}_{b:02d}.jsonl' for b in range(8)]:
        L = [json.loads(x) for x in open(f)]; z = np.load(f + '.rsr.npz'); w = dict(zip(z['rids'].tolist(), z['writes'].tolist())); assert float(z['lam']) == 32 and set(z['kind'].tolist()) == {act[a]}
        for r in L: assert r['group'] not in R and r['meta']['arm'] == a and r['sched'] == [[1, [act[a]]]] and r['n_end'] == CAP and abs(w[r['rid']] - len(r['gen'])) <= 2, (r['rid'], w[r['rid']], len(r['gen'])); R[r['group']] = r
    assert len(R) == 634
    for task in ('math', 'zebra'):
        L = [dict(model='hybrid', bench=task, task=task, arm=a, seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=len(r['prompt_ids']), n_tokens=len(r['gen']), n_gen=len(r['gen']),
                  text=T.decode(r['gen'], skip_special_tokens=False)) for k, r in sorted(R.items()) if r['meta']['task'] == task]
        fn = f'{od}/rows_{a}_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); subprocess.run([sys.executable, S169, fn, '--task', task, '--out', f'{od}/pu_{a}_{task}.jsonl'], check=True)
ALL = AR + ['HX', 'EE']; sc = {(a, u['id']): (float(u['value']), float(u['hit_cap']), min(u['n_gen'], CAP), task, u['seed']) for a in ALL for task in ('math', 'zebra') for u in map(json.loads, open(f"{od if a in AR else E7}/pu_{a}_{task}.jsonl"))}
I0 = sorted(k for a, k in sc if a == 'EE'); assert len(I0) == 634 and all(sc[a, k][3:] == sc['EE', k][3:] for a in ALL for k in I0)
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(float(v), 2) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
M = ('acc', 'cap', 'finished_wrong', 'len'); o = {}; P = [(a, b) for a in AR for b in ('HX', 'EE')] + ([('RSR', 'BDR')] if set(AR) >= {'RSR', 'BDR'} else [])
for n in ('pooled', 'math', 'zebra'):
    I = [k for k in I0 if n in ('pooled', sc['EE', k][3])]; z = {}
    for a in ALL: v = np.array([sc[a, k][:3] for k in I], float); z[a] = np.stack([v[:, 0] * 100, v[:, 1] * 100, (1 - v[:, 0] - v[:, 1]) * 100, v[:, 2]], 1)
    o[n] = dict(n=len(I), arms={a: dict(zip(M, z[a].mean(0).round(2).tolist())) for a in ALL}, diff={f'{a} - {b}': {m: ci((z[a] - z[b])[:, i]) for i, m in enumerate(M)} for a, b in P})
if 'RSR' in AR: p = {n: o[n]['diff']['RSR - HX']['acc'] for n in ('pooled', 'math', 'zebra')}; o['verdict'] = 'LOSS' if p['pooled'][2] < 0 else 'WIN' if p['pooled'][1] > 0 and p['math'][2] >= 0 and p['zebra'][2] >= 0 else 'UNRESOLVED'
json.dump(o, open(f'{od}/s2.json', 'w'), indent=1); print(json.dumps(o))
