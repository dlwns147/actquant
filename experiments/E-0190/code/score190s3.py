"""score190s3.py OUT_DIR: stage 3 scorer (plan.md Stage 3, written before any stage 3 accuracy was read). cwd /SSD/actquant_rloop/E-0190, container.
Grades out/s3/{DBQ,DBR}_00..07 (score169), pairs with RSR (=HXR), HX (=HXQ), EE (FP32 decode state, HX prefill) and n-DB7. Failures split: cap / unparseable finish / parsed wrong. Item bootstrap 10,000, rng 0."""
import sys, os, json, subprocess
import numpy as np
od = sys.argv[1]; os.makedirs(od, exist_ok=True); B = '/SSD/actquant_rloop'; S169 = f'{B}/E-0169/p3/score169.py'; CAP = 16384; TK = ('math', 'zebra')
SRC = dict(DBQ=od, DBR=od, RSR=f'{B}/E-0190/results/s2', HX=f'{B}/E-0187/results', EE=f'{B}/E-0187/results')
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16'); P = []
for a in ('DBQ', 'DBR'):
    R = {}
    for b in range(8):
        f = f'out/s3/{a}_{b:02d}.jsonl'; info = json.load(open(f + '.info.json')); assert info['plan'].endswith('/DB7.pt'), info['plan']; w = None
        if a == 'DBR':
            z = np.load(f + '.rsr.npz'); w = dict(zip(z['rids'].tolist(), z['writes'].tolist())); assert float(z['lam']) == 32 and set(z['kind'].tolist()) == {'rsr'}
        else: assert not os.path.exists(f + '.rsr.npz')
        for r in map(json.loads, open(f)):
            assert r['group'] not in R and r['meta']['arm'] == a and r['n_end'] == CAP and r['sched'] == ([[1, ['rsr']]] if w else []), (r['rid'], r['sched'])
            assert w is None or abs(w[r['rid']] - len(r['gen'])) <= 2, r['rid']; R[r['group']] = r
    assert len(R) == 634
    for t in TK:
        fn = f'{od}/rows_{a}_{t}.jsonl'
        with open(fn, 'w') as h:
            for k, r in sorted(R.items()):
                if r['meta']['task'] == t: h.write(json.dumps(dict(model='hybrid', bench=t, task=t, arm=a, seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=len(r['prompt_ids']), n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False))) + '\n')
        P.append(subprocess.Popen([sys.executable, S169, fn, '--task', t, '--out', f'{od}/pu_{a}_{t}.jsonl']))
assert all(p.wait() == 0 for p in P)
sc = {}
for a, d in SRC.items():
    for t in TK:
        for u in map(json.loads, open(f'{d}/pu_{a}_{t}.jsonl')):
            v, c = float(u['value']), float(u['hit_cap']); bad = float(not c and not v and u.get('parsed') is False); sc[a, u['id']] = (100 * v, 100 * c, 100 * bad, 100 * (1 - v - c - bad) if not (v and c) else 0., min(u['n_gen'], CAP), t, u['seed'])
I0 = sorted(k for a, k in sc if a == 'EE'); assert len(I0) == 634 and all(sc[a, k][5:] == sc['EE', k][5:] for a in SRC for k in I0)
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(float(v), 2) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
M = ('acc', 'cap', 'unparsed_finish', 'parsed_wrong', 'len'); o = {}
for n in ('pooled',) + TK:
    I = [k for k in I0 if n in ('pooled', sc['EE', k][5])]; z = {a: np.array([sc[a, k][:5] for k in I], float) for a in SRC}
    C = {'HXR - DBR': z['RSR'] - z['DBR'], 'HXQ - DBQ': z['HX'] - z['DBQ'], 'DBR - DBQ': z['DBR'] - z['DBQ'], 'HXR - HXQ': z['RSR'] - z['HX'], 'DBR - EE': z['DBR'] - z['EE'], 'DBR - HXQ': z['DBR'] - z['HX']}; C['interaction'] = C['HXR - DBR'] - C['HXQ - DBQ']
    o[n] = dict(n=len(I), arms={a: dict(zip(M, z[a].mean(0).round(2).tolist())) for a in SRC}, diff={c: {m: ci(d[:, i]) for i, m in enumerate(M)} for c, d in C.items()})
p = {n: o[n]['diff']['HXR - DBR']['acc'] for n in o}
o['verdict'] = 'PLAN MATTERS' if p['pooled'][1] > 3 else 'DB7+RSR ADOPTED' if p['pooled'][2] < 3 and max(p[t][1] for t in TK) <= 3 else 'UNRESOLVED'
json.dump(o, open(f'{od}/s3.json', 'w'), indent=1); print(json.dumps(o))
