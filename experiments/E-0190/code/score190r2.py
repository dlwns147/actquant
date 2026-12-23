"""score190r2.py OUT_DIR R2: PLAN x KV WIDTH scorer (plan.md line 205), copy of score190s4.py. ARM in F2 F3 RH2, all 8 chunks of out/j/ARM_*.jsonl complete. Grades with score169, pairs with S7K3 = RSR (HX1017 + RSR, KV3), HX, EE. cwd D/E-0190, container.
Failures: cap / unparsed finish / parsed wrong. Item bootstrap 10,000, rng 0. Existing pu files are reused."""
import sys, os, json, subprocess
import numpy as np
od = sys.argv[1]; AR = sys.argv[2:]; os.makedirs(od, exist_ok=True); B = '/SSD/actquant_rloop'; S169 = f'{B}/E-0169/p3/score169.py'; CAP = 16384; TK = ('math', 'zebra')
SRC = {**{a: od for a in AR}, 'RSR': f'{B}/E-0190/results/s2', 'HX': f'{B}/E-0187/results', 'EE': f'{B}/E-0187/results', 'DBR': f'{B}/E-0190/results/s3', 'RH2': f'{B}/E-0190/results/s4'}; KV = {'F2': 'U2', 'F3': 'U3', 'RH2': 'U2', 'R2': 'U2'}
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16'); P = []
for a in AR:
    if all(os.path.exists(f'{od}/pu_{a}_{t}.jsonl') for t in TK): continue
    R = {}
    for b in range(8):
        f = f'out/j/{a}_{b:02d}.jsonl'; log = open(f'logs/r2_c{b:02d}.log' if a == 'R2' else f'logs/j_{a}_{b:02d}.log', errors='replace').read(); assert f'[brj190] KV {KV[a]} ' in log and ('arm fp16' if a[0] == 'F' else 'arm rsr') in log, f
        info = json.load(open(f + '.info.json')); assert a[0] == 'F' or info['plan'].endswith('/DB7.pt' if a == 'R2' else '/HX1017.pt'), info['plan']
        PL = {x['rid']: len(x['prompt_ids']) for x in json.load(open(f'specs/j{a}_{b:02d}.json'))['rows']}     # br184b rows do not store the prompt
        for r in map(json.loads, open(f)): r['n_prompt'] = PL[r['rid']]; assert r['group'] not in R and r['meta']['arm'] == a and r['n_end'] == CAP and (r['kind'] == 'F') == (a[0] == 'F'); R[r['group']] = r
    assert len(R) == 634
    for t in TK:
        fn = f'{od}/rows_{a}_{t}.jsonl'
        with open(fn, 'w') as h:
            for k, r in sorted(R.items()):
                if r['meta']['task'] == t: h.write(json.dumps(dict(model='hybrid', bench=t, task=t, arm=a, seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=r['n_prompt'], n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False))) + '\n')
        P.append(subprocess.Popen([sys.executable, S169, fn, '--task', t, '--out', f'{od}/pu_{a}_{t}.jsonl']))
assert all(p.wait() == 0 for p in P); sc = {}
for a, d in SRC.items():
    for t in TK:
        for u in map(json.loads, open(f'{d}/pu_{a}_{t}.jsonl')):
            v, c = float(u['value']), float(u['hit_cap']); bad = float(not c and not v and u.get('parsed') is False); sc[a, u['id']] = (100 * v, 100 * c, 100 * bad, 100 * max(0., 1 - v - c - bad), min(u['n_gen'], CAP), t, u['seed'])
I0 = sorted(k for a, k in sc if a == 'EE'); assert len(I0) == 634 and all(sc[a, k][5:] == sc['EE', k][5:] for a in SRC for k in I0)
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(float(v), 2) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
M = ('acc', 'cap', 'unparsed_finish', 'parsed_wrong', 'len'); o = {}
for n in ('pooled',) + TK:
    I = [k for k in I0 if n in ('pooled', sc['EE', k][5])]; z = {a: np.array([sc[a, k][:5] for k in I], float) for a in SRC}; C = {f'{a} - RSR(KV3)': z[a] - z['RSR'] for a in AR}
    C['RH2 - R2'] = z['RH2'] - z['R2']; C['RSR - DBR'] = z['RSR'] - z['DBR']; C['R2 - DBR'] = z['R2'] - z['DBR']; C['CHANGE (RH2-R2)-(RSR-DBR)'] = C['RH2 - R2'] - C['RSR - DBR']
    if {'F2', 'F3'} <= set(AR): C['F2 - F3'] = z['F2'] - z['F3']
    if {'F2', 'RH2'} <= set(AR): C['RH2 - F2'] = z['RH2'] - z['F2']
    if {'F2', 'F3', 'RH2'} <= set(AR): C['interaction'] = C['RH2 - F2'] - (z['RSR'] - z['F3'])
    o[n] = dict(n=len(I), arms={a: dict(zip(M, z[a].mean(0).round(2).tolist())) for a in SRC}, diff={c: {m: ci(d[:, i]) for i, m in enumerate(M)} for c, d in C.items()})
json.dump(o, open(f'{od}/r2_{"_".join(AR)}.json', 'w'), indent=1)
for n in o:
    print('##', n, o[n]['n'])
    for a, v in o[n]['arms'].items(): print(a, v)
    for c, v in o[n]['diff'].items(): print(c, v)
