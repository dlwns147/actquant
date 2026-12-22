"""score190s5.py OUT_DIR PLAN CHUNK...: stage 5 arm PLAN on the given chunks (futility: 07 00; verdict: all 8), paired with DBR (DB7+RSR) and RSR (HX1017+RSR) and EE on the same items. cwd D/E-0190, container. Bootstrap 10,000, rng 0."""
import sys, os, json, subprocess
import numpy as np
od, a = sys.argv[1:3]; ch = sys.argv[3:]; os.makedirs(od, exist_ok=True); B = '/SSD/actquant_rloop'; S169 = f'{B}/E-0169/p3/score169.py'; CAP = 16384; TK = ('math', 'zebra'); tag = f'{a}_n{len(ch)}'
SRC = {a: od, 'DBR': f'{B}/E-0190/results/s3', 'RSR': f'{B}/E-0190/results/s2', 'EE': f'{B}/E-0187/results'}
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16'); P = []; R = {}
for b in ch:
    f = f'out/s5/{a}_{b}.jsonl'; info = json.load(open(f + '.info.json')); assert info['plan'].endswith(f'/plans/{a}.pt'), info['plan']; z = np.load(f + '.rsr.npz'); w = dict(zip(z['rids'].tolist(), z['writes'].tolist())); assert float(z['lam']) == 32 and set(z['kind'].tolist()) == {'rsr'}
    for r in map(json.loads, open(f)): assert r['group'] not in R and r['meta']['arm'] == a and r['n_end'] == CAP and abs(w[r['rid']] - len(r['gen'])) <= 2; R[r['group']] = r
for t in TK:
    fn = f'{od}/rows_{tag}_{t}.jsonl'
    with open(fn, 'w') as h:
        for k, r in sorted(R.items()):
            if r['meta']['task'] == t: h.write(json.dumps(dict(model='hybrid', bench=t, task=t, arm=a, seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=len(r['prompt_ids']), n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False))) + '\n')
    P.append(subprocess.Popen([sys.executable, S169, fn, '--task', t, '--out', f'{od}/pu_{tag}_{t}.jsonl']))
assert all(p.wait() == 0 for p in P); sc = {}
for s, d in SRC.items():
    for t in TK:
        for u in map(json.loads, open(f'{d}/pu_{tag if s == a else s}_{t}.jsonl')):
            if u['id'] not in R: continue
            v, c = float(u['value']), float(u['hit_cap']); sc[s, u['id']] = (100 * v, 100 * c, 100 * max(0., 1 - v - c), min(u['n_gen'], CAP), t, u['seed'])
I0 = sorted(R); assert all(sc[s, k][4:] == sc['EE', k][4:] for s in SRC for k in I0)
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(float(v), 2) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
M = ('acc', 'cap', 'finished_wrong', 'len'); o = {}
for n in ('pooled',) + TK:
    I = [k for k in I0 if n in ('pooled', sc['EE', k][4])]
    if not I: continue
    z = {s: np.array([sc[s, k][:4] for k in I], float) for s in SRC}; o[n] = dict(n=len(I), arms={s: dict(zip(M, z[s].mean(0).round(2).tolist())) for s in SRC}, diff={f'{a} - {s}': {m: ci((z[a] - z[s])[:, i]) for i, m in enumerate(M)} for s in ('DBR', 'RSR', 'EE')})
json.dump(o, open(f'{od}/s5_{tag}.json', 'w'), indent=1)
for n in o:
    print('##', n, o[n]['n'])
    for s, v in o[n]['arms'].items(): print(s, v)
    for c, v in o[n]['diff'].items(): print(c, v)
