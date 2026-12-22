"""score189.py RESULTS_DIR (cwd E-0189, container, CPU): plan.md scorer, written before any output. Grades out/<ARM>_0?.jsonl with score169; HX (HX1017 + quad) and EE (exact)
rows are the E-0187 files pu_{HX,EE}_{task}.jsonl copied into RESULTS_DIR. Paired item bootstrap 10,000 (rng 0)."""
import sys, os, json, glob, subprocess
import numpy as np
od = sys.argv[1]; S169 = '/SSD/actquant_rloop/E-0169/p3/score169.py'; CAP = 16384; ARMS = ['n-G7', 'n-G7M3', 'n-DPM4', 'n-DB7', 'n-F3', 'q-G7M3']
new = [a for a in ARMS if not os.path.exists(f'{od}/pu_{a}_zebra.jsonl')]
if new:
    from transformers import AutoTokenizer
    T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
for a in new:
    R = {}
    for f in sorted(glob.glob(f'out/{a}_0?.jsonl')):
        info = json.load(open(f + '.info.json')); assert info['plan'].endswith('/' + a[2:] + '.pt'), (f, info['plan'])
        for r in map(json.loads, open(f)): assert r['group'] not in R and r['meta']['arm'] == a[2:]; R[r['group']] = r
    assert len(R) == 634, (a, len(R))
    for task in ('math', 'zebra'):
        L = [dict(model='hybrid', bench=task, task=task, arm=a, seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=len(r['prompt_ids']),
                  n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False)) for k, r in sorted(R.items()) if r['meta']['task'] == task]
        fn = f'{od}/rows_{a}_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); subprocess.run([sys.executable, S169, fn, '--task', task, '--out', f'{od}/pu_{a}_{task}.jsonl'], check=True)
ALL = ARMS + ['HX', 'EE']
sc = {(a, u['id']): (float(u['value']), float(u['hit_cap']), min(u['n_gen'], CAP), task, u['seed']) for a in ALL for task in ('math', 'zebra') for u in map(json.loads, open(f'{od}/pu_{a}_{task}.jsonl'))}
ids0 = sorted(k for a, k in sc if a == 'EE'); assert len(ids0) == 634 and all(sc[a, k][4] == sc['EE', k][4] for a in ALL for k in ids0)
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return dict(m=round(float(d.mean()), 2), lo=round(float(np.percentile(b, 2.5)), 2), hi=round(float(np.percentile(b, 97.5)), 2))
CON = dict(RESERVE=lambda z: z['n-DB7'] - z['n-F3'], DOMF=lambda z: z['n-DB7'] - 2 * z['n-F3'] + z['n-G7'], DOM=lambda z: z['n-DB7'] - 2 * z['n-G7M3'] + z['n-G7'], width_fixed_pivots=lambda z: z['n-F3'] - z['n-G7'], reselection=lambda z: z['n-G7M3'] - z['n-F3'], MENU=lambda z: z['n-G7M3'] - z['n-G7'], FP16=lambda z: z['n-DB7'] - z['n-G7M3'], ALLOC=lambda z: z['HX'] - z['q-G7M3'], menu_nopivot=lambda z: z['n-DB7'] - z['n-DPM4'],
           fp16_menu4=lambda z: z['n-DPM4'] - z['n-G7'], interaction=lambda z: z['n-DB7'] - z['n-DPM4'] - z['n-G7M3'] + z['n-G7'], total=lambda z: z['n-DB7'] - z['n-G7'], quad_G7M3=lambda z: z['q-G7M3'] - z['n-G7M3'])
M = ('acc', 'cap', 'finished_wrong', 'len'); out = {}
for name in ('pooled', 'math', 'zebra'):
    ids = [k for k in ids0 if name in ('pooled', sc['EE', k][3])]; z = {}
    for a in ALL: v = np.array([sc[a, k][:3] for k in ids], float); z[a] = np.stack([v[:, 0] * 100, v[:, 1] * 100, (1 - v[:, 0] - v[:, 1]) * 100, v[:, 2]], 1)
    out[name] = dict(n=len(ids), arms={a: dict(zip(M, z[a].mean(0).round(2).tolist())) for a in ALL}, contrasts={c: {m: ci(f(z)[:, i]) for i, m in enumerate(M)} for c, f in CON.items()})
C = {c: out['pooled']['contrasts'][c]['acc'] for c in CON}; pos = lambda c: 'POSITIVE' if c['lo'] > 0 else 'NEGATIVE' if c['hi'] < 0 else 'UNRESOLVED'
out['verdict'] = dict(MENU='NO_EFFECT' if -3 < C['MENU']['lo'] and C['MENU']['hi'] < 3 else pos(C['MENU']), FP16=pos(C['FP16']), ALLOC=pos(C['ALLOC']), **{c: {t: pos(out[t]['contrasts'][c]['acc']) for t in ('math', 'zebra')} for c in ('DOMF', 'RESERVE', 'width_fixed_pivots')}, DOM={t: pos(out[t]['contrasts']['DOM']['acc']) for t in ('math', 'zebra')})
json.dump(out, open(f'{od}/score189.json', 'w'), indent=1); print(json.dumps(out['verdict'])); print(json.dumps(out['pooled'], indent=1))
