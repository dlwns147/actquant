"""score187s5.py RESULTS_DIR ARM[,ARM..] : step-5 scorer (rules of step5.md, written before any full output was read). Grades out/s5/<ARM>_0?.jsonl with score169,
joins pu_{HX,EE,<ARM>}_{task}.jsonl by item; L = min(n_gen, 16384); paired item bootstrap 10,000 (rng 0). Group / interaction need A8, P2, PW all graded."""
import sys, os, json, glob, subprocess
import numpy as np
od = sys.argv[1]; S169 = '/SSD/actquant_rloop/E-0169/p3/score169.py'; CAP = 16384; ARMS = sys.argv[2].split(',')
new = [a for a in ARMS if not os.path.exists(f'{od}/pu_{a}_zebra.jsonl')]
if new:
    from transformers import AutoTokenizer
    T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
for a in new:
    R = {}
    for f in sorted(glob.glob(f'out/s5/{a}_0?.jsonl')):
        for r in map(json.loads, open(f)): assert r['group'] not in R; R[r['group']] = r
    assert len(R) == 634, (a, len(R))
    for task in ('math', 'zebra'):
        L = [dict(model='hybrid', bench=task, task=task, arm=a, seed=r['seed'], id=k, idx=r['meta']['idx'], gold=r['meta']['gold'], gen_ids=r['gen'], hit_cap=not r['stopped'], prompt_len=len(r['prompt_ids']),
                  n_tokens=len(r['gen']), n_gen=len(r['gen']), text=T.decode(r['gen'], skip_special_tokens=False)) for k, r in sorted(R.items()) if r['meta']['task'] == task]
        fn = f'{od}/rows_{a}_{task}.jsonl'; open(fn, 'w').write(''.join(json.dumps(o) + '\n' for o in L)); subprocess.run([sys.executable, S169, fn, '--task', task, '--out', f'{od}/pu_{a}_{task}.jsonl'], check=True)
sc = {(a, u['id']): (float(u['value']), float(u['hit_cap']), min(u['n_gen'], CAP), task, u['seed']) for a in ['HX', 'EE', 'Q9'] + ARMS for task in ('math', 'zebra') for u in map(json.loads, open(f'{od}/pu_{a}_{task}.jsonl'))}
ids0 = sorted(k for a, k in sc if a == 'EE'); assert len(ids0) == 634 and all(sc[a, k][4] == sc['EE', k][4] for a in ARMS + ['HX'] for k in ids0)
def ci(d):
    b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return dict(m=float(d.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
out = {}
for name in ('pooled', 'math', 'zebra'):
    ids = [k for k in ids0 if name in ('pooled', sc['EE', k][3])]; V = {a: np.array([sc[a, k][:3] for k in ids], float) for a in ['HX', 'EE', 'Q9'] + ARMS}; o = dict(n=len(ids), arms={}, vs_HX={}, vs_EE={})
    q = lambda v: np.stack([v[:, 2], v[:, 0] * 100, v[:, 1] * 100, (1 - v[:, 0] - v[:, 1]) * 100], 1); M = ('len', 'acc', 'cap', 'finished_wrong'); Z = {a: q(V[a]) for a in V}
    for a in Z: o['arms'][a] = dict(zip(M, Z[a].mean(0).round(2).tolist()))
    for a in ARMS + ['EE']: o['vs_HX'][a] = {m: ci(Z[a][:, i] - Z['HX'][:, i]) for i, m in enumerate(M)}
    for a in ARMS: o['vs_EE'][a] = {m: ci(Z[a][:, i] - Z['EE'][:, i]) for i, m in enumerate(M)}
    if all(a in Z for a in ('A8', 'P2', 'PW')):
        for nm, f in (('G2-GW', lambda z: z['PW'] - z['P2']), ('I', lambda z: z['P2'] + z['PW'] - z['HX'] - z['A8']), ('2bit_given_wide', lambda z: z['PW'] - z['A8']), ('wide_given_2bit', lambda z: z['P2'] - z['A8'])):
            d = f(Z); o[nm] = {m: ci(d[:, i]) for i, m in enumerate(M)}       # signed as a REDUCTION of the metric
    out[name] = o
P = out['pooled']; gap = P['arms']['HX']['len'] - P['arms']['EE']['len']; v = out['verdict'] = dict(gap_tokens=gap)
if 'A8' in ARMS: v['A8'] = 'STRONG' if -P['vs_HX']['A8']['len']['hi'] > 0.5 * gap else 'WEAK'
if 'I' in P:
    g, i = P['G2-GW']['len'], P['I']['len']; v['group'] = '2BIT' if g['lo'] > 0 else ('WIDE' if g['hi'] < 0 else 'UNRESOLVED')
    v['interaction'] = 'NON_ADDITIVE_' + ('COMPLEMENTARY' if i['lo'] > 0 else 'OVERLAPPING') if i['lo'] > 0 or i['hi'] < 0 else ('ADDITIVE' if max(abs(i['lo']), abs(i['hi'])) < gap / 4 else 'UNRESOLVED')
json.dump(out, open(f'{od}/step5_{"_".join(ARMS)}.json', 'w'), indent=1); print(json.dumps(v)); print(json.dumps(out['pooled'], indent=1))
