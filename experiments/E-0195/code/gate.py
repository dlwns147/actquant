"""why the gate failed: the forced copy G (4 bit, recorded seed) against the recorded run on the same 20,9xx tokens; X1 (KV exact) and M1 beside it. usage: gate.py QTOPICS_OUT OUT"""
import numpy as np, json, glob, sys
O, D = sys.argv[1:3]; R = {}
for s, p in ((1, 'kn_c?'), (2, 'kk_e?')):
    for f in sorted(glob.glob(f'{O}/{p}.jsonl')):
        z = np.load(f[:-6] + '.tmp.smp.npz')
        for r in map(json.loads, open(f)): R[s, r['meta']['unit']] = (z[r['rid']], r['gen'], json.load(open(f[:-6] + '.tmp.info.json')).get('gpu'))
z = np.load(D + '/smoke.tmp.smp.npz')
for r in map(json.loads, open(D + '/smoke.jsonl')):
    m = r['meta']; k = (m['seed_no'], m['unit'])
    if m['arm'] == 'Z2': continue
    a, (b, g, gpu) = z[r['rid']], R[k]; c = m['cut']; a, b = ({int(x[0]): x for x in q} for q in (a, b)); n = next((i for i in range(c, len(r['gen'])) if r['gen'][i] != g[i]), None)
    I = [i for i in range(1, c) if i in a and i in b]; e = np.array([a[i][5] - b[i][5] for i in I]); w = np.array([a[i][-2] - b[i][-2] for i in I]) ; I = np.array(I)
    print(r['rid'], 'recorded on', gpu, '| first other token', None if n is None else n - c, '| |entropy difference| by 4,096 tokens', [round(float(np.abs(e[(I >= x) & (I < x + 4096)]).mean()), 4) for x in range(0, c, 4096)], 'signed', [round(float(e[(I >= x) & (I < x + 4096)].mean()), 4) for x in range(0, c, 4096)], '| sum p(</think>)', [round(float(sum(q[i][-2] for i in I)), 4) for q in (a, b)], '| exact steps', int((e == 0).sum()), 'of', len(e))
print('END')
