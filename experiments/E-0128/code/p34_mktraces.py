"""E-0128 p34 step 1: W16 A0 rows -> p34/traces_w16.json (finish==stop only, same fields as traces118p6) + length stats vs W4 traces. cwd E-0128 (gs15)."""
import json, numpy as np
w4 = json.load(open('p6/traces118p6.json')); w4by = {t['id']: t for t in w4}
rows = [json.loads(l) for l in open('p34/gen/A0_w16_pm.jsonl')]
pil = {x['id']: x for x in json.load(open('/SSD/actquant_rloop/E-0118/items/pilot118.json'))}
out = []; cap = []
for r in rows:
    if r['finish'] == 'stop' and not r['hit_cap']:
        out.append(dict({k: r[k] for k in ('id', 'idx', 'seed', 'n_in', 'n_gen', 'finish', 'hit_cap', 'gen_ids')}, bin=pil[r['id']]['bin'], a0_len=pil[r['id']]['a0_len'], w4_len=w4by[r['id']]['n_gen']))
    else: cap.append(r['id'])
json.dump(out, open('p34/traces_w16.json', 'w'))
L = np.array([t['n_gen'] for t in out]); L4 = np.array([w4by[t['id']]['n_gen'] for t in out]); L4all = np.array([t['n_gen'] for t in w4])
print('rows', len(rows), 'stop', len(out), 'cap-hit', len(cap), 'tokens', L.sum(), 'last tokens', sorted({t['gen_ids'][-1] for t in out}))
q = lambda a: np.percentile(a, [0, 10, 25, 50, 75, 90, 100]).astype(int).tolist()
print('W16 len pct(0,10,25,50,75,90,100)', q(L), 'mean', L.mean().round(0)); print('W4  len (same ids) ', q(L4), 'mean', L4.mean().round(0)); print('W4 all 120', q(L4all), 'mean', L4all.mean().round(0), 'tokens', L4all.sum())
d = L - L4; print('paired len W16-W4: mean %.0f SE %.0f; corr %.3f; identical gen_ids: %d' % (d.mean(), d.std(ddof=1) / len(d) ** .5, np.corrcoef(L, L4)[0, 1], sum(t['gen_ids'] == w4by[t['id']]['gen_ids'] for t in out)))
for b in sorted({t['bin'] for t in w4}): 
    s = [t for t in out if t['bin'] == b]; print('bin', b, 'n', len(s), 'W16 mean', np.mean([t['n_gen'] for t in s]).round(0), 'W4 mean', np.mean([w4by[t['id']]['n_gen'] for t in s]).round(0))
print('cap-hit ids', cap, 'with W4 len', [w4by[i]['n_gen'] for i in cap])
