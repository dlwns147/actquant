"""exec_5: table of picks (CPU, no search_tf5 needed). Writes results/picks/table.md and fit.md."""
import json, glob, collections, os, sys
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0093/code'); import kvlayout as KL
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0094/results'; GiB = 2 ** 30
P = json.load(open(f'{R}/picks/picks.json')); T = json.load(open(f'{R}/tiers/tier94.json')); fit = P['fit']
base = {t['cfg']: t['base'] for t in T}
rows = ['| tier | arm | formula memory GiB | over tier % | engine padded peak GiB (fit, not measured per pick) | W bits (count 2/3/4 of 252) | K bits / prune (layers) | V bits / prune (layers) | J or objective |', '|---|---|---|---|---|---|---|---|---|']
for f in sorted(glob.glob(f'{R}/picks/T*_*.json')):
    d = json.load(open(f)); a = d['arch']; w = collections.Counter(b for l in a['q']['w'].values() for b in l)
    def kv(part):
        c = collections.Counter((b, g, p) for (b, g), p in zip(a['q'][part], a['p'][part]))
        return ' '.join(f'{k[0]}b/g{k[1]}/p{k[2]}x{n}' for k, n in sorted(c.items()))
    kb = [b for b, g in a['q']['k']]; vb = [b for b, g in a['q']['v']]
    kt = KL.kv_bytes_per_token(dict(kb=kb, vb=vb, kg=[g for b, g in a['q']['k']], vg=[g for b, g in a['q']['v']], kp=a['p']['k'], vp=a['p']['v'], think=True), 'sp3')
    pk = (base['w4kv2'] + fit['c'] + fit['slope'] * kt) / GiB
    nm = os.path.basename(f)[:-5]; t, arm = nm.split('_', 1)
    rows.append(f"| {t} | {arm} | {d['deployed_gib']:.4f} | {d['over_tier_pct']:+.2f} | {pk:.2f} | {w[2]}/{w[3]}/{w[4]} | {kv('k')} | {kv('v')} | {d.get('objective', d.get('J', d.get('rule')))} |")
open(f'{R}/picks/table.md', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
print(json.dumps({k: v for k, v in fit.items() if k in ('c', 'slope', 'resid')}), json.dumps(P['tiers']), json.dumps(P['frozen_p1']))
