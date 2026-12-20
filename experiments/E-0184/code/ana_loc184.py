"""E-0184 Exp 2 step 0 analysis (prereg_loc.md): per-layer rescue / need / harm shares of the forced-read KL. usage: python ana_loc184.py 'out/loc_*.jsonl' OUT.json"""
import json, sys, glob, collections, numpy as np
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)]
by = collections.defaultdict(dict)
for r in rows:
    st = np.array(r['st']); w = st[r['t_b'] - r['stat_from']:]
    by[r['group']][r['meta']['arm']] = dict(kl=float(w[:, 4].mean()), st=r['st'], strat=r['meta']['stratum'])
chk = [g for g, d in by.items() if 'CHKall' in d and d['CHKall']['st'] != d.get('R5f', d.get('H5f'))['st']]
S, N, Hh, G = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(lambda: collections.defaultdict(list))
for g, d in by.items():
    if 'R0f' in d:
        den = d['R0f']['kl'] - d['R5f']['kl']
        for j in range(24):
            S[j].append((d['R0f']['kl'] - d[f'S{j}']['kl']) / den); N[j].append((d[f'O{j}']['kl'] - d['R5f']['kl']) / den)
        for gn in ('Glate', 'GB2'): G['rescue'][gn].append((d['R0f']['kl'] - d[gn]['kl']) / den)
    else:
        den = d['H5f']['kl']
        for j in range(24): Hh[j].append(d[f'Q{j}']['kl'] / den)
        for gn in ('Glate', 'GB2'): G['harm'][gn].append(d[gn]['kl'] / den)
m = lambda v: [float(np.mean(v)), float(np.std(v) / np.sqrt(len(v))), len(v)]
s = np.array([np.mean(S[j]) for j in range(24)]); h = np.array([np.mean(Hh[j]) for j in range(24)]); n = np.array([np.mean(N[j]) for j in range(24)])
rk = lambda v: np.argsort(np.argsort(v)).astype(float)
order = np.argsort(-np.maximum(s, h))
cum = np.cumsum(s[order])
out = dict(check_CHKall_differs=chk, groups=len(by), rescue_share={j: m(S[j]) for j in range(24)}, need_share={j: m(N[j]) for j in range(24)}, harm_share={j: m(Hh[j]) for j in range(24)},
           sum_rescue=float(s.sum()), sum_harm=float(h.sum()), sum_need=float(n.sum()), spearman_rescue_harm=float(np.corrcoef(rk(s), rk(h))[0, 1]),
           order=[int(x) for x in order], cum_rescue_by_order=[float(x) for x in cum], top4_rescue=float(np.sort(s)[::-1][:4].sum()),
           groups_share={k: {gn: m(v) for gn, v in d.items()} for k, d in G.items()})
k = next((i + 1 for i, c in enumerate(cum) if c >= 0.5), None); out['J'] = [int(x) for x in order[:k]] if k and k <= 8 else None
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print('CHKall differs in', chk); print('groups', len(by), 'sum rescue', round(s.sum(), 3), 'sum harm', round(h.sum(), 3), 'sum need', round(n.sum(), 3), 'spearman', round(out['spearman_rescue_harm'], 3), 'top4', round(out['top4_rescue'], 3))
for j in range(24): print(f'L{j:2d} rescue {s[j]:+.3f}  need {n[j]:+.3f}  harm {h[j]:+.3f}')
print('order', out['order'][:10], 'cum', [round(x, 2) for x in out['cum_rescue_by_order'][:10]], 'J', out['J']); print('groups', json.dumps(out['groups_share']))
