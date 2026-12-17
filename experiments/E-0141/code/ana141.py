"""E-0141 p1 analysis of /SSD/actquant_rloop/E-0141/acc.npz -> results/probes/p1_tables.txt (+ p1_summary.json)"""
import json, numpy as np
import os; R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../results/probes/')
z = np.load('/SSD/actquant_rloop/E-0141/acc.npz'); A, mg, ns = z['acc'], z['mg'], z['ns']      # [tr,band,24,32,11,3], [tr,24,32], [tr,3]
NT = len(A)
BN = {'0-2K': [0], '2-8K': [1], '8-16K': [2], '2-16K': [1, 2]}
SEL = {'pooled': np.arange(NT), 'splitA(even)': np.arange(0, NT, 2), 'splitB(odd)': np.arange(1, NT, 2)}
TF = {'c16': 0, 'b20': 1, 'b21': 2, 'b22': 3, 'ring': 4}; RO = {k: v + 5 for k, v in TF.items()}
MET = [('TF read', TF, 0), ('TF erase', TF, 1), ('RO read', RO, 0), ('RO erase', RO, 1), ('RO write', RO, 2)]
def rel(sel, band, mode, m):                     # per head [24,32]: sqrt(sum err^2 / sum ref^2) over traces and band
    x = A[sel][:, BN[band]].sum((0, 1)); return np.sqrt(x[..., mode, m] / x[..., 10, m])
def gm(x): return float(np.exp(np.log(x).mean()))
out = []; p = lambda *a: out.append(' '.join(str(x) for x in a))
decay = np.exp((mg * ns.sum(1)[:, None, None]).sum(0) / ns.sum())
CLS = {'a<0.9': decay < .9, '0.9-0.99': (decay >= .9) & (decay < .99), '0.99-0.999': (decay >= .99) & (decay < .999), '>=0.999': decay >= .999}
p('tokens scored per band', ns.sum(0).astype(int).tolist(), '; traces reaching band', (ns > 0).sum(0).tolist())
p('head decay (geometric mean of alpha_t): median %.4f, heads per class' % np.median(decay), {k: int(v.sum()) for k, v in CLS.items()})
S = {}
p('\n== 1. byte-weighted (= unweighted) mean over 768 heads of per-head relative error; gain = static / ring')
for sn, sel in SEL.items():
    p(f'\n-- {sn}')
    p('%-9s %-6s %7s %7s %7s %7s %7s | gain c16 b20 b21 b22' % ('metric', 'band', 'c16', 'b20', 'b21', 'b22', 'ring'))
    for mn, md, m in MET:
        for b in BN:
            e = {k: rel(sel, b, v, m).mean() for k, v in md.items()}
            g = {k: e[k] / e['ring'] for k in ('c16', 'b20', 'b21', 'b22')}
            S[f'{sn}|{mn}|{b}'] = dict(err={k: float(v) for k, v in e.items()}, gain={k: float(v) for k, v in g.items()})
            p('%-9s %-6s' % (mn, b), ' '.join('%7.4f' % e[k] for k in md), '|', ' '.join('%5.3f' % x for x in g.values()))
rng = np.random.default_rng(0); idx = [rng.integers(0, NT, NT) for _ in range(1000)]
p('\n== 2. 95% trace bootstrap of the gain b/ring (pooled, 1000 draws)')
for mn, md, m in (MET[0], MET[2], MET[4]):
    for b in ('2-8K', '8-16K'):
        x = A[:, BN[b]].sum(1)                       # [tr,24,32,11,3]
        for k in ('b20', 'b21'):
            v = []
            for i in idx:
                y = x[i].sum(0); v.append(np.sqrt(y[..., md[k], m] / y[..., 10, m]).mean() / np.sqrt(y[..., md['ring'], m] / y[..., 10, m]).mean())
            p(f'{mn:9s} {b:6s} {k}/ring: [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]')
p('\n== 3. other aggregations of the b20/ring and b21/ring gain (pooled): geomean of per-head ratios, median, fraction of heads >=1.5, ratio of pooled RMS (mean of squared rel err)')
for mn, md, m in (MET[0], MET[2], MET[4]):
    for b in ('2-8K', '8-16K'):
        for k in ('b20', 'b21'):
            a, c = rel(SEL['pooled'], b, md['ring'], m), rel(SEL['pooled'], b, md[k], m); r = c / a
            p(f'{mn:9s} {b:6s} {k}: geomean {gm(r):.3f} median {np.median(r):.3f} frac>=1.5 {(r >= 1.5).mean():.3f} frac<1 {(r < 1).mean():.3f} rms-ratio {np.sqrt((c**2).mean() / (a**2).mean()):.3f}')
for title, groups in (('4. layer band (GDN layer index)', {f'L{i}-{i+5}': np.arange(24)[:, None].repeat(32, 1) // 6 == i // 6 for i in (0, 6, 12, 18)}),
                      ('5. head decay class', CLS)):
    p(f'\n== {title} (pooled): mean rel err ring | gain c16 b20 b21 over ring')
    for gn, mask in groups.items():
        for mn, md, m in (MET[0], MET[2], MET[4]):
            for b in ('0-2K', '2-8K', '8-16K'):
                e = {k: rel(SEL['pooled'], b, v, m)[mask].mean() for k, v in md.items()}
                p(f'{gn:11s} n={int(mask.sum()):3d} {mn:9s} {b:6s} ring {e["ring"]:.4f} | ' + ' '.join('%5.3f' % (e[k] / e['ring']) for k in ('c16', 'b20', 'b21')))
p('\n== 6. ten heads where the ring helps most / least (b20 / ring, rollout read, 2-16K, pooled)')
c, a = rel(SEL['pooled'], '2-16K', RO['b20'], 0), rel(SEL['pooled'], '2-16K', RO['ring'], 0); r = c / a
tfr = rel(SEL['pooled'], '2-16K', TF['b20'], 0) / rel(SEL['pooled'], '2-16K', TF['ring'], 0)
o = np.argsort(r, axis=None)
for nm, ids in (('most', o[::-1][:10]), ('least', o[:10])):
    p(nm)
    for f in ids:
        l, h = divmod(int(f), 32)
        p(f'  GDN L{l:2d} head {h:2d} decay {decay[l, h]:.5f} RO gain {r[l, h]:.3f} TF gain {tfr[l, h]:.3f} rel err ring {a[l, h]:.3f} b20 {c[l, h]:.3f}')
p('Spearman(decay, RO read gain b20) %.3f' % np.corrcoef(np.argsort(np.argsort(decay, axis=None)), np.argsort(np.argsort(r, axis=None)))[0, 1])
p('\n== 7. 1-a^4 bound (stationary model: c16/ring <= a^-4 in RMS, ring removes 1-a^8 of the rank-16 squared tail). Teacher-forced read, 2-16K, per decay class, means over heads')
c16, rg = rel(SEL['pooled'], '2-16K', 0, 0), rel(SEL['pooled'], '2-16K', 4, 0)
for gn, mask in CLS.items():
    g = c16[mask] / rg[mask]; pred = decay[mask] ** -4
    p(f'{gn:11s} n={int(mask.sum()):3d} measured c16/ring median {np.median(g):.4f} mean {g.mean():.4f} | a^-4 median {np.median(pred):.4f} mean {pred.mean():.4f} | heads above a^-4: {(g > pred).mean():.3f} '
      f'| squared tail removed: measured median {np.median(1 - 1/g**2):.4f}, 1-a^8 median {np.median(1 - decay[mask]**8):.4f}')
open(R + 'p1_tables.txt', 'w').write('\n'.join(out) + '\n'); json.dump(dict(summary=S, decay=decay.tolist()), open(R + 'p1_summary.json', 'w'))
print('\n'.join(out))
