"""E-0128 p73 A: factor separation. usage (login, cwd E-0128): python3 code/p73/ana_p73a.py <pulled p73 dir with cells_kv_s128, cells_kv_s16> [p71 cells_s16 dir]
cost per (head,width) = paired per-window JSD; KV-on: cell - S_*_32 (KV only) cell. Baseline p69 stride128 KV-off fp32: results/p69/cellsf64 (first 32 windows).
Prints per layer band: median ratio vs baseline for factors (1) s16, (2) KV, (3) both, and band pattern 12-17/0-5 (relative)."""
import json, sys, os, glob, numpy as np
P = sys.argv[1]; P71 = sys.argv[2] if len(sys.argv) > 2 else 'results/p71/cells_s16'
H = json.load(open('results/p73/heads16.json')); W = (2, 3, 4)
def pi(f): return np.array(json.load(open(f))['per_item'])
def get(d, j, h, w, s): return pi(f'{d}/PLAN_S_{j}_{h}_{w}_m1000_s{s}.json')
b0 = H[0]; res = {}
kvb = {s: pi(f'{P}/cells_kv_s{s}/PLAN_S_{b0[0]}_{b0[1]}_32_m1000_s{s}.json') for s in (128, 16)}
print('KV-only JSD (K3, state fp32) s128 %.3e s16 %.3e' % (kvb[128].mean(), kvb[16].mean()))
rows = []
for j, h in H:
    for w in W:
        r = dict(j=j, h=h, w=w)
        r['base'] = get('results/p69/cellsf64', j, h, w, 128)[:32] if os.path.exists(f'results/p69/cellsf64/PLAN_S_{j}_{h}_{w}_m1000_s128.json') else None
        r['s16'] = get(P71, j, h, w, 16); r['kv128'] = get(f'{P}/cells_kv_s128', j, h, w, 128) - kvb[128]; r['kv16'] = get(f'{P}/cells_kv_s16', j, h, w, 16) - kvb[16]
        rows.append(r)
band = lambda j: j // 6
print('missing baseline cells:', sum(r['base'] is None for r in rows))
out = {}
for w in W:
    print('\n== width', w, '(sum over 4 heads per band, mean JSD e-6; ratio vs p69 setting, SE by window bootstrap omitted -> paired SE of sum)')
    for b in range(4):
        R = [r for r in rows if r['w'] == w and band(r['j']) == b and r['base'] is not None]
        if not R: continue
        base = sum(r['base'] for r in R); line = [f'band {b*6}-{b*6+5} base %.1f' % (base.mean()*1e6)]
        for k in ('s16', 'kv128', 'kv16'):
            x = sum(r[k] for r in R); d = x - base; line.append('%s %.1f (x%.2f, d %.1f+-%.1f)' % (k, x.mean()*1e6, x.mean()/max(base.mean(), 1e-12), d.mean()*1e6, d.std(ddof=1)/len(d)**.5*1e6))
            out[(w, b, k)] = x.mean()/max(base.mean(), 1e-12)
        out[(w, b, 'base')] = base.mean()
        print('  ' + ' | '.join(line))
    print('  band-pattern: (12-17 / 0-5) relative factor, i.e. ratio_b2/ratio_b0:', {k: round(out[(w, 2, k)] / out[(w, 0, k)], 2) for k in ('s16', 'kv128', 'kv16') if (w, 0, k) in out and (w, 2, k) in out})
print('\nreference p65/p69 band pattern (median, w2): 0.5 / 1.3 / 3.9 / 0.3 ; w4: 0.5 / 2.3 / 12.6 / 3.4')
