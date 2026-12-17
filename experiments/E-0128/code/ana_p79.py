"""E-0128 p79: minimal length / trace count for state pricing, from existing p72 + p76 data. cwd E-0128.
usage: python3 code/ana_p79.py <p76 scratch dir>"""
import sys, glob, json, numpy as np
from scipy.stats import spearmanr
P76 = sys.argv[1]; rng = np.random.default_rng(79)
LS = [512, 1024, 2048, 3072, 4096, 6144, 8192, 16384]
out = []
def o(s=''): print(s); out.append(s)
def tm(j, lens, mask, L):  # per-trace mean over scored positions < min(L,len)
    n = np.minimum(lens, L); pos = np.arange(j.shape[1])[None]
    m = (pos < n[:, None]) & mask
    return (j * m).sum(1) / np.maximum(m.sum(1), 1)
def z(a, b):
    d = a - b; return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
# ---- plan JSD
def load_plans(files):
    r = {}
    for t, fs in files.items():
        js, ls = [], []
        for f in fs: d = np.load(f); js.append(d['jsd']); ls.append(d['lens'])
        r[t] = (np.concatenate(js), np.concatenate(ls))
    return r
p72 = load_plans({t: [f'results/p72/cells_s{s}/PLAN_{t}_m1000_s16.npz' for s in (6, 7, 8)] for t in ('H7', 'DB7', 'HG7')})
p76 = load_plans({t: [f'{P76}/cells_c24_chk/PLAN_{t}_m1000_s16.npz'] for t in ('H7', 'DB7', 'HG7')})
mask76 = (p76['H7'][0] != 0).any(0)[None]; mask72 = np.ones((1, 16384), bool)
o(f'p76 scored-position mask: {mask76.sum()} of 16384 (every {16384/mask76.sum():.1f}th); p72 all positions')
pairs = [('H7', 'DB7'), ('DB7', 'HG7'), ('H7', 'HG7')]
o('\n## Q1a plan order (mean JSD x1e-3; z = paired per-trace diff / SE), first-L tokens')
for name, pl, mk in (('p72 MATH 360', p72, mask72), ('p76 DeepScaleR 24', p76, mask76)):
    o(f'\n### {name}'); o('| L | H7 | DB7 | HG7 | H7-DB7 z | DB7-HG7 z | H7-HG7 z | order H7>DB7>HG7 at z>2 |'); o('|---|---|---|---|---|---|---|---|')
    for L in LS:
        m = {t: tm(pl[t][0], pl[t][1], mk, L) for t in pl}
        zz = [z(m[a], m[b]) for a, b in pairs]
        ok = zz[0][2] > 2 and zz[1][2] > 2
        o(f'| {L} | ' + ' | '.join(f'{m[t].mean()*1e3:.2f}' for t in ('H7', 'DB7', 'HG7')) + ' | ' + ' | '.join(f'{x[2]:+.1f}' for x in zz) + f' | {"yes" if ok else "no"} |')
# ---- head costs
cells = {}
for f in sorted(glob.glob(f'{P76}/cells_c24_wA_L*/PLAN_S_*_2_m1000_s16.npz')):
    _, _, l, h, w = f.split('/')[-1].split('_')[:5]; d = np.load(f); cells[(int(l), int(h))] = d['jsd']
lens = p76['H7'][1]; keys = sorted(cells); J = np.stack([cells[k] for k in keys])  # [H,24,T]
o(f'\n## Q1b head costs: {len(keys)} of 192 single-head w2 cells exist (layers 0-5, grid stopped), 24 traces')
def hc(L, tr=None):
    n = np.minimum(lens, L); pos = np.arange(J.shape[2])[None]; m = ((pos < n[:, None]) & mask76)
    num = (J * m[None]).sum(2); den = m.sum(1)[None]        # [H,24]
    if tr is not None: num, den = num[:, tr], den[:, tr]
    return num.sum(1) / den.sum(1)   # token-weighted mean over traces
ref = hc(16384)
o('| L | Spearman vs 16K (87 heads) | bootstrap SE (traces) | Spearman top-30 heads by 16K cost |'); o('|---|---|---|---|')
sp = {}
for L in LS:
    c = hc(L); r = spearmanr(c, ref)[0]; sp[L] = r
    bs = []
    for _ in range(200):
        tr = rng.integers(0, 24, 24); bs.append(spearmanr(hc(L, tr), hc(16384, tr))[0])
    top = np.argsort(-ref)[:30]
    o(f'| {L} | {r:.3f} | {np.std(bs):.3f} | {spearmanr(c[top], ref[top])[0]:.3f} |')
# noise floor: Spearman of 12-trace half vs other half at 16K
fl = []
for _ in range(200):
    p = rng.permutation(24); fl.append(spearmanr(hc(16384, p[:12]), hc(16384, p[12:]))[0])
o(f'\nnoise floor: 12 vs 12 trace split at 16K Spearman {np.mean(fl):.3f} (sd {np.std(fl):.3f})')
# ---- Q2 trace subsample
Lmin = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
o(f'\n## Q2 trace subsample at L={Lmin} (p76 24-trace set; 300 draws w/o replacement; head rho vs full 24 x 16K)')
o('| k traces | P(plan z>2 both pairs) p76 | median z H7-DB7 | median z DB7-HG7 | head rho median (5-95%) | P(rho>=0.9) |'); o('|---|---|---|---|---|---|')
m76 = {t: tm(p76[t][0], p76[t][1], mask76, Lmin) for t in p76}
for k in (4, 8, 12, 16, 24):
    oks, z1, z2, rr = [], [], [], []
    for _ in range(300 if k < 24 else 1):
        tr = rng.choice(24, k, replace=False)
        a = z(m76['H7'][tr], m76['DB7'][tr]); b = z(m76['DB7'][tr], m76['HG7'][tr])
        oks.append(a[2] > 2 and b[2] > 2); z1.append(a[2]); z2.append(b[2]); rr.append(spearmanr(hc(Lmin, tr), ref)[0])
    o(f'| {k} | {np.mean(oks):.2f} | {np.median(z1):+.1f} | {np.median(z2):+.1f} | {np.median(rr):.3f} ({np.percentile(rr,5):.3f}-{np.percentile(rr,95):.3f}) | {np.mean(np.array(rr)>=0.9):.2f} |')
o(f'\n(p72 MATH, 360 traces, same subsampling, L={Lmin}; plan order only)'); o('| k | P(z>2 both) |'); o('|---|---|')
m72 = {t: tm(p72[t][0], p72[t][1], mask72, Lmin) for t in p72}
for k in (4, 8, 12, 16, 24, 48):
    oks = []
    for _ in range(300):
        tr = rng.choice(360, k, replace=False)
        oks.append(z(m72['H7'][tr], m72['DB7'][tr])[2] > 2 and z(m72['DB7'][tr], m72['HG7'][tr])[2] > 2)
    o(f'| {k} | {np.mean(oks):.2f} |')
# ---- Q3 mechanism
A = np.load('results/probes/p29/decay.npz'); sps = lambda x: np.log1p(np.exp(x))
mem = 1 / (np.exp(A['A_log']) * sps(A['dt_bias']))   # [24,32] memory steps
o('\n## Q3 head memory length (gate-only, 1/(-log decay) at a_t=0), all 768 heads')
for L in (512, 1024, 2048, 4096, 8192, 16384): o(f'- share of heads with memory > {L}: {(mem > L).mean():.3f}; among the {len(keys)} measured heads: {np.mean([mem[l, h] > L for l, h in keys]):.3f}')
c512, c4k = hc(512), hc(Lmin)
rk = lambda c: np.argsort(np.argsort(-c))
dr = rk(c512) - rk(ref)
o(f'\nrank change L=512 -> 16K (rank 0 = costliest); Spearman(|rank change|, log memory) = {spearmanr(np.abs(dr), np.log([mem[l,h] for l,h in keys]))[0]:.3f}')
o('| head (gdn layer,idx) | rank@512 | rank@16K | cost@512 e-6 | cost@16K e-6 | memory steps |'); o('|---|---|---|---|---|---|')
for i in np.argsort(-np.abs(dr))[:10]:
    l, h = keys[i]; o(f'| ({l},{h}) | {rk(c512)[i]} | {rk(ref)[i]} | {c512[i]*1e6:.1f} | {ref[i]*1e6:.1f} | {mem[l,h]:.0f} |')
o(f'\nSpearman(cost@16K, log memory) over measured heads = {spearmanr(ref, np.log([mem[l,h] for l,h in keys]))[0]:.3f}; Spearman(cost@512, log memory) = {spearmanr(c512, np.log([mem[l,h] for l,h in keys]))[0]:.3f}')
open('results/probes/p79_ana.txt', 'w').write('\n'.join(out))
