"""E-0168 p3 A1: drift table D_h(b) (slope of ln(||S_hat||/||S_fp32||) per 1K tokens from token 2048, per trace, OLS over the 1024-token checkpoints),
trace-level LB95 (two-sided t interval over the traces), allowed widths B_h = {b: LB95(D_h(b)) <= ln2/16.384}, width 8 if none; Eq. 8 DP once on the allowed widths
(E-0167 p1.py dp/plan, 2K Eq. 8 table calib152 x 4.6e-4); sham. usage (project root): python3 experiments/E-0168/code/a1_168.py"""
import sys, glob, json, hashlib, numpy as np
from scipy import stats
sys.path.insert(0, 'experiments/E-0167/code'); import p1
R = 'experiments/E-0168/results/'; THR = float(np.log(2) / 16.384); REF = 6998368; menu = p1.menu
files = sorted(glob.glob(R + 'data/drift_g*/L*.npz')); L = {}
for f in files:
    z = np.load(f); l = int(f.split('/L')[-1].split('.')[0]); L.setdefault(l, []).append(z)
assert sorted(L) == list(range(24)), sorted(L)
NT = sum(len(z['traces']) for z in L[0]); print('layers 24, traces', NT, 'files', len(files))
D = np.full((24, 32, 5, NT), np.nan); tid = []
for l in range(24):
    col = 0
    for z in L[l]:
        cps = z['cps']; N = len(z['traces']); bp = z['bp']; ph = z['ph']; hs = z['hs']; assert list(hs) == list(range(32))
        for n in range(N):
            ok = (cps >= 2048) & (cps <= z['lens'][n]); x = cps[ok] / 1024.0
            if ok.sum() < 3: continue
            y = z['lnr'][n][:, ok]; xm = x - x.mean(); sl = (y * xm).sum(1) / (xm ** 2).sum()
            for p in range(len(bp)): D[l, ph[p], menu.index(int(bp[p])), col + n] = sl[p]
        col += N
        if l == 0: tid += [(int(t), int(T)) for t, T in zip(z['traces'], z['lens'])]
n = np.isfinite(D).sum(-1); m = np.nanmean(D, -1); sd = np.nanstd(D, -1, ddof=1); tc = stats.t.ppf(0.975, n - 1); lb = m - tc * sd / np.sqrt(n); ub = m + tc * sd / np.sqrt(n)
D2 = lambda a: a.reshape(768, 5)
m, lb, ub, n = D2(m), D2(lb), D2(ub), D2(n)
print('traces per cell min/max', n.min(), n.max()); allowed = lb <= THR; fb = ~allowed.any(1); allowed[fb, 4] = True
print('heads with no allowed width (fallback 8):', int(fb.sum()), ' allowed counts per width', allowed.sum(0).tolist())
mono = int(sum(1 for h in range(768) if not all(allowed[h, i] <= allowed[h, i + 1] for i in range(4)))); print('heads with non-monotone allowed set', mono)
Z = np.load('experiments/E-0128/results/p52/calib152.npz'); c7 = Z['cost'].astype(float)[:, :5] * p1.ALPHA
db7 = np.load('experiments/E-0128/results/p52/bits_DB7.npy').astype(int); assert (p1.plan(c7, REF) == db7).all()
cost = np.where(allowed, c7, np.inf); a1 = p1.plan(cost, REF)
ch = np.where(a1 != db7)[0]; print('A1 vs DB7 heads changed', len(ch), 'bytes', p1.by(a1), 'hist', {w: int((a1 == w).sum()) for w in menu})
def nm(h): return '%d/%d' % (h // 32, h % 32)
print('changed:', [(nm(h), int(db7[h]), int(a1[h])) for h in ch][:60])
# sham: five promoted width-2 DB7 heads (A1 raises them above 2) matched to non-drifting width-2 heads (LB95(D(2))<=0, DB7 width 2, not promoted by A1) by closest Eq. 8 marginal cost 2->4
prom = [h for h in ch if db7[h] == 2 and a1[h] > 2]; prom = sorted(prom, key=lambda h: -m[h, 0])[:5]
print('A1 promoted width-2 heads (top by D(2)):', [(nm(h), round(float(m[h, 0]), 3), int(a1[h])) for h in prom])
pool = [h for h in range(768) if db7[h] == 2 and lb[h, 0] <= 0 and h not in set(ch)]; mc = lambda h: c7[h, 0] - c7[h, 2]
used = []; forced = []
for h in prom:
    cand = sorted([g for g in pool if g not in used], key=lambda g: (abs(mc(g) - mc(h)), g)); g = cand[0]; used.append(g); forced.append(g)
print('sham heads', [(nm(g), round(float(mc(g)), 8)) for g in forced], 'targets', [(nm(h), round(float(mc(h)), 8)) for h in prom])
cs = c7.copy()
for g in forced: cs[g, :] = np.inf; cs[g, 2] = c7[g, 2]
sham = p1.plan(cs, REF); chs = np.where(sham != db7)[0]; print('sham vs DB7 heads changed', len(chs), 'bytes', p1.by(sham), 'hist', {w: int((sham == w).sum()) for w in menu})
os_ = __import__('os'); os_.makedirs(R + 'lock/plans', exist_ok=True)
sha = lambda b: hashlib.sha256(np.asarray(b, dtype=np.int8).tobytes()).hexdigest(); out = {}
for k, p in dict(DB7=db7, A1=a1, A1sham=sham).items(): np.save(R + f'lock/plans/{k}.npy', np.asarray(p, dtype=np.int8)); out[k] = dict(sha256=sha(p), bytes=p1.by(p), hist={w: int((np.asarray(p) == w).sum()) for w in menu})
np.savez(R + 'lock/drift_table.npz', D_mean=m, D_lb95=lb, D_ub95=ub, n=n, allowed=allowed, thr=THR, D_per_trace=D.reshape(768, 5, -1), traces=np.array(tid))
fbk = {nm(h): dict(DB7=int(db7[h]), A1=int(a1[h]), D=[round(float(x), 3) for x in m[h]], LB=[round(float(x), 3) for x in lb[h]]) for h in [22 * 32 + 16, 19 * 32 + 14, 19 * 32 + 15, 22 * 32 + 12, 22 * 32 + 17]}
json.dump(dict(thr=THR, traces=tid, plans=out, a1_changed=[dict(head=nm(h), db7=int(db7[h]), a1=int(a1[h]), D=m[h].tolist(), LB=lb[h].tolist()) for h in ch], sham_forced=[nm(g) for g in forced], sham_targets=[nm(h) for h in prom],
               sham_changed=[dict(head=nm(h), db7=int(db7[h]), sham=int(sham[h])) for h in chs], fallback8=int(fb.sum()), nonmonotone_heads=mono, feedback=fbk,
               cost_native=dict(DB7=float(c7[np.arange(768), [menu.index(int(w)) for w in db7]].sum()), A1=float(c7[np.arange(768), [menu.index(int(w)) for w in a1]].sum()), sham=float(c7[np.arange(768), [menu.index(int(w)) for w in sham]].sum()))), open(R + 'lock/a1_summary.json', 'w'), indent=1)
print(json.dumps(fbk)); print('A1==DB7' if len(ch) == 0 else '', 'A1==sham' if (a1 == sham).all() else '')
