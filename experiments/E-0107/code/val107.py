"""E-0107 validation. python3 val107.py [--res results] : screen (tf/<arm>/*.npz, numpy only) vs E-0100 generation (results/gen_acc.json from gen107.py).
Per item and arm: dnll_t = -(lp_arm - lp_A0)_t (+ = arm worse), kl_t = truncated KL(A0||arm) (A0 top-64). Windows [0,1K) [1K,2K) [2K,4K) [4K,8K) [8K,16K).
Bins = E-0100 bins (fp output length: <4K, 4-8K, 8-16K, 16-32K, cap). Screen cost of arm X in bin b = mean over the bin's items of [mean dnll_X - mean dnll_R] over the item's first min(n, Lb)
tokens (Lb = 4096 / 8192 / 16384 / 16384 / 16384; traces are cut at 16,384); gen cost = 100 (acc_R - acc_X). Both relative to R (KV4 + fp32 state, the E-0100 baseline).
MB freed vs R per sequence: KV bit b -> 2048 B x (4 - b) x mean total length (prompt + fp output) of the bin (the g128 scale bytes are the same at every b: 512 B / token); S5 41.24 MB, Sb 25.17 MB (E-0100 bytes100);
combos add. Verdict rule: WIN = in every bin where generation resolves the KV-vs-state order (paired item bootstrap 95% CI of d_gen = cost_S/MB_S - cost_K/MB_K excludes 0) the screen has the same sign, and pooled
Spearman over (bin, arm) cells of cost-per-MB >= .7; KILL = the sign disagrees in a resolved bin; else INCONCLUSIVE."""
import sys, os, json, glob, random
import numpy as np
res = sys.argv[sys.argv.index('--res') + 1] if '--res' in sys.argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
ARMS = ['R', 'K', 'K2', 'S5', 'Sb', 'K3S5', 'K2S5']; GEN = dict(K='K', K3='K', K2='K2')
NAME = {'R': 'K4', 'K': 'K3'}                      # screen dir names are the arms100 names
BINS = ['<4K', '4-8K', '8-16K', '16-32K', 'cap']; LB = dict(zip(BINS, [4096, 8192, 16384, 16384, 16384]))
WIN = [(0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]
KVBITS = dict(R=4, K=3, K2=2, S5=4, Sb=4, K3S5=3, K2S5=2); ST_MB = dict(S5=41.24, Sb=25.17, K3S5=41.24, K2S5=41.24)
binf = lambda n: '<4K' if n < 4096 else '4-8K' if n < 8192 else '8-16K' if n < 16384 else '16-32K' if n < 32768 else 'cap'
safe = lambda i: i.replace('|', '_')
G = json.load(open(f'{res}/gen_acc.json')) if os.path.exists(f'{res}/gen_acc.json') else None
ids = None
A0 = {os.path.basename(f)[:-4]: f for f in glob.glob(f'{res}/tf/A0/*.npz') if not f.endswith('.tmp.npz')}
S = {}                                              # arm -> id -> (dnll, kl, cov)
for a in ARMS:
    d = {}
    for f in glob.glob(f'{res}/tf/{a}/*.npz'):
        k = os.path.basename(f)[:-4]
        if k.endswith('.tmp') or k not in A0: continue
        z = np.load(f); r = np.load(A0[k])['lp']
        if len(z['lp']) != len(r): continue
        d[k] = (-(z['lp'].astype(np.float64) - r), z['kl'].astype(np.float64), z['cov'].astype(np.float64))
    S[a] = d
done = {a: len(S[a]) for a in ARMS}; print('items per arm', done)
common = sorted(set.intersection(*[set(S[a]) for a in ARMS if S[a]])) if any(S.values()) else []
out = []
P = lambda *x: out.append(' '.join(str(v) for v in x))
P(f'## screen: per window mean dNLL (nats/token, + = worse than A0) and truncated KL(A0||arm) x1e3, items with tokens in the window (n)')
P('| arm | ' + ' | '.join(f'[{lo//1024}K,{hi//1024}K) dNLL / KL / n' for lo, hi in WIN) + ' | all dNLL | cov |'); P('|---' * (len(WIN) + 3) + '|')
for a in ARMS:
    if not S[a]: continue
    cells = []
    for lo, hi in WIN:
        v = [(x[0][lo:hi], x[1][lo:hi]) for x in S[a].values() if len(x[0]) > lo]
        cells.append('%.4f / %.2f / %d' % (np.mean(np.concatenate([q[0] for q in v])), 1e3 * np.mean(np.concatenate([q[1] for q in v])), len(v)) if v else '-')
    allv = np.concatenate([x[0] for x in S[a].values()]); cov = np.concatenate([x[2] for x in S[a].values()])
    P(f'| {a} | ' + ' | '.join(cells) + f' | {allv.mean():.4f} | {cov.mean():.3f} |')
if G is None or not common:
    P('\n(no generation table or no common items: validation skipped)'); print('\n'.join(out)); open(f'{res}/val107.md', 'w').write('\n'.join(out)); sys.exit(0)
fp = G['fp']; acc = G['acc']; L = {i: len(S['R'][safe(i)][0]) for i in G['fp'] if safe(i) in S['R']}
ids = [i for i in L if all(safe(i) in S[a] for a in ARMS) and i in acc.get('R', {})]
ARMS_G = [a for a in ARMS if a in acc]; C = [a for a in ARMS_G if a != 'R']
by = {b: [i for i in ids if binf(fp[i]['n']) == b] for b in BINS}
tot = {i: fp[i]['prompt'] + fp[i]['n'] for i in ids}
has = lambda a, i: i in acc[a]
mbk = lambda a, b: 2048 * (4 - KVBITS[a]) * np.mean([tot[i] for i in by[b]]) / 1e6
MB = lambda a, b: mbk(a, b) + ST_MB.get(a, 0)
def item_cost(a, i, b):
    n = min(L[i], LB[b]); return S[a][safe(i)][0][:n].mean() - S['R'][safe(i)][0][:n].mean()
gcost = lambda a, i: 100 * (acc['R'][i] - acc[a][i])
def spearman(x, y):
    from itertools import product
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))   # ties broken by order; fine at this size
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 and np.std(rx) > 0 and np.std(ry) > 0 else float('nan')
P(f'\n## validation on {len(ids)} items (bins {[ (b, len(by[b])) for b in BINS ]})')
P('\n### cost per MB (rows: arm; screen = mean dNLL vs R per 1 MB x1e3 nats/token/MB; gen = points / MB)')
P('| bin | arm | MB | screen dNLL-R (nats/tok) | screen x1e3 /MB | gen pts lost | gen pts /MB |'); P('|---|---|---|---|---|---|---|')
cellS, cellG, rho_bin = [], [], {}
for b in BINS:
    if not by[b]: continue
    sx, gx = [], []
    for a in C:
        ib = [i for i in by[b] if has(a, i)]
        if len(ib) < 5: continue
        cs = np.mean([item_cost(a, i, b) for i in ib]); cg = np.mean([gcost(a, i) for i in ib]); m = MB(a, b)
        sx.append(cs / m); gx.append(cg / m); P(f'| {b} | {a} (n {len(ib)}) | {m:.1f} | {cs:+.4f} | {1e3*cs/m:+.3f} | {cg:+.1f} | {cg/m:+.3f} |')
    rho_bin[b] = spearman(sx, gx) if len(sx) > 2 else float('nan'); cellS += sx; cellG += gx
pooled = spearman(cellS, cellG)
P('\nSpearman (6 compressed arms vs R) per bin: ' + ', '.join(f'{b} {r:+.2f}' for b, r in rho_bin.items()) + f'; pooled over (bin, arm) cells {pooled:+.2f}')
P('\n### KV-vs-state order: d = cost/MB(state) - cost/MB(KV) (+ = KV cheaper per MB); gen with paired item bootstrap 95% CI (4000), screen sign')
P('| pair (KV vs state) | bin | n | d_gen pts/MB [95% CI] | resolved | d_screen x1e3 | same sign |'); P('|---|---|---|---|---|---|---|')
rng = random.Random(0); verdict = 'WIN'; dis = []; resolved_n = 0
cross = {}
for kv in ('K', 'K2'):
    for st in ('S5', 'Sb'):
        for b in BINS:
            if kv not in acc or st not in acc: continue
            ib = [i for i in by[b] if has(kv, i) and has(st, i)]
            if len(ib) < 5: continue
            mk, ms = MB(kv, b), MB(st, b)
            ug = np.array([gcost(st, i) / ms - gcost(kv, i) / mk for i in ib]); us = np.array([item_cost(st, i, b) / ms - item_cost(kv, i, b) / mk for i in ib])
            bs = sorted(np.mean(ug[[rng.randrange(len(ug)) for _ in ug]]) for _ in range(4000)); lo, hi = bs[100], bs[3899]
            res_ = lo > 0 or hi < 0; dg = ug.mean(); ds = us.mean(); same = (dg > 0) == (ds > 0)
            if res_:
                resolved_n += 1
                if not same: dis.append((kv, st, b))
            P(f'| {kv} vs {st} | {b} | {len(ug)} | {dg:+.3f} [{lo:+.3f}, {hi:+.3f}] | {"yes" if res_ else "no"} | {1e3*ds:+.3f} | {"yes" if same else "NO"} |')
            cross.setdefault((kv, st), []).append((b, dg, ds))
P('\ncrossover (first bin where KV becomes cheaper per MB than the state codec, d > 0): ' + '; '.join(
    f'{kv}/{st}: gen {next((b for b, g, s in v if g > 0), "none")}, screen {next((b for b, g, s in v if s > 0), "none")}' for (kv, st), v in cross.items()))
if dis: verdict = 'KILL'
elif pooled < .7 or resolved_n == 0 or np.isnan(pooled): verdict = 'INCONCLUSIVE' if resolved_n == 0 or np.isnan(pooled) else 'NOT-WIN (order ok, pooled rho < .7)'
P(f'\nVERDICT (rule in the docstring): {verdict}; order disagreements in resolved bins: {dis or "none"}; resolved (pair, bin) cells {resolved_n}; pooled rho {pooled:+.2f}')
print('\n'.join(out)); open(f'{res}/val107.md', 'w').write('\n'.join(out))
