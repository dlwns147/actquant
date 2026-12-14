"""E-0128 p2 analysis (login node, numpy + scipy). Fidelity of fast128 (one-pass prefill JSD) vs the full decode-replay protocol (120 A0 traces, last512 mean) on the
already measured cells, and the cheaper variants (fewer traces) by sub-sampling the per-trace scores of the full fast128 run.
usage: python3 ana_p2.py <fast dir with <cell>.json (per_item = last512 per trace, 120)> <ref cells dir (E-0124 npz + json)> <out json> [floor json]
cell ids = E-0124 cell names (M96_L8K_lam1, K3-fp32_m128, ...). Reference per trace = mean of the last 512 per-position JSDs of the decode-replay cell."""
import json, sys, glob, os, re
import numpy as np
from scipy.stats import spearmanr, kendalltau
fd, rd, out = sys.argv[1:4]
fast = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f'{fd}/*.json')}
ref = {}
for f in glob.glob(f'{rd}/*.npz'):
    nm = os.path.basename(f)[:-4]
    if nm.startswith('A0') or nm.startswith('PK') or nm not in fast: continue                 # PK-*: progressive schedule, not representable
    d = json.load(open(f[:-4] + '.json')); lens = d['lens']; base = d['base']; j = np.load(f)['jsd'].astype(np.float64)
    ref[nm] = np.array([j[base[i + 1] - 512:base[i + 1]].mean() for i in range(len(lens))]); ref[nm + '#ev'] = d['info']['e113']['evict_rounds']
names = sorted(n for n in fast if n in ref)
R = np.stack([ref[n] for n in names]); F = np.stack([np.array(fast[n]['per_item']) for n in names]); n_tr = R.shape[1]
rf, ff = R.mean(1), F.mean(1)
res = dict(cells=names, evict_rounds={n: ref[n + '#ev'] for n in names}, ref_last512=dict(zip(names, rf.tolist())), fast_last512=dict(zip(names, ff.tolist())), ratio=dict(zip(names, (ff / rf).tolist())))
def cor(a, b): return float(spearmanr(a, b)[0]), float(kendalltau(a, b)[0])
res['full'] = dict(zip(('spearman', 'kendall'), cor(ff, rf)), n_cells=len(names), ratio_median=float(np.median(ff / rf)), ratio_min=float((ff / rf).min()), ratio_max=float((ff / rf).max()))
noev = np.array([ref[n + '#ev'] == 0 for n in names]); res['full']['n_no_evict'] = int(noev.sum())
if noev.sum() >= 4: res['full']['spearman_no_evict'] = cor(ff[noev], rf[noev])[0]
# per-cap argmin (cap = MB in the cell name; joint plans M<cap>_*)
caps = {}
for i, n in enumerate(names):
    m = re.match(r'M(\d+)_', n)
    if m: caps.setdefault(int(m.group(1)), []).append(i)
res['argmin'] = {str(c): dict(ref=names[min(ix, key=lambda i: rf[i])], fast=names[min(ix, key=lambda i: ff[i])], n=len(ix), same=min(ix, key=lambda i: rf[i]) == min(ix, key=lambda i: ff[i])) for c, ix in sorted(caps.items())}
# variants: trace subsets of the fast per-trace scores (lengths from the p6 trace file order = idx order; a0_len passed via file)
lens = None
if os.path.exists(f'{fd}/../lens120.json'): lens = np.array(json.load(open(f'{fd}/../lens120.json')))
order = np.argsort(lens) if lens is not None else np.arange(n_tr); rng = np.random.default_rng(0); V = {}
def var(name, idx):
    v = F[:, idx].mean(1); sp, kd = cor(v, rf); spf, _ = cor(v, ff)
    d = dict(n_traces=len(idx), spearman_vs_ref=sp, kendall_vs_ref=kd, spearman_vs_fast_full=spf, tokens_frac=float(lens[idx].sum() / lens.sum()) if lens is not None else None)
    am = {}
    for c, ix in caps.items(): am[str(c)] = bool(min(ix, key=lambda i: v[i]) == min(ix, key=lambda i: rf[i]))
    d['argmin_same_as_ref'] = am; return d
V['full120'] = var('full120', np.arange(n_tr))
for k in (64, 40, 32, 24, 16, 12, 8):
    V[f'strat{k}'] = var(f'strat{k}', order[np.linspace(0, n_tr - 1, k).astype(int)])
    rs = []
    for _ in range(30):
        idx = rng.permutation(n_tr)[:k]; rs.append(cor(F[:, idx].mean(1), rf)[0])
    V[f'strat{k}']['random_spearman_mean_min'] = [float(np.mean(rs)), float(np.min(rs))]
res['variants'] = V
if len(sys.argv) > 4 and os.path.exists(sys.argv[4]): res['floor'] = json.load(open(sys.argv[4]))['last512']
json.dump(res, open(out, 'w'), indent=1)
print('cells', len(names), 'full', res['full']); print('argmin', res['argmin'])
for k, v in V.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ('argmin_same_as_ref',)}, v['argmin_same_as_ref'])
