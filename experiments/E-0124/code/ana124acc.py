"""E-0124 p2 accuracy analysis (gs15, cwd /SSD/actquant_rloop/E-0124; stdlib only). Pick rows acc/m<M>/pu_<key>_k<seed>.jsonl vs E-0121 p1d cells
(grid1d/m<M>/pu_*.jsonl = dead-slot rule, else grid/m<M>/pu_*.jsonl). Paired by (item id, seed): per-item mean over seeds, difference, SE over items (n=120).
-> results/acc_picks.md / acc_picks.json"""
import json, glob, os, math
P = json.load(open('results/picks.json')); J = json.load(open('plans_j/joint124.json'))['plans']; E21 = '/SSD/actquant_rloop/E-0121'
def load(files):
    d = {}
    for f in files:
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r['value']
    return d
def peritem(d, ks=None):
    a = {}
    for (i, k), v in d.items():
        if ks is None or k in ks: a.setdefault(i, []).append(v)
    return {i: sum(v) / len(v) for i, v in a.items()}
def base(M):
    out = {}
    for f in sorted(glob.glob(f'{E21}/grid/m{M}/pu_*.jsonl')): out[os.path.basename(f)[3:-6]] = f
    for f in sorted(glob.glob(f'{E21}/grid1d/m{M}/pu_*.jsonl')): out[os.path.basename(f)[3:-6]] = f   # p1d dead-slot cells replace p1c ones
    return {k: load([v]) for k, v in out.items()}
def diff(a, b, ks=None):
    A, B = peritem(a, ks), peritem(b, ks); ids = sorted(set(A) & set(B)); x = [A[i] - B[i] for i in ids]; n = len(x); m = sum(x) / n
    se = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n) if n > 1 else float('nan'); return 100 * m, 100 * se, n
L = ['| cap | pick (plan) | picked by | seeds done | acc % | KV MB | state MB | vs K3-fp32 (pt ± SE) | vs K3-S20 (pt ± SE) | vs best p1d cell (name) (pt ± SE) |', '|' + '---|' * 10]; R = {}
for M in (96, 128, 160):
    B = base(M); best = max((k for k in B if not k.startswith('JNT')), key=lambda k: sum(B[k].values()) / len(B[k]))
    for k in sorted({P[str(M)]['argmin'], P[str(M)]['lambda_star']}):
        by = '+'.join(n for n in ('argmin', 'lambda_star') if P[str(M)][n] == k)
        fs = sorted(glob.glob(f'acc/m{M}/pu_{k}_k*.jsonl')); d = load(fs); ks = sorted({kk for (_, kk) in d}); r = J[k]
        if not d: L.append(f'| {M} | {k} | {by} | 0 | - | - | - | - | - | - |'); continue
        acc = 100 * sum(d.values()) / len(d); row = dict(seeds=ks, n=len(d), acc=acc, kv_mb=r['kv_bytes'] / 1e6, state_mb=r['state_bytes'] / 1e6, best_cell=best, best_acc=100 * sum(B[best].values()) / len(B[best]))
        c = []
        for nm in ('K3-fp32', 'K3-S20', best):
            if nm in B: dd = diff(d, B[nm], ks); c.append(f'{dd[0]:+.1f} ± {dd[1]:.1f}' + (f' ({nm}, {row["best_acc"]:.1f}%)' if nm == best else '')); row['vs_' + nm] = dd
            else: c.append('-')
        R[f'{M}:{k}'] = row
        L.append(f"| {M} | {k} | {by} | {len(ks)} ({len(d)} rows) | {acc:.1f} | {row['kv_mb']:.1f} | {row['state_mb']:.1f} | {c[0]} | {c[1]} | {c[2]} |")
open('results/acc_picks.md', 'w').write('\n'.join(L) + '\n'); json.dump(R, open('results/acc_picks.json', 'w'), indent=1); print('\n'.join(L))
