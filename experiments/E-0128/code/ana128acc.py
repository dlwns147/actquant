"""E-0128 p3b accuracy analysis (gs15, cwd /SSD/actquant_rloop/E-0128/p3b; stdlib only). DP picks acc/pu_<tag>_k<seed>.jsonl vs E-0121 p1d cells (grid1d/m<M> dead-slot, else grid/m<M>).
Paired by item id, per-item mean over the picked plan's seeds vs the cell's seeds, SE over items. -> acc_dp.md / acc_dp.json"""
import json, glob, os, math
R = json.load(open('runs.json')); E21 = '/SSD/actquant_rloop/E-0121'; CAP = {'M96L8': 96, 'M128L16': 128, 'M160L16': 160, 'M192L16': 192}
def load(fs):
    d = {}
    for f in fs:
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r['value']
    return d
def peritem(d):
    a = {}
    for (i, k), v in d.items(): a.setdefault(i, []).append(v)
    return {i: sum(v) / len(v) for i, v in a.items()}
def base(M):
    out = {}
    for f in sorted(glob.glob(f'{E21}/grid/m{M}/pu_*.jsonl')): out[os.path.basename(f)[3:-6]] = f
    for f in sorted(glob.glob(f'{E21}/grid1d/m{M}/pu_*.jsonl')): out[os.path.basename(f)[3:-6]] = f
    return {k: load([v]) for k, v in out.items()}
def diff(a, b):
    A, B = peritem(a), peritem(b); ids = sorted(set(A) & set(B)); x = [A[i] - B[i] for i in ids]; n = len(x); m = sum(x) / n
    return 100 * m, 100 * math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n), n
L = ['| cap | DP pick | seeds (rows) | acc % | f2 B/tok | state MB | comparison cell | cell acc % (seeds) | DP - cell (pt ± SE) |', '|' + '---|' * 9]; J = {}
for tag, M in CAP.items():
    d = load(sorted(glob.glob(f'acc/pu_{tag}_k*.jsonl')))
    if not d: L.append(f'| {M} | {tag} | 0 | - | {R[tag]["f2"]} | {R[tag]["f3"] / 1e6:.1f} | | | |'); continue
    ks = sorted({k for (_, k) in d}); acc = 100 * sum(d.values()) / len(d); B = base(M)
    names = [n for n in B if n in ('K3-fp32', 'K3-S20', 'K3-S30') or n.startswith('PK')] ; best = max((k for k in B if not k.startswith('JNT')), key=lambda k: sum(B[k].values()) / len(B[k])) if B else None
    if best and best not in names: names.append(best + ' (best)')
    if not B: L.append(f'| {M} | {tag} | {len(ks)} ({len(d)}) | {acc:.1f} | {R[tag]["f2"]} | {R[tag]["f3"] / 1e6:.1f} | (E-0121 has no cap {M} cell) | | |'); continue
    for n in names:
        c = B[n.split(' ')[0]]; dd = diff(d, c); ck = sorted({k for (_, k) in c})
        L.append(f'| {M} | {tag} | {len(ks)} ({len(d)}) | {acc:.1f} | {R[tag]["f2"]} | {R[tag]["f3"] / 1e6:.1f} | {n} | {100 * sum(c.values()) / len(c):.1f} ({len(ck)}) | {dd[0]:+.1f} ± {dd[1]:.1f} |'); J[f'{tag}:{n}'] = dict(acc=acc, cell_acc=100 * sum(c.values()) / len(c), diff=dd[0], se=dd[1], n=dd[2])
open('acc_dp.md', 'w').write('\n'.join(L) + '\n'); json.dump(J, open('acc_dp.json', 'w'), indent=1); print('\n'.join(L))
