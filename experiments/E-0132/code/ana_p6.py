"""E-0132 p6: uncapped ceiling arms on fresh120 vs capped p3/p4 cells. paired by (item, seed), per-item mean, SE over items.
usage: ana_p6.py <p3 pu> <p4 pu> <p6 pu> <p6 acc dir> [out.md]"""
import json, glob, sys, numpy as np, collections
P3, P4, P6, A6 = sys.argv[1:5]
def load(D, pat):
    d = {}
    for f in glob.glob(f'{D}/{pat}'):
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
def stat(a, b):
    it = collections.defaultdict(list)
    for k in set(a) & set(b): it[k[0]].append(a[k]['value'] - b[k]['value'])
    m = np.array([np.mean(v) for v in it.values()]); n = len(m)
    return f'{100*m.mean():+.1f} ± {100*m.std(ddof=1)/np.sqrt(n):.1f} ({n} items, {sum(len(v) for v in it.values())} pairs)'
acc = lambda d: f'{100*np.mean([r["value"] for r in d.values()]):.1f}' if d else 'n/a'
U = {a: load(P6, f'pu_{a}_unc_k*.jsonl') for a in ('BF16FP', 'BF16S30', 'K3FP', 'K3S30')}
out = ['### uncapped arms (fresh 120 x seed 0,1, cap 16384, no eviction)\n\n| arm | rows | acc % | hit_cap % | preempted rows |\n|---|---|---|---|---|']
nm = {'BF16FP': '(a) bf16 KV + fp32 state', 'K3FP': '(b) K3 KV + fp32 state', 'K3S30': '(c) K3 KV + S30', 'BF16S30': '(d) bf16 KV + S30'}
for a in ('BF16FP', 'K3FP', 'K3S30', 'BF16S30'):
    r = list(U[a].values()); out.append(f'| {nm[a]} | {len(r)} | {acc(U[a])} | {100*np.mean([x["hit_cap"] for x in r]):.1f} | {sum(1 for x in r if x.get("preempted"))} |')
C = {}
for cap in (96, 128):
    C[cap] = {'K3-S30': load(P3, f'pu_K3-S30_m{cap}_k*.jsonl'), 'K3-S20': load(P3, f'pu_K3-S20_m{cap}_k*.jsonl'), 'KIVI (K3-fp32)': load(P3, f'pu_K3-fp32_m{cap}_k*.jsonl'), 'GGA+PW (K3-ALL16)': load(P4, f'pu_K3-ALL16_m{cap}_k*.jsonl')}
out.append('\n### capped cells (p3/p4, same fresh rows)\n\n| cell | 96 MB acc % | 128 MB acc % |\n|---|---|---|')
for c in C[96]: out.append(f'| {c} | {acc(C[96][c])} | {acc(C[128][c])} |')
out.append('\n### ceiling arm − capped cell (pt ± paired SE over items)\n\n| arm | cell | cap 96 | cap 128 |\n|---|---|---|---|')
for a in ('BF16FP', 'K3FP', 'K3S30', 'BF16S30'):
    for c in C[96]: out.append(f'| {nm[a]} | {c} | {stat(U[a], C[96][c])} | {stat(U[a], C[128][c])} |')
out.append('\n### contrasts between measured arms (descriptive; not an additive model)\n\n| contrast | pt ± SE |\n|---|---|')
for lab, x, y in [('(i) model ceiling (a) − GGA+PW@96', U['BF16FP'], C[96]['GGA+PW (K3-ALL16)']), ('(i) model ceiling (a) − GGA+PW@128', U['BF16FP'], C[128]['GGA+PW (K3-ALL16)']),
    ('(ii) KV-quant loss a − b (fp32 state)', U['BF16FP'], U['K3FP']), ('(ii) KV-quant loss d − c (S30)', U['BF16S30'], U['K3S30']),
    ('(iii) state-quant loss a − d (bf16 KV)', U['BF16FP'], U['BF16S30']), ('(iii) state-quant loss b − c (K3 KV)', U['K3FP'], U['K3S30']),
    ('(iv) cap/eviction loss c − K3-S30@96', U['K3S30'], C[96]['K3-S30']), ('(iv) cap/eviction loss c − K3-S30@128', U['K3S30'], C[128]['K3-S30'])]:
    out.append(f'| {lab} | {stat(x, y)} |')
out.append('\n### timing\n')
for a in U:
    tot = 0
    for f in glob.glob(f'{A6}/timing_{a}_unc_k*.jsonl'):
        for l in open(f): tot += json.loads(l).get('sec', 0)
    out.append(f'- {a}: {tot/60:.1f} min engine time (sum of seeds)')
s = '\n'.join(out); print(s)
if len(sys.argv) > 5: open(sys.argv[5], 'w').write(s + '\n')
