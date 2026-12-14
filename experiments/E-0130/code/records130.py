"""E-0130 step 1: records at the 96 MB cap -> 6-arm table. Reads E-0121 gridfinal (store) per-item rows (pu_*), optional E-0130 rows (grid130/m96).
usage: python3 records130.py <out.json>"""
import json, sys, glob, os, collections, math
G = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121/gridfinal1d/m96'
if not os.path.isdir(G): G = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121/grid/m96'
X = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121/results/grid/p1d'
E130 = sys.argv[2] if len(sys.argv) > 2 else ''
def load(f):
    return [json.loads(l) for l in open(f)]
ARMS = {  # name -> file
 'K3-fp32': f'{G}/pu_K3-fp32.jsonl' if os.path.exists(f'{G}/pu_K3-fp32.jsonl') else '', 'K3-S20': f'{X}/m96_pu_K3-S20.jsonl',
 'PK-fp32': f'{G}/pu_PK-fp32.jsonl', 'PK-S20': f'{X}/m96_pu_PK-S20.jsonl', 'PK432-S20': f'{X}/m96_pu_PK432-S20.jsonl', 'PK432-fp32': f'{G}/pu_PK432-fp32.jsonl'}
for a in ('K3-ALL16', 'PK-ALL16'):
    f = f'{E130}/pu_{a}.jsonl'
    if E130 and os.path.exists(f): ARMS[a] = f
R = {a: load(f) for a, f in ARMS.items() if f and os.path.exists(f)}
def key(r): return (r['id'], r['k'])
def stats(rows, k=None):
    rr = [r for r in rows if k is None or r['k'] == k]; n = len(rr)
    acc = sum(r['value'] for r in rr) / n * 100
    ng = sorted(r['n_gen'] for r in rr); q = lambda p: ng[int(p * (n - 1))]
    return dict(rows=n, acc=round(acc, 1), hit_cap=sum(r['hit_cap'] for r in rr), hit_cap_pct=round(100 * sum(r['hit_cap'] for r in rr) / n, 1),
                mean_n_gen=round(sum(ng) / n), p10=q(.1), p50=q(.5), p90=q(.9), tot_tok=sum(ng), preempted=sum(r['preempted'] for r in rr),
                done_s_max=max(r['t_done'] for r in rr))
def paired(a, b, k=None):
    A = {key(r): r['value'] for r in R[a] if k is None or r['k'] == k}; B = {key(r): r['value'] for r in R[b] if k is None or r['k'] == k}
    ks = sorted(set(A) & set(B)); d = [A[x] - B[x] for x in ks]; n = len(d); m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)); 
    # item-cluster SE (items x seeds): cluster by item
    byi = collections.defaultdict(float)
    for x, v in zip(ks, d): byi[x[0]] += v
    ni = len(byi); per = n / ni; mi = [v / per for v in byi.values()]; mm = sum(mi) / ni
    se_c = math.sqrt(sum((x - mm) ** 2 for x in mi) / (ni - 1) / ni)
    return dict(n=n, diff=round(100 * m, 2), se_row=round(100 * sd / math.sqrt(n), 2), se_item=round(100 * se_c, 2),
                disc=[sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)])
out = dict(arms={a: stats(r) for a, r in R.items()}, arms_k0={a: stats(r, 0) for a, r in R.items()}, paired={}, paired_k0={})
names = list(R)
for a in names:
    for b in names:
        if a < b:
            out['paired'][f'{a} - {b}'] = paired(a, b); out['paired_k0'][f'{a} - {b}'] = paired(a, b, 0)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for a, s in out['arms'].items(): print(a, s)
for a, s in out['paired'].items(): print(a, s)
