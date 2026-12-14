"""E-0118 p1 (4) precision pilot analysis (no verdict). per_unit rows of score118 for arms PK / SPK at caps M (bytes), items of pilot118 (bin per item).
Per cap: accuracy per arm and bin; discordant (item, seed) pairs both directions; per-item 3-seed contrast d_i = mean_k SPK - mean_k PK (mean, SD
over items, SE = SD / sqrt n); cross-cap covariance of d_i; I = mean d(M_lo) - mean d(M_hi), paired bootstrap SE over items (10,000, seed 0), the
analytic SE sqrt((var lo + var hi - 2 cov) / n), and both projected to n = 1,200 (SE x sqrt(n / 1200)); ledger / fallback facts; tok/s per job.
usage: python ana118.py <per_unit.jsonl> <pilot118.json> <timing glob> <out.json>"""
import collections, glob, json, math, random, sys
U = [json.loads(l) for l in open(sys.argv[1])]; P = {x['id']: x for x in json.load(open(sys.argv[2]))}
arm = lambda u: u['arm'].split('_')[0]
caps = sorted({u['M'] for u in U}); KS = sorted({u['k'] for u in U})
V = collections.defaultdict(dict)                                     # (arm, M) -> {(id, k): value}
for u in U: V[(arm(u), u['M'])][(u['id'], u['k'])] = u['value']
items = sorted(P); n = len(items)
def mean(x): return sum(x) / len(x)
def var(x): m = mean(x); return sum((a - m) ** 2 for a in x) / (len(x) - 1)
def cov(x, y): mx, my = mean(x), mean(y); return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (len(x) - 1)
out = dict(n_items=n, seeds=KS, caps=caps, rows=len(U), per_cap={})
missing = {f'{a}@{M}': sum((i, k) not in V[(a, M)] for i in items for k in KS) for a in ('PK', 'SPK') for M in caps}
out['missing'] = missing
d = {}
for M in caps:
    c = {}
    for a in ('PK', 'SPK'):
        c[f'acc_{a}'] = mean([V[(a, M)].get((i, k), 0.0) for i in items for k in KS])
        c[f'acc_{a}_by_bin'] = {b: mean([V[(a, M)].get((i, k), 0.0) for i in items if P[i]['bin'] == b for k in KS]) for b in ('2-4K', '4-8K', '8-12K', '12-16K')}
    pairs = [(V[('SPK', M)].get((i, k), 0.0), V[('PK', M)].get((i, k), 0.0)) for i in items for k in KS]
    c['discordant_SPK_only'] = sum(s > p for s, p in pairs); c['discordant_PK_only'] = sum(p > s for s, p in pairs); c['pairs'] = len(pairs)
    di = [mean([V[('SPK', M)].get((i, k), 0.0) for k in KS]) - mean([V[('PK', M)].get((i, k), 0.0) for k in KS]) for i in items]
    d[M] = di
    c['contrast_mean'] = mean(di); c['contrast_sd_items'] = math.sqrt(var(di)); c['contrast_se'] = math.sqrt(var(di) / n)
    c['contrast_by_bin'] = {b: mean([x for x, i in zip(di, items) if P[i]['bin'] == b]) for b in ('2-4K', '4-8K', '8-12K', '12-16K')}
    c['seed_sd_within_item_mean'] = mean([math.sqrt(var([V[('SPK', M)].get((i, k), 0.0) - V[('PK', M)].get((i, k), 0.0) for k in KS])) for i in items]) if len(KS) > 1 else None
    rows = [u for u in U if u['M'] == M]
    for a in ('PK', 'SPK'):
        ra = [u for u in rows if arm(u) == a]
        c[f'ledger_{a}'] = dict(rows=len(ra), infeasible=sum(u['feasible'] is False for u in ra), over_M=sum(u['ok'] is False for u in ra),
                                max_peak=max((u['ledger_peak'] or 0) for u in ra) if ra else None,
                                max_peak_feasible=max([u['ledger_peak'] for u in ra if u['feasible']] or [0]),
                                evicted_rows=sum((u['evict_rounds'] or 0) > 0 for u in ra), preempted=sum(u['preempted'] > 0 for u in ra),
                                hit_cap=sum(u['hit_cap'] for u in ra), mean_n_gen=mean([u['n_gen'] for u in ra]) if ra else None)
    out['per_cap'][str(M)] = c
if len(caps) == 2:
    lo, hi = caps; I_i = [a - b for a, b in zip(d[lo], d[hi])]
    I = mean(I_i); cv = cov(d[lo], d[hi]); se_an = math.sqrt((var(d[lo]) + var(d[hi]) - 2 * cv) / n)
    rng = random.Random(0); bs = []
    for _ in range(10000):
        s = [I_i[rng.randrange(n)] for _ in range(n)]; bs.append(mean(s))
    se_bs = math.sqrt(var(bs)); bs.sort()
    out['interaction'] = dict(I=I, cov_cross_cap=cv, corr_cross_cap=cv / math.sqrt(var(d[lo]) * var(d[hi])) if var(d[lo]) * var(d[hi]) > 0 else None,
                              se_bootstrap=se_bs, ci95_bootstrap=[bs[250], bs[9749]], se_analytic=se_an, se_if_cov0=math.sqrt((var(d[lo]) + var(d[hi])) / n),
                              projected_se_1200=se_bs * math.sqrt(n / 1200), projected_se_1086=se_bs * math.sqrt(n / 1086),
                              projected_halfwidth_1200=1.96 * se_bs * math.sqrt(n / 1200), I_by_bin={b: mean([x for x, i in zip(I_i, items) if P[i]['bin'] == b]) for b in ('2-4K', '4-8K', '8-12K', '12-16K')})
T = []
for f in glob.glob(sys.argv[3]):
    for l in open(f):
        t = json.loads(l); T.append(dict(file=f.rsplit('/', 1)[-1], arm=t['arm'], sec=round(t['sec']), gen_tokens=t['gen_tokens'], tok_s=round(t['gen_tokens'] / t['sec']), n=t['n'], gpu=t['gpu'],
                                         e113=t.get('e113'), e118=t.get('e118')))
out['timing'] = T
json.dump(out, open(sys.argv[4], 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'timing'}, indent=1)); [print(t['file'], t['arm'], t['sec'], t['tok_s']) for t in T]
