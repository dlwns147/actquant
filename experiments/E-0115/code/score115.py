"""E-0115: score rows (PK from run115pk, SnapKV-D b arms from run113) with E-0111's MATH scorer finalize87.score(row,16384,tok); then calib.json (written first) and pilot_se.json.
  tf5 env (source E-0098 env.sh; cd $TF5): python score115.py <rows dir> <results dir>"""
import collections, glob, json, os, sys, math, itertools
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
d, R = sys.argv[1], sys.argv[2]; os.makedirs(R, exist_ok=True)
U = []
for fn in sorted(glob.glob(f'{d}/*.jsonl')):
    if os.path.basename(fn).startswith('timing'): continue
    for l in open(fn):
        r = json.loads(l); r.setdefault('model', 'hybrid'); r['bench'] = 'math'; r['n_gen'] = r.get('n_gen', r['n_tokens']); r.setdefault('contest', 'math')
        sc = F.score(r, 16384, tok)
        arm = 'PK' if r['arm'].startswith('PK') else f"b{r['b']}"
        U.append(dict(arm=arm, id=r['id'], k=r['k'], correct=float(sc['correct']), n_gen=r['n_gen'], hit_cap=bool(r['hit_cap']), preempted=r.get('preempted', 0)))
with open(f'{R}/per_unit.jsonl', 'w') as f:
    for u in U: f.write(json.dumps(u) + '\n')
A = collections.defaultdict(dict)
for u in U: A[u['arm']][(u['id'], u['k'])] = u
arms = ['PK', 'b2', 'b3', 'b4', 'b8']
stat = {}
for a in arms:
    v = list(A[a].values()); n = len(v)
    stat[a] = dict(n=n, acc=sum(x['correct'] for x in v) / max(n, 1), cap_rate=sum(x['hit_cap'] for x in v) / max(n, 1), mean_len=sum(x['n_gen'] for x in v) / max(n, 1),
                   preempted=sum(1 for x in v if x['preempted']), acc_by_k={k: sum(x['correct'] for x in v if x['k'] == k) / max(1, sum(1 for x in v if x['k'] == k)) for k in range(4)})
# 1. calibration (rule fixed in prereg): argmax accuracy over {2,3,4,8}; ties -> fewer bits
bs = [2, 3, 4, 8]; best = max(bs, key=lambda b: (round(stat[f'b{b}']['acc'], 12), -b))
json.dump(dict(rule='argmax accuracy over b in {2,3,4,8} on the 240 runs; ties -> fewer bits', b_cal=best, acc={b: stat[f'b{b}']['acc'] for b in bs}, n={b: stat[f'b{b}']['n'] for b in bs},
               cap_rate={b: stat[f'b{b}']['cap_rate'] for b in bs}, mean_len={b: stat[f'b{b}']['mean_len'] for b in bs}, PK_acc=stat['PK']['acc'], arm_stats=stat), open(f'{R}/calib.json', 'w'), indent=1)
# 2. precision
def var(x, ddof=1): m = sum(x) / len(x); return sum((t - m) ** 2 for t in x) / (len(x) - ddof)
pil = {}
ids = sorted({i for i, _ in A['PK']})
for b in bs:
    a = f'b{b}'; D = {}
    for i in ids:
        row = [A[a][(i, k)]['correct'] - A['PK'][(i, k)]['correct'] for k in range(4) if (i, k) in A[a] and (i, k) in A['PK']]
        if len(row) == 4: D[i] = row
    n = len(D); allD = [t for r in D.values() for t in r]
    mean_d = sum(allD) / len(allD); var_total = var(allD, 0)
    var_within = sum(var(r) for r in D.values()) / n                    # mean within-item (across samples) variance, ddof 1
    item_means = [sum(r) / 4 for r in D.values()]; var_means = var(item_means)
    var_between = max(0.0, var_means - var_within / 4)                  # true between-item component (item mean of 4 = between + within/4)
    N = 1086
    se = math.sqrt((var_between + var_within / 3) / N); se_naive = math.sqrt((var_means + var_within / 3) / N); se_worst = math.sqrt(var_total / N)
    disc = sum(1 for t in allD if t != 0) / len(allD)
    cors = []
    for k1, k2 in itertools.combinations(range(4), 2):
        x = [r[k1] for r in D.values()]; y = [r[k2] for r in D.values()]; mx, my = sum(x) / n, sum(y) / n
        sx = sum((t - mx) ** 2 for t in x); sy = sum((t - my) ** 2 for t in y); cors.append(sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(sx * sy) if sx > 0 and sy > 0 else float('nan'))
    pil[a] = dict(n_items=n, mean_diff_vs_PK=mean_d, mean_diff_per_k=[sum(r[k] for r in D.values()) / n for k in range(4)], discordance_rate_per_sample=disc,
                  frac_items_with_nonzero_mean_d=sum(1 for m in item_means if m != 0) / n, cross_sample_corr_of_item_diffs=dict(pairs=cors, mean=sum(cors) / len(cors)),
                  var_total_per_sample=var_total, var_within=var_within, var_item_means_of_4=var_means, var_between=var_between,
                  icc=var_between / (var_between + var_within) if var_between + var_within > 0 else None,
                  SE_3seed_mean_n1086=se, SE_3seed_mean_n1086_naive_item_mean_var=se_naive, SE_worst_case_3_seeds_repeat_one_sample_n1086=se_worst, N=N,
                  formula='SE = sqrt((var_between + var_within/3)/N); worst = sqrt(var_total/N)')
json.dump(pil, open(f'{R}/pilot_se.json', 'w'), indent=1)
print(json.dumps(dict(calib_b=best, stat={a: {k: v for k, v in s.items() if k != 'acc_by_k'} for a, s in stat.items()}), indent=1))
for a, p in pil.items(): print(a, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items() if k in ('mean_diff_vs_PK', 'discordance_rate_per_sample', 'var_between', 'var_within', 'SE_3seed_mean_n1086', 'SE_worst_case_3_seeds_repeat_one_sample_n1086')}, 'corr', round(p['cross_sample_corr_of_item_diffs']['mean'], 3))
