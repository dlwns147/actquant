"""E-0153 p5 analysis (login node, CPU): reads scan outputs dir, spec.json, results/p3_lock.json, p4_rule.json. usage p5_ana.py OUTDIR SPEC results/p5_ana.json"""
import sys, json, glob, collections, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, 'code')
out, specf, resf = sys.argv[1:4]
spec = json.load(open(specf)); cells = spec['cells']; CAP = 16384
items = sorted({c.rsplit('|', 1)[0] for c in cells}); ii = {x: i for i, x in enumerate(items)}
ci = np.array([ii[c.rsplit('|', 1)[0]] for c in cells])
F = {}
for f in glob.glob(out + '/all_*.jsonl'):
    F[f] = None
rows = {}  # job -> {cell: rec}
for f in F:
    for l in open(f):
        r = json.loads(l); rows.setdefault(r['job'], {})[r['key']] = r
P = {}
for p, v in spec['plans'].items():
    d = {}
    for j in v['jobs']:
        for k, r in rows.get(j, {}).items(): d.setdefault(k, r)
    assert len(d) == 480, (p, len(d)); P[p] = d
plans = sorted(P); N = len(cells)
def tok(r, key):
    return None if r[key] is None else r[key] / max(r['L'], 1) * r['n_gen']
def arr(p, fn): return np.array([fn(P[p][c]) for c in cells], float)
cap = {p: arr(p, lambda r: r['cap']) for p in plans}
acc = {p: arr(p, lambda r: r['val']) for p in plans}
for p in plans: assert not np.any((cap[p] == 1) & (acc[p] > 0)), p
RIGHT = {p: arr(p, lambda r: r['A'] is not None or r['B'] is not None) for p in plans}
RA = {p: arr(p, lambda r: r['A'] is not None) for p in plans}
ANY = {p: arr(p, lambda r: r['ANY'] is not None) for p in plans}
SW = {p: arr(p, lambda r: np.mean([s is not None for s in r['sw']])) for p in plans}
REP = {p: arr(p, lambda r: r['rep'] is not None) for p in plans}
def stat_tok(r):
    h = [x for x in (r['A'], r['B']) if x is not None]
    return min(h) / max(r['L'], 1) * r['n_gen'] if h else np.nan
ST = {p: arr(p, stat_tok) for p in plans}
def repon(r): return np.nan if r['rep'] is None else r['rep']
RO = {p: arr(p, repon) for p in plans}
# pairs and significance (item-cluster)
def item_mean(x):
    s = np.bincount(ci, weights=x, minlength=120); n = np.bincount(ci, minlength=120); return s / n
pairs = []
for a, b in spec['pairs']:
    d = item_mean(acc[a] - acc[b]); se = d.std(ddof=1) / np.sqrt(120)
    z = d.mean() / se if se > 0 else 0
    if abs(z) > 2:
        w, g = (a, b) if d.mean() < 0 else (b, a)   # worse, better
        pairs.append((w, g, abs(d.mean()) * 100, abs(z)))
print('significant pairs', len(pairs), 'of', len(spec['pairs']))
def share(w, g, wt, num):
    # num: dict plan->array; weights wt over cells (item bootstrap multiplicities)
    gap = (wt * (cap[w] - cap[g])).sum(); nu = (wt * (num[w] * cap[w] - num[g] * cap[g])).sum()
    return nu, gap
def pooled(wt, num, prs=pairs):
    nu = gap = 0
    for w, g, _, _ in prs:
        a, b = share(w, g, wt, num); nu += a; gap += b
    return nu / gap if gap else np.nan
def per_pair(wt, num):
    r = []
    for w, g, _, _ in pairs:
        a, b = share(w, g, wt, num); r.append(a / b if b > 0 else np.nan)
    return np.array(r)
one = np.ones(N)
rng = np.random.default_rng(0)
BS = []
for _ in range(1000):
    mult = np.bincount(rng.integers(0, 120, 120), minlength=120)[ci].astype(float); BS.append(mult)
def ci95(fn):
    v = np.array([fn(m) for m in BS]); return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
R = {}
R['n_pairs_sig'] = len(pairs)
def late(r):
    h = [x for x in (r['A'], r['B']) if x is not None and x >= 200]
    return 1.0 if h else 0.0
LATE = {p: arr(p, late) for p in plans}   # sensitivity: drop statements in the first 200 characters (junk matches such as 'step 1:')
EXC = {p: np.clip(RIGHT[p] - SW[p], -1, 1) for p in plans}  # chance-corrected indicator (expected hit by swap removed)
for nm, num in (('right_AorB', RIGHT), ('right_A', RA), ('any_conclusion', ANY), ('right_chance_corrected', EXC), ('right_AorB_from_char200', LATE)):
    pp = per_pair(one, num)
    R['share_' + nm] = dict(pooled=float(pooled(one, num)), pooled_ci=ci95(lambda m: pooled(m, num)), median_pair=float(np.nanmedian(pp)),
        median_ci=ci95(lambda m: np.nanmedian(per_pair(m, num))), frac_pairs_ge30=float(np.nanmean(pp >= .3)), frac_pairs_lt10=float(np.nanmean(pp < .1)))
# swapped-gold rate in capped rows pooled for sig-pair worse arms
# worse-only capped rows per pair
def classify(p, c_idx):
    out = np.zeros(len(c_idx), int)
    for n, i in enumerate(c_idx):
        r = P[p][cells[i]]
        if r['A'] is not None or r['B'] is not None: out[n] = 1
        elif r['ANY'] is not None: out[n] = 2
        elif r['rep'] is not None: out[n] = 3
        else: out[n] = 4
    return out
PW = []; seen = {}
for w, g, d, z in pairs:
    idx = np.where((cap[w] == 1) & (cap[g] == 0))[0]; PW.append((w, g, idx))
    for i in idx: seen[(w, i)] = 1
cnt_pair = collections.Counter(); cnt_cell = collections.Counter()
for w, g, idx in PW: cnt_pair.update(classify(w, idx).tolist())
sc = collections.defaultdict(list)
for (w, i) in seen: sc[w].append(i)
for w, ix in sc.items(): cnt_cell.update(classify(w, np.array(ix)).tolist())
def bs_cat(use_cells):
    res = {}
    for k in (1, 2, 3, 4):
        def f(m):
            tot = 0; num = 0
            for w, g, idx in PW:
                cl = classify(w, idx); wt = m[idx]; tot += wt.sum(); num += wt[cl == k].sum()
            return num / tot
        res[k] = [f(one), ci95(f)]
    return res
R['worse_only_pair_counts'] = {str(k): cnt_pair[k] for k in (1, 2, 3, 4)}
R['worse_only_cell_counts'] = {str(k): cnt_cell[k] for k in (1, 2, 3, 4)}
R['worse_only_pair_shares'] = {str(k): v for k, v in bs_cat(False).items()}
# positions in worse-only rows
def posinfo():
    st = []; left = []; before = []; 
    for w, g, idx in PW:
        for i in idx:
            r = P[w][cells[i]]; t = ST[w][i]
            if not np.isnan(t):
                st.append(t); left.append(CAP - t)
                if r['rep'] is not None: before.append(r['rep'] < t)
    return st, left, before
st, left, before = posinfo()
R['stated_pos_tokens'] = dict(n=len(st), median=float(np.median(st)), q25=float(np.percentile(st, 25)), q75=float(np.percentile(st, 75)), median_left=float(np.median(left)),
    rep_before_statement=float(np.mean(before)) if before else None, n_with_rep=len(before))
# chance control on worse-only rows
sw_rate = float(np.mean([SW[w][i] for w, g, idx in PW for i in idx])); hit_rate = float(np.mean([RIGHT[w][i] for w, g, idx in PW for i in idx]))
R['worse_only_hit_rate'] = hit_rate; R['worse_only_swapped_rate'] = sw_rate
# reference: finished-correct rows (stated before end)
fc = [(P[p][c]) for p in plans for c in cells if P[p][c]['val'] == 1.0 and not P[p][c]['cap']]
hits = [r for r in fc if r['A'] is not None or r['B'] is not None]
fr = [min(x for x in (r['A'], r['B']) if x is not None) / max(r['L'], 1) for r in hits]
tl = [r['n_gen'] * (1 - f) for r, f in zip(hits, fr)]
R['ref_finished_correct'] = dict(n=len(fc), recall_A=float(np.mean([r['A'] is not None for r in fc])), recall_B=float(np.mean([r['B'] is not None for r in fc])), recall_AorB=len(hits) / len(fc),
   first_stmt_frac_of_length_median=float(np.median(fr)), tokens_after_first_stmt_median=float(np.median(tl)), frac_stated_before_last_10pct=float(np.mean(np.array(fr) < .9)),
   rep_rate=float(np.mean([r['rep'] is not None for r in fc])))
fw = [P[p][c] for p in plans for c in cells if P[p][c]['val'] == 0.0 and not P[p][c]['cap']]
R['ref_finished_wrong'] = dict(n=len(fw), hit_AorB=float(np.mean([r['A'] is not None or r['B'] is not None for r in fw])), hit_A=float(np.mean([r['A'] is not None for r in fw])))
allcap = [P[p][c] for p in plans for c in cells if P[p][c]['cap']]
R['all_capped'] = dict(n=len(allcap), rightAorB=float(np.mean([r['A'] is not None or r['B'] is not None for r in allcap])), rightA=float(np.mean([r['A'] is not None for r in allcap])),
  any=float(np.mean([r['ANY'] is not None for r in allcap])), swapped=float(np.mean([np.mean([s is not None for s in r['sw']]) for r in allcap])), rep=float(np.mean([r['rep'] is not None for r in allcap])))
# per plan table
tab = {}
for p in plans:
    c = cap[p] == 1; n = c.sum()
    f = lambda x: float((x[c]).mean()) if n else None
    k1 = c & (RIGHT[p] == 1); k2 = c & (RIGHT[p] == 0) & (ANY[p] == 1); k3 = c & (RIGHT[p] == 0) & (ANY[p] == 0) & (REP[p] == 1); k4 = c & (RIGHT[p] == 0) & (ANY[p] == 0) & (REP[p] == 0)
    tab[p] = dict(name=spec['plans'][p]['name'], acc=float(acc[p].mean() * 100), cap=float(cap[p].mean() * 100), n_cap=int(n),
      c1=int(k1.sum()), c2=int(k2.sum()), c3=int(k3.sum()), c4=int(k4.sum()), rate_stated_capped=float(k1.sum() / N), rate_never_capped=float((k2 | k3 | k4).sum() / N), rate_noconc_capped=float((k3 | k4).sum() / N),
      swapped_rate_capped=float(SW[p][c].mean()) if n else None)
R['plans'] = tab
a = [tab[p]['acc'] for p in plans]
R['spearman_acc_vs_stated_capped'] = float(spearmanr(a, [tab[p]['rate_stated_capped'] for p in plans])[0])
R['spearman_acc_vs_never_stated_capped'] = float(spearmanr(a, [tab[p]['rate_never_capped'] for p in plans])[0])
R['spearman_acc_vs_noconc_capped'] = float(spearmanr(a, [tab[p]['rate_noconc_capped'] for p in plans])[0])
R['spearman_acc_vs_cap'] = float(spearmanr(a, [tab[p]['cap'] for p in plans])[0])
# gate pairs: 2-4 most separated significant pairs
top = sorted(pairs, key=lambda x: -x[2])[:4]
R['most_separated'] = []
for w, g, d, z in top:
    R['most_separated'].append(dict(worse=spec['plans'][w]['name'], better=spec['plans'][g]['name'], dacc=d, z=z,
       share_right=float(share(w, g, one, RIGHT)[0] / share(w, g, one, RIGHT)[1]), share_any=float(share(w, g, one, ANY)[0] / share(w, g, one, ANY)[1])))
R['pair_list_shares'] = [[spec['plans'][w]['name'], spec['plans'][g]['name'], d, z, float(a_ / b_) if b_ > 0 else None, int(b_)] for w, g, d, z in pairs for a_, b_ in [share(w, g, one, RIGHT)]]
json.dump(R, open(resf, 'w'), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ('plans', 'pair_list_shares')}, indent=1))
