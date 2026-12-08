# 11-28 (zero GPU) WHY NO SINGLE READING BEATS J, AND A TASK-ROBUST ALTERNATIVE. Under the 4b second-order model every output-divergence
# metric on an input distribution D prices each part by D's sensitivity profile; each benchmark family prices parts by its own. The
# calibration families disagree (RULER vs LBE pair agreement 0.26), so one D can match one family's price vector, not all; the verdict's
# families are UNSEEN families. The right offline proxy for 'better on the verdict' is therefore 'better on a held-out family'.
# Method (no constant set by hand): for each calibration family f (RULER niah / vt / aggregation / qa, LBE hotpotqa / 2wikimqa /
# passage_count / passage_retrieval_en; Qwen3, 76 configs with both) a pair-level ridge model of d(score_f) on d(features), features =
# per-depth-third attention / MLP / KV bits, K / V keep, ln J, reverse KL, entropy gap; penalty by inner CV. Leave ONE FAMILY OUT: from the
# other 7 family models form (i) the task-average preference mean_f z_f(d) and (ii) the GROUP-DRO preference min_f z_f(d) (prefer a over b
# by the least favourable family; z_f = prediction / its sd). Judge both against J on the held-out family's pairs (config bootstrap).
import os, sys, csv, json, types, hashlib, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
x_ = open('tests/analysis/xmodel_metric.py').read(); exec(x_[:x_.index('P = {}')])
l_ = open('tests/analysis/lbe_read.py').read(); exec(l_[l_.index('def lbe'):l_.index("m = 'Qwen3-8B'")])
LT = ('hotpotqa', '2wikimqa', 'passage_count', 'passage_retrieval_en')
m = 'Qwen3-8B'; cfg = json.load(open(CF[m]))[m]; S_ = load(m); rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S_.get((D, r['idx']))
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
        le = lbe(D, r['idx'], per=True)
        if le is None: continue
        R_ = {}
        for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
        if not all(t in R_ for ts in FAM for t in ts): continue
        seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        fams = [100 * np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM] + list(le)
        rows.append((M, fams, feats(x)['_X'] + comp(a, cfg)))
FN = ['R_niah', 'R_vt', 'R_aggr', 'R_qa', 'L_hotpot', 'L_2wiki', 'L_pcount', 'L_pretr']
n = len(rows); M = np.array([r[0] for r in rows]); Y = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows])
pr = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = pr.T; dX = X[A] - X[B]; dY = Y[A] - Y[B]
sd = dX.std(0) + 1e-9
def ridge(Z, y, lams=np.logspace(-2, 4, 13), k=5, rng=np.random.default_rng(0)):
    idx = rng.permutation(len(y)); Fo = np.array_split(idx, k); best = None
    for lam in lams:
        e = 0
        for f in Fo:
            tr = np.setdiff1d(idx, f); w = np.linalg.solve(Z[tr].T @ Z[tr] + lam * np.eye(Z.shape[1]), Z[tr].T @ y[tr]); e += ((Z[f] @ w - y[f]) ** 2).sum()
        best = (e, lam) if best is None or e < best[0] else best
    return np.linalg.solve(Z.T @ Z + best[1] * np.eye(Z.shape[1]), Z.T @ y)
Z = dX / sd; W = [ridge(Z, dY[:, f]) for f in range(len(FN))]; Pz = np.column_stack([Z @ w for w in W]); Pz = Pz / Pz.std(0)
print(f'== Qwen3: {n} configs, {len(pr)} equal-memory pairs, {len(FN)} calibration families; held-out-family agreement (config bootstrap 2000)')
rg = np.random.default_rng(1); res = []
for h in range(len(FN)):
    o = [f for f in range(len(FN)) if f != h]; avg, dro, jj = Pz[:, o].mean(1), Pz[:, o].min(1) * 0 + np.where(np.abs(Pz[:, o].min(1)) > np.abs(Pz[:, o].max(1)), Pz[:, o].min(1), Pz[:, o].max(1)), -dX[:, 0]
    # Group-DRO preference: the family prediction with the largest |value| in the unfavourable direction decides only when families conflict;
    # implemented as: if all families agree in sign, use the smallest-magnitude (least favourable) one; else use the one opposing the majority.
    s = np.sign(Pz[:, o]); allpos, allneg = (s > 0).all(1), (s < 0).all(1)
    dro = np.where(allpos, Pz[:, o].min(1), np.where(allneg, Pz[:, o].max(1), 0.0))
    y = dY[:, h]; bs = []
    for _ in range(2000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); w = (u[A] * u[B]).astype(float)
        if w.sum(): bs.append((agree(y, avg, w) - agree(y, jj, w), agree(y, dro, w) - agree(y, jj, w)))
    bs = np.array(bs); res.append((agree(y, avg) - agree(y, jj), agree(y, dro) - agree(y, jj)))
    print(f'  held out {FN[h]:9s}: J {agree(y, jj):+.3f} | task-average {agree(y, avg):+.3f} (minus J {res[-1][0]:+.3f} [{np.percentile(bs[:, 0], 2.5):+.3f}, {np.percentile(bs[:, 0], 97.5):+.3f}]) '
          f'| Group-DRO {agree(y, dro):+.3f} (minus J {res[-1][1]:+.3f} [{np.percentile(bs[:, 1], 2.5):+.3f}, {np.percentile(bs[:, 1], 97.5):+.3f}])')
r = np.array(res); print(f'  mean over held-out families: task-average minus J {r[:, 0].mean():+.3f} (positive in {int((r[:, 0] > 0).sum())}/8), Group-DRO minus J {r[:, 1].mean():+.3f} (positive in {int((r[:, 1] > 0).sum())}/8)')
# --- v2 (same night, before reading v1 as a result): v1 fitted the other families' models on the SAME configs it then scores, so the
# predictor could carry config-specific facts learned from other families' labels. v2 holds out BOTH the family and the configs:
# 200 random 2-fold config splits (incl. config bootstrap); family models fitted on training-config pairs only; scored on test-config pairs
# of the held-out family; task-average only (Group-DRO lost in v1).
print('-- v2: held-out family AND held-out configs (200 splits)')
rg = np.random.default_rng(2); out = {f: [] for f in range(len(FN))}
for t in range(200):
    u = np.bincount(rg.integers(n, size=n) if t else np.arange(n), minlength=n); half = rg.random(n) < 0.5
    for hc in (half, ~half):
        trc = (~hc) & (u > 0); tec = hc & (u > 0); ktr = trc[A] & trc[B]; kte = tec[A] & tec[B]
        if ktr.sum() < 30 or kte.sum() < 10: continue
        wtr = np.sqrt((u[A] * u[B])[ktr].astype(float)); Ztr = Z[ktr] * wtr[:, None]
        Wf = [ridge(Ztr, dY[ktr, f] * wtr) for f in range(len(FN))]; Pt = np.column_stack([Z[kte] @ w for w in Wf]); Pt = Pt / (Pt.std(0) + 1e-12)
        ww = (u[A] * u[B])[kte].astype(float)
        for h in range(len(FN)):
            o = [f for f in range(len(FN)) if f != h]; y = dY[kte, h]
            out[h].append(agree(y, Pt[:, o].mean(1), ww) - agree(y, -dX[kte, 0], ww))
med = []
for h in range(len(FN)):
    v = np.array(out[h]); med.append(np.median(v)); print(f'  held out {FN[h]:9s}: task-average minus J {np.median(v):+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]')
print(f'  mean over families {np.mean(med):+.3f}, positive in {int((np.array(med) > 0).sum())}/8')
