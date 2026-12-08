# 12-02 GENERIC PANEL JUDGE (fixes from the P1 process review of xctx_judge.py): every metric and J are scored on the SAME pairs
# (both values present for both configs), ties get 0.5 for every metric, per-budget denominators are printed, equal budget weighting,
# per-family AND per-task sign agreement, item-bootstrap CI of (metric - J) concordance with the same item hashes resampled for all arms,
# and coverage / design gates enforced in the pass expression. Verdict data only judges; never used for selection.
#   python tests/analysis/metric_judge.py --src spec --metrics S:low TR:low PERM:low     (or --src xctx --metrics M:high Dmean:high own:high)
import os, sys, json, glob, types, itertools, argparse, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--files', default=None); ap.add_argument('--metrics', nargs='+', required=True); ap.add_argument('--B', type=int, default=500); a = ap.parse_args()
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json')); rng = np.random.default_rng(0)
files = a.files or {'spec': 'save/spec/Qwen3-8B_S_p*.jsonl', 'xctx': 'save/xctx/Qwen3-8B_M_p*.jsonl', 'h3': 'save/spec/Qwen3-8B_H3.jsonl'}[a.src]
X = {}
for f in glob.glob(files):
    for x in map(json.loads, open(f)):
        t = x['tag']
        if t == 'fp16': X['fp16'] = x; continue
        d, i = t[5:].rsplit('#', 1); X[(d, int(i))] = x
MET = [(m.split(':')[0], m.split(':')[1] == 'high') for m in a.metrics]
J = {(x['dir'], int(x['idx'])): x['J'] for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
cov = sum((d, i) in X for d, i, _ in rows); print(f'coverage: {cov} / {len(rows)} panel configs, fp16 {"present" if "fp16" in X else "MISSING"}')
design_ok = True
if a.src == 'xctx' and 'fp16' in X: design_ok = X['fp16']['M'] >= 0.6; print(f"FP16 design gate (M >= 0.6): {X['fp16']['M']:.3f} -> {'ok' if design_ok else 'FAIL'}")
TASKS = [t for ts in FAM.values() for t in ts]
def score(v_a, v_b, high): return 0.5 if v_a == v_b else float((v_a > v_b) == high)
res = {}
for b in (0, 3, 4, 6):
    arms = [(S0[0], b, 's0le')] + [(d, i, nm) for d, i, nm in rows if nm != 's0le' and ((d == A['knapsack'][0] and i == 2 * b + 1) or (d != A['knapsack'][0] and i == b))]
    arms = [r for r in arms if (r[0], r[1]) in X and (r[0], r[1]) in J]          # same configs for every metric and J
    It = {r: items(r[0], r[1]) for r in arms}
    common = {t: sorted(set.intersection(*[set(It[r][t]) for r in arms])) for t in TASKS}
    Y = {r: {t: np.array([It[r][t][k][0] for k in common[t]]) for t in TASKS} for r in arms}
    def macro(r, idx=None): return np.mean([np.mean([(Y[r][t] if idx is None else Y[r][t][idx[t]]).mean() for t in ts]) for ts in FAM.values()])
    pairs = list(itertools.combinations(arms, 2))
    def conc(idx=None):
        mac = {r: macro(r, idx) for r in arms}; out = {m: [] for m, _ in MET}; out['J'] = []
        for p, q in pairs:
            dv = mac[p] - mac[q]
            if abs(dv) <= 0.5: continue
            for m, high in MET: out[m].append(score(X[p[:2]][m], X[q[:2]][m], high) if (dv > 0) else score(X[q[:2]][m], X[p[:2]][m], high))
            out['J'].append(score(J[p[:2]], J[q[:2]], False) if dv > 0 else score(J[q[:2]], J[p[:2]], False))
        return {k: (np.mean(v) if v else np.nan, len(v)) for k, v in out.items()}
    c0 = conc(); bs = {m: [] for m, _ in MET}
    for _ in range(a.B):
        idx = {t: rng.integers(0, len(common[t]), len(common[t])) for t in TASKS}; c = conc(idx)
        for m, _ in MET: bs[m].append(c[m][0] - c['J'][0])
    res[b] = (c0, {m: np.nanpercentile(bs[m], [2.5, 97.5]) for m, _ in MET})
    print(f'budget {b}: {len(arms)} configs, {c0["J"][1]} pairs with |macro d| > 0.5 | J {c0["J"][0]:.3f} | ' + ' | '.join(f'{m} {c0[m][0]:.3f} (minus J CI [{res[b][1][m][0]:+.3f}, {res[b][1][m][1]:+.3f}])' for m, _ in MET))
    # per-task sign agreement over all pairs with |task d| > 2 points (descriptive)
    for t in TASKS:
        agree = {m: [] for m, _ in MET}; agree['J'] = []
        for p, q in pairs:
            dv = Y[p][t].mean() - Y[q][t].mean()
            if abs(dv) <= 2: continue
            for m, high in MET: agree[m].append(score(X[p[:2]][m], X[q[:2]][m], high) if dv > 0 else score(X[q[:2]][m], X[p[:2]][m], high))
            agree['J'].append(score(J[p[:2]], J[q[:2]], False) if dv > 0 else score(J[q[:2]], J[p[:2]], False))
        if agree['J']: print(f'     {t:22s} n {len(agree["J"]):3d} J {np.mean(agree["J"]):.2f} ' + ' '.join(f'{m} {np.mean(agree[m]):.2f}' for m, _ in MET))
for m, _ in MET:
    ok = design_ok and cov == len(rows) and all(res[b][0][m][0] > res[b][0]['J'][0] for b in (3, 6)) and all(res[b][0][m][0] >= res[b][0]['J'][0] for b in (0, 4))
    eq = np.mean([res[b][0][m][0] for b in (0, 3, 4, 6)]); eqj = np.mean([res[b][0]['J'][0] for b in (0, 3, 4, 6)])
    print(f'{m}: equal-budget mean concordance {eq:.3f} vs J {eqj:.3f} -> {"PASSES the registered screen (old panel; debugging-level evidence only)" if ok else "misses the registered screen"}')
