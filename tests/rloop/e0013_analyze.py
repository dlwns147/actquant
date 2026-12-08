"""E-0013 (rloop iter 26, S7): panel counts, joint cluster bootstrap, prevalence bounds, format-failure shares, logit margins (CPU).
Inputs: <res>/lock.json, <res>/main/<budget>/*.jsonl (one file per scored configuration; the knapsack file is knap7 / knap13).
Definitions (prereg): D(cfg) = equal-weighted mean over the six tasks of the mean per-cluster paired difference (cfg - knapsack, same
budget, same clusters). Panel winner: D >= 0. W_b = # winners among the n draws at budget b. panel_winners_max_over_budgets =
max(W_5.155, W_5.762); c0046_exceedance_flag = 1 if any W_b >= k(n). Bootstrap: B = 2000 resamples; each draws clusters with replacement
within each task, ONE draw shared by every configuration, the knapsack and both budgets; reproduction rate of a claim = share of resamples
whose decision event (C-0038: W = 0 at both budgets; C-0046: some W_b >= k) equals the observed one.
    python3 -u tests/rloop/e0013_analyze.py <res_dir> [--B 2000]"""
import argparse, glob, json, math, os, re, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('res'); ap.add_argument('--B', type=int, default=2000); ap.add_argument('--sub', default='main'); a = ap.parse_args()
R = a.res; OUT = os.path.join(R, 'analysis' if a.sub == 'main' else f'analysis_{a.sub}'); os.makedirs(OUT, exist_ok=True)
LOCK = json.load(open(os.path.join(R, 'lock.json'))); n, k = LOCK['n'], LOCK['k']
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
BUD = {'5.155': 'knap7', '5.762': 'knap13'}; NLAB = {'icl_banking77': 77, 'icl_clinic150': 151}
UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
def P(*x): print(*x, flush=True)

def fmt_fail(r):
    out = (r.get('output') or '').strip(); po = r.get('parsed_output'); po = '' if po is None else str(po).strip()
    if not out: return 'empty'
    if r.get('hit_max'): return 'max_tokens'
    if r['task'] in NLAB:
        if not (po.isdigit() and 0 <= int(po) < NLAB[r['task']]): return 'non_label'
    if r['task'] == 'json_kv' and not UUID.match(po.strip('"\' .').lower()): return 'invalid_key'
    return None

def load_budget(b):
    files = sorted(glob.glob(os.path.join(R, a.sub, b, '*.jsonl'))); C = {}
    for f in files:
        rows = [json.loads(x) for x in open(f)]; C[rows[0]['cfg']] = {(r['task'], r['cluster']): r for r in rows}
    return C
DATA = {b: load_budget(b) for b in BUD}
CL = {t: sorted({c for (tt, c) in DATA['5.155'][BUD['5.155']] if tt == t}) for t in TASKS}
for b, kn in BUD.items():
    for name, rows in DATA[b].items():
        assert set(rows) == set(DATA[b][kn]), f'{b} {name}: item set differs from the knapsack'
    assert {t: sorted({c for (tt, c) in DATA[b][kn] if tt == t}) for t in TASKS} == CL, 'budgets use different clusters'
DRAWS = {b: sorted(x for x in DATA[b] if x != BUD[b] and not x.startswith('s0le')) for b in BUD}
for b in BUD: assert len(DRAWS[b]) == n, f'{b}: {len(DRAWS[b])} draws scored, locked n = {n}'
def score_mat(b, name):          # task -> vector over clusters CL[t]
    return {t: np.array([DATA[b][name][(t, c)]['score'] for c in CL[t]], float) for t in TASKS}
S = {b: {nm: score_mat(b, nm) for nm in DATA[b]} for b in BUD}
def Dval(b, nm, idx=None):
    kn = BUD[b]; v = []
    for t in TASKS:
        d = S[b][nm][t] - S[b][kn][t]
        v.append(d.mean() if idx is None else d[idx[t]].mean(axis=-1))
    return np.mean(v, axis=0)

# ---------------- sanity 2: self-comparison, sanity 4: planted effect
rng = np.random.default_rng(2026)
IDX = {t: rng.integers(0, len(CL[t]), size=(a.B, len(CL[t]))) for t in TASKS}
SAN = {}
for b, kn in BUD.items():
    obs = Dval(b, kn); boot = Dval(b, kn, IDX)
    per_task = [float((S[b][kn][t] - S[b][kn][t]).max()) for t in TASKS]
    SAN[f'self_compare_{b}'] = dict(D=float(obs), max_abs_task_diff=max(abs(x) for x in per_task), max_abs_boot=float(np.abs(boot).max()), counts_as_match=bool(obs >= 0),
                                   ok=bool(obs == 0 and max(abs(x) for x in per_task) == 0 and np.abs(boot).max() == 0 and obs >= 0))
b0 = '5.155'; donor = DRAWS[b0][0]; kn = BUD[b0]
for t in TASKS:                                                 # synthetic config: knapsack + 0.02 + the donor draw's centred per-cluster differences
    d = S[b0][donor][t] - S[b0][kn][t]; S[b0]['_planted'] = S[b0].get('_planted', {}); S[b0]['_planted'][t] = S[b0][kn][t] + 0.02 + (d - d.mean())
pl_obs = Dval(b0, '_planted'); pl_boot = Dval(b0, '_planted', IDX); lo, hi = np.percentile(pl_boot, [2.5, 97.5])
SAN['planted_+2pt'] = dict(planted=0.02, D_obs=float(pl_obs), ci95=[float(lo), float(hi)], ok=bool(lo <= 0.02 <= hi and abs(pl_obs - 0.02) < 1e-12))
del S[b0]['_planted']
SAN['ok'] = all(v['ok'] for v in SAN.values() if isinstance(v, dict))
P('[sanity]', json.dumps(SAN))

# ---------------- observed counts and bootstrap
RES = {'n': n, 'k': k, 'budgets': {}}
Wobs, Wboot = {}, {}
for b in BUD:
    Dobs = {nm: float(Dval(b, nm)) for nm in DRAWS[b]}; Db = {nm: Dval(b, nm, IDX) for nm in DRAWS[b]}
    Wobs[b] = sum(v >= 0 for v in Dobs.values()); Wboot[b] = np.sum([Db[nm] >= 0 for nm in DRAWS[b]], axis=0)
    per = {}
    for nm in DRAWS[b]:
        lo, hi = np.percentile(Db[nm], [2.5, 97.5])
        per[nm] = dict(D=Dobs[nm], ci95=[float(lo), float(hi)], near_zero=bool(lo <= 0 <= hi), winner=Dobs[nm] >= 0,
                       task_diff={t: float((S[b][nm][t] - S[b][BUD[b]][t]).mean()) for t in TASKS},
                       memory_bytes=next(iter(DATA[b][nm].values()))['memory_bytes'])
    RES['budgets'][b] = dict(W=int(Wobs[b]), n_near_zero=sum(v['near_zero'] for v in per.values()), configs=per,
                             knapsack_task_means={t: float(S[b][BUD[b]][t].mean()) for t in TASKS},
                             knapsack_memory_bytes=next(iter(DATA[b][BUD[b]].values()))['memory_bytes'],
                             W_boot_quantiles={q: float(np.percentile(Wboot[b], q)) for q in (2.5, 50, 97.5)})
ev38_obs = Wobs['5.155'] == 0 and Wobs['5.762'] == 0; ev38_b = (Wboot['5.155'] == 0) & (Wboot['5.762'] == 0)
ev46_obs = Wobs['5.155'] >= k or Wobs['5.762'] >= k; ev46_b = (Wboot['5.155'] >= k) | (Wboot['5.762'] >= k)
RES['C-0038'] = dict(event='W = 0 at both budgets', observed=bool(ev38_obs), reproduction_rate=float(np.mean(ev38_b == ev38_obs)))
RES['C-0046'] = dict(event=f'some W_b >= k = {k}', observed=bool(ev46_obs), reproduction_rate=float(np.mean(ev46_b == ev46_obs)))
RES['panel_winners_max_over_budgets'] = int(max(Wobs.values())); RES['c0046_exceedance_flag'] = int(ev46_obs)

# ---------------- prevalence bounds (N_b ~ 1e228-1e231 >> n: the hypergeometric bound equals the binomial Clopper-Pearson bound)
from scipy.stats import beta
def cp(x, nn, conf):
    lo = 0.0 if x == 0 else float(beta.ppf(1 - conf, x, nn - x + 1)); hi = 1.0 if x == nn else float(beta.ppf(conf, x + 1, nn - x)); return lo, hi
for b in BUD:
    x = Wobs[b]; RES['budgets'][b]['prevalence'] = dict(point=x / n, one_sided_95=dict(zip(('lower', 'upper'), cp(x, n, 0.95))),
                                                        simultaneous_97_5=dict(zip(('lower', 'upper'), cp(x, n, 0.975))),
                                                        note='finite-population correction negligible (N_b >= 1e228 configurations)')

# ---------------- token / logit qualification: winners and the nearest miss per budget
def item_w(t): return 1.0 / (len(TASKS) * len(CL[t]))
QUAL = {}
for b in BUD:
    kn = BUD[b]; per = RES['budgets'][b]['configs']
    winners = [nm for nm in DRAWS[b] if per[nm]['winner']]; misses = [nm for nm in DRAWS[b] if not per[nm]['winner']]
    near = max(misses, key=lambda nm: per[nm]['D']) if misses else None
    for nm in winners + ([near] if near else []):
        net, ff_gain = 0.0, 0.0; won, lost = [], []; ffc = {'cfg': {}, 'knap': {}}
        for t in TASKS:
            for c in CL[t]:
                rc, rk = DATA[b][nm][(t, c)], DATA[b][kn][(t, c)]; d = (rc['score'] - rk['score']) * item_w(t); net += d
                fc, fk = fmt_fail(rc), fmt_fail(rk)
                if fc: ffc['cfg'][fc] = ffc['cfg'].get(fc, 0) + 1
                if fk: ffc['knap'][fk] = ffc['knap'].get(fk, 0) + 1
                if fk and not fc: ff_gain += d
                if t in NLAB and rc['score'] != rk['score']:
                    mc = rc['top20_logits'][0] - rc['top20_logits'][1]; mk = rk['top20_logits'][0] - rk['top20_logits'][1]
                    (won if rc['score'] > rk['score'] else lost).append(dict(task=t, cfg_margin=mc, knap_margin=mk))
        share = ff_gain / net if net > 0 else None
        gt = {t: dict(cfg_mean_tokens=float(np.mean([DATA[b][nm][(t, c)]['generated_tokens'] for c in CL[t]])),
                      knap_mean_tokens=float(np.mean([DATA[b][kn][(t, c)]['generated_tokens'] for c in CL[t]]))) for t in TASKS}
        QUAL[f'{b}:{nm}'] = dict(role='winner' if nm in winners else 'nearest_miss', D=per[nm]['D'], net_item_gain=net, format_gain=ff_gain,
                                 format_share=share, format_driven=bool(share is not None and share >= 0.5), format_failures=ffc, generated_tokens=gt,
                                 icl_items_won=len(won), icl_items_lost=len(lost),
                                 icl_margin_won_mean=dict(cfg=float(np.mean([x['cfg_margin'] for x in won])) if won else None, knap=float(np.mean([x['knap_margin'] for x in won])) if won else None),
                                 icl_margin_lost_mean=dict(cfg=float(np.mean([x['cfg_margin'] for x in lost])) if lost else None, knap=float(np.mean([x['knap_margin'] for x in lost])) if lost else None))
RES['qualification'] = QUAL
# knapsack format failures and token counts per task (both budgets)
RES['knapsack_outputs'] = {b: {t: dict(format_failures=sum(1 for c in CL[t] if fmt_fail(DATA[b][BUD[b]][(t, c)])),
                                       mean_generated_tokens=float(np.mean([DATA[b][BUD[b]][(t, c)]['generated_tokens'] for c in CL[t]])))
                                   for t in TASKS} for b in BUD}
RES['sanity'] = SAN
json.dump(RES, open(os.path.join(OUT, 'analysis.json'), 'w'), indent=1, default=float)
np.savez_compressed(os.path.join(OUT, 'bootstrap_W.npz'), **{f'W_{b}': Wboot[b] for b in BUD})
with open(os.path.join(OUT, 'per_config.csv'), 'w') as f:
    f.write('budget,config,D,ci_lo,ci_hi,near_zero,winner,memory_bytes,' + ','.join(f'd_{t}' for t in TASKS) + '\n')
    for b in BUD:
        for nm, v in RES['budgets'][b]['configs'].items():
            f.write(f"{b},{nm},{v['D']},{v['ci95'][0]},{v['ci95'][1]},{int(v['near_zero'])},{int(v['winner'])},{v['memory_bytes']}," + ','.join(str(v['task_diff'][t]) for t in TASKS) + '\n')
if a.sub == 'main':
    json.dump({'panel_winners_max_over_budgets': {'uniform_sample': [RES['panel_winners_max_over_budgets']]},
               'c0046_exceedance_flag': {'uniform_sample': [RES['c0046_exceedance_flag']]}}, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
P('[result]', json.dumps({b: dict(W=RES['budgets'][b]['W'], near_zero=RES['budgets'][b]['n_near_zero']) for b in BUD}),
  json.dumps(RES['C-0038']), json.dumps(RES['C-0046']))
