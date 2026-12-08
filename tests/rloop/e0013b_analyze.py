"""E-0022 (rloop iter 60, S7): analysis of the band-uniform draws vs the knapsack (CPU). Derived from e0013_analyze.py (unchanged) with the
E-0022 definitions: apparent winner on P1, replication on P2, the three decision flags and the json_kv failure typology.
Inputs (<res>): p1/<cfg>.jsonl (knap7, knap13, band_<b>_NN), p1_rep/<cfg>.jsonl (determinism repeat), p2/<cfg>.jsonl (nominees + knapsacks),
panel/panel_items.jsonl (json_kv contexts), draws/draws_band_<b>.json.
  D(cfg)  = equal-weighted mean over the six tasks of the mean per-cluster paired difference (cfg - knapsack of the same budget).
  apparent winner: D_P1 >= 0; W_b = # apparent winners at b. nominees = apparent winners (<= 16 overall, largest D_P1 first).
  confirmed winner: nominee with D_P2 >= 0 (P2 scored for the nominee and the knapsack of its budget).
  bootstrap: B = 2000 resamples of P1 clusters within each task, ONE draw shared by every configuration, the knapsack and both budgets.
  c0038_refuted_flag  = W_5.155 = W_5.762 = 0 and the event (W = 0 at both) recurs in >= 80% of resamples.
  c0046_refuted_flag  = some budget with >= 2 confirmed winners whose P1 event (W_b >= 2) recurs in >= 80% of resamples, and every nominee
                        of that budget fully replicated (all six tasks available on P2).
  c0038_supported_flag = >= 6 confirmed winners at each budget and the event (W_b >= 6 at both) recurs in >= 80% of resamples.
  json_kv failure: the first parsed value is not a well-formed UUID, or score 0. near-miss: failed, common prefix with the gold value >= 8
  characters and not equal to it. rival value: failed and equal to another record's value in the item's own context. degenerate: a run of
  >= 8 identical characters or a substring repeated >= 4 times in a row.
    python3 -u tests/rloop/e0013b_analyze.py <res> [--B 2000]"""
import argparse, glob, json, math, os, re, sys
import numpy as np
from scipy.stats import beta
ap = argparse.ArgumentParser(); ap.add_argument('res'); ap.add_argument('--B', type=int, default=2000); a = ap.parse_args()
R = a.res; OUT = os.path.join(R, 'analysis'); os.makedirs(OUT, exist_ok=True)
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
BUD = {'5.155': 'knap7', '5.762': 'knap13'}; NLAB = {'icl_banking77': 77, 'icl_clinic150': 151}; N_DRAWS = 20; MAX_NOM = 16
UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
def P(*x): print(*x, flush=True)
def budget_of(nm):
    for b, kn in BUD.items():
        if nm == kn or nm.startswith(f'band_{b}_'): return b
    return None
def load_dir(d):
    C = {}
    for f in sorted(glob.glob(os.path.join(R, d, '*.jsonl'))):
        rows = [json.loads(x) for x in open(f)]
        if rows: C[rows[0]['cfg']] = {(r['task'], r['cluster']): r for r in rows}
    return C
P1, P2, REP = load_dir('p1'), load_dir('p2'), load_dir('p1_rep')
CL = {t: sorted({c for (tt, c) in P1[BUD['5.155']] if tt == t}) for t in TASKS}
for nm, rows in P1.items(): assert set(rows) == set(P1[BUD['5.155']]), f'P1 {nm}: item set differs from the knapsack'
DRAWS = {b: sorted(x for x in P1 if budget_of(x) == b and x != BUD[b]) for b in BUD}
for b in BUD: assert len(DRAWS[b]) == N_DRAWS, f'{b}: {len(DRAWS[b])} draws scored on P1, expected {N_DRAWS}'
def mat(C, nm, cl): return {t: np.array([C[nm][(t, c)]['score'] for c in cl[t]], float) for t in TASKS}
S1 = {nm: mat(P1, nm, CL) for nm in P1}
def Dv(S, nm, kn, idx=None):
    v = []
    for t in TASKS:
        d = S[nm][t] - S[kn][t]; v.append(d.mean() if idx is None else d[idx[t]].mean(axis=-1))
    return np.mean(v, axis=0)
rng = np.random.default_rng(2026)
IDX = {t: rng.integers(0, len(CL[t]), size=(a.B, len(CL[t]))) for t in TASKS}
RES = dict(n_draws=N_DRAWS, B=a.B, clusters_per_task={t: len(CL[t]) for t in TASKS})

# ---------------- sanity 5 (self-comparison), 6 (planted +2 points), 7 (determinism)
SAN = {}
for b, kn in BUD.items():
    obs = Dv(S1, kn, kn); boot = Dv(S1, kn, kn, IDX); mt = max(float(np.abs(S1[kn][t] - S1[kn][t]).max()) for t in TASKS)
    SAN[f'self_compare_{b}'] = dict(D=float(obs), max_abs_task_diff=mt, max_abs_boot=float(np.abs(boot).max()), counts_as_match=bool(obs >= 0),
                                   ok=bool(obs == 0 and mt == 0 and np.abs(boot).max() == 0 and obs >= 0))
kn = BUD['5.155']; donor = DRAWS['5.155'][0]
S1['_planted'] = {t: S1[kn][t] + 0.02 + ((S1[donor][t] - S1[kn][t]) - (S1[donor][t] - S1[kn][t]).mean()) for t in TASKS}
po = Dv(S1, '_planted', kn); pb = Dv(S1, '_planted', kn, IDX); lo, hi = np.percentile(pb, [2.5, 97.5])
SAN['planted_+2pt'] = dict(planted=0.02, donor=donor, D_obs=float(po), ci95=[float(lo), float(hi)], ok=bool(lo <= 0.02 <= hi and abs(po - 0.02) < 1e-12))
del S1['_planted']
if REP:
    nm = next(iter(REP)); ks = list(REP[nm]); agree = sum(REP[nm][k]['score'] == P1[nm][k]['score'] for k in ks)
    tok_agree = sum(REP[nm][k]['gen_ids'] == P1[nm][k]['gen_ids'] for k in ks)
    SAN['determinism'] = dict(cfg=nm, n_items=len(ks), score_agree=agree, share=agree / len(ks), token_identical=tok_agree, ok=bool(agree / len(ks) >= 0.99))
else:
    SAN['determinism'] = dict(ok=False, note='repeat run missing')
SAN['ok'] = all(v['ok'] for v in SAN.values() if isinstance(v, dict)); RES['sanity'] = SAN; P('[sanity]', json.dumps(SAN))

# ---------------- P1 counts, bootstrap
def cp(x, n, conf):
    l = 0.0 if x == 0 else float(beta.ppf(1 - conf, x, n - x + 1)); u = 1.0 if x == n else float(beta.ppf(conf, x + 1, n - x)); return l, u
draws_meta = {}
for b in BUD:
    for d in json.load(open(os.path.join(R, 'draws', f'draws_band_{b}.json')))['draws']: draws_meta[d['name']] = d
Wobs, Wboot, PER = {}, {}, {}
for b, kn in BUD.items():
    Dobs = {nm: float(Dv(S1, nm, kn)) for nm in DRAWS[b]}; Db = {nm: Dv(S1, nm, kn, IDX) for nm in DRAWS[b]}
    Wobs[b] = int(sum(v >= 0 for v in Dobs.values())); Wboot[b] = np.sum([Db[nm] >= 0 for nm in DRAWS[b]], axis=0)
    for nm in DRAWS[b]:
        l, h = np.percentile(Db[nm], [2.5, 97.5])
        PER[nm] = dict(budget=b, D_P1=Dobs[nm], ci95=[float(l), float(h)], apparent_winner=Dobs[nm] >= 0,
                       task_diff_P1={t: float((S1[nm][t] - S1[kn][t]).mean()) for t in TASKS},
                       memory_bytes=draws_meta[nm]['memory_bytes'], deficit_bytes=draws_meta[nm]['deficit_bytes'])
    x = Wobs[b]
    RES[f'budget_{b}'] = dict(W_P1=x, W_boot_quantiles={q: float(np.percentile(Wboot[b], q)) for q in (2.5, 50, 97.5)},
                              share_boot_W0=float(np.mean(Wboot[b] == 0)), share_boot_W_ge2=float(np.mean(Wboot[b] >= 2)), share_boot_W_ge6=float(np.mean(Wboot[b] >= 6)),
                              knapsack_task_means_P1={t: float(S1[kn][t].mean()) for t in TASKS}, knapsack_memory_bytes=next(iter(P1[kn].values()))['memory_bytes'],
                              D_P1_distribution=dict(min=min(PER[n]['D_P1'] for n in DRAWS[b]), median=float(np.median([PER[n]['D_P1'] for n in DRAWS[b]])),
                                                     max=max(PER[n]['D_P1'] for n in DRAWS[b])),
                              task_diff_distribution={t: dict(min=min(PER[n]['task_diff_P1'][t] for n in DRAWS[b]), median=float(np.median([PER[n]['task_diff_P1'][t] for n in DRAWS[b]])),
                                                              max=max(PER[n]['task_diff_P1'][t] for n in DRAWS[b])) for t in TASKS},
                              prevalence_P1=dict(point=x / N_DRAWS, one_sided_95=dict(zip(('lower', 'upper'), cp(x, N_DRAWS, 0.95))),
                                                 note='finite-population correction negligible (band sizes about 1e228 and 1e217, frame.json)'))
# nominees
app = sorted([nm for nm in PER if PER[nm]['apparent_winner']], key=lambda nm: -PER[nm]['D_P1'])
nominees = app[:MAX_NOM]; RES['apparent_winners'] = app; RES['nominees'] = nominees; RES['more_than_16_apparent'] = len(app) > MAX_NOM
json.dump(dict(nominees=nominees, knapsacks=sorted({BUD[PER[n]['budget']] for n in nominees})), open(os.path.join(OUT, 'nominees.json'), 'w'), indent=1)

# ---------------- P2 replication
CONF = {b: 0 for b in BUD}; full_rep = {b: True for b in BUD}; p2_done = True
for nm in nominees:
    b = PER[nm]['budget']; kn = BUD[b]
    if nm not in P2 or kn not in P2: PER[nm]['D_P2'] = None; p2_done = False; full_rep[b] = False; continue
    cl2 = {t: sorted({c for (tt, c) in P2[kn] if tt == t}) for t in TASKS}
    assert set(P2[nm]) == set(P2[kn]), f'P2 {nm}: item set differs from {kn}'
    if any(len(cl2[t]) < 50 for t in TASKS): full_rep[b] = False
    S2 = {x: mat(P2, x, cl2) for x in (nm, kn)}
    PER[nm]['D_P2'] = float(Dv(S2, nm, kn)); PER[nm]['task_diff_P2'] = {t: float((S2[nm][t] - S2[kn][t]).mean()) for t in TASKS}
    PER[nm]['confirmed_winner'] = PER[nm]['D_P2'] >= 0; CONF[b] += int(PER[nm]['confirmed_winner'])
if p2_done and nominees:
    for b, kn in BUD.items():
        if kn in P2: RES[f'budget_{b}']['knapsack_task_means_P2'] = {t: float(np.mean([r['score'] for (tt, c), r in P2[kn].items() if tt == t])) for t in TASKS}
RES['p2_complete'] = p2_done; RES['confirmed'] = CONF; RES['full_replication'] = full_rep

# ---------------- flags
ev38 = Wobs['5.155'] == 0 and Wobs['5.762'] == 0; rep38 = float(np.mean(((Wboot['5.155'] == 0) & (Wboot['5.762'] == 0)) == ev38))
c0038_ref = int(ev38 and rep38 >= 0.8)
c0046_ref = int(p2_done and any(CONF[b] >= 2 and RES[f'budget_{b}']['share_boot_W_ge2'] >= 0.8 and full_rep[b] for b in BUD))
ev_sup = all(CONF[b] >= 6 for b in BUD); rep_sup = float(np.mean((Wboot['5.155'] >= 6) & (Wboot['5.762'] >= 6)))
c0038_sup = int(p2_done and ev_sup and rep_sup >= 0.8)
RES['C-0038'] = dict(event='W_P1 = 0 at both budgets', observed=bool(ev38), reproduction_rate=rep38, refuted_flag=c0038_ref,
                     supported_event='>= 6 confirmed at each budget', supported_observed=bool(ev_sup), supported_reproduction=rep_sup, supported_flag=c0038_sup)
RES['C-0046'] = dict(event='>= 2 confirmed winners at some budget', confirmed=CONF,
                     reproduction_W_ge2={b: RES[f'budget_{b}']['share_boot_W_ge2'] for b in BUD}, refuted_flag=c0046_ref, p2_complete=p2_done)

# ---------------- json_kv typology (draws on P1, both budgets; knapsacks reported separately)
CTX = {}
for x in open(os.path.join(R, 'panel', 'panel_items.jsonl')):
    r = json.loads(x)
    if r['task'] == 'json_kv':
        s = r['item']['context']
        try: CTX[r['cluster']] = json.loads(s[s.index('{'):])
        except Exception: CTX[r['cluster']] = None
def first_value(r):
    po = r.get('parsed_output'); po = '' if po is None else str(po).strip()
    if not po: return ''
    return po.split()[0].strip('"\'.,;:')
DEGEN = re.compile(r'(.)\1{7,}|(.{2,}?)\2{3,}')
def cpref(x, y):
    n = 0
    for p, q in zip(x, y):
        if p != q: break
        n += 1
    return n
def typology(names, C):
    T = dict(n_items=0, failed=0, nearmiss=0, rival=0, degenerate=0, not_assessable=0, examples=[])
    for nm in names:
        for t, c in [k for k in C[nm] if k[0] == 'json_kv']:
            r = C[nm][(t, c)]; T['n_items'] += 1; v = first_value(r); gold = r['answer'] if isinstance(r['answer'], str) else (r['answer'] or [''])[0]
            if UUID.match(v.lower()) and r['score'] > 0: continue
            T['failed'] += 1; ctx = CTX.get(c)
            if v != gold and cpref(v, gold) >= 8: T['nearmiss'] += 1
            if ctx is None: T['not_assessable'] += 1
            elif v in set(ctx.values()) - {gold}: T['rival'] += 1
            if DEGEN.search(r.get('output') or ''): T['degenerate'] += 1
            if len(T['examples']) < 12: T['examples'].append(dict(cfg=nm, cluster=c, gold=gold, first_value=v, output=(r.get('output') or '')[:160], score=r['score']))
    f = T['failed']
    T.update(nearmiss_share=T['nearmiss'] / f if f else None, rival_value_share=T['rival'] / f if f else None, degenerate_share=T['degenerate'] / f if f else None,
             assessable=T['not_assessable'] == 0)
    return T
TY = {'draws_both': typology(DRAWS['5.155'] + DRAWS['5.762'], P1)}
for b in BUD: TY[f'draws_{b}'] = typology(DRAWS[b], P1); TY[f'knapsack_{b}'] = typology([BUD[b]], P1)
RES['jsonkv_typology'] = TY

# ---------------- token / logit qualification (winners and the nearest miss per budget), format-driven share
def fmt_fail(r):
    out = (r.get('output') or '').strip(); po = r.get('parsed_output'); po = '' if po is None else str(po).strip()
    if not out: return 'empty'
    if r.get('hit_max') and r['task'] != 'json_kv': return 'max_tokens'
    if r['task'] in NLAB and not (po.isdigit() and 0 <= int(po) < NLAB[r['task']]): return 'non_label'
    if r['task'] == 'json_kv' and not UUID.match(first_value(r).lower()): return 'invalid_key'
    return None
def iw(t): return 1.0 / (len(TASKS) * len(CL[t]))
QUAL = {}
for b, kn in BUD.items():
    win = [nm for nm in DRAWS[b] if PER[nm]['apparent_winner']]; miss = [nm for nm in DRAWS[b] if not PER[nm]['apparent_winner']]
    near = max(miss, key=lambda nm: PER[nm]['D_P1']) if miss else None
    for nm in win + ([near] if near else []):
        net = ffg = 0.0; won, lost = [], []; ffc = {'cfg': {}, 'knap': {}}
        for t in TASKS:
            for c in CL[t]:
                rc, rk = P1[nm][(t, c)], P1[kn][(t, c)]; d = (rc['score'] - rk['score']) * iw(t); net += d
                fc, fk = fmt_fail(rc), fmt_fail(rk)
                if fc: ffc['cfg'][f'{t}:{fc}'] = ffc['cfg'].get(f'{t}:{fc}', 0) + 1
                if fk: ffc['knap'][f'{t}:{fk}'] = ffc['knap'].get(f'{t}:{fk}', 0) + 1
                if fk and not fc: ffg += d
                if t in NLAB and rc['score'] != rk['score']:
                    (won if rc['score'] > rk['score'] else lost).append(dict(cfg_margin=rc['top20_logits'][0] - rc['top20_logits'][1], knap_margin=rk['top20_logits'][0] - rk['top20_logits'][1]))
        share = ffg / net if net > 0 else None
        mm = lambda L, k: float(np.mean([x[k] for x in L])) if L else None
        QUAL[f'{b}:{nm}'] = dict(role='apparent_winner' if nm in win else 'nearest_miss', D_P1=PER[nm]['D_P1'], net_item_gain=net, format_gain=ffg,
                                 format_share=share, format_driven=bool(share is not None and share >= 0.5), format_failures=ffc,
                                 mean_generated_tokens={t: dict(cfg=float(np.mean([P1[nm][(t, c)]['generated_tokens'] for c in CL[t]])),
                                                                knap=float(np.mean([P1[kn][(t, c)]['generated_tokens'] for c in CL[t]]))) for t in TASKS},
                                 icl_items_won=len(won), icl_items_lost=len(lost),
                                 icl_margin_won=dict(cfg=mm(won, 'cfg_margin'), knap=mm(won, 'knap_margin')), icl_margin_lost=dict(cfg=mm(lost, 'cfg_margin'), knap=mm(lost, 'knap_margin')))
RES['qualification'] = QUAL
# first-token top-1 minus top-2 logit margin and output-type counts per task (knapsack vs draw mean), both budgets
RES['first_token_margin'] = {b: {t: dict(knap=float(np.mean([P1[BUD[b]][(t, c)]['top20_logits'][0] - P1[BUD[b]][(t, c)]['top20_logits'][1] for c in CL[t]])),
                                         draws_mean=float(np.mean([P1[nm][(t, c)]['top20_logits'][0] - P1[nm][(t, c)]['top20_logits'][1] for nm in DRAWS[b] for c in CL[t]])))
                                 for t in TASKS} for b in BUD}
RES['format_failures'] = {b: {t: dict(knap=sum(1 for c in CL[t] if fmt_fail(P1[BUD[b]][(t, c)])),
                                      draws_mean=float(np.mean([sum(1 for c in CL[t] if fmt_fail(P1[nm][(t, c)])) for nm in DRAWS[b]])),
                                      knap_mean_tokens=float(np.mean([P1[BUD[b]][(t, c)]['generated_tokens'] for c in CL[t]])),
                                      draws_mean_tokens=float(np.mean([P1[nm][(t, c)]['generated_tokens'] for nm in DRAWS[b] for c in CL[t]]))) for t in TASKS} for b in BUD}
RES['per_config'] = PER
json.dump(RES, open(os.path.join(OUT, 'analysis.json'), 'w'), indent=1, default=float)
np.savez_compressed(os.path.join(OUT, 'bootstrap_W.npz'), **{f'W_{b}': Wboot[b] for b in BUD})
with open(os.path.join(OUT, 'per_config.csv'), 'w') as f:
    f.write('budget,config,D_P1,ci_lo,ci_hi,apparent_winner,D_P2,confirmed,memory_bytes,deficit_bytes,' + ','.join(f'd_{t}' for t in TASKS) + '\n')
    for nm, v in PER.items():
        f.write(f"{v['budget']},{nm},{v['D_P1']},{v['ci95'][0]},{v['ci95'][1]},{int(v['apparent_winner'])},{v.get('D_P2')},{v.get('confirmed_winner')},"
                f"{v['memory_bytes']},{v['deficit_bytes']}," + ','.join(str(v['task_diff_P1'][t]) for t in TASKS) + '\n')
def nz(x): return x if x is not None else float('nan')
json.dump({'c0038_refuted_flag': {'band_uniform': [c0038_ref]}, 'c0038_supported_flag': {'band_uniform': [c0038_sup]},
           'c0046_refuted_flag': {'band_uniform': [c0046_ref]},
           'jsonkv_nearmiss_share': {'band_uniform': [TY['draws_both']['nearmiss_share']]},
           'jsonkv_rival_value_share': {'band_uniform': [TY['draws_both']['rival_value_share']]}},
          open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
P('[result]', json.dumps(dict(W={b: Wobs[b] for b in BUD}, nominees=nominees, confirmed=CONF, p2_complete=p2_done, c0038_refuted=c0038_ref, rep38=rep38,
                              c0046_refuted=c0046_ref, c0038_supported=c0038_sup, nearmiss=TY['draws_both']['nearmiss_share'], rival=TY['draws_both']['rival_value_share'],
                              sanity_ok=SAN['ok'])))
