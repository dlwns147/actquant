"""E-0001 (rloop iter 3, S7) -- S1 historical replay audit, outcome checks, and the joint section-7 operating characteristic.  CPU only.
Prereg: rloop/experiments/E-0001/prereg.md (hash-locked).  Needs <res>/inventory.json, cluster_map.json, helmet_rescore.json from
e0001_inventory.py.   python3 -u tests/rloop/e0001_audit.py <res_dir> [--R 2000]
PRIMARY path follows the prereg pseudocode; if an outcome-I condition holds, the outcome is I and the primary simulation is NOT run.
EXPLORATORY path (declared deviation, never feeds the decision): the same simulation on the only complete contrast set that exists
(HELMET-50 + LongBench-16K, all 10 budgets), resampled at the HELMET-200 + LB16K verdict size; it also exercises known-answer tests 4-6.
v2 (audit round 0 fixes): rows keep their multiplicity (key = (prompt hash, occurrence index) and paired by occurrence order); every
resampling build verifies that the complete row multiset per task is identical across all arms and budgets it uses (no silent intersection);
LongBench units are the inventory clusters (shared document / query); C-0001's interval replay keeps its own hash-deduplicated convention;
known-answer tests 4-6 run on the same data and sampling design as the decision they gate, all seed curves and planted gains are kept,
and the final outcome is assigned only after every required check (any failure -> I).
v3 (audit round 1 fixes): OUT["sanity_status"] records each known-answer test separately for the PRIMARY design (KA4-KA6 = "not run"
when the ordered checks end in I before the primary simulation) and for the exploratory proxy; OUT["primary_sanity_passed"] is true only
if KA1-KA6 all ran and passed on the primary design.  KA5 compares the UNROUNDED max |simulated - analytic| with 0.05."""
import os, sys, json, re, glob, csv, time, argparse, collections, types
import numpy as np
from scipy.stats import norm as N
sys.path.insert(0, '.')
ap = argparse.ArgumentParser(); ap.add_argument('res'); ap.add_argument('--R', type=int, default=2000); ap.add_argument('--smoke', action='store_true'); A_ = ap.parse_args()
RES = A_.res; t0 = time.time()
def log(*a): print(f'[{time.time() - t0:7.1f}s]', *a, flush=True)
from utils.longbench import score_one

M = 'Qwen3-8B'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; SV = 'save/awq_table/'
FAM = {'Recall': ['H:json_kv'], 'RAG': ['H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa'], 'Re-rank': ['H:msmarco_rerank_psg'],
       'ICL': ['H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150'], 'SDQA': ['L:qasper'], 'Few-shot': ['L:trec', 'L:triviaqa', 'L:samsum'],
       'Summ': ['L:qmsum', 'L:multi_news'], 'Code': ['L:lcc', 'L:repobench-p']}
TASKS = [t for ts in FAM.values() for t in ts]; W = {t: 1.0 / (8 * len(ts)) for ts in FAM.values() for t in ts}
BUD = ['4.548', '4.750', '4.953', '5.155', '5.357', '5.559', '5.762', '5.964', '6.165', '6.368']; TGT = [3, 6]; NT = [b for b in range(10) if b not in TGT]
DIRS = {'knapsack': f'2611101700_{M}_{T_}_finals', 'grid': f'2611230600_{M}_{T_}_grid', 's0le': f'2611231600_{M}_{T_}_s0le', 'rjsd': f'2611261930_{M}_{T_}_rjsdpick',
        'sgap': f'2611270330_{M}_{T_}_sgappick', 'genome': f'2611271930_{M}_{T_}_genomepick', 'cpf': f'2611301900_{M}_{T_}_cpfpick'}
INDEP = ['s0le', 'rjsd', 'sgap', 'genome', 'cpf']; ARMS = ['knapsack', 'grid'] + INDEP
BINARY = {t for t in TASKS if t[0] == 'H' and 'msmarco' not in t} | {'L:trec'}
INV = json.load(open(f'{RES}/inventory.json')); CM = json.load(open(f'{RES}/cluster_map.json')); HR = json.load(open(f'{RES}/helmet_rescore.json'))
OUT = {}

import functools
@functools.lru_cache(maxsize=None)
def same_as_s0le(arm, b):
    if arm in ('knapsack', 's0le', 'grid'): return False
    r = next(r for r in csv.DictReader(open(SV + DIRS[arm] + '/archs.csv')) if int(r['idx']) == b); return r.get('same_as_s0le') == 'True'
def loc(arm, b):
    """(arm whose files are used, dir, file index) for the arm's config at budget b"""
    if arm == 'knapsack': return arm, DIRS[arm], 2 * b + 1
    if same_as_s0le(arm, b): return 's0le', DIRS['s0le'], b
    return arm, DIRS[arm], b
def fpath(D, i, t, hd):
    return f'{SV}{D}/{hd}/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{SV}{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
CACHE = {}
SYN = {}; SYN_HD = None
def items(arm, b, hd):
    """task -> {(input_sha256, occurrence): row}: every stored row kept (duplicate prompts keep their multiplicity and are paired across
    arms by occurrence order).  None if any file is missing."""
    if arm == 'synthetic': return SYN.get(b) if hd == SYN_HD else None
    src, D, i = loc(arm, b); k = (D, i, hd)
    if k in CACHE: return CACHE[k]
    o = {}
    for t in TASKS:
        f = fpath(D, i, t, hd)
        if not os.path.exists(f): CACHE[k] = None; return None
        o[t] = {}; occ = collections.Counter()
        for x in map(json.loads, open(f)):
            if 'score' not in x: continue
            o[t][(x['input_sha256'], occ[x['input_sha256']])] = x; occ[x['input_sha256']] += 1
    CACHE[k] = o; return o
def items_dedup(arm, b, hd):
    """C-0001 / power_read.py convention used ONLY by the KA2b interval replay: one row per prompt hash (last row wins)."""
    o = items(arm, b, hd)
    return None if o is None else {t: {k[0]: x for k, x in v.items()} for t, v in o.items()}
def multiset_check(cells, hd):
    """the complete row multiset per task must be identical for every arm and budget in cells; returns list of mismatches"""
    bad = []; ref = None
    for X, C, b in cells:
        for a in (X, C):
            I = items(a, b, hd)
            if I is None: bad.append(f'{a}@{BUD[b]}: outputs missing'); continue
            ms = {t: frozenset(I[t]) for t in TASKS}
            if ref is None: ref = (a, b, ms); continue
            for t in TASKS:
                if ms[t] != ref[2][t]: bad.append(f'{t}: {a}@{BUD[b]} has {len(ms[t])} rows, {len(ms[t] ^ ref[2][t])} differing from {ref[0]}@{BUD[ref[1]]}')
    return bad
def sc(x): return 100 * float(x['score'])
def out_text(x): return str(x.get('output', x.get('pred', '')))
def ckey(t, x):
    if t[0] == 'H':
        v = CM['helmet_hash'].get(x['input_sha256']); return v[1] if v else 'unmapped|' + x['input_sha256']
    return CM['lb_id'].get(x['_id'], 'unmapped|' + x['_id'])

# ------------------------------------------------------------------ output types
def otype(t, x):
    s = out_text(x).strip()
    if t[0] == 'H' and sc(x) >= 100 and t in BINARY: return 'correct'
    if not s: return 'empty'
    w = s.split()
    if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repeat'
    if re.search(r'\[answer\]|\[.*?\]$', s): return 'placeholder'
    if re.sub(r'[^a-z]', '', s.lower()) == 'unanswerable': return 'bare_unanswerable'
    if t.startswith('H:icl_'):
        p = str(x.get('parsed_output', s)).strip()
        if re.fullmatch(r'\d+', p): return 'valid_but_wrong_label'
    if t == 'L:trec':
        cls = x.get('all_classes') or []
        if s.lstrip('\n').split('\n')[0].strip() in cls: return 'valid_but_wrong_label' if sc(x) < 100 else 'correct'
    if t in BINARY and sc(x) >= 100: return 'correct'
    return 'other'

# ------------------------------------------------------------------ logit passes (gold-span lp) keyed by (tag, task, hash)
LP = {}
for f in glob.glob('save/logit/Qwen3-8B_[abc].jsonl'):
    for l in open(f):
        d = json.loads(l)
        for r in d['recs']: LP[(d['tag'], 'H:' + d['task'], r['h'])] = r['lp']
def lp_tag(arm, b):
    src, D, i = loc(arm, b); return {'knapsack': 'finals', 's0le': 's0le'}.get(src, src) + f':{i}'

# ------------------------------------------------------------------ S1 availability / alignment (BEFORE any discordant() call)
LBREC = {}
def lb_ok(arm, b):
    src, D, i = loc(arm, b); k = (D, i)
    if k in LBREC: return LBREC[k]
    res = {'available': True, 'rescore_equal': True, 'recorded_equal': True, 'bad': []}
    rj = f'{SV}{D}/m_lb16k_a100/longbench_{i}/pred/result.json'; rec = json.load(open(rj)) if os.path.exists(rj) else {}
    for t in [t for t in TASKS if t[0] == 'L']:
        f = fpath(D, i, t, None)
        if not os.path.exists(f): res['available'] = False; res['bad'].append(t + ':missing'); continue
        rows = [json.loads(l) for l in open(f)]
        eq = sum(abs(100 * float(score_one(t[2:], r['pred'], r['answers'], r['all_classes'])) - sc(r)) < 1e-6 for r in rows)
        if eq != len(rows): res['rescore_equal'] = False; res['bad'].append(f'{t}:rescore {eq}/{len(rows)}')
        mean = round(float(np.mean([sc(r) for r in rows])), 2)
        if t[2:] not in rec or abs(mean - rec[t[2:]]) > 0.006: res['recorded_equal'] = False; res['bad'].append(f'{t}:recorded {rec.get(t[2:])} vs {mean}')
    LBREC[k] = res; return res
def h_ok(arm, b, hd):
    src, D, i = loc(arm, b); res = {'available': True, 'hash_match': True, 'score_is_metric': True, 'rescore_equal': True, 'recorded_equal': True, 'bad': []}
    for t in [t for t in TASKS if t[0] == 'H']:
        r = HR.get(f'{src}|{hd}|{i}|{t[2:]}')
        if r is None: res['available'] = False; res['bad'].append(t + ':missing'); continue
        for k in ('hash_match', 'score_is_metric', 'rescore_equal'):
            if r[k] != r['n']: res[k] = False; res['bad'].append(f'{t}:{k} {r[k]}/{r["n"]}')
        if not r['recorded_equal']: res['recorded_equal'] = False; res['bad'].append(f'{t}:recorded {r["recorded"]} vs {r["mean"]}')
    return res
OK = {}
for arm in ARMS:
    for b in range(10):
        for hd in ('m_helmet200_a100', 'm_helmet50_a100'):
            h = h_ok(arm, b, hd); l = lb_ok(arm, b)
            OK[(arm, b, hd)] = dict(available=h['available'] and l['available'],
                                   ok=all(h[k] for k in h if k != 'bad') and all(l[k] for k in l if k != 'bad'), bad=h['bad'] + l['bad'])
OUT['S1_alignment'] = {f'{a}|{BUD[b]}|{hd}': v for (a, b, hd), v in OK.items()}
log('S1 alignment done')
def pair_ok(X, C, b, hd):
    if not (OK[(X, b, hd)]['ok'] and OK[(C, b, hd)]['ok']): return False, 'arm check failed: ' + '; '.join(OK[(X, b, hd)]['bad'][:3] + OK[(C, b, hd)]['bad'][:3])
    I0, I1 = items(X, b, hd), items(C, b, hd)
    for t in TASKS:
        if set(I0[t]) != set(I1[t]): return False, f'prompt-hash sets differ on {t}'
    return True, ''

# ------------------------------------------------------------------ S1 discordant-row audit on valid pairs only
def discordant(X, C, b, hd):
    I0, I1 = items(X, b, hd), items(C, b, hd); rep = {}
    for t in TASKS:
        rows = [(I0[t][k], I1[t][k], k) for k in I0[t] if abs(sc(I0[t][k]) - sc(I1[t][k])) > 1e-9]
        lpx, lpc = lp_tag(X, b), lp_tag(C, b)
        lpd = [LP[(lpx, t, k[0])] - LP[(lpc, t, k[0])] for _, _, k in rows if (lpx, t, k[0]) in LP and (lpc, t, k[0]) in LP]
        rep[t] = dict(n_items=len(I0[t]), n_discordant=len(rows), x_better=sum(sc(a) > sc(c) for a, c, _ in rows), c_better=sum(sc(a) < sc(c) for a, c, _ in rows),
                      gen_tok_x=float(np.mean([float(a['generated_tokens']) for a, _, _ in rows])) if rows else None,
                      gen_tok_c=float(np.mean([float(c['generated_tokens']) for _, c, _ in rows])) if rows else None,
                      types_x=dict(collections.Counter(otype(t, a) for a, _, _ in rows)), types_c=dict(collections.Counter(otype(t, c) for _, c, _ in rows)),
                      goldspan_available=len(lpd), goldspan_missing=len(rows) - len(lpd), goldspan_diff_mean=float(np.mean(lpd)) if lpd else None)
    return rep
AUD = {}; DISQ = []
for X, C in [(x, c) for x in INDEP for c in ('knapsack', 'grid')] + [('knapsack', 'grid')]:
    for b in range(10):
        hd = 'm_helmet200_a100' if (OK[(X, b, 'm_helmet200_a100')]['available'] and OK[(C, b, 'm_helmet200_a100')]['available']) else 'm_helmet50_a100'
        if not (OK[(X, b, hd)]['available'] and OK[(C, b, hd)]['available']): DISQ.append([X, C, BUD[b], hd, 'outputs unavailable']); continue
        ok, why = pair_ok(X, C, b, hd)
        if not ok: DISQ.append([X, C, BUD[b], hd, why]); continue
        AUD[f'{X}-{C}|{BUD[b]}|{hd}'] = discordant(X, C, b, hd)
OUT['S1_discordant'] = AUD; OUT['S1_disqualified'] = DISQ
log('S1 discordant audit done:', len(AUD), 'pairs; disqualified', len(DISQ))

# ------------------------------------------------------------------ cluster resampling machinery (shared by KA2-6, primary and exploratory)
def build(cells, hd):
    """cells: list of (X, C, b) contrasts. Returns per resampling group: units, row counts n[u,t], residual sums R[u,t,c] (recentred once, historically),
    plus the historical contrast estimates.  TREC coarse / fine rows that share a query are one unit carried into both tasks."""
    bad = multiset_check(cells, hd)
    if bad: raise ValueError('row multisets differ across the contrasts: ' + '; '.join(bad[:6]))
    keys = {t: sorted(items(cells[0][0], cells[0][2], hd)[t]) for t in TASKS}
    groups = collections.OrderedDict()
    for t in TASKS: groups.setdefault('ICL:trec' if 'icl_trec' in t else t, []).append(t)
    G = []; hist = np.zeros(len(cells))
    for g, ts in groups.items():
        rows = {t: [(k, ckey(t, items(cells[0][0], cells[0][2], hd)[t][k])) for k in keys[t]] for t in ts}
        units = sorted({u for t in ts for _, u in rows[t]}); ui = {u: j for j, u in enumerate(units)}
        n = np.zeros((len(units), len(ts))); R = np.zeros((len(units), len(ts), len(cells)))
        for ti, t in enumerate(ts):
            D = np.array([[sc(items(X, b, hd)[t][k]) - sc(items(C, b, hd)[t][k]) for (X, C, b) in cells] for k, _ in rows[t]])
            mu = D.mean(0); hist += W[t] * mu
            for (k, u), d in zip(rows[t], D): n[ui[u], ti] += 1; R[ui[u], ti] += d - mu       # recentre ONCE, before any resampling
        G.append(dict(name=g, tasks=ts, w=np.array([W[t] for t in ts]), n=n, R=R, U=len(units)))
    return G, hist
def sigma(G, M):
    """analytic covariance of the macro contrast estimates for resample sizes M[g] (population moments of the per-unit linearized scores)."""
    S = 0
    for g in G:
        nbar = g['n'].mean(0); z = np.einsum('t,utc->uc', g['w'] / nbar, g['R'])
        S = S + np.cov(z.T, bias=True).reshape(len(z[0]), len(z[0])) / M[g['name']]
    return np.atleast_2d(S)
def simulate(G, M, m, rng, R):
    """R replicates: returns est (R,C), se (R,C).  Each group draws M[g] units with replacement; rows keep their original weights."""
    C = len(m); est = np.tile(m, (R, 1)).astype(float); var = np.zeros((R, C))
    for g in G:
        U, Mg = g['U'], M[g['name']]
        idx = rng.integers(0, U, size=(R, Mg))
        Wc = np.bincount((np.arange(R)[:, None] * U + idx).ravel(), minlength=R * U).reshape(R, U).astype(float)
        T = len(g['tasks']); Nt = np.maximum(Wc @ g['n'], 1e-12)                  # (R,T); a task with no drawn row contributes 0
        SR = np.einsum('ru,utc->rtc', Wc, g['R'])                                   # (R,T,C)
        e = SR / Nt[:, :, None]; a = g['w'][None, :] / Nt                           # (R,T,C), (R,T)
        est += np.einsum('rt,rtc->rc', g['w'][None, :] * np.ones_like(Nt), e)
        q = 0
        for t in range(T):
            for s in range(T):
                RR = Wc @ (g['R'][:, t, :] * g['R'][:, s, :]); Rn = Wc @ (g['R'][:, t, :] * g['n'][:, s][:, None])
                nR = Wc @ (g['n'][:, t][:, None] * g['R'][:, s, :]); nn = Wc @ (g['n'][:, t] * g['n'][:, s])
                q = q + (a[:, t] * a[:, s])[:, None] * (RR - e[:, s, :] * Rn - e[:, t, :] * nR + e[:, t, :] * e[:, s, :] * nn[:, None])
        var += Mg / (Mg - 1) * q
    return est, np.sqrt(np.maximum(var, 0))
ZT = N.ppf(1 - 0.05 / 4); ZH = N.ppf(1 - 0.05 / 16); ZU = N.ppf(1 - 0.05)
def zrat(est, se):
    with np.errstate(divide='ignore', invalid='ignore'): z = est / se
    return np.where(se > 0, z, np.where(est > 0, np.inf, np.where(est < 0, -np.inf, 0.0)))
def decide(est, se, ti, ni):
    tgt = np.all(est[:, ti] - ZT * se[:, ti] > 0, axis=1)
    zl = zrat(est[:, ni], se[:, ni]); loss = np.any(zl <= -ZH, axis=1); loss_u = np.any(zl <= -ZU, axis=1)
    return tgt & ~loss, loss, tgt & ~loss_u, loss_u
def mvn_pass(m, S, ti, ni, n=1_000_000, seed=12345):
    sd = np.sqrt(np.diag(S)); lam, V = np.linalg.eigh((S + S.T) / 2); L = V * np.sqrt(np.clip(lam, 0, None))
    rng = np.random.default_rng(seed); out = []
    for _ in range(n // 200_000):
        x = m + rng.standard_normal((200_000, len(m))) @ L.T
        se = np.tile(sd, (len(x), 1)); out.append(decide(x, se, ti, ni)[0])
    return float(np.mean(np.concatenate(out)))
def delta80(ds, pw):
    for k, p in enumerate(pw):
        if p >= 0.8:
            return 0.0 if k == 0 else ds[k - 1] + (0.8 - pw[k - 1]) / (pw[k] - pw[k - 1]) * (ds[k] - ds[k - 1])
    return None

# ------------------------------------------------------------------ KA2: replay reproduces recorded scores exactly + C-0001 intervals within +-0.05
ka = {}
rec_bad = [k for k, v in OUT['S1_alignment'].items() if v['available'] and not v['ok']]
ka['KA2_recorded_scores_exact'] = dict(passed=not rec_bad, failing=rec_bad[:40])
rng = np.random.default_rng(0)        # power_read.py's exact sequence (HELMET-50 then HELMET-200 at each of its four budgets)
C1 = {0: (-1.31, -2.62, 0.04), 3: (0.87, 0.11, 1.60), 4: (-0.74, -1.40, -0.07), 6: (1.06, 0.38, 1.75)}; rep = {}
for b in (0, 3, 4, 6):
    for hd in ('m_helmet50_a100', 'm_helmet200_a100'):
        I0, I1 = items_dedup('s0le', b, hd), items_dedup('knapsack', b, hd)      # historical dedup convention, local to this replay
        ks = {t: sorted(set(I0[t]) & set(I1[t])) for t in TASKS}
        def diff(rs=None):
            return np.array([np.mean([np.mean([sc(I1[t][ks[t][j]]) - sc(I0[t][ks[t][j]]) for j in (range(len(ks[t])) if rs is None else rs[t])]) for t in ts]) for ts in FAM.values()])
        d = diff(); bs = np.array([diff({t: rng.integers(0, len(ks[t]), len(ks[t])) for t in ks}).mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        if hd == 'm_helmet200_a100': rep[BUD[b]] = [round(d.mean(), 3), round(lo, 3), round(hi, 3)]
ka['KA2_C0001'] = dict(reproduced=rep, recorded={BUD[b]: v for b, v in C1.items()},
                       passed=all(abs(a - c) <= 0.05 for b in C1 for a, c in zip(rep[BUD[b]], C1[b])))
log('KA2', ka['KA2_C0001'])

# KA3: an arm compared with itself gives 0 difference on every resample
G3, h3 = build([('s0le', 's0le', b) for b in range(10)], 'm_helmet50_a100')
e3, s3 = simulate(G3, {g['name']: g['U'] for g in G3}, np.zeros(10), np.random.default_rng(1), A_.R)
ka['KA3_self'] = dict(max_abs_est=float(np.abs(e3).max()), max_se=float(s3.max()), passed=float(np.abs(e3).max()) == 0.0 and float(s3.max()) == 0.0)
log('KA3', ka['KA3_self'])

# ------------------------------------------------------------------ outcome-I checks on the VERDICT (HELMET-200 + LB16K), per the prereg
REQ = TASKS; missing = []
for t in REQ:
    v = INV.get(t, {})
    if v.get('unresolved_rows', 0) > 0: missing.append(f'unresolved-provenance rows in {t}: {v["unresolved_rows"]}')
    if v.get('eligible_clusters') == 1: missing.append(f'{t}: exactly one eligible cluster (SE not estimable)')
if INV.get('_unreadable_files'): missing.append(f"unreadable input files during the inventory (provenance unresolved): {len(INV['_unreadable_files'])}")
for b in range(10):
    if not OK[('grid', b, 'm_helmet200_a100')]['available']: missing.append(f'grid verdict outputs (HELMET-200 + LB16K) missing at {BUD[b]}')
def complete(X, C, b): return OK[(X, b, 'm_helmet200_a100')]['available'] and OK[(C, b, 'm_helmet200_a100')]['available'] and pair_ok(X, C, b, 'm_helmet200_a100')[0]
SOURCES = [X for X in INDEP if all(complete(X, C, b) for C in ('knapsack', 'grid') for b in range(10))]
src_detail = {X: {C: [BUD[b] for b in range(10) if complete(X, C, b)] for C in ('knapsack', 'grid')} for X in INDEP}
if not SOURCES: missing.append('no complete variance-source arm vs both comparators on the verdict (HELMET-200 + LB16K at all 10 budgets)')
ka_fail = [k for k in ('KA2_recorded_scores_exact', 'KA2_C0001', 'KA3_self') if not ka[k]['passed']]
if not INV['_KA1']['passed']: ka_fail.append('KA1')
if ka_fail: missing.append('known-answer test(s) failing: ' + ', '.join(ka_fail))
zero = [t for t in REQ if INV.get(t, {}).get('eligible_clusters', 0) == 0]
OUT['outcome_checks'] = dict(missing=missing, sources=SOURCES, source_complete_budgets=src_detail, zero_eligible_tasks=zero,
                             ordered_outcome='I' if missing else ('B' if zero else 'simulate'))
log('outcome checks:', OUT['outcome_checks']['ordered_outcome'], missing[:5])

# ------------------------------------------------------------------ joint operating characteristic
DELTAS = [round(0.25 * k, 2) for k in range(13)]
def cells_for(X): return [(X, C, b) for C in ('knapsack', 'grid') for b in range(10)]          # contrast order: (K, b0..b9), (G, b0..b9)
TI = [TGT[0], TGT[1], 10 + TGT[0], 10 + TGT[1]]; NI = [b for b in NT] + [10 + b for b in NT]
def planted(delta, gap):
    return np.array([(max(0.0, -gap[b]) if c == 0 else max(0.0, gap[b])) + (delta if b in TGT else 0.0) for c in (0, 1) for b in range(10)])
def run_oc(hd, sizes_fn, label, sources, gaps):
    res = {'label': label, 'per': {}}
    for gname, gap in gaps.items():
        for X in sources:
            G, hist = build(cells_for(X), hd); M = sizes_fn(G); S = sigma(G, M); sd = np.sqrt(np.diag(S))
            for s in (1, 2, 3):
                rng = np.random.default_rng(s); pw = []; fl = []; pwu = []; flu = []; ana = []; ka4 = None
                for dl in DELTAS:
                    m = planted(dl, gap); est, se = simulate(G, M, m, rng, A_.R); p, l, pu, lu = decide(est, se, TI, NI)
                    pw.append(float(p.mean())); fl.append(float(l.mean())); pwu.append(float(pu.mean())); flu.append(float(lu.mean()))
                    if s == 1: ana.append(mvn_pass(m, S, TI, NI))
                    if dl == 0:
                        mcse = est.std(0, ddof=1) / np.sqrt(len(est)); okm = np.abs(est.mean(0) - m) <= 3 * mcse + 1e-12
                        rsd = np.where(sd > 0, est.std(0, ddof=1) / np.where(sd > 0, sd, 1), 1.0)
                        ka4 = dict(mean_ok=bool(okm.all()), sd_ratio_min=float(rsd.min()), sd_ratio_max=float(rsd.max()),
                                   passed=bool(okm.all() and np.all(np.abs(rsd - 1) <= 0.10)))
                d80 = delta80(DELTAS, pw)
                res['per'][f'{gname}|{X}|{s}'] = dict(power=pw, floss=fl, power_unadj=pwu, floss_unadj=flu, delta80=d80,
                                                      delta80_txt=(f'{d80:.2f}' if d80 is not None else f'>3.0 (censored), power at 3.0 = {pw[-1]:.3f}'),
                                                      floss_at_0=fl[0], analytic=ana or None, KA4=ka4, sizes=M, hist_contrasts=hist.round(3).tolist())
                log(label, gname, X, s, 'd80', res['per'][f'{gname}|{X}|{s}']['delta80_txt'], 'floss0', round(fl[0], 3))
            if gname == 'gap':
                res.setdefault('Sigma', {})[X] = dict(sd=sd.round(4).tolist(), corr=np.round(S / np.outer(np.where(sd > 0, sd, 1), np.where(sd > 0, sd, 1)), 3).tolist(),
                                                     order='(knapsack, b0..b9), (grid, b0..b9)')
    return res
def gap_ci(hd):
    """paired macro mean of knapsack - grid per budget, cluster bootstrap 95% CI (2000 reps, seed 0)"""
    G, hist = build([('knapsack', 'grid', b) for b in range(10)], hd)
    est, se = simulate(G, {g['name']: g['U'] for g in G}, hist, np.random.default_rng(0), 2000)
    lo, hi = np.percentile(est, [2.5, 97.5], axis=0); return hist, lo, hi
def classify(res, sources):
    def cls(d, f):
        if d is not None and d <= 1.0 and f <= 0.10: return 'A'
        if d is None or d > 1.3 or f > 0.25: return 'C'
        return 'D'
    out = {}
    for s in (1, 2, 3):
        per = {(g, X): res['per'][f'{g}|{X}|{s}'] for g in ('gap', 'gap_lo', 'gap_hi') for X in sources}
        d = [per[('gap', X)]['delta80'] for X in sources]; f = [per[('gap', X)]['floss_at_0'] for X in sources]
        dm = float(np.median([x if x is not None else np.inf for x in d])); fm = float(np.median(f))
        cA = all(x is not None and x <= 1.0 for x in d) and all(x <= 0.10 for x in f)
        cC = dm > 1.3 or fm > 0.25
        classes = {f'{g}|{X}': cls(v['delta80'], v['floss_at_0']) for (g, X), v in per.items()}
        cD = len(set(classes.values())) > 1 or (1.0 < dm <= 1.3)
        final = 'A' if cA and not cD else ('C+D overlap -> D' if cC and cD else ('C' if cC else 'D'))
        out[s] = dict(final=final, median_delta80=dm, median_floss0=fm, per_cell=classes)
    return out

def make_synthetic(hd_):
    """KA5 planted synthetic arm = knapsack with randomly chosen wrong binary rows flipped to correct until +1.0 macro at every budget"""
    global SYN, SYN_HD
    rng5 = np.random.default_rng(7); SYN = {}; SYN_HD = hd_; gains = {}
    for b in range(10):
        base = items('knapsack', b, hd_)
        if base is None: SYN = {}; return None, f'knapsack outputs missing at {BUD[b]} ({hd_})'
        new = {t: dict(v) for t, v in base.items()}; gain = 0.0
        cand = [(t, k) for t in TASKS if t in BINARY for k, x in base[t].items() if sc(x) < 100]
        for j in rng5.permutation(len(cand)):
            if gain >= 1.0: break
            t, k = cand[j]; new[t][k] = dict(base[t][k], score=1.0); gain += W[t] * 100 / len(base[t])
        SYN[b] = new; gains[BUD[b]] = round(gain, 4)
    return gains, ''
def run_design(hd_, sizes_fn, sources, label):
    """operating characteristic, classification and known-answer tests 4-6 on ONE data / sampling design"""
    out = {'label': label, 'hd': hd_}
    try: hist, lo, hi = gap_ci(hd_)
    except ValueError as e: out['error'] = 'knapsack-grid gap not computable: ' + str(e); out['all_sanity_passed'] = False; return out
    gaps = {'gap': hist, 'gap_lo': lo, 'gap_hi': hi}; out['gap_hist'] = hist
    out['gap_knapsack_minus_grid'] = {BUD[b]: [round(hist[b], 3), round(lo[b], 3), round(hi[b], 3)] for b in range(10)}
    ok_src, excl = [], {}
    for X in sources:
        bad = multiset_check(cells_for(X), hd_)
        if bad: excl[X] = bad[:6]
        else: ok_src.append(X)
    out['sources'] = ok_src; out['excluded_sources'] = excl
    if not ok_src: out['error'] = 'no source arm with identical row multisets at every budget'; out['all_sanity_passed'] = False; return out
    res = run_oc(hd_, sizes_fn, label, ok_src, gaps); res['class'] = classify(res, ok_src); out['oc'] = res
    ka = {'KA4_recentring': {k: v['KA4'] for k, v in res['per'].items()}}
    ka['KA4_passed'] = all(v['passed'] for v in ka['KA4_recentring'].values())
    gains, why = make_synthetic(hd_)
    if gains is None: ka['KA5_planted_vs_MVN'] = dict(passed=False, reason=why)
    else:
        try:
            syn = run_oc(hd_, sizes_fn, label + ' / KA5 planted synthetic arm', ['synthetic'], {'gap': hist})
            curves = {s: syn['per'][f'gap|synthetic|{s}']['power'] for s in (1, 2, 3)}; ana = syn['per']['gap|synthetic|1']['analytic']
            devs = {s: round(max(abs(p - a) for p, a in zip(curves[s], ana)), 4) for s in curves}
            ka['KA5_planted_vs_MVN'] = dict(deltas=DELTAS, planted_gain_macro_points=gains, power_by_seed=curves, floss_by_seed={s: syn['per'][f'gap|synthetic|{s}']['floss'] for s in (1, 2, 3)},
                                            analytic=ana, max_abs_dev_by_seed=devs, max_abs_dev=max(devs.values()), max_abs_dev_unrounded=max(max(abs(p - a) for p, a in zip(curves[s], ana)) for s in curves),
                                            passed=max(max(abs(p - a) for p, a in zip(curves[s], ana)) for s in curves) <= 0.05)
        except ValueError as e: ka['KA5_planted_vs_MVN'] = dict(passed=False, reason=str(e), planted_gain_macro_points=gains)
    cl = res['class']; ka['KA6_seed_agreement'] = dict(classes={s: cl[s]['final'] for s in cl}, passed=len(set(cl[s]['final'] for s in cl)) == 1)
    out['known_answer'] = ka
    out['all_sanity_passed'] = bool(ka['KA4_passed'] and ka['KA5_planted_vs_MVN']['passed'] and ka['KA6_seed_agreement']['passed'])
    log(label, 'KA4', ka['KA4_passed'], 'KA5', ka['KA5_planted_vs_MVN'].get('max_abs_dev', ka['KA5_planted_vs_MVN'].get('reason')), 'KA6', ka['KA6_seed_agreement'])
    return out

# ------------------------------------------------------------------ PRIMARY decision: the outcome is assigned only after every required check
pre = OUT['outcome_checks']['ordered_outcome']
if pre == 'simulate':
    sizes = lambda G: {g['name']: max(2, int(sum(INV.get(t, {}).get('eligible_clusters', 0) for t in g['tasks']) if g['name'] != 'ICL:trec' else INV['_trec_shared']['eligible_shared'])) for g in G}
    P = run_design('m_helmet200_a100', sizes, SOURCES, 'primary'); OUT['primary'] = P
    if not P.get('all_sanity_passed'): OUTCOME = 'I'; OUT['outcome_reason'] = 'primary-design sanity check failed or design not computable: ' + str(P.get('error', P.get('known_answer')))[:2000]
    else: OUTCOME = P['oc']['class'][1]['final']; OUT['outcome_reason'] = 'all checks passed; class from the primary simulation'
else:
    OUTCOME = pre; OUT['outcome_reason'] = 'ordered outcome-check result: ' + '; '.join(missing)
OUT['OUTCOME'] = OUTCOME; log('PRIMARY OUTCOME (after all required checks)', OUTCOME)

# ------------------------------------------------------------------ EXPLORATORY (declared deviation; never feeds the decision)
hd = 'm_helmet50_a100'
xsrc = [X for X in INDEP if all(pair_ok(X, C, b, hd)[0] for C in ('knapsack', 'grid') for b in range(10))]
I200 = items('knapsack', 6, 'm_helmet200_a100'); V = {}
for t in TASKS:
    g = 'ICL:trec' if 'icl_trec' in t else t
    if t[0] == 'H': V.setdefault(g, set()).update(ckey(t, x) for x in I200[t].values())
VS = lambda G: {g['name']: (len(V[g['name']]) if g['name'] in V else g['U']) for g in G}
if A_.smoke: xsrc = xsrc[:1]; DELTAS = [0.0, 1.0, 3.0]
XP = run_design(hd, VS, xsrc, 'exploratory: HELMET-50 + LB16K residuals, HELMET-200 + LB16K verdict size')
OUT['exploratory'] = XP; OUT['exploratory_gap_knapsack_minus_grid'] = XP.get('gap_knapsack_minus_grid')
ka['exploratory_KA4_KA6_note'] = 'KA4-KA6 below ran on the exploratory proxy design; they gate only the proxy class, never the primary OUTCOME'
ka['exploratory'] = XP.get('known_answer')
hist = XP.get('gap_hist', np.zeros(10))
# strongest simple baseline: independence normal power with C-0001 SEs
se1 = {b: (C1[b][2] - C1[b][1]) / 3.92 for b in C1}; sem = float(np.mean(list(se1.values())))
def base_power(dl, gap):
    m = planted(dl, gap); s = np.array([se1.get(b, sem) for c in (0, 1) for b in range(10)])
    return float(np.prod([N.cdf(m[i] / s[i] - ZT) for i in TI]) * np.prod([N.cdf(m[i] / s[i] + ZH) for i in NI]))
bp = [base_power(dl, hist) for dl in DELTAS]
OUT['baseline_independence'] = dict(se_used={BUD[b]: round(v, 4) for b, v in se1.items()}, se_other=round(sem, 4), power=bp, delta80=delta80(DELTAS, bp), floss_at_0=1 - float(np.prod([N.cdf(planted(0, hist)[i] / np.array([se1.get(b, sem) for c in (0, 1) for b in range(10)])[i] + ZH) for i in NI])))
# per-task paired SD per source arm vs knapsack and vs grid (HELMET-50 + LB16K), and verdict-level (HELMET-200) where it exists
SDT = {}
for X in INDEP:
    for C in ('knapsack', 'grid'):
        for b in range(10):
            for h in ('m_helmet50_a100', 'm_helmet200_a100'):
                I0, I1 = items(X, b, h), items(C, b, h)
                if I0 is None or I1 is None: continue
                if any(set(I0[t]) != set(I1[t]) for t in TASKS): SDT[f'{X}-{C}|{BUD[b]}|{h}'] = 'row multisets differ; not computed'; continue
                SDT[f'{X}-{C}|{BUD[b]}|{h}'] = {t: round(float(np.std([sc(I0[t][k]) - sc(I1[t][k]) for k in I0[t]], ddof=1)), 3) for t in TASKS}
OUT['paired_sd'] = SDT; OUT['known_answer'] = ka
def _st(d): return 'pass' if d else 'FAIL'
PK = (OUT.get('primary') or {}).get('known_answer')
OUT['sanity_status'] = dict(
    primary=dict(KA1_inventory=_st(INV['_KA1']['passed']), KA2_recorded_scores_exact=_st(ka['KA2_recorded_scores_exact']['passed']),
                 KA2_C0001=_st(ka['KA2_C0001']['passed']), KA3_self=_st(ka['KA3_self']['passed']),
                 KA4_recentring=(_st(PK['KA4_passed']) if PK else 'not run (ordered outcome checks gave I before the primary simulation)'),
                 KA5_planted_vs_MVN=(_st(PK['KA5_planted_vs_MVN']['passed']) if PK else 'not run (ordered outcome checks gave I before the primary simulation)'),
                 KA6_seed_agreement=(_st(PK['KA6_seed_agreement']['passed']) if PK else 'not run (ordered outcome checks gave I before the primary simulation)')),
    exploratory_proxy=(dict(KA4_recentring=_st(XP['known_answer']['KA4_passed']), KA5_planted_vs_MVN=_st(XP['known_answer']['KA5_planted_vs_MVN']['passed']),
                            KA6_seed_agreement=_st(XP['known_answer']['KA6_seed_agreement']['passed']),
                            note='proxy design (HELMET-50 + LB16K residuals); gates only the proxy class, never the primary outcome')
                       if XP.get('known_answer') else dict(note='proxy not computable: ' + str(XP.get('error')))))
OUT['primary_sanity_passed'] = all(v == 'pass' for v in OUT['sanity_status']['primary'].values())
log('sanity_status', OUT['sanity_status'], 'primary_sanity_passed', OUT['primary_sanity_passed'])
# descriptive: which stored runs consumed the LongBench-E split of each verdict task (source of the zero-eligible LongBench counts)
LBE = {}
for t in [t[2:] for t in TASKS if t[0] == 'L']:
    fs = glob.glob(f'save/**/pred_e/{t}.jsonl', recursive=True)
    LBE[t] = dict(n_files=len(fs), by_model_dirkind=dict(collections.Counter(
        (re.search(r'(Llama-3\.1-8B-Instruct|Qwen3-8B|Qwen3-4B|Qwen2\.5-7B-Instruct|Mistral-7B-Instruct-v0\.3)', f) or [None, '?'])[1] + '|' + f.split('/')[-4] for f in fs)))
OUT['longbench_e_consumers'] = LBE
OUT['runtime_s'] = round(time.time() - t0, 1)
json.dump(OUT, open(f'{RES}/audit{"_smoke" if A_.smoke else ""}.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
log('done; OUTCOME', OUTCOME)
