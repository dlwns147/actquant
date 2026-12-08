"""E-0025 (T13): do task-specific allocation gains transfer?  CPU-only reader of stored E-0022 first-panel outputs.

Modes
  --selftest                         synthetic known-answer / rejection / decision fixtures (must all pass)
  --smoke-pair A.jsonl B.jsonl --task T --limit N   alignment check of N real paired clusters (prints expected fields)
  --run --e22 DIR --out DIR          full analysis (writes analysis/*.json, metrics.json, per_unit.jsonl)

Conventions (follow E-0023/code/analyze.py): rows keyed by (task, cluster); pairs require equal input_sha256; score in [0,1]
(native HELMET metric), differences reported in percentage points (pp); equal task weights.
Split: canonical key "<task>|<cluster>"; sort by sha256("T13-73|<task>|<cluster>"); first 50 per task = selection, rest = held-out.
Interval: var = sum_t s_t^2 / (36 n_t) (6 tasks, equal weight), Welch-Satterthwaite df, two-sided 95% t interval.
"""
import argparse, hashlib, json, math, os, sys
import numpy as np

TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
CAPS = {'5.155': 'knap7', '5.762': 'knap13'}
SALT = 'T13-73'
N_SEL = 50
THRESH_PP = 2.0
ALPHA = 0.05


# ---------------------------------------------------------------- statistics
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c; c = c if abs(c) > 1e-300 else 1e-300; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1.0) < 1e-14: break
    return h


def betainc(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2): return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t); p = 0.5 * betainc(df / 2, 0.5, x)
    return 1 - p if t > 0 else p


def t_ppf(q, df):
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def welch_macro(diffs):
    """diffs: {task: array of paired differences (unit scale)}. Returns dict in pp; valid=False if variance invalid/zero."""
    K = len(diffs)
    est = 100.0 * float(np.mean([np.mean(d) for d in diffs.values()]))
    comps, terms = [], []
    for t, d in diffs.items():
        n = len(d)
        if n < 2: return dict(est_pp=est, se_pp=None, df=None, lo_pp=None, hi_pp=None, valid=False, why=f'{t}: n<2')
        v = float(np.var(d, ddof=1)) * 1e4
        c = v / (K * K * n); comps.append(c); terms.append(c * c / (n - 1))
    var = float(sum(comps))
    if not np.isfinite(var) or var <= 0:
        return dict(est_pp=est, se_pp=0.0 if var == 0 else None, df=None, lo_pp=None, hi_pp=None, valid=False, why='zero or invalid total variance')
    df = var * var / sum(terms) if sum(terms) > 0 else float('inf')
    q = t_ppf(1 - ALPHA / 2, df) if np.isfinite(df) else 1.959963984540054
    se = math.sqrt(var)
    return dict(est_pp=est, se_pp=se, df=df, tcrit=q, lo_pp=est - q * se, hi_pp=est + q * se, valid=True, why='')


def decide(iv, thr=THRESH_PP):
    if not iv.get('valid'): return 'HOLD', 0, 0
    if iv['lo_pp'] >= thr: return 'WIN', 1, 0
    if iv['hi_pp'] < thr: return 'KILL', 0, 1
    return 'HOLD', 0, 0


# ---------------------------------------------------------------- loading / validation
def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def canon(task, cluster): return f'{task}|{cluster}'


def split_keys(keys):
    """keys: list of (task, cluster). Returns {task: (sel_keys, held_keys)} by salted hash order."""
    out = {}
    for t in TASKS:
        kk = sorted([k for k in keys if k[0] == t], key=lambda k: sha(f'{SALT}|{canon(*k)}'))
        out[t] = (kk[:N_SEL], kk[N_SEL:])
    return out


def check_arm(rows, name, keys, prompt_hash, gold, budget_bytes=None, expect_mem=None, metric_by_task=None):
    """Validate one arm's rows. Raises ValueError on any rejection. Returns {(task, cluster): row}."""
    D = {}
    for r in rows:
        k = (r['task'], r['cluster'])
        if k in D: raise ValueError(f'{name}: duplicate key {k}')
        if r.get('cfg') != name: raise ValueError(f'{name}: unexpected arm identity {r.get("cfg")}')
        D[k] = r
    miss = [k for k in keys if k not in D]
    if miss: raise ValueError(f'{name}: {len(miss)} missing rows, e.g. {miss[0]}')
    extra = [k for k in D if k not in set(keys)]
    if extra: raise ValueError(f'{name}: {len(extra)} unexpected rows, e.g. {extra[0]}')
    for k, r in D.items():
        if r['input_sha256'] != prompt_hash[k]: raise ValueError(f'{name}: prompt hash mismatch at {k}')
        if sha(json.dumps(r['answer'], sort_keys=True)) != gold[k]: raise ValueError(f'{name}: gold hash mismatch at {k}')
        if metric_by_task is not None and r['metric'] != metric_by_task[k[0]]: raise ValueError(f'{name}: scoring metric mismatch at {k}')
        if not (0.0 <= float(r['score']) <= 1.0): raise ValueError(f'{name}: score out of range at {k}')
    mems = {r.get('memory_bytes') for r in D.values()}
    if len(mems) != 1: raise ValueError(f'{name}: inconsistent memory_bytes {mems}')
    m = mems.pop()
    if expect_mem is not None and m != expect_mem: raise ValueError(f'{name}: memory_bytes {m} != manifest {expect_mem}')
    if budget_bytes is not None and (m is None or m > budget_bytes): raise ValueError(f'{name}: over cap {m} > {budget_bytes}')
    return D


def decode_flags(r):
    lg = r.get('top20_logits') or []
    f = []
    if not lg or not np.all(np.isfinite(lg)): f.append('nonfinite_logits')
    elif len(set(lg)) <= 1: f.append('placeholder_logits')
    if not r.get('gen_ids'): f.append('empty_generation')
    elif r['gen_ids'][0] != r['top20_ids'][0]:
        # greedy first token must be AN argmax; exact bf16 ties with the listed top-1 are valid greedy choices
        g, ids = r['gen_ids'][0], r['top20_ids']
        if g not in ids or lg[ids.index(g)] != max(lg): f.append('first_token_not_argmax')
    return f


def tie_flag(r):
    return bool(r.get('gen_ids') and r['gen_ids'][0] != r['top20_ids'][0] and not decode_flags(r))


# ---------------------------------------------------------------- selection
def task_means(S, keys_by_task):
    """S: {draw: {key: score}}; returns {draw: {task: mean}}."""
    return {d: {t: float(np.mean([S[d][k] for k in keys_by_task[t]])) for t in keys_by_task} for d in S}


def select(S, order, sel_keys):
    """order: manifest order (tie-break: earliest). Returns common draw, {task: draw}, tie info."""
    M = task_means(S, sel_keys)
    macro = {d: float(np.mean([M[d][t] for t in sel_keys])) for d in order}
    best = max(macro[d] for d in order)
    ctie = [d for d in order if abs(macro[d] - best) < 1e-12]
    common = ctie[0]
    spec, stie = {}, {}
    for t in sel_keys:
        bt = max(M[d][t] for d in order)
        tt = [d for d in order if abs(M[d][t] - bt) < 1e-12]
        spec[t] = tt[0]; stie[t] = tt
    return common, spec, dict(common_ties=ctie, task_ties=stie, sel_macro=macro, sel_task_means=M)


def contrast(S, A, B, keys_by_task):
    """A, B: draw name or {task: draw}. Returns {task: diff array (unit)} on given keys."""
    out = {}
    for t, kk in keys_by_task.items():
        a = A[t] if isinstance(A, dict) else A; b = B[t] if isinstance(B, dict) else B
        out[t] = np.array([S[a][k] - S[b][k] for k in kk], dtype=float)
    return out


# ---------------------------------------------------------------- self-test
def selftest():
    res = {}
    T2 = ['tA', 'tB']; n = 50
    noise = np.array([0.1 if i % 2 == 0 else -0.1 for i in range(n)])

    def fixture(sel_adv, held_adv):
        """sel_adv/held_adv: {draw: (advA_pp, advB_pp)} relative to reference 'ref' (score 0.5 + noise)."""
        S = {'ref': {}}; keys = {t: ([(t, f's{i}') for i in range(n)], [(t, f'h{i}') for i in range(n)]) for t in T2}
        for d in sel_adv: S[d] = {}
        for ti, t in enumerate(T2):
            for half, adv in ((0, sel_adv), (1, held_adv)):
                for i, k in enumerate(keys[t][half]):
                    S['ref'][k] = 0.3 + noise[i]
                    for d in adv: S[d][k] = 0.3 + noise[i] + adv[d][ti] / 100.0 + (0.02 * noise[(i + 1) % n] if d != 'ref' else 0)
        sel = {t: keys[t][0] for t in T2}; held = {t: keys[t][1] for t in T2}
        return S, sel, held

    S, sel, held = fixture({'A': (6, -2), 'B': (-2, 6)}, {'A': (6, -2), 'B': (-2, 6)})
    common, spec, ti = select({d: S[d] for d in ('A', 'B')}, ['A', 'B'], sel)
    F = welch_macro(contrast(S, common, 'ref', held))['est_pp']; T = welch_macro(contrast(S, spec, 'ref', held))['est_pp']
    G = welch_macro(contrast(S, spec, common, held))['est_pp']
    res['F2_T6_G4'] = bool(abs(F - 2) < 1e-9 and abs(T - 6) < 1e-9 and abs(G - 4) < 1e-9 and common == 'A' and spec == {'tA': 'A', 'tB': 'B'})
    res['tie_broken_by_manifest_order'] = bool(ti['common_ties'] == ['A', 'B'])
    S2, sel2, held2 = fixture({'A': (3, 1), 'B': (3, 1)}, {'A': (3, 1), 'B': (3, 1)})
    for k in S2['A']: S2['B'][k] = S2['A'][k]
    c2, s2, _ = select({d: S2[d] for d in ('A', 'B')}, ['A', 'B'], sel2)
    iv0 = welch_macro(contrast(S2, s2, c2, held2))
    res['identical_draws_zero_gap_hold'] = bool(iv0['est_pp'] == 0.0 and not iv0['valid'] and decide(iv0)[0] == 'HOLD')
    S3, sel3, held3 = fixture({'A': (6, -2), 'B': (-2, 6)}, {'A': (-2, 6), 'B': (6, -2)})
    c3, s3, _ = select({d: S3[d] for d in ('A', 'B')}, ['A', 'B'], sel3)
    G3 = welch_macro(contrast(S3, s3, c3, held3))['est_pp']
    G3s = welch_macro(contrast(S3, s3, c3, sel3))['est_pp']
    res['heldout_reversal_negative_gap'] = bool(abs(G3 + 4) < 1e-9 and abs(G3s - 4) < 1e-9)
    # decision fixtures (independent of the above): six tasks, 50 clusters
    rng = np.random.default_rng(0)
    def dd(mu, sd): return {t: mu / 100 + sd / 100 * rng.standard_normal(50) for t in TASKS}
    res['win_fixture'] = decide(welch_macro(dd(10, 5)))[0] == 'WIN'
    res['kill_fixture'] = decide(welch_macro(dd(-3, 5)))[0] == 'KILL'
    res['hold_fixture'] = decide(welch_macro(dd(2.5, 40)))[0] == 'HOLD'
    # Welch interval against scipy where available, plus a hand-checked t quantile
    res['t_ppf_df10'] = abs(t_ppf(0.975, 10) - 2.228138851986) < 1e-6
    try:
        from scipy import stats
        res['t_ppf_matches_scipy'] = all(abs(t_ppf(0.975, v) - stats.t.ppf(0.975, v)) < 1e-6 for v in (3, 49, 120.5, 300))
    except Exception:
        res['t_ppf_matches_scipy'] = 'scipy unavailable (hand check only)'
    # rejection fixtures
    keys = [('json_kv', 'c1'), ('json_kv', 'c2')]
    ph = {k: f'h{k[1]}' for k in keys}; gold = {k: sha(json.dumps(f'ans{k[1]}', sort_keys=True)) for k in keys}
    def rows(**over):
        rr = [dict(cfg='X', task=k[0], cluster=k[1], input_sha256=ph[k], answer=f'ans{k[1]}', metric='substring_exact_match',
                   score=1.0, memory_bytes=100) for k in keys]
        for i, r in enumerate(rr):
            for f, v in over.items():
                if isinstance(v, tuple) and v[0] == i: r[f] = v[1]
        return rr
    mt = {'json_kv': 'substring_exact_match'}
    def rejects(rr, **kw):
        try: check_arm(rr, 'X', keys, ph, gold, metric_by_task=mt, **kw); return False
        except ValueError: return True
    res['accepts_clean'] = not rejects(rows(), budget_bytes=100, expect_mem=100)
    res['rejects_missing_row'] = rejects(rows()[:1])
    res['rejects_duplicate_key'] = rejects(rows() + rows()[:1])
    res['rejects_prompt_hash'] = rejects(rows(input_sha256=(1, 'bad')))
    res['rejects_gold_hash'] = rejects(rows(answer=(0, 'wrong')))
    res['rejects_arm_identity'] = rejects(rows(cfg=(1, 'Y')))
    res['rejects_scoring_mismatch'] = rejects(rows(metric=(0, 'f1')))
    res['rejects_over_cap'] = rejects(rows(), budget_bytes=99)
    res['rejects_manifest_memory_mismatch'] = rejects(rows(), expect_mem=101)
    res['decode_tie_not_flagged'] = decode_flags(dict(gen_ids=[7], top20_ids=[5, 7, 9], top20_logits=[3.0, 3.0, 2.0])) == []
    res['decode_non_argmax_flagged'] = decode_flags(dict(gen_ids=[9], top20_ids=[5, 7, 9], top20_logits=[3.0, 3.0, 2.0])) == ['first_token_not_argmax']
    res['split_is_deterministic_and_disjoint'] = (lambda s: all(not set(a) & set(b) for a, b in s.values()))(
        split_keys([(t, f'c{i}') for t in TASKS for i in range(100)]))
    res['fixture_pass'] = bool(all(v is True or isinstance(v, str) for v in res.values()))
    return res


# ---------------------------------------------------------------- smoke pair
def smoke(pa, pb, task, limit, fx):
    A = [json.loads(x) for x in open(pa)]; B = [json.loads(x) for x in open(pb)]
    Bk = {(r['task'], r['cluster']): r for r in B}
    out = []
    for r in [x for x in A if x['task'] == task][:limit]:
        k = (r['task'], r['cluster']); s = Bk.get(k)
        rec = dict(fixture_pass=fx, task=task, cluster=r['cluster'], input_sha256=r['input_sha256'],
                   aligned=bool(s is not None and s['input_sha256'] == r['input_sha256'] and s['answer'] == r['answer'] and s['metric'] == r['metric']))
        if s is not None:
            rec.update(config_a=r['cfg'], config_b=s['cfg'], score_a=r['score'], score_b=s['score'],
                       paired_diff_pp=100.0 * (r['score'] - s['score']), generated_tokens_a=r['generated_tokens'],
                       generated_tokens_b=s['generated_tokens'], first_step_top_ids_a=r['top20_ids'][:5], first_step_top_ids_b=s['top20_ids'][:5],
                       input_sha256_b=s['input_sha256'], decode_flags_a=decode_flags(r), decode_flags_b=decode_flags(s))
        out.append(rec)
    return out


# ---------------------------------------------------------------- full run
def otype(r):
    p = r.get('parsed_output'); o = r.get('output', '')
    if not str(o).strip(): return 'empty'
    if p is None or not str(p).strip(): return 'unparsed'
    return 'parsed'


def failure_kind(r, labels):
    """Failure taxonomy for score-0 rows (denominators reported separately)."""
    if r['score'] > 0: return 'correct' if r['score'] >= 1 else 'partial_credit'
    t = otype(r)
    if t != 'parsed': return t
    m = r.get('metrics', {})
    if r['task'].startswith('icl_'):
        return 'wrong_valid_label' if str(r['parsed_output']).strip() in labels.get(r['task'], set()) else 'invalid_label'
    if r['task'] == 'json_kv':
        return 'partial_copy' if m.get('rougeL_recall', 0) > 0 else 'no_overlap'
    return 'partial_overlap' if m.get('f1', 0) > 0 else 'no_overlap'


def run(e22, out):
    os.makedirs(os.path.join(out, 'analysis'), exist_ok=True)
    R = os.path.join(e22, 'results'); info = {}
    aud = json.load(open(os.path.join(e22, 'audit.json')))
    if aud.get('pass') is not True: raise SystemExit('upstream audit not passing')
    info['upstream_audit'] = {k: aud.get(k) for k in ('pass', 'outcome', 't', 'decisive_pass')}
    panel = [json.loads(x) for x in open(os.path.join(R, 'panel', 'panel_items.jsonl'))]
    keys = [(x['task'], x['cluster']) for x in panel]
    if len(set(keys)) != len(keys): raise SystemExit('duplicate panel keys')
    cl_task = {}
    for t, c in keys: cl_task.setdefault(c, set()).add(t)
    info['clusters_disjoint_across_tasks'] = all(len(v) == 1 for v in cl_task.values())
    if not info['clusters_disjoint_across_tasks']: raise SystemExit('clusters shared across tasks; task-stratified variance invalid')
    info['clusters_per_task'] = {t: sum(k[0] == t for k in keys) for t in TASKS}
    assert all(v == 100 for v in info['clusters_per_task'].values()), info['clusters_per_task']
    ph_raw = json.load(open(os.path.join(R, 'panel', 'prompt_sha256.json')))
    ph = {k: ph_raw[canon(*k)] for k in keys}
    gold = {(x['task'], x['cluster']): sha(json.dumps(x['item']['answer'], sort_keys=True)) for x in panel}
    labels = {t: {str(x['item']['answer']).strip() for x in panel if x['task'] == t} for t in TASKS if t.startswith('icl_')}
    metric_by_task = {}
    for x in [json.loads(l) for l in open(os.path.join(R, 'p1', 'knap13.jsonl'))]:
        metric_by_task.setdefault(x['task'], x['metric'])
    # manifest
    man, budget = {}, {}
    for b in CAPS:
        d = json.load(open(os.path.join(R, 'draws', f'draws_band_{b}.json')))
        budget[b] = d['budget_bytes']
        assert d['n'] == 20 and len(d['draws']) == 20
        man[b] = [(x['name'], x['memory_bytes']) for x in d['draws']]
        for nme, m in man[b]:
            if m > budget[b]: raise SystemExit(f'over-cap draw {nme}')
    info['budget_bytes'] = budget; info['manifest'] = {b: [n for n, _ in man[b]] for b in CAPS}
    # load all arms
    RUN, flags = {}, {}
    for b in CAPS:
        arms = man[b] + [(CAPS[b], None)]
        for nme, m in arms:
            rows = [json.loads(l) for l in open(os.path.join(R, 'p1', f'{nme}.jsonl'))]
            D = check_arm(rows, nme, keys, ph, gold, budget_bytes=budget[b], expect_mem=m, metric_by_task=metric_by_task)
            RUN[nme] = D; flags[nme] = {k: decode_flags(r) for k, r in D.items() if decode_flags(r)}
    info['knapsack_memory_bytes'] = {CAPS[b]: next(iter(RUN[CAPS[b]].values()))['memory_bytes'] for b in CAPS}
    info['decode_flag_counts'] = {n: len(v) for n, v in flags.items()}
    info['first_token_bf16_tie_rows'] = {n: sum(tie_flag(r) for r in D.values()) for n, D in RUN.items()}
    S = {n: {k: float(r['score']) for k, r in D.items()} for n, D in RUN.items()}
    sp = split_keys(keys)
    selk = {t: sp[t][0] for t in TASKS}; held = {t: sp[t][1] for t in TASKS}
    info['split'] = {t: dict(selection=[c for _, c in sp[t][0]], heldout=[c for _, c in sp[t][1]]) for t in TASKS}
    res, PU, DISC, ALLD = dict(info=info), [], [], []
    for b in CAPS:
        order = [n for n, _ in man[b]]; kn = CAPS[b]
        common, spec, ti = select({d: S[d] for d in order}, order, selk)
        # decoding validity on the arms/clusters each comparison uses
        def bad(arms, kk):
            return sorted({f'{a}:{k[0]}|{k[1]}:{",".join(flags[a][k])}' for a in arms for t in kk for k in kk[t] if k in flags[a]})
        spec_arms_held = lambda kk: [(spec[t], k) for t in kk for k in kk[t]]
        def bad_spec(kk, extra):
            o = set()
            for t in kk:
                for k in kk[t]:
                    for a in (spec[t],) + tuple(extra):
                        if k in flags[a]: o.add(f'{a}:{k[0]}|{k[1]}:{",".join(flags[a][k])}')
            return sorted(o)
        C = {}
        for name, A_, B_, kk, extra in (('task_specific_minus_common_heldout', spec, common, held, (common,)),
                                         ('task_specific_minus_common_selection', spec, common, selk, (common,)),
                                         ('task_specific_minus_knapsack_heldout', spec, kn, held, (kn,)),
                                         ('common_minus_knapsack_heldout', common, kn, held, ())):
            if name.startswith('common'): fl = bad([common, kn], kk)
            else: fl = bad_spec(kk, extra)
            iv = welch_macro(contrast(S, A_, B_, kk))
            if fl: iv = dict(iv, valid=False, why=f'decoding check failed on {len(fl)} rows')
            iv['decode_failures'] = fl
            iv['per_task'] = {t: dict(diff_pp=100 * float(np.mean(v)), paired_sd_pp=100 * float(np.std(v, ddof=1)), n=len(v),
                                      se_pp=100 * float(np.std(v, ddof=1)) / math.sqrt(len(v)),
                                      a_only_wins=int((v > 0).sum()), b_only_wins=int((v < 0).sum()))
                              for t, v in contrast(S, A_, B_, kk).items()}
            C[name] = iv
            if name.endswith('heldout'):
                for t, v in contrast(S, A_, B_, kk).items():
                    for k, x in zip(kk[t], v):
                        PU.append(dict(metric=name + '_pp', group=f'heldout_{b}', unit=canon(*k), value=100 * float(x)))
        dec = decide(C['task_specific_minus_common_heldout'])
        # per-arm stats on held-out
        def armstats(a_of_t, kk):
            o = {}
            for t in kk:
                a = a_of_t[t] if isinstance(a_of_t, dict) else a_of_t
                rr = [RUN[a][k] for k in kk[t]]; ty, fk = {}, {}
                for r in rr:
                    ty[otype(r)] = ty.get(otype(r), 0) + 1
                    f = failure_kind(r, labels); fk[f] = fk.get(f, 0) + 1
                o[t] = dict(arm=a, n=len(rr), mean_score_pct=100 * float(np.mean([r['score'] for r in rr])),
                            hit_max=int(sum(r['hit_max'] for r in rr)), mean_gen_tokens=float(np.mean([r['generated_tokens'] for r in rr])),
                            output_types=ty, failure_kinds=fk)
            return o
        # discordant outputs on held-out (task-specific vs common, where the draws differ and scores differ)
        for t in TASKS:
            if spec[t] == common: continue
            for k in held[t]:
                ra, rb = RUN[spec[t]][k], RUN[common][k]
                if ra['score'] != rb['score']:
                    DISC.append(dict(cap=b, task=t, cluster=k[1], input_sha256=ra['input_sha256'], answer=ra['answer'],
                                     arms={x['cfg']: dict(score=x['score'], parsed_output=x['parsed_output'], output=x['output'][:300],
                                                          generated_tokens=x['generated_tokens'], hit_max=x['hit_max'], gen_ids=x['gen_ids'],
                                                          top20_ids=x['top20_ids'], top20_logits=x['top20_logits'],
                                                          first_step_margin=float(x['top20_logits'][0] - x['top20_logits'][1]),
                                                          failure_kind=failure_kind(x, labels)) for x in (ra, rb)}))
        # all draws' per-task scores (selection half, held-out half, full)
        full = {t: selk[t] + held[t] for t in TASKS}
        for half, kk in (('selection', selk), ('heldout', held), ('full', full)):
            M = task_means({d: S[d] for d in order + [kn]}, kk)
            for d in order + [kn]:
                ALLD.append(dict(cap=b, draw=d, half=half, manifest_rank=order.index(d) if d in order else None,
                                 memory_bytes=next(iter(RUN[d].values()))['memory_bytes'],
                                 **{t: 100 * M[d][t] for t in TASKS}, macro=100 * float(np.mean([M[d][t] for t in TASKS]))))
        res[b] = dict(common=common, task_specific=spec, ties=dict(common=ti['common_ties'], task=ti['task_ties']),
                      selection_macro_pct={d: 100 * v for d, v in ti['sel_macro'].items()},
                      contrasts=C, decision=dict(outcome=dec[0], win_flag=dec[1], kill_flag=dec[2], threshold_pp=THRESH_PP),
                      heldout_arm_stats=dict(task_specific=armstats(spec, held), common=armstats(common, held), knapsack=armstats(kn, held)))
    res['unmeasured_caps'] = 'eight other caps (4.548, 4.750, 4.953, 5.357, 5.559, 5.964, 6.165, 6.368 GiB) not measured'
    json.dump(res, open(os.path.join(out, 'analysis', 'summary.json'), 'w'), indent=1)
    with open(os.path.join(out, 'analysis', 'all_draws_task_scores.csv'), 'w') as f:
        cols = ['cap', 'draw', 'half', 'manifest_rank', 'memory_bytes'] + TASKS + ['macro']
        f.write(','.join(cols) + '\n')
        for r in ALLD: f.write(','.join('' if r[c] is None else (f'{r[c]:.4f}' if isinstance(r[c], float) else str(r[c])) for c in cols) + '\n')
    with open(os.path.join(out, 'analysis', 'discordant_heldout.jsonl'), 'w') as f:
        for r in DISC: f.write(json.dumps(r) + '\n')
    prim = res['5.762']
    M = {'win_flag': {'heldout_5.762': [prim['decision']['win_flag']]}, 'kill_flag': {'heldout_5.762': [prim['decision']['kill_flag']]}}
    for b in CAPS:
        for name, iv in res[b]['contrasts'].items():
            M.setdefault(name + '_pp', {})[f'{"heldout" if "heldout" in name else "selection"}_{b}'] = [iv['est_pp']]
            if iv.get('lo_pp') is not None:
                M.setdefault(name + '_lo95_pp', {})[f'{"heldout" if "heldout" in name else "selection"}_{b}'] = [iv['lo_pp']]
                M.setdefault(name + '_hi95_pp', {})[f'{"heldout" if "heldout" in name else "selection"}_{b}'] = [iv['hi_pp']]
    json.dump(M, open(os.path.join(out, 'metrics.json'), 'w'), indent=1)
    PU += [dict(metric='win_flag', group='heldout_5.762', unit='locked-selection', value=float(prim['decision']['win_flag'])),
           dict(metric='kill_flag', group='heldout_5.762', unit='locked-selection', value=float(prim['decision']['kill_flag']))]
    with open(os.path.join(out, 'per_unit.jsonl'), 'w') as f:
        for x in PU: f.write(json.dumps(x) + '\n')
    for b in CAPS:
        print(f'[{b}] common={res[b]["common"]} spec={res[b]["task_specific"]} decision={res[b]["decision"]}', flush=True)
        for n, iv in res[b]['contrasts'].items():
            print(f'   {n}: est={iv["est_pp"]:.3f} lo={iv.get("lo_pp")} hi={iv.get("hi_pp")} se={iv.get("se_pp")} valid={iv["valid"]} {iv["why"]}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--smoke-pair', nargs=2)
    ap.add_argument('--task', default='json_kv'); ap.add_argument('--limit', type=int, default=1)
    ap.add_argument('--run', action='store_true'); ap.add_argument('--e22'); ap.add_argument('--out')
    a = ap.parse_args()
    fx = None
    if a.selftest:
        st = selftest(); fx = st['fixture_pass']
        print('[selftest]', json.dumps(st), flush=True)
        if a.out:
            os.makedirs(os.path.join(a.out, 'analysis'), exist_ok=True)
            json.dump(st, open(os.path.join(a.out, 'analysis', 'selftest.json'), 'w'), indent=1)
        if not fx: sys.exit(1)
    if a.smoke_pair:
        for rec in smoke(a.smoke_pair[0], a.smoke_pair[1], a.task, a.limit, fx): print('[smoke]', json.dumps(rec), flush=True)
    if a.run: run(a.e22, a.out)


if __name__ == '__main__':
    main()
