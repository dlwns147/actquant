"""E-0002 audit-round-1 supplement (CPU only, no model calls). Uses only the saved six-label scores and archived records.

  python3 -u e0002_fix1.py <experiment_dir> [--nb N]

Writes to <experiment_dir>/results/:
  archived_inputs/      copies of the archived records the analysis reads (R17 greedy records, TREC coarse only; A100 verdict rows)
  analysis/provenance.json            sha256 / line counts of every score file, the s0le split check, copies vs. originals
  analysis/decoder_verification.json  map-construction code identity, archived-vs-new log-prob match per arm/map, gold match,
                                      decoder agreement on the verified inputs
  analysis/offset_ceiling.json        gold-informed optimal constant class offset (exact MILP optimum, verified by argmax),
                                      in-sample on all 175 questions, plus a separately labelled cross-fitted (held-out) variant
  analysis/cells_supplement.json      re-run of the registered bootstrap from the saved counts: reproduces cells.json, adds the
                                      sqrt-kappa interval + threshold classification and the number of valid AUROC draws
  analysis/margin_classification.json per seed and cell: where each 90% interval sits relative to the +-0.02 margins and kappa 0.10
"""
import hashlib, inspect, itertools, json, os, re, sys
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

E = os.path.abspath(sys.argv[1]); R = f'{E}/results'; A = f'{R}/analysis'
NB = int(sys.argv[sys.argv.index('--nb') + 1]) if '--nb' in sys.argv else 10000
SEARCH = '/login2-data/leesangjun/SJ/actquant/search'
TASK = 'icl_trec_coarse'; C = 6; PAIRS = list(itertools.combinations(range(C), 2)); MARGIN = 0.02; KMAX = 0.10
TAGS = ['fp16', 'finals:7', 'finals:13', 's0le:3', 's0le:6']; fn = lambda t: t.replace(':', '_')
T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ARCH = {'s0le:3': f'save/awq_table/2611231600_Qwen3-8B_{T_}_s0le/m_helmet200_a100/helmet_3_len16384',
        's0le:6': f'save/awq_table/2611231600_Qwen3-8B_{T_}_s0le/m_helmet200_a100/helmet_6_len16384',
        'finals:7': f'save/awq_table/2611101700_Qwen3-8B_{T_}_finals/m_helmet200_a100/helmet_7_len16384',
        'finals:13': f'save/awq_table/2611101700_Qwen3-8B_{T_}_finals/m_helmet200_a100/helmet_13_len16384'}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
nlines = lambda p: sum(1 for _ in open(p))
dump = lambda o, p: json.dump(o, open(p, 'w'), indent=1)

# ------------------------------------------------------------------ 1. archived inputs + provenance
os.makedirs(f'{R}/archived_inputs', exist_ok=True)
GEN = {}
for t in TAGS:
    src = f'{SEARCH}/save/rename/Qwen3-8B_{fn(t)}.jsonl'
    rec = next(json.loads(l) for l in open(src) if json.loads(l)['task'] == TASK)
    GEN[t] = {r['h']: r for r in rec['recs']}
    json.dump(rec, open(f'{R}/archived_inputs/R17_rename_{fn(t)}_{TASK}.json', 'w'))
for t, d in ARCH.items():
    src = f'{SEARCH}/{d}/{TASK}.jsonl'
    open(f'{R}/archived_inputs/A100_verdict_{fn(t)}_{TASK}.jsonl', 'w').write(open(src).read())
prov = {'score_files': {}, 'archived_sources': {}}
for f in ['smoke_finals13', 'fp16', 'finals_7', 'finals_13', 's0le_3', 's0le_6', 's0le_36']:
    o = f'{SEARCH}/save/rloop_e0002/{f}.jsonl'; c = f'{R}/raw_scores/{f}.jsonl'
    prov['score_files'][f] = dict(original=o, original_sha256=sha(o), original_lines=nlines(o), original_mtime=os.path.getmtime(o),
                                  copy_sha256=sha(c) if os.path.exists(c) else None, copy_identical=(sha(c) == sha(o)) if os.path.exists(c) else None,
                                  tags=sorted({json.loads(l)['tag'] for l in open(o)}))
L36 = open(f'{SEARCH}/save/rloop_e0002/s0le_36.jsonl').read().splitlines()
split_ok = {}
for t in ['s0le:3', 's0le:6']:
    want = [json.dumps(json.loads(l)) for l in L36 if json.loads(l)['tag'] == t]
    got = open(f'{SEARCH}/save/rloop_e0002/{fn(t)}.jsonl').read().splitlines()
    split_ok[t] = dict(n_in_combined=len(want), n_in_split=len(got), identical_records_in_order=want == got)
prov['s0le_split'] = split_ok
for t in TAGS:
    prov['archived_sources'][f'R17_rename_{t}'] = dict(path=f'{SEARCH}/save/rename/Qwen3-8B_{fn(t)}.jsonl', sha256=sha(f'{SEARCH}/save/rename/Qwen3-8B_{fn(t)}.jsonl'))
for t, d in ARCH.items():
    prov['archived_sources'][f'A100_verdict_{t}'] = dict(path=f'{SEARCH}/{d}/{TASK}.jsonl', sha256=sha(f'{SEARCH}/{d}/{TASK}.jsonl'))
dump(prov, f'{A}/provenance.json'); print('[provenance]', json.dumps(prov['s0le_split']), flush=True)

# ------------------------------------------------------------------ 2. load new scores
S = {t: {json.loads(l)['h']: json.loads(l) for l in open(f'{R}/raw_scores/{fn(t)}.jsonl')} for t in TAGS}
H = sorted(S['fp16']); n = len(H); CLS = S['fp16'][H[0]]['classes']; ci = {c: i for i, c in enumerate(CLS)}
assert all(sorted(S[t]) == H and sorted(GEN[t]) == H for t in TAGS)
def mats(t, k):
    SM = np.array([[S[t][h]['maps'][k]['lp'][c] for c in CLS] for h in H]); gold = np.array([ci[S[t][h]['maps'][k]['gold']] for h in H])
    return SM, gold
M = {(t, k): mats(t, k) for t in TAGS for k in range(4)}

# ------------------------------------------------------------------ 3. decoder verification
def src_of(path, name):
    txt = open(path).read(); m = re.search(rf'^def {name}\(.*?(?=^\S)', txt, re.S | re.M); body = m.group(0)
    body = re.sub(r'""".*?"""', '', body, flags=re.S); return '\n'.join(l.rstrip() for l in body.splitlines() if l.strip())
def line_with(path, pat):
    return [l.strip() for l in open(path) if pat in l]
P_GEN = f'{SEARCH}/tests/rename_probe.py'; P_SC = f'{SEARCH}/tests/rloop/e0002_score.py'
code_id = dict(
    maps_for_identical=src_of(P_GEN, 'maps_for') == src_of(P_SC, 'maps_for'),
    label_regex_identical=line_with(P_GEN, 'LAB = re.compile') == line_with(P_SC, 'LAB = re.compile'),
    label_list_identical=line_with(P_GEN, "labs = [m_.group(2)") == line_with(P_SC, "labs = [m_.group(2)"),
    substitution_identical=line_with(P_GEN, "it2['context'] = LAB.sub") == line_with(P_SC, "it2['context'] = LAB.sub"),
    tokenize_identical=line_with(P_GEN, 'enc = UH._tokenize(it2') == line_with(P_SC, 'enc = UH._tokenize(it2'),
    item_rebuild_identical=src_of(P_GEN, 'fwd') == src_of(P_SC, 'fwd') and line_with(P_GEN, 'sel = [j * b + j % b') == line_with(P_SC, 'sel = [j * b + j % b'),
    cand_lp_identical=src_of(P_GEN, 'cand_lp') == src_of(P_SC, 'cand_lp'),
    generation_call=line_with(P_GEN, 'o = mod.generate(')[0], parse_call=line_with(P_GEN, "pred = str(oth.get('parsed_output'))")[0])
dv = dict(code_identity=code_id, conventions=dict(
    generated='greedy decoding (do_sample=False, num_beams=1), stop at EOS or any newline token, max_new_tokens = HELMET generation_max_length; '
              'prediction = HELMET post_process parsed_output, stripped; correctness = HELMET exact_match against the mapped gold',
    constrained='argmax over the six terminated label scores log P(" c") + log P(newline stop); ties broken toward the lowest class index'),
    cells={})
for t in TAGS:
    for k in range(4):
        SM, gold = M[(t, k)]; diffs = []; nq_lp = 0; gold_bad = 0; pred_out = 0; ok_bad = 0
        for qi, h in enumerate(H):
            a = GEN[t][h]['maps'][k]; b = S[t][h]['maps'][k]
            gold_bad += int(a['gold'] != b['gold'])
            pred_out += int(a['pred'] not in CLS)
            ok_bad += int(float(a['ok']) != float(a['pred'] == a['gold']))
            if 'lp' in a:
                nq_lp += 1; diffs += [abs(a['lp'][c] - b['lp'][c]) for c in a['lp']]
        diffs = np.array(diffs)
        gen = np.array([ci.get(GEN[t][h]['maps'][k]['pred'], -1) for h in H]); con = np.argmax(SM, 1)
        verified = np.array(['lp' in GEN[t][h]['maps'][k] and max(abs(GEN[t][h]['maps'][k]['lp'][c] - S[t][h]['maps'][k]['lp'][c]) for c in GEN[t][h]['maps'][k]['lp']) < 1e-3 for h in H])
        dv['cells'][f'{t}|map{k}'] = dict(
            gold_mismatch=gold_bad, archived_pred_not_a_class=pred_out, archived_ok_inconsistent_with_pred_eq_gold=ok_bad,
            n_questions_with_archived_lp=nq_lp, n_label_scores_compared=int(len(diffs)),
            max_abs_lp_diff=float(diffs.max()) if len(diffs) else None, n_lp_diff_gt_1e3=int((diffs > 1e-3).sum()),
            agree_all=float((gen == con).mean()), agree_on_lp_verified=float((gen[verified] == con[verified]).mean()) if verified.any() else None,
            n_lp_verified=int(verified.sum()), gate_095_all=bool((gen == con).mean() >= 0.95))
dump(dv, f'{A}/decoder_verification.json')
print('[decoder-verify] code', code_id, flush=True)
print('[decoder-verify]', {c: (v['n_questions_with_archived_lp'], v['max_abs_lp_diff'], v['gold_mismatch'], round(v['agree_all'], 3)) for c, v in dv['cells'].items()}, flush=True)

# ------------------------------------------------------------------ 4. optimal constant offset ceiling (gold-informed)
def acc_with(SM, gold, b, idx=None):
    idx = np.arange(len(gold)) if idx is None else idx
    return float((np.argmax(SM[idx] + b, 1) == gold[idx]).mean())
def opt_offset(SM, gold, idx, eps):
    """max_b #{q in idx: argmax_c (SM[q,c]+b_c) == gold[q]} with lowest-index tie break; b_0 = 0.
    eps > 0: strict inequality against lower-index rivals (feasible -> verified lower bound). eps = 0: relaxation (upper bound)."""
    Sq, g = SM[idx], gold[idx]; m = len(idx)
    spread = float((Sq.max(1) - Sq.min(1)).max()); Bd = 5 * spread + 1; Mbig = spread + 2 * Bd + 1
    # variables: b_1..b_5 (b_0 = 0), z_q in {0,1}.  For each rival c != g_q:
    #   b_g - b_c - Mbig*z_q >= s_qc - s_qg + e - Mbig      (z_q = 1 -> gold wins; z_q = 0 -> slack, since |b_g - b_c| <= 2*Bd)
    # e = eps only against lower-index rivals (they win ties); higher-index rivals lose ties, so e = 0 there.
    nv = (C - 1) + m; rows = []; lb = []
    for q in range(m):
        for c in range(C):
            if c == g[q]: continue
            a = np.zeros(nv)
            if g[q] > 0: a[g[q] - 1] += 1
            if c > 0: a[c - 1] -= 1
            a[(C - 1) + q] = -Mbig
            e = eps                                         # eps > 0 against every rival: robust to solver tolerances (valid LB)
            rows.append(a); lb.append(Sq[q, c] - Sq[q, g[q]] + e - Mbig)
    A_ = np.array(rows); lo = np.array(lb)
    cobj = np.zeros(nv); cobj[(C - 1):] = -1
    integ = np.zeros(nv); integ[(C - 1):] = 1
    bnds = Bounds(np.r_[np.full(C - 1, -Bd), np.zeros(m)], np.r_[np.full(C - 1, Bd), np.ones(m)])
    res = milp(cobj, constraints=LinearConstraint(A_, lo, np.inf), integrality=integ, bounds=bnds, options=dict(mip_rel_gap=0, time_limit=600))
    b = np.r_[0.0, res.x[:C - 1]]; sel = np.where(res.x[C - 1:] > 0.5)[0]
    # polish: for the selected questions, maximise the smallest winning margin t (LP); t > 0 certifies every selected question correct
    nv2 = C; rows = []; lb = []
    for q in sel:
        for c in range(C):
            if c == g[q]: continue
            a = np.zeros(nv2)
            if g[q] > 0: a[g[q] - 1] += 1
            if c > 0: a[c - 1] -= 1
            a[C - 1] = -1; rows.append(a); lb.append(Sq[q, c] - Sq[q, g[q]])
    b2 = None
    if rows:
        cobj2 = np.zeros(nv2); cobj2[C - 1] = -1
        r2 = milp(cobj2, constraints=LinearConstraint(np.array(rows), np.array(lb), np.inf), integrality=np.zeros(nv2),
                  bounds=Bounds(np.r_[np.full(C - 1, -Bd), -1.0], np.r_[np.full(C - 1, Bd), 1.0]))
        if r2.status == 0 and r2.x[C - 1] > 0: b2 = np.r_[0.0, r2.x[:C - 1]]
    return dict(status=int(res.status), message=res.message, obj=float(-res.fun) / m, b=b, b_polished=b2, bound=Bd, eps=eps)
def ceiling(SM, gold, idx):
    # upper bound: relaxation that lets every selected question win by -1e-3 (ties and near-ties counted as wins); a superset of the
    # true feasible set, so its optimum is a valid upper bound that is not sensitive to solver tolerances
    up_ = opt_offset(SM, gold, idx, eps=-1e-3); best = (-1, None, None)
    cands = [up_]
    for eps in (1e-3, 1e-2):                       # every verified candidate is a valid lower bound; keep the best
        cands.append(opt_offset(SM, gold, idx, eps=eps))
    for lo_ in cands:
        for b in (lo_['b'], lo_['b_polished']):
            if b is not None and acc_with(SM, gold, b, idx) > best[0]: best = (acc_with(SM, gold, b, idx), b, lo_['eps'])
    ver = best[0]
    return dict(acc_verified=ver, acc_upper_bound=up_['obj'], exact=bool(abs(ver - up_['obj']) < 1e-12), offsets=best[1].tolist(), eps_used=best[2],
                n=len(idx), n_correct_verified=int(round(ver * len(idx))), n_correct_upper_bound=int(round(up_['obj'] * len(idx))),
                milp_status_upper=up_['status'], offset_box=up_['bound'])
folds17 = np.array(json.load(open(f'{A}/scores_for_T02.json'))['folds17'])
ceil = {}
for t in TAGS:
    for k in range(4):
        SM, gold = M[(t, k)]; all_ = np.arange(n)
        c_in = ceiling(SM, gold, all_)
        # held-out variant (separate, not gold-informed on the evaluated questions): gold-optimal b on one fold, applied to the other
        okh = np.zeros(n)
        for f in (0, 1):
            tr = np.where(folds17 != f)[0]; te = np.where(folds17 == f)[0]
            bt = ceiling(SM, gold, tr)['offsets']; okh[te] = (np.argmax(SM[te] + np.array(bt), 1) == gold[te])
        ceil[f'{t}|map{k}'] = dict(raw_constrained_acc=acc_with(SM, gold, np.zeros(C)), in_sample_gold_optimal=c_in, crossfit_seed17_gold_optimal_acc=float(okh.mean()))
        print(f'[ceiling] {t} map{k}: raw {ceil[f"{t}|map{k}"]["raw_constrained_acc"]:.4f} in-sample opt {c_in["acc_verified"]:.4f} (UB {c_in["acc_upper_bound"]:.4f}, exact {c_in["exact"]}) crossfit {okh.mean():.4f}', flush=True)
# contrasts per required cell: knapsack constrained accuracy minus the FP16 gold-optimal ceiling; and like-for-like (both arms optimally offset)
contr = {}
for bud, kt, st in [('5.155', 'finals:7', 's0le:3'), ('5.762', 'finals:13', 's0le:6')]:
    for tag in (kt, st):
        for k in range(4):
            K_ = ceil[f'{tag}|map{k}']; F_ = ceil[f'fp16|map{k}']
            contr[f'{bud}|{tag}|map{k}'] = dict(
                knapsack_raw_minus_fp16_ceiling=K_['raw_constrained_acc'] - F_['in_sample_gold_optimal']['acc_verified'],
                knapsack_ceiling_minus_fp16_ceiling=K_['in_sample_gold_optimal']['acc_verified'] - F_['in_sample_gold_optimal']['acc_verified'],
                knapsack_raw_minus_fp16_crossfit=K_['raw_constrained_acc'] - F_['crossfit_seed17_gold_optimal_acc'])
dump(dict(definition='Gold-informed: offsets chosen to maximise constrained accuracy on the very questions they are scored on (an upper '
                     'reference for what any constant class offset could attain on this sample), solved exactly as a mixed-integer program '
                     '(HiGHS, zero gap); acc_verified re-evaluates argmax with the returned offsets and lowest-index tie break; '
                     'acc_upper_bound solves the non-strict relaxation. Cross-fit: gold-optimal offsets fitted on one seed-17 fold and '
                     'applied to the other; this is a held-out quantity and is reported separately.', per_arm_map=ceil, contrasts=contr),
     f'{A}/offset_ceiling.json')

# ------------------------------------------------------------------ 5. bootstrap supplement (same estimator and saved counts as e0002_analyze.py)
def fit_offsets(D, w, mask):
    ww = w * mask; return (ww[:, None] * D).sum(0) / max(ww.sum(), 1e-12)
def kappa_and_res(SF, SK, gold, folds, w):
    D = SK - SF; D = D - D.mean(1, keepdims=True); B = np.zeros_like(D)
    for f in (0, 1): B[folds == f] = fit_offsets(D, w, folds != f)
    okK = (np.argmax(SK, 1) == gold); okA = (np.argmax(SF + B, 1) == gold); W = w.sum()
    num = den = 0.0
    for i, j in PAIRS:
        d = D[:, i] - D[:, j]; r = d - (B[:, i] - B[:, j]); num += (w * r * r).sum() / W; den += (w * d * d).sum() / W
    return (w * (okK.astype(float) - okA)).sum() / W, num / den
def auroc_w(s, pos, w):
    sp, sn, wp, wn = s[pos], s[~pos], w[pos], w[~pos]
    if wp.sum() == 0 or wn.sum() == 0: return np.nan
    Mx = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :]); return float(wp @ Mx @ wn / (wp.sum() * wn.sum()))
def dauc_mean(SF, SK, gold, w):
    d = []
    for i, j in PAIRS:
        sel = (gold == i) | (gold == j); pos = gold[sel] == i
        d.append(auroc_w(SK[sel, i] - SK[sel, j], pos, w[sel]) - auroc_w(SF[sel, i] - SF[sel, j], pos, w[sel]))
    d = np.array(d); return float(d.mean()) if not np.isnan(d).any() else np.nan
BOOT = np.load(f'{A}/bootstrap_counts.npy').astype(float)[:NB]
cells0 = json.load(open(f'{A}/cells.json'))
def folds_for(seed):
    rng = np.random.default_rng(seed); p = rng.permutation(n); f = np.zeros(n, int); f[p[n // 2:]] = 1; return f
q = lambda a: [float(np.quantile(a, .05)), float(np.quantile(a, .95))]
sup = {}; mcls = {}
def cls(ci_, m):
    if ci_ is None: return 'not estimable'
    lo, hi = ci_
    if -m <= lo and hi <= m: return 'within margin'
    if lo > m: return 'resolved above +margin'
    if hi < -m: return 'resolved below -margin'
    return 'crosses margin (unresolved)'
for seed in [17, 29, 43]:
    folds = folds_for(seed)
    for bud, kt, st in [('5.155', 'finals:7', 's0le:3'), ('5.762', 'finals:13', 's0le:6')]:
        for tag in (kt, st):
            for k in range(4):
                SF, gold = M[('fp16', k)]; SK, _ = M[(tag, k)]
                key = f'seed{seed}|{bud}|{tag}|map{k}'
                ra, ka, da = [], [], []
                for b in range(len(BOOT)):
                    r_, k_ = kappa_and_res(SF, SK, gold, folds, BOOT[b]); ra.append(r_); ka.append(k_)
                    if seed == 17: da.append(dauc_mean(SF, SK, gold, BOOT[b]))      # AUROC does not depend on the split
                ra, ka = np.array(ra), np.array(ka); sk = np.sqrt(np.clip(ka, 0, None))
                prev = cells0[key]
                ent = dict(res_acc_ci90_recomputed=q(ra), res_acc_ci90_cells_json=prev['res_acc_ci90'], kappa_ci90_recomputed=q(ka), kappa_ci90_cells_json=prev['kappa_ci90'],
                           kappa_valid_draws=int(np.isfinite(ka).sum()), sqrt_kappa_point=float(np.sqrt(max(prev['point']['kappa'], 0))), sqrt_kappa_ci90=q(sk),
                           kappa_upper_le_010=bool(q(ka)[1] <= KMAX), kappa_lower_gt_010=bool(q(ka)[0] > KMAX),
                           sqrt_kappa_upper_le_010=bool(q(sk)[1] <= KMAX), sqrt_kappa_lower_gt_010=bool(q(sk)[0] > KMAX), n_draws=len(BOOT))
                if seed == 17:
                    da = np.array(da); ent.update(dauc_valid_draws=int(np.isfinite(da).sum()), dauc_ci90_recomputed=q(da[np.isfinite(da)]), dauc_ci90_cells_json=prev['dauc_mean_ci90'])
                ent['scales_agree'] = ent['kappa_lower_gt_010'] == ent['sqrt_kappa_lower_gt_010'] and ent['kappa_upper_le_010'] == ent['sqrt_kappa_upper_le_010']
                sup[key] = ent
                mcls[key] = dict(res_acc_point=prev['point']['res_acc'], res_acc_ci90=prev['res_acc_ci90'], res_acc_vs_002=cls(prev['res_acc_ci90'], MARGIN),
                                 dauc_point=prev['point']['dauc_mean'], dauc_ci90=prev['dauc_mean_ci90'], dauc_vs_002=cls(prev['dauc_mean_ci90'], MARGIN),
                                 dauc_lower_gt_0=bool(prev['dauc_mean_ci90'][0] > 0),
                                 kappa_point=prev['point']['kappa'], kappa_ci90=prev['kappa_ci90'],
                                 kappa_vs_010='upper <= 0.10' if prev['kappa_ci90'][1] <= KMAX else ('lower > 0.10' if prev['kappa_ci90'][0] > KMAX else 'crosses 0.10'))
    print(f'[boot-sup] seed {seed} done', flush=True)
dump(sup, f'{A}/cells_supplement.json'); dump(mcls, f'{A}/margin_classification.json')
print('[margins seed17 finals]', json.dumps({k: (v['res_acc_vs_002'], v['dauc_vs_002'], v['kappa_vs_010']) for k, v in mcls.items() if k.startswith('seed17') and 'finals' in k}), flush=True)
print('[e0002_fix1] done', flush=True)
