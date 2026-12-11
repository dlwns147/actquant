"""E-0019 analysis (CPU, float64). Reads results/raw/{docset}_*.npz and *_summary.json written by tests/rloop/e0019_probe.py.

Per scored position p (the J evaluator's 512 shifted-loss-mask positions per document):
  e = h_arm - h_FP16 (post-final-norm states), ids = FP16 reference top-6 of its evaluated logits,
  V = rows W[top1] - W[top_k], k = 2..6 (5 x 4096), P = V^+ V (orthogonal projector onto span(V^T), via QR in float64)
  A = ||P e||^2 (projected energy), T = ||e||^2 (total energy), L = ||V e||^2 (logit-scale competitor energy).
Per document: mean over positions. Contrast: knapsack minus s0le, paired per document.
Bootstrap: 10,000 replicates, seed 11, whole documents resampled jointly (one index draw shared by every metric and budget);
95% percentile intervals.
    python analyze.py RESULTS_DIR
"""
import json, os, sys
import numpy as np

R = sys.argv[1]; RAW = os.path.join(R, 'raw')
BUD = ['4.548', '5.155', '5.357', '5.762']; TARGETS = ['5.155', '5.762']
NBOOT, SEED = 10000, 11
ARCH_J = {  # archived J at 5.155 on the 16 selection documents (sanity 4)
    's0le_J_eval': 0.04158782958984375,   # save/awq_table/2611231600_Qwen3-8B_..._s0le/archs.csv idx 3, column j (search J, vs dense teacher)
    'knap_J_ref': None,                   # filled from save/awq_table/2611220900_jr4k/Qwen3-8B (ctxfid J vs the FP16 reference pass)
}
SEARCH = '/login2-data/leesangjun/SJ/actquant/search'


def load_arch_ref():
    """archived per-config mean J: jr4k (selection docs, ctxfid) and 2611231930_heldout (held-out docs, ctxfid)."""
    import glob, csv
    T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
    out = {}
    for tag, d, plan in [('selection', 'save/awq_table/2611220900_jr4k/Qwen3-8B', '../twin/jr4k_plan_Qwen3-8B.json'),
                         ('heldout', 'save/awq_table/2611231930_heldout/Qwen3-8B', '../twin/heldout_plan_Qwen3-8B.json')]:
        q = json.load(open(os.path.join(SEARCH, plan))); cfg = {c['id']: c['arch'] for c in q['configs']}
        rows = {}
        for f in glob.glob(os.path.join(SEARCH, d, 'shard*.jsonl')):
            for l in open(f):
                x = json.loads(l); rows[x['id']] = x['J']
        K = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(os.path.join(SEARCH, f'save/awq_table/2611101700_Qwen3-8B_{T_}_finals/archs.csv')))}
        S = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(os.path.join(SEARCH, f'save/awq_table/2611231600_Qwen3-8B_{T_}_s0le/archs.csv')))}
        for b, ki, si in [('4.548', '1', '0'), ('5.155', '7', '3'), ('5.357', '9', '4'), ('5.762', '13', '6')]:
            for arm, arch in [('knap', K[ki]), ('s0le', S[si])]:
                hit = [i for i, a_ in cfg.items() if a_ == arch and i in rows]
                if hit: out[(tag, f'{arm}:{b}')] = rows[hit[0]]
    return out


def energies(Hx, H0, ids6, uniq, wrows):
    """per position A, T, L (float64). Hx, H0: [n, 4096] float16; ids6: [n, 6]."""
    pos = np.searchsorted(uniq, ids6); assert np.all(uniq[pos] == ids6)
    Wr = wrows[pos].astype(np.float64)                       # [n, 6, 4096]
    V = Wr[:, :1, :] - Wr[:, 1:, :]                           # [n, 5, 4096]
    Q, Rr = np.linalg.qr(np.transpose(V, (0, 2, 1)))         # Q [n, 4096, 5]
    sv = np.abs(np.diagonal(Rr, axis1=1, axis2=2))
    e = Hx.astype(np.float64) - H0.astype(np.float64)
    A = (np.einsum('ndk,nd->nk', Q, e) ** 2).sum(1)
    T = (e ** 2).sum(1)
    L = (np.einsum('nkd,nd->nk', V, e) ** 2).sum(1)
    return A, T, L, sv.min(1) / sv.max(1), Q, V


def boot_ci(x, idx):
    """x [ndoc] paired per-document contrast; idx [NBOOT, ndoc] shared resample indices."""
    m = x[idx].mean(1); return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def decide(sanity_ok, ci):
    """prereg decision table, first matching row. ci[(metric, budget)] = (mean, lo, hi)."""
    if not sanity_ok:
        return 'INCONCLUSIVE'
    if any(ci[('A', b)][1] > 0 for b in TARGETS):
        return 'KILL'
    a_neg = all(ci[('A', b)][2] < 0 for b in TARGETS); t_pos = all(ci[('T', b)][1] > 0 for b in TARGETS)
    if a_neg and t_pos:
        return 'PROMOTE'
    if a_neg:
        return 'HOLD_A_ONLY'
    return 'HOLD'


def fixtures():
    def mk(a, t):
        return {(m, b): v for b in TARGETS for m, v in (('A', a), ('T', t))}
    got = dict(promote=decide(True, mk((-1, -2, -0.5), (1, 0.5, 2))), kill=decide(True, mk((1, 0.5, 2), (1, 0.5, 2))),
               hold=decide(True, mk((-0.1, -1, 1), (1, 0.5, 2))), hold_a_only=decide(True, mk((-1, -2, -0.5), (0.1, -1, 1))),
               inconclusive=decide(False, mk((-1, -2, -0.5), (1, 0.5, 2))))
    want = dict(promote='PROMOTE', kill='KILL', hold='HOLD', hold_a_only='HOLD_A_ONLY', inconclusive='INCONCLUSIVE')
    return got, all(got[k] == want[k] for k in want)


def gaussian_check(Q, V, seeds=(11, 23, 47)):
    out = []
    n, d, r = Q.shape
    for s in seeds:
        rng = np.random.default_rng(s); e = rng.standard_normal((n, d))
        ratio = (np.einsum('ndk,nd->nk', Q, e) ** 2).sum(1) / (e ** 2).sum(1)
        se = ratio.std(ddof=1) / np.sqrt(n); exp = r / d
        c = rng.standard_normal((n, r)); ein = np.einsum('nk,nkd->nd', c, V)          # inside the span
        rin = (np.einsum('ndk,nd->nk', Q, ein) ** 2).sum(1) / (ein ** 2).sum(1)
        out.append(dict(seed=s, mean_ratio=float(ratio.mean()), expected=exp, mc_se=float(se), z=float((ratio.mean() - exp) / se),
                        pass_iso=bool(abs(ratio.mean() - exp) <= 3 * se), in_span_min=float(rin.min()), in_span_max=float(rin.max()),
                        pass_span=bool(abs(rin - 1).max() < 1e-9)))
    return out


def analyze_set(ds, arch_ref):
    meta = np.load(os.path.join(RAW, f'{ds}_fp16_meta.npz')); summ = json.load(open(os.path.join(RAW, f'{ds}_summary.json')))
    ids6, uniq, wrows = meta['ids6'], meta['uniq'], meta['wrows']; nd = ids6.shape[0]
    H0 = np.load(os.path.join(RAW, f'{ds}_fp16.npz'))['H']; Hrep = np.load(os.path.join(RAW, f'{ds}_fp16_repeat.npz'))['H']
    arms = ['fp16_repeat'] + [f'{w}:{b}' for b in BUD for w in ('knap', 's0le')]
    per = {}       # arm -> dict of per-doc arrays
    rank_ratio_min = 1.0; QV = None
    for arm in arms:
        Hx = Hrep if arm == 'fp16_repeat' else np.load(os.path.join(RAW, f'{ds}_{arm.replace(":", "_")}.npz'))['H']
        Ad, Td, Ld, Aall, Tall = [], [], [], [], []
        for d in range(nd):
            A, T, L, rr, Q, V = energies(Hx[d], H0[d], ids6[d], uniq, wrows)
            Ad.append(A.mean()); Td.append(T.mean()); Ld.append(L.mean()); Aall.append(A); Tall.append(T)
            rank_ratio_min = min(rank_ratio_min, float(rr.min()))
            if QV is None and d == 0: QV = (Q, V)
        st = summ['arms'][arm]
        per[arm] = dict(A=np.array(Ad), T=np.array(Td), L=np.array(Ld), AT_pos=float(np.concatenate(Aall).sum() / max(np.concatenate(Tall).sum(), 1e-300)),
                        J_eval=np.array(st['J_eval']), J_ref=np.array(st['J_ref']), TR=np.array(st['TR']),
                        top1=np.array(st['top1_change']), n_changed=np.array(st['n_changed']), outside6=np.array(st['outside_top6']))
    rng = np.random.default_rng(SEED); idx = rng.integers(0, nd, size=(NBOOT, nd))
    ci = {}; table = {}
    for b in BUD:
        k, s = per[f'knap:{b}'], per[f's0le:{b}']
        for m in ('A', 'T', 'L', 'J_eval', 'J_ref', 'TR', 'top1'):
            ci[(m, b)] = boot_ci(k[m] - s[m], idx)
        table[b] = dict(knap={m: float(k[m].mean()) for m in ('A', 'T', 'L', 'J_eval', 'J_ref', 'TR', 'top1')},
                        s0le={m: float(s[m].mean()) for m in ('A', 'T', 'L', 'J_eval', 'J_ref', 'TR', 'top1')},
                        diff={m: dict(zip(('mean', 'lo', 'hi'), ci[(m, b)])) for m in ('A', 'T', 'L', 'J_eval', 'J_ref', 'TR', 'top1')},
                        A_over_T_pooled=dict(knap=k['AT_pos'], s0le=s['AT_pos']),
                        outside_top6_share=dict(knap=float(k['outside6'].sum() / max(k['n_changed'].sum(), 1)),
                                                s0le=float(s['outside6'].sum() / max(s['n_changed'].sum(), 1))),
                        n_changed=dict(knap=int(k['n_changed'].sum()), s0le=int(s['n_changed'].sum())),
                        per_doc_diff=dict(A=(k['A'] - s['A']).tolist(), T=(k['T'] - s['T']).tolist(), L=(k['L'] - s['L']).tolist()))
    # sanity 1: FP16 vs itself
    r = per['fp16_repeat']
    s1 = dict(max_A=float(r['A'].max()), max_T=float(r['T'].max()), max_L=float(r['L'].max()),
              max_abs_state_diff=summ['fp16_repeat_max_abs_state_diff'])
    s1['pass'] = s1['max_A'] == 0 and s1['max_T'] == 0 and s1['max_L'] == 0
    # sanity 3: alignment + gap reconstruction, every arm and document
    s3 = dict(scored_positions_per_doc=int(ids6.shape[1]), gap_tol_abs=summ['gap_tol_abs'], arms={})
    ok3 = ids6.shape[1] == 512
    for arm, st in summ['arms'].items():
        je, jr = np.array(st['J_eval']), np.array(st['J_eval_recomputed'])
        s3['arms'][arm] = dict(gap_viol=int(sum(st['gap_viol'])), gap_absmax=float(max(st['gap_absmax'])), gap_rel_med_max=float(max(st['gap_rel_med'])),
                               J_eval_recompute_maxabs=float(np.abs(je - jr).max()), argmax_agree_rebuilt_doc0=st['argmax_agree_rebuilt'],
                               h_absmax=float(max(st['h_absmax'])))
        ok3 = ok3 and sum(st['gap_viol']) == 0 and max(st['h_absmax']) < 65504
    s3['pass'] = bool(ok3)
    # descriptive: C-0071 sign agreement, C-0072 L sign where A is resolved below 0
    c71 = {b: dict(A_sign=int(np.sign(ci[('A', b)][0])), T_sign=int(np.sign(ci[('T', b)][0])), L_sign=int(np.sign(ci[('L', b)][0])),
                   resolved_opposite=bool((ci[('A', b)][1] > 0 and ci[('T', b)][2] < 0) or (ci[('A', b)][2] < 0 and ci[('T', b)][1] > 0)))
           for b in BUD}
    c72 = {b: dict(A_resolved_below_0=bool(ci[('A', b)][2] < 0), L_diff=dict(zip(('mean', 'lo', 'hi'), ci[('L', b)])))
           for b in BUD if ci[('A', b)][2] < 0}
    # archived-J comparison (descriptive for held-out; sanity 4 uses the selection set)
    arch_cmp = {}
    for b in BUD:
        for w in ('knap', 's0le'):
            if (ds, f'{w}:{b}') in arch_ref:
                a_ = float(np.mean(arch_ref[(ds, f'{w}:{b}')])); n_ = float(per[f'{w}:{b}']['J_ref'].mean())
                arch_cmp[f'{w}:{b}'] = dict(archived_J_ref=a_, recomputed_J_ref=n_, rel=(n_ - a_) / a_, recomputed_J_eval=float(per[f'{w}:{b}']['J_eval'].mean()))
    return dict(docset=ds, n_docs=nd, doc_ids=meta['doc_ids'].tolist(), table=table, sanity1=s1, sanity3=s3, rank_ratio_min=rank_ratio_min,
                c0071=c71, c0072=c72, archived_J=arch_cmp, ci=ci), QV


def main():
    arch_ref = load_arch_ref()
    out = {}
    res_h, QV = analyze_set('heldout', arch_ref)
    res_s, _ = analyze_set('selection', arch_ref)
    # sanity 2 on real competitor spans (held-out doc 0, 512 positions)
    s2 = gaussian_check(*QV); s2_pass = all(x['pass_iso'] and x['pass_span'] for x in s2)
    # sanity 4: J at 5.155 on the selection documents vs archive
    sel = res_s['table']['5.155']
    kref = arch_ref.get(('selection', 'knap:5.155')); kref = float(np.mean(kref)) if kref else None
    s4 = dict(s0le_J_eval=sel['s0le']['J_eval'], s0le_archived_search_J=ARCH_J['s0le_J_eval'],
              s0le_rel=(sel['s0le']['J_eval'] - ARCH_J['s0le_J_eval']) / ARCH_J['s0le_J_eval'],
              knap_J_ref=sel['knap']['J_ref'], knap_archived_jr4k_J=kref, knap_rel=(sel['knap']['J_ref'] - kref) / kref,
              cross=dict(s0le_J_ref=sel['s0le']['J_ref'], knap_J_eval=sel['knap']['J_eval'], knap_J_eval_rel_vs_jr4k=(sel['knap']['J_eval'] - kref) / kref))
    s4['pass'] = abs(s4['s0le_rel']) <= 0.02 and abs(s4['knap_rel']) <= 0.02
    fx, s5_pass = fixtures()
    sanity = dict(s1_heldout=res_h['sanity1']['pass'], s1_selection=res_s['sanity1']['pass'], s2=s2_pass,
                  s3_heldout=res_h['sanity3']['pass'], s3_selection=res_s['sanity3']['pass'], s4=s4['pass'], s5=s5_pass)
    sanity_ok = all(sanity.values())
    out = dict(sanity=sanity, sanity_all_pass=sanity_ok, sanity2=s2, sanity4=s4, fixtures=fx,
               decision_primary=decide(sanity_ok, res_h['ci']), decision_secondary_selection_docs=decide(sanity_ok, res_s['ci']))
    for r in (res_h, res_s):
        r.pop('ci')
    out['heldout'] = res_h; out['selection'] = res_s
    json.dump(out, open(os.path.join(R, 'analysis.json'), 'w'), indent=1)
    # metrics.json (prediction keys, primary = held-out documents)
    M = {}
    T = res_h['table']
    for b in BUD:
        tag = b.replace('.', '_')
        for m, key in (('A', 'proj'), ('T', 'total'), ('L', 'logit'), ('J_eval', 'j_eval'), ('J_ref', 'j_ref'), ('TR', 'tr'), ('top1', 'top1_change')):
            dd = T[b]['diff'][m]
            M[f'{key}_diff_mean_{tag}_gib'] = {'knapsack_minus_s0le': [dd['mean']]}
            M[f'{key}_diff_ci_lower_{tag}_gib'] = {'knapsack_minus_s0le': [dd['lo']]}
            M[f'{key}_diff_ci_upper_{tag}_gib'] = {'knapsack_minus_s0le': [dd['hi']]}
    json.dump(M, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
    print(json.dumps(dict(sanity=sanity, decision_primary=out['decision_primary'], decision_secondary=out['decision_secondary_selection_docs'], s4=s4), indent=1))
    for nm, r in (('heldout', res_h), ('selection', res_s)):
        print(f'== {nm} ({r["n_docs"]} docs) rank ratio min {r["rank_ratio_min"]:.3e}')
        for b in BUD:
            t = r['table'][b]
            print(b, ' '.join(f"{m} k {t['knap'][m]:.5g} s {t['s0le'][m]:.5g} d {t['diff'][m]['mean']:+.4g} [{t['diff'][m]['lo']:+.4g},{t['diff'][m]['hi']:+.4g}]"
                              for m in ('A', 'T', 'L', 'J_ref', 'TR', 'top1')), 'out6', t['outside_top6_share'])


if __name__ == '__main__':
    main()
