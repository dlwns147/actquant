"""E-0002 (rloop, thread T01) analysis: held-out class offsets on archived TREC coarse questions. CPU only.
Inputs: six-label scores from tests/rloop/e0002_score.py (save/rloop_e0002/<tag>.jsonl), archived R17 greedy outputs (save/rename/Qwen3-8B_<tag>.jsonl),
archived A100 HELMET-200 verdict rows (row weights + archived generated accuracy).
    python3 tests/rloop/e0002_analyze.py <out_dir> [--fixtures-only]"""
import json, os, sys, hashlib, itertools
import numpy as np

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
FIX_ONLY = '--fixtures-only' in sys.argv
NB = int(os.environ.get('E2_NB', 10000)); SEEDS = [17, 29, 43]; MARGIN = 0.02; KMAX = 0.10
C = 6; PAIRS = list(itertools.combinations(range(C), 2))

# ------------------------------------------------------------------ core estimators
def argmax_tb(S):                       # fixed class-index tie break: lowest index among maxima
    return np.argmax(S, axis=1)

def fit_offsets(D, w, mask):            # D centered within question (n, C); weighted mean over training questions
    ww = w * mask
    return (ww[:, None] * D).sum(0) / max(ww.sum(), 1e-12)

def cell_stats(SF, SK, gold, folds, w):
    """SF, SK: (n, C) log scores; gold (n,) class index; folds (n,) in {0,1}; w (n,) multiplicities (bootstrap counts)."""
    D = SK - SF; D = D - D.mean(1, keepdims=True)
    B = np.zeros_like(D)
    for f in (0, 1):
        b = fit_offsets(D, w, folds != f); B[folds == f] = b
    okK = (argmax_tb(SK) == gold).astype(float); okF = (argmax_tb(SF) == gold).astype(float)
    okA = (argmax_tb(SF + B) == gold).astype(float)
    W = w.sum()
    res_acc = (w * (okK - okA)).sum() / W
    raw_gap_c = (w * (okK - okF)).sum() / W
    # pairwise residual fraction kappa (frozen primary normalization)
    num = den = 0.0
    for i, j in PAIRS:
        d = D[:, i] - D[:, j]; r = d - (B[:, i] - B[:, j])
        num += (w * r * r).sum() / W; den += (w * d * d).sum() / W
    num /= len(PAIRS); den /= len(PAIRS)
    kappa = num / den if den > 0 else np.nan
    return dict(res_acc=res_acc, raw_gap_constrained=raw_gap_c, kappa=kappa, msd=den, msr=num,
                accK_c=(w * okK).sum() / W, accF_c=(w * okF).sum() / W, accFadj_c=(w * okA).sum() / W)

def auroc_w(s, pos, w):
    """weighted AUROC, ties half credit; s scores, pos boolean, w weights."""
    sp, sn, wp, wn = s[pos], s[~pos], w[pos], w[~pos]
    if wp.sum() == 0 or wn.sum() == 0: return np.nan
    M = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
    return float(wp @ M @ wn / (wp.sum() * wn.sum()))

def ordering(SF, SK, gold, w):
    out = []
    for i, j in PAIRS:
        sel = (gold == i) | (gold == j)
        if sel.sum() == 0: out.append((np.nan, np.nan)); continue
        pos = gold[sel] == i
        aF = auroc_w(SF[sel, i] - SF[sel, j], pos, w[sel]); aK = auroc_w(SK[sel, i] - SK[sel, j], pos, w[sel])
        out.append((aF, aK))
    out = np.array(out); d = out[:, 1] - out[:, 0]
    return dict(auc_F=out[:, 0].tolist(), auc_K=out[:, 1].tolist(), dauc=d.tolist(), dauc_mean=float(np.mean(d)) if not np.isnan(d).any() else np.nan)

def transitions(SF, SK, gold, tol=0.0):
    """counts of positive-negative question pairs moving between correct / tie / reversed (FP16 -> knapsack), summed over 15 class pairs."""
    T = np.zeros((3, 3), int)
    def st(x):
        return np.where(x > tol, 0, np.where(x < -tol, 2, 1))
    for i, j in PAIRS:
        p = np.where(gold == i)[0]; n = np.where(gold == j)[0]
        if len(p) == 0 or len(n) == 0: continue
        sF = SF[:, i] - SF[:, j]; sK = SK[:, i] - SK[:, j]
        a = st(sF[p][:, None] - sF[n][None, :]).ravel(); b = st(sK[p][:, None] - sK[n][None, :]).ravel()
        np.add.at(T, (a, b), 1)
    return T

# ------------------------------------------------------------------ known-answer fixtures
def fixtures():
    rng = np.random.default_rng(0); res = {}
    n = 120; gold = np.repeat(np.arange(C), n // C); folds = np.arange(n) % 2; w = np.ones(n)
    SF = rng.normal(0, 2, (n, C)); SF[np.arange(n), gold] += 1.5
    v = np.array([0.7, -0.3, 1.2, 0.0, -0.9, 0.4]); SK = SF + v + rng.normal(0, 1, (n, 1))     # planted class vector + per-question constant
    D = SK - SF; D -= D.mean(1, keepdims=True); b = fit_offsets(D, w, np.ones(n, bool))
    pd_err = max(abs((b[i] - b[j]) - (v[i] - v[j])) for i, j in PAIRS)
    cs = cell_stats(SF, SK, gold, folds, w); o = ordering(SF, SK, gold, w)
    # held-out residual accuracy against the planted vector applied to FP16 is exactly zero
    res['planted'] = dict(pairwise_diff_maxerr=pd_err, res_acc=cs['res_acc'], kappa=cs['kappa'], dauc_mean=o['dauc_mean'],
                          passed=bool(pd_err < 1e-9 and abs(cs['res_acc']) < 1e-12 and cs['kappa'] < 1e-12 and abs(o['dauc_mean']) < 1e-12))
    # doubling: balanced fixture, pairwise margins varying and zero-mean per class -> b = 0, kappa = 1
    base = rng.normal(0, 1, (n, C)); base -= base.mean(1, keepdims=True)
    base = np.concatenate([base, -base[:, ::-1] * 0 - base], 0)          # sign-symmetric -> exact zero class means
    g2 = np.concatenate([gold, gold]); base[np.arange(2 * n), g2] += 3.0
    base -= base.mean(1, keepdims=True); base -= base.mean(0, keepdims=True)   # exact zero-mean class offsets
    f2 = np.arange(2 * n) % 2; w2 = np.ones(2 * n)
    cs2 = cell_stats(base, 2 * base, g2, f2, w2); o2 = ordering(base, 2 * base, g2, w2); T2 = transitions(base, 2 * base, g2)
    winners_same = bool((argmax_tb(base) == argmax_tb(2 * base)).all())
    res['doubling'] = dict(kappa=cs2['kappa'], dauc_mean=o2['dauc_mean'], offdiag_transitions=int(T2.sum() - np.trace(T2)), winners_same=winners_same,
                           passed=bool(cs2['kappa'] > KMAX and abs(o2['dauc_mean']) < 1e-12 and T2.sum() == np.trace(T2) and winners_same))
    # binary reversal: one positive above one negative -> AUROC 1; reverse -> 0
    a1 = auroc_w(np.array([1.0, 0.0]), np.array([True, False]), np.ones(2)); a0 = auroc_w(np.array([0.0, 1.0]), np.array([True, False]), np.ones(2))
    res['binary_reversal'] = dict(auc_before=a1, auc_after=a0, passed=bool(a1 == 1.0 and a0 == 0.0))
    res['all_passed'] = all(v['passed'] for v in res.values())
    return res

FX = fixtures(); json.dump(FX, open(f'{OUT}/fixtures.json', 'w'), indent=1); print('[fixtures]', json.dumps(FX), flush=True)
if FIX_ONLY: sys.exit(0 if FX['all_passed'] else 1)
assert FX['all_passed'], 'known-answer fixtures failed -> inconclusive'

# ------------------------------------------------------------------ load + alignment
SC = 'save/rloop_e0002'; RN = 'save/rename'; TASK = 'icl_trec_coarse'
T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ARCH = {'s0le:3': f'save/awq_table/2611231600_Qwen3-8B_{T_}_s0le/m_helmet200_a100/helmet_3_len16384',
        's0le:6': f'save/awq_table/2611231600_Qwen3-8B_{T_}_s0le/m_helmet200_a100/helmet_6_len16384',
        'finals:7': f'save/awq_table/2611101700_Qwen3-8B_{T_}_finals/m_helmet200_a100/helmet_7_len16384',
        'finals:13': f'save/awq_table/2611101700_Qwen3-8B_{T_}_finals/m_helmet200_a100/helmet_13_len16384'}
TAGS = [t for t in ['fp16', 'finals:7', 'finals:13', 's0le:3', 's0le:6'] if os.path.exists(f'{SC}/{t.replace(":", "_")}.jsonl')]
fname = lambda t: t.replace(':', '_')
S = {}; GEN = {}; align = {}
for t in TAGS:
    S[t] = {json.loads(l)['h']: json.loads(l) for l in open(f'{SC}/{fname(t)}.jsonl')}
    g = next(json.loads(l) for l in open(f'{RN}/Qwen3-8B_{fname(t)}.jsonl') if json.loads(l)['task'] == TASK)
    GEN[t] = {r['h']: r for r in g['recs']}
H = sorted(S['fp16']); n = len(H)
for t in TAGS:
    assert sorted(S[t]) == H, f'{t}: question set differs'
    bad = 0
    for h in H:
        for k in range(4):
            a_, b_ = S[t][h]['maps'][k], S['fp16'][h]['maps'][k]
            bad += int(a_['prompt_sha256'] != b_['prompt_sha256'] or a_['gold'] != b_['gold'] or GEN[t][h]['maps'][k]['gold'] != a_['gold'])
    align[t] = dict(n_questions=len(S[t]), misaligned=bad, generated_records=len(GEN[t]))
    assert bad == 0, f'{t}: prompt/gold misalignment {bad}'
CLS = S['fp16'][H[0]]['classes']; assert all(S[t][h]['classes'] == CLS for t in TAGS for h in H) and len(CLS) == C
ci = {c: i for i, c in enumerate(CLS)}
def mats(t, k):
    SM = np.array([[S[t][h]['maps'][k]['lp'][c] for c in CLS] for h in H]); gold = np.array([ci[S[t][h]['maps'][k]['gold']] for h in H])
    gen = [GEN[t][h]['maps'][k]['pred'] for h in H]; gok = np.array([GEN[t][h]['maps'][k]['ok'] for h in H])
    return SM, gold, gen, gok
M = {(t, k): mats(t, k) for t in TAGS for k in range(4)}

# archived row weights (200 A100 verdict rows -> multiplicity per prompt hash) and archived generated accuracy
mult = {}
for x in map(json.loads, open(f'{ARCH["s0le:3"]}/{TASK}.jsonl')): mult[x['input_sha256']] = mult.get(x['input_sha256'], 0) + 1
arch_acc = {t: float(np.mean([json.loads(l)['metrics']['exact_match'] for l in open(f'{ARCH[t]}/{TASK}.jsonl')])) for t in ARCH}
wrow = np.array([mult.get(h, 0) for h in H], float)
repro = {'archived_A100_200row_generated_acc': arch_acc, 'rows': int(wrow.sum()), 'unique_matched': int((wrow > 0).sum())}
for t in TAGS:
    gok = M[(t, 0)][3]
    repro[t] = dict(R17_L40S_unique=float(gok.mean()), R17_L40S_rowweighted=float((wrow * gok).sum() / wrow.sum()),
                    per_map_unique=[float(M[(t, k)][3].mean()) for k in range(4)])
repro['targets'] = {'fp16': 0.680, 'finals:7': 0.789, 'finals:13': 0.789, 's0le:6': 0.680}
json.dump(dict(alignment=align, reproduction=repro), open(f'{OUT}/alignment_repro.json', 'w'), indent=1)
print('[repro]', json.dumps(repro), flush=True)

# ------------------------------------------------------------------ repeat noise
noise = {}
for t in TAGS:
    E = []
    for h in H:
        m0 = S[t][h]['maps'][0]
        if 'rep' in m0: E.append([m0['lp'][c] - m0['rep'][c] for c in CLS])
    E = np.array(E)
    if len(E):
        pe = np.array([[e[i] - e[j] for i, j in PAIRS] for e in E])
        noise[t] = dict(n=len(E), max_abs_score_diff=float(np.abs(E).max()), mean_sq_pair_diff=float((pe ** 2).mean()),
                        rep_argmax_agree=float(np.mean([np.argmax([S[t][h]['maps'][0]['lp'][c] for c in CLS]) == np.argmax([S[t][h]['maps'][0]['rep'][c] for c in CLS]) for h in H if 'rep' in S[t][h]['maps'][0]])),
                        rep_classes=sorted({S[t][h]['maps'][0]['gold'] for h in H if 'rep' in S[t][h]['maps'][0]}))
json.dump(noise, open(f'{OUT}/repeat_noise.json', 'w'), indent=1); print('[noise]', json.dumps(noise), flush=True)

# ------------------------------------------------------------------ decoder agreement + generated attribution
dec = {}
for t in TAGS:
    for k in range(4):
        SM, gold, gen, gok = M[(t, k)]
        cpred = [CLS[i] for i in argmax_tb(SM)]
        dec[f'{t}|{k}'] = dict(agree=float(np.mean([a == b for a, b in zip(gen, cpred)])), gen_acc=float(gok.mean()), constrained_acc=float((argmax_tb(SM) == gold).mean()),
                               discordant=[dict(h=h[:12], gen=g_, constrained=c_, gold=CLS[gd], gen_ok=float(o_)) for h, g_, c_, gd, o_ in zip(H, gen, cpred, gold, gok) if g_ != c_])
json.dump(dec, open(f'{OUT}/decoder_agreement.json', 'w'), indent=1)
print('[decoder]', {k: (round(v['agree'], 3), round(v['gen_acc'], 3), round(v['constrained_acc'], 3)) for k, v in dec.items()}, flush=True)

# ------------------------------------------------------------------ cells, bootstrap
BUD = [('5.155', 'finals:7', 's0le:3'), ('5.762', 'finals:13', 's0le:6')]
def folds_for(seed):
    rng = np.random.default_rng(seed); p = rng.permutation(n); f = np.zeros(n, int); f[p[n // 2:]] = 1; return f
def all_stats(w, folds, K='finals'):
    out = {}
    for bud, kt, st in BUD:
        tag = kt if K == 'finals' else st
        if tag not in TAGS: continue
        for k in range(4):
            SF, gold, _, gF = M[('fp16', k)]; SK, _, _, gK = M[(tag, k)]
            cs = cell_stats(SF, SK, gold, folds, w); o = ordering(SF, SK, gold, w)
            W = w.sum(); gen_gain = (w * (gK - gF)).sum() / W
            cs.update(dauc_mean=o['dauc_mean'], gen_gain=gen_gain, gen_minus_constrained_gain=gen_gain - cs['raw_gap_constrained'])
            out[f'{bud}|{tag}|map{k}'] = cs
    return out
rngb = np.random.default_rng(20261203); BOOT = rngb.multinomial(n, np.ones(n) / n, size=NB).astype(float)   # shared across arms, maps, budgets, seeds
KEYS = ['res_acc', 'kappa', 'dauc_mean', 'raw_gap_constrained', 'gen_gain', 'gen_minus_constrained_gain', 'msd', 'msr']
report = {}
for seed in SEEDS:
    folds = folds_for(seed); w1 = np.ones(n)
    for K in ('finals', 's0le'):
        pt = all_stats(w1, folds, K)
        if not pt: continue
        draws = {c: {k: [] for k in KEYS} for c in pt}
        for b in range(NB):
            st_ = all_stats(BOOT[b], folds, K)
            for c in st_:
                for k in KEYS: draws[c][k].append(st_[c][k])
        for c in pt:
            r = dict(point={k: float(v) for k, v in pt[c].items()})
            for k in KEYS:
                a_ = np.array(draws[c][k], float); a_ = a_[~np.isnan(a_)]
                r[k + '_ci90'] = [float(np.quantile(a_, .05)), float(np.quantile(a_, .95))] if len(a_) else None
            r['kappa_sqrt_point'] = float(np.sqrt(max(pt[c]['kappa'], 0)))
            report[f'seed{seed}|{c}'] = r
        print(f'[boot] seed {seed} {K} done', flush=True)
        if seed != 17: pass
json.dump(report, open(f'{OUT}/cells.json', 'w'), indent=1)

# offsets, per-pair ordering, transitions (point, primary seed)
det = {}
folds = folds_for(17)
for bud, kt, st in BUD:
    for tag in (kt, st):
        if tag not in TAGS: continue
        for k in range(4):
            SF, gold, _, _ = M[('fp16', k)]; SK = M[(tag, k)][0]
            D = SK - SF; D -= D.mean(1, keepdims=True)
            o = ordering(SF, SK, gold, np.ones(n))
            tol = np.sqrt(noise.get(tag, {}).get('mean_sq_pair_diff', 0) + noise.get('fp16', {}).get('mean_sq_pair_diff', 0))
            det[f'{bud}|{tag}|map{k}'] = dict(offset_full=D.mean(0).tolist(), offset_fold0=fit_offsets(D, np.ones(n), folds == 0).tolist(), offset_fold1=fit_offsets(D, np.ones(n), folds == 1).tolist(),
                                              class_counts=np.bincount(gold, minlength=C).tolist(), per_pair=dict(zip([f'{CLS[i]}v{CLS[j]}' for i, j in PAIRS], zip(o['auc_F'], o['auc_K']))),
                                              transitions_exact=transitions(SF, SK, gold).tolist(), transitions_noise_tol=transitions(SF, SK, gold, tol).tolist(), noise_tol=float(tol))
json.dump(det, open(f'{OUT}/details.json', 'w'), indent=1)
# raw per-question scores for the sibling ordering thread
json.dump(dict(classes=CLS, hashes=H, folds17=folds.tolist(), scores={f'{t}|map{k}': M[(t, k)][0].tolist() for t in TAGS for k in range(4)},
               gold={f'map{k}': M[('fp16', k)][1].tolist() for k in range(4)}), open(f'{OUT}/scores_for_T02.json', 'w'))
np.save(f'{OUT}/bootstrap_counts.npy', BOOT.astype(np.int16))

# ------------------------------------------------------------------ decision summary (primary seed 17, knapsack cells)
summ = {}
for c, r in report.items():
    if not c.startswith('seed17|') or '|finals' not in c: continue
    ra, ka, oa = r['res_acc_ci90'], r['kappa_ci90'], r['dauc_mean_ci90']
    summ[c] = dict(res_acc_within=bool(ra and -MARGIN <= ra[0] and ra[1] <= MARGIN), dauc_within=bool(oa and -MARGIN <= oa[0] and oa[1] <= MARGIN),
                   kappa_upper_le_010=bool(ka and ka[1] <= KMAX), kappa_lower_gt_010=bool(ka and ka[0] > KMAX),
                   dauc_lower_pos=bool(oa and oa[0] > 0), dauc_upper_le0=bool(oa and oa[1] <= 0), dauc_lower_gt_002=bool(oa and oa[0] > MARGIN))
dec_ok = {k: v['agree'] >= 0.95 for k, v in dec.items()}
json.dump(dict(cells=summ, decoder_agreement_ge_095=dec_ok), open(f'{OUT}/decision_inputs.json', 'w'), indent=1)
print('[summary]', json.dumps(summ), flush=True); print('[decoder>=0.95]', dec_ok, flush=True)
print('[e0002_analyze] done', flush=True)
