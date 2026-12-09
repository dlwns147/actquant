"""E-0055 registered verdict (prereg 'Verdict rule'), CPU only.
    python3 -u code/verdict.py --raw results/raw --out results [--B 10000 --seed 55]
Reads <raw>/{fp16,knapsack,s0le}.jsonl (code/score_items.py), joins the arms by prompt hash, and writes
<out>/registered_verdict.json (verdict of record) and <out>/item_table.jsonl (per item x arm x correction rows for the
breakdown / per_unit). The core (analyze) takes plain arrays so code/test_fixtures.py runs the same code on fixtures.

Definitions (prereg Estimand / Verdict rule):
  scores: R_a[i, l] real, C_a[i, l] content-free label scores (l = label integer 0..n-1), arm a in F (FP16), K, S.
  perm[i, k] = label of semantic class k in item i; gold[i] = gold label.
  allocation-induced content-free offset: Delta_a[i] = centre(C_a[i]) - centre(C_F[i])  (centre = minus the mean over labels).
  held-out offsets (task-level, leave out EVERY copy of the held-out question; weights w = bootstrap multiplicities):
    S: mean over the other questions of Delta in semantic-class coordinates, mapped back through item i's permutation;
    L: the same in literal-label coordinates;
    J: least squares Delta_j[l] ~ alpha[class_j(l)] + beta[l] over the other questions (backfitting to convergence;
       the correction alpha[class_i(l)] + beta[l] is identified, the split is not).
  corrected scores R_a - offset (K and S only; FP16 is never corrected). Prediction = argmax with ties -> lowest label.
  gap = sum_w (correct_K - correct_S) pooled over the 4 tasks; f_c = 1 - gap_c / gap_raw (0 when gap_raw <= 0).
  d_c = 1 - net_after / net_before on the ORIGINAL discordant questions (exactly one of K / S raw-correct, signed
    toward the raw winner); an arm's correctness change there is credited only if (i) |m_cor - m_F| < |m_raw - m_F|,
    m = score(gold) - score(rival), rival = the wrong label on the incorrect side of the transition (raw argmax for
    wrong -> right, corrected argmax for right -> wrong), m_F = FP16's real margin on the same pair, AND (ii) the
    corrected gold-vs-rival ordering (tie rule: lower label wins) equals FP16's; otherwise the arm keeps its raw
    correctness. net_before = gap_raw; d = 0 when gap_raw <= 0.
  Bootstrap: B draws (seed 55), paired question records resampled within task; offsets refit in every draw;
  Bonferroni over S / L / J: bounds = (0.05/6, 1 - 0.05/6) quantiles (0.833th / 99.167th percentiles).
  Verdict: raw pooled net gap (full sample) < 20 -> HOLD; WIN iff some c: lower(f_c) > 0.3 and lower(d_c) > 0.3;
  KILL iff all c: upper(f_c) < 0.3 and upper(d_c) < 0.3; else HOLD."""
import argparse, json, os, sys, time
import numpy as np

CORR = ('S', 'L', 'J')
Q_LO, Q_HI = 100 * 0.05 / 6, 100 * (1 - 0.05 / 6)


def centre(x):
    return x - x.mean(1, keepdims=True)


def to_class(x, perm):
    """label coords (n, L) -> class coords (n, K): out[i, k] = x[i, perm[i, k]]."""
    return np.take_along_axis(x, perm, 1)


def to_label(y, cls):
    """class coords (n, K) -> label coords: out[i, l] = y[i, cls[i, l]]."""
    return np.take_along_axis(y, cls, 1)


def loo_mean(X, w):
    """X (n, d), w (n,): for each i the w-weighted mean over j != i (every copy of i left out)."""
    W = w.sum(); tot = (w[:, None] * X).sum(0)
    den = (W - w)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        return (tot[None, :] - w[:, None] * X) / den


def loo_joint(Dl, perm, cls, w, tol=1e-10, it_max=2000):
    """Leave-one-out additive fit Delta[j, l] ~ alpha[class_j(l)] + beta[l]; returns the fitted correction in label
    coords for every held-out i (n, L) by backfitting (alternating least squares), all i at once."""
    n, L = Dl.shape
    Dc = to_class(Dl, perm)
    W = w.sum(); Wi = (W - w)[:, None]
    DLi = (w[:, None] * Dl).sum(0)[None, :] - w[:, None] * Dl
    DCi = (w[:, None] * Dc).sum(0)[None, :] - w[:, None] * Dc
    Q = np.zeros((L, L))                                     # Q[l, k] = sum_j w_j [perm_j[k] == l]
    np.add.at(Q, (perm.ravel(), np.repeat(np.arange(L)[None, :], n, 0).ravel()), np.repeat(w, L))
    alpha = np.zeros((n, L)); fit_old = np.zeros((n, L))
    for it in range(it_max):
        Qa = alpha @ Q.T - w[:, None] * to_label(alpha, cls)          # Q_i alpha_i
        beta = (DLi - Qa) / Wi
        Qb = beta @ Q - w[:, None] * to_class(beta, perm)             # Q_i^T beta_i
        alpha = (DCi - Qb) / Wi
        fit = to_label(alpha, cls) + beta
        if np.max(np.abs(fit - fit_old)) < tol:
            break
        fit_old = fit
    return fit, it + 1


def argmax_first(X):
    return X.argmax(1)                                       # numpy: first maximum = lowest label (scorer's tie rule)


def gold_first(X, g, r):
    """True iff the gold label ranks before the rival under argmax's tie rule."""
    sg = X[np.arange(len(g)), g]; sr = X[np.arange(len(g)), r]
    return (sg > sr) | ((sg == sr) & (g < r))


def margin(X, g, r):
    return X[np.arange(len(g)), g] - X[np.arange(len(g)), r]


def offsets(t, w, arm):
    """held-out offsets (label coords) of one arm for every item of task t: dict S / L / J."""
    D = centre(t['C'][arm]) - centre(t['C']['F'])
    oS = to_label(loo_mean(to_class(D, t['perm']), w), t['cls'])
    oL = loo_mean(D, w)
    oJ, nit = loo_joint(D, t['perm'], t['cls'], w)
    return {'S': oS, 'L': oL, 'J': oJ}, nit


def task_stats(t, w, detail=False):
    """per-item raw and corrected correctness + credited correctness on discordant items, for weights w."""
    g = t['gold']; RF = t['R']['F']
    out = {'raw': {}, 'cor': {c: {} for c in CORR}, 'cred': {c: {} for c in CORR}, 'pred': {}, 'nit': {}}
    keep = w > 0
    for arm in ('K', 'S'):
        R = t['R'][arm]; p_raw = argmax_first(R); c_raw = (p_raw == g).astype(int)
        out['raw'][arm] = c_raw; out['pred'][(arm, 'raw')] = p_raw
        off, out['nit'][arm] = offsets(t, w, arm)
        for c in CORR:
            Rc = R - np.nan_to_num(off[c]); p = argmax_first(Rc); cc = (p == g).astype(int)
            out['cor'][c][arm] = cc; out['pred'][(arm, c)] = p
            ch = cc != c_raw
            rival = np.where(c_raw == 1, p, p_raw)                       # wrong label on the incorrect side
            mF, mr, mc = margin(RF, g, rival), margin(R, g, rival), margin(Rc, g, rival)
            ok_i = np.abs(mc - mF) < np.abs(mr - mF)
            ok_ii = gold_first(Rc, g, rival) == gold_first(RF, g, rival)
            credited = ch & ok_i & ok_ii
            out['cred'][c][arm] = np.where(credited, cc, c_raw)
            if detail:
                out.setdefault('credit', {})[(arm, c)] = dict(changed=ch, ok_i=ok_i, ok_ii=ok_ii, rival=rival, m_F=mF, m_raw=mr, m_cor=mc,
                                                              off=off[c])
    out['keep'] = keep
    return out


def frac_removed(gap_raw, remaining):
    """(gap_raw - remaining) / gap_raw (0 when gap_raw <= 0). Counts are integers (integer bootstrap multiplicities),
    so the numerator and denominator are exact integers and one IEEE division gives the correctly rounded rational:
    6/20 -> exactly float(0.3), which fails a strict '> 0.3' gate (1 - 14/20 gave 0.30000000000000004; launch_1)."""
    if gap_raw <= 0:
        return 0.0
    num, den = round(gap_raw - remaining), round(gap_raw)
    assert abs((gap_raw - remaining) - num) < 1e-6 and abs(gap_raw - den) < 1e-6, (gap_raw, remaining)
    return num / den


def pooled(tasks, ws, detail=False):
    """f_c, d_c and counts pooled over tasks for weights ws (list of (n_t,) arrays)."""
    gap_raw = 0.0; gap = {c: 0.0 for c in CORR}; net_after = {c: 0.0 for c in CORR}
    tie = {c: {'K_gain': 0.0, 'K_loss': 0.0, 'S_gain': 0.0, 'S_loss': 0.0} for c in CORR}
    per_task = []
    for t, w in zip(tasks, ws):
        st = task_stats(t, w, detail)
        rK, rS = st['raw']['K'], st['raw']['S']; disc = rK != rS
        gap_raw += float((w * (rK - rS)).sum())
        for c in CORR:
            cK, cS = st['cor'][c]['K'], st['cor'][c]['S']
            gap[c] += float((w * (cK - cS)).sum())
            net_after[c] += float((w * disc * (st['cred'][c]['K'] - st['cred'][c]['S'])).sum())
            tied = ~disc
            for arm, rr, cc in (('K', rK, cK), ('S', rS, cS)):
                tie[c][f'{arm}_gain'] += float((w * tied * ((rr == 0) & (cc == 1))).sum())
                tie[c][f'{arm}_loss'] += float((w * tied * ((rr == 1) & (cc == 0))).sum())
        per_task.append(st)
    f = {c: frac_removed(gap_raw, gap[c]) for c in CORR}
    d = {c: frac_removed(gap_raw, net_after[c]) for c in CORR}
    return dict(gap_raw=gap_raw, gap=gap, net_after=net_after, f=f, d=d, tied=tie), per_task


def decide(gap_raw_full, lo, hi, thr=0.3, min_gap=20):
    if gap_raw_full < min_gap:
        return 'HOLD', [], 'precondition: raw pooled net gap %g < %d' % (gap_raw_full, min_gap)
    win = [c for c in CORR if lo['f'][c] > thr and lo['d'][c] > thr]
    if win:
        return 'WIN', win, 'lower(f_c) > 0.3 and lower(d_c) > 0.3 for ' + ','.join(win)
    if all(hi['f'][c] < thr and hi['d'][c] < thr for c in CORR):
        return 'KILL', [], 'upper(f_c) < 0.3 and upper(d_c) < 0.3 for S, L and J'
    return 'HOLD', [], 'no correction passes WIN and not all fail (KILL)'


def analyze(tasks, B=10000, seed=55, thr=0.3, min_gap=20, log=None):
    """tasks: list of dicts name, R {F,K,S} (n, L), C {F,K,S} (n, L), perm (n, L), gold (n,). Returns the verdict dict."""
    for t in tasks:
        t['cls'] = np.argsort(t['perm'], 1)                  # cls[i, l] = class of label l
    ws0 = [np.ones(len(t['gold'])) for t in tasks]
    pt, _ = pooled(tasks, ws0)
    rng = np.random.default_rng(seed)
    F = {c: np.empty(B) for c in CORR}; Dd = {c: np.empty(B) for c in CORR}; G = np.empty(B)
    t0 = time.time()
    for b in range(B):
        ws = [np.bincount(rng.integers(0, len(t['gold']), len(t['gold'])), minlength=len(t['gold'])).astype(float) for t in tasks]
        p, _ = pooled(tasks, ws)
        G[b] = p['gap_raw']
        for c in CORR:
            F[c][b] = p['f'][c]; Dd[c][b] = p['d'][c]
        if log and (b + 1) % 1000 == 0:
            log(f'[verdict] draw {b + 1}/{B} {time.time() - t0:.0f} s')
    lo = {'f': {c: float(np.percentile(F[c], Q_LO)) for c in CORR}, 'd': {c: float(np.percentile(Dd[c], Q_LO)) for c in CORR}}
    hi = {'f': {c: float(np.percentile(F[c], Q_HI)) for c in CORR}, 'd': {c: float(np.percentile(Dd[c], Q_HI)) for c in CORR}}
    v, passed, why = decide(pt['gap_raw'], lo, hi, thr, min_gap)
    return dict(verdict=v, passed=passed, reason=why, point=pt, lower=lo, upper=hi, B=B, seed=seed,
                quantiles=[Q_LO, Q_HI], boot_gap_raw=[float(np.percentile(G, Q_LO)), float(np.percentile(G, Q_HI))],
                boot_frac_gap_nonpos=float((G <= 0).mean()),
                verdict_win_flag=int(v == 'WIN'), verdict_kill_flag=int(v == 'KILL'))


# ---------------------------------------------------------------- reported (not verdict rows) calibrations
def reported(tasks):
    """full-offset (own content-free offset, S and L coords, all three arms incl. FP16), per-item contextual calibration
    (R - C), batch calibration (held-out task mean of the arm's centred REAL scores, S and L coords); accuracies per arm
    and task, pooled K-minus-S gap and f relative to the raw gap. Full sample, no bootstrap."""
    out = {}
    w = None
    for t in tasks:
        w = np.ones(len(t['gold'])); g = t['gold']; t.setdefault('cls', np.argsort(t['perm'], 1))
        for arm in ('F', 'K', 'S'):
            R, C = t['R'][arm], t['C'][arm]
            Cc, Rc = centre(C), centre(R)
            sc = {'raw': R,
                  'full_S': R - to_label(loo_mean(to_class(Cc, t['perm']), w), t['cls']),
                  'full_L': R - loo_mean(Cc, w),
                  'per_item': R - C,
                  'batch_S': R - to_label(loo_mean(to_class(Rc, t['perm']), w), t['cls']),
                  'batch_L': R - loo_mean(Rc, w)}
            for k, X in sc.items():
                p = argmax_first(X)
                out.setdefault(k, {}).setdefault(arm, {})[t['name']] = dict(correct=(p == g).astype(int).tolist(), pred=p.tolist())
    summ = {}
    for k, v in out.items():
        accs = {arm: {tn: float(np.mean(x['correct'])) for tn, x in v[arm].items()} for arm in v}
        gap = sum(sum(v['K'][tn]['correct']) - sum(v['S'][tn]['correct']) for tn in v['K'])
        summ[k] = dict(acc=accs, gap=gap)
    gr = summ['raw']['gap']
    for k in summ:
        summ[k]['f_vs_raw'] = (1 - summ[k]['gap'] / gr) if gr > 0 else None
    return out, summ


def cf_kl(tasks):
    """mean KL(softmax(content-free scores) || uniform) per arm and task (reported KL ordering)."""
    res = {}
    for t in tasks:
        for arm in ('F', 'K', 'S'):
            C = t['C'][arm]; lp = C - np.logaddexp.reduce(C, 1, keepdims=True); p = np.exp(lp)
            kl = (p * (lp + np.log(C.shape[1]))).sum(1)
            res.setdefault(arm, {})[t['name']] = float(kl.mean())
    return res


def load(raw):
    ARM = {'F': 'fp16', 'K': 'knapsack', 'S': 's0le'}
    recs = {a: {} for a in ARM}
    for a, fn in ARM.items():
        for l in open(os.path.join(raw, f'{fn}.jsonl')):
            if l.strip():
                r = json.loads(l); recs[a][r['h']] = r
    hs = [h for h in recs['F'] if h in recs['K'] and h in recs['S']]
    tasks = []
    for tn in ('icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150'):
        H = [h for h in hs if recs['F'][h]['task'] == tn]
        if not H:
            continue
        H.sort(key=lambda h: recs['F'][h]['i'])
        n = recs['F'][H[0]]['n_labels']; labs = [str(k) for k in range(n)]
        t = dict(name=tn, h=H, i=[recs['F'][h]['i'] for h in H], gold=np.array([int(recs['F'][h]['gold']) for h in H]),
                 perm=np.array([recs['F'][h]['perm'] for h in H]), gold_class=np.array([recs['F'][h]['gold_class'] for h in H]),
                 qin=np.array([recs['F'][h]['question_in_demos'] for h in H]), R={}, C={}, recs={a: [recs[a][h] for h in H] for a in ARM})
        for a in ARM:
            t['R'][a] = np.array([[recs[a][h]['lp'][x] for x in labs] for h in H])
            t['C'][a] = np.array([[recs[a][h]['lp_cf'][x] for x in labs] for h in H])
            for h in H:
                assert recs[a][h]['gold'] == recs['F'][h]['gold'] and recs[a][h]['perm'] == recs['F'][h]['perm']
        tasks.append(t)
    return tasks, {a: len(recs[a]) for a in ARM}, len(hs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--seed', type=int, default=55)
    a = ap.parse_args()
    tasks, n_per_arm, n_joint = load(a.raw)
    print(f'[verdict] items per arm {n_per_arm}, joined {n_joint}, tasks {[(t["name"], len(t["gold"])) for t in tasks]}', flush=True)
    res = analyze(tasks, B=a.B, seed=a.seed, log=lambda s: print(s, flush=True))
    rep_items, rep = reported(tasks)
    res['reported'] = rep
    res['cf_kl_to_uniform'] = cf_kl(tasks)
    kl = {arm: float(np.mean([v for v in res['cf_kl_to_uniform'][arm].values()])) for arm in 'FKS'}
    res['cf_kl_ordering_knapsack_closest'] = bool(kl['K'] < kl['F'] and kl['K'] < kl['S'])
    pi = rep.get('per_item', {}).get('f_vs_raw')
    res['demonstration_dependent'] = bool(res['verdict'] != 'WIN' and pi is not None and pi >= 0.3)
    res['n_items'] = {t['name']: len(t['gold']) for t in tasks}; res['n_items_total'] = n_joint
    # full-sample per-item detail (for the breakdown / per_unit / outputs)
    _, per_task = pooled(tasks, [np.ones(len(t['gold'])) for t in tasks], detail=True)
    res['per_task'] = {}
    with open(os.path.join(a.out, 'item_table.jsonl'), 'w') as fo:
        for t, st in zip(tasks, per_task):
            rK, rS = st['raw']['K'], st['raw']['S']
            res['per_task'][t['name']] = dict(n=len(t['gold']), K_only=int(((rK == 1) & (rS == 0)).sum()), S_only=int(((rK == 0) & (rS == 1)).sum()),
                                              acc_raw={arm: float(np.mean((argmax_first(t['R'][arm]) == t['gold']))) for arm in 'FKS'},
                                              acc_cor={c: {arm: float(np.mean(st['cor'][c][arm])) for arm in 'KS'} for c in CORR})
            for j in range(len(t['gold'])):
                row = dict(task=t['name'], i=t['i'][j], h=t['h'][j], gold=int(t['gold'][j]), gold_class=int(t['gold_class'][j]),
                           q_in_demos=bool(t['qin'][j]), disc=int(rK[j] - rS[j]),
                           F=dict(pred=int(argmax_first(t['R']['F'][j:j + 1])[0]), correct=int(argmax_first(t['R']['F'][j:j + 1])[0] == t['gold'][j]),
                                  prod=t['recs']['F'][j]['correct_production']))
                for arm in 'KS':
                    row[arm] = dict(raw=int(st['raw'][arm][j]), pred_raw=int(st['pred'][(arm, 'raw')][j]), prod=t['recs'][arm][j]['correct_production'],
                                    parsed=t['recs'][arm][j]['parsed'])
                    for c in CORR:
                        cr = st['credit'][(arm, c)]
                        row[arm][c] = dict(cor=int(st['cor'][c][arm][j]), pred=int(st['pred'][(arm, c)][j]), cred=int(st['cred'][c][arm][j]),
                                           changed=bool(cr['changed'][j]), ok_i=bool(cr['ok_i'][j]), ok_ii=bool(cr['ok_ii'][j]),
                                           rival=int(cr['rival'][j]), m_F=round(float(cr['m_F'][j]), 5), m_raw=round(float(cr['m_raw'][j]), 5),
                                           m_cor=round(float(cr['m_cor'][j]), 5))
                for k in ('full_S', 'full_L', 'per_item', 'batch_S', 'batch_L'):
                    row[k] = {arm: rep_items[k][arm][t['name']]['correct'][j] for arm in 'FKS'}
                fo.write(json.dumps(row) + '\n')
    json.dump(res, open(os.path.join(a.out, 'registered_verdict.json'), 'w'), indent=1, default=float)
    print(f'[verdict] {res["verdict"]} ({res["reason"]}); gap_raw {res["point"]["gap_raw"]}; '
          f'f {res["point"]["f"]} lower {res["lower"]["f"]} upper {res["upper"]["f"]}; d {res["point"]["d"]} lower {res["lower"]["d"]} upper {res["upper"]["d"]}', flush=True)


if __name__ == '__main__':
    main()
