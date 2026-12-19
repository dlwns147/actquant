"""E-0169 analysis (written in p3, before any verdict row exists; lock it with sha256 before the first verdict row is opened).
Arms (8): G7, DB7, SHAM (E-0168 A1sham = "prior promotion sham"), RS (E-0168 B1 = "prior replay-search plan"), A1, A1c (A1's empty-history control),
B1, B1c (B1's random-sign carry control). Rename in ARMS / ALIAS only.
Input rows.jsonl: one line per (task, plan, item, seed): {"task": "math"|"zebra", "plan": arm, "item": id, "seed": int, "correct": 0/1, "capped": 0/1}  (cap hit already counted wrong)
      ruler.jsonl (optional): {"plan", "cell", "item", "correct"}   forecast.json (optional): {"orders": {name: {arm: score, lower = predicted better}},
      "pred_acc": {"math": {arm: [mean_pp, half_width_pp]}, "zebra": {...}, "ruler": {...}}}   meta.json (optional): {"math": {item: {"bin": "2-4K"}}, "zebra": {item: {"grid": "5*6"}}}
Per task: item means over the two seeds (both seeds kept together in every resample), item-cluster bootstrap B=4000 (seed 169).
The 11 prespecified accuracy contrasts per task (read from the fixed text: each remedy against its own control, DB7 and every prior benchmark of the trial, plus the direct remedy contrast):
  A1-A1c, A1-DB7, A1-SHAM, A1-RS, A1-G7, B1-B1c, B1-DB7, B1-SHAM, B1-RS, B1-G7, A1-B1.
Simultaneous 95% interval: critical value CRIT = z(1 - 0.05/(2*11)) = 2.84 (Bonferroni, the fixed text's "conservative simultaneous critical value of about 2.84") applied to the bootstrap SE;
the bootstrap max-|t| critical value is reported next to it. Also reported: capped-share contrasts, accuracy on the items the other arm capped (other arm capped in >= 1 of 2 seeds),
accuracy and capped share by MATH A0-length bin and by Zebra grid class, ordering error of every frozen forecast on all 28 pairs and on resolved pairs (ties counted, denominators), RULER per cell,
decision flags of the fixed text (mechanical; the verdict call writes the narrative).
usage: analysis169.py rows.jsonl forecast.json out.json [ruler.jsonl] [meta.json]      selftest: analysis169.py --selftest"""
import sys, json, itertools, math
import numpy as np
ARMS = ['G7', 'DB7', 'SHAM', 'RS', 'A1', 'A1c', 'B1', 'B1c']
CON = [('A1', 'A1c'), ('A1', 'DB7'), ('A1', 'SHAM'), ('A1', 'RS'), ('A1', 'G7'), ('B1', 'B1c'), ('B1', 'DB7'), ('B1', 'SHAM'), ('B1', 'RS'), ('B1', 'G7'), ('A1', 'B1')]
assert len(CON) == 11
NB = 4000; CRIT = 2.84; USEFUL = 4.0   # pp
def load(rows, task, arms=ARMS):
    d = {}
    for r in rows:
        if r['task'] != task: continue
        d.setdefault(r['plan'], {}).setdefault(r['item'], []).append((r['correct'], r.get('capped', 0)))
    miss = [a for a in arms if a not in d]
    if miss: raise SystemExit(f'{task}: arms without rows: {miss}')
    items = sorted(set.intersection(*[set(d[p]) for p in arms]))
    M = np.array([[np.mean([c for c, _ in d[p][i]]) for i in items] for p in arms]); C = np.array([[np.mean([k for _, k in d[p][i]]) for i in items] for p in arms])
    nseed = {p: sorted({len(d[p][i]) for i in items}) for p in arms}
    return items, M, C, nseed
def boot_idx(n, rng): return rng.integers(0, n, (NB, n))
def bmeans(M, idx): return np.stack([M[:, i].mean(1) for i in idx])   # [NB, arms]
def ordering(mean, Bm, forecast, arms, ci_agree=0.975):
    pairs = list(itertools.combinations(range(len(arms)), 2)); sg = {}
    for i, j in pairs:
        s = float(np.sign(mean[i] - mean[j])); fr = float((np.sign(Bm[:, i] - Bm[:, j]) == s).mean()) if s != 0 else 0.0; sg[(i, j)] = (s, fr)
    out = {}
    for fk, sc in (forecast or {}).get('orders', {}).items():
        err = er = 0.0; tie = tie_r = n = nr = 0; per = {}
        for (i, j), (s, fr) in sg.items():
            a, b = arms[i], arms[j]
            if a not in sc or b not in sc: continue
            pi, pj = sc[a], sc[b]
            e = 0.5 if (pi == pj or s == 0) else float((pi < pj) != (s > 0))   # lower score = predicted better; observed tie = 0.5
            n += 1; err += e; tie += (pi == pj); per[f'{a}>{b}'] = e
            if fr >= ci_agree: nr += 1; er += e; tie_r += (pi == pj)
        out[fk] = dict(n_pairs=n, error_all=err / n if n else None, prediction_ties_all=int(tie), n_resolved=nr, error_resolved=er / nr if nr else None, prediction_ties_resolved=int(tie_r), per_pair=per)
    return out, {f'{arms[i]}>{arms[j]}': dict(observed_sign=s, boot_agree=fr, resolved=fr >= ci_agree) for (i, j), (s, fr) in sg.items()}
def analyse(rows, forecast=None, ruler=None, meta=None, arms=ARMS, seed=169):
    rng = np.random.default_rng(seed); out = {}
    for task in ('math', 'zebra'):
        items, M, C, nseed = load(rows, task, arms); n = len(items); idx = boot_idx(n, rng); K = len(arms)
        Bm = bmeans(M, idx); Bc = bmeans(C, idx); mean = M.mean(1); cm = C.mean(1)
        res = dict(n_items=n, seeds_per_item=nseed, acc={p: 100 * float(mean[i]) for i, p in enumerate(arms)}, capped_share={p: 100 * float(cm[i]) for i, p in enumerate(arms)})
        res['acc_ci95'] = {p: [100 * float(np.percentile(Bm[:, i], q)) for q in (2.5, 97.5)] for i, p in enumerate(arms)}
        con = {}; T = []
        for a, b in CON:
            ia, ib = arms.index(a), arms.index(b); d = 100 * (mean[ia] - mean[ib]); bd = 100 * (Bm[:, ia] - Bm[:, ib]); se = float(bd.std(ddof=1)); T.append(np.abs((bd - d) / se) if se > 0 else np.zeros(NB))
            cd = 100 * (cm[ia] - cm[ib]); bc = 100 * (Bc[:, ia] - Bc[:, ib]); cse = float(bc.std(ddof=1))
            # accuracy of a on the items b capped (b capped in >=1 seed) and of b on the items a capped
            ob = C[ib] > 0; oa = C[ia] > 0
            con[f'{a}-{b}'] = dict(diff_pp=float(d), se_pp=se, ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], simul_ci95=[float(d - CRIT * se), float(d + CRIT * se)],
                                   capped_diff_pp=float(cd), capped_se_pp=cse, capped_simul_ci95=[float(cd - CRIT * cse), float(cd + CRIT * cse)],
                                   acc_a_on_items_b_capped=dict(n=int(ob.sum()), a=100 * float(M[ia][ob].mean()) if ob.any() else None, b=100 * float(M[ib][ob].mean()) if ob.any() else None),
                                   acc_b_on_items_a_capped=dict(n=int(oa.sum()), a=100 * float(M[ia][oa].mean()) if oa.any() else None, b=100 * float(M[ib][oa].mean()) if oa.any() else None))
        res['contrasts'] = con; res['simultaneous_crit_used'] = CRIT; res['bootstrap_maxt_crit'] = float(np.percentile(np.max(np.stack(T), 0), 95))
        res['ordering'], res['pair_signs'] = ordering(mean, Bm, forecast, arms)
        if forecast and 'pred_acc' in forecast and task in forecast['pred_acc']:
            res['pred_acc_check'] = {p: dict(pred=v, observed=res['acc'][p], inside=bool(abs(res['acc'][p] - v[0]) <= v[1])) for p, v in forecast['pred_acc'][task].items() if p in res['acc']}
        if meta and task in meta:
            key = 'bin' if task == 'math' else 'grid'; grp = {}
            for k, it in enumerate(items):
                g = (meta[task].get(it) or {}).get(key)
                if g is not None: grp.setdefault(g, []).append(k)
            res['by_' + key] = {g: dict(n=len(ix), acc={p: 100 * float(M[i][ix].mean()) for i, p in enumerate(arms)}, capped={p: 100 * float(C[i][ix].mean()) for i, p in enumerate(arms)}) for g, ix in sorted(grp.items())}
        out[task] = res
    if ruler:
        d = {}
        for r in ruler: d.setdefault(r['plan'], {}).setdefault((r['cell'], r['item']), []).append(r['correct'])
        keys = sorted(set.intersection(*[set(d[p]) for p in arms])); M = np.array([[np.mean(d[p][k]) for k in keys] for p in arms]); idx = boot_idx(len(keys), rng); Bm = bmeans(M, idx); mean = M.mean(1)
        cells = sorted({k[0] for k in keys}); rr = dict(n=len(keys), acc={p: 100 * float(mean[i]) for i, p in enumerate(arms)}, contrasts={}, per_cell={})
        for a, b in CON:
            ia, ib = arms.index(a), arms.index(b); bd = 100 * (Bm[:, ia] - Bm[:, ib]); d_ = 100 * float(mean[ia] - mean[ib]); se = float(bd.std(ddof=1))
            rr['contrasts'][f'{a}-{b}'] = dict(diff_pp=d_, se_pp=se, ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], simul_ci95=[d_ - CRIT * se, d_ + CRIT * se])
        for c in cells:
            ix = [k for k, kk in enumerate(keys) if kk[0] == c]; rr['per_cell'][c] = dict(n=len(ix), acc={p: 100 * float(M[i][ix].mean()) for i, p in enumerate(arms)})
        rr['ordering'], rr['pair_signs'] = ordering(mean, Bm, forecast, arms)
        out['ruler'] = rr
    out['decision'] = decide(out)
    return out
def decide(o):
    """Mechanical flags of the fixed text. No narrative. 'resolved loss' = the simultaneous interval of (remedy - comparator) lies entirely below 0."""
    dec = {}
    for rem, ctl in (('A1', 'A1c'), ('B1', 'B1c')):
        m = o['math']['contrasts']; z = o['zebra']['contrasts']; r = o.get('ruler', {}).get('contrasts')
        comps = [ctl, 'DB7', 'SHAM', 'RS', 'G7']; f = {}
        f['math_gain_vs_SHAM_pp'] = m[f'{rem}-SHAM']['diff_pp']; f['gain_ge_4pp_vs_SHAM'] = m[f'{rem}-SHAM']['diff_pp'] >= USEFUL
        f['gain_vs_SHAM_exceeds_4pp_and_2SE'] = m[f'{rem}-SHAM']['diff_pp'] > max(USEFUL, 2 * m[f'{rem}-SHAM']['se_pp'])
        f['math_simul_lower_gt0_all'] = {c: m[f'{rem}-{c}']['simul_ci95'][0] > 0 for c in comps}; f['math_simul_lower_gt0_every'] = all(f['math_simul_lower_gt0_all'].values())
        f['zebra_resolved_loss'] = {c: z[f'{rem}-{c}']['simul_ci95'][1] < 0 for c in comps}
        f['ruler_resolved_loss'] = {c: r[f'{rem}-{c}']['simul_ci95'][1] < 0 for c in comps} if r else None
        f['no_resolved_zebra_or_ruler_loss'] = (not any(f['zebra_resolved_loss'].values())) and (r is None or not any(f['ruler_resolved_loss'].values()))
        # ordering: the remedy's own forecast vs the other frozen forecasts on resolved pairs (lower error = better)
        od = o['math']['ordering']; own = {'A1': 'a1', 'B1': 'b1'}.get(rem)
        f['ordering_error_resolved_math'] = {k: v['error_resolved'] for k, v in od.items()}
        f['ordering_improved_vs_eq8'] = (od[own]['error_resolved'] is not None and 'eq8' in od and od['eq8']['error_resolved'] is not None and od[own]['error_resolved'] < od['eq8']['error_resolved']) if own in od else None
        # falsifiers
        up = m[f'{rem}-{ctl}']['simul_ci95'][1]; cd = m[f'{rem}-{ctl}']['capped_diff_pp']
        if rem == 'A1': f['falsified_A1'] = bool(up < 1.0 and f['ordering_improved_vs_eq8'] is not True)
        else: f['falsified_B1'] = bool(up < 2.0 or not (cd <= -3.0))
        f['control_wins'] = m[f'{rem}-{ctl}']['simul_ci95'][1] < 0
        f['prior_plan_wins'] = {c: m[f'{rem}-{c}']['simul_ci95'][1] < 0 for c in ('DB7', 'SHAM', 'RS', 'G7')}
        f['math_ci_spans_useful_gain_vs_SHAM'] = m[f'{rem}-SHAM']['simul_ci95'][0] < USEFUL < m[f'{rem}-SHAM']['simul_ci95'][1]
        f['advance'] = bool(f['gain_ge_4pp_vs_SHAM'] and f['gain_vs_SHAM_exceeds_4pp_and_2SE'] and f['math_simul_lower_gt0_every'] and f['no_resolved_zebra_or_ruler_loss'] and f['ordering_improved_vs_eq8'] is True)
        dec[rem] = f
    ab = o['math']['contrasts']['A1-B1']; dec['direct_A1_B1_math'] = dict(diff_pp=ab['diff_pp'], se_pp=ab['se_pp'], within_2SE=abs(ab['diff_pp']) <= 2 * ab['se_pp'], both_advance=dec['A1']['advance'] and dec['B1']['advance'])
    return dec
def selftest():
    rng = np.random.default_rng(0); rows = []; rul = []
    truth = dict(G7=.25, DB7=.45, SHAM=.46, RS=.47, A1=.52, A1c=.46, B1=.45, B1c=.45)   # A1 +6 over SHAM; B1 = DB7
    meta = dict(math={}, zebra={}); N = 600
    for t in ('math', 'zebra'):
        for i in range(N):
            z = rng.normal(0, .15); it = f'{t}{i}'; meta[t][it] = dict(bin=['2-4K', '4-8K', '8-12K', '12-16K'][i % 4], grid=['3*5', '5*6'][i % 2])
            for p in ARMS:
                for s in (1, 2):
                    pc = min(max(truth[p] + z, 0), 1); ok = int(rng.random() < pc); cap = int((not ok) and rng.random() < .3)
                    rows.append(dict(task=t, plan=p, item=it, seed=s, correct=ok, capped=cap))
    for p in ARMS:
        for c in ('ru_vt@8k', 'ru_cwe@8k'):
            for i in range(50): rul.append(dict(plan=p, cell=c, item=f'{c}|{i}', correct=int(rng.random() < .9)))
    fc = dict(orders=dict(truth=truth_order(truth), reverse={p: -v for p, v in truth_order(truth).items()}, tied={p: 1.0 for p in ARMS}), pred_acc=dict(math={'A1': [52.0, 3.0]}))
    r = analyse(rows, fc, rul, meta)
    c = r['math']['contrasts']['A1-SHAM']; print('selftest MATH A1-SHAM (true +6 pp):', round(c['diff_pp'], 2), '+/-', round(c['se_pp'], 2), [round(x, 2) for x in c['simul_ci95']])
    assert 3 < c['diff_pp'] < 9 and 0.5 < c['se_pp'] < 2.5
    c0 = r['math']['contrasts']['B1-DB7']; print('selftest MATH B1-DB7 (true 0):', round(c0['diff_pp'], 2), [round(x, 2) for x in c0['simul_ci95']]); assert c0['simul_ci95'][0] < 0 < c0['simul_ci95'][1]
    o = r['math']['ordering']; print('ordering error resolved: truth', o['truth']['error_resolved'], 'reverse', o['reverse']['error_resolved'], 'tied', o['tied']['error_all'], 'n_pairs', o['truth']['n_pairs'], 'n_resolved', o['truth']['n_resolved'])
    assert o['truth']['n_pairs'] == 28 and o['truth']['error_resolved'] == 0.0 and o['reverse']['error_resolved'] == 1.0 and abs(o['tied']['error_all'] - 0.5) < 1e-9 and o['tied']['prediction_ties_all'] == 28
    print('bootstrap max-t crit', round(r['math']['bootstrap_maxt_crit'], 2), 'vs used', CRIT, '| capped share A1', round(r['math']['capped_share']['A1'], 1), '| by bin keys', list(r['math']['by_bin']), '| ruler cells', list(r['ruler']['per_cell']))
    d = r['decision']; print('decision A1 advance', d['A1']['advance'], '(true gain +6 vs SHAM, but ordering forecast "a1" absent -> None => False expected)', '| B1 advance', d['B1']['advance'], '| falsified_B1', d['B1']['falsified_B1'])
    assert d['B1']['advance'] is False
    # known-answer exact check of the bootstrap SE on a tiny deterministic panel: two arms differ by a constant -> SE 0, diff exact
    rows2 = [dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(p in ('A1',) or i % 2 == 0), capped=0) for t in ('math', 'zebra') for p in ARMS for i in range(40) for s in (1, 2)]
    r2 = analyse(rows2, None, None, None); c2 = r2['math']['contrasts']['A1-A1c']; print('known answer A1-A1c: diff', c2['diff_pp'], 'expected 50.0 (A1 always right 100, A1c = 50)'); assert abs(c2['diff_pp'] - 50.0) < 1e-9
    print('SELFTEST OK')
def truth_order(t): return {p: -v for p, v in t.items()}   # higher accuracy -> lower score
if __name__ == '__main__':
    if sys.argv[1] == '--selftest': selftest(); sys.exit(0)
    rows = [json.loads(l) for l in open(sys.argv[1])]; fc = json.load(open(sys.argv[2])) if sys.argv[2] != '-' else None
    rl = [json.loads(l) for l in open(sys.argv[4])] if len(sys.argv) > 4 and sys.argv[4] != '-' else None; meta = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else None
    json.dump(analyse(rows, fc, rl, meta), open(sys.argv[3], 'w'), indent=1)
