"""E-0168 analysis (written in p3, locked with sha256 before any verdict row is opened).
Input: rows.jsonl, one line per (task, plan, item, seed): {"task": "math"|"zebra", "plan": "G7"|"DB7"|"A1"|"A1sham"|"B1", "item": id, "seed": int, "correct": 0/1, "capped": 0/1}
       (cap hit counts as wrong: correct must already be 0 for capped rows) and optionally ruler.jsonl rows {"plan","cell","item","correct"}.
Forecast file: forecast.json {"orders": {"eq8": {plan: score (lower = better)}, "a1": {...}, "b1": {...}}, "coverage": {...}}.
Per task: paired item averages over the two seeds; six contrasts A1-B1, A1-sham, A1-DB7, A1-G7, B1-DB7, B1-G7; item-cluster bootstrap (B=4000, seed 168), SE, percentile 95% CI and
simultaneous 95% interval (max-|t| over the six contrasts); capped-item contrast; pairwise ordering error of every forecast against the observed accuracy order on the 10 plan pairs
(prediction tie = 0.5 error; verdict ties = pairs whose observed sign is not resolved (sign agrees in < 97.5 % of bootstrap replicates) reported separately); out-of-menu (G7 pivot) pairs flagged.
usage: analysis168.py rows.jsonl forecast.json out.json [ruler.jsonl]    selftest: analysis168.py --selftest"""
import sys, json, itertools, numpy as np
PL = ['G7', 'DB7', 'A1', 'A1sham', 'B1']; CON = [('A1', 'B1'), ('A1', 'A1sham'), ('A1', 'DB7'), ('A1', 'G7'), ('B1', 'DB7'), ('B1', 'G7')]; NB = 4000
def load(rows, task):
    d = {}
    for r in rows:
        if r['task'] != task: continue
        d.setdefault(r['plan'], {}).setdefault(r['item'], []).append((r['correct'], r.get('capped', 0)))
    items = sorted(set.intersection(*[set(d[p]) for p in PL])); M = np.array([[np.mean([c for c, _ in d[p][i]]) for i in items] for p in PL]); C = np.array([[np.mean([k for _, k in d[p][i]]) for i in items] for p in PL])
    return items, M, C
def boot(M, rng):
    n = M.shape[1]; idx = rng.integers(0, n, (NB, n)); return np.stack([M[:, i].mean(1) for i in idx])   # [NB, plans]
def analyse(rows, forecast, ruler=None):
    out = {}; rng = np.random.default_rng(168)
    for task in ('math', 'zebra'):
        items, M, C = load(rows, task); n = len(items); B = boot(np.vstack([M, C]), rng); Bm, Bc = B[:, :5], B[:, 5:]; mean = M.mean(1); res = dict(n_items=n, acc={p: 100 * float(mean[i]) for i, p in enumerate(PL)}, capped_share={p: 100 * float(C[i].mean()) for i, p in enumerate(PL)})
        con = {}; T = []
        for a, b in CON:
            ia, ib = PL.index(a), PL.index(b); d = 100 * (mean[ia] - mean[ib]); bd = 100 * (Bm[:, ia] - Bm[:, ib]); se = float(bd.std(ddof=1)); T.append(np.abs((bd - d) / se)); con[f'{a}-{b}'] = dict(diff_pp=float(d), se_pp=se, ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))])
            cd = 100 * (C[ia].mean() - C[ib].mean()); bc = 100 * (Bc[:, ia] - Bc[:, ib]); con[f'{a}-{b}']['capped_diff_pp'] = float(cd); con[f'{a}-{b}']['capped_ci95'] = [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]
        crit = float(np.percentile(np.max(np.stack(T), 0), 95))
        for k, v in con.items(): v['simul_ci95'] = [v['diff_pp'] - crit * v['se_pp'], v['diff_pp'] + crit * v['se_pp']]
        res['contrasts'] = con; res['simultaneous_crit'] = crit
        pairs = list(itertools.combinations(range(5), 2)); sg = {}
        for i, j in pairs: s = np.sign(mean[i] - mean[j]); frac = float((np.sign(Bm[:, i] - Bm[:, j]) == s).mean()) if s != 0 else 0.0; sg[(i, j)] = (s, frac)
        res['pair_signs'] = {f'{PL[i]}>{PL[j]}': dict(observed_sign=float(s), boot_agree=f) for (i, j), (s, f) in sg.items()}; res['resolved_pairs'] = int(sum(1 for s, f in sg.values() if f >= 0.975))
        orr = {}
        for fk, sc in forecast['orders'].items():
            err = 0.0; tie = 0; er_res = 0.0; nres = 0; per = {}
            for (i, j), (s, f) in sg.items():
                pi, pj = sc[PL[i]], sc[PL[j]]; e = 0.5 if pi == pj else float((pi < pj) != (s > 0)) if s != 0 else 0.5   # lower score = predicted better
                tie += (pi == pj); err += e; per[f'{PL[i]}>{PL[j]}'] = e
                if f >= 0.975: er_res += e; nres += 1
            orr[fk] = dict(error_all=err / 10, prediction_ties=int(tie), error_resolved=(er_res / nres if nres else None), n_resolved=nres, per_pair=per)
        res['ordering'] = orr; out[task] = res
    if ruler:
        d = {}
        for r in ruler: d.setdefault(r['plan'], {}).setdefault((r['cell'], r['item']), []).append(r['correct'])
        keys = sorted(set.intersection(*[set(d[p]) for p in PL])); M = np.array([[np.mean(d[p][k]) for k in keys] for p in PL]); B = boot(M, rng); mean = M.mean(1)
        out['ruler'] = dict(n=len(keys), acc={p: 100 * float(mean[i]) for i, p in enumerate(PL)}, contrasts={f'{a}-{b}': dict(diff_pp=100 * float(mean[PL.index(a)] - mean[PL.index(b)]), ci95=[100 * float(np.percentile(B[:, PL.index(a)] - B[:, PL.index(b)], q)) for q in (2.5, 97.5)]) for a, b in CON})
    return out
if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        rng = np.random.default_rng(0); rows = []; base = dict(G7=.25, DB7=.45, A1=.5, A1sham=.45, B1=.52)
        for t in ('math', 'zebra'):
            for i in range(300):
                z = rng.normal(0, .15)
                for p in PL:
                    for s in (1, 2): rows.append(dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(rng.random() < min(max(base[p] + z, 0), 1)), capped=0))
        r = analyse(rows, dict(orders=dict(eq8=dict(G7=5, DB7=1, A1=1.1, A1sham=1.0, B1=1.2))))
        c = r['math']['contrasts']['A1-DB7']; print('selftest A1-DB7 (true +5pp):', round(c['diff_pp'], 2), [round(x, 2) for x in c['simul_ci95']]); assert 0 < c['diff_pp'] < 10; print('ordering error eq8', r['math']['ordering']['eq8']['error_all']); sys.exit(0)
    rows = [json.loads(l) for l in open(sys.argv[1])]; fc = json.load(open(sys.argv[2])); rl = [json.loads(l) for l in open(sys.argv[4])] if len(sys.argv) > 4 else None
    json.dump(analyse(rows, fc, rl), open(sys.argv[3], 'w'), indent=1)
