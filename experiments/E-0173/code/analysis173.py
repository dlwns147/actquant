"""E-0173 analysis (frozen in LOCK173.json before any verdict row).  Arms: nearest (HX1017, E-0169 p4 rows), quad, srq (A1 SR-q), b2 (B2), all on HX1017 widths.
Paired by item, item-clustered bootstrap over the two engine seeds (both seeds of an item stay together), B = 4,000, seed 173, percentile 95 % intervals; SE = bootstrap SD.  Tasks: MATH 930, ZebraLogic 546.
A generation at the 16,384 cap is wrong (rows carry correct = 0 then).  Contrasts: srq-nearest, b2-nearest, quad-nearest, srq-quad, b2-quad, srq-b2.
Winner rule (fixed text): a remedy (srq, b2) advances over the incumbent (nearest) only when its MATH gain >= +2.5 pp AND > 2 paired SE (lower 95 % bound > 0) and no resolved ZebraLogic loss (95 % upper bound of the Zebra difference < 0
  is a resolved loss; the fixed text applies the same +2.5 pp to ZebraLogic as an unresolved-loss guard only); two that qualify and lie within 2 paired SE of each other (srq-b2): the cheaper (b2: no state counter use at decode, fewer ops) ;
  none: the incumbent stays.  Decision-table flags are computed mechanically (see decide()).  usage: analysis173.py rows.jsonl out.json | --selftest"""
import sys, json
import numpy as np
ARMS = ['nearest', 'quad', 'srq', 'b2']; CON = [('srq', 'nearest'), ('b2', 'nearest'), ('quad', 'nearest'), ('srq', 'quad'), ('b2', 'quad'), ('srq', 'b2')]; NB = 4000; USEFUL = 2.5
def load(rows, task):
    d = {}
    for r in rows:
        if r['task'] == task: d.setdefault(r['plan'], {}).setdefault(r['item'], []).append((r['correct'], r.get('capped', 0)))
    miss = [a for a in ARMS if a not in d]
    if miss: raise SystemExit(f'{task}: arms without rows: {miss}')
    items = sorted(set.intersection(*[set(d[p]) for p in ARMS]))
    M = np.array([[np.mean([c for c, _ in d[p][i]]) for i in items] for p in ARMS]); C = np.array([[np.mean([k for _, k in d[p][i]]) for i in items] for p in ARMS])
    return items, M, C, {p: sorted({len(d[p][i]) for i in items}) for p in ARMS}
def block(M, C, rng):
    n = M.shape[1]; idx = rng.integers(0, n, (NB, n)); Bm = np.stack([M[:, i].mean(1) for i in idx]); Bc = np.stack([C[:, i].mean(1) for i in idx]); mean = M.mean(1); cm = C.mean(1); res = {}
    for a, b in CON:
        ia, ib = ARMS.index(a), ARMS.index(b); bd = 100 * (Bm[:, ia] - Bm[:, ib]); d = 100 * float(mean[ia] - mean[ib]); bc = 100 * (Bc[:, ia] - Bc[:, ib]); cd = 100 * float(cm[ia] - cm[ib])
        res[f'{a}-{b}'] = dict(diff_pp=d, se_pp=float(bd.std(ddof=1)), ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], capped_diff_pp=cd, capped_ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))])
    return dict(n_items=n, acc={p: 100 * float(mean[i]) for i, p in enumerate(ARMS)}, capped_share={p: 100 * float(cm[i]) for i, p in enumerate(ARMS)}, contrasts=res)
def analyse(rows, seed=173):
    rng = np.random.default_rng(seed); out = {}
    for task in ('math', 'zebra'):
        items, M, C, ns = load(rows, task); out[task] = block(M, C, rng); out[task]['seeds_per_item'] = ns
    out['decision'] = decide(out); return out
def decide(o):
    f = {}
    for a in ('srq', 'b2'):
        m = o['math']['contrasts'][f'{a}-nearest']; z = o['zebra']['contrasts'][f'{a}-nearest']
        f[a] = dict(math_diff_pp=m['diff_pp'], math_se=m['se_pp'], math_ci95=m['ci95'], zebra_diff_pp=z['diff_pp'], zebra_se=z['se_pp'], zebra_ci95=z['ci95'], zebra_resolved_loss=z['ci95'][1] < 0,
                    advances=bool(m['diff_pp'] >= USEFUL and m['diff_pp'] > 2 * m['se_pp'] and m['ci95'][0] > 0 and not z['ci95'][1] < 0))
    sb = o['math']['contrasts']['srq-b2']; zb = o['zebra']['contrasts']['srq-b2']
    adv = [a for a in ('srq', 'b2') if f[a]['advances']]
    if len(adv) == 2: win = 'b2' if abs(sb['diff_pp']) <= 2 * sb['se_pp'] else ('srq' if sb['diff_pp'] > 0 else 'b2')
    else: win = adv[0] if adv else 'nearest (incumbent stays)'
    f['winner'] = win
    zq = lambda a: o['zebra']['contrasts'][a]
    f['table'] = dict(
        srq_candidate=f['srq']['advances'],
        b2_over_quad_zebra_lower_gt0=zq('b2-quad')['ci95'][0] > 0, srq_not_over_b2_zebra=not (zq('srq-b2')['ci95'][0] > 0),
        srq_over_both_zebra=zq('srq-b2')['ci95'][0] > 0 and zq('srq-quad')['ci95'][0] > 0,
        quad_at_or_above_both=bool(o['math']['contrasts']['srq-quad']['diff_pp'] <= 0 and o['math']['contrasts']['b2-quad']['diff_pp'] <= 0 and zq('srq-quad')['diff_pp'] <= 0 and zq('b2-quad')['diff_pp'] <= 0),
        nothing_separates=bool(all(abs(o['math']['contrasts'][k]['diff_pp']) <= 2 * o['math']['contrasts'][k]['se_pp'] and abs(zq(k)['diff_pp']) <= 2 * zq(k)['se_pp'] for k in [f'{a}-{b}' for a, b in CON])))
    return f
def selftest():
    rng = np.random.default_rng(0)
    def gen(tr):
        rows = []
        for t in ('math', 'zebra'):
            for i in range(600):
                z = rng.normal(0, .15)
                for p in ARMS:
                    for s in (1, 2): rows.append(dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(rng.random() < min(max(tr[t][p] + z, 0), 1)), capped=0))
        return analyse(rows)
    r = gen(dict(math=dict(nearest=.5, quad=.5, srq=.58, b2=.5), zebra=dict(nearest=.6, quad=.6, srq=.6, b2=.6))); print('srq +8:', r['decision']['winner'], round(r['math']['contrasts']['srq-nearest']['diff_pp'], 2)); assert r['decision']['winner'] == 'srq'
    r = gen(dict(math=dict(nearest=.5, quad=.5, srq=.5, b2=.5), zebra=dict(nearest=.6, quad=.6, srq=.6, b2=.6))); print('null:', r['decision']['winner'], r['decision']['table']['nothing_separates']); assert r['decision']['winner'].startswith('nearest')
    r = gen(dict(math=dict(nearest=.5, quad=.5, srq=.58, b2=.58), zebra=dict(nearest=.6, quad=.6, srq=.6, b2=.5))); print('zebra loss b2:', r['decision']['winner']); assert r['decision']['winner'] == 'srq'
    rows2 = [dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(p == 'srq' or i % 2 == 0), capped=0) for t in ('math', 'zebra') for p in ARMS for i in range(40) for s in (1, 2)]
    c2 = analyse(rows2)['math']['contrasts']['srq-nearest']; print('known answer srq-nearest', c2['diff_pp'], '(expected 50.0)'); assert abs(c2['diff_pp'] - 50.0) < 1e-9
    print('SELFTEST OK')
if __name__ == '__main__':
    if sys.argv[1] == '--selftest': selftest(); sys.exit(0)
    json.dump(analyse([json.loads(l) for l in open(sys.argv[1])]), open(sys.argv[2], 'w'), indent=1)
