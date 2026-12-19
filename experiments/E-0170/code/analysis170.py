"""E-0170 analysis (written in p1 before any verdict row exists; its sha256 goes into LOCK170.json).
Arms: DB7 (E-0169's own scoring rows, unchanged codec), quad, iid (this experiment).  Paired by item, item-clustered bootstrap over the two engine seeds (both seeds of an item stay together), B = 4,000, seed 170, percentile 95 % intervals.
Contrasts per task (MATH 930, ZebraLogic 546, RULER-hard 600 [RULER: greedy, one seed; cells kept]): quad - DB7 (PRIMARY), iid - DB7, quad - iid (secondary).  Also: capped share (a generation that hits the 16,384 cap is wrong), per contrast.
Frozen margins (MATH, quad - DB7):  useful gain = difference >= +2.5 pp with its 95 % lower bound > 0 AND no resolved loss on ZebraLogic or RULER (resolved loss = the 95 % upper bound of quad - DB7 < 0 on that task);
  `no useful gain` = the 95 % upper bound of the MATH difference < +2.5 pp;  otherwise unresolved.  The flags are mechanical; the verdict call writes the narrative.
usage: analysis170.py rows.jsonl out.json [ruler.jsonl]      selftest: analysis170.py --selftest
rows: {"task": "math"|"zebra", "plan": arm, "item": id, "seed": int, "correct": 0/1, "capped": 0/1};  ruler rows: {"plan", "cell", "item", "correct", "capped"}"""
import sys, json
import numpy as np
ARMS = ['DB7', 'quad', 'iid']; CON = [('quad', 'DB7'), ('iid', 'DB7'), ('quad', 'iid')]; NB = 4000; USEFUL = 2.5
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
def analyse(rows, ruler=None, seed=170):
    rng = np.random.default_rng(seed); out = {}
    for task in ('math', 'zebra'):
        items, M, C, ns = load(rows, task); out[task] = block(M, C, rng); out[task]['seeds_per_item'] = ns
    if ruler:
        d = {}
        for r in ruler: d.setdefault(r['plan'], {}).setdefault((r['cell'], r['item']), []).append((r['correct'], r.get('capped', 0)))
        keys = sorted(set.intersection(*[set(d[p]) for p in ARMS]))
        M = np.array([[np.mean([c for c, _ in d[p][k]]) for k in keys] for p in ARMS]); C = np.array([[np.mean([x for _, x in d[p][k]]) for k in keys] for p in ARMS])
        out['ruler'] = block(M, C, rng); out['ruler']['per_cell'] = {c: dict(n=sum(1 for k in keys if k[0] == c), acc={p: 100 * float(M[i][[j for j, k in enumerate(keys) if k[0] == c]].mean()) for i, p in enumerate(ARMS)}) for c in sorted({k[0] for k in keys})}
    out['decision'] = decide(out); return out
def decide(o):
    m = o['math']['contrasts']['quad-DB7']; z = o['zebra']['contrasts']['quad-DB7']; r = o.get('ruler', {}).get('contrasts', {}).get('quad-DB7')
    f = dict(math_diff_pp=m['diff_pp'], math_ci95=m['ci95'], math_gain_ge_2p5=m['diff_pp'] >= USEFUL, math_lower_gt0=m['ci95'][0] > 0,
             zebra_resolved_loss=z['ci95'][1] < 0, ruler_resolved_loss=(r['ci95'][1] < 0) if r else None, capped_diff_pp=m['capped_diff_pp'], capped_ci95=m['capped_ci95'])
    f['no_resolved_zebra_or_ruler_loss'] = (not f['zebra_resolved_loss']) and (r is not None and not f['ruler_resolved_loss'])
    f['useful_gain'] = bool(f['math_gain_ge_2p5'] and f['math_lower_gt0'] and f['no_resolved_zebra_or_ruler_loss'])
    f['no_useful_gain'] = bool(m['ci95'][1] < USEFUL)
    f['verdict_flag'] = 'useful gain' if f['useful_gain'] else ('no useful gain' if f['no_useful_gain'] else 'unresolved')
    return f
def selftest():
    rng = np.random.default_rng(0); rows = []; rul = []
    def gen(truth, name):
        rows.clear(); rul.clear()
        for t in ('math', 'zebra'):
            for i in range(600):
                z = rng.normal(0, .15)
                for p in ARMS:
                    for s in (1, 2):
                        ok = int(rng.random() < min(max(truth[t][p] + z, 0), 1)); rows.append(dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=ok, capped=int((not ok) and rng.random() < .3)))
        for p in ARMS:
            for i in range(600): rul.append(dict(plan=p, cell='c%d' % (i % 4), item=f'r{i}', correct=int(rng.random() < .9), capped=0))
        return analyse(rows, rul)
    r = gen(dict(math=dict(DB7=.50, quad=.56, iid=.50), zebra=dict(DB7=.6, quad=.6, iid=.6)), 'gain'); c = r['math']['contrasts']['quad-DB7']; print('selftest quad-DB7 (true +6):', round(c['diff_pp'], 2), [round(x, 2) for x in c['ci95']], r['decision']['verdict_flag'])
    assert 3.5 < c['diff_pp'] < 8.5 and r['decision']['verdict_flag'] == 'useful gain'; assert abs(r['math']['contrasts']['iid-DB7']['diff_pp']) < 3.5
    r = gen(dict(math=dict(DB7=.50, quad=.50, iid=.50), zebra=dict(DB7=.6, quad=.6, iid=.6)), 'null'); print('selftest null:', round(r['math']['contrasts']['quad-DB7']['diff_pp'], 2), r['decision']['verdict_flag']); c0 = r['math']['contrasts']['quad-DB7']['ci95']; assert c0[0] < 0 < c0[1] and r['decision']['verdict_flag'] != 'useful gain'   # true 0: interval holds 0 (flag unresolved or no useful gain by the noise)
    r = gen(dict(math=dict(DB7=.50, quad=.44, iid=.50), zebra=dict(DB7=.6, quad=.6, iid=.6)), 'neg'); print('selftest true -6:', round(r['math']['contrasts']['quad-DB7']['diff_pp'], 2), r['decision']['verdict_flag']); assert r['decision']['verdict_flag'] == 'no useful gain'
    r = gen(dict(math=dict(DB7=.50, quad=.545, iid=.50), zebra=dict(DB7=.6, quad=.6, iid=.6)), 'edge'); print('selftest +4.5 (n small -> may be unresolved):', round(r['math']['contrasts']['quad-DB7']['diff_pp'], 2), [round(x, 2) for x in r['math']['contrasts']['quad-DB7']['ci95']], r['decision']['verdict_flag'])
    r = gen(dict(math=dict(DB7=.50, quad=.58, iid=.50), zebra=dict(DB7=.6, quad=.5, iid=.6)), 'loss'); print('selftest gain with Zebra loss:', r['decision']['zebra_resolved_loss'], r['decision']['verdict_flag']); assert r['decision']['zebra_resolved_loss'] and r['decision']['verdict_flag'] != 'useful gain'
    rows2 = [dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(p == 'quad' or i % 2 == 0), capped=0) for t in ('math', 'zebra') for p in ARMS for i in range(40) for s in (1, 2)]
    c2 = analyse(rows2)['math']['contrasts']['quad-DB7']; print('known answer quad-DB7: diff', c2['diff_pp'], '(expected 50.0)'); assert abs(c2['diff_pp'] - 50.0) < 1e-9
    print('SELFTEST OK')
if __name__ == '__main__':
    if sys.argv[1] == '--selftest': selftest(); sys.exit(0)
    rows = [json.loads(l) for l in open(sys.argv[1])]; rl = [json.loads(l) for l in open(sys.argv[3])] if len(sys.argv) > 3 else None
    json.dump(analyse(rows, rl), open(sys.argv[2], 'w'), indent=1)
