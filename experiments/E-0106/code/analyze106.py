"""E-0106 analysis (host python3 + numpy): per task x length bin x arm score, the prereg steps (paired score difference on common items, MB freed,
difference per MB freed) with a bootstrap over source documents (cluster = E-0099 `doc`), failure types and output-length shift vs A0.
Bins: long output = A0's own generated length of the same item (<4K, 4-8K, 8-16K, 16-32K, cap); long input = the cell's input length
(RULER / HELMET: nominal 8K / 16K / 32K / 64K; LongBench v2: the item's own prompt length, 16-32K / 32-64K).
  python3 analyze106.py [--smoke] [--boot 2000]  -> results[/smoke]/analysis.json, analysis.md"""
import argparse, collections, glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ['A0', 'K4', 'K3', 'K2', 'S5', 'K2S5']
STEPS = [('A0', 'K4'), ('K4', 'K3'), ('K3', 'K2'), ('K4', 'S5'), ('K2', 'K2S5'), ('S5', 'K2S5')]
LO = ('lcb', 'zebra', 'countdown_8k', 'travel_8k')
RETR = ('ru_', 'he_nq', 'he_triviaqa', 'he_hotpotqa', 'he_popqa')


def lo_bin(r):
    if r['hit_cap']: return 'cap'
    n = r['n_gen']
    return '<4K' if n < 4096 else '4-8K' if n < 8192 else '8-16K' if n < 16384 else '16-32K'


def li_bin(r):
    if r['task'] == 'lbv2': return '<16K' if r['n_in'] < 16384 else '16-32K' if r['n_in'] < 32768 else '32-64K'
    return f"{r['L'] // 1024}K"


def ftype(r):
    v = r.get('value')
    if v is None: return 'unscored'
    if v >= 1: return 'right'
    if r.get('loop'): return 'loop'
    if r['hit_cap']: return 'cap'
    sc = r.get('score') or {}
    if sc.get('parsed') is False or (r['task'] == 'lcb' and r.get('lcb_why') == 'noextract'): return 'format'
    if r['task'].startswith(RETR): return 'retrieval_miss'
    return 'wrong'


def load(rows_dir, lcb_tag):
    lcb = {}
    for f in glob.glob(f'{HERE}/results/lcb/out_{lcb_tag}_*.json'):
        arm = os.path.basename(f)[len(f'out_{lcb_tag}_'):-5]
        for x in json.load(open(f)): lcb[(arm, x['id'])] = x
    R = collections.defaultdict(dict)                          # (cell, arm) -> id -> row
    for f in glob.glob(f'{rows_dir}/*/*.jsonl'):
        arm = os.path.basename(f)[:-6]
        if arm.startswith('timing'): continue
        for l in open(f):
            r = json.loads(l)
            if r['task'] == 'lcb':
                s = lcb.get((arm, r['id'])); r['value'] = s['value'] if s else None
                if s and 'why' in s: r['lcb_why'] = s['why']
            else: r['value'] = (r.get('score') or {}).get('value')
            R[(r['cell'], arm)][r['id']] = r
    return R


def boot(diffs, docs, B, rng):
    """mean of paired diffs; 95% CI by resampling documents (clusters) with replacement."""
    d = np.asarray(diffs, float); u, inv = np.unique(np.asarray(docs), return_inverse=True)
    if len(d) == 0: return None, None, None
    s = np.bincount(inv, d, len(u)); c = np.bincount(inv, None, len(u))
    idx = rng.integers(0, len(u), (B, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--boot', type=int, default=2000); a = ap.parse_args()
    base = f'{HERE}/results/{"smoke/" if a.smoke else ""}'
    R = load(base + 'rows', 'smoke' if a.smoke else 'prod'); rng = np.random.default_rng(106)
    cells = sorted({c for c, _ in R})
    table, steps, fails = [], [], []
    for cell in cells:
        task = cell.split('@')[0]; lo = task in LO
        a0 = R.get((cell, 'A0'), {})
        binof = {}
        for arm in ARMS:
            for i, r in R.get((cell, arm), {}).items():
                ref = a0.get(i)
                binof[(arm, i)] = (lo_bin(ref) if ref else None) if lo else li_bin(r)
        bins = sorted({b for b in binof.values() if b is not None}) + ['all']
        for b in bins:
            ids_in = lambda arm: [i for i in R.get((cell, arm), {}) if b == 'all' or binof.get((arm, i)) == b]
            for arm in ARMS:
                rs = [R[(cell, arm)][i] for i in ids_in(arm) if R[(cell, arm)][i]['value'] is not None]
                if not rs: continue
                ft = collections.Counter(ftype(r) for r in rs)
                table.append(dict(cell=cell, task=task, bin=b, arm=arm, n=len(rs), score=float(np.mean([r['value'] for r in rs])), n_gen=float(np.mean([r['n_gen'] for r in rs])),
                                  cap=float(np.mean([r['hit_cap'] for r in rs])), loop=float(np.mean([r['loop'] for r in rs])), MB=float(np.mean([r['bytes'] for r in rs])) / 1e6,
                                  kv_MB=float(np.mean([r['kv_bytes'] for r in rs])) / 1e6, state_MB=rs[0]['state_bytes'] / 1e6, ftypes=dict(ft),
                                  len_shift_vs_A0=float(np.mean([r['n_gen'] - a0[r['id']]['n_gen'] for r in rs if r['id'] in a0])) if a0 else None))
            for p, q in STEPS:
                P_, Q_ = R.get((cell, p), {}), R.get((cell, q), {})
                ids = [i for i in ids_in(p) if i in Q_ and P_[i]['value'] is not None and Q_[i]['value'] is not None]
                if not ids: continue
                d = [Q_[i]['value'] - P_[i]['value'] for i in ids]; docs = [P_[i]['doc'] for i in ids]
                m, lo95, hi95 = boot(d, docs, a.boot, rng)
                mb = float(np.mean([P_[i]['bytes'] - Q_[i]['bytes'] for i in ids])) / 1e6
                steps.append(dict(cell=cell, task=task, bin=b, step=f'{p}->{q}', n=len(ids), docs=len(set(docs)), diff=m, lo=lo95, hi=hi95, MB_freed=mb,
                                  diff_per_MB=m / mb if mb else None, lo_per_MB=lo95 / mb if mb else None, hi_per_MB=hi95 / mb if mb else None))
    out = dict(table=table, steps=steps, note='MATH is joined from E-0100 g128 re-measure in the final analysis (not in these rows)')
    json.dump(out, open(base + 'analysis.json', 'w'), indent=1)
    L = ['# E-0106 analysis' + (' (SMOKE: 2 items per cell, reduced caps; not an estimate)' if a.smoke else ''), '',
         '## Score per cell x bin x arm (n, score, mean generated tokens, cap / loop rate, MB per sequence)', '',
         '| cell | bin | ' + ' | '.join(ARMS) + ' |', '|---|---|' + '---|' * len(ARMS)]
    T = {(t['cell'], t['bin'], t['arm']): t for t in table}
    for cell, b in sorted({(t['cell'], t['bin']) for t in table}):
        L.append(f'| {cell} | {b} | ' + ' | '.join((lambda t: f"{t['score']:.2f} (n{t['n']}, {t['n_gen']:.0f}t, {t['MB']:.0f}MB)" if t else '')(T.get((cell, b, arm))) for arm in ARMS) + ' |')
    L += ['', '## Steps (paired diff of the second arm minus the first; 95% CI over source documents; per MB freed)', '',
          '| cell | bin | step | n | docs | diff [CI] | MB freed | diff / MB |', '|---|---|---|---|---|---|---|---|']
    for s in steps:
        L.append(f"| {s['cell']} | {s['bin']} | {s['step']} | {s['n']} | {s['docs']} | {s['diff']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] | {s['MB_freed']:.1f} | "
                 + (f"{s['diff_per_MB']:+.5f}" if s['diff_per_MB'] is not None else '') + ' |')
    open(base + 'analysis.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[:60]))


if __name__ == '__main__': main()
