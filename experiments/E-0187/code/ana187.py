"""E-0187 stage-1 scorer (frozen with results/prereg.md). Per history h and arm: mean over window steps n in [t_b, t_b + W) of KL(EX || arm)
(st[i][4], st[i] <-> n = max(1, stat_from) + i; HX jobs, EX = same-job exact state from the deployed boundary) and, for funded jobs, of klx =
KL(EX_HX || arm) against the HX job's saved EX distribution. Gain(arm) = KL(EX_HX || R0) - KL(EX_HX || arm) per history (positive = better),
history bootstrap (2000, seed 0) within stratum T / S. PASS(arm) iff in BOTH strata gain >= 0.004 and CI lower > 0.
usage: ana187.py OUTDIR results.json"""
import sys, json, glob, os, numpy as np
D, OUT = sys.argv[1], sys.argv[2]; NB = 2000; THR = 0.004


def boot(v):
    v = np.asarray(v, float); rng = np.random.default_rng(0)
    if len(v) == 0: return dict(m=None, lo=None, hi=None, n=0)
    b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(v)))


def rows(tag):
    R = {}
    for f in sorted(glob.glob(f'{D}/{tag}_[0-9][0-9].jsonl')):
        for l in open(f):
            r = json.loads(l); m = r['meta']; R[(m['window'], m['hid'], m['arm'])] = r
    return R


def wmean(r, key='st'):
    m = r['meta']; t_b = r['t_b']; W = m['W']
    if key == 'st':
        s0 = max(1, r['stat_from']); w = [r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + W]
    else:
        w = [kl for n, kl in (r.get('klx') or []) if t_b <= n < t_b + W]
    assert len(w) == W, (m, key, len(w), W)
    return float(np.mean(w))


HX, FD = rows('hx'), rows('fd')
res = dict(level={}, gain={}, diag={}, pass_={})
hids = sorted({(w, h) for (w, h, a) in HX})
for S in ('T', 'S'):
    hs = [x for x in hids if x[0] == S]
    lv = {a: [wmean(HX[(S, h, a)]) for _, h in hs] for a in ('R0', 'Z1', 'D4', 'Q9', 'Q1')}
    fh = [h for _, h in hs if (S, h, 'D4F') in FD]
    if fh:
        lv['D4F_x'] = [wmean(FD[(S, h, 'D4F')], 'klx') for h in fh]; lv['R0F_x'] = [wmean(FD[(S, h, 'R0F')], 'klx') for h in fh]; lv['EXF_x'] = [wmean(FD[(S, h, 'EX')], 'klx') for h in fh]
        lv['D4F_in'] = [wmean(FD[(S, h, 'D4F')]) for h in fh]; lv['R0F_in'] = [wmean(FD[(S, h, 'R0F')]) for h in fh]
    res['level'][S] = {a: boot(v) for a, v in lv.items()}
    R0 = np.array(lv['R0']); R0f = np.array([wmean(HX[(S, h, 'R0')]) for h in fh])
    g = {a: R0 - np.array(lv[a]) for a in ('Z1', 'D4', 'Q9', 'Q1')}
    if fh: g['D4F'] = R0f - np.array(lv['D4F_x']); g['R0F'] = R0f - np.array(lv['R0F_x'])
    res['gain'][S] = {a: boot(v) for a, v in g.items()}
    res['diag'][S] = dict(Q9_minus_Q1=boot(np.array(lv['Q1']) - np.array(lv['Q9'])), D4_minus_Z1=boot(np.array(lv['Z1']) - np.array(lv['D4'])))
    if fh:
        res['diag'][S]['D4F_vs_R0F_within'] = boot(np.array(lv['R0F_in']) - np.array(lv['D4F_in']))
        res['diag'][S]['D4F_minus_D4'] = boot(np.array([lv['D4'][[h for _, h in hs].index(x)] for x in fh]) - np.array(lv['D4F_x']))
for a in ('D4F', 'Q9', 'D4', 'Q1'):
    ok = all(a in res['gain'][S] and res['gain'][S][a]['n'] > 0 and res['gain'][S][a]['m'] >= THR and res['gain'][S][a]['lo'] > 0 for S in ('T', 'S'))
    res['pass_'][a] = ok
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res['gain'], indent=1)); print('PASS', res['pass_'])
