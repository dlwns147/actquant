"""scorer190.py PLAN...: restore probe. Per plan and arm: mean KL to EX per window relative to the restore at token t (tau = 1 is the read of token t - 1, st[t - 1]), paired difference to NONE and ratio to NONE
(ratio of the text means), 95 % bootstrap over texts (10,000, rng 0). ci_prompt resamples the prompts instead: some prompts give two of the texts (HX and EX traces), so texts are not all independent.
Reads out/r/r_PLAN_*.jsonl.kl.npz, writes results/restore_PLAN.json. If out/x/x_PLAN.jsonl exists, NONE is compared with its RSR rows. repo root, or anywhere"""
import sys, os, json, glob, numpy as np
A = next(p for p in ('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/', '/SSD/actquant_rloop/E-0190/out/') if os.path.isdir(p)); X = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
WIN = [('before', None, 0), ('1-16', 1, 16), ('17-64', 17, 64), ('65-256', 65, 256), ('257-1024', 257, 1024), ('1025-3071', 1025, 3071)]; NB = 10000


def load(p):
    F = sorted(glob.glob(A + f'r/r_{p}_*.jsonl.kl.npz')); assert F, ('no output', p); K = {}; ts = set(); E = {}; sync = 0
    for f in F:
        z = np.load(f); ts.add(int(z['t'])); sync += int(z['sync_bytes'])
        for a, x, k, e, fi in zip(z['arm'], z['text'], z['kl'], z['state_err'], z['first']): assert (str(x), str(a)) not in K, ('twice', x, a, F); K[str(x), str(a)] = k.astype(float); E[str(x), str(a)] = (e.mean(), fi[0])
    assert len(ts) == 1, ts; return K, ts.pop(), E, sync, [os.path.basename(f) for f in F]


def cut(k, t, a, b):
    """mean over the window; None if the run is too short for it (smoke): never a silently shorter window"""
    if a is None: return k[:t - 1].mean()
    i, j = t - 2 + a, t - 1 + b; return k[i:j].mean() if j <= len(k) else None


def boot(d, n, g):
    """d arm, n NONE (texts); g cluster id per text -> CI of the mean difference and of the ratio of means"""
    u = [np.flatnonzero(g == c) for c in dict.fromkeys(g)]; W = np.zeros((len(u), len(d)))
    for i, q in enumerate(u): W[i, q] = 1
    ix = np.random.default_rng(0).integers(0, len(u), (NB, len(u))); C = np.zeros((NB, len(u))); np.add.at(C, (np.arange(NB)[:, None], ix), 1); w = C @ W; s = w.sum(1); md, mn = w @ d / s, w @ n / s
    q = lambda v: [round(float(x), 6) for x in np.percentile(v, (2.5, 97.5))]; return q(md - mn), (q(md / mn) if (mn > 0).all() else None)


def score(p):
    K, t, E, sync, F = load(p); T = sorted({k[0] for k in K}); arms = [a for a in ('NONE', 'ST', 'KV', 'BOTH', 'COPY') if (T[0], a) in K]; assert all((x, a) in K for x in T for a in arms + ['EX'])
    pr = np.array([x.rsplit('_', 1)[0] for x in T]); tx = np.array(T); o = dict(plan=p, t=t, texts=len(T), prompts=len(set(pr)), files=F, sync_bytes=sync, windows={}); print(f'{p}: t {t}, {len(T)} texts, {len(set(pr))} prompts, sync bytes {sync}')
    for w, a, b in WIN:
        v = {m: [cut(K[x, m], t, a, b) for x in T] for m in arms}
        if any(y is None for y in v['NONE']): print(f'  {w:>9}: run too short, skipped'); continue
        n = np.array(v['NONE']); o['windows'][w] = dict(NONE=dict(kl=round(float(n.mean()), 6))); print(f'  {w:>9}: NONE {n.mean():.5f}')
        for m in arms[1:]:
            d = np.array(v[m]); c, rc = boot(d, n, tx); cp, rp = boot(d, n, pr); q = dict(kl=round(float(d.mean()), 6), minus_NONE=round(float((d - n).mean()), 6), ci=c, ci_prompt=cp, ratio=round(float(d.mean() / n.mean()), 4) if n.mean() > 0 else None, ratio_ci=rc, ratio_ci_prompt=rp); o['windows'][w][m] = q
            print(f'             {m:>4} {q["kl"]:.5f}  - NONE {q["minus_NONE"]:+.5f} {c}  ratio {q["ratio"]} {rc}')
    o['first_token_kl'] = {m: round(float(np.mean([E[x, m][1] for x in T])), 7) for m in arms}; o['state_rel_err_at_restore'] = {m: float(np.mean([E[x, m][0] for x in T])) for m in arms if m in ('NONE', 'ST', 'BOTH')}
    print('  first token (unrounded)', o['first_token_kl'], 'state error at the restore', o['state_rel_err_at_restore']); f = A + f'x/x_{p}.jsonl'
    if os.path.exists(f) and p != 'smoke':
        R = {r['meta']['text']: np.array(r['st'], float)[:, 4] for r in map(json.loads, open(f)) if r['meta']['arm'] == 'RSR'}; L = min(len(K[T[0], 'NONE']), 6143); a, b = np.array([K[x, 'NONE'][:L] for x in T]), np.array([R[x][:L] for x in T])
        o['against_x'] = dict(tokens_equal=round(float((np.abs(a - b) < 5e-5).mean()), 4), none=[round(float(a[:, s].mean()), 5) for s in (slice(0, t - 1), slice(t - 1, None))], x=[round(float(b[:, s].mean()), 5) for s in (slice(0, t - 1), slice(t - 1, None))]); print('  NONE against x_' + p + ' (before, after t)', o['against_x'])
    os.makedirs(X, exist_ok=True); json.dump(o, open(os.path.join(X, f'restore_{p}.json'), 'w'), indent=1); return o


if __name__ == '__main__':
    for p in sys.argv[1:]: score(p)
