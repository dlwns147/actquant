"""stab2_185.py OUT.json: stable-subspace addendum (frozen 12-21): (a) static_r (pooled effective queries r = A q from the window records),
(b) SQuat-style prompt bases from the prefill record pass (own prompt q / r; pooled cross-task and LOO). Scored like stab185 (capture of Omega)."""
import sys, json, glob, numpy as np, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0185/code')
import stab185_lib as SL
torch.set_num_threads(8)
H = SL.H; R, K, REP = SL.R, SL.K, SL.REP; top, cap, ovl, writes_of = SL.top, SL.cap, SL.ovl, SL.writes_of
def rvec(q, k, a, b):   # r = a (q - b k (k . q)) per value head
    return a[..., None] * (q - b[..., None] * k * (k * q).sum(-1, keepdim=True))
def covn(x):            # trace-normalised covariance over time of x [T, 24, 32, K]
    C = torch.einsum('tjhk,tjhl->jhkl', x, x); return C / C.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1e-30)
pr, pq, wr = {}, {}, {}
for h in H:
    q = h['q'].repeat_interleave(REP, 2); k = h['k'].repeat_interleave(REP, 2)
    wr[h['rid']] = covn(rvec(q, k, h['a'], h['b']))
    f = glob.glob(f"/SSD/actquant_rloop/E-0185/out/x1prec_00.jsonl.rec_{h['rid']}P.npz")
    if f:
        z = np.load(f[0]); Q = torch.tensor(z['q']).float().repeat_interleave(REP, 2); Kk = torch.tensor(z['k']).float().repeat_interleave(REP, 2)
        pq[h['rid']] = covn(Q); pr[h['rid']] = covn(rvec(Q, Kk, torch.tensor(z['a']).float(), torch.tensor(z['b']).float()))
print('prompt records', len(pq), 'of', len(H), flush=True)
res = {}; rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1); return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))
for ev, cn in (('T', 'S'), ('S', 'T')):
    rids = [h['rid'] for h in H if h['win'] == ev]; cal = [h['rid'] for h in H if h['win'] == cn]
    keys = ['oracle', 'causal', 'static_r_cross', 'static_r_loo']
    if pq: keys += ['prompt_q_own', 'prompt_r_own', 'prompt_q_cross', 'prompt_r_cross', 'prompt_q_loo', 'prompt_r_loo']
    Br_x = top(sum(wr[r] for r in cal)); SR = sum(wr[r] for r in rids)
    if pq: Bpq_x = top(sum(pq[r] for r in cal if r in pq)); Bpr_x = top(sum(pr[r] for r in cal if r in pr)); SPQ = sum(pq[r] for r in rids if r in pq); SPR = sum(pr[r] for r in rids if r in pr)
    per = {k_: [] for k_ in keys}; ov = {k_: [] for k_ in keys if k_ != 'oracle'}
    for h in H:
        if h['win'] != ev: continue
        rid = h['rid']; bs0 = dict(static_r_cross=Br_x, static_r_loo=top(SR - wr[rid]))
        if pq: bs0.update(prompt_q_own=top(pq[rid]), prompt_r_own=top(pr[rid]), prompt_q_cross=Bpq_x, prompt_r_cross=Bpr_x, prompt_q_loo=top(SPQ - pq[rid]), prompt_r_loo=top(SPR - pr[rid]))
        acc = {k_: [] for k_ in keys}; ac2 = {k_: [] for k_ in ov}
        for w in writes_of(h):
            X = top(w['Om']); bs = dict(oracle=X, causal=top(w['Cp']), **bs0)
            for k_, B in bs.items():
                acc[k_].append(float(cap(B, w['Om']).mean()))
                if k_ != 'oracle': ac2[k_].append(float(ovl(B, X).mean()))
        for k_ in keys: per[k_].append(np.mean(acc[k_]))
        for k_ in ov: ov[k_].append(np.mean(ac2[k_]))
        print(ev, rid, {k_: round(per[k_][-1], 3) for k_ in keys}, flush=True)
    o = np.array(per['oracle'])
    res[ev] = dict(calibration_cross=cn, n_hist=len(per['oracle']), capture={k_: boot(v) for k_, v in per.items()},
                   capture_over_oracle={k_: boot(np.array(v) / o) for k_, v in per.items() if k_ != 'oracle'},
                   overlap_with_X={k_: boot(v) for k_, v in ov.items()},
                   minus_causal={k_: boot(np.array(v) - np.array(per['causal'])) for k_, v in per.items() if k_ not in ('oracle', 'causal')})
json.dump(res, open(sys.argv[1], 'w'), indent=1)
