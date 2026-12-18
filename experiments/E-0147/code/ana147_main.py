import sys, json; sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0147/code')
import numpy as np, ana147 as A
P = 512; rng = np.random.default_rng(147); res = {}
def boot(x, n=2000):
    m = rng.integers(0, len(x), (n, len(x))); b = x[m].mean(1); return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
for s in (0, 1):
    tvA, tvB, tvF = [], [], []; fl = []; spl = dict(yes=[], no=[]); stat = []
    for w in range(32):
        R, a, b, f = (A.ld(f'{t}_s{s}', w) for t in ('R', 'A', 'B', 'Bfix'))
        dA, dB, dF = A.tv(a, R), A.tv(b, R), A.tv(f, R); T = len(dA)
        fb = A.differs(a, b, P, T); ff = A.differs(a, f, P, T); assert not ff.any()
        tvA.append(dA.mean()); tvB.append(dB.mean()); tvF.append(dF.mean()); fl.append(fb.mean())
        spl['yes'].append((dB[fb].sum(), fb.sum(), dA[fb].sum())); spl['no'].append((dB[~fb].sum(), (~fb).sum(), dA[~fb].sum()))
        stat.append(dict(TV_A_vs_B=float(A.tv(a, b).mean()), preempt=int(a['preempted'] + b['preempted'] + f['preempted'] + R['preempted'])))
    tvA, tvB, tvF = map(np.array, (tvA, tvB, tvF)); y = np.array(spl['yes']); n = np.array(spl['no'])
    res[f's{s}'] = dict(meanTV_A=float(tvA.mean()), meanTV_B=float(tvB.mean()), meanTV_Bfix=float(tvF.mean()),
        diff_B_minus_A_normal=boot(tvB - tvA), diff_Bfix_minus_A_fixed=boot(tvF - tvA), diff_B_minus_Bfix=boot(tvB - tvF),
        frac_steps_payload_differs_in_B=float(np.mean(fl)), n_windows_B_better_normal=int((tvB < tvA).sum()), n_windows_Bfix_better=int((tvF < tvA).sum()),
        split_payload_differs=dict(steps=int(y[:, 1].sum()), TV_B=float(y[:, 0].sum() / y[:, 1].sum()), TV_A=float(y[:, 2].sum() / y[:, 1].sum())),
        split_payload_same=dict(steps=int(n[:, 1].sum()), TV_B=float(n[:, 0].sum() / max(n[:, 1].sum(), 1)), TV_A=float(n[:, 2].sum() / max(n[:, 1].sum(), 1))),
        preempt_total=sum(x['preempt'] for x in stat), TV_A_vs_B_mean=float(np.mean([x['TV_A_vs_B'] for x in stat])))
json.dump(res, open('/SSD/actquant_rloop/work/rloop/experiments/E-0147/results/p2_results.json', 'w'), indent=1); print(json.dumps(res, indent=1))
