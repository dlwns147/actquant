"""E-0117 Stage A summary. Per prefix and base (pass 2, one batch): dL(row) = sum_512 NLL(row) - sum_512 NLL(base row) (nats over the 512 scored
tokens). sep(h,S) = dL(h) + dL(S); joint(h,S) = dL(h,S); cross = joint - sep (= L(both) - L(state) - L(key) + L(base)).
Top-1: argmin over the 25 candidates (ties -> lower index). Disagreement = top-1 sep != top-1 joint; one-sided 95% Clopper-Pearson upper bound.
Top-2 test: gap = sep(2nd) - sep(1st); the pair flips under joint iff cross(1st) - cross(2nd) > gap. Regret = joint(sep choice) - min joint.
Numerical floor: the same action measured twice in different batch shapes: bf16 = run117b pass 1 (batch 68) vs run117c pass (batch 74), singles;
fp32 = run117c floor pass (KV3, batch 40) vs the main pass (batch 74), all 37 rows (KV2 floor not measured in fp32).
Input = run117c files (pass2 = the position-fixed pass).
Stage B gate (prereg): disagreement upper bound >= 2% AND some cross term exceeds the separable top-2 gap.
usage: python sum117.py <dir of .pt> <out.json>"""
import glob, json, math, statistics as st, sys
import torch


def cp_upper(k, n, a=0.05):
    if k >= n: return 1.0
    lo, hi = k / n, 1.0
    for _ in range(100):
        m = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * m ** i * (1 - m) ** (n - i) for i in range(k + 1))
        lo, hi = (m, hi) if cdf > a else (lo, m)
    return hi


def q(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]


files = sorted(glob.glob(sys.argv[1] + '/*.pt'))
per = {3: [], 2: []}; checks = []; cost = []
for f in files:
    R = torch.load(f, weights_only=False)
    o2, o1, fl = R['pass2'], R.get('pass1'), R.get('floor_pass')
    checks.append(dict(p1=(fl or o2)['checks'], p2=o2['checks'])); cost.append(dict(prefill=R['prefill_s'], p1=fl['sec'] if fl else 0.0, p2=o2['sec'], wall=R['wall_s'], B1=None, B2=o2['B']))
    tot2 = o2['nll'].double().sum(1)
    kl2 = o2['kl'].double().mean(1); am2 = o2['am'].double().mean(1)
    for b in (3, 2):
        rows = [r for r in range(o2['B']) if o2['bits'][r] == b]; o = rows[0]
        d = (tot2[rows] - tot2[o]).tolist(); spec = [o2['rowspecs'][r] for r in rows]
        assert spec[0] == (None, None) and spec[1] == (None, None)
        null = d[1]; dS = d[2:7]; dK = d[7:12]; dJ = d[12:37]
        H = [s[0] for s in spec[2:7]]; K = [s[1] for s in spec[7:12]]
        for i in range(5):
            for j in range(5): assert spec[12 + 5 * i + j] == (H[i], K[j])
        sep = [dS[i] + dK[j] for i in range(5) for j in range(5)]; cross = [dJ[c] - sep[c] for c in range(25)]
        os_ = sorted(range(25), key=lambda c: (sep[c], c)); oj = sorted(range(25), key=lambda c: (dJ[c], c))
        s1, s2 = os_[0], os_[1]; gap = sep[s2] - sep[s1]
        # numerical floor: singles in pass 1 vs pass 2
        if o1 is not None:
            tot1 = o1['nll'].double().sum(1); rows1 = [r for r in range(o1['B']) if o1['bits'][r] == b]; o_1 = rows1[0]
            sp1 = {o1['rowspecs'][r]: float(tot1[r] - tot1[o_1]) for r in rows1}
            floor = [abs(sp1[spec[r]] - d[r]) for r in range(2, 12)]
        elif fl is not None and b == 3:
            tf = fl['nll'].double().sum(1); assert fl['rowspecs'][:37] == spec
            floor = [abs(float(tf[r] - tf[0]) - d[r]) for r in range(2, 37)]
        else:
            floor = [float('nan')]
        per[b].append(dict(key=R['pre']['key'], t=R['pre']['t'], null=null, dS=dS, dK=dK, dJ=dJ, sep=sep, cross=cross,
                           sep_top=s1, joint_top=oj[0], disagree=s1 != oj[0], gap=gap, pair_flip=(cross[s1] - cross[s2]) > gap,
                           n_cross_gt_gap=sum(abs(c) > gap for c in cross), max_abs_cross=max(abs(c) for c in cross),
                           regret=dJ[s1] - dJ[oj[0]], joint_range=max(dJ) - min(dJ), sep_range=max(sep) - min(sep),
                           base_nll_tok=float(tot2[o]) / o2['nll'].shape[1], floor_max=max(floor), floor_med=st.median(floor), floor_all=floor,
                           kl_tok=dict(state=[float(kl2[rows[r]]) for r in range(2, 7)], key=[float(kl2[rows[r]]) for r in range(7, 12)], joint=[float(kl2[rows[r]]) for r in range(12, 37)]),
                           argmax_chg=dict(state=st.mean(float(am2[rows[r]]) for r in range(2, 7)), key=st.mean(float(am2[rows[r]]) for r in range(7, 12)), joint=st.mean(float(am2[rows[r]]) for r in range(12, 37)))))
S = dict(n_files=len(files), checks_all_true={k: all(c[p][k] for c in checks for p in ('p1', 'p2')) for k in checks[-1]['p1'] if k != 'state_grid_err_steps' and all(k in c['p1'] for c in checks)} if checks else {},
         state_grid_err_max=max([max(c['p1'].get('state_grid_err_steps', -1), c['p2'].get('state_grid_err_steps', -1)) for c in checks], default=None),
         cost=dict(n=len(cost), prefill_s_mean=st.mean(c['prefill'] for c in cost), floor_pass_s_mean=st.mean(c['p1'] for c in cost), pass2_s_mean=st.mean(c['p2'] for c in cost),
                   wall_s_sum=sum(c['wall'] for c in cost), gpu_h=sum(c['wall'] for c in cost) / 3600) if cost else {})
for b in (3, 2):
    P = per[b]
    if not P: continue
    n = len(P); k = sum(p['disagree'] for p in P)
    allc = [abs(c) for p in P for c in p['cross']]; alls = [abs(s) for p in P for s in p['sep']]
    S[f'KV{b}'] = dict(n=n, null_all_zero=all(p['null'] == 0 for p in P), disagree=k, disagree_rate=k / n, disagree_ub95=cp_upper(k, n),
                       pair_flips=sum(p['pair_flip'] for p in P), prefixes_with_cross_gt_gap=sum(p['n_cross_gt_gap'] > 0 for p in P),
                       gap=dict(med=st.median(p['gap'] for p in P), p10=q([p['gap'] for p in P], .1), p90=q([p['gap'] for p in P], .9)),
                       abs_cross=dict(med=st.median(allc), p90=q(allc, .9), max=max(allc)), abs_sep=dict(med=st.median(alls), p90=q(alls, .9)),
                       cross_over_sep_med=st.median(abs(c) / max(abs(s), 1e-12) for p in P for c, s in zip(p['cross'], p['sep'])),
                       cross_mean_signed=st.mean(c for p in P for c in p['cross']),
                       regret=dict(mean=st.mean(p['regret'] for p in P), max=max(p['regret'] for p in P), mean_per_tok=st.mean(p['regret'] for p in P) / 512,
                                   mean_when_disagree=st.mean([p['regret'] for p in P if p['disagree']] or [0.0])),
                       joint_range_med=st.median(p['joint_range'] for p in P), sep_range_med=st.median(p['sep_range'] for p in P),
                       dS_med=st.median(x for p in P for x in p['dS']), dK_med=st.median(x for p in P for x in p['dK']), dJ_med=st.median(x for p in P for x in p['dJ']),
                       floor_med=st.median(p['floor_med'] for p in P), floor_max=max(p['floor_max'] for p in P), floor_pooled_med=st.median(x for p in P for x in p['floor_all']), floor_pooled_p90=q([x for p in P for x in p['floor_all']], .9),
                       disagree_when_gap_gt_floor=sum(p['disagree'] for p in P if p['gap'] > p['floor_max']), n_gap_gt_floor=sum(p['gap'] > p['floor_max'] for p in P),
                       kl_tok_med=dict(state=st.median(x for p in P for x in p['kl_tok']['state']), key=st.median(x for p in P for x in p['kl_tok']['key']), joint=st.median(x for p in P for x in p['kl_tok']['joint'])),
                       argmax_chg_mean=dict(state=st.mean(p['argmax_chg']['state'] for p in P), key=st.mean(p['argmax_chg']['key'] for p in P), joint=st.mean(p['argmax_chg']['joint'] for p in P)),
                       base_nll_tok_mean=st.mean(p['base_nll_tok'] for p in P))
    fp90 = S[f'KV{b}']['floor_pooled_p90']
    if fp90 == fp90:
        S[f'KV{b}']['n_gap_gt_floor_p90'] = sum(p['gap'] > fp90 for p in P); S[f'KV{b}']['disagree_when_gap_gt_floor_p90'] = sum(p['disagree'] for p in P if p['gap'] > fp90)
        S[f'KV{b}']['abs_cross_gt_floor_p90_frac'] = sum(abs(c) > fp90 for p in P for c in p['cross']) / (25 * n)
    S[f'KV{b}']['stageB_gate'] = S[f'KV{b}']['disagree_ub95'] >= 0.02 and S[f'KV{b}']['prefixes_with_cross_gt_gap'] > 0
if per[3] and per[2]:
    k = sum(p['disagree'] for b in (3, 2) for p in per[b]); n = len(per[3]) + len(per[2]); S['pooled'] = dict(n=n, disagree=k, ub95=cp_upper(k, n))
S['per_prefix'] = per
json.dump(S, open(sys.argv[2], 'w'), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != 'per_prefix'}, indent=1))
