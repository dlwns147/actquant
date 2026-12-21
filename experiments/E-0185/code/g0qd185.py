"""E-0185 g0qd scorer: the rule frozen in log.md (19:2x) before any g0qd output. usage: g0qd185.py out/g0qd_00.jsonl [out/g0q_00.jsonl]"""
import json, sys, numpy as np
R = {json.loads(l)['rid']: json.loads(l) for l in open(sys.argv[1])}


def win(row, ref, lo=64, hi=96):
    n_same = next((i for i in range(min(len(row['gen']), len(ref['gen']))) if row['gen'][i] != ref['gen'][i]), min(len(row['gen']), len(ref['gen'])))
    s0 = max(1, row['stat_from']); v = [row['st'][i][4] for i in range(len(row['st'])) if lo <= s0 + i < min(hi, n_same + 1)]
    return (float(np.mean(v)) if v else np.nan), len(v)


items = sorted({k.split('_')[0] for k in R}); res = {}
for g in items:
    d = {}
    for e in ('0.5', '2', '8'):
        D = R[f'{g}_DIRECT_{e}']
        d[f'gap_{e}'], d[f'ngap_{e}'] = win(R[f'{g}_DCH_{e}'], D); d[f'ctrl_{e}'], _ = win(R[f'{g}_BASE_{e}'], D)
    d['floor'], d['nfloor'] = win(R[f'{g}_FLOOR'], R[f'{g}_BASE_0.5']); res[g] = d
gm = lambda k: float(np.exp(np.mean([np.log(max(res[g][k], 1e-5)) for g in items if np.isfinite(res[g][k])])))
P = {k: gm(k) for k in ('gap_0.5', 'gap_2', 'gap_8', 'ctrl_0.5', 'ctrl_2', 'ctrl_8', 'floor')}
inform = P['ctrl_8'] / P['ctrl_0.5'] >= 16
a = P['gap_8'] / P['gap_0.5'] <= 4; b = all(P[f'gap_{e}'] <= 3 * P['floor'] for e in ('0.5', '2', '8')); c = P['gap_8'] / P['ctrl_8'] <= 0.05
sysx = P['gap_8'] / P['gap_0.5'] >= 0.25 * P['ctrl_8'] / P['ctrl_0.5']
verdict = 'UNINFORMATIVE (ctrl_8/ctrl_0.5 < 16)' if not inform else 'ROUNDING FLOOR' if (a and b and c) else 'SYSTEMATIC CHANNEL ERROR' if sysx else 'UNRESOLVED'
out = dict(per_item=res, pooled=P, checks=dict(informative=inform, a_gap8_over_gap05_le4=a, b_gap_le_3floor=b, c_gap8_over_ctrl8_le_0p05=c, systematic=sysx), verdict=verdict)
if len(sys.argv) > 2:
    Q = {json.loads(l)['rid']: json.loads(l) for l in open(sys.argv[2])}
    out['determinism_eps05_vs_g0q'] = {g: all(R[f'{g}_{a_}_0.5']['gen'] == Q[f'{g}_{a_}']['gen'] for a_ in ('DIRECT', 'DCH', 'BASE')) for g in items}
print(json.dumps(out, indent=1))
