"""E-0130: counterfactual (MODEL): J state kernel at 0.8 of roofline (what R16 / R32 reach at R >= 128) instead of the measured 0.39. usage: python3 whatif130.py bench in out"""
import sys, json
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], 'x']
import sim130 as S
R = json.load(open(sys.argv[2])); orig = S.tstate
def tj(plan, b):
    if plan == 'J':
        r = [x for x in S.BENCH.values() if x['plan'] == 'J']; import numpy as np
        # bytes scale with b: roofline ms at b from R=128 point
        r128 = [x for x in r if x['R'] == 128][0]; return r128['roofline_ms'] * b / 128 / 0.8
    return orig(plan, b)
S.tstate = tj; out = {}
for B in (64, 128, 256):
    for scen in ('engine', 'device'):
        v = {a: S.run([tuple(x) for x in R['reqs'][a]], {'fp32': 'R32', 'ALL16': 'R16', 'S20': 'J'}[a.split('-')[1]], B, scen, R['c_prof'], R['t_pref_s'], 0.14, passes=8)['req_per_s'] for a in ('K3-fp32', 'K3-ALL16', 'K3-S20')}
        out[f'B{B}|{scen}'] = dict(v, J_over_R32=round(v['K3-S20'] / v['K3-fp32'], 3), J_over_R16=round(v['K3-S20'] / v['K3-ALL16'], 3)); print(B, scen, out[f'B{B}|{scen}'], flush=True)
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else 'whatif.json', 'w'), indent=1)
