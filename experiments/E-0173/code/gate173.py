"""E-0173 gate (pure json, no torch): decides whether an arm's scoring lines may run.  usage: gate173.py ARM (nearest | quad | srq | b2); exit 0 = pass.
Stop if (fixed text): A1 (srq) dropped if its relative state error at t = 63 is above nearest's (rtn in the same replay, 0.3155 on ZebraLogic) or it diverges; B2 dropped if forced replay diverges.
Plus qualification (must hold for the arm's DM): stage check 0 unequal, join 0 unequal, DM = 0 switch-off sha equal to E-0170's c8bd92c0.., ledger arrays equal to nearest's (engine's own functions).
quad is the shared control and runs when its qualification holds."""
import sys, json, math, os
X = '/SSD/actquant_rloop/E-0173'; arm = sys.argv[1]; dm = dict(nearest=0, quad=1, srq=3, b2=4)[arm]; bad = []
def J(p):
    try: return json.load(open(p))
    except Exception as e: bad.append(f'cannot read {p}: {e}'); return None
if arm in ('srq', 'b2', 'quad'):
    for cap in ('zebra', 'dsr'):
        d = J(f'{X}/results/p1/ref_{cap}.json')
        if not d: continue
        tot = lambda a, t: sum(sum(L['err'][a][t]) for L in d['layers'].values()) / sum(sum(L['norm'][t]) for L in d['layers'].values())
        for t in ('63', '127', '255', '511'):
            v = tot(arm, t)
            if not math.isfinite(v) or v > 2.0: bad.append(f'{cap} {arm} t={t} rel err {v} (diverged)')
        if arm == 'srq' and tot('srq', '63') > tot('rtn', '63') * (1 + 1e-9): bad.append(f"{cap} srq t=63 {tot('srq','63'):.4f} above nearest {tot('rtn','63'):.4f}")
if dm:
    t0 = J(f'{X}/out/t_dm0.json')
    if t0 and not t0['d170']['hash'].startswith('c8bd92c0'): bad.append('switch-off sha ' + t0['d170']['hash'][:8] + ' != c8bd92c0')
    if dm in (3, 4):
        t = J(f'{X}/out/t_dm{dm}.json')
        if t:
            o = t['d170']['ord']
            if o.get('enc_stage_differ', 1) != 0: bad.append(f"stage check unequal {o.get('enc_stage_differ')}")
            if o.get('join_differ', 1) != 0 or o.get('join_values', 0) == 0: bad.append(f"join check differ {o.get('join_differ')} values {o.get('join_values')}")
    a, b = J(f'{X}/out/ledger_hx_dm0.json'), J(f'{X}/out/ledger_hx_dm{dm}.json')
    if a and b and a['by_array_per_row'] != b['by_array_per_row']: bad.append('ledger arrays differ from nearest')
else:
    t0 = J(f'{X}/out/t_dm0.json')
    if t0 and not t0['d170']['hash'].startswith('c8bd92c0'): bad.append('switch-off sha differs: nearest rows from E-0169 may not be reused')
print('GATE', arm, 'FAIL' if bad else 'PASS', json.dumps(bad)); sys.exit(1 if bad else 0)
