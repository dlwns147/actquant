"""foldm185.py OUT.json fm_*.jsonl: matched-energy fold replay scorer (rule frozen in log.md before any output, check c1).
Per history: KL window mean of KL(EX || arm) over the W writes from t_b (as ana185 exp1). Energy gate: absolute removed energy (arm_stats rem) of
FBX / FBV / FBXw within 5 % of FBR, pooled per stratum. PASS = gate holds AND paired CIs of FBX - FBR and FBX - FBXw (dKL, i.e. KL(arm2) - KL(FBX))
exclude 0 above in BOTH strata. Also reported: each arm vs FBZ, FBX - FBV, FBZ vs R0."""
import json, sys, numpy as np
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f) if l.strip()]
kl, en = {}, {}
for r in rows:
    m = r['meta']; h = (m['window'], m['hid']); s0 = max(1, r['stat_from']); t_b = m['t_b']; W = m['W']
    w = [r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + W]
    kl.setdefault(h, {})[m['arm']] = float(np.mean(w)) if w else np.nan
    st = r.get('arm_stats')
    if st and st.get('writes'): en.setdefault(m['window'], {}).setdefault(m['arm'], []).append((st['rem'], st['e2'], st['target']))
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v): return None
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))
out = {}
for win in ('T', 'S'):
    H = [h for h in kl if h[0] == win]
    d = lambda x, y: boot([kl[h][y] - kl[h][x] for h in H if x in kl[h] and y in kl[h]])       # improvement of x over y
    E = {a: dict(rem=float(sum(z[0] for z in v)), rem_over_e2=float(sum(z[0] for z in v) / sum(z[1] for z in v))) for a, v in en.get(win, {}).items()}
    ref = E.get('FBR_W', {}).get('rem')
    gate = {a: (E[a]['rem'] / ref - 1) for a in E if ref} if ref else {}
    gate_ok = bool(gate) and all(abs(v) <= 0.05 for a, v in gate.items() if a in ('FBX_W', 'FBV_W', 'FBXw_W'))
    C = {'FBX-FBR': d('FBX_W', 'FBR_W'), 'FBX-FBXw': d('FBX_W', 'FBXw_W'), 'FBX-FBV': d('FBX_W', 'FBV_W'), 'FBV-FBR': d('FBV_W', 'FBR_W')}
    C.update({f'{a}_vs_FBZ': d(a, 'FBZ') for a in ('FBX_W', 'FBV_W', 'FBR_W', 'FBXw_W')}); C['FBZ_vs_R0'] = d('FBZ', 'R0')
    pos = lambda b: b is not None and b['lo'] > 0
    out[win] = dict(n=len(H), energy=E, energy_rel_to_FBR=gate, energy_gate_ok=gate_ok, contrasts=C,
                    pass_stratum=bool(gate_ok and pos(C['FBX-FBR']) and pos(C['FBX-FBXw'])))
out['PASS'] = bool(out['T']['pass_stratum'] and out['S']['pass_stratum'])
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(json.dumps(out, indent=1))
