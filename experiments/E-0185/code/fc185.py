"""fc185.py OUT.json fc_*.jsonl: oracle circularity test scorer (consult 1221-2330; rule frozen in log.md before any output).
One global mask over ABSOLUTE token positions n (the step index of st, = the write index): half(n) = (n // 2) % 2 (alternating pairs; 0 = A, 1 = B).
FBXA_W / FBXB_W fold along the oracle basis built ONLY from future reads at half-A / half-B positions; state propagation and every fold run on
all steps, only the SCORING is masked. KL_h(arm) = mean over window steps t_b <= n < t_b + W with half(n) = h of KL(EX || arm) (st[i][4]).
Per history (dKL = KL(random) - KL(oracle), positive = oracle better):
  self  = 1/2 [ (R - XA) on A + (R - XB) on B ]   (basis reads and scored reads are the same positions; half the read count)
  cross = 1/2 [ (R - XB) on A + (R - XA) on B ]   (no scored query enters any write's basis)
Energy gate: absolute removed energy of FBXA / FBXB / FBX within 5 % of FBR per stratum (shared per-head budget, scorer-checked).
PASS per stratum = gate AND cross paired 95 % CI lo > 0 AND cross mean >= 0.5 x self mean; overall PASS = both strata.
Also: full-read oracle X - R (all window steps and per half), FBF / each arm vs FBZ, cross / self ratio (bootstrap of the ratio of means)."""
import json, sys, numpy as np
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f) if l.strip()]
kl, en = {}, {}
for r in rows:
    m = r['meta']; h = (m['window'], m['hid']); s0 = max(1, r['stat_from']); t_b = m['t_b']; W = m['W']
    st = r['st']; sel = lambda f: [st[i][4] for i in range(len(st)) if t_b <= s0 + i < t_b + W and f(s0 + i)]
    kl.setdefault(h, {})[m['arm']] = {hf: (float(np.mean(v)) if v else np.nan) for hf, v in
                                      (('all', sel(lambda n: True)), ('A', sel(lambda n: (n // 2) % 2 == 0)), ('B', sel(lambda n: (n // 2) % 2 == 1)))}
    a_ = r.get('arm_stats')
    if a_ and a_.get('writes'): en.setdefault(m['window'], {}).setdefault(m['arm'], []).append((a_['rem'], a_['e2']))
rng = np.random.default_rng(0)
def boot(v, w=None):
    v = np.asarray(v, float)
    if not len(v): return None
    ix = rng.integers(0, len(v), (10000, len(v))); b = v[ix].mean(1)
    if w is not None: w = np.asarray(w, float); b = b / w[ix].mean(1); m_ = float(v.mean() / w.mean())
    else: m_ = float(v.mean())
    return dict(m=m_, lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))
out = {}
for win in ('T', 'S'):
    H = sorted(h for h in kl if h[0] == win)
    g = lambda arm, hf: np.array([kl[h][arm][hf] for h in H])
    R_ = lambda hf: g('FBR_W', hf)
    selfv = 0.5 * ((R_('A') - g('FBXA_W', 'A')) + (R_('B') - g('FBXB_W', 'B')))
    cross = 0.5 * ((R_('A') - g('FBXB_W', 'A')) + (R_('B') - g('FBXA_W', 'B')))
    E = {a: dict(rem=float(sum(z[0] for z in v)), rem_over_e2=float(sum(z[0] for z in v) / sum(z[1] for z in v))) for a, v in en.get(win, {}).items()}
    ref = E.get('FBR_W', {}).get('rem')
    gate = {a: (E[a]['rem'] / ref - 1) for a in E} if ref else {}
    gate_ok = bool(gate) and all(a in gate and abs(gate[a]) <= 0.05 for a in ('FBXA_W', 'FBXB_W', 'FBX_W'))
    C = dict(cross=boot(cross), self=boot(selfv), cross_over_self=boot(cross, selfv),
             cross_on_A=boot(R_('A') - g('FBXB_W', 'A')), cross_on_B=boot(R_('B') - g('FBXA_W', 'B')),
             self_on_A=boot(R_('A') - g('FBXA_W', 'A')), self_on_B=boot(R_('B') - g('FBXB_W', 'B')),
             fullX_minus_R=boot(R_('all') - g('FBX_W', 'all')), fullX_minus_R_A=boot(R_('A') - g('FBX_W', 'A')), fullX_minus_R_B=boot(R_('B') - g('FBX_W', 'B')))
    for a in ('FBX_W', 'FBXA_W', 'FBXB_W', 'FBR_W', 'FBF'): C[f'{a}_vs_FBZ'] = boot(g('FBZ', 'all') - g(a, 'all'))
    C['FBF_minus_FBX'] = boot(g('FBX_W', 'all') - g('FBF', 'all'))
    ok = bool(gate_ok and C['cross']['lo'] > 0 and C['cross']['m'] >= 0.5 * C['self']['m'])
    out[win] = dict(n=len(H), hist=[h[1] for h in H], energy=E, energy_rel_to_FBR=gate, energy_gate_ok=gate_ok, contrasts=C, pass_stratum=ok,
                    per_hist=dict(cross=cross.tolist(), self=selfv.tolist()))
out['PASS'] = bool(out['T']['pass_stratum'] and out['S']['pass_stratum'])
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for win in ('T', 'S'):
    o = out[win]; print('==', win, 'n', o['n'], 'gate', o['energy_gate_ok'], {a: round(v, 4) for a, v in o['energy_rel_to_FBR'].items()}, 'pass', o['pass_stratum'])
    for k, c in o["contrasts"].items():
        if c: print(f'   {k:16s} {c["m"]:+.4f} [{c["lo"]:+.4f}, {c["hi"]:+.4f}]')
print('PASS', out['PASS'])
