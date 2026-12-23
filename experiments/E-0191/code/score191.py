"""score191.py [--mix DIR] [--pure DIR] [--out FILE]: E-0191 step 1. 2 x 2 of h (stop probability) x r (the rest) from plans H = HX1017, D = DB7 on 200 non-benchmark prompts, seeds k = 0, 1 (mean per prompt).
Cells named h,r: HH, DD = pure arms (E-0190 out/d RSR_k, DBR_k), HD = hH_rD, DH = hD_rH (out/mix m{k}_{g}). unfinished = no stop token by 16,384.
  PRIMARY (partner p1) = closed: </think> emitted by the cap; test = h_minus_r = h effect - r effect = HD - DH. closed_lo / closed_hi: paths with a fallback token set to not closed / closed; closed_worst_low / _high of a contrast: OPPOSITE assignments per cell sign (HD_lo - DH_hi, HD_hi - DH_lo; partner p2).
  h effect = ((HH - DH) + (HD - DD)) / 2    r effect = ((HH - HD) + (DH - DD)) / 2    interaction = HH - HD - DH + DD    gap = HH - DD = h effect + r effect
Bootstrap over prompts, 10,000, rng 0. Self-mix (both processes HX1017) against RSR on the same 40 prompts. h along each cell's own path: thinking tokens only (up to and including </think>). repo root"""
import json, sys, os, numpy as np
arg = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; MIX = arg('--mix', A + 'E-0191/out/mix'); PURE = arg('--pure', A + 'E-0190/out/d'); OUT = arg('--out', 'experiments/E-0191/results/mix191.json')
TE = 248069; FB = {}          # FB[cell] = runs with an r fallback token
V, P, KIND, IDS = {}, {}, {}, {}          # V[cell][k][group] = (unfinished %, tokens); P[cell][group] = list of per-run path sums


def put(c, k, g, r, fb=False): d = V.setdefault(c, {}).setdefault(k, {}); assert g not in d, (c, k, g); z = 100. * (TE in r['gen']); d[g] = (100. * (not r['stopped']), len(r['gen']), z, 0. if fb else z, 100. if fb else z); FB[c] = FB.get(c, 0) + fb; KIND[g] = r['meta']['kind']; assert r['n_end'] == 16384 and IDS.setdefault(g, r['prompt_ids']) == r['prompt_ids'], (c, k, g)


def mixjob(j, plans):
    Z = {s: np.load(f'{MIX}/{j}.{s}.npz') for s in 'AB'}; I = [json.load(open(f'{MIX}/{j}.{s}.info.json')) for s in 'AB']; assert I[0]['history_hash'] == I[1]['history_hash'], j; off = Z['A']['off']; z = {s: {k: Z[s][k] for k in ('h', 'lp_te', 'lp', 'ent', 'flags')} for s in 'AB'}
    for r, x in enumerate(map(json.loads, open(f'{MIX}/{j}.jsonl'))):
        assert str(Z['A']['rids'][r]) == str(Z['B']['rids'][r]) == x['rid'] and x['plans'] == plans and off[r + 1] - off[r] == len(x['gen']), (j, r)
        c, k, g = x['meta']['arm'], x['meta']['rep'], x['group']; c = dict(hH_rD='HD', hD_rH='DH', hH_rH='SELF')[c]; a, b = off[r], off[r + 1]; f = z['A']['flags'][a:b]; put(c, k, g, x, bool((f & 2).any())); m = (f & 4) == 0; h = [z[s]['h'][a:b][m].astype(float) for s in 'AB']
        P.setdefault(c, {}).setdefault(g, []).append([m.sum(), h[0].sum(), h[1].sum(), *[np.exp(z[s]['lp_te'][a:b][m].astype(float)).sum() for s in 'AB'], *[z[s]['ent'][a:b][m].astype(float).sum() for s in 'AB'], x['closed'], (f & 2 > 0).sum()])
        assert x['closed'] == (TE in x['gen']) and (not x['closed'] or x['gen'][int(m.sum()) - 1] == TE), (j, r)


for k in (0, 1):
    for g in range(4): mixjob(f'm{k}_{g}', dict(A='HX1017', B='DB7'))
self_on = os.path.exists(f'{MIX}/self.jsonl')
if self_on: mixjob('self', dict(A='HX1017', B='HX1017'))
PP = {}
for c, a in (('HH', 'RSR'), ('DD', 'DBR')):
    for k in (0, 1):
        for r in map(json.loads, open(f'{PURE}/{a}_{k}.jsonl')):
            assert r['meta']['arm'] == a and r['meta']['rep'] == k; put(c, k, r['group'], r); e = r['gen'].index(TE) + 1 if TE in r['gen'] else len(r['gen'])
            if r['st']: assert len(r['st']) == len(r['gen']) - 1; s = np.array(r['st'], float)[:e - 1]; PP.setdefault(c, {}).setdefault(r['group'], []).append([len(s), np.exp(s[:, 1]).sum(), s[:, 3].sum()])
G = sorted(KIND); assert len(G) == 200 and all(sorted(V[c][k]) == G for c in ('HH', 'HD', 'DH', 'DD') for k in (0, 1)), {c: [len(x) for x in V[c].values()] for c in V}
M = {c: np.mean([[V[c][k][g] for g in G] for k in (0, 1)], 0) for c in ('HH', 'HD', 'DH', 'DD')}; kd = np.array([KIND[g] for g in G]); o = dict(n_boot=10000)
bix = lambda n: np.random.default_rng(0).integers(0, n, (10000, n))
def ci(d): return [round(float(v), 2) for v in (d.mean(), *np.percentile(d[bix(len(d))].mean(1), (2.5, 97.5)))]
E = dict(gap=(1, 0, 0, -1), h_effect=(.5, .5, -.5, -.5), r_effect=(.5, -.5, .5, -.5), interaction=(1, -1, -1, 1), h_effect_at_rH=(1, 0, -1, 0), h_effect_at_rD=(0, 1, 0, -1), r_effect_at_hH=(1, -1, 0, 0), r_effect_at_hD=(0, 0, 1, -1), h_minus_r=(0, 1, -1, 0)); Y = ('unfinished', 'tokens', 'closed', 'closed_lo', 'closed_hi')
for n in ('all', 'math', 'struct'):
    s = np.ones(200, bool) if n == 'all' else kd == n; q = o[n] = dict(n=int(s.sum())); X = np.stack([M[c][s] for c in ('HH', 'HD', 'DH', 'DD')])
    for i, c in enumerate(('HH', 'HD', 'DH', 'DD')): q[c] = dict({y: round(float(X[i, :, t].mean()), 1) for t, y in enumerate(Y)}, median=float(np.median(X[i, :, 1])), fallback_runs=FB[c])
    for e, w in E.items(): d = np.tensordot(np.array(w), X, 1); q[e] = {y: ci(d[:, t]) for t, y in enumerate(Y[:3])}; wp, wn = np.maximum(w, 0), np.minimum(w, 0); q[e]['closed_worst_low'] = ci(wp @ X[:, :, 3] + wn @ X[:, :, 4]); q[e]['closed_worst_high'] = ci(wp @ X[:, :, 4] + wn @ X[:, :, 3])
    b = bix(X.shape[1]); q['h_share_of_gap'] = {}
    for i, t in enumerate(Y[:3]):
        z = np.tensordot(np.array(E['h_effect']), X, 1)[:, i]; y = (X[0] - X[3])[:, i]; B = y[b].mean(1); q['h_share_of_gap'][t] = [round(float(v), 2) for v in (z.mean() / y.mean(), *np.percentile(z[b].mean(1) / np.where(B == 0, np.nan, B), (2.5, 97.5)))] if y.mean() else None
    print('##', n); [print('  ', k, v) for k, v in q.items()]
if self_on:
    g4 = sorted(V['SELF'][0]); assert len(g4) == 40 and sorted(V['SELF'][1]) == g4; a, b = (np.mean([[V[c][k][g] for g in g4] for k in (0, 1)], 0) for c in ('SELF', 'HH')); d = a - b; q = o['self_mix'] = dict(n=40, self=[round(float(v), 1) for v in a.mean(0)], pure=[round(float(v), 1) for v in b.mean(0)], diff_unfinished=ci(d[:, 0]), diff_tokens=ci(d[:, 1]), diff_closed=ci(d[:, 2]))
    print('## self-mix (HX1017 h with HX1017 r) against RSR, same 40 prompts\n  ', q)
o['path'] = {}; print('## h along each cell\'s own path, closes per 1,000 thinking tokens (pooled over tokens; difference H - D with prompt bootstrap)')
for c in ('HD', 'DH') + (('SELF',) if self_on else ()):
    x = np.array([np.sum(P[c][g], 0) for g in sorted(P[c])], float); n = x[:, 0]; b = bix(len(x)); R = lambda v: [round(float(t), 4) for t in (1e3 * v.sum() / n.sum(), *np.percentile(1e3 * v[b].sum(1) / n[b].sum(1), (2.5, 97.5)))]
    q = o['path'][c] = dict(h_procA=R(x[:, 1]), h_procB=R(x[:, 2]), h_A_minus_B=R(x[:, 1] - x[:, 2]), raw_procA=R(x[:, 3]), raw_procB=R(x[:, 4]), entropy_A=round(float(x[:, 5].sum() / n.sum()), 4), entropy_B=round(float(x[:, 6].sum() / n.sum()), 4), closed_runs=int(x[:, 7].sum()), runs=sum(len(v) for v in P[c].values()), fallback_tokens=int(x[:, 8].sum())); print('  ', c, q)
for c in PP:
    x = np.array([np.sum(PP[c][g], 0) for g in sorted(PP[c])], float); n = x[:, 0]; q = o['path'][c] = dict(raw_own_plan=round(float(1e3 * x[:, 1].sum() / n.sum()), 4), entropy_own_plan=round(float(x[:, 2].sum() / n.sum()), 4), note='pure arm: only its own plan was recorded, raw p'); print('  ', c, q)
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); json.dump(o, open(OUT, 'w'), indent=1)
