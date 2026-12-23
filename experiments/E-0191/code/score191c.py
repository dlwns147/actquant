"""score191c.py: step 1b (plan.md). Cells: HH (E-0190 RSR), HD (step 1 hH_rD), cHD, cDH, nHD (out/mix c{k}_{j}). closed by the cap primary; stop, tokens, first opportunity (either plan h > 0; not in HH), cue / neutral frequency per 1,000 thinking tokens, entropy of A beside. Prompt bootstrap 10,000 rng 0. repo root"""
import json, os, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; M = A + 'E-0191/out/mix/'; TE = 248069; S = json.load(open(A + 'E-0191/specs/sets.json')); SC, SN = set(S['C']), set(S['N']); V = {}; Y = ('closed', 'closed_lo', 'closed_hi', 'finished', 'tokens', 'opportunity'); F = {}; ST = {}; REF = {}
def put(c, k, x, h=None, fl=None):
    g = x['gen']; z = 100. * (TE in g); n = g.index(TE) + 1 if TE in g else len(g); fb = fl is not None and bool((fl[:n] & 2).any()); d = V.setdefault(c, {}); assert (k, x['group']) not in d and REF.setdefault(x['group'], x['prompt_ids']) == x['prompt_ids'] and x['n_end'] == 16384
    d[k, x['group']] = (z, 0. if fb else z, 100. if fb else z, 100. * x['stopped'], len(g), np.nan if h is None else 100. * bool((h[:n] > 0).any())); f = F.setdefault(c, {}).setdefault(x['group'], np.zeros(4)); f += (n, sum(i in SC for i in g[:n]), sum(i in SN for i in g[:n]), 0 if fl is None else (fl[:n] & 16 > 0).sum()); ST[x['group']] = x['meta']['kind']
for k in (0, 1):
    for x in map(json.loads, open(A + f'E-0190/out/d/RSR_{k}.jsonl')): put('HH', k, x)
    for j in [f'm{k}_{g}' for g in range(4)] + [f'c{k}_{g}' for g in range(6)]:
        z, w = (np.load(f'{M}{j}.{s}.npz') for s in 'AB'); I = [json.load(open(f'{M}{j}.{s}.info.json'))['history_hash'] for s in 'AB']; assert I[0] == I[1]; h = np.maximum(z['h'], w['h']); fl = z['flags']; off = z['off']
        for r, x in enumerate(map(json.loads, open(f'{M}{j}.jsonl'))):
            c = {'hH_rD': 'HD', 'hD_rH': None}.get(x['meta']['arm'], x['meta']['arm'])
            if c: assert str(z['rids'][r]) == x['rid']; put(c, k, x, h[off[r]:off[r + 1]], fl[off[r]:off[r + 1]])
C = ('HH', 'HD', 'cHD', 'cDH', 'nHD'); G = sorted(ST); assert len(G) == 200 and all(len(V[c]) == 400 for c in C), {c: len(V[c]) for c in V}; X = {c: np.mean([[V[c][k, g] for g in G] for k in (0, 1)], 0) for c in C}; Q = {c: np.array([F[c][g] for g in G]) for c in C}; kd = np.array([ST[g] for g in G]); o = {}
E = dict(gap=dict(HH=1, HD=-1), cue_effect=dict(cHD=.5, HD=-.5, HH=.5, cDH=-.5), cue_into_D=dict(cHD=1, HD=-1), cue_out_of_H=dict(HH=1, cDH=-1), halves_differ=dict(cHD=1, HD=-1, HH=-1, cDH=1), neutral=dict(nHD=1, HD=-1), cue_minus_neutral=dict(cHD=1, nHD=-1))
for t in ('all', 'math', 'struct'):
    s = np.ones(200, bool) if t == 'all' else kd == t; b = np.random.default_rng(0).integers(0, s.sum(), (10000, s.sum())); ci = lambda d: [round(float(v), 2) for v in (d.mean(), *np.percentile(d[b].mean(1), (2.5, 97.5)))]
    q = o[t] = {c: dict({y: round(float(X[c][s, i].mean()), 2) for i, y in enumerate(Y)}, cue_per_1000=round(float(1e3 * Q[c][s, 1].sum() / Q[c][s, 0].sum()), 3), neutral_per_1000=round(float(1e3 * Q[c][s, 2].sum() / Q[c][s, 0].sum()), 3), branch_fallback=int(Q[c][s, 3].sum())) for c in C}
    for e, w in E.items():
        d = sum(v * X[c][s] for c, v in w.items()); q[e] = {y: ci(d[:, i]) for i, y in enumerate(Y) if not np.isnan(d[:, i]).any() and i not in (1, 2)}
        q[e]['closed_worst'] = [ci(sum(v * X[c][s, (1 if v > 0 else 2) if lo else (2 if v > 0 else 1)] for c, v in w.items())) for lo in (1, 0)]
        q[e]['cue_per_1000'] = [round(float(v), 3) for v in ((lambda f: (f(np.arange(s.sum())[None])[0], *np.percentile(f(b), (2.5, 97.5))))(lambda ix: sum(v * 1e3 * Q[c][s, 1][ix].sum(1) / Q[c][s, 0][ix].sum(1) for c, v in w.items())))]
    print('##', t); [print('  ', a, v) for a, v in q.items()]
json.dump(o, open('experiments/E-0191/results/cue191.json', 'w'), indent=1)
