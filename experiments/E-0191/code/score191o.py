"""score191o.py: step 3 (plan.md). Exact reader (out/rep/own_*.jsonl st, raw log p </think>, entropy; the tok.npz of these runs is empty, partner p5) and the plan's own reading (E-0190 out/d st) of each plan's free text; closes per 1,000 thinking tokens, prompt-clustered bootstrap of the log ratio against HX1017 text. Primary: last 32 tokens left out."""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; NM = dict(RSR='HX1017', HG7='HG7', DBR='DB7', W5S='W5S', W5E='W5E', EE='exact'); A = {}; LS = 32
for i in range(3):
    for r in map(json.loads, open(D + f'E-0191/out/rep/own_{i}.jsonl')): s = np.array(r['st'], float); assert len(s) == r['n_end'] - 1 and r['stat_from'] == 0; A[r['meta']['src'], r['meta']['text']] = s[:, [1, 3]]
own = {}; un = {}
for a in NM:
    for r in map(json.loads, open(D + f'E-0190/out/d/{a}_0.jsonl')):
        if (a, r['group']) in A: n = len(A[a, r['group']]); own[a, r['group']] = np.array(r['st'], float)[:n, 1]; un[a, r['group']] = 248069 not in r['gen']; assert len(own[a, r['group']]) == n
T = sorted({t for a, t in A if a == 'RSR'}); assert len(T) == 80; ix = np.random.default_rng(0).integers(0, 80, (10000, 80)); o = {}
win = {'primary (without last 32)': (0, None), '0-2048': (0, 2048), '2048-8192': (2048, 8192), '8192+': (8192, None)}
def stat(a, w, how):
    lo, hi = win[w]; out = []
    for t in T: x = np.exp((A[a, t][:, 0] if how == 'exact' else own[a, t]).astype(float)); x = x[:max(0, len(x) - LS)][lo:hi]; out.append((x.sum(), len(x)))
    return np.array(out)
def rate(s, i=None): return 1e3 * s[:, 0].sum() / s[:, 1].sum() if i is None else 1e3 * s[i, 0].sum(1) / s[i, 1].sum(1)
c = [(own['EE', t], A['EE', t][:, 0]) for a, t in A if a == 'EE']; print('check: EE text, own st against the exact reader, mean |diff log p| %.4f' % np.mean([np.abs(x - y).mean() for x, y in c]), 'closes per 1,000', [round(1e3 * float(np.mean(np.concatenate([np.exp(v[j].astype(float)) for v in c]))), 4) for j in (0, 1)])
for w in win:
    o[w] = {}; base = {h: stat('RSR', w, h) for h in ('exact', 'own')}
    for a in ('RSR', 'HG7', 'DBR', 'W5S', 'W5E'):
        q = o[w][NM[a]] = dict(unfinished=round(100 * float(np.mean([un[a, t] for t in T])), 1))
        for h in ('exact', 'own'):
            s = stat(a, w, h); q[h] = round(float(rate(s)), 4); l = np.log(rate(s, ix) / rate(base[h], ix)); q[f'{h}: ratio to HX text'] = [round(float(np.exp(v)), 2) for v in (np.log(rate(s) / rate(base[h])), *np.percentile(l, (2.5, 97.5)))]
        s, e = stat(a, w, 'own'), stat(a, w, 'exact'); q['own / exact reader, same text'] = [round(float(np.exp(v)), 2) for v in (np.log(rate(s) / rate(e)), *np.percentile(np.log(rate(s, ix) / rate(e, ix)), (2.5, 97.5)))]
        print(w, NM[a], q)
for a in ('RSR', 'HG7', 'DBR', 'W5S', 'W5E'): m = lambda c: round(float(np.mean([A[a, t][:, c].mean() for t in T])), 4); q = o['exact reader, text mean ' + NM[a]] = dict(entropy=m(1)); print(NM[a], q)
json.dump(o, open('experiments/E-0191/results/step3.json', 'w'), indent=1)
