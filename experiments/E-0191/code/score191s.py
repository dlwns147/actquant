"""score191s.py [PREFIX]: step 2 (plan.md). out/rep/{rep_P_i}.jsonl.tok.npz. W columns: raw lp </think>, raw log mass C, raw log mass N, filtered C, filtered N, h, entropy. Token means per text, bootstrap over the 32 texts (10,000, rng 0). numpy only"""
import json, sys, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'; LG = lambda x: x - np.log1p(-np.exp(np.minimum(x, -1e-6))); K = ('cue', 'neutral', 'close'); COL = (1, 2, 0); FL = (np.log(.01), np.log(.01), np.log(1e-6)); INJ = 2048; o = {}; Z = {}
ci = lambda d: [round(float(v), 4) for v in (np.nanmean(d), *np.nanpercentile(np.nanmean(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))], 1), (2.5, 97.5)))]
for p in ('HX1017', 'DB7'):
    W = {}; src = {}; KL = {}
    for i in (0, 1):
        z = np.load(D + f'rep_{p}_{i}.jsonl.tok.npz'); w = z['W']
        for r in range(len(w)): W[str(z['text'][r]), str(z['arm'][r])] = w[r]; src[str(z['text'][r])] = str(z['src'][r])
        for r, x in enumerate(map(json.loads, open(D + f'rep_{p}_{i}.jsonl'))): KL[x['meta']['text'], x['meta']['arm']] = np.mean([s[4] for s in x['st']][2 if x['meta']['arm'] not in ('EXp', 'EXm') else INJ:])
    T = sorted(src); assert len(T) == 32; q = o[p] = {}; e0 = max(np.nanmax(np.abs(W[t, a][1:INJ] - W[t, 'EX'][1:INJ])) for t in T for a in ('EXp', 'EXm')); print('##', p, 'exact rows before the injection, max |diff|', e0)
    for n, c, f in zip(K, COL, FL):
        m = {t: W[t, 'EX'][:, c] > f for t in T}; Z[p, n] = {}
        for a in ('P', 'L11_14', 'L10_17', 'L0_9', 'L19_22'): Z[p, n][a] = np.array([np.nanmean((LG(W[t, a][:, c]) - LG(W[t, 'EX'][:, c]))[m[t]]) if m[t].any() else np.nan for t in T])
        q[n] = dict(places=int(sum(v.sum() for v in m.values())), shift={a: ci(v) for a, v in Z[p, n].items()}, removed={a: ci(Z[p, n]['P'] - v) for a, v in Z[p, n].items() if a != 'P'}, removed_minus_control={a: ci(Z[p, n]['L19_22'] - v) for a, v in Z[p, n].items() if a not in ('P', 'L19_22')})
        od, ev, ab = [], [], []
        for t in T:
            s = slice(INJ + 1, INJ + 513); mm = m[t][s]; b, pl, mi = (LG(W[t, a][s, c]) for a in ('EX', 'EXp', 'EXm')); u, v = (pl - mi) / 2, (pl + mi) / 2 - b
            od.append(np.mean(u[mm]) if mm.any() else np.nan); ev.append(np.mean(v[mm]) if mm.any() else np.nan); ab.append([np.mean(np.abs(x[mm])) if mm.any() else np.nan for x in (u, v)])
        q[n]['odd'], q[n]['even'], q[n]['mean_abs_odd_even'] = ci(np.array(od)), ci(np.array(ev)), np.nanmean(ab, 0).round(4).tolist()
    for a in ('P', 'L11_14', 'L10_17', 'L0_9', 'L19_22', 'EXp', 'EXm'): q.setdefault('entropy_shift', {})[a] = ci(np.array([np.nanmean((W[t, a] - W[t, 'EX'])[(INJ + 1 if a[:2] == 'EX' else 3):(INJ + 513 if a[:2] == 'EX' else None), 6]) for t in T])); q.setdefault('forced_KL', {})[a] = round(float(np.mean([KL[t, a] for t in T])), 4)
    q['filtered_per_1000'] = {a: {n: round(1e3 * float(np.mean([np.nanmean(W[t, a][3:, c]) for t in T])), 3) for n, c in (('cue', 3), ('neutral', 4), ('h', 5))} for a in ('EX', 'P', 'L11_14', 'L10_17', 'L0_9', 'L19_22')}
    for a, v in q.items(): [print('  ', a, b, c) for b, c in v.items()]
    by = np.array([src[t] == 'r_H' for t in T]); Z[p, 'by'] = by
o['D_minus_H'] = {n: dict(all=ci(Z['DB7', n]['P'] - Z['HX1017', n]['P']), on_r_H=ci((Z['DB7', n]['P'] - Z['HX1017', n]['P'])[Z['DB7', 'by']]), on_r_D=ci((Z['DB7', n]['P'] - Z['HX1017', n]['P'])[~Z['DB7', 'by']])) for n in K}; print('## D - H'); [print('  ', a, b) for a, b in o['D_minus_H'].items()]
json.dump(o, open('experiments/E-0191/results/step2.json', 'w'), indent=1)
