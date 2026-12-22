"""feas187.py OUT_DIR OUT.json : zero-GPU feasibility bound (ideas i2, Codex): on Q9's own capped, never-closed texts, how many would have closed earlier if
only the closing probability were HX's (common uniform; R = 1 - prod(1 - (h-q)+/(1-q)))? DIAGNOSIS ONLY, defined after step 4 was scored.
Sampler = the production one (T 1, top-k 20, top-p 0.95). Saved columns give p(</think>) and p(argmax), not the nucleus, so h, q use necessary keep
conditions: p >= (1-TP)/K, and p(argmax) <= TP unless </think> is the argmax; kept mass >= TP so prob <= p/TP. 'upper' = h/TP with q = 0; 'mid' = both filtered, p/TP."""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import ana187s4 as A
TP, K, TE = .95, 20, 248069
G = A.load(sys.argv[1], 's4b_*.jsonl'); res = json.load(open('experiments/E-0187/results/stage2_fresh.json'))
pu = {(a, r['id']): r['value'] for a in ('HX', 'Q9') for t in ('math', 'zebra') for r in map(json.loads, open(f'experiments/E-0187/results/pu_{a}_{t}.jsonl'))}
def eff(x):
    p = np.exp(x[:, A.TEc]); keep = (p >= (1 - TP) / K) & ((x[:, A.AMX] == TE) | (np.exp(x[:, A.LPA]) <= TP)); return np.where(keep, np.minimum(p / TP, 1 - 1e-9), 0.)
def R(h, q): return 1 - np.exp(np.log1p(-np.clip(h - q, 0, None) / (1 - q)).sum())
rows = []
for k, g in G.items():
    m = g['meta']
    if m['set'] != 'O': continue
    n = g['arms']['EX'].shape[0]; end = m['c'] - 1 if m.get('c') else n
    e = {a: eff(g['arms'][a][:end]) for a in ('EX', 'HX', 'Q9')}
    rows.append(dict(pair=m['pair'], task=m['task'], closed=bool(m.get('c')), lost=pu[('HX', m['pair'])] > pu[('Q9', m['pair'])],
        **{'H_' + a: float(e[a].sum()) for a in e}, raw={a: float(np.exp(g['arms'][a][:end, A.TEc]).sum()) for a in e},
        R_mid=R(e['HX'], e['Q9']), R_up=R(e['HX'], 0 * e['Q9']), R_EX=R(e['EX'], e['Q9']), R_rev=R(e['Q9'], e['HX'])))
L = [r for r in rows if r['lost']]; s = lambda k, q=L: round(sum(r[k] for r in q), 2)
out = dict(n=len(rows), n_lost=len(L), sum_lost={k: s(k) for k in ('R_mid', 'R_up', 'R_EX', 'R_rev')}, sum_all={k: s(k, rows) for k in ('R_mid', 'R_up', 'R_EX')},
    cumhaz_all={a: s('H_' + a, rows) for a in ('EX', 'HX', 'Q9')}, raw_all={a: round(sum(r['raw'][a] for r in rows), 2) for a in ('EX', 'HX', 'Q9')},
    n_zero_HX=sum(r['H_HX'] == 0 for r in rows), n_zero_EX=sum(r['H_EX'] == 0 for r in rows), rule='sum over lost <= 11 -> this route alone cannot reverse the deficit', rows=rows)
json.dump(out, open(sys.argv[2], 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1)); print('DONE')
