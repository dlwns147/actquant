"""boundary187.py (CPU): token-exact solved boundary = first token index whose decoded text contains the END of the line at which the running grid has >= 80 % of cells, none false (before </think>).
Verified by reparsing the truncated text. Reports restricted continuation lengths min(tokens from the boundary to </think> or cap, H) for H = 2048..16384, exact vs HX. Writes results/boundary187.json."""
import json, re, sys
import numpy as np
sys.path.insert(0, 'experiments/E-0187/code'); import textfail187 as X
def bound(t, gold):
    hd = gold['header'][1:]; G = {(int(w[0]), a): X.norm(v) for w in gold['rows'] for a, v in zip(hd, w[1:])}; val = {v: a for (h, a), v in G.items()}; vals = sorted(val, key=len, reverse=True)
    cur = {}; pos = 0; th = t.find('</think>')
    for line in t.split('\n'):
        p0 = pos; pos += len(line) + 1
        if th >= 0 and p0 > th: return None
        for s in re.split(r'(?<=[.;])\s|→|->', line):
            hs = set(re.findall(r'\b(?:house|h)\s*#?(\d)\b', s, re.I)); ns = ' ' + X.norm(s) + ' '
            if len(hs) != 1 or X.HYP.search(s): continue
            h = int(next(iter(hs))); by = {}
            for v in vals:
                if ' ' + v + ' ' in ns: by.setdefault(val[v], []).append(v)
            for a, vs in by.items():
                if len(vs) == 1 and (h, a) in G and not re.search(r'\b(left|right|next|between|neighbor)', s, re.I): cur[h, a] = G[h, a] == vs[0]
        if len(cur) >= .8 * len(G) and all(cur.values()): return p0 + len(line)
    return None
P = X.prompts(); TE = X.T.token_to_id('</think>'); out = {}
for a in ('EE', 'HX', 'Q9'):
    for r in map(json.loads, open(X.D + f'E-0187/results/rows_{a}_zebra.jsonl')):
        g = r['gen_ids']; e = bound(r['text'], P[r['id']][1]['gold']); 
        if e is None: continue
        lo, hi = 1, len(g)
        while lo < hi:
            m = (lo + hi) // 2
            if len(X.T.decode(g[:m], skip_special_tokens=False)) >= e: hi = m
            else: lo = m + 1
        tx = X.T.decode(g[:lo], skip_special_tokens=False); ok = bound(tx, P[r['id']][1]['gold']) is not None and '</think>' not in tx
        c = g.index(TE) if TE in g else len(g); out.setdefault(r['id'], {})[a] = dict(t=lo, ok=ok, rem=c - lo, closed=TE in g, n=len(g))
json.dump(out, open('experiments/E-0187/results/boundary187.json', 'w'))
for a in ('EE', 'HX', 'Q9'): v = [o[a] for o in out.values() if a in o]; print(a, 'solved', len(v), 'reparse ok', sum(x['ok'] for x in v), 'median t', np.median([x['t'] for x in v]))
rng = np.random.default_rng(0)
for a in ('HX', 'Q9'):
    I = [i for i, o in out.items() if 'EE' in o and a in o and o['EE']['ok'] and o[a]['ok']]; j = rng.integers(0, len(I), (4000, len(I))); el = [i for i in I if all(500 <= out[i][b]['t'] <= 8000 for b in ('EE', a))]
    print(a, 'pairs', len(I), 'eligible 500-8000', len(el))
    for H in (1024, 2048, 4096, 8192, 99999):
        d = np.array([min(out[i][a]['rem'], H) - min(out[i]['EE']['rem'], H) for i in I], float); m = d[j].mean(1); print(f'  H {H}: excess to </think> {d.mean():+.0f} [{np.percentile(m, 2.5):+.0f}, {np.percentile(m, 97.5):+.0f}] sd {d.std():.0f}; EE mean {np.mean([min(out[i]["EE"]["rem"], H) for i in I]):.0f}')
    d = np.array([out[i][a]['t'] - out[i]['EE']['t'] for i in I]); print('  before boundary', d.mean().round())
