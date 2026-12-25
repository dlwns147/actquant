"""E-0195 step 0, no GPU: what the qtopics records already say about texts continued from a cut (arm Z, 4-bit KV, no budget) against the recorded uninterrupted 4-bit texts (REC).
 A  time course: share of the cut texts still thinking k tokens after the cut, Z - REC (question bootstrap); B  bias of the selection rule (texts that finish within 128 tokens after the cut are left out of the branch and count as finished in every arm);
 C  the first tokens after the cut, where both read the SAME text: entropy, log p of </think>, log p of the token (after the penalty), Z minus REC.
usage: restart0.py REC_DIR"""
import json, sys, glob, numpy as np
O = sys.argv[1]; TE = 248069; C = 32768; REC = {}; rng = np.random.default_rng(0)
def load(p):
    for f in sorted(glob.glob(f'{O}/{p}.jsonl')):
        for l in open(f): yield json.loads(l)
for s, p in ((1, 'kn_c?'), (2, 'kk_e?')):
    for r in load(p): REC[s, r['meta']['unit']] = (r['gen'][:C], r['st'], r['meta'])
print('recorded texts', len(REC), {t: sum(v[2]['task'] == t for v in REC.values()) for t in {v[2]['task'] for v in REC.values()}})
end = lambda g: g.index(TE) if TE in g else C
def ci(v, U):      # v per text, U question of each text; mean over texts, questions resampled
    V = {}; [V.setdefault(u, []).append(x) for u, x in zip(U, v)]; k = sorted(V); a = np.array([sum(V[u]) for u in k]); n = np.array([len(V[u]) for u in k]); ix = rng.integers(0, len(k), (4000, len(k))); b = a[ix].sum(1) / n[ix].sum(1); return f'{np.mean(v):+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]'
for name, p, E in (('step 1, cut at 17,920', 'dy_b[0-9][0-9]', 17920), ('step 2, cut at 20,992', 'dy_e[0-9][0-9]', 20992), ('science and code', 'dy_c[0-9][0-9]', None)):
    Z = {}
    for r in load(p):
        m = r['meta']
        if m['arm'][-1] == 'Z': Z[m.get('seed_no', 1), m['unit']] = r
    K = [k for k in Z if k in REC and end(REC[k][0]) >= Z[k]['meta']['cut']]; U = [k[1] for k in K]; print(f'\n== {name}: Z texts {len(Z)}, still thinking at the cut {len(K)}, no record', sum(k not in REC for k in Z))
    if not K: continue
    ez = {k: (Z[k]['gen'].index(TE) if TE in Z[k]['gen'] else C) for k in K}; er = {k: end(REC[k][0]) - Z[k]['meta']['cut'] if TE in REC[k][0] else C for k in K}
    for q in (128, 256, 512, 1024, 2048, 4096, 6144, 8192, 11000, C - 1): print(f'  thinking ended within {q:5d} tokens of the cut: Z {100 * np.mean([ez[k] < q for k in K]):5.1f} %, REC {100 * np.mean([er[k] < q for k in K]):5.1f} %, difference', ci([100. * ((ez[k] < q) - (er[k] < q)) for k in K], U))
    if E: out = [k for k, v in REC.items() if v[2]['task'] == 'math5' and k not in Z and k[1] not in ('mt63_138', 'mt63_226') and end(v[0]) + Z[K[0]]['meta']['pre'] * 0 + v[2]['L'] >= E]; print('  B: left out though thinking at the cut (finished within 128 tokens after it):', len(out), '-> credit to Z of about', round(100 * len(out) * np.mean([ez[k] >= C for k in K]) / 256, 2), 'points of 256 texts')
    D = {n: [] for n in ('entropy', 'log p </think>', 'log p token', 'n')}; first = []
    for k in K:
        c = Z[k]['meta']['cut']; a, b = Z[k]['gen'], REC[k][0][c:]; n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
        first.append(n)
        if n == 0: continue      # st[j] = the distribution of generated token j + 1, read after token j; same text for j < n
        x, y = np.array(Z[k]['st'][:n]), np.array(REC[k][1][c:c + n]); 
        if len(x) != len(y): continue
        d = x - y; tok = d[:-1, 0] if n > 1 else np.zeros(1); D['entropy'].append(d[:, 3].mean()); D['log p </think>'].append(d[:, 1].mean()); D['log p token'].append(tok.mean()); D['n'].append(k[1])
    print('  C: common tokens after the cut, median / mean / texts with none', np.median(first), round(np.mean(first), 1), sum(f == 0 for f in first))
    for n in ('entropy', 'log p </think>', 'log p token'): print(f'     {n:15s} Z - REC, mean of a text:', ci(D[n], D['n']), '| absolute', round(float(np.mean(np.abs(D[n]))), 4))
print('END')
