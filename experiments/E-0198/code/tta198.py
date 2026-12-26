"""tta198.py (host, POST HOC, no GPU; review 1226-2145): tokens to the finished answer, censored at 8,192, natural, two seeds, 245 items. Paired by item and seed; mean of min(tokens, 8,192) (restricted mean, no assumption on what follows the cap) and, where both finished, the difference. Finished = closed answer, right or wrong (98 to 100 % right)"""
s = open('readn.py').read(); exec(s[:s.index("L = []\n")]); s = s[s.index("L = []\n"):s.index("for n, j in (('MAIN: ")]; exec(s); Y = {}
for a in V:
    y = {}
    for t in ('math', 'zebra'):
        f = (O + f'pu_d15AL_{t}.jsonl') if a == 'AL' else ((N if a[0] == 'N' else W) + f'pu_{a}_{t}.jsonl'); y |= {(t, u['id']): 8192 if u['hit_cap'] else min(u['n_gen'], 8192) for u in map(json.loads, open(f))}
    Y[a] = np.array([y[k] for k in I], float)
for nm, j in (('answered by 8,192: 155', m), ('8K-16K: 90', ~m), ('all 245', m | ~m)):
    print('##', nm, '| mean tokens, censored:', *('%s %.0f' % (n, (Y[p] + Y[r])[j].mean() / 2) for n, p, r in (('4 bit', 'N4a', 'N4b'), ('lowered', 'AL', 'QL'), ('prefix', 'PF', 'QF'))))
    for n, P in (('lowered - 4 bit', (('AL', 'N4a'), ('QL', 'N4b'))), ('prefix - lowered', (('PF', 'AL'), ('QF', 'QL'))), ('prefix - 4 bit', (('PF', 'N4a'), ('QF', 'N4b')))):
        d = sum(Y[x] - Y[y] for x, y in P) / 2; b2 = np.concatenate([(Y[x] - Y[y])[j & (Y[x] < 8192) & (Y[y] < 8192)] for x, y in P]); print('  ', n, 'tokens %+.0f [%+.0f, %+.0f]' % ci(d[j]), '| both finished: %d pairs, median %+.0f' % (len(b2), np.median(b2)))
