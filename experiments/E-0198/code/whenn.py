"""whenn.py (host, POST HOC, after readn.py was read): from which token does KV 4 bit pull ahead of lowered-when-full (AL, QL)? right and closed by n tokens; AL's KV is 3 bit until its first lowering, so a lead before that point is 3 -> 4 bit, after it the lowering (or its delayed effect)"""
s = open('readn.py').read(); exec(s[:s.index("L = []\n")])
s2 = s[s.index("L = []\n"):s.index("for n, j in (('MAIN: ")]; exec(s2)
import sys; sys.path.append('.')
sys.path.append('../../E-0197/code'); sys.path.append('../../E-0194/code'); import mk115b as B
PL = {x['group']: len(x['prompt_ids']) for f in glob.glob(A + 'E-0198/specs/N4a_?.json') for x in json.load(open(f))['rows']}
def first(p):
    F = B.sim('LzO', 6997856, p, p + 8192, 60245344); return next((n - p for n in range(p + 1, p + 8193) if F[n][1] > 0), 10 ** 6)
lo = np.array([first(PL[k[1]]) for k in I]); print('tokens generated before the first lowering: min median max', lo.min(), np.median(lo), lo.max())
Y = {}
for a in ('AL', 'QL', 'N4a', 'N4b', 'PF', 'QF'):
    y = {}
    for t in ('math', 'zebra'):
        f = (O + f'pu_d15AL_{t}.jsonl') if a == 'AL' else ((N if a[0] == 'N' else W) + f'pu_{a}_{t}.jsonl')
        y |= {(t, u['id']): (u['value'] > 0, u['n_gen'] if not u['hit_cap'] else 10 ** 6) for u in map(json.loads, open(f))}
    Y[a] = np.array([y[k] for k in I], float)
R = lambda a, n: 100. * ((Y[a][:, 1] <= n) & ((Y[a][:, 0] > 0) if n is not None else True))
for nm, j in (('MAIN 155', m), ('8K-16K 90', ~m), ('all 245', m | ~m)):
    print('##', nm)
    for n in (2048, 3072, 4096, 5120, 6144, 7168, 8192):
        d = (R('N4a', n) - R('AL', n) + R('N4b', n) - R('QL', n)) / 2; e = (R('N4a', n) - R('PF', n) + R('N4b', n) - R('QF', n)) / 2; print(n, '4 bit %.1f' % ((R('N4a', n) + R('N4b', n)) / 2)[j].mean(), '| - lowered', q(ci(d[j])), '| - prefix', q(ci(e[j])), '| items already lowered by then %.0f %%' % (100 * (lo[j] <= n).mean()))
    c = [(Y[x][j, 1] <= 8192) & (Y[y][j, 1] <= 8192) for x, y in (('N4a', 'AL'), ('N4b', 'QL'))]; print('both closed:', [int(x.sum()) for x in c], 'right among them 4 bit / lowered', [(round(100 * Y[x][j, 0][cc].mean(), 1), round(100 * Y[y][j, 0][cc].mean(), 1)) for (x, y), cc in zip((('N4a', 'AL'), ('N4b', 'QL')), c)])
    u = np.concatenate([(R('N4a', 8192) > R('AL', 8192))[j], (R('N4b', 8192) > R('QL', 8192))[j]]); v = np.concatenate([(R('N4a', 8192) < R('AL', 8192))[j], (R('N4b', 8192) < R('QL', 8192))[j]]); print('discordant: only 4 bit', int(u.sum()), 'only lowered', int(v.sum()), '| seed-to-seed discordant within 4 bit', int((R('N4a', 8192) != R('N4b', 8192))[j].sum()), 'within lowered', int((R('AL', 8192) != R('QL', 8192))[j].sum()))
