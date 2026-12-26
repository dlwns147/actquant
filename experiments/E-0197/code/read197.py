"""read197.py (host): E-0197, written before any output. PF, PE (static, by block) against AL (lowered when full), AS (all signed 2 bit), AP (last layers 3 bit) of E-0194 step 115; right by 8,192 tokens, answer included, natural and with the enforced end at 7,392; paired, 10,000 bootstrap draws"""
import json, os, glob, numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; O = A + 'E-0194/b/results/'; W = A + 'E-0197/out/results/'; TK = ('math', 'zebra'); rg = np.random.default_rng(0); LOW = 6912      # cached tokens at AL's first lowering: 52 blocks at 3 bit fit (partner p3)
S = {x['group']: x for f in glob.glob(A + 'E-0197/specs/PF_0?.json') for x in json.load(open(f))['rows']}; I = sorted((x['meta']['task'], g) for g, x in S.items()); assert len(I) == 410
F = json.load(open(O + 'd115_forced.json'))['forced'] | json.load(open(O + 'd115c_forced.json'))['forced']; N = {}
assert os.path.exists(W + 'forced_AL.json'), 'AL is not forced again yet: no enforced comparison'
for a in ('PF', 'PE', 'AL'):      # AL: forced again under the replay rule of partner p1
    f = W + f'forced_{a}.json'
    if os.path.exists(f): z = json.load(open(f))['forced']; assert a != 'AL' or set(z[a]) == set(F[a]), 'other forced texts'; F |= z
ARM = [a for a in ('AL', 'PF', 'PE', 'AS', 'AP') if a in F]
for a in ARM:
    y = {}
    for t in TK:
        for e in ('', '_e35'):
            f = (W + f'pu_{a}_{t}{e}.jsonl') if a[0] == 'P' else (O + f'pu_d15{a}_{t}{e}.jsonl')
            if os.path.exists(f): y |= {(t, u['id']): (100. * (u['value'] > 0 and u['n_gen'] <= 8192 and not u['hit_cap']), 100. * bool(u['hit_cap']), u['n_gen']) for u in map(json.loads, open(f))}
    N[a] = {k: (*y[k][:2], F[a].get(k[0] + '|' + k[1], y[k][0]), 100. * (k[0] + '|' + k[1] in F[a]), y[k][0] * (len(S[k[1]]['prompt_ids']) + y[k][2] < LOW)) for k in I}
def ci(d): m = d[rg.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, (2.5, 97.5))
q = lambda t: '%+.1f [%.1f, %.1f]' % t
def disc(a, b, V):
    """partner p4: E right before AL's first lowering, L right later, 0 wrong. Extra right answers = pairs where only one is right, put to the time the winner ended; both right at other times is timing only"""
    for nm, c in (('natural', 0), ('enforced', 2)):
        s = {x: np.where(V[x][:, c] > 0, np.where(V[x][:, 4] > 0, 2, 1), 0) for x in (a, b)}; T = [[int(((s[a] == i) & (s[b] == j)).sum()) for j in (2, 1, 0)] for i in (2, 1, 0)]; g = lambda k: 100. * ((s[a] == k) & (s[b] == 0)) - 100. * ((s[b] == k) & (s[a] == 0))
        print(f'   {a} - {b} {nm}: rows {a} E L 0, columns {b} E L 0 {T} | extra right, winner early {q(ci(g(2)))}, winner late {q(ci(g(1)))} | both right, {a} early {b} late {T[0][1]}, reverse {T[1][0]}')
H = {k: len(S[k[1]]['meta']['gold']['rows']) if k[0] == 'zebra' else 0 for k in I}; Z = {}
for nm, J in (('all', I), ('maths', [k for k in I if k[0] == 'math']), ('puzzles', [k for k in I if k[0] == 'zebra']), ('5-6 houses', [k for k in I if H[k] >= 5])):
    V = {a: np.array([N[a][k] for k in J]) for a in ARM}; print('##', nm, len(J), '| natural / not ended / enforced / forced:', ' | '.join('%s %.1f / %.1f / %.1f / %.1f' % (a, *V[a].mean(0)[:4]) for a in ARM)); print('   right and over before AL lowers anything (number):', ' | '.join('%s %d' % (a, V[a][:, 4].sum() / 100) for a in ARM))
    for a, b in (('AL', 'PF'), ('AL', 'PE'), ('PF', 'AS'), ('PE', 'AS'), ('PF', 'PE'), ('PF', 'AP')):
        if a in V and b in V: Z[nm, a, b] = z = [ci(V[a][:, c] - V[b][:, c]) for c in (0, 2)]; e = V[a][:, 4] - V[b][:, 4]; print(f'   {a} - {b} right before {q(ci(e))} | right after, natural {q(ci(V[a][:, 0] - V[b][:, 0] - e))}, enforced {q(ci(V[a][:, 2] - V[b][:, 2] - e))}'); disc(a, b, V); print(f'   {a} - {b} natural {q(z[0])} | enforced {q(z[1])}')
if 'PF' in ARM and 'PE' in ARM:
    e = [Z['all', 'AL', b][1] for b in ('PF', 'PE')]; print('VERDICT enforced:', 'DYNAMIC BEATS BOTH' if all(x[0] >= 3 and x[1] > 0 for x in e) else 'NOT SHOWN' if any(x[2] < 3 for x in e) else 'OPEN')
print('END')
