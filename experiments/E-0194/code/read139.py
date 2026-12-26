"""read139.py [test] (host): step 139 (b), written before any grade of CF. Right by 8,192 tokens, natural end, answer included; an item = the mean of its two seeds (CF, CG; PF, QF; AL, QL); paired, 10,000 bootstrap draws over items.
FROZEN (plan.md): THE USER'S SENTENCE HOLDS if CF - PF has its interval above 0; NOT if its upper end < +1.5; else OPEN. All else is told beside it.
test: AL and QL stand in for CF and CG (E-0197's AL - PF must come out: +1.3 [-1.0, 3.7])"""
import json, os, sys, numpy as np
from mk139 import A, R, E, S7, rd, blk, simx
TEST = sys.argv[1:] == ['test']; rg = np.random.default_rng(0); TK = ('math', 'zebra'); TE = 248069; INF = 10 ** 6; J = lambda f: map(json.loads, open(f)); W7 = A + 'E-0197/out/results/'; OD = E + 'results/'
P = {('CF', 0): OD + 'pu_dCF', ('CF', 1): OD + 'pu_dCG', ('PF', 0): W7 + 'pu_PF', ('PF', 1): W7 + 'pu_QF', ('AL', 0): OD + 'pu_d15AL', ('AL', 1): W7 + 'pu_QL'}
if TEST: P['CF', 0], P['CF', 1] = P['AL', 0], P['AL', 1]; print('TEST: CF = AL, CG = QL; no reading of CF')
miss = [f'{f}_{t}.jsonl' for f in P.values() for t in TK if not os.path.exists(f'{f}_{t}.jsonl')]
if miss: sys.exit(f'NOT COMPLETE, nothing is read: {miss}')
X = {(x['meta']['task'], x['group']): x for k in range(7) for x in rd(R + f'bdCF_{k:02d}.json')['rows']}; I = sorted(X); assert len(I) == 410
def load(f):
    o = {(t, u['id']): (u['value'] > 0, u['n_gen'], bool(u['hit_cap'])) for e in ('', '_e35') for t in TK if os.path.exists(f'{f}_{t}{e}.jsonl') for u in J(f'{f}_{t}{e}.jsonl')}; assert set(o) == set(I), (f, len(o)); return np.array([o[k] for k in I], float)
V = {k: load(f) for k, f in P.items()}; end = {k: (v[:, 2] == 0) & (v[:, 1] <= 8192) for k, v in V.items()}; one = {k: 100. * ((V[k][:, 0] > 0) & end[k]) for k in V}; ARM = ('CF', 'PF', 'AL'); PR = (('CF', 'PF'), ('CF', 'AL'), ('AL', 'PF'))
m2 = lambda d, a: (d[a, 0] + d[a, 1]) / 2; Y = {a: m2(one, a) for a in ARM}; N = {a: 50. * (end[a, 0].astype(float) + end[a, 1]) for a in ARM}
def ci(d): return d.mean(), *np.percentile(d[rg.integers(0, len(d), (10000, len(d)))].mean(1), (2.5, 97.5))
q = lambda t: '%+.1f [%.1f, %.1f]' % tuple(t)
def show(nm, j):
    if not j.sum(): print('##', nm, 0); return
    print('##', nm, j.sum(), 'items, maths', T[j].sum(), '| right / ended:', ' | '.join('%s %.1f / %.1f' % (a, Y[a][j].mean(), N[a][j].mean()) for a in ARM))
    for a, b in PR:
        o = [end[a, s] & end[b, s] & j for s in (0, 1)]; h = lambda c: sum(int((one[c, s][o[s]] > 0).sum()) for s in (0, 1)); print(f'   {a} - {b} {q(ci((Y[a] - Y[b])[j]))} | ended {q(ci((N[a] - N[b])[j]))} | texts where both ended {sum(x.sum() for x in o)}: right {h(a)} / {h(b)}' + (' (few items: no conclusion)' if j.sum() < 30 else ''))
T = np.array([k[0] == 'math' for k in I]); al = np.ones(410, bool); main = ci(Y['CF'] - Y['PF'])
if not TEST: print('FROZEN 139 (b), CF - PF', q(main) + ':', "THE USER'S SENTENCE HOLDS" if main[1] > 0 else 'NOT' if main[2] < 1.5 else 'OPEN')
else: print('test value, two seeds', q(main))
show('all', al)
for s in (0, 1): print(f'   seed {s + 1}:', ' | '.join(f'{a} - {b} {q(ci(one[a, s] - one[b, s]))}' for a, b in PR))
show('maths', T); show('puzzles', ~T)
W = [{(r['meta']['task'], r['group']): r for r in J(E + f'ref130_{k}.jsonl')} for k in (1, 2)]; assert all(set(w) == set(I) for w in W); whole = lambda r: len(r['gen']) if r['stopped'] and TE in r['gen'] else INF; B = np.array([max(whole(w[k]) for w in W) for k in I]); print("\nBy the original's whole text, later of its two runs (as split133.py)")
for nm, lo, hi in (('by 4,096', 0, 4096), ('4,096-8,192', 4096, 8192), ('8,192-16,384', 8192, 16384), ('not in 16,384', 16384, 10 ** 7)): show(nm, (lo < B) & (B <= hi))
p = np.array([len(X[k]['prompt_ids']) for k in I]); m = np.array([X[k]['meta']['blk'][1] for k in I]); g = np.array([blk(x) for x in p]) > m; print('\nPrompt longer than m blocks (PF reads and stores part of the prompt at 2 bit from the start), apart'); show('prompt blocks > m', g); show('prompt inside m', ~g)
FL = np.array([next(n for n, v in simx(X[k], 6912 + 128).items() if v[1]) for k in I]); early = [V['CF', s][:, 1] + p - 1 < FL for s in (0, 1)]; early = [e & end['CF', s] for s, e in enumerate(early)]
print("\nBy whether CF's text ended before its own first lowering. TOLD BESIDE, NOT A VERDICT: the split is made by CF's own outcome (short texts are mostly right ones), so CF - PF and CF - AL inside a group are tilted in favour of CF among the early ones and against it among the others")
show('ended before it in both seeds', early[0] & early[1]); show('in one seed', early[0] ^ early[1]); show('reached it in both seeds', ~early[0] & ~early[1])
for nm, e in (('ended before it', early), ('reached it', [~x for x in early])):      # texts, not items; items drawn whole
    c = e[0].astype(float) + e[1]; z = lambda a, b: sum((one[a, s] - one[b, s]) * e[s] for s in (0, 1)); ix = rg.integers(0, 410, (10000, 410))
    print(f'   texts that {nm}: {int(c.sum())} (seeds {e[0].sum()}, {e[1].sum()}) |', ' | '.join(f'{a} - {b} {q((z(a, b).sum() / c.sum(), *np.percentile(z(a, b)[ix].sum(1) / c[ix].sum(1), (2.5, 97.5))))}, share of the whole difference {z(a, b).sum() / 820:+.2f} points' for a, b in PR))
def slim(f):
    for l in open(f): i, e = l.index('"st": ['), l.rindex('"stopped"'); r = json.loads(l[:i] + l[e:]); yield r['group'], r['gen']
print("\nCF against AL up to the item's first lowering (own natural runs; the same kind of card and batch only)"); tot = [0, 0]; al_ = lambda n, k: E + f'd15AL_{k:02d}.jsonl' if n == 'CF' else A + f'E-0197/out/QL_{k:02d}.jsonl'; fl = {k[1]: f - x for k, f, x in zip(I, FL, p)}
for n, k in [('CF', 0), ('CF', 2)] + [('CG', k) for k in range(7)]:
    f = al_(n, k) if TEST else E + f'd{n}_{k:02d}.jsonl'; h = al_(n, k); c = [rd(z + '.info.json') for z in (f, h)]; a, b = dict(slim(f)), dict(slim(h)); assert set(a) == set(b); bad = {}
    for i in a:
        u, v = a[i][:fl[i]], b[i][:fl[i]]
        if u != v: bad[i] = next((t for t, (x, y) in enumerate(zip(u, v)) if x != y), min(len(u), len(v)))
    tot[0] += len(a) - len(bad); tot[1] += len(a); same = (c[0]['gpu'], c[0]['MF']) == (c[1]['gpu'], c[1]['MF']); print(f'   d{n}_{k:02d}: identical {len(a) - len(bad)} of {len(a)}, card {c[0]["gpu"]} / {c[1]["gpu"]}, batch {c[0]["MF"]} / {c[1]["MF"]}' + ('' if same else '  NOT THE SAME CARD OR BATCH') + (f'; first differing token {bad}' if bad else ''))
print('   all:', *tot, 'PASS' if tot[0] == tot[1] else 'NOT IDENTICAL: look at the cards first, then at the driver'); print('END')
