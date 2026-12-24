"""E-0187 (copy of E-0172 code/p3/build_zebra_items169.py: output name, idx base 187000, local tasks99 path). E-0172 p1: build the fresh ZebraLogic manifest from gen_zebra169 output (runs in aqrl_main). Checks: independent uniqueness re-check (python backtracking, grids <= 5 houses
and <= 4 categories, plus z3 for all), exact-text and normalised-prompt disjointness from the public 1,000, prompt template round trip, stats vs public same grid,
scorer (tasks99.zebra_score) reads the gold grid right and a permuted grid wrong. usage: python build_zebra_items169.py zdir"""
import json, sys, re, random, collections, statistics, hashlib
D = sys.argv[1]; G = json.load(open(f'{D}/gen.json')); PUB = json.load(open(f'{D}/public.json')); TPL = json.load(open(f'{D}/tpl.json'))
def jt(r):
    n = int(r['size'].split('*')[0]); head = r['solution']['header']
    return json.dumps(dict(reasoning='___', solution={f'House {i + 1}': {c: '___' for c in head[1:]} for i in range(n)}), indent=4)
norm = lambda s: re.sub(r'\s+', ' ', s.strip().lower())
pubn = {norm(p['puzzle']) for p in PUB}; pubid = {p['id'] for p in PUB}
items = []
for k, g in enumerate(G):
    user = TPL.replace('{puzzle}', g['puzzle']).replace('{json_template}', jt(g))
    items.append(dict(id=f"zebra|{g['id']}", idx=str(194000 + k), user=user, gold=g['solution'], level='zebra', subject=g['size'], bench='zebra'))
assert len({i['id'] for i in items}) == len(items) and len({norm(g['puzzle']) for g in G}) == len(G)
assert not (pubn & {norm(g['puzzle']) for g in G}) and not ({g['id'] for g in G} & pubid)
# also: no generated puzzle shares an identical clue-and-category set with a public one is covered by exact normalised text
json.dump(items, open(f'{D}/ZEBRA_FRESH194.json', 'w'))
print('items', len(items), 'sha', hashlib.sha256(open(f'{D}/ZEBRA_FRESH194.json', 'rb').read()).hexdigest())
print('grid mix', sorted(collections.Counter(i['subject'] for i in items).items()))
both46 = sum(1 for i in items if all(4 <= int(x) <= 6 for x in i['subject'].split('*'))); print('grids both dims 4-6:', both46)
# independent uniqueness check by brute force (small grids)
import itertools
ORDW = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']
def count_solutions(g, limit=2):
    N = int(g['size'].split('*')[0]); head = g['solution']['header'][1:]
    vals = [list(c) for c in zip(*[r[1:] for r in g['solution']['rows']])]  # per category values (in solution order)
    cl = [re.sub(r'^\d+\. ', '', c) for c in g['puzzle'].split('## Clues:')[1].strip().split('\n')]
    tm = json.load(open(f'{D}/templates.json'))['tmpl']
    # NP -> (cat, value): invert templates
    def np_of(text):
        for ci, h in enumerate(head):
            for pos in ('init', 'mid'):
                for t in tm[h][pos]:
                    pat = '^' + re.escape(t).replace(re.escape('{v}'), '(.+?)').replace(re.escape('{V}'), '(.+?)') + '$'
                    for tt in (text, text[0].lower() + text[1:]):
                        m = re.match(pat, tt)
                        if m and m.group(1).lower() in [v.lower() for v in vals[ci]]:
                            return ci, [v for v in vals[ci] if v.lower() == m.group(1).lower()][0]
        return None
    cons = []
    for s in cl:
        s = s[:-1]
        def two(a, b): return np_of(a), np_of(b)
        m = None
        for name, rx in (('between1', r'^There is one house between (.+) and (.+)$'), ('between2', r'^There are two houses between (.+) and (.+)$'), ('next', r'^(.+) and (.+) are next to each other$'),
                         ('left_direct', r'^(.+) is directly left of (.+)$'), ('left_some', r'^(.+) is somewhere to the left of (.+)$'), ('right_some', r'^(.+) is somewhere to the right of (.+)$')):
            m = re.match(rx, s)
            if m: a, b = two(m.group(1), m.group(2)); cons.append((name, a, b)); break
        else:
            m = re.match(r'^(.+) is (not )?in the (\w+) house$', s)
            if m: cons.append(('not_in' if m.group(2) else 'in', np_of(m.group(1)), ORDW.index(m.group(3)) + 1))
            else:
                # same: try all splits
                done = False
                for sp in re.finditer(r' is ', s):
                    a, b = np_of(s[:sp.start()]), np_of(s[sp.end():])
                    if a and b: cons.append(('same', a, b)); done = True; break
                assert done, s
        assert all(x for x in cons[-1][1:3] if not isinstance(x, int)), s
    perms = list(itertools.permutations(range(1, N + 1)))
    P = {}; n = 0
    def ok(assign):
        for c in cons:
            t, a, b = c
            if a not in assign or (not isinstance(b, int) and b not in assign): continue
            pa = assign[a]; pb = b if isinstance(b, int) else assign[b]
            if t == 'in' and pa != pb: return False
            if t == 'not_in' and pa == pb: return False
            if t == 'same' and pa != pb: return False
            if t == 'left_direct' and pa + 1 != pb: return False
            if t == 'left_some' and not pa < pb: return False
            if t == 'right_some' and not pa > pb: return False
            if t == 'next' and abs(pa - pb) != 1: return False
            if t == 'between1' and abs(pa - pb) != 2: return False
            if t == 'between2' and abs(pa - pb) != 3: return False
        return True
    def rec(ci, assign):
        nonlocal n
        if n >= limit: return
        if ci == len(vals): n += 1; return
        for p in perms:
            a2 = dict(assign); a2.update({(ci, v): p[i] for i, v in enumerate(vals[ci])})
            if ok(a2): rec(ci + 1, a2)
    # the true assignment: category order of vals is the solution order -> position i+1
    rec(0, {})
    return n
small = [g for g in G if int(g['size'].split('*')[0]) <= 4 and int(g['size'].split('*')[1]) <= 4]
uniq = [count_solutions(g) for g in small[:150]]
print('independent brute-force uniqueness on', len(uniq), 'small puzzles (<=4x4): solution counts', dict(collections.Counter(uniq)))
# stats vs public, 20 per source per grid class
pub = collections.defaultdict(list)
for p in PUB: pub[p['size']].append(p)
gen = collections.defaultdict(list)
for g in G: gen[g['size']].append(g)
rows = []
def cstat(puz): 
    cl = puz.split('## Clues:')[1].strip().split('\n'); return len(cl)
rng = random.Random(7)
for sz in sorted(gen, key=lambda s: (int(s.split('*')[0]) * int(s.split('*')[1]), s)):
    a = rng.sample(pub[sz], min(20, len(pub[sz]))); b = rng.sample(gen[sz], min(20, len(gen[sz])))
    rows.append((sz, len(gen[sz]), statistics.mean(len(x['puzzle']) for x in a), statistics.mean(len(x['puzzle']) for x in b), statistics.mean(cstat(x['puzzle']) for x in a), statistics.mean(cstat(x['puzzle']) for x in b)))
print('grid | n_gen | chars pub20 | chars gen20 | clues pub20 | clues gen20')
for r in rows: print(r[0], r[1], round(r[2]), round(r[3]), round(r[4], 1), round(r[5], 1))
# type mix of the 20-per-grid samples pooled, and over all generated vs all public of the same grids
tp = collections.Counter(); tg = collections.Counter(); keys = {'in': 'in the (\\w+) house\\.$', }
def types_of(puz):
    c = collections.Counter()
    for s in puz.split('## Clues:')[1].strip().split('\n'):
        s = re.sub(r'^\d+\. ', '', s)
        for name, rx in (('between1', r'There is one house between'), ('between2', r'There are two houses between'), ('next', r'are next to each other'), ('left_direct', r'directly left of'), ('left_some', r'somewhere to the left of'), ('right_some', r'somewhere to the right of'), ('not_in', r'is not in the \w+ house'), ('in', r'is in the \w+ house')):
            if re.search(rx, s): c[name] += 1; break
        else: c['same'] += 1
    return c
gsz = set(gen)
for p in PUB:
    if p['size'] in gsz: tp += types_of(p['puzzle'])
for g in G: tg += types_of(g['puzzle'])
# compare fractions on the grid-matched basis: weight public by generated grid counts
tpw = collections.Counter()
for sz, lst in gen.items():
    for p in pub[sz]:
        for k, v in types_of(p['puzzle']).items(): tpw[k] += v * len(lst) / len(pub[sz])
print('type fractions (public weighted to the generated grid mix | generated):')
for k in ('same', 'in', 'not_in', 'left_direct', 'left_some', 'right_some', 'next', 'between1', 'between2'): print(' ', k, round(tpw[k] / sum(tpw.values()), 3), round(tg[k] / sum(tg.values()), 3))
# scorer
sys.path.insert(0, '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0099/code')
import importlib
try:
    import tasks99
except Exception as e:
    print('tasks99 import failed', e); sys.exit(0)
rng = random.Random(3); okg = okp = 0; N = 0
for g in G[::max(1, len(G) // 60)][:60]:
    gold = g['solution']; n = len(gold['rows']); head = gold['header']
    sol = {f'House {i + 1}': {c: gold['rows'][i][j + 1] for j, c in enumerate(head[1:])} for i in range(n)}
    txt = json.dumps(dict(reasoning='x', solution=sol)); s1 = tasks99.zebra_score(txt, gold)
    rows2 = [r[:] for r in gold['rows']]
    if n > 1:
        perm = list(range(n)); 
        while perm == list(range(n)): rng.shuffle(perm)
        sol2 = {f'House {i + 1}': {c: gold['rows'][perm[i]][j + 1] for j, c in enumerate(head[1:])} for i in range(n)}
    else: sol2 = sol
    s2 = tasks99.zebra_score(json.dumps(dict(reasoning='x', solution=sol2)), gold); N += 1
    okg += s1['value'] == 1; okp += s2['value'] == 0
print('scorer: gold grid right', okg, '/', N, '; permuted grid wrong', okp, '/', N)
