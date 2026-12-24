"""E-0194 (id prefix e194; copy of E-0187) (copy of E-0172 code/p3/gen_zebra169.py, id prefix e187 only). E-0169 p3: fresh ZebraLogic instances (public 1,000 grid_mode test all used or scored). Generator follows the public clue grammar mined by mine_zebra169.py:
N houses x M categories (Name first, others random of the 24 other headers, values random subset of the 6-value pool), 9 clue types (in, not_in, same, left_direct,
left_some, right_some, next, between1, between2), clues drawn from the true facts by the public type mix of the grid, added until z3 proves a unique solution, then
minimised (drop any clue whose removal keeps uniqueness, random order).
usage: python gen_zebra169.py templates.json mix.json out.json seed   (z3 in the vllm venv)   mix.json = {"grid": count}"""
import json, random, sys, itertools, collections, hashlib
import z3
TM = json.load(open(sys.argv[1])); MIX = json.load(open(sys.argv[2])); OUT = sys.argv[3]; SEED = int(sys.argv[4])
ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']
HEADS = [h for h in TM['pool'] if h != 'Name']
# type weights per grid class from the public stats
import os
MULT = json.loads(os.environ.get('E169_MULT', '{}'))  # type-weight multipliers (tuned so the minimised mix matches the public mix)
def tw(sz):
    c = TM['stats'][sz]['types']; N = int(sz.split('*')[0])
    return {k: (c.get(k, 0) + 0.5) * MULT.get(k, 1.0) for k in ('in', 'not_in', 'same', 'left_direct', 'left_some', 'right_some', 'next', 'between1', 'between2') if not (k == 'between1' and N < 3) and not (k == 'between2' and N < 4)}
def sample_np(rng, h, v, pos):
    d = TM['tmpl'][h]; c = d.get(pos + '|' + v) or d.get(pos)
    ks = list(c); t = rng.choices(ks, [c[k] for k in ks])[0]
    out = t.replace('{v}', v).replace('{V}', v.capitalize())
    if pos == 'init': out = out[0].upper() + out[1:]
    return out
def solve_unique(N, cats, clues, sol):
    """clues: list of tuples; returns True if the only solution is sol"""
    s = z3.Solver(); X = {}
    for ci, c in enumerate(cats):
        for v in c: X[(ci, v)] = z3.Int(f'x_{ci}_{v}'); s.add(X[(ci, v)] >= 1, X[(ci, v)] <= N)
        s.add(z3.Distinct(*[X[(ci, v)] for v in c]))
    for cl in clues:
        t = cl[0]
        if t == 'in': s.add(X[cl[1]] == cl[2])
        elif t == 'not_in': s.add(X[cl[1]] != cl[2])
        elif t == 'same': s.add(X[cl[1]] == X[cl[2]])
        elif t == 'left_direct': s.add(X[cl[1]] + 1 == X[cl[2]])
        elif t == 'left_some': s.add(X[cl[1]] < X[cl[2]])
        elif t == 'right_some': s.add(X[cl[1]] > X[cl[2]])
        elif t == 'next': s.add(z3.Or(X[cl[1]] + 1 == X[cl[2]], X[cl[2]] + 1 == X[cl[1]]))
        elif t == 'between1': s.add(z3.Or(X[cl[1]] + 2 == X[cl[2]], X[cl[2]] + 2 == X[cl[1]]))
        elif t == 'between2': s.add(z3.Or(X[cl[1]] + 3 == X[cl[2]], X[cl[2]] + 3 == X[cl[1]]))
    s.add(z3.Or(*[X[k] != sol[k] for k in X]))
    return s.check() == z3.unsat
def draw_clue(rng, t, items, pos, N):
    """items: list of (ci, v). returns clue tuple or None"""
    if t in ('in', 'not_in'):
        a = rng.choice(items)
        if t == 'in': return ('in', a, pos[a])
        ks = [k for k in range(1, N + 1) if k != pos[a]]; return ('not_in', a, rng.choice(ks)) if ks else None
    if t == 'same':
        a, b = rng.sample(items, 2)
        return ('same', a, b) if a[0] != b[0] and pos[a] == pos[b] else None
    a, b = rng.sample(items, 2); d = pos[b] - pos[a]
    if t == 'left_direct': return ('left_direct', a, b) if d == 1 else None
    if t == 'left_some': return ('left_some', a, b) if d > 0 else None
    if t == 'right_some': return ('right_some', a, b) if d < 0 else None
    if t == 'next': return ('next', a, b) if abs(d) == 1 else None
    if t == 'between1': return ('between1', a, b) if abs(d) == 2 else None
    if t == 'between2': return ('between2', a, b) if abs(d) == 3 else None
def true_clue(rng, t, items, pos, N, tries=4000):
    for _ in range(tries):
        c = draw_clue(rng, t, items, pos, N)
        if c: return c
def make(rng, N, M):
    heads = ['Name'] + rng.sample(HEADS, M - 1)
    cats = [rng.sample(TM['pool'][h], N) for h in heads]  # value order = house order of the solution
    pos = {(ci, v): i + 1 for ci, c in enumerate(cats) for i, v in enumerate(c)}
    items = list(pos)
    sol = dict(pos); W = tw(f'{N}*{M}')
    cl = []; seen = set()
    types = list(W)
    # add clues until unique (check from a lower bound on count to save time)
    while True:
        t = rng.choices(types, [W[k] for k in types])[0]; c = true_clue(rng, t, items, pos, N)
        key = (c[0], c[1], c[2]) if c else None
        if c is None or key in seen or (c[0] in ('same', 'next', 'between1', 'between2') and (c[0], c[2], c[1]) in seen): continue
        seen.add(key); cl.append(c)
        if len(cl) >= max(1, TM['stats'][f'{N}*{M}']['lo'] // 2) and solve_unique(N, cats, cl, sol): break
    # minimise
    order = list(range(len(cl))); rng.shuffle(order); keep = list(cl)
    for i in order:
        trial = [c for c in keep if c is not cl[i]]
        if trial and solve_unique(N, cats, trial, sol): keep = trial
        elif not trial: pass
    return heads, cats, keep, pos
def render(rng, N, heads, cats, clues):
    L = [f'There are {N} houses, numbered 1 to {N} from left to right, as seen from across the street. Each house is occupied by a different person. Each house has a unique attribute for each of the following characteristics:']
    for h, c in zip(heads, cats): L.append(f" - {TM['intro'][h]}: " + ', '.join(f'`{v}`' for v in c))
    L += ['', '## Clues:']
    rng.shuffle(clues); lines = []
    NP = lambda a, pos_: sample_np(rng, heads[a[0]], a[1], pos_)
    for i, c in enumerate(clues, 1):
        t = c[0]
        if t == 'in': s = f'{NP(c[1], "init")} is in the {ORD[c[2] - 1]} house.'
        elif t == 'not_in': s = f'{NP(c[1], "init")} is not in the {ORD[c[2] - 1]} house.'
        elif t == 'same': s = f'{NP(c[1], "init")} is {NP(c[2], "mid")}.'
        elif t == 'left_direct': s = f'{NP(c[1], "init")} is directly left of {NP(c[2], "mid")}.'
        elif t == 'left_some': s = f'{NP(c[1], "init")} is somewhere to the left of {NP(c[2], "mid")}.'
        elif t == 'right_some': s = f'{NP(c[1], "init")} is somewhere to the right of {NP(c[2], "mid")}.'
        elif t == 'next': s = f'{NP(c[1], "init")} and {NP(c[2], "mid")} are next to each other.'
        elif t == 'between1': s = f'There is one house between {NP(c[1], "mid")} and {NP(c[2], "mid")}.'
        elif t == 'between2': s = f'There are two houses between {NP(c[1], "mid")} and {NP(c[2], "mid")}.'
        lines.append(f'{i}. {s}')
    return '\n'.join(L + lines)
if __name__ == '__main__':
    rng = random.Random(SEED); res = []; k = 0
    grids = [g for g, n in sorted(MIX.items()) for _ in range(n)]
    for g in grids:
        N, M = map(int, g.split('*')); r2 = random.Random(f'{SEED}|{g}|{k}')
        heads, cats, clues, pos = make(r2, N, M)
        puzzle = render(r2, N, heads, cats, list(clues))
        rows = [[str(i + 1)] + [c[i] for c in cats] for i in range(N)]
        res.append(dict(id=f'e194-{N}x{M}-{k}', size=g, puzzle=puzzle, solution=dict(header=['House'] + heads, rows=rows), n_clues=len(clues), types=dict(collections.Counter(c[0] for c in clues))))
        k += 1
    json.dump(res, open(OUT, 'w')); print('generated', len(res), 'sha', hashlib.sha256(json.dumps(res, sort_keys=True).encode()).hexdigest()[:16])
