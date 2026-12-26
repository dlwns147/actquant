"""grade139.py end | grade | test  CF|CG (container, CPU is enough; end also on the host): step 139 (b), 410 hard items, natural end, cap 8,192. Refuses until all 7 parts = 410 items are on file. No score printed
end: a text that stopped inside the thinking gets </think> in place of its end token and goes on (end rule of every arm) -> E-0191/specs/e35_dARM_i.json, batch size (padded with copies, '#pad') and kind of card of its own natural run, as mk197.py; prints the card. Run them with run139.sh before grade
grade: ledger of every part against mk139.sim, then results/pu_dARM_{math,zebra}.jsonl by score169.py (text built as final194.grade)
test: PF graded again by this code into a temporary folder against E-0197's own grades"""
import os, sys, json, glob, subprocess, collections, tempfile
from mk139 import A, R, E, CAP, rd
import mk139
w, a = sys.argv[1:3]; TE = 248069; assert (w in ('end', 'grade') and a in ('CF', 'CG')) or (w, a) == ('test', 'PF'), __doc__
T7 = w == 'test'; O = A + 'E-0197/out/' if T7 else E; out_ = tempfile.mkdtemp() + '/' if T7 else E + 'results/'; N = a if T7 else 'd' + a; spec = lambda n: A + f'E-0197/specs/{n}.json' if T7 else R + ('' if n[0] == 'e' else 'b') + n + '.json'
def slim(f):
    for l in open(f): i, e = l.index('"st": ['), l.rindex('"stopped"'); yield json.loads(l[:i] + l[e:])
parts = [f'{N}_{k:02d}' for k in range(7)]; miss = [n for n in parts if not (os.path.exists(O + n + '.jsonl.info.json') and os.path.exists(O + n + '.jsonl.j107.npz') and (T7 or os.path.getmtime(O + n + '.jsonl.j107.npz') > os.path.getmtime(spec(n))))]
if miss: sys.exit(f'NOT COMPLETE, nothing is graded: {miss}')
X, G, C = {}, {}, {}
for n in parts:
    d = rd(spec(n)); r = {q['group']: q for q in slim(O + n + '.jsonl')}; S = {x['group']: x for x in d['rows']}; assert set(r) == set(S) and not set(r) & set(G), n; c = (rd(O + n + '.jsonl.info.json')['gpu'], len(S))
    for g in S: assert r[g]['seed'] == S[g]['seed'] and r[g]['prompt_ids'] == S[g]['prompt_ids'] and (r[g]['stopped'] or len(r[g]['gen']) == CAP), (n, g); C[g] = c
    X |= S; G |= r
assert len(G) == 410, len(G); inside = {g for g, r in G.items() if r['stopped'] and TE not in r['gen']}
if w == 'end':
    V = collections.defaultdict(list); c = 0; print(a, 'ended inside the thinking', len(inside), 'of 410')
    for g in sorted(inside): h = list(G[g]['gen']); assert h[-1] in (248044, 248046), h[-1]; h[-1] = TE; V[C[g]].append(dict(X[g], rid=X[g]['rid'] + 'e', hist=h, t_b=len(h)))
    for (gpu, mf), v in sorted(V.items()):
        for i in range(k := -(-len(v) // mf)): q = v[i::k]; q += [dict(q[z % len(q)], rid=q[z % len(q)]['rid'] + f'#pad{z}') for z in range(mf - len(q))]; json.dump(dict(mk139.HEAD, rows=q), open(R + f'e35_{N}_{c}.json', 'w')); print(f'e35_{N}_{c}', len(q), 'rows, card', gpu); c += 1
    sys.exit()
if not T7:
    import numpy as np
    for n in parts: mk139.check({u: v for u, v in np.load(O + n + '.jsonl.j107.npz').items()}, rd(spec(n))['rows']); print(n, 'ledger and 2-bit blocks equal the formula at every token PASS', flush=True)
Z = {}
for f in glob.glob((A + 'E-0197/specs/' if T7 else R) + f'e35_{N}_[0-9]*.json'):
    n = os.path.basename(f)[:-5]
    if not os.path.exists(O + n + '.jsonl.info.json'): sys.exit(f'end rule not run: {n}')
    Z |= {q['group']: q for q in slim(O + n + '.jsonl') if '#pad' not in q['rid']}
if set(Z) != inside: sys.exit(f'end rule: {len(Z)} continued, {len(inside)} needed; run "end" and its specs first')
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(A + 'models/q35_4b_w4awqclipstd_bf16'); W = collections.defaultdict(list)
for g0, r in sorted(G.items()):
    q = r
    if g0 in Z: q = Z[g0]; t = len(r['gen']); assert q['gen'][:t - 1] == r['gen'][:t - 1] and q['gen'][t - 1] == TE and q['seed'] == r['seed'], g0
    g, m = q['gen'], r['meta']; W[m['task']].append(dict(model='hybrid', bench=m['task'], task=m['task'], arm=N, seed=r['seed'], id=g0, idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not q['stopped'], prompt_len=0, n_tokens=len(g), n_gen=len(g), text=T.decode(g, skip_special_tokens=False)))
for t, x in W.items():
    p = out_ + f'rows_{N}_{t}.jsonl'; open(p, 'w').writelines(json.dumps(y) + '\n' for y in x); subprocess.run([sys.executable, A + 'E-0169/p3/score169.py', p, '--task', t, '--out', out_ + f'pu_{N}_{t}.jsonl'], check=True, stdout=subprocess.DEVNULL)
print('graded', a, len(G), 'with end rule', len(Z))
if T7:
    u = lambda d: {(t, y['id']): (y['value'], y['n_gen'], bool(y['hit_cap'])) for t in W for y in map(json.loads, open(d + f'pu_{N}_{t}.jsonl'))}; x, y = u(out_), u(O + 'results/'); d = sum(x[k] != y.get(k) for k in x); print('TEST', len(x), len(y), 'different', d, 'PASS' if d == 0 and set(x) == set(y) else 'FAIL')
