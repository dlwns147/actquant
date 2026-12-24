"""chk70.py: step 70 checks. tokens of the runs of run194c70.sh against each other; first differing token per row. 'must' = bit equality is required; z may part from bA by rounding (its state error is in zs's log)"""
import json, os
A = '/SSD/actquant_rloop' if os.path.exists('/SSD/actquant_rloop') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop'; D = A + '/E-0191/out/f/t70_c'
rd = lambda n: {r['group']: r['gen'] for r in map(json.loads, open(D + n + '.jsonl'))}
for a, b, must in (('zs', 'bA', 1), ('z', 'bA', 0), ('p', 'bN', 1), ('p1', 'bN', 1), ('r1', 'r', 1), ('m0', 'zs', 1), ('m1', 'p', 1), ('m2', 'r', 1), ('r', 'bN', 0), ('r', 'bA', 0)):
    if not all(os.path.exists(D + x + '.jsonl') for x in (a, b)): print(a, b, 'not in'); continue
    X, Y = rd(a), rd(b); f = [next((i for i, (p, q) in enumerate(zip(X[k], Y[k])) if p != q), None if len(X[k]) == len(Y[k]) else min(len(X[k]), len(Y[k]))) for k in sorted(X)]; eq = set(X) == set(Y) and len(X) == 8 and all(i is None for i in f)
    print(f"{a} = {b}: {eq}{'' if eq or not must else '   <-- MUST BE EQUAL'}; first differing token by row {f}")
L = A + '/E-0191/logs/f_t70_c'
for x in ('k', 'zs', 'm0', 'mx'):
    if os.path.exists(L + x + '.log'): [print(x, '|', l.strip()[:400]) for l in open(L + x + '.log') if 'shadow:' in l or 'BIT-EQUAL' in l or 'values that differ' in l]
