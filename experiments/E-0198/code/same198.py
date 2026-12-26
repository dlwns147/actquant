"""same198.py: control of step 1c: U3a_1 (cmp191 + brj190, RTX 6000 Ada) against R3_1 (joint197, RTX 6000 Ada) and U3_1 (L40S): texts with every step's log-probabilities equal; first differing step"""
import json
O = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0198/out/'; G = lambda n: {r['group']: r for r in map(json.loads, open(O + n + '.jsonl'))}; c = lambda n: json.load(open(O + n + '.jsonl.info.json'))['gpu']
for a, b in (('U3a_1', 'R3_1'), ('U3a_1', 'U3_1'), ('U3_1', 'R3_1')):
    x, y = G(a), G(b); assert set(x) == set(y); f = [next((i for i, (u, v) in enumerate(zip(x[k]['st'], y[k]['st'])) if u != v), None) for k in x]; print(a, c(a), '|', b, c(b), '| equal texts', sum(i is None for i in f), 'of', len(f), '| first differing step, sorted', sorted(i for i in f if i is not None)[:12])
