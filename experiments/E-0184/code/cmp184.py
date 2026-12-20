"""compare two br184 outputs row by row (same rid): first differing generated token and first differing per-step stats."""
import json, sys
A = {json.loads(l)['rid']: json.loads(l) for l in open(sys.argv[1])}; B = {json.loads(l)['rid']: json.loads(l) for l in open(sys.argv[2])}
for k in B:
    if k not in A: continue
    a, b = A[k], B[k]; n = next((i for i, (x, y) in enumerate(zip(a['gen'], b['gen'])) if x != y), None); s = next((i for i, (x, y) in enumerate(zip(a['st'], b['st'])) if x != y), None)
    print(k, 'gen first diff', n, 'stats first diff', None if s is None else s + a['stat_from'], a['st'][s] if s is not None else '', b['st'][s] if s is not None else '')
