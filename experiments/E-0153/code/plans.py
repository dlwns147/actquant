import json, hashlib, collections, numpy as np, sys
inv = json.load(open(sys.argv[1]))
P = collections.OrderedDict()
for k, a in inv.items():
    if a['bits'] is None or a['W'] is None: continue
    ids = sorted(set(r['id'] for r in a['rows']))
    iset = hashlib.md5(json.dumps(ids).encode()).hexdigest()[:6]
    pid = hashlib.md5((json.dumps(a['W']) + json.dumps(a['bits'])).encode()).hexdigest()[:6]
    P.setdefault(pid, dict(arms=[], bits=a['bits'], W=a['W'], bytes=a['state_bytes'], meta=a['meta']))['arms'].append((k, iset, len(a['rows']), a['cap']))
print(len(P), 'plans')
for pid, p in P.items():
    b = np.array(p['bits']); h = {w: int((b == w).sum()) for w in (2, 4, 6, 8, 16, 32) if (b == w).sum()}
    print(pid, p['bytes'], 'KV', ''.join(map(str, p['W'])), h, p['meta'].get('pivots', ''), [x[0].split('/')[1] + ':' + x[1] + ':' + str(x[2]) for x in p['arms']][:4])
json.dump({k: dict(v) for k, v in P.items()}, open('/tmp/claude-0/s/521801567167/scratchpad/plans.json', 'w'))
