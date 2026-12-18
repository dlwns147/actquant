"""E-0153 p2: attach plan identity (hash of KV widths + 768 state widths, as in p1) to each arm record. usage: plans_p2.py inv2.json arms2.json"""
import json, sys, hashlib, numpy as np, torch, os
inv = json.load(open(sys.argv[1])); cache = {}
def bits_of(s32, state):
    if s32 in (None, 'None'): return [32] * 768 if state == 'fp32' else None
    if s32 not in cache:
        try:
            p = torch.load(s32, weights_only=False); cache[s32] = np.concatenate([p['plan'][l][0].numpy() for l in range(24)]).astype(int).tolist()
        except Exception as e: cache[s32] = None
    return cache[s32]
out = []
for a in inv:
    bits = bits_of(a['s32'], a['state']); kv, kvp = a['kv'], a['kvplan']; W = None
    if kv in ('K2', 'K3', 'K4'): W = [int(kv[1])] * 16
    elif kv == 'MIX' and kvp and os.path.exists(kvp):
        Wj = json.load(open(kvp))['W']; W = [Wj[l][0][k] for l in range(8) for k in (0, 1)]
    a['bits'] = bits; a['W'] = W
    a['pid'] = hashlib.md5((json.dumps(W) + json.dumps(bits)).encode()).hexdigest()[:6] if bits and W else None
    a['bytes'] = None
    out.append(a)
json.dump(out, open(sys.argv[2], 'w'))
print(len(out), 'arms;', sum(a['pid'] is None for a in out), 'without plan id'); print([ (a['key'],a['state'],a['kv'],a['s32']) for a in out if a['pid'] is None][:8])
