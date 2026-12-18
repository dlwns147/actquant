"""E-0153 p1 step 1: inventory of state plans run on generated answers (records only, CPU).
Reads /SSD/actquant_rloop/E-0132/acc*/{ARM}_pm.jsonl (+pu_{ARM}.jsonl for value), plan .pt / kv json named in the rows.
Writes results/inventory.json"""
import json, glob, os, sys, hashlib, collections
import numpy as np, torch
R = '/SSD/actquant_rloop/E-0132'
D = 128
def hb(b): return 4*D*D if b == 32 else 2*D*D if b == 16 else b*D*D//8 + 2*D + (2*D*D//32 if b == 2 else 2*D)
QPH = 8*(D+D+8); n = 768
def load_plan(path):
    if path in (None, 'None'): return None, {}
    p = torch.load(path, weights_only=False)
    bits = np.concatenate([p['plan'][l][0].numpy() for l in range(24)]).astype(int)
    meta = {k: v for k, v in p.items() if k != 'plan'}
    return bits, meta
def rep64(g, N=64):
    if not g or len(g) < N: return False
    seen = set()
    for i in range(len(g)-N+1):
        t = hash(tuple(g[i:i+N]))
        if t in seen: return True
        seen.add(t)
    return False
inv = {}
files = []
for d in ['acc12', 'acc26', 'acc52', 'acc138']:
    files += sorted(glob.glob(f'{R}/{d}/*_pm.jsonl'))
cache = {}
for f in files:
    arm = os.path.basename(f)[:-9]; d = os.path.basename(os.path.dirname(f))
    pu = f'{os.path.dirname(f)}/pu_{arm}.jsonl'
    if not os.path.exists(pu): continue
    pm = [json.loads(l) for l in open(f)]
    if not pm: continue
    r0 = pm[0]
    vals = {}
    for l in open(pu):
        r = json.loads(l)
        if 'value' in r and r.get('id') is not None: vals[(r['id'], r['k'])] = r
    if not vals: continue
    kv = r0['kv']; kvp = r0.get('kvplan'); s32 = r0.get('s32')
    key = (kv, kvp, s32)
    if key not in cache:
        try: bits, meta = load_plan(s32)
        except Exception as e: bits, meta = None, {'err': str(e)}
        W = None
        if kv in ('K2', 'K3', 'K4'): W = [int(kv[1])]*16
        elif kv == 'MIX' and kvp and os.path.exists(kvp):
            Wj = json.load(open(kvp))['W']; W = [Wj[l][0][k] for l in range(8) for k in (0, 1)]
        cache[key] = (bits, meta, W)
    bits, meta, W = cache[key]
    if s32 in (None, 'None') and r0['state'] not in (None,): bits = np.full(n, 32); meta = {'class': 'fp32'}
    rows = []
    for x in pm:
        v = vals.get((x['id'], x['k']))
        if v is None: continue
        rows.append(dict(id=x['id'], k=x['k'], seed=x.get('seed'), value=float(v['value']), cap=bool(x['hit_cap']), n_gen=x['n_gen'], rep64=rep64(x.get('gen_ids'))))
    inv[f'{d}/{arm}'] = dict(file=f, arm=arm, dir=d, kv=kv, kvplan=kvp, s32=s32, state=r0['state'], cap=r0['cap'], W=W, meta={k: str(v)[:60] for k, v in meta.items()},
        bits=None if bits is None else bits.tolist(),
        state_bytes=None if bits is None else int(sum(hb(int(b)) for b in bits) + QPH*n + 96),
        n_rows=len(rows), rows=rows)
json.dump(inv, open(sys.argv[1], 'w'))
print(len(inv), 'arms')
