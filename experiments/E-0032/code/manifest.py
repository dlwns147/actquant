# Freeze eligible configuration manifest (run from search dir). Writes manifest.json to argv[1].
import os, sys, json, csv, math, types, hashlib, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'
vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
from utils.func import get_net_info
cfg = json.load(open('config/qwen3.json'))['Qwen3-8B']
rows = json.load(open('save/rule/panel_rows.json'))
J = {(x['dir'], int(x['idx'])): float(x['J']) for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
BUD = {0: '4.548', 3: '5.155', 4: '5.357', 6: '5.762'}
out, excl, seen = [], [], {}
for d, i, nm in rows:
    b = {0: 0, 3: 3, 4: 4, 6: 6}
    # cap index = the s0le idx of that budget; knapsack rows use 2b+1
    cb = {1: 0, 7: 3, 9: 4, 13: 6}.get(i) if nm == 'knapsack' else i
    rec = dict(dir=d, idx=i, arm=nm, cap_idx=cb)
    if nm in ('knapsack', 'grid', 'knapJ'): excl.append(dict(rec, reason='excluded arm')); continue
    j = J.get((d, i))
    if j is None or not np.isfinite(j) or j <= 0: excl.append(dict(rec, reason=f'no finite positive J ({j})')); continue
    a, r = arch(d, i)
    if a is None: excl.append(dict(rec, reason='no arch row')); continue
    mem = int(round(get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory']))
    cap = int(math.floor(float(BUD[cb]) * 2 ** 30))
    if mem > cap: excl.append(dict(rec, reason=f'over cap {mem}>{cap}')); continue
    I = items(d, i)
    if I is None: excl.append(dict(rec, reason='verdict items missing')); continue
    k = (cb, key(a))
    if k in seen: excl.append(dict(rec, reason=f'duplicate allocation of {seen[k]}')); continue
    seen[k] = nm
    out.append(dict(rec, budget=BUD[cb], J=j, memory_bytes=mem, cap_bytes=cap, arch_hash=hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()[:16],
                    n_items={t: len(v) for t, v in I.items()}))
json.dump(dict(eligible=out, excluded=excl), open(sys.argv[1], 'w'), indent=1)
from collections import Counter
print('eligible per cap', Counter(o['cap_idx'] for o in out)); print('excluded', [(e['arm'], e['cap_idx'], e['reason']) for e in excl])
