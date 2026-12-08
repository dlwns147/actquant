# 12-01 ORACLE-PROBE PANEL, STAGE 1 (amended rule, PROJECT.md): targets on fresh seeds 1002 / 1003 + replay check.
import json, numpy as np
R = {}
for f in ('save/rule/Qwen3-8B_fresh.jsonl', 'save/rule/Qwen3-8B_fresh6.jsonl', 'save/rule/Qwen3-8B_replay.jsonl'):
    try:
        for x in map(json.loads, open(f)): R[(f, x['tag'], x['gen'], x['L'], x['seed'])] = x
    except FileNotFoundError: print('missing', f)
rp = [x for k, x in R.items() if 'replay' in k[0]]
if rp: print(f'replay s0le:3 semantic seed 1000: S {rp[0]["S"]:.4f} (historical 0.7519; |diff| {abs(rp[0]["S"] - 0.7519):.4f} -> {"OK" if abs(rp[0]["S"] - 0.7519) <= 0.001 else "FAILED"})')
def get(tag, g, sd):
    for k, x in R.items():
        if k[1:] == (tag, g, 16384, sd) and 'replay' not in k[0]: return x
def C1(x): return np.mean([r['S'] for r in x['recs']])
def C2(x, mask): return np.mean([r['S'] for r, m in zip(x['recs'], mask) if m]), int(sum(mask))
for B, s0, kn in (('5.155', 's0le:3', 'finals:7'), ('5.762', 's0le:6', 'finals:13')):
    for sd in (1002, 1003):
        a, b = get(s0, 'semantic', sd), get(kn, 'semantic', sd); c, d = get(s0, 'symbolic', sd), get(kn, 'symbolic', sd)
        if None in (a, b, c, d): print(B, sd, 'incomplete'); continue
        mask = [r['maj_acc'] == 0 for r in c['recs']]; assert mask == [r['maj_acc'] == 0 for r in d['recs']]
        d1 = C1(b) - C1(a); v2, n2 = C2(d, mask); v1_, _ = C2(c, mask); d2 = v2 - v1_
        print(f'{B} seed {sd}: C1 knap - s0le {d1:+.4f} ({"right" if d1 < 0 else "WRONG"}) [acc {a["acc"]:.3f} -> {b["acc"]:.3f}] | C2 knap - s0le {d2:+.4f} on {n2} opposing queries ({"right" if d2 < 0 else "WRONG"}) [symbolic acc {c["acc"]:.3f} -> {d["acc"]:.3f}]')
