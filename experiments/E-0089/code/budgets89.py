"""E-0089 budgets (project memory formula tests/rloop/e0013_frame.memory, 16384 tokens) and the uniform configs of the project space
(one W bits for every linear, one (bits, gs) and one ThinK prune for every K and every V layer) ranked by memory under each budget.
Writes results/picks/budgets.json and results/picks/uniform_table.json.  cwd = search_tf5."""
import itertools, json, os, sys
sys.path.insert(0, 'tests/rloop'); import e0013_frame as F
E = os.environ['E89']; cfg = F.load_cfg(); n = F.L; GiB = 2 ** 30
def uni(w, kb, kg, kp, vb, vg, vp):
    return dict(q=dict(w={l: [w] * n for l in cfg['linear']}, k=[[kb, kg]] * n, v=[[vb, vg]] * n), p=dict(k=[kp] * n, v=[vp] * n))
w4kv2 = F.memory(cfg, uni(4, 2, 128, 0, 2, 128, 0)); hi = w4kv2 / GiB; mid = 5.155; lo = mid - (hi - mid)
B = dict(B_hi=dict(gib=hi, bytes=w4kv2), B_mid=dict(gib=mid, bytes=F.budget_bytes(mid)), B_lo=dict(gib=lo, bytes=int(lo * GiB)))
rows = []
for w in F.W_ORDER:
    for (kb, kg), kp, (vb, vg), vp in itertools.product(F.KV_BITS_GS, F.PRUNE, F.KV_BITS_GS, F.PRUNE):
        a = uni(w, kb, kg, kp, vb, vg, vp); rows.append(dict(name=f'w{w}_k{kb}g{kg}p{kp}_v{vb}g{vg}p{vp}', w=w, k=[kb, kg, kp], v=[vb, vg, vp], bytes=F.memory(cfg, a)))
out = {}
for b, d in B.items():
    ok = sorted([r for r in rows if r['bytes'] <= d['bytes']], key=lambda r: -r['bytes'])
    d['closest_uniform'] = [dict(r, slack_bytes=d['bytes'] - r['bytes'], gib=r['bytes'] / GiB) for r in ok[:12]]
    d['max_w_that_fits'] = max((r['w'] for r in ok), default=None)
    d['best_unpruned_highest_w'] = next((dict(r, slack_bytes=d['bytes'] - r['bytes']) for r in ok if r['k'][2] == r['v'][2] == 0 and r['w'] == d['max_w_that_fits']), None)
for name in ('w4kv4', 'w4kv3', 'w4kv2', 'w3kv4', 'w3kv3', 'w3kv2', 'w2kv4', 'w2kv2'):
    w, kv = int(name[1]), int(name[-1]); out[name] = F.memory(cfg, uni(w, kv, 128, 0, kv, 128, 0))
B['named_uniform_bytes'] = {k: dict(bytes=v, gib=v / GiB) for k, v in out.items()}
json.dump(B, open(f'{E}/results/picks/budgets.json', 'w'), indent=1); json.dump(rows, open(f'{E}/results/picks/uniform_table.json', 'w'))
for b in ('B_hi', 'B_mid', 'B_lo'):
    d = B[b]; print(b, f"{d['gib']:.4f} GiB", d['bytes'], 'max W', d['max_w_that_fits'], 'best unpruned', d['best_unpruned_highest_w'] and (d['best_unpruned_highest_w']['name'], d['best_unpruned_highest_w']['slack_bytes']))
    for r in d['closest_uniform'][:6]: print('   ', r['name'], f"{r['gib']:.4f}", r['slack_bytes'])
print({k: round(v['gib'], 4) for k, v in B['named_uniform_bytes'].items()})
