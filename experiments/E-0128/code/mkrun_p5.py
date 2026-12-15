"""(p5 copy; P5_FORCE_PLAN=1 writes a plan file even for an all-fp32 stage) E-0128 p3b step 4: DP pick (enc128 plan json: W, state_bits, f2, f3) -> runner files of E-0124 format.
usage (inside gs15 aqrl_main, needs torch): python mkrun128.py <calib118.pt> <out_dir> <tag>=<plan.json>[:L_used] ...
writes <out_dir>/kv_<tag>.json ({W, avg}), plan_<tag>.pt (E-0124 GGA plan; skipped when all state is fp32) and <out_dir>/runs.json:
  tag -> dict(kvplan, state, s32, state_bytes, f2, f3, ledger_ok)
Ledger check: runner state bytes (plan124: sum head_bytes + queue 768 heads + 4 x 24) must equal plan json f3 - SCR - CONV; KV bytes/token = sum(32 w + 8) = f2."""
import json, sys, os
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8); SW = [2, 4, 6, 8, 16, 32]; SCR = 2162688; CONV = 1179648; FP32 = 50331648
def head_bytes(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
calib, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
Cs = torch.load(calib, weights_only=False); names, Hs = Cs['names'], Cs['H']; assert Cs['widths'] == SW and len(names) == 24
runs = {}
for a in sys.argv[3:]:
    tag, rest = a.split('=', 1); pf, _, Lu = rest.partition(':'); p = json.load(open(pf)); bits = np.array(p['state_bits']); W = p['W']
    assert bits.shape == (24, 32) and all(H == 32 for H in Hs)
    ptok = sum(32 * W[l][h][k] + 8 for l in range(8) for h in range(4) for k in range(2)); assert ptok == p['f2'], (tag, ptok, p['f2'])
    json.dump(dict(W=W, avg=sum(W[l][h][k] for l in range(8) for h in range(4) for k in range(2)) / 64, note=f'E-0128 DP pick {tag}'), open(f'{out}/kv_{tag}.json', 'w'))
    r = dict(kvplan=f'kv_{tag}.json', f2=p['f2'], f3=p['f3'], L_used=int(Lu) if Lu else None, idx=p.get('id'), cost=p.get('cost'))
    if (bits == 32).all() and not os.environ.get('P5_FORCE_PLAN'):
        r.update(state='fp32', s32=None, state_bytes=None, ledger_ok=bool(p['f3'] == FP32 + CONV))
    else:
        flat = torch.tensor(bits.reshape(-1)); plan = {}; off = 0
        for nm, H in zip(names, Hs): plan[nm] = (flat[off:off + H].clone(), Cs['w'][nm]); off += H
        pb = int(sum(head_bytes(int(b)) for b in flat) + 24 * 32 * QPH + 4 * 24)
        torch.save({'class': 'GGA', 'bits': 4, 'group': Cs['group'], 'pivots': int((flat == 16).sum()), 'candidates': SW, 'plan': plan}, f'{out}/plan_{tag}.pt')
        r.update(state='J' + tag.replace('_', ''), s32=f'plan_{tag}.pt', state_bytes=pb, ledger_ok=bool(pb + SCR + CONV == p['f3'] or (p['f3'] == FP32 + CONV and (bits == 32).all())))
    runs[tag] = r; print(tag, json.dumps(r))
json.dump(runs, open(f'{out}/runs.json', 'w'), indent=1)
assert all(r['ledger_ok'] for r in runs.values()), 'ledger mismatch'
