"""E-0118 p3: plan_ALL16 = every GDN head at width 16 (the codec's fp16 storage, as the 16-wide heads of plan_S20 / plan_S30), per-layer w and
group taken from plan_S30 unchanged; PW queue = the plan's layout (m = 8 for every head + int32 counter per layer, as S20 / S30).
Bytes = statecodecs.bytes_formula(plan, pw_m=8), the formula copied inline (statecodecs imports statequant, absent from the vLLM venv).  usage: python mkplan118p3.py plans/plan_S30.pt plans/plan_ALL16.pt"""
import json, sys
import torch
d = torch.load(sys.argv[1], map_location='cpu'); p = {k: (torch.full_like(b, 16), w) for k, (b, w) in d['plan'].items()}
nh = sum(int(b.numel()) for b, _ in p.values())
o = dict(d); o['plan'] = p; o['pivots'] = nh; o['candidates'] = [2, 4, 6, 8, 16, 32]; torch.save(o, sys.argv[2])
by = sum(2 * 128 * 128 if bb == 16 else bb * 128 * 128 / 8 + 2 * 128 + (2 * 128 * 128 // 32 if bb == 2 else 2 * 128) for b, _ in p.values() for bb in b.tolist())
by += nh * 8 * (128 + 128 + 8) + 4 * len(p)
print(json.dumps(dict(heads=nh, layers=len(p), bytes=by, hist={16: nh})))
