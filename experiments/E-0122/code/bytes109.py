"""bytes per sequence of each plan (statecodecs.bytes_formula, pw_m=0 and pw_m=8) -> stdout JSON. usage: python bytes109.py plan.pt ... (E-0067 plan included)"""
import sys, json, torch
import statecodecs as C
out = {}
for fn in sys.argv[1:]:
    plan = torch.load(fn, map_location='cpu')['plan']
    bits = torch.cat([b for b, _ in plan.values()])
    out[fn] = dict(hist={int(b): int((bits == b).sum()) for b in bits.unique()}, state=C.bytes_formula(plan), state_pw8=C.bytes_formula(plan, pw_m=8))
print(json.dumps(out, indent=1))
