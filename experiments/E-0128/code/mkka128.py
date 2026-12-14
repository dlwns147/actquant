"""E-0128 p1: inbox jobs for the known-answer runs (container, cwd gs15 E-0128): ka_fp32 (all-fp32 state, W given by --w uniform b), ka_s20 (S20 plan bits)."""
import json, sys, os, torch
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
d = torch.load('plan_S20.pt', weights_only=False)['plan']; bits = [d[k][0].tolist() for k in sorted(d)]
U = lambda b: [[[b, b] for _ in range(4)] for _ in range(8)]
for name, W, sb in (('ka_fp32_k3', U(3), [[32] * 32] * 24), ('ka_fp32_k4', U(4), [[32] * 32] * 24), ('ka_s20_k4', U(4), bits)):
    json.dump(dict(id=name, W=W, state_bits=sb), open(f'{out}/{name}.json', 'w'))
print(os.listdir(out))
