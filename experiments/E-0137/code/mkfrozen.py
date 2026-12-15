"""One-off (exec_5): per-layer head counts of the two frozen plans -> stdout JSON {arm: [H per GDN layer in sorted plan-layer order]} (run in gs15 aqrl_main, env128a). Pasted into frozen_plans.json (heads_per_layer)."""
import torch, json, hashlib
PL = dict(D93='/SSD/actquant_rloop/E-0128/p12/plans/plan_K3D93.pt', G93='/SSD/actquant_rloop/E-0136/plans/plan_G20.pt'); out = {}
for a, f in PL.items():
    pl = torch.load(f, map_location='cpu', weights_only=False)['plan']; out[a] = dict(sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), layers=[int(k) for k in sorted(pl)], heads_per_layer=[len(pl[k][0]) for k in sorted(pl)])
print(json.dumps(out))
