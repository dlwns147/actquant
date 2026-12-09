"""E-0075 sanity: (1) fit_multi == E-0067 fit_codes (bit for bit) for every menu width / rounding on real-scale random
states and the plan's impact factors; (2) weyl_u_t == statecodecs.weyl_u; (3) the PW identity: with an exact queue,
O + R reproduces Alg. 1's O (old state re-rounded, oldest write merged) on a random delta-rule sequence."""
import torch, json
import common as C
import statecodecs as SC
torch.manual_seed(0)
dev = "cuda"
plan = C.load_plan()
w = plan[3][1].to(dev).float()
out = {}
for t in (0, 7, 1000):
    ph = C.weyl_phase(32, 128, 128, dev)
    u_ref = SC.weyl_u((1, 32, 128, 128), dev, t)[0]
    out[f"weyl_u_t{t}_maxdiff"] = float((C.weyl_u_t(ph, t) - u_ref).abs().max())
x = torch.randn(16, 32, 128, 128, device=dev) * torch.rand(1, 32, 128, 1, device=dev) * 0.3
bits = torch.tensor([b for b, r, pw in C.OPTS], device=dev)
weyl = torch.tensor([r == "weyl" for b, r, pw in C.OPTS], device=dev)
u = C.weyl_u_t(C.weyl_phase(32, 128, 128, dev), 5)
y = C.fit_multi(x, bits, weyl, w, u)
for i, (b, r, pw) in enumerate(C.OPTS):
    ref = SC.fit_codes(x[i:i + 1], torch.full((32,), b, device=dev), w, 32, u[None] if r == "weyl" else None)[0]
    out[f"fit_{C.OPT_NAMES[i]}_maxdiff"] = float((y[i] - ref[0]).abs().max())
# PW identity
H, dk, dv, T = 4, 128, 128, 40
k = torch.nn.functional.normalize(torch.randn(T, H, dk, device=dev), dim=-1)
v = torch.randn(T, H, dv, device=dev); beta = torch.rand(T, H, device=dev); a = torch.rand(T, H, device=dev) * .2 + .8
Q = lambda X: (X * 64).round() / 64
A = lambda X, t: a[t][:, None, None] * (X - beta[t][:, None, None] * k[t][:, :, None] * torch.einsum("hk,hkv->hv", k[t], X)[:, None, :])
Av = lambda p, t: a[t][:, None] * (p - beta[t][:, None] * k[t] * (k[t] * p).sum(-1, keepdim=True))
O1 = torch.zeros(H, dk, dv, device=dev); qu = []                      # Alg. 1, exact queue
O2 = torch.zeros(H, dk, dv, device=dev); pr = []                      # ours: Q(S_new - R) + R
for t in range(T):
    qu = [(Av(p, t), vv) for p, vv in qu]
    Om = A(O1, t)
    if len(qu) == C.M:
        p0, v0 = qu.pop(0); Om = Om + p0[:, :, None] * v0[:, None, :]
    O1 = Q(Om); qu.append((beta[t][:, None] * k[t], v[t]))
    S1 = O1 + sum(p[:, :, None] * vv[:, None, :] for p, vv in qu)
    Sn = A(O2, t) + beta[t][:, None, None] * k[t][:, :, None] * v[t][:, None, :]
    pr = [(Av(p, t), vv) for p, vv in pr] + [(beta[t][:, None] * k[t], v[t])]
    pr = pr[-C.M:]
    R = sum(p[:, :, None] * vv[:, None, :] for p, vv in pr)
    O2 = Q(Sn - R) + R
out["pw_identity_relerr"] = float((O2 - S1).norm() / S1.norm())
out["ALL_PASS"] = all(v_ == 0 for k_, v_ in out.items() if "maxdiff" in k_) and out["pw_identity_relerr"] < 1e-5
print(json.dumps(out, indent=1))
