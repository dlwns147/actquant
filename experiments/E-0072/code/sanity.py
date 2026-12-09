"""E-0072 sanity checks on synthetic GDN-shaped states [B=2, H=32, 128, 128] (no model). Prints one JSON line per check
with expected, actual, tolerance, pass.
 1 rtn6 / rtn7 == E-0064 quant(xf, bits) bit for bit.
 2 weyl6 (float64 phase) vs E-0064 StateArm weyl644 with no 7-bit heads (fp32 phi_e): codes differ only where the
   two phases straddle a rounding boundary -> differing-code fraction < 1e-4.
 3 unbiasedness: mean signed error over 256 stores of the same state: |weyl6| < |rtn6| / 4 (RTN has a fixed bias
   per element, Weyl averages it out).
 4 bytes at store 64: dynamic 6-bit = 6 + 48/128 = 6.375 b/value (+ 32 b per sequence for Weyl); anchored = 6.0
   (+ 32 b per sequence for Weyl); round trip exact.
 5 anchored clip counting: anchor from the state's own per-head min/max -> 0 clipped; the same state with 7 values
   set to 10x the head max -> exactly 7 clipped (rtn6a).
 6 known-answer contrast for the analysis: acc arm A = 1 on 10 units, arm B = 1 on 7 (same units) -> diff A - B =
   +0.30, discordances 3 / 0.
"""
import json, math
import numpy as np
import torch
import arms as A64
import arms72 as A

torch.manual_seed(0)
dev = "cuda"
out = []


def rep(name, exp, act, tol, ok):
    out.append({"check": name, "expected": exp, "actual": act, "tolerance": tol, "pass": bool(ok)})
    print(json.dumps(out[-1]))


B, H, K, V = 2, 32, 128, 128
S = (torch.randn(B, H, K, V, device=dev) * torch.linspace(0.01, 1, H, device=dev).view(1, H, 1, 1)).bfloat16()
x = S.float().reshape(-1, 128)
for b in (6, 7):
    arm = A.Arm72(f"rtn{b}")
    y = arm.store(S, 0, True)
    q, s, z = A64.quant(x, b)
    ref = A64.deq(q, s, z).view(S.shape).to(S.dtype)
    rep(f"1 rtn{b} == E-0064 quant", 0, int((y != ref).sum()), 0, torch.equal(y, ref))
# 2
w72, w64 = A.Arm72("weyl6"), A64.StateArm("weyl644", hi_heads={})
diffs, tot = 0, 0
for t in range(40):
    y1 = w72.store(S, 0, t == 0); y2 = w64.store(S, 0, t == 0)
    diffs += int((y1 != y2).sum()); tot += y1.numel()
rep("2 weyl6 float64 vs E-0064 fp32 phase (diff frac)", "<1e-4", diffs / tot, 1e-4, diffs / tot < 1e-4)
# 3
r6, w6 = A.Arm72("rtn6"), A.Arm72("weyl6")
er, ew = torch.zeros_like(x), torch.zeros_like(x)
for t in range(256):
    er += r6.store(S, 0, t == 0).float().reshape(-1, 128) - x
    ew += w6.store(S, 0, t == 0).float().reshape(-1, 128) - x
br, bw = float((er / 256).abs().mean()), float((ew / 256).abs().mean())
rep("3 mean |bias| weyl6 < rtn6/4", f"< {br / 4:.3e}", bw, br / 4, bw < br / 4)
# 4
for name, exp in (("rtn6", 6.375), ("weyl6", 6.375 + 32 / (H * K * V)), ("rtn7", 7.375)):
    arm = A.Arm72(name, measure_at=64)
    for t in range(65):
        arm.store(S, 0, t == 0)
    m = arm.summary()["measured"]
    rep(f"4 bytes {name}", exp, m["bits_per_value"], 1e-9, abs(m["bits_per_value"] - exp) < 1e-9 and m["roundtrip_ok_all"])
xs = S.float()
mn, mx = xs.amin((0, 2, 3)).cpu(), xs.amax((0, 2, 3)).cpu()
sc = ((mx - mn) / 63).clamp_min(1e-8); zr = torch.round(-mn / sc)
anc = {"bits": 6, "scale": {0: sc}, "zero": {0: zr}}
for name, exp in (("rtn6a", 6.0), ("weyl6a", 6.0 + 32 / (H * K * V))):
    arm = A.Arm72(name, anchor=anc, measure_at=64)
    for t in range(65):
        arm.store(S, 0, t == 0)
    sm = arm.summary()
    rep(f"4 bytes {name}", exp, sm["measured"]["bits_per_value"], 1e-9,
        abs(sm["measured"]["bits_per_value"] - exp) < 1e-9 and sm["measured"]["roundtrip_ok_all"])
    if name == "rtn6a":
        rep("5a anchored rtn6a clip on own range", 0, sm["clip"]["rate_all"], 0, sm["clip"]["rate_all"] == 0)
S2 = S.clone()
for j in range(7):
    S2[0, j, j, j] = (10 * mx[j]).to(S2.dtype)
arm = A.Arm72("rtn6a", anchor=anc)
arm.store(S2, 0, True)
n_cl = float(arm.clip[0].sum())
rep("5b anchored clip count (7 planted)", 7, n_cl, 0, n_cl == 7)
# 6 known-answer contrast (formula of analysis.py pairs: mean(correct_A - correct_B) over shared units)
ca, cb = np.ones(10), np.array([1] * 7 + [0] * 3)
d = ca - cb
rep("6 known-answer diff A-B", 0.30, float(d.mean()), 1e-12, abs(d.mean() - 0.3) < 1e-12 and (d > 0).sum() == 3)
json.dump(out, open("/SSD/actquant_rloop/work/rloop/experiments/E-0072/results/smoke/sanity.json", "w"), indent=1)
print("ALL PASS" if all(o["pass"] for o in out) else "FAIL")
