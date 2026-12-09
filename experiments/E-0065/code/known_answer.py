"""E-0065 sanity + synthetic known-answer tests (item 3). Writes results/smoke/known_answer.json. GPU 0 of the assigned set.
A  log(sinh a / a) stable form vs float64 direct.
B  k_step = the step e61.fq_masked uses: |K - fq(K)| <= step/2 (+ bf16 output rounding), padded positions ignored.
C  Jensen bias on a synthetic attention row (planted: keys with outlier channels, KIVI-2 steps, uniform rounding noise):
   Monte-Carlo log E[exp(q.e/sqrt d)] per group vs the exact form and the Taylor form.
D  Correction recovers the planted bias: MC of E[exp(s^ - b_exact)] / exp(s) == 1 per group.
E  biased_sdpa vs a float64 manual softmax(q k^T/sqrt d + mask + sign*b) v on planted steps (kv2_taylor, kv2_exact,
   fp_inject); value = group-indicator one-hots so the output IS the attention mass per group: the known-answer
   contrast (mass ratio between a group and the window = exp(sign * b_group) x the FP ratio).
F  zero-bias path of biased_sdpa (forced) vs transformers' sdpa on the same inputs (left-pad bool mask).
G  Hadamard orthonormality; rot_quant keeps bytes = KIVI bytes (formula)."""
import json, math, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv65
from e61 import fq_masked

torch.manual_seed(0)
dev = "cuda"
R = {}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "smoke")
os.makedirs(OUT, exist_ok=True)

# A
a = torch.logspace(-5, 1.6, 2000, dtype=torch.float64)
direct = torch.log(torch.sinh(a) / a)
R["A_log_sinhc_max_abs_err"] = float((kv65.log_sinhc(a) - direct).abs().max())
R["A_pass"] = R["A_log_sinhc_max_abs_err"] < 1e-9

# B
d, G = 256, 32
K = torch.randn(3, 2, 128, d, device=dev)
K[..., :4] *= 12
K = K.bfloat16()
valid = torch.ones(3, 128, dtype=torch.bool, device=dev); valid[0, :40] = False
vm = valid[:, None, :, None]
Kq = fq_masked(K, 2, G, -2, vm)
st = kv65.k_step(K, 2, vm)                       # [3, 2, 4, d]
stt = st.repeat_interleave(G, 2)
err = (K.float() - Kq.float()).abs()
tol = stt / 2 + torch.maximum(K.float().abs(), Kq.float().abs()) * 2 ** -8 + 1e-6   # + bf16 output rounding
okm = (err <= tol) | ~vm.expand_as(err)
R["B_max_err_over_halfstep"] = float((err / (stt / 2)).masked_select(vm.expand_as(err)).max())
R["B_pass"] = bool(okm.all())

# C, D: one synthetic row, 4 quantized groups + 32 window tokens
T = 160
k = torch.randn(T, d, dtype=torch.float64, device=dev); k[:, :4] *= 12; k[:64, 4:8] *= 6
q = torch.randn(d, dtype=torch.float64, device=dev) * 2.5
q[:4] *= 3
steps = kv65.k_step(k[None, None, :128].float(), 2).double()[0, 0]      # [4, d]
bt = (q * q * steps * steps).sum(-1) / (24 * d)
be = kv65.log_sinhc(q.abs() * steps / (2 * math.sqrt(d))).sum(-1)
N = 400_000
mc, se, rec = [], [], []
gen = torch.Generator(device=dev).manual_seed(1)
for g in range(4):
    acc = []
    for _ in range(8):
        e = (torch.rand(N // 8, d, dtype=torch.float64, device=dev, generator=gen) - 0.5) * steps[g]
        acc.append(torch.exp(e @ q / math.sqrt(d)))
    x = torch.cat(acc)
    mc.append(float(torch.log(x.mean()))); se.append(float(x.std() / x.mean() / math.sqrt(N)))
    rec.append(float(torch.log((x * torch.exp(-be[g])).mean())))
R["C_groups"] = [{"group": g, "bias_mc": mc[g], "mc_se": se[g], "bias_exact": float(be[g]), "bias_taylor": float(bt[g])}
                 for g in range(4)]
R["C_exact_max_abs_z"] = max(abs(mc[g] - float(be[g])) / se[g] for g in range(4))
R["C_pass"] = R["C_exact_max_abs_z"] < 4
R["D_log_recovered_after_exact_correction"] = rec
R["D_pass"] = all(abs(rec[g]) < 4 * se[g] for g in range(4))

# E: planted steps through biased_sdpa
class M: pass
mod = M(); mod.layer_idx = 3; mod.scaling = d ** -0.5; mod.num_key_value_groups = 4; mod.is_causal = True
B, Hq, Hkv = 2, 8, 2
qq = (torch.randn(B, Hq, 1, d, device=dev) * 2).bfloat16()
kk = torch.randn(B, Hkv, T, d, device=dev).bfloat16()
ng = 4
vv = torch.zeros(B, Hkv, T, d, device=dev)
for g in range(ng + 1):                           # channel g = indicator of group g (g = 4: residual window)
    vv[:, :, g * G:(g + 1) * G, g] = 1
vv = vv.bfloat16()
dg = (torch.rand(B, Hkv, ng, d, device=dev) * torch.tensor([0.2, 0.5, 1.0, 1.5], device=dev)[None, None, :, None])
mask = torch.ones(B, 1, 1, T, dtype=torch.bool, device=dev); mask[1, ..., :10] = False
E = {}
for arm in ("kv2_taylor", "kv2_exact", "fp_inject"):
    s = kv65.Sess65(arm, [3]); s.dg[3] = dg; s.done[3] = ng * G
    kv65.CURRENT["sess"] = s
    out, _ = kv65.biased_sdpa(mod, qq, kk, vv, mask, scaling=mod.scaling)
    kv65.CURRENT["sess"] = None
    mass = out[:, 0, :, :ng + 1].double()        # [B, Hq, 5] attention mass per group
    # float64 reference
    rep = Hq // Hkv
    q64, k64 = qq.double(), kk.double().repeat_interleave(rep, 1)
    lg = (q64 @ k64.transpose(-1, -2)) * mod.scaling                       # [B, Hq, 1, T]
    d64 = dg.double().repeat_interleave(rep, 1)
    if kv65.FORM[arm] == "taylor":
        b = (q64.squeeze(2)[:, :, None, :] ** 2 * d64 ** 2).sum(-1) / (24 * d)
    else:
        b = kv65.log_sinhc(q64.squeeze(2)[:, :, None, :].abs() * d64 / (2 * math.sqrt(d))).sum(-1)
    bfull = torch.cat([b.repeat_interleave(G, -1), torch.zeros(B, Hq, T - ng * G, device=dev, dtype=torch.float64)], -1)
    lg = lg + kv65.BIAS[arm] * bfull[:, :, None, :]
    lg = lg.masked_fill(~mask, float("-inf"))
    p = torch.softmax(lg, -1)[:, :, 0]
    ref = torch.stack([p[..., g * G:(g + 1) * G].sum(-1) for g in range(ng + 1)], -1)
    p0 = torch.softmax((q64 @ k64.transpose(-1, -2) * mod.scaling).masked_fill(~mask, float("-inf")), -1)[:, :, 0]
    ref0 = torch.stack([p0[..., g * G:(g + 1) * G].sum(-1) for g in range(ng + 1)], -1)
    # known-answer contrast: log(mass_g / mass_window) - log(mass0_g / mass0_window) vs sign * (log-mean-exp shift)
    lr = torch.log(mass[..., :ng] / mass[..., ng:]) - torch.log(ref0[..., :ng] / ref0[..., ng:])
    lr_ref = torch.log(ref[..., :ng] / ref[..., ng:]) - torch.log(ref0[..., :ng] / ref0[..., ng:])
    E[arm] = {"max_abs_mass_err": float((mass - ref).abs().max()),
              "max_abs_logratio_shift_err": float((lr - lr_ref).abs().max()),
              "example_bias_b0h0": [round(float(x), 4) for x in b[0, 0]],
              "example_logratio_shift_b0h0": [round(float(x), 4) for x in lr[0, 0]],
              "expected_sign": kv65.BIAS[arm]}
    E[arm]["pass"] = E[arm]["max_abs_mass_err"] < 1e-2 and E[arm]["max_abs_logratio_shift_err"] < 0.05
R["E"] = E

# F: zero-bias forced path vs transformers sdpa
from transformers.integrations.sdpa_attention import sdpa_attention_forward
s = kv65.Sess65("kv2_taylor", [3]); s.dg[3] = torch.zeros_like(dg); s.done[3] = ng * G
kv65.CURRENT["sess"] = s
o1, _ = kv65.biased_sdpa(mod, qq, kk, kk, mask, scaling=mod.scaling)
kv65.CURRENT["sess"] = None
o2, _ = sdpa_attention_forward(mod, qq, kk, kk, mask, scaling=mod.scaling)
R["F_max_abs_diff_zero_bias_vs_sdpa"] = float((o1.float() - o2.float()).abs().max())
R["F_out_absmax"] = float(o2.float().abs().max())
R["F_pass"] = R["F_max_abs_diff_zero_bias_vs_sdpa"] < 2e-2

# G
H = kv65.hadamard(d, dev)
R["G_hadamard_orth_err"] = float((H @ H.T - torch.eye(d, device=dev)).abs().max())
Kr = kv65.rot_quant(K, 2, H)
R["G_rot2_relerr"] = float((Kr.float() - K.float()).norm() / K.float().norm())
R["G_kivi2_relerr"] = float((fq_masked(K, 2, G, -2, None).float() - K.float()).norm() / K.float().norm())
R["G_bytes_per_token_per_kvhead_K"] = {"kivi2": d * 2 / 8 + d * 4 / G, "rot2": d * 2 / 8 + (d // 32) * 4}
R["G_pass"] = R["G_hadamard_orth_err"] < 1e-5
R["all_pass"] = all(v for k_, v in R.items() if k_.endswith("_pass")) and all(e["pass"] for e in E.values())
json.dump(R, open(os.path.join(OUT, "known_answer.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
