"""E-0074 item 1: per-head time constant from weights only and the equal-byte plans for U / F / S.
tau_w[l, h] = 1 / (exp(A_log) * softplus(dt_bias)) tokens: the GDN decay -g = exp(A_log) softplus(a_t + dt_bias) at a
neutral input a_t = 0 (no data, no calibration). Compared (Spearman over the 768 heads) with E-0067's empirical tau
(1 / mean_t(-g_t) over fp's teacher-forced GSM8K-train decode positions, results/tf/all/tf_fp.npz).
Byte accounting = E-0067 statecodecs.bytes_formula (codes b d_k d_v / 8 + fp16 row (d_k) and column (d_v) factors per
head; no pivots, no queues in U / F / S). Budget = bytes of GGA@44 + PW-S8 as implemented in E-0067 (formula, pw_m=8).
  U: every head 5-bit, plus 6-bit on n_U heads spread evenly over the global head index (Bresenham; tau-blind)
  F: every head 4-bit, plus 8-bit on the n_F fastest heads (smallest tau_w)
  S: every head 4-bit, plus 8-bit on the n_F slowest heads (largest tau_w)
n_U, n_F = the largest counts that keep bytes <= budget. Writes results/plans/{U,F,S}.pt (GGACodec plan format,
w = ones: no calibration weights), results/plans/plans.json, results/tau.json."""
import json, os, sys
import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import spearmanr
import statecodecs as C

M = os.environ["M4B"]; E = os.environ["E74"]; R = f"{E}/results"
cfg = json.load(open(f"{M}/config.json")); tc = cfg.get("text_config", cfg)
gdn_layers = [i for i, t in enumerate(tc["layer_types"]) if t == "linear_attention"]
wm = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
A, D = [], []
for li in gdn_layers:
    for nm, lst in (("A_log", A), ("dt_bias", D)):
        k = f"model.language_model.layers.{li}.linear_attn.{nm}"
        with safe_open(f"{M}/{wm[k]}", "pt") as f:
            lst.append(f.get_tensor(k).float())
A, D = torch.stack(A), torch.stack(D)                                  # [24, 32]
tau_w = (1.0 / (A.exp() * torch.nn.functional.softplus(D))).numpy()
tau_e = np.load("/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/tf/all/tf_fp.npz")["tau"]
L, H = tau_w.shape
rho = spearmanr(tau_w.ravel(), tau_e.ravel())
rho_layer = [float(spearmanr(tau_w[l], tau_e[l])[0]) for l in range(L)]

dk = dv = 128
def head_bytes(b):
    return 2 * dk * dv if b == 16 else b * dk * dv / 8 + 2 * dv + 2 * dk
gpw_plan = torch.load(os.environ["GGA_PLAN"], map_location="cpu")
budget = C.bytes_formula(gpw_plan["plan"], pw_m=8)["bytes"]
nH = L * H
n_U = int((budget - nH * head_bytes(5)) // (head_bytes(6) - head_bytes(5)))
n_F = int((budget - nH * head_bytes(4)) // (head_bytes(8) - head_bytes(4)))
order = np.argsort(tau_w.ravel(), kind="stable")                      # fastest first
bits = {}
g = np.arange(nH)
spread = (np.floor((g + 1) * n_U / nH) > np.floor(g * n_U / nH))
bits["U"] = np.where(spread, 6, 5)
f = np.full(nH, 4); f[order[:n_F]] = 8; bits["F"] = f
s = np.full(nH, 4); s[order[::-1][:n_F]] = 8; bits["S"] = s
os.makedirs(f"{R}/plans", exist_ok=True)
summ = {"budget_bytes_gpw": budget, "budget_bpv_gpw": budget * 8 / (nH * dk * dv), "n_U_6bit": n_U, "n_F_8bit": n_F, "arms": {}}
for arm, bb in bits.items():
    bb = torch.tensor(bb.reshape(L, H), dtype=torch.long)
    plan = {l: (bb[l].clone(), torch.ones(H, dk)) for l in range(L)}
    torch.save({"class": "E74-RTN", "bits": 4, "group": 32, "pivots": 0, "candidates": [4, 5, 6, 8], "plan": plan},
               f"{R}/plans/{arm}.pt")
    bf = C.bytes_formula(plan)
    t = tau_w.ravel(); prot = bb.ravel().numpy() > (5 if arm == "U" else 4)
    summ["arms"][arm] = {**bf, "le_budget": bf["bytes"] <= budget, "hist": {int(k): int(v) for k, v in zip(*np.unique(bb, return_counts=True))},
                         "per_layer_extra_heads": (bb > (5 if arm == "U" else 4)).sum(1).tolist(),
                         "tau_w_protected_range": [float(t[prot].min()), float(t[prot].max())],
                         "tau_e_protected_median": float(np.median(tau_e.ravel()[prot]))}
fast, slow = set(order[:n_F].tolist()), set(order[::-1][:n_F].tolist())
# alternative extra widths that fit the same extra bytes (listed, not run)
alts = {f"4->{b}": int((budget - nH * head_bytes(4)) // (head_bytes(b) - head_bytes(4))) for b in (5, 6, 8, 16)}
q = [0, .1, .25, .5, .75, .9, 1]
out = {"spearman_tau_w_vs_tau_e": float(rho[0]), "spearman_p": float(rho[1]), "spearman_within_layer": rho_layer,
       "spearman_within_layer_median": float(np.median(rho_layer)),
       "tau_w_quantiles": dict(zip(map(str, q), np.quantile(tau_w, q).tolist())),
       "tau_e_quantiles": dict(zip(map(str, q), np.quantile(tau_e, q).tolist())),
       "F_S_overlap": len(fast & slow), "n_heads": nH,
       "fast_set_tau_e_le32_frac": float(np.mean(tau_e.ravel()[list(fast)] <= 32)),
       "slow_set_tau_e_le32_frac": float(np.mean(tau_e.ravel()[list(slow)] <= 32)),
       "topk_agreement_fast": len(fast & set(np.argsort(tau_e.ravel())[:n_F].tolist())) / n_F,
       "topk_agreement_slow": len(slow & set(np.argsort(tau_e.ravel())[::-1][:n_F].tolist())) / n_F,
       "fast_heads": sorted([[int(i // H), int(i % H)] for i in fast]), "slow_heads": sorted([[int(i // H), int(i % H)] for i in slow]),
       "alt_widths_n_heads": alts, "tau_w": tau_w.tolist()}
json.dump(out, open(f"{R}/tau.json", "w"), indent=1)
json.dump(summ, open(f"{R}/plans/plans.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("fast_heads", "slow_heads", "tau_w", "spearman_within_layer")}, indent=1))
print(json.dumps(summ, indent=1))
