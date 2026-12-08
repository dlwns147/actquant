"""E-0049 calibration: STEP row impact (w) and the GGA cost (arXiv:2610.39931 Eq. 5-8) per head and candidate bit width,
then the paper's two-stage global DP (Eq. 10-11, App. B.1-B.2) at nominal 4 ({2,4,6,8}) and 6 ({4,6,8}) bits with 32 FP16
pivots. Calibration per App. B.3: 32 WikiText-2 train segments x 2048 tokens (seed 0), updated states every 8 tokens,
64 sampled snapshots (seed 0); loss = sum of next-token CE per segment."""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from common49 import EXP, install, load, log, q_state, wiki_text, _prep

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=EXP + "/results/calib")
ap.add_argument("--n_seg", type=int, default=32)
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--stride", type=int, default=8)
ap.add_argument("--n_snap", type=int, default=64)
ap.add_argument("--n_piv", type=int, default=32)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MENU = [2, 4, 6, 8]

model, tok, impl = load()
from common49 import WB  # noqa: E402
layers, REC = install(model)
cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
H, dk = cfg.linear_num_value_heads, cfg.linear_key_head_dim
NL = len(REC)

ids_all = tok.encode(wiki_text("train"), add_special_tokens=False)
rng = random.Random(0)
starts = [rng.randint(0, len(ids_all) - a.T - 1) for _ in range(a.n_seg)]
cand = [(s, t) for s in range(a.n_seg) for t in range(a.stride - 1, a.T, a.stride)]
snaps = sorted(random.Random(0).sample(cand, a.n_snap))
log("tokens", len(ids_all), "segments", a.n_seg, "candidates", len(cand), "snapshots", len(snaps))
seg_snaps = {}
for s, t in snaps:
    seg_snaps.setdefault(s, []).append(t)

# ---- pass 1: row impact omega_i = E[(A_t^T q_t)_i^2] over all calibration tokens (STEPQuant Eq. 10)
omega = torch.zeros(NL, H, dk, dtype=torch.float64, device="cuda:0")
ntok = 0
for si in range(a.n_seg):
    WB.capture = []
    with torch.no_grad():
        model(input_ids=torch.tensor([ids_all[starts[si]: starts[si] + a.T]], device="cuda:0"), use_cache=False,
              logits_to_keep=1)
    assert len(WB.capture) == NL
    for li in range(NL):
        q, k, v, b, gg = _prep(*WB.capture[li])
        q, k, b, gam = q[0], k[0], b[0], gg[0].exp()       # [H,T,dk], [H,T]
        aq = gam[..., None] * (q - b[..., None] * k * (k * q).sum(-1, keepdim=True))
        omega[li] += (aq.double() ** 2).sum(1)
    ntok += a.T
    WB.capture = None
omega /= ntok
wpow = omega.clamp_min(1e-30) ** (0.25 / 2)
w = (wpow / wpow.log().mean(-1, keepdim=True).exp()).float()  # geometric mean 1 per head
torch.save(w.cpu(), os.path.join(a.out, "w.pt"))
log("pass1 done; w range", float(w.min()), float(w.max()))

# ---- pass 2: GGA cost on the sampled snapshots
normin = {}


def mk_pre(l):
    def pre(mod, args):
        x = args[0]
        if x.requires_grad:
            x.retain_grad()
        normin[l] = x
    return pre


hooks = [layers[l].linear_attn.norm.register_forward_pre_hook(mk_pre(l)) for l in REC]
emb = model.get_input_embeddings()
hooks.append(emb.register_forward_hook(lambda m, i, o: o.detach().requires_grad_(True)))
cost = torch.zeros(NL, H, len(MENU), dtype=torch.float64)
BITS = torch.tensor(MENU, device="cuda:0").view(-1, 1).expand(len(MENU), H)
nsn = 0
checks = {}
for si in sorted(seg_snaps):
    ts = set(seg_snaps[si])
    ids = ids_all[starts[si]: starts[si] + a.T]
    WB.capture = []
    normin.clear()
    with torch.enable_grad():
        out = model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False)
        loss = F.cross_entropy(out.logits[0, :-1].float(), torch.tensor(ids[1:], device="cuda:0"), reduction="sum")
        loss.backward()
    del out
    T = len(ids)
    for li, l in enumerate(REC):
        q, k, v, b, gg = _prep(*WB.capture[li])
        q, k, v, b, gam = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), b[0].T, gg[0].T.exp()
        go = normin[l].grad.view(T, H, -1).float()
        S = torch.zeros(H, dk, v.shape[-1], device="cuda:0")
        st = {}
        tmax = max(ts)
        maxrel = 0.0
        for t in range(tmax + 1):
            S = S * gam[t, :, None, None]
            kv = torch.einsum("hkv,hk->hv", S, k[t])
            S = S + k[t][:, :, None] * ((v[t] - kv) * b[t][:, None])[:, None, :]
            if t in ts:
                st[t] = S.clone()
            if li == 0 and t % 64 == 63 and a.check:   # readout check vs the model's own core_attn_out
                o = torch.einsum("hkv,hk->hv", S, q[t])
                ref = normin[l].detach().view(T, H, -1)[t].float()
                maxrel = max(maxrel, float((o - ref).norm() / ref.norm()))
        if li == 0 and a.check:
            checks["readout_relerr_max"] = maxrel
        G = torch.zeros_like(S)
        tmin = min(ts)
        for t in range(T - 1, tmin - 1, -1):
            if t in st:   # G is G^wb_t here (future sensitivity of the state written after step t's readout)
                R = q_state(st[t].unsqueeze(0).expand(len(MENU), -1, -1, -1), BITS, w[li]) - st[t]
                cost[li] += (0.5 * (G.unsqueeze(0) * R) ** 2).sum((-1, -2)).T.double().cpu()
                if li == 0 and a.check and "adjoint_relerr" not in checks and T - t < 600:
                    # autograd check of Eq. 6: L' = sum_{tau>t} <o_tau, g_tau> on fixed activations; dL'/dS_t = G^wb_t
                    S0 = st[t].clone().requires_grad_(True)
                    with torch.enable_grad():
                        X, Lp = S0, 0.0
                        for u in range(t + 1, T):
                            X = X * gam[u, :, None, None]
                            kv = torch.einsum("hkv,hk->hv", X, k[u])
                            X = X + k[u][:, :, None] * ((v[u] - kv) * b[u][:, None])[:, None, :]
                            Lp = Lp + (torch.einsum("hkv,hk->hv", X, q[u]) * go[u]).sum()
                        gr, = torch.autograd.grad(Lp, S0)
                    checks["adjoint_relerr"] = float((gr - G).norm() / gr.norm().clamp_min(1e-30))
                    checks["adjoint_t"] = t
                    log("adjoint check", checks)
            J = q[t][:, :, None] * go[t][:, None, :] + G
            kJ = torch.einsum("hk,hkv->hv", k[t], J)
            G = gam[t][:, None, None] * (J - b[t][:, None, None] * k[t][:, :, None] * kJ[:, None, :])
        del st
    nsn += len(ts)
    WB.capture = None
    normin.clear()
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    log("segment", si, "snaps", len(ts), "loss/tok", float(loss) / (T - 1))
for h in hooks:
    h.remove()
cost /= nsn
pos = cost[cost > 0]
med = float(pos.median()) if pos.numel() else 1.0
cost_n = cost / med   # common positive rescale (App. B.3); changes neither the optimum nor the pivot ranking
C = cost_n.reshape(NL * H, len(MENU)).numpy()


def dp(Cm, menu, total):
    """exact multiple-choice DP (App. B.2): min sum C s.t. sum bits == total; all menus even -> 2-bit units."""
    U = Cm.shape[0]
    units = [m // 2 for m in menu]
    tot = total // 2
    D = np.full(tot + 1, np.inf)
    D[0] = 0.0
    ch = np.zeros((U, tot + 1), dtype=np.int8)
    for u in range(U):
        nd = np.full(tot + 1, np.inf)
        for j, c in enumerate(units):
            cd = np.full(tot + 1, np.inf)
            cd[c:] = D[:-c] + Cm[u, j]
            bt = cd < nd
            nd[bt] = cd[bt]
            ch[u, bt] = j
        D = nd
    s, out = tot, []
    for u in range(U - 1, -1, -1):
        j = int(ch[u, s])
        out.append(menu[j])
        s -= units[j]
    out = out[::-1]
    assert s == 0 and sum(out) == total, (s, sum(out), total)
    return np.array(out), float(D[tot])


res = dict(menu=MENU, rec_layers=REC, heads=H, n_seg=a.n_seg, T=a.T, stride=a.stride, n_snap=nsn, starts=starts,
           snapshots=snaps, median_cost=med, gga_cost=cost_n.tolist(), checks=checks, alloc={}, pivots={}, hist={},
           objective={})
U = NL * H
for bbar, menu in ((4, [2, 4, 6, 8]), (6, [4, 6, 8])):
    cols = [MENU.index(m) for m in menu]
    Cm = C[:, cols]
    b0, obj0 = dp(Cm, menu, bbar * U)                    # Eq. 10 (no pivots, budget b̄|U|)
    r = Cm[np.arange(U), [menu.index(x) for x in b0]]
    piv = np.argsort(-r, kind="stable")[: a.n_piv]        # largest residual risk
    rest = np.setdiff1d(np.arange(U), piv)
    B_int = bbar * U - 8 * a.n_piv                        # pivots replace INT8 heads in the nominal budget (B.1)
    b1, obj1 = dp(Cm[rest], menu, B_int)                 # Eq. 11
    full = np.zeros(U, dtype=int)
    full[rest] = b1
    full[piv] = 16
    res["alloc"][f"gga{bbar}_eq"] = b0.reshape(NL, H).tolist()
    res["alloc"][f"gga{bbar}"] = full.reshape(NL, H).tolist()
    res["pivots"][str(bbar)] = [[REC[int(p) // H], int(p) % H] for p in piv]
    res["hist"][f"gga{bbar}_eq"] = {str(m): int((b0 == m).sum()) for m in menu}
    res["hist"][f"gga{bbar}"] = {str(m): int((full == m).sum()) for m in menu + [16]}
    res["objective"][str(bbar)] = dict(eq=obj0, piv=obj1, B_int=B_int)
    res[f"mean_bits_by_layer_gga{bbar}"] = {str(l): float(full.reshape(NL, H)[i].mean()) for i, l in enumerate(REC)}
    log("bbar", bbar, "hist eq", res["hist"][f"gga{bbar}_eq"], "hist piv", res["hist"][f"gga{bbar}"],
        "pivot layers", sorted({REC[int(p) // H] for p in piv}))
res["paper_table2_4B"] = {"gga4": {"2": 369, "4": 139, "6": 151, "8": 77, "16": 32},
                          "gga6": {"4": 293, "6": 182, "8": 261, "16": 32}}
res["attn_impl"] = impl
json.dump(res, open(os.path.join(a.out, "alloc.json"), "w"))
log("done", checks)
