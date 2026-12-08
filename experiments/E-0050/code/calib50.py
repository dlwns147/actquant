"""E-0050 calibration of the two new per-head scores, then the SAME two-stage DP as E-0049 (same 32 FP16 pivots chosen
by GGA's preliminary step, same menus and B_int); only the per-head cost differs between GGA, DIR and ACC.

DIR (no gradients, unlabeled free-running decode): 32 WikiText-2 train prefixes (E-0049's segment starts, first t0
tokens) are continued by the FP model, greedy, T - t0 tokens (no labels). On those decode steps, per GDN layer, with the
FP activations fixed (as in GGA), the state is run under writeback at each candidate width b (every head at b), from
S_t0 = Q(S_fp). Per step and element: u = S_cand - S_prev, r = Q(S_cand) - S_prev; lost / reversed per common50.cats.
  DIR(h, b) = sum_i omega_dec(h, i) * share_{t, j}(lost or reversed)(h, i, j; b),
  omega_dec(h, i) = mean over decode steps of (A_t^T q_t)_i^2 (the reader's sensitivity along key direction i).
ACC (rival R2): on E-0049's GGA calibration segments (WikiText-2 train, 32 x T, same starts), CE-sum loss, GGA's adjoint
G^wb_t (Eq. 6); the state runs under writeback at width b from t0 on; at every stride-th position t >= t0:
  ACC(h, b) = mean_t 1/2 || G^wb_t (.) (S^b_t - S^fp_t) ||_F^2   (accumulated quantized-writeback deviation, no direction)."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common50 import CAL49, EXP, MENU, WB, _prep, cats, install, load, log, q_state, q_step, wiki_text
import common49 as c49

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=EXP + "/results/calib")
ap.add_argument("--n_seg", type=int, default=32)
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--t0", type=int, default=1024)
ap.add_argument("--stride", type=int, default=8)
ap.add_argument("--gen_bs", type=int, default=16)
ap.add_argument("--n_mech_heads", type=int, default=64)
ap.add_argument("--parts", default="dir,acc,dp")
ap.add_argument("--wait", type=int, default=0, help="seconds the dp part waits for dir.pt / acc.pt")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
PARTS = a.parts.split(",")
dev = "cuda:0"
t_start = time.time()

model, tok, impl = load()
layers, REC = install(model)
cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
H, dk = cfg.linear_num_value_heads, cfg.linear_key_head_dim
NL = len(REC)
alloc49 = json.load(open(os.path.join(CAL49, "alloc.json")))
assert alloc49["rec_layers"] == REC
w49 = torch.load(os.path.join(CAL49, "w.pt"))
W = {li: w49[li].to(dev).float() for li in range(NL)}
starts = alloc49["starts"][: a.n_seg]
BITS = torch.tensor(MENU, device=dev).view(-1, 1).expand(len(MENU), H)
NB = len(MENU)
checks = {}


def fp_state_at(raw, t):
    """FP state after the first t tokens (stock chunk kernel, as in E-0049's prefill)."""
    q, k, v, g, b = [x[:, :t] for x in raw]
    _, st = c49._ORIG["chunk"](q, k, v, g=g, beta=b, initial_state=None, output_final_state=True,
                               use_qk_l2norm_in_kernel=True)
    return st[0].float()   # [H, dk, dv]


def step_fp(S, t, q, k, v, b, gam):
    S = S * gam[t][:, None, None]
    kv = torch.einsum("...hkv,hk->...hv", S, k[t])
    return S + k[t][:, :, None] * ((v[t] - kv) * b[t][:, None])[..., None, :]


ids_all = None
if "dir" in PARTS or "acc" in PARTS:
    ids_all = tok.encode(wiki_text("train"), add_special_tokens=False)

# ------------------------------------------------------------------------------------------------------------ DIR
if "dir" in PARTS:
    eos = [x for x in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(x, int) and x >= 0]
    seqs = []
    WB.active = False
    for s0 in range(0, a.n_seg, a.gen_bs):
        pre = torch.tensor([ids_all[s: s + a.t0] for s in starts[s0: s0 + a.gen_bs]], device=dev)
        with torch.no_grad():
            out = model.generate(input_ids=pre, attention_mask=torch.ones_like(pre), max_new_tokens=a.T - a.t0,
                                 min_new_tokens=a.T - a.t0, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=eos[0])
        seqs += out.tolist()
        log("dir: generated", len(seqs), "continuation sample:", repr(tok.decode(out[0, a.t0: a.t0 + 40])))
    json.dump(dict(starts=starts, t0=a.t0, T=a.T, seqs=seqs), open(os.path.join(a.out, "dir_sequences.json"), "w"))
    lost_sh = torch.zeros(NL, NB, H, dk, dtype=torch.float64, device=dev)
    rev_sh = torch.zeros_like(lost_sh)
    omega = torch.zeros(NL, H, dk, dtype=torch.float64, device=dev)
    nstep = 0
    for si, ids in enumerate(seqs):
        WB.capture = []
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        caps = WB.capture
        WB.capture = None
        with torch.no_grad():
            for li in range(NL):
                raw = caps[li]
                q, k, v, b, gg = _prep(*raw)
                q, k, v, b, gam = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), b[0].T, gg[0].T.exp()
                Sfp = fp_state_at(raw, a.t0)
                S, _ = q_step(Sfp.unsqueeze(0).expand(NB, -1, -1, -1).contiguous(), BITS, W[li])
                if si == 0 and li == 0:   # q_step must equal E-0049's q_state exactly
                    Sref = q_state(Sfp.unsqueeze(0).expand(NB, -1, -1, -1).contiguous(), BITS, W[li])
                    checks["q_step_vs_q_state_maxabs"] = float((S - Sref).abs().max())
                for t in range(a.t0, a.T):
                    aq = gam[t][:, None] * (q[t] - b[t][:, None] * k[t] * (k[t] * q[t]).sum(-1, keepdim=True))
                    omega[li] += aq.double() ** 2
                    Sc = step_fp(S, t, q, k, v, b, gam)
                    Qs, st = q_step(Sc, BITS, W[li])
                    lost, rev = cats(Sc - S, Qs - S, st)
                    lost_sh[li] += lost.double().mean(-1)
                    rev_sh[li] += rev.double().mean(-1)
                    S = Qs
        nstep += a.T - a.t0
        log("dir seg", si, f"{time.time() - t_start:.0f}s", "lost share b4 L0", float(lost_sh[0, 1].mean() / nstep),
            "rev share b4 L0", float(rev_sh[0, 1].mean() / nstep))
    lost_sh /= nstep
    rev_sh /= nstep
    omega /= nstep
    dir_cost = (omega[:, None] * (lost_sh + rev_sh)).sum(-1)   # [NL, NB, H]
    torch.save(dict(lost_share=lost_sh.float().cpu(), rev_share=rev_sh.float().cpu(), omega_dec=omega.float().cpu(),
                    dir_cost=dir_cost.permute(0, 2, 1).contiguous().cpu(), nstep=nstep, checks=checks), os.path.join(a.out, "dir.pt.tmp"))
    os.replace(os.path.join(a.out, "dir.pt.tmp"), os.path.join(a.out, "dir.pt"))
    log("dir done", f"{time.time() - t_start:.0f}s")

# ------------------------------------------------------------------------------------------------------------ ACC
if "acc" in PARTS:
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
    acc = torch.zeros(NL, NB, H, dtype=torch.float64, device=dev)
    npos = 0
    pos = list(range(a.t0 + a.stride - 1, a.T, a.stride))
    for si, s in enumerate(starts):
        ids = ids_all[s: s + a.T]
        WB.capture = []
        normin.clear()
        with torch.enable_grad():
            out = model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
            loss = F.cross_entropy(out.logits[0, :-1].float(), torch.tensor(ids[1:], device=dev), reduction="sum")
            loss.backward()
        del out
        caps = WB.capture
        WB.capture = None
        T = len(ids)
        with torch.no_grad():
            for li, l in enumerate(REC):
                raw = [x.detach() for x in caps[li]]
                q, k, v, b, gg = _prep(*raw)
                q, k, v, b, gam = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), b[0].T, gg[0].T.exp()
                go = normin[l].grad.view(T, H, -1).float()
                # adjoint (GGA Eq. 6), G^wb_t stored at the scored positions
                G = torch.zeros(H, dk, v.shape[-1], device=dev)
                Gs = {}
                ps = set(pos)
                for t in range(T - 1, a.t0 - 1, -1):
                    if t in ps:
                        Gs[t] = G.clone()
                    J = q[t][:, :, None] * go[t][:, None, :] + G
                    kJ = torch.einsum("hk,hkv->hv", k[t], J)
                    G = gam[t][:, None, None] * (J - b[t][:, None, None] * k[t][:, :, None] * kJ[:, None, :])
                Sfp = fp_state_at(raw, a.t0)
                Sq = q_state(Sfp.unsqueeze(0).expand(NB, -1, -1, -1).contiguous(), BITS, W[li])
                for t in range(a.t0, T):
                    Sfp = step_fp(Sfp, t, q, k, v, b, gam)
                    Sq = q_state(step_fp(Sq, t, q, k, v, b, gam), BITS, W[li])
                    if t in ps:
                        acc[li] += (0.5 * (Gs[t].unsqueeze(0) * (Sq - Sfp)) ** 2).sum((-1, -2)).double()
                del Gs
        npos += len(pos)
        normin.clear()
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        log("acc seg", si, "loss/tok", float(loss) / (T - 1), f"{time.time() - t_start:.0f}s")
    for h in hooks:
        h.remove()
    acc /= npos
    torch.save(dict(acc_cost=acc.permute(0, 2, 1).contiguous().cpu(), npos=npos), os.path.join(a.out, "acc.pt.tmp"))
    os.replace(os.path.join(a.out, "acc.pt.tmp"), os.path.join(a.out, "acc.pt"))
    log("acc done", f"{time.time() - t_start:.0f}s")


# ------------------------------------------------------------------------------------------------------------ DP
def dp(Cm, menu, total):
    """E-0049's exact multiple-choice DP (copied unchanged from E-0049 code/calib.py)."""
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


def norm_cost(c):
    c = np.asarray(c, dtype=np.float64)
    pos = c[c > 0]
    return c / (np.median(pos) if pos.size else 1.0)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


if "dp" in PARTS:
    for f in ("dir.pt", "acc.pt"):   # the other calibration part may run in a parallel job
        t_w = time.time()
        while not os.path.exists(os.path.join(a.out, f)):
            if time.time() - t_w > a.wait:
                raise SystemExit(f"no {f}")
            time.sleep(30)
    time.sleep(5)
    U = NL * H
    checks.update(torch.load(os.path.join(a.out, "dir.pt")).get("checks", {}))
    costs = {"gga": np.asarray(alloc49["gga_cost"]).reshape(U, NB),
             "dir": norm_cost(torch.load(os.path.join(a.out, "dir.pt"))["dir_cost"].numpy()).reshape(U, NB),
             # (dir.pt also carries the q_step == q_state check of the dir job)
             "acc": norm_cost(torch.load(os.path.join(a.out, "acc.pt"))["acc_cost"].numpy()).reshape(U, NB)}
    res = dict(menu=MENU, rec_layers=REC, heads=H, n_seg=a.n_seg, T=a.T, t0=a.t0, stride=a.stride, attn_impl=impl,
               alloc={}, hist={}, objective={}, checks=checks, cost={k: v.reshape(NL, H, NB).tolist() for k, v in costs.items()})
    for bbar, menu in ((4, [2, 4, 6, 8]), (6, [4, 6, 8])):
        cols = [MENU.index(m) for m in menu]
        piv = np.array([REC.index(l) * H + h for l, h in alloc49["pivots"][str(bbar)]])
        rest = np.setdiff1d(np.arange(U), piv)
        B_int = bbar * U - 8 * len(piv)
        assert B_int == alloc49["objective"][str(bbar)]["B_int"]
        for name in ("gga", "dir", "acc"):
            b1, obj = dp(costs[name][:, cols][rest], menu, B_int)
            full = np.zeros(U, dtype=int)
            full[rest] = b1
            full[piv] = 16
            key = f"{name}{bbar}"
            if name == "gga":   # the DP copy must reproduce E-0049's faithful GGA allocation
                ref = np.asarray(alloc49["alloc"][key]).reshape(U)
                checks[f"dp_reproduces_{key}"] = int((ref == full).sum()) == U
                checks[f"dp_{key}_mismatch_heads"] = int((ref != full).sum())
                continue
            res["alloc"][key] = full.reshape(NL, H).tolist()
            res["hist"][key] = {str(m): int((full == m).sum()) for m in menu + [16]}
            res["objective"][key] = obj
            ref = np.asarray(alloc49["alloc"][f"gga{bbar}"]).reshape(U)
            res[f"disagree_{key}_vs_gga{bbar}"] = dict(n_heads=int((ref != full).sum()),
                                                       mean_abs_bits=float(np.abs(ref - full).mean()))
            log("bbar", bbar, key, "hist", res["hist"][key], "heads differing from gga", int((ref != full).sum()))
        # rank agreement of the three scores (on the bbar menu's middle candidate: 4 bits @4, 6 bits @6)
        j = MENU.index(bbar)
        res[f"spearman_{bbar}bit"] = {f"{x}_{y}": spearman(costs[x][:, j], costs[y][:, j])
                                      for x, y in (("dir", "gga"), ("acc", "gga"), ("dir", "acc"))}
    # mechanism heads: the n largest |dir4 - gga4| bit disagreements (ties: larger GGA-vs-DIR normalized cost gap, then id)
    g4 = np.asarray(alloc49["alloc"]["gga4"]).reshape(U)
    d4 = np.asarray(res["alloc"]["dir4"]).reshape(U)
    diff = np.abs(g4 - d4)
    j4 = MENU.index(4)
    gap = np.abs(costs["gga"][:, j4] - costs["dir"][:, j4])
    order = sorted(range(U), key=lambda u: (-diff[u], -gap[u], u))[: a.n_mech_heads]
    res["mech_heads"] = [[REC[u // H], u % H, int(g4[u]), int(d4[u])] for u in order]
    res["mech_heads_min_disagreement"] = int(diff[order[-1]])
    json.dump(res, open(os.path.join(a.out, "alloc50.json"), "w"))
    log("dp done", checks, "mech heads min |diff|", res["mech_heads_min_disagreement"], res.get("spearman_4bit"))
log("calib50 done", f"{time.time() - t_start:.0f}s")
