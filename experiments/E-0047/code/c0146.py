"""E-0047 Part B, C-0146 feasibility on Qwen3.5-4B (GDN heads):
  GGA cost (arXiv:2610.39931 Eq. 5-8: squared writeback-adjoint x squared candidate residual, FP reference trajectory)
  vs the direction count (lost + reversed updates of a simulated quantized-writeback trajectory, weighted per key row
  by the reader's mean q^2), both on the same wikitext calibration segments; exact DP allocation over heads with menu
  {2,4,6,8} at nominal 4 and 6 bits (equal state bytes, no FP16 pivots); disagreement = share of heads whose bits differ.
  Then a 64-prompt lookup check: uniform vs GGA vs direction allocation (writeback regime)."""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import classify, load, log, make_prompts, prefill, run_arm, wiki_paragraphs, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n_seg", type=int, default=8)
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--stride", type=int, default=16)
ap.add_argument("--menu", default="2,4,6,8")
ap.add_argument("--n_eval", type=int, default=64)
ap.add_argument("--seed_eval", type=int, default=470453)
ap.add_argument("--lengths", default="4096,8192,16384")
ap.add_argument("--phases", default="cal,eval")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MENU = [int(x) for x in a.menu.split(",")]

import transformers.models.qwen3_5.modeling_qwen3_5 as mq  # noqa: E402

model, tok, impl = load("Qwen3.5-4B")
from model.hybrid import layer_kinds  # noqa: E402
kinds = layer_kinds(model)
REC = [i for i, k in kinds.items() if k == "recurrent"]
_, LAYERS = __import__("model.hybrid.hybridq", fromlist=["x"]).decoder_layers(model)
H = (model.config.text_config if hasattr(model.config, "text_config") else model.config).linear_num_value_heads
U = len(REC) * H


def fq_multi(x, qmax, dim=-2):
    """x [nb, H, dk, dv]; per-slice qmax [nb,1,1,1]; groups = the whole key dim (state_group 128 = dk)."""
    mn = x.amin(dim, keepdim=True)
    mx = x.amax(dim, keepdim=True)
    sc = ((mx - mn) / qmax).clamp_min(1e-10)
    return torch.round((x - mn) / sc).clamp(min=0).minimum(qmax) * sc + mn


QMAX = torch.tensor([2 ** b - 1 for b in MENU], device="cuda:0", dtype=torch.float32).view(-1, 1, 1, 1)
nb = len(MENU)

if "cal" in a.phases.split(","):
    rec_inputs = []
    orig = mq.torch_chunk_gated_delta_rule

    def patched(query, key, value, g, beta, **kw):
        rec_inputs.append([x.detach() for x in (query, key, value, g, beta)])
        return orig(query, key, value, g=g, beta=beta, **kw)

    mq.torch_chunk_gated_delta_rule = patched
    normin = {}

    def mk_pre(l):
        def pre(mod, args):
            x = args[0]
            if x.requires_grad:
                x.retain_grad()
            normin[l] = x
        return pre

    hooks = [LAYERS[l].linear_attn.norm.register_forward_pre_hook(mk_pre(l)) for l in REC]
    emb = model.get_input_embeddings()
    hooks.append(emb.register_forward_hook(lambda m, i, o: o.detach().requires_grad_(True)))

    text = "\n\n".join(wiki_paragraphs("train"))
    ids_all = tok.encode(text, add_special_tokens=False)
    off = len(ids_all) // 3  # fresh region (the lookup filler draws paragraphs anywhere; calibration is LM text only)
    gga = torch.zeros(len(REC), H, nb, dtype=torch.float64)
    dcnt = torch.zeros(len(REC), H, nb, dtype=torch.float64)
    lost_c = torch.zeros(len(REC), H, nb, dtype=torch.float64)
    rev_c = torch.zeros(len(REC), H, nb, dtype=torch.float64)
    nsnap = 0
    nsteps = 0
    for sgi in range(a.n_seg):
        ids = ids_all[off + sgi * a.T: off + (sgi + 1) * a.T]
        rec_inputs.clear()
        normin.clear()
        with torch.enable_grad():
            out = model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False)
            loss = F.cross_entropy(out.logits[0, :-1].float(), torch.tensor(ids[1:], device="cuda:0"), reduction="sum")
            loss.backward()
        assert len(rec_inputs) == len(REC), (len(rec_inputs), len(REC))
        del out
        T = len(ids)
        for li, l in enumerate(REC):
            q, k, v, g, b = rec_inputs[li]
            hk = q.shape[2]
            q = q[0].float().repeat_interleave(H // hk, dim=1)
            k = k[0].float().repeat_interleave(H // hk, dim=1)
            q = F.normalize(q, dim=-1, eps=1e-6) * q.shape[-1] ** -0.5   # l2norm (rsqrt(sum+eps)) ~ normalize
            k = F.normalize(k, dim=-1, eps=1e-6)
            v = v[0].float()
            gam = g[0].float().exp()      # [T, H]
            bet = b[0].float()
            go = normin[l].grad.view(T, H, -1).float()  # dL/do_t
            dk, dv = k.shape[-1], v.shape[-1]
            # forward FP trajectory, snapshots
            S = torch.zeros(H, dk, dv, device="cuda:0")
            snaps = {}
            for t in range(T):
                S = S * gam[t, :, None, None]
                kv_mem = torch.einsum("hkv,hk->hv", S, k[t])
                S = S + k[t][:, :, None] * ((v[t] - kv_mem) * bet[t][:, None])[:, None, :]
                if t % a.stride == a.stride - 1:
                    snaps[t] = S.clone()
            # backward adjoint: J_t = q_t g_t^T + G_t ; G_{t-1} = gamma_t (J_t - beta_t k_t (k_t^T J_t))
            G = torch.zeros(H, dk, dv, device="cuda:0")
            for t in range(T - 1, -1, -1):
                if t in snaps:  # G^wb_t: future sensitivity of the state written back after step t's readout
                    R = fq_multi(snaps[t].unsqueeze(0).expand(nb, -1, -1, -1), QMAX) - snaps[t]
                    gga[li] += (0.5 * (G.unsqueeze(0) * R) ** 2).sum((-1, -2)).T.double().cpu()
                J = q[t][:, :, None] * go[t][:, None, :] + G
                kJ = torch.einsum("hk,hkv->hv", k[t], J)
                G = gam[t][:, None, None] * (J - bet[t][:, None, None] * k[t][:, :, None] * kJ[:, None, :])
            del snaps
            # direction count on a simulated quantized-writeback trajectory, one per bit width
            w = (q ** 2).mean(0)  # [H, dk] reader sensitivity along key directions
            Sh = torch.zeros(nb, H, dk, dv, device="cuda:0")
            for t in range(T):
                cand = Sh * gam[t, None, :, None, None]
                kv_mem = torch.einsum("bhkv,hk->bhv", cand, k[t])
                cand = cand + k[t][None, :, :, None] * ((v[t][None] - kv_mem) * bet[t][None, :, None])[:, :, None, :]
                newS = fq_multi(cand, QMAX)
                I = cand - Sh
                Rz = newS - Sh
                lost = (I.abs() > 1e-12) & (Rz == 0)
                rev = (Rz * I) < 0
                wl = (w[None, :, :, None] * lost).sum((-1, -2))
                wr = (w[None, :, :, None] * rev).sum((-1, -2))
                lost_c[li] += wl.T.double().cpu()
                rev_c[li] += wr.T.double().cpu()
                Sh = newS
        nsnap += T // a.stride
        nsteps += T
        normin.clear()
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        log("segment", sgi, "loss/tok", float(loss) / (T - 1))
    for h in hooks:
        h.remove()
    mq.torch_chunk_gated_delta_rule = orig
    gga /= nsnap
    lost_c /= nsteps
    rev_c /= nsteps
    dcnt = lost_c + rev_c

    def dp_alloc(C, bbar):
        """exact min sum C[u, j] s.t. sum MENU[j] = bbar * U (all MENU even -> units of 2 bits)."""
        Cn = C.reshape(U, nb).numpy()
        units = [m // 2 for m in MENU]
        tot = int(bbar * U // 2)
        INF = np.inf
        dp = np.full(tot + 1, INF)
        dp[0] = 0.0
        choice = np.zeros((U, tot + 1), dtype=np.int8)
        for u in range(U):
            nd = np.full(tot + 1, INF)
            for j, c in enumerate(units):
                cand = np.full(tot + 1, INF)
                cand[c:] = dp[:-c] + Cn[u, j]
                better = cand < nd
                nd[better] = cand[better]
                choice[u, better] = j
            dp = nd
        s, bits = tot, []
        for u in range(U - 1, -1, -1):
            j = int(choice[u, s])
            bits.append(MENU[j])
            s -= units[j]
        bits = bits[::-1]
        assert s == 0 and sum(bits) == bbar * U, (s, sum(bits))
        return np.array(bits).reshape(len(REC), H)

    res = dict(menu=MENU, rec_layers=REC, heads=H, n_seg=a.n_seg, T=a.T, stride=a.stride, nsnap=nsnap,
               gga_cost=gga.tolist(), dir_count=dcnt.tolist(), lost=lost_c.tolist(), reversed=rev_c.tolist(), alloc={})
    from scipy.stats import spearmanr
    for bbar in (4, 6):
        A1 = dp_alloc(gga, bbar)
        A2 = dp_alloc(dcnt, bbar)
        dis = float((A1 != A2).mean())
        per_layer = {str(l): float((A1[i] != A2[i]).mean()) for i, l in enumerate(REC)}
        res["alloc"][str(bbar)] = dict(gga=A1.tolist(), dir=A2.tolist(), disagreement=dis, disagreement_by_layer=per_layer,
                                       gga_mean_bits_by_layer={str(l): float(A1[i].mean()) for i, l in enumerate(REC)},
                                       dir_mean_bits_by_layer={str(l): float(A2[i].mean()) for i, l in enumerate(REC)},
                                       gga_hist={str(m): int((A1 == m).sum()) for m in MENU},
                                       dir_hist={str(m): int((A2 == m).sum()) for m in MENU})
        log("bbar", bbar, "disagreement", dis, res["alloc"][str(bbar)]["gga_hist"], res["alloc"][str(bbar)]["dir_hist"])
    res["spearman_by_bits"] = {str(m): float(spearmanr(gga[:, :, j].flatten(), dcnt[:, :, j].flatten())[0])
                               for j, m in enumerate(MENU)}
    json.dump(res, open(os.path.join(a.out, "alloc.json"), "w"))

if "eval" in a.phases.split(","):
    res = json.load(open(os.path.join(a.out, "alloc.json")))
    REC_ = res["rec_layers"]
    eos = set(x for x in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")] if isinstance(x, int) and x >= 0)
    arms = {"fp": {}}
    for bbar in (4, 6):
        al = res["alloc"][str(bbar)]
        arms[f"uni{bbar}"] = {"state": {l: bbar for l in REC_}, "regime": "writeback"}
        arms[f"gga{bbar}"] = {"state": {l: al["gga"][i] for i, l in enumerate(REC_)}, "regime": "writeback"}
        arms[f"dir{bbar}"] = {"state": {l: al["dir"][i] for i, l in enumerate(REC_)}, "regime": "writeback"}
    P = make_prompts(tok, a.n_eval, a.seed_eval, [int(x) for x in a.lengths.split(",")], wiki_paragraphs("train"))
    f = os.path.join(a.out, "eval_rows.jsonl")
    open(f, "w").close()
    for k, pr in enumerate(P):
        cache, lg = prefill(model, torch.tensor([pr["ctx_ids"]], device="cuda:0"))
        rows = []
        for an, cfg in arms.items():
            r = run_arm(model, cfg, cache, pr, lg, gen_tokens=6, eos_ids=eos)
            text = tok.decode(r["gen_ids"], skip_special_tokens=True)
            ft, rid = classify(text, pr)
            rows.append(dict(phase="c0146_eval", model="Qwen3.5-4B", pid=pr["pid"], L=pr["L"], n_ctx=pr["n_ctx"], P=pr["P"], arm=an,
                             gold=pr["gold"], gen_text=text, n_gen=len(r["gen_ids"]), ftype=ft, parsed_rec=rid,
                             margin=r["margin"], p_gold_first=r["p_gold_first"], nll=r["nll"], gold_lp=r["gold_lp"],
                             state_relerr={str(i): round(v, 5) for i, v in r["state_relerr"].items()}))
        write_jsonl(f, rows)
        del cache
        torch.cuda.empty_cache()
        if k % 8 == 0:
            log("eval", k, {r["arm"]: (r["ftype"][:5], round(r["nll"], 3)) for r in rows})
log("done")
