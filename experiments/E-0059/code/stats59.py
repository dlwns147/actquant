"""E-0059 step 1: layout and spike statistics in BF16 and base3 (and base2 when --bits includes it).

Prompts: the first 16 MK-NIAH 16K and the first 16 lookup 8K development items, each truncated to its first --T context
tokens (one forward, no cache). Per full-attention layer j:
  - top-4 |h| entries (token, channel, value) of the residual stream at the input of layer j;
  - direct decomposition of h_j at those entries into embedding + per-layer mixer-output (GDN out_proj / attn o_proj)
    + per-layer MLP down_proj contributions (the residual stream is a sum of these);
  - ablation: zero the out_proj output, or the down_proj output, of layer j-1 (the GDN layer just before j) and
    re-measure |h_j| at the same entries and the new top-4 magnitude;
  - sink attention mass: for 128 query positions evenly spaced in [64, T), softmax(q k^T / sqrt(d)) mass on token 0
    and on the spike token positions, averaged over heads (computed beside the stock sdpa call, which is unchanged).
Writes results/<out>/stats.json and spike_writers.json (writer per pre-attention layer = the tensor whose ablation
removes the larger share of the top-4 magnitude, averaged over the 32 prompts).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common59 import (WeightArms, decoder_layers, layer_kinds, load_model, log, make_lk, make_mk,  # noqa: E402
                      wiki_paragraphs)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=16, help="prompts per task")
ap.add_argument("--T", type=int, default=4096)
ap.add_argument("--bits", default="16,3")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t_start = time.time()

model, tok, impl = load_model()
cfg = getattr(model.config, "text_config", None) or model.config
kinds = layer_kinds(model)
_, layers = decoder_layers(model)
ATT = [i for i, k in kinds.items() if k == "attention"]
L0 = layers[ATT[0]].self_attn
layout = dict(layer_types=list(cfg.layer_types), kinds={str(k): v for k, v in kinds.items()}, full_attention=ATT,
              attn_output_gate=bool(getattr(cfg, "attn_output_gate", False)),
              q_proj_out=L0.q_proj.out_features, heads_x_headdim=cfg.num_attention_heads * cfg.head_dim,
              gate_in_q_proj=L0.q_proj.out_features == 2 * cfg.num_attention_heads * cfg.head_dim,
              pre_attention_layers=[j - 1 for j in ATT], hidden=cfg.hidden_size, n_layers=cfg.num_hidden_layers)
log("layout", layout)
wa = WeightArms(model, bits=tuple(int(b) for b in a.bits.split(",") if int(b) < 16))
paras = wiki_paragraphs("train")
P = make_mk(tok, paras, n=a.n) + make_lk(tok, paras, n=a.n)


class Stop(Exception):
    pass


def mixer(l):
    return layers[l].linear_attn.out_proj if kinds[l] == "recurrent" else layers[l].self_attn.o_proj


# --- sink mass beside sdpa
SINK = {"on": False, "store": {}, "spk": {}}
orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]


def sdpa_sink(module, query, key, value, attention_mask, **kw):
    out = orig_sdpa(module, query, key, value, attention_mask, **kw)
    if SINK["on"]:
        T = query.shape[-2]
        qi = torch.linspace(64, T - 1, 128, device=query.device).long()
        rep = query.shape[1] // key.shape[1]
        K = key.repeat_interleave(rep, 1).float()
        s = (query[:, :, qi].float() @ K.transpose(-1, -2)) * kw.get("scaling", query.shape[-1] ** -0.5)
        s = s.masked_fill(torch.arange(T, device=s.device)[None, :] > qi[:, None], float("-inf"))
        p = s.softmax(-1)  # [1, H, 128, T]
        spk = SINK["spk"].get(module.layer_idx, [0])
        SINK["store"][module.layer_idx] = dict(
            sink0=float(p[..., 0].mean()), spike_tokens=float(p[..., spk].sum(-1).mean()),
            sink0_per_head=[round(float(x), 4) for x in p[..., 0].mean((0, 2))])
    return out


ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_sink


@torch.no_grad()
def run(ids, stop_at=None, ablate=None):
    """One forward; returns {layer: input hidden [T, H] fp32} for full-attn layers (and every layer's mixer / MLP
    outputs when stop_at is None). ablate = module whose output is zeroed."""
    hs, mo, do, hooks = {}, {}, {}, []
    for l in range(len(layers)):
        def pre(m, args, kwargs, l=l):
            if l in ATT:
                h = args[0] if args else kwargs["hidden_states"]
                hs[l] = h[0].float()
            if stop_at is not None and l == stop_at:
                raise Stop
        hooks.append(layers[l].register_forward_pre_hook(pre, with_kwargs=True))
        if stop_at is None:
            hooks.append(mixer(l).register_forward_hook(lambda m, i, o, l=l: mo.__setitem__(l, o[0].float())))
            hooks.append(layers[l].mlp.down_proj.register_forward_hook(
                lambda m, i, o, l=l: do.__setitem__(l, o[0].float())))
    if ablate is not None:
        hooks.append(ablate.register_forward_hook(lambda m, i, o: torch.zeros_like(o)))
    emb = {}
    hooks.append(model.get_input_embeddings().register_forward_hook(lambda m, i, o: emb.__setitem__(0, o[0].float())))
    try:
        model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False, logits_to_keep=1)
    except Stop:
        pass
    finally:
        for h in hooks:
            h.remove()
    return hs, mo, do, emb.get(0)


def top4(h):
    v, idx = h.abs().flatten().topk(4)
    C = h.shape[1]
    return [(int(i // C), int(i % C), float(h.flatten()[i])) for i in idx]


res = dict(layout=layout, T=a.T, prompts=[p["pid"] for p in P], per_bits={})
for bits in [int(b) for b in a.bits.split(",")]:
    wa.set({"base": bits})
    rows = []
    for k, pr in enumerate(P):
        t0 = time.time()
        ids = pr["ctx_ids"][:a.T]
        SINK["on"], SINK["store"] = False, {}
        hs, mo, do, emb = run(ids)
        per = {}
        for j in ATT:
            tp = top4(hs[j])
            SINK["spk"][j] = sorted({t for t, _, _ in tp})
            tt = torch.tensor([t for t, _, _ in tp], device="cuda:0")
            cc = torch.tensor([c for _, c, _ in tp], device="cuda:0")
            base_mag = hs[j][tt, cc].abs()
            dec = dict(emb=[round(float(x), 3) for x in emb[tt, cc]],
                       mixer={str(l): [round(float(x), 3) for x in mo[l][tt, cc]] for l in range(j)},
                       mlp={str(l): [round(float(x), 3) for x in do[l][tt, cc]] for l in range(j)})
            abl = {}
            for nm, mod in (("out_proj", mixer(j - 1)), ("down_proj", layers[j - 1].mlp.down_proj)):
                h2, _, _, _ = run(ids, stop_at=j, ablate=mod)
                m2 = h2[j][tt, cc].abs()
                abl[nm] = dict(mag_at_coords=[round(float(x), 3) for x in m2],
                               reduction=float(1 - m2.sum() / base_mag.sum()),
                               new_top4=[round(abs(x[2]), 3) for x in top4(h2[j])])
            per[str(j)] = dict(top4=tp, decomposition=dec, ablation=abl,
                               channel_max_rms=float(hs[j].abs().max() / hs[j].pow(2).mean().sqrt()))
        SINK["on"], SINK["store"] = True, {}
        run(ids)
        SINK["on"] = False
        for j in ATT:
            per[str(j)]["sink"] = SINK["store"][j]
        rows.append(dict(pid=pr["pid"], task=pr["task"], layers=per))
        log(bits, k, pr["pid"], f"{time.time() - t0:.1f}s",
            {j: (per[str(j)]["top4"][0][:2], round(per[str(j)]["top4"][0][2], 1),
                 round(per[str(j)]["ablation"]["out_proj"]["reduction"], 2),
                 round(per[str(j)]["ablation"]["down_proj"]["reduction"], 2),
                 round(per[str(j)]["sink"]["sink0"], 3)) for j in ATT})
    res["per_bits"][str(bits)] = rows
    torch.cuda.empty_cache()

wa.set({"base": 16})
# writers (from BF16)
r16 = res["per_bits"]["16"]
writers, summ = [], {}
for j in ATT:
    ro = sum(r["layers"][str(j)]["ablation"]["out_proj"]["reduction"] for r in r16) / len(r16)
    rd = sum(r["layers"][str(j)]["ablation"]["down_proj"]["reduction"] for r in r16) / len(r16)
    w = f"{j - 1}.linear_attn.out_proj" if ro >= rd else f"{j - 1}.mlp.down_proj"
    writers.append(w)
    summ[str(j)] = dict(red_out_proj=ro, red_down_proj=rd, writer=w)
res["writer_summary"] = summ
res["sec"] = time.time() - t_start
json.dump(res, open(os.path.join(a.out, "stats.json"), "w"))
json.dump(dict(writers=writers, summary=summ), open(os.path.join(a.out, "spike_writers.json"), "w"), indent=1)
log("writers", summ, "sec", round(res["sec"]))
