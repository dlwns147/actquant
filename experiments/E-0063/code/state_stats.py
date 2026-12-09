"""E-0063 item 5: per-head (s/delta)^2 and gate-decay statistics on 32 WikiText-2 (train) segments, Qwen3.5-4B, BF16,
no rounding. Each segment: prefill 256 tokens, then 64 teacher-forced decode steps through the cache (the store path
the arms round). Per GDN layer, head, step t:
  a_t   = exp(g_t)  (per-head gate retention of that step)
  u_t   = S_t - a_t S_{t-1}   (the delta-rule write of the step)      d_t = S_t - S_{t-1}  (total change)
  s_b   = RTN-b step of the stored S_t (HybridQuant grid: (max - min) / (2^b - 1) per 128 values along d_v)
  ratio_b = (s_b / rms(u_t))^2 per (sequence, head, step) -> median over sequences and steps
  dead_b  = fraction of state elements with |u_t| < s_b / 2 (an RTN store of S_{t-1} + u_t can round u_t away)
  decay_drift_b = (1 - a_t) rms(S_{t-1}) / s_b (shrink of the state per step relative to the grid step)
Also writes hi_heads (per layer, the 2 heads with the largest median ratio_6) for the weyl644 arm (7-bit heads).
--smoke: 2 segments, 4 steps.
"""
import argparse, json, math, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as mq
from transformers import cache_utils
from arms import make_cache

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--nseg", type=int, default=32)
p.add_argument("--prefill", type=int, default=256)
p.add_argument("--steps", type=int, default=64)
p.add_argument("--n_hi", type=int, default=2)
a = p.parse_args()

from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
txt = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"]
ids = tok("".join(txt[:20000]), return_tensors="pt").input_ids[0]
L = a.prefill + a.steps + 1
stride = (len(ids) - L) // a.nseg
seg = torch.stack([ids[i * stride: i * stride + L] for i in range(a.nseg)]).cuda()
print(f"{len(ids)} tokens, {a.nseg} segments of {L}, stride {stride}", flush=True)

cur = {"g": None}
orig_rec = mq.torch_recurrent_gated_delta_rule


def rec_wrap(*args, **kw):
    cur["g"] = kw["g"].detach()          # [B, 1, H] log retention of this step
    return orig_rec(*args, **kw)


mq.torch_recurrent_gated_delta_rule = rec_wrap
prev, acc, phase = {}, {}, {"decode": False}
Lin = cache_utils.LinearAttentionLayer
orig_upd = Lin.update_recurrent_state


def add(layer, k, v):                    # v: [B, H] tensor per step
    acc.setdefault(layer, {}).setdefault(k, []).append(v.float().cpu())


def upd(self, S, state_idx=0, **kw):
    li = self._e63_idx
    Sf = S.float()
    if phase["decode"] and li in prev:
        P = prev[li]
        at = cur["g"][:, 0].exp().float()                 # [B, H]
        u = Sf - at[:, :, None, None] * P
        d = Sf - P
        B, H, dk, dv = Sf.shape
        rng = Sf.reshape(B, H, dk, dv // 128, 128)
        s8 = ((rng.amax(-1) - rng.amin(-1)) / 255.).clamp_min(1e-12)       # [B,H,dk,dv/128]
        rms_u = u.pow(2).mean((-1, -2)).sqrt()
        rms_d = d.pow(2).mean((-1, -2)).sqrt()
        rms_P = P.pow(2).mean((-1, -2)).sqrt()
        s8m = s8.mean((-1, -2))
        add(li, "a", at); add(li, "s8", s8m); add(li, "rms_u", rms_u); add(li, "rms_d", rms_d); add(li, "rms_S", rms_P)
        s8e = s8.repeat_interleave(128, dim=-1)                              # [B,H,dk,dv]
        for b, f in ((8, 1.0), (6, 255. / 63.)):
            add(li, f"ratio{b}", (s8m * f / rms_u.clamp_min(1e-20)).pow(2))
            add(li, f"dead{b}", (u.abs() < s8e * f / 2).float().mean((-1, -2)))
            add(li, f"drift{b}", (1 - at) * rms_P / (s8m * f))
    prev[li] = Sf.clone()
    return orig_upd(self, S, state_idx=state_idx, **kw)


Lin.update_recurrent_state = upd
t0 = time.time()
with torch.no_grad():
    cache = make_cache(model)
    phase["decode"] = False
    model(input_ids=seg[:, :a.prefill], past_key_values=cache, use_cache=True)
    phase["decode"] = True
    for t in range(a.steps):
        model(input_ids=seg[:, a.prefill + t: a.prefill + t + 1], past_key_values=cache, use_cache=True)
print(f"forward done {time.time() - t0:.1f}s", flush=True)

res = {"model": a.model, "nseg": a.nseg, "prefill": a.prefill, "steps": a.steps, "corpus": "wikitext-2-raw-v1 train",
       "layers": {}}
qs = lambda x, q: float(torch.quantile(x.reshape(-1), q))
for li, d in sorted(acc.items()):
    T = {k: torch.stack(v) for k, v in d.items()}       # [steps, B, H]
    H = T["a"].shape[-1]
    lay = {}
    for k, v in T.items():
        v = v.permute(2, 0, 1).reshape(H, -1)           # [H, steps*B]
        lay[k + "_median"] = v.median(1).values.tolist()
    a_ = T["a"].permute(2, 0, 1).reshape(H, -1)
    lay["a_p10"] = torch.quantile(a_, 0.10, dim=1).tolist()
    lay["a_p90"] = torch.quantile(a_, 0.90, dim=1).tolist()
    lay["mem_len_median"] = (1 / (1 - a_).clamp_min(1e-6)).median(1).values.tolist()
    res["layers"][str(li)] = lay
r6 = {li: torch.tensor(l["ratio6_median"]) for li, l in res["layers"].items()}
res["hi_heads"] = {li: torch.argsort(v, descending=True)[:a.n_hi].tolist() for li, v in r6.items()}
allh = lambda k: torch.tensor([x for l in res["layers"].values() for x in l[k]])
res["summary_over_heads"] = {k: {q: qs(allh(k), p) for q, p in (("p10", .1), ("p50", .5), ("p90", .9), ("max", 1.))}
                             for k in ("ratio8_median", "ratio6_median", "dead8_median", "dead6_median", "drift8_median",
                                       "drift6_median", "a_median", "mem_len_median", "rms_u_median", "s8_median")}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res["summary_over_heads"], indent=1))
print("hi_heads", res["hi_heads"])
