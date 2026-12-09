"""E-0069 runner: release-arm signal, KV-rows-only splice and its reciprocal (Qwen3.5-2B, BF16 W / KV, FP32 states).

Per batch of documents (equal length, no padding):
  prefill 4096 tokens in FP (one prefill, its cache deep-copied for every stream);
  stream  = teacher-forced decode of S = 2048 steps; step i feeds token 4096+i and scores token 4097+i.
  A perturbed stream stores the recurrent (GDN) state of its layers at b-bit RTN after every decode step i < T_r
  (prefill state FP; the next step reads the stored state, as HybridQuant's store hook). Before step T_r the cache is
  snapshotted and the perturbed layers' states are restored to the FP stream's states at the same point (release);
  every other recurrent / conv state and every KV row stays as the perturbed run left it.
  Splices (from the l0q4 stream, steps T_r..S-1):
    kvswap  perturbed (released) snapshot, attention KV rows of positions >= 4096 replaced by the FP snapshot's rows
    recip   FP snapshot, attention KV rows of positions >= 4096 replaced by the perturbed snapshot's rows
    noop_fp / noop_l0q4 (--noop): a snapshot spliced with its own rows; must reproduce the stream's NLL bit for bit.
  The two lockstep streams of the prereg are realised as sequential streams of one batch with snapshots at T_r
  (identical inputs and positions; the splice reads both snapshots).
RTN grid: asymmetric uniform, one (fp32 scale, integer zero) per 128 values along d_v (== E-0064 arms.quant / deq,
copied so this folder is self-contained; sanity.py checks the copy against E-0064's function).
Effective half-lives (addition, labelled in the report): during the FP stream the module function
torch_recurrent_gated_delta_rule is wrapped; for every GDN layer an error tensor E (init: the 4-bit RTN error of the
state read at decode step 0) is propagated by the linear part of the gated delta rule, E <- a_t E - b_t k_t (k_t^T a_t E)
(gate a_t, write strength b_t, l2-normalised key k_t), and ||E_t|| per head is recorded every step: the persistence of a
state error including the delta-rule erasure, which the gate-only half-life ignores.
Recorded per step and stream: NLL of the target, top1-top2 logit margin, argmax token; per GDN layer / doc / head
the mean log-gate g over the FP stream's decode steps (half-lives); wall time per stream.
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import transformers.models.qwen3_5.modeling_qwen3_5 as qm

P, S, TR, G = 4096, 2048, 1024, 128
ARMS = {"fp": ([], 0), "l0q4": ([0], 4), "l12q4": ([1, 2], 4), "l20q4": ([20], 4), "l0q6": ([0], 6)}


def rtn(x, bits):
    """x fp32 [..., d_v]; groups of G along the last dim; returns the dequantized tensor (same shape, fp32)."""
    xf = x.float().reshape(-1, G)
    qmax = 2 ** bits - 1
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    scale = ((mx - mn) / qmax).clamp_min(1e-8)
    zero = torch.round(-mn / scale)
    q = (torch.round(xf / scale) + zero).clamp_(0, qmax)
    return ((q - zero) * scale).view_as(x)


class ErrTrack:
    on, calls, i, order, E, norms = False, 0, 0, [], {}, {}

    @classmethod
    def reset(cls, order):
        cls.order, cls.E, cls.norms, cls.i = order, {}, {}, 0

    @classmethod
    def update(cls, key, g, beta, initial_state):
        layer = cls.order[cls.i % len(cls.order)]
        cls.i += 1
        cls.calls += 1
        k = qm.l2norm(key[:, 0].float(), dim=-1)                       # [B, H, dk]
        a = g[:, 0].float().exp()[..., None, None]                     # [B, H, 1, 1]
        b = beta[:, 0].float()[..., None, None]
        if layer not in cls.E:
            st = initial_state.float()
            cls.E[layer] = rtn(st, 4) - st
            cls.norms[layer] = [cls.E[layer].flatten(2).norm(dim=-1)]
        E = cls.E[layer] * a
        E = E - b * k[..., None] * (k[..., None] * E).sum(-2, keepdim=True)
        cls.E[layer] = E
        cls.norms[layer].append(E.flatten(2).norm(dim=-1))


_orig_rec = qm.torch_recurrent_gated_delta_rule


def _rec_wrapped(query, key, value, g, beta, initial_state=None, output_final_state=False, **kw):
    out = _orig_rec(query, key, value, g=g, beta=beta, initial_state=initial_state,
                    output_final_state=output_final_state, **kw)
    if ErrTrack.on:
        ErrTrack.update(key, g, beta, initial_state)
    return out


qm.torch_recurrent_gated_delta_rule = _rec_wrapped


def load(path):
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    return m.eval()


def gdn_modules(model):
    return {m.layer_idx: m for n, m in model.named_modules() if n.endswith("linear_attn")}


def attn_layers(cache):
    return [i for i, l in enumerate(cache.layers) if getattr(l, "keys", None) is not None and l.keys.numel() > 0]


class Rec:
    def __init__(self, B, dev):
        self.nll = torch.full((B, S), float("nan"), device=dev)
        self.margin = torch.full((B, S), float("nan"), device=dev)
        self.argmax = torch.full((B, S), -1, dtype=torch.int32, device=dev)

    def add(self, i, logits, tgt):
        lf = logits.float()
        self.nll[:, i] = torch.logsumexp(lf, -1) - lf.gather(1, tgt[:, None])[:, 0]
        t2 = lf.topk(2, -1)
        self.margin[:, i] = t2.values[:, 0] - t2.values[:, 1]
        self.argmax[:, i] = t2.indices[:, 0].int()

    def np(self):
        return dict(nll=self.nll.cpu().numpy(), margin=self.margin.cpu().numpy().astype(np.float16),
                    argmax=self.argmax.cpu().numpy())


@torch.no_grad()
def run_stream(model, cache, ids, start, layers=(), bits=0, release_from=None, snap=False):
    """Decode steps start..S-1 in place on `cache`. Returns (Rec, snapshot at T_r or None)."""
    B = ids.shape[0]
    rec, out_snap = Rec(B, ids.device), None
    for i in range(start, S):
        if i == TR and start < TR:
            if release_from is not None:
                for l in layers:
                    cache.layers[l].recurrent_states[0].copy_(release_from.layers[l].recurrent_states[0])
            if snap:
                out_snap = copy.deepcopy(cache)
        logits = model(input_ids=ids[:, P + i:P + i + 1], past_key_values=cache, use_cache=True).logits[:, -1]
        rec.add(i, logits, ids[:, P + i + 1])
        if layers and i < TR:
            for l in layers:
                st = cache.layers[l].recurrent_states[0]
                st.copy_(rtn(st, bits).to(st.dtype))
    return rec, out_snap


def splice(dst_snap, src_snap):
    """Copy of dst_snap whose attention KV rows of positions >= P come from src_snap (prefill rows checked equal)."""
    c = copy.deepcopy(dst_snap)
    for l in attn_layers(c):
        a, b = c.layers[l], src_snap.layers[l]
        assert a.keys.shape == b.keys.shape and a.keys.shape[2] == P + TR, (a.keys.shape, b.keys.shape)
        assert torch.equal(a.keys[:, :, :P], b.keys[:, :, :P]) and torch.equal(a.values[:, :, :P], b.values[:, :, :P])
        a.keys[:, :, P:] = b.keys[:, :, P:]
        a.values[:, :, P:] = b.values[:, :, P:]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--split", default="unit")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noop", default="first", choices=["all", "first", "none"])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    d = torch.load(a.docs)
    sel = [j for j, m in enumerate(d["meta"]) if m["split"] == a.split]
    if a.limit:
        sel = sel[:a.limit]
    model = load(os.environ["M2B"])
    gdn = gdn_modules(model)
    gsum = {}

    def hook(layer):
        mod = gdn[layer]

        def f(_m, _inp, out):
            if out.shape[1] == 1 and hook.on:
                g = -mod.A_log.float().exp() * F.softplus(out.float() + mod.dt_bias)   # [B, 1, H]
                gsum[layer] = gsum.get(layer, 0) + g[:, 0]
        return f
    hook.on = False
    hs = [gdn[l].in_proj_a.register_forward_hook(hook(l)) for l in sorted(gdn)]
    timing = []
    for bi, b0 in enumerate(range(0, len(sel), a.batch)):
        idx = sel[b0:b0 + a.batch]
        ids = d["ids"][idx].cuda()
        B = len(idx)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            base = model(input_ids=ids[:, :P], use_cache=True, logits_to_keep=1).past_key_values
        torch.cuda.synchronize(); timing.append(dict(batch=bi, B=B, stream="prefill", steps=0, sec=time.time() - t0))
        print(f"batch {bi} B={B} prefill {timing[-1]['sec']:.1f}s", flush=True)
        recs, snaps = {}, {}
        gsum.clear()
        for arm, (layers, bits) in ARMS.items():
            torch.cuda.synchronize(); t0 = time.time()
            hook.on = arm == "fp"
            ErrTrack.on = arm == "fp"
            if arm == "fp":
                ErrTrack.reset(sorted(gdn))
            rec, sn = run_stream(model, copy.deepcopy(base), ids, 0, layers, bits,
                                 release_from=snaps.get("fp"), snap=arm in ("fp", "l0q4"))
            hook.on = False
            ErrTrack.on = False
            recs[arm] = rec
            if sn is not None:
                snaps[arm] = sn
            torch.cuda.synchronize(); timing.append(dict(batch=bi, B=B, stream=arm, steps=S, sec=time.time() - t0))
            print(f"  {arm}: {timing[-1]['sec']:.1f}s", flush=True)
        jobs = [("kvswap", snaps["l0q4"], snaps["fp"]), ("recip", snaps["fp"], snaps["l0q4"])]
        if a.noop == "all" or (a.noop == "first" and bi == 0):
            jobs += [("noop_fp", snaps["fp"], snaps["fp"]), ("noop_l0q4", snaps["l0q4"], snaps["l0q4"])]
        for name, dst, src in jobs:
            torch.cuda.synchronize(); t0 = time.time()
            rec, _ = run_stream(model, splice(dst, src), ids, TR)
            recs[name] = rec
            torch.cuda.synchronize(); timing.append(dict(batch=bi, B=B, stream=name, steps=S - TR, sec=time.time() - t0))
            print(f"  {name}: {timing[-1]['sec']:.1f}s", flush=True)
        arrays = {}
        for k, r in recs.items():
            for f, v in r.np().items():
                arrays[f"{k}.{f}"] = v
        for l, v in gsum.items():
            arrays[f"gmean.{l}"] = (v / S).detach().cpu().numpy()                     # [B, H] mean log-gate per decode step
        assert ErrTrack.calls > 0 and len(ErrTrack.norms) == len(gdn), "delta-rule wrapper not called"
        for l, v in ErrTrack.norms.items():
            arrays[f"enorm.{l}"] = torch.stack(v[:-1] if len(v) > S else v).cpu().numpy().astype(np.float32)  # [S, B, H]
        arrays["A_log0"] = gdn[0].A_log.detach().float().cpu().numpy()
        np.savez_compressed(os.path.join(a.out, f"batch{bi}.npz"), docs=np.array([d["meta"][j]["doc"] for j in idx]),
                            **arrays)
        del base, snaps, recs
        torch.cuda.empty_cache()
    for h in hs:
        h.remove()
    json.dump(dict(timing=timing, gpu=torch.cuda.get_device_name(), max_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                   docs=[d["meta"][j] for j in sel]), open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
