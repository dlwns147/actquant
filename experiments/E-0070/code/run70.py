"""E-0070 runner (extends E-0069 run69.py): release arm, KV-rows-only swap and reciprocal at a long horizon, Qwen3.5-4B / 2B.

BF16 weights / KV, FP32 recurrent states, sdpa. Per batch of documents (equal length, no padding):
  prefill P = 4096 tokens in FP (one prefill; its cache deep-copied for every stream);
  teacher-forced decode of S = T_r + D steps (T_r = 1024, D from results/clock.json): step i feeds token P+i and
  scores token P+i+1. A document has P + S tokens (launch_2 issue 1: eligibility 4096 + 1024 + 5376 = 10,496): the
  final step S-1 has no target inside the window, so its NLL stays NaN (margin / argmax are still recorded). No
  registered window reaches that step (the last one ends at T_r + 40h <= S - 256).
Streams (lockstep = same batch, same inputs / positions, run one after another with snapshots at T_r):
  fp       FP stream; snapshot of its cache before step T_r.
  pert     layer-0 GDN recurrent state stored at 4-bit RTN (groups of 128 along d_v, E-0064 / E-0069 grid) after every
           decode step i < T_r; release before step T_r: layer-0 state <- fp snapshot's layer-0 state; snapshot.
  kvswap   pert snapshot whose attention KV rows of positions [P, P+T_r) are replaced by fp's rows (every recurrent /
           conv state kept); decodes T_r..S-1.
  recip    fp snapshot with pert's KV rows of [P, P+T_r); decodes T_r..S-1.
  wpert    (secondary; --wq) layer-0 GDN linears (in_proj_qkv, in_proj_z, out_proj) at the AWQ+GPTQ W3 g128 weights
           (E-0068 pipeline, results/qweights) for decode steps < T_r, BF16 from step T_r on (registered: "W3 during
           [0, T_r), BF16 after"; no state restore); snapshot before step T_r.
  wkvswap / wrecip  the same two splices with wpert in place of pert.
  noop_fp / noop_pert (--noop): a snapshot spliced with its own rows; must reproduce the stream's NLL bit for bit
           (first --noop_steps steps after T_r).
Clock mode (--mode clock): fp stream only over S = 2048 steps of E-0069 documents, with the E-0069 effective
half-life tracker (ErrTrack: the 4-bit RTN error of the state read at decode step 0, propagated by the linear part of
the gated delta rule E <- a E - b k (k^T a E); keys repeated to the value heads as the model does).
Recorded per step and stream: NLL of the target, top1 - top2 logit margin, argmax token, target-token log-prob is
-NLL; wall time per stream.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM
import transformers.models.qwen3_5.modeling_qwen3_5 as qm

P, TR, G = 4096, 1024, 128
WQ_NAMES = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")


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
    on, calls, i, order, E, norms, layers = False, 0, 0, [], {}, {}, None

    @classmethod
    def reset(cls, order, layers=None):
        cls.order, cls.E, cls.norms, cls.i, cls.layers = order, {}, {}, 0, layers

    @classmethod
    def update(cls, key, g, beta, initial_state):
        layer = cls.order[cls.i % len(cls.order)]
        cls.i += 1
        cls.calls += 1
        if cls.layers is not None and layer not in cls.layers:
            return
        k = qm.l2norm(key[:, 0].float(), dim=-1)                       # [B, Hk, dk]
        a = g[:, 0].float().exp()[..., None, None]                     # [B, Hv, 1, 1]
        if k.shape[1] != a.shape[1]:
            k = k.repeat_interleave(a.shape[1] // k.shape[1], dim=1)  # as torch_recurrent_gated_delta_rule does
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


def model_path(name):
    return os.environ["M4B"] if name == "4b" else os.environ["M2B"]


def load(name):
    m = AutoModelForCausalLM.from_pretrained(model_path(name), dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa")
    return m.eval()


def gdn_modules(model):
    return {m.layer_idx: m for n, m in model.named_modules() if n.endswith("linear_attn")}


def attn_layers(cache):
    return [i for i, l in enumerate(cache.layers) if getattr(l, "keys", None) is not None and l.keys.numel() > 0]


class Rec:
    def __init__(self, B, S, dev):
        self.nll = torch.full((B, S), float("nan"), device=dev)
        self.margin = torch.full((B, S), float("nan"), device=dev)
        self.argmax = torch.full((B, S), -1, dtype=torch.int32, device=dev)

    def add(self, i, logits, tgt):
        lf = logits.float()
        if tgt is not None:                       # tgt None: final step, no next token in the document (NLL NaN)
            self.nll[:, i] = torch.logsumexp(lf, -1) - lf.gather(1, tgt[:, None])[:, 0]
        t2 = lf.topk(2, -1)
        self.margin[:, i] = t2.values[:, 0] - t2.values[:, 1]
        self.argmax[:, i] = t2.indices[:, 0].int()

    def np(self):
        return dict(nll=self.nll.cpu().numpy(), margin=self.margin.cpu().numpy().astype(np.float16),
                    argmax=self.argmax.cpu().numpy())


class WSwap:
    """Layer-0 GDN linears: BF16 originals and W3 replacements, swapped in place."""

    def __init__(self, model, path):
        from safetensors.torch import load_file
        q = load_file(path)
        self.mods, self.orig, self.q = [], [], []
        mods = dict(model.named_modules())
        for nm in WQ_NAMES:
            key = [k for k in q if k.endswith(f"layers.0.{nm}")]
            assert len(key) == 1, (nm, list(q)[:5])
            m = [v for k, v in mods.items() if k.endswith(f"layers.0.{nm}")]
            assert len(m) == 1, nm
            m = m[0]
            assert m.weight.shape == q[key[0]].shape, (nm, m.weight.shape, q[key[0]].shape)
            self.mods.append(m)
            self.orig.append(m.weight.data.clone())
            self.q.append(q[key[0]].to(m.weight.device, m.weight.dtype))
        self.rel_err = [float((a.float() - b.float()).norm() / a.float().norm()) for a, b in zip(self.orig, self.q)]

    def set(self, quant):
        for m, o, q in zip(self.mods, self.orig, self.q):
            m.weight.data.copy_(q if quant else o)


@torch.no_grad()
def run_stream(model, cache, ids, start, S, layers=(), bits=0, release_from=None, snap=False, wswap=None, stop=None):
    """Decode steps start..min(S, stop)-1 in place on `cache`. Returns (Rec, snapshot before step T_r or None)."""
    B = ids.shape[0]
    rec, out_snap = Rec(B, S, ids.device), None
    end = S if stop is None else min(S, stop)
    if wswap is not None:
        wswap.set(True)
    try:
        for i in range(start, end):
            if i == TR and start < TR:
                if wswap is not None:
                    wswap.set(False)
                if release_from is not None:
                    for l in layers:
                        cache.layers[l].recurrent_states[0].copy_(release_from.layers[l].recurrent_states[0])
                if snap:
                    out_snap = copy.deepcopy(cache)
            logits = model(input_ids=ids[:, P + i:P + i + 1], past_key_values=cache, use_cache=True).logits[:, -1]
            rec.add(i, logits, ids[:, P + i + 1] if P + i + 1 < ids.shape[1] else None)
            if layers and i < TR:
                for l in layers:
                    st = cache.layers[l].recurrent_states[0]
                    st.copy_(rtn(st, bits).to(st.dtype))
    finally:
        if wswap is not None:
            wswap.set(False)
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
    ap.add_argument("--model", required=True, choices=["2b", "4b"])
    ap.add_argument("--docs", required=True, help="torch file {ids: LongTensor[n, L], meta: list}")
    ap.add_argument("--select", default="", help="comma list of doc ids (default: all rows)")
    ap.add_argument("--mode", default="main", choices=["main", "clock"])
    ap.add_argument("--D", type=int, default=0, help="post-release decode steps (main mode)")
    ap.add_argument("--clock_steps", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--wq", default="", help="layer-0 W3 safetensors (wpert arm); empty = no wpert arm")
    ap.add_argument("--noop", default="first", choices=["all", "first", "none"])
    ap.add_argument("--noop_steps", type=int, default=256)
    ap.add_argument("--arms", default="all", choices=["all", "main", "w"],
                    help="main = fp, pert, kvswap, recip (+ noop); w = fp, wpert, wkvswap, wrecip; all = both. Two "
                         "processes (main / w) re-run the same fp stream; aggregate.py checks the two fp copies equal")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)
    d = torch.load(a.docs)
    meta = d["meta"]
    if a.select:
        want = a.select.split(",")
        sel = [next(j for j, m in enumerate(meta) if m["doc"] == w) for w in want]
    else:
        sel = list(range(len(meta)))
    S = a.clock_steps if a.mode == "clock" else TR + a.D
    assert d["ids"].shape[1] >= P + S, (d["ids"].shape, P + S)
    model = load(a.model)
    gdn = gdn_modules(model)
    wswap = WSwap(model, a.wq) if (a.wq and a.mode == "main") else None
    timing, done = [], []
    for bi, b0 in enumerate(range(0, len(sel), a.batch)):
        idx = sel[b0:b0 + a.batch]
        fn = os.path.join(a.out, f"batch{bi}.npz")
        if os.path.exists(fn):                      # resume after an interruption (same panel order, same batch size)
            done.append(bi)
            continue
        ids = d["ids"][idx, :P + S].cuda()             # P + S tokens: the last decode step has no target
        B = len(idx)
        torch.cuda.synchronize(); t0 = time.time()
        base = model(input_ids=ids[:, :P], use_cache=True, logits_to_keep=1).past_key_values
        torch.cuda.synchronize(); timing.append(dict(batch=bi, B=B, stream="prefill", steps=0, sec=time.time() - t0))
        print(f"batch {bi} B={B} S={S} prefill {timing[-1]['sec']:.1f}s", flush=True)
        recs, arrays = {}, {}

        def go(name, cache, start, **kw):
            torch.cuda.synchronize(); t0 = time.time()
            rec, sn = run_stream(model, cache, ids, start, S, **kw)
            torch.cuda.synchronize()
            steps = (min(S, kw["stop"]) if kw.get("stop") else S) - start
            timing.append(dict(batch=bi, B=B, stream=name, steps=steps, sec=time.time() - t0))
            print(f"  {name}: {steps} steps {timing[-1]['sec']:.1f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
                  flush=True)
            recs[name] = rec
            return sn

        if a.mode == "clock":
            ErrTrack.reset(sorted(gdn), layers={0})
            ErrTrack.on = True
            go("fp", copy.deepcopy(base), 0)
            ErrTrack.on = False
            assert ErrTrack.calls > 0 and 0 in ErrTrack.norms, "delta-rule wrapper not called"
            arrays["enorm.0"] = torch.stack(ErrTrack.norms[0][:S]).cpu().numpy().astype(np.float32)   # [S, B, H]
        else:
            fp_snap = go("fp", copy.deepcopy(base), 0, snap=True)
            if a.arms in ("all", "main"):
                pert_snap = go("pert", copy.deepcopy(base), 0, layers=[0], bits=4, release_from=fp_snap, snap=True)
                go("kvswap", splice(pert_snap, fp_snap), TR)
                go("recip", splice(fp_snap, pert_snap), TR)
                if a.noop == "all" or (a.noop == "first" and bi == 0):
                    go("noop_fp", splice(fp_snap, fp_snap), TR, stop=TR + a.noop_steps)
                    go("noop_pert", splice(pert_snap, pert_snap), TR, stop=TR + a.noop_steps)
                del pert_snap
            if a.arms in ("all", "w"):
                assert wswap is not None, "--arms w needs --wq"
                w_snap = go("wpert", copy.deepcopy(base), 0, wswap=wswap, snap=True)
                go("wkvswap", splice(w_snap, fp_snap), TR)
                go("wrecip", splice(fp_snap, w_snap), TR)
                del w_snap
            del fp_snap
        for k, r in recs.items():
            for f, v in r.np().items():
                arrays[f"{k}.{f}"] = v
        np.savez_compressed(fn, docs=np.array([meta[j]["doc"] for j in idx]), **arrays)
        del base, recs, arrays
        torch.cuda.empty_cache()
    json.dump(dict(model=a.model, mode=a.mode, arms=a.arms, S=S, D=a.D, TR=TR, P=P, timing=timing, resumed_batches=done,
                   gpu=torch.cuda.get_device_name(), max_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                   wq=a.wq, wq_rel_err=dict(zip(WQ_NAMES, wswap.rel_err)) if wswap else None,
                   batch=a.batch, noop=a.noop, noop_steps=a.noop_steps, docs=[meta[j] for j in sel]),
              open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
