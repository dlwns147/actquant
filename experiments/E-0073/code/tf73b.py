"""[tf73b = tf73 + lpte clone (memory leak fix, numerics unchanged) + optional E73_MEM_GIB allocator cap]
E-0073 teacher-forced probe (items 2 and 3). Qwen3.5-4B, BF16 thinking traces of E-0067's fp dev run (GSM8K TRAIN,
cap 8K). The traces that CLOSE (</think> = 248069 at body position c) are sorted by c and cut into n_buckets buckets;
each bucket batch also holds `cap_per` traces that never close (open at the 8K cap) as ordinary-position donors.
Each batch is forced (min_new_tokens = max_new_tokens = T = max c + 1, every step's chosen token = the trace's token)
through BF16 ("fp") and through every option, on the option's own decode path (state rounded where the method rounds
it, KIVI after every forward call). Recorded at every forced position: NLL of the forced token, log p(</think>),
margin of </think> over the best other token. At the anchors: the full fp distribution is kept and KL(fp || option)
computed; top-3 tokens at c.

Anchors per closing trace i (bucket-local):
  stop  (i, c_i)
  ord   (j, c_i) for up to K donors j in the same batch with c_j > c_i + 16 or j open at the cap, whose tokens in
        [c_i - 16, c_i + 16] hold no </think> / <|im_end|> (length-matched: same absolute decode depth; rng 73000 + id).

Options (decode path):
  fp | fp2 (identical rerun, sanity) | bias:<d> (logit of </think> lowered by d at every step: known answer)
  item 2 arms: gga-rtn gga-weyl gga+pw-rtn gga+pw-weyl (E-0067 statecodecs), pace48 (E-0064 pace48_int8buf),
               rtn8 ef8 (E-0064 StateArm)
  item 3:  st:<g>:{rtn8,pace48,ggapw}  only GDN layer group g (6 consecutive GDN layers; g = 0..3 | none) rounded
           kv:<i>:{2,4}                 only attention layer i (0..7) KIVI-quantized (E-0068 e61.Sess61)
Options (single forward per trace, exact for static weights):  fpsf (BF16 reference) and
  w:<g>:{attn,gdn,mlp}:{3,4}    the decoder linears of class c in layers 8g..8g+7 swapped to E-0068's AWQ+GPTQ W3 / W4
Writes <out>/<opt>.b<k>.npz per bucket and option (skipped if present) and <out>/buckets.json."""
import argparse
import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

import arms as A64
import items as I
import statecodecs as C

TE, IM_END, EOT = 248069, 248046, 248044
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
N_GDN_GROUPS, GDN_PER_GROUP, W_PER_GROUP = 4, 6, 8


def make_buckets(fp_rows, n_buckets, cap_per, K, max_closing=None, T_max=None):
    closing = sorted([r for r in fp_rows if r["think_closed"]], key=lambda r: r["think_end_pos"])
    opened = [r for r in fp_rows if not r["think_closed"]]
    per = int(np.ceil(len(closing) / n_buckets))
    out = []
    for k in range(n_buckets):
        cl = closing[k * per:(k + 1) * per]
        if max_closing:
            cl = cl[:max_closing]
        if T_max:
            cl = [r for r in cl if r["think_end_pos"] < T_max]
        cp = opened[k * cap_per:(k + 1) * cap_per]
        rows = cl + cp
        T = max(r["think_end_pos"] for r in cl) + 1
        anchors = []
        for a, r in enumerate(cl):
            c = r["think_end_pos"]
            anchors.append(dict(row=a, pos=c, kind="stop", anchor=r["idx"]))
            cand = []
            for b, q in enumerate(rows):
                if b == a:
                    continue
                if q["think_closed"] and q["think_end_pos"] <= c + 16:
                    continue
                win = q["ids"][c - 16:c + 17]
                if len(q["ids"]) <= c + 16 or TE in win or IM_END in win:
                    continue
                cand.append(b)
            rng = np.random.default_rng(73000 + r["idx"])
            for b in sorted(rng.permutation(cand)[:K].tolist()):
                anchors.append(dict(row=b, pos=c, kind="ord", anchor=r["idx"]))
        out.append(dict(k=k, rows=rows, T=T, anchors=anchors))
    return out


class Force(LogitsProcessor):
    """Forces the trace; records nll / lpte / mte at every step; at anchor steps keeps fp's lp or computes KL."""

    def __init__(self, forced, sel, mode, store, bias=0.0):
        self.forced, self.sel, self.mode, self.store, self.bias, self.s = forced, sel, mode, store, bias, 0
        self.nll, self.lpte, self.mte = [], [], []
        self.kl, self.top3 = {}, {}

    def __call__(self, input_ids, scores):
        s = self.s
        x = scores.float()
        if self.bias:
            x[:, TE] -= self.bias
        lp = torch.log_softmax(x, -1)
        self.nll.append(-lp.gather(1, self.forced[:, s:s + 1])[:, 0])
        lt = lp[:, TE]
        self.lpte.append(lt.clone())  # tf73b: lp[:, TE] is a view; without clone every step's full lp stays alive
        tv, ti = lp.topk(2, -1)
        other = torch.where(ti[:, 0] == TE, tv[:, 1], tv[:, 0])
        self.mte.append(lt - other)
        for (row, kind) in self.sel.get(s, ()):
            v = lp[row]
            if self.mode == "fp":
                self.store[(row, s)] = v.half()
                kl = 0.0
            else:
                ref = self.store[(row, s)].float()
                kl = float((ref.exp() * (ref - v)).sum().clamp_min(0))
            self.kl[(row, s)] = kl
            if kind == "stop":
                t3v, t3i = v.topk(3)
                self.top3[(row, s)] = (t3i.tolist(), t3v.tolist())
        out = torch.full_like(scores, -float("inf"))
        out.scatter_(1, self.forced[:, s:s + 1], 0.)
        self.s += 1
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opts", default="")
    p.add_argument("--wopts", default="")
    p.add_argument("--buckets", default="0,1,2,3,4,5")
    p.add_argument("--n_buckets", type=int, default=6)
    p.add_argument("--cap_per", type=int, default=3)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--max_closing", type=int, default=None)
    p.add_argument("--T_max", type=int, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.environ.get("E73_MEM_GIB"):  # tf73b: allocator cap
        torch.cuda.set_per_process_memory_fraction(float(os.environ["E73_MEM_GIB"]) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    os.makedirs(a.out, exist_ok=True)

    fp_rows = [json.loads(l) for l in open(os.environ["FP_ROWS"])]
    B_all = make_buckets(fp_rows, a.n_buckets, a.cap_per, a.K, a.max_closing, a.T_max)
    json.dump([dict(k=b["k"], T=b["T"], idx=[r["idx"] for r in b["rows"]],
                    c=[r["think_end_pos"] if r["think_closed"] else -1 for r in b["rows"]], anchors=b["anchors"])
               for b in B_all], open(f"{a.out}/buckets.json", "w"))
    qtext = {i: q for i, q, _ in I.load("train", [r["idx"] for r in fp_rows])}
    tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(os.environ["M4B"], dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    kinds = model.config.layer_types if hasattr(model.config, "layer_types") else model.config.text_config.layer_types
    rec = [i for i, k in enumerate(kinds) if k == "linear_attention"]
    att = [i for i, k in enumerate(kinds) if k == "full_attention"]
    assert len(rec) == 24 and len(att) == 8, (kinds,)

    opts = [o for o in a.opts.split(",") if o]
    wopts = [o for o in a.wopts.split(",") if o]
    if wopts == ["auto"]:
        wopts = [f"w:{g}:{c}:{b}" for g in range(4) for c in ("attn", "gdn", "mlp") for b in (3, 4)]

    # ---------------------------------------------------------------- state-method gating to one GDN layer group
    import statequant as sq
    import statequant.patch as SQP
    GATE = [None]
    orig_rb = SQP._Carry._round_buffer

    def rb(self, piece, bits):
        if GATE[0] is not None and SQP._LAYER.get() not in GATE[0]:
            return
        return orig_rb(self, piece, bits)
    SQP._Carry._round_buffer = rb

    PACE = None
    if any(o == "pace48" or o.endswith(":pace48") for o in opts):
        from datasets import load_dataset
        wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
        calib = tok("".join(wt), return_tensors="pt").input_ids[0][: 8 * 2048].view(8, 2048)
        PACE, rep = A64.pace48_int8buf(model, calib)
        json.dump({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in rep.items()},
                  open(f"{a.out}/pace_report.json", "w"), indent=1)

    def grp(g):
        return set() if g == "none" else (set(range(24)) if g == "all" else
                                           set(range(int(g) * GDN_PER_GROUP, (int(g) + 1) * GDN_PER_GROUP)))

    @contextlib.contextmanager
    def gated(m, G):
        names = ["quantize"] + (["piece", "prepare", "output_delta"] if getattr(m, "stateful", False) else [])
        set_ = []
        for n in names:
            f = getattr(type(m), n, None)
            if f is None:
                continue
            bound = getattr(m, n)
            if n == "quantize":
                g = (lambda S, layer, f=bound: f(S, layer) if layer in G else S)
            elif n == "output_delta":
                g = (lambda layer, f=bound: f(layer) if layer in G else None)
            else:
                g = (lambda S, layer, pc, f=bound: f(S, layer, pc) if layer in G else S)
            m.__dict__[n] = g
            set_.append(n)
        GATE[0] = G
        try:
            with sq.apply(model, m):
                yield
        finally:
            GATE[0] = None
            for n in set_:
                del m.__dict__[n]

    def setup(opt, cache, pmask):
        """-> (context manager, extra processors, bias)."""
        if opt in ("fp", "fp2"):
            return contextlib.nullcontext(), [], 0.0
        if opt.startswith("bias:"):
            return contextlib.nullcontext(), [], float(opt.split(":")[1])
        if opt.startswith("gga"):
            m, codec = C.make_arm(opt, os.environ["GGA_PLAN"])
            codec.reset_counters()
            return sq.apply(model, m), [], 0.0
        if opt == "pace48":
            return sq.apply(model, PACE), [], 0.0
        if opt in ("rtn8", "ef8"):
            return A64.patched(A64.StateArm(opt)), [], 0.0
        kind, g, what = opt.split(":")
        if kind == "st":
            G = grp(g)
            if what == "rtn8":
                arm = A64.StateArm("rtn8")
                allowed = {rec[k] for k in G}
                orig = arm.store
                arm.store = (lambda S, layer, is_prefill: orig(S, layer, is_prefill) if layer in allowed else S)
                return A64.patched(arm), [], 0.0
            if what == "pace48":
                return gated(PACE, G), [], 0.0
            if what == "ggapw":
                m, codec = C.make_arm("gga+pw-rtn", os.environ["GGA_PLAN"])
                return gated(m, G), [], 0.0
        if kind == "kv":
            from e61 import Sess61
            from arms68 import SessProc
            sess = Sess61(model, dict(w=16, wq=None, kv=int(what), state="fp"))
            assert sess.att == att, (sess.att, att)
            sess.att = [att[int(g)]]
            return contextlib.nullcontext(), [SessProc(sess, cache, pmask)], 0.0
        raise ValueError(opt)

    # ---------------------------------------------------------------- weights (single-forward options)
    lin = None
    if wopts:
        from e61 import linear_names
        _, lins = linear_names(model)
        lin = dict(lins)
        fpw = {n: m.weight.data for n, m in lin.items()}
        from safetensors import safe_open
        qf = {b: safe_open(f"{os.environ['QW']}/w{b}.safetensors", "pt", device="cpu") for b in (3, 4)}

        def wnames(g, c):
            sub = {"attn": "self_attn.", "gdn": "linear_attn.", "mlp": "mlp."}[c]
            return [n for n in lin if int(n.split(".")[0]) // W_PER_GROUP == int(g) and sub in n]

    def fwd_row(prompt_ids, body, T, sel_r, store, mode):
        x = torch.tensor(prompt_ids + body[:T], device="cuda")[None]
        P = len(prompt_ids)
        with torch.no_grad():
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, P - 1:P - 1 + T]
            fz = torch.tensor(body[:T], device="cuda")
            nll, lpte, mte, kl, top3 = [], [], [], {}, {}
            for c0 in range(0, T, 1024):
                lp = torch.log_softmax(model.lm_head(h[c0:c0 + 1024]).float(), -1)
                nll.append(-lp.gather(1, fz[c0:c0 + 1024, None])[:, 0])
                lt = lp[:, TE]
                lpte.append(lt)
                tv, ti = lp.topk(2, -1)
                mte.append(lt - torch.where(ti[:, 0] == TE, tv[:, 1], tv[:, 0]))
                for (pos, kind) in sel_r:
                    if c0 <= pos < c0 + 1024:
                        v = lp[pos - c0]
                        if mode == "fp":
                            store[pos] = v.half()
                            kl[pos] = 0.0
                        else:
                            ref = store[pos].float()
                            kl[pos] = float((ref.exp() * (ref - v)).sum().clamp_min(0))
                        if kind == "stop":
                            t3v, t3i = v.topk(3)
                            top3[pos] = (t3i.tolist(), t3v.tolist())
        return torch.cat(nll), torch.cat(lpte), torch.cat(mte), kl, top3

    def save(path, b, nll, lpte, mte, kl, top3, wall, valid):
        an = b["anchors"]
        st = [x for x in an if x["kind"] == "stop"]
        np.savez_compressed(
            path, idx=np.array([r["idx"] for r in b["rows"]]), T=b["T"],
            valid=valid, nll=nll.astype(np.float16), lpte=lpte.astype(np.float16), mte=mte.astype(np.float16),
            a_row=np.array([x["row"] for x in an]), a_pos=np.array([x["pos"] for x in an]),
            a_kind=np.array([x["kind"] for x in an]), a_anchor=np.array([x["anchor"] for x in an]),
            a_kl=np.array([kl.get((x["row"], x["pos"]), np.nan) for x in an], dtype=np.float32),
            top3_ids=np.array([top3[(x["row"], x["pos"])][0] for x in st]),
            top3_lp=np.array([top3[(x["row"], x["pos"])][1] for x in st], dtype=np.float32), wall=wall)

    timing = {}
    for k in [int(x) for x in a.buckets.split(",")]:
        b = B_all[k]
        rows, T = b["rows"], b["T"]
        Bn = len(rows)
        sel = {}
        for x in b["anchors"]:
            sel.setdefault(x["pos"], []).append((x["row"], x["kind"]))
        valid = np.zeros((Bn, T), bool)
        forced = torch.full((Bn, T), EOT, dtype=torch.long)
        for j, r in enumerate(rows):
            ids = r["ids"][:T]
            forced[j, :len(ids)] = torch.tensor(ids)
            valid[j, :len(ids)] = True
        forced = forced.cuda()
        prompts = [tok.apply_chat_template([{"role": "user", "content": qtext[r["idx"]] + SUFFIX}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for r in rows]
        if opts:
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            store = {}
            for opt in ["fp"] + [o for o in opts if o != "fp"]:
                path = f"{a.out}/{opt.replace(':', '_')}.b{k}.npz"
                if opt != "fp" and os.path.exists(path):
                    continue
                cache = A64.make_cache(model)
                ctx, procs, bias = setup(opt, cache, enc["attention_mask"].bool())
                fz = Force(forced, sel, "fp" if opt == "fp" else "arm", store, bias)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                with torch.no_grad(), ctx:
                    model.generate(**enc, past_key_values=cache, max_new_tokens=T, min_new_tokens=T, do_sample=False,
                                   pad_token_id=EOT, eos_token_id=None, logits_processor=LogitsProcessorList(procs + [fz]))
                torch.cuda.synchronize(); wall = time.time() - t0
                assert fz.s == T, (fz.s, T)
                nll = torch.stack(fz.nll, 1).cpu().numpy(); lpte = torch.stack(fz.lpte, 1).cpu().numpy()
                mte = torch.stack(fz.mte, 1).cpu().numpy()
                save(path, b, nll, lpte, mte, fz.kl, fz.top3, wall, valid)
                timing[f"{opt}.b{k}"] = dict(wall_s=wall, steps=T, bs=Bn, s_per_step=wall / T,
                                             peak_GiB=torch.cuda.max_memory_allocated() / 2 ** 30)
                st = [x for x in b["anchors"] if x["kind"] == "stop"]
                d = np.array([lpte[x["row"], x["pos"]] for x in st])
                print(json.dumps({"bucket": k, "opt": opt, **timing[f"{opt}.b{k}"], "lpte_c_mean": float(d.mean()),
                                  "nll_mean": float(nll[valid].mean())}), flush=True)
                del cache
                torch.cuda.empty_cache()
            del store
        if wopts:
            pids = [tok(pr).input_ids for pr in prompts]
            stores = [dict() for _ in rows]
            for opt in ["fpsf"] + wopts:
                path = f"{a.out}/{opt.replace(':', '_')}.b{k}.npz"
                if opt != "fpsf" and os.path.exists(path):
                    continue
                if opt != "fpsf":
                    _, g, c, bb = opt.split(":")
                    for n in wnames(g, c):
                        lin[n].weight.data = qf[int(bb)].get_tensor(f"model.layers.{n}").to("cuda", torch.bfloat16)
                t0 = time.time()
                nll = np.zeros((Bn, T), np.float32); lpte = np.zeros((Bn, T), np.float32); mte = np.zeros((Bn, T), np.float32)
                kl, top3 = {}, {}
                for j, r in enumerate(rows):
                    Tj = int(valid[j].sum())
                    sel_r = [(x["pos"], x["kind"]) for x in b["anchors"] if x["row"] == j]
                    n_, l_, m_, k_, t_ = fwd_row(pids[j], r["ids"], Tj, sel_r, stores[j], "fp" if opt == "fpsf" else "arm")
                    nll[j, :Tj] = n_.cpu().numpy(); lpte[j, :Tj] = l_.cpu().numpy(); mte[j, :Tj] = m_.cpu().numpy()
                    kl.update({(j, q): v for q, v in k_.items()}); top3.update({(j, q): v for q, v in t_.items()})
                torch.cuda.synchronize(); wall = time.time() - t0
                if opt != "fpsf":
                    for n in wnames(g, c):
                        lin[n].weight.data = fpw[n]
                    torch.cuda.empty_cache()
                save(path, b, nll, lpte, mte, kl, top3, wall, valid)
                timing[f"{opt}.b{k}"] = dict(wall_s=wall, tokens=int(valid.sum()), bs=1)
                print(json.dumps({"bucket": k, "opt": opt, **timing[f"{opt}.b{k}"],
                                  "nll_mean": float(nll[valid].mean())}), flush=True)
    tp = f"{a.out}/timing.json"
    old = json.load(open(tp)) if os.path.exists(tp) else {}
    old.update(timing)
    json.dump(old, open(tp, "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
