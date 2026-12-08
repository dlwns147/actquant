"""E-0050 evaluation phases (Qwen3.5-4B, quantized-writeback GDN of E-0049; every arm is one batch row of the same input):
  sanity : E-0049's 200 archived traces, teacher-forced, rows [uni4, gga4] (E-0049's alloc) -> gga4 - uni4 NLL
  trace  : FP greedy thinking-mode traces (<= trace_len tokens) on the 300 verdict items (E-0049's recipe)
  tf     : teacher-forced per-token NLL / KL-to-FP per arm on those traces (writeback from the end of the prompt)
  mech   : M1 / M2 edits (common50.Mech) on rows [uni4 base, M1, M2] for the first n_mech verdict items
  gen    : free-running greedy generation per arm, thinking ON, <= gen_len tokens, graded with math_verify
Items are sharded k/n by position in the fixed item list."""
import argparse
import json
import os
import time

import numpy as np
import torch

from common50 import (ARMS, CAL49, EXP, MECH, TRACE49, WB, arm_tables, install, load, load_w, log, math_items,
                      math_prompt, mech_quant, set_rows, verdict_items, write_jsonl)
import common49 as c49  # noqa: E402  (on sys.path via common50)

ap = argparse.ArgumentParser()
ap.add_argument("--phases", default="trace,tf,mech,gen")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--res", default=EXP + "/results")
ap.add_argument("--calib", default=EXP + "/results/calib")
ap.add_argument("--n_items", type=int, default=300)
ap.add_argument("--n_sanity", type=int, default=200)
ap.add_argument("--n_mech", type=int, default=100)
ap.add_argument("--mech_len", type=int, default=1024, help="decode-prefix length of the mechanism items")
ap.add_argument("--trace_len", type=int, default=2048)
ap.add_argument("--gen_len", type=int, default=4096)
ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--gen_items", type=int, default=3, help="items per generate batch (rows = items x arms)")
ap.add_argument("--wait_calib", type=int, default=0)
a = ap.parse_args()
K, NSH = [int(x) for x in a.shard.split("/")]
PH = a.phases.split(",")
model, tok, impl = load()
layers, REC = install(model)
eos = [x for x in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(x, int) and x >= 0]
pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
dev = "cuda:0"
BINS = [(0, 256), (256, 1024), (1024, 100000)]
alloc49 = json.load(open(os.path.join(CAL49, "alloc.json")))
W = load_w(os.path.join(CAL49, "w.pt"), REC)
items = verdict_items()[: a.n_items]
mine = [it for i, it in enumerate(items) if i % NSH == K]
QUANT49 = c49._quant


def ensure(d):
    os.makedirs(d, exist_ok=True)
    return d


def strip(ids):
    out = []
    for t in ids:
        if t in eos:
            return out, True
        out.append(t)
    return out, False


def tables50():
    f = os.path.join(a.calib, "alloc50.json")
    t0 = time.time()
    while not os.path.exists(f):
        if time.time() - t0 > a.wait_calib:
            raise SystemExit(f"no {f}")
        time.sleep(30)
    time.sleep(3)
    alloc50 = json.load(open(f))
    return arm_tables(alloc49, alloc50, REC), alloc50


def tf_forward(P, G, arms, tables):
    """one teacher-forced pass: rows = arms; returns per-arm per-token NLL / KL / top1 tensors and S0 relerr."""
    N = len(arms)
    set_rows(arms, tables, REC, W)
    ids = torch.tensor([P + G], device=dev).expand(N, -1).contiguous()
    WB.reset(len(P))
    WB.active = True
    with torch.no_grad():
        lg = model(input_ids=ids, use_cache=False, logits_to_keep=len(G) + 1).logits[:, :-1]
    WB.active = False
    tgt = torch.tensor(G, device=dev)
    lp0 = torch.log_softmax(lg[0].float(), -1)
    out = []
    for i in range(N):
        lpa = lp0 if i == 0 else torch.log_softmax(lg[i].float(), -1)
        nll = -lpa.gather(1, tgt[:, None])[:, 0]
        kl = (lp0.exp() * (lp0 - lpa)).sum(-1).clamp_min(0)
        top = lpa.argmax(-1)
        srt = lpa.topk(2, -1).values
        out.append(dict(nll=nll, kl=kl, top1_row0=(top == lp0.argmax(-1)).float(), top1_tgt=(top == tgt).float(),
                        margin=srt[:, 0] - srt[:, 1], relerr_S0=float(np.mean([v[i] for v in WB.relerr.values()]))))
        del lpa
    del lg, lp0
    return out


def item_row(r, base, G):
    for lo, hi in BINS:
        if len(G) > lo:
            r[f"nll_{lo}"] = float(base["nll"][lo:hi].mean())
            r[f"kl_{lo}"] = float(base["kl"][lo:hi].mean())
    return r


# ------------------------------------------------------------------------------------------------ sanity
if "sanity" in PH:
    d = ensure(os.path.join(a.res, "sanity"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    tr49 = {}
    for s in range(6):
        for x in open(os.path.join(TRACE49, f"shard{s}.jsonl")):
            r = json.loads(x)
            tr49[r["idx"]] = r
    sitems = [it["idx"] for it in math_items(200)][: a.n_sanity]
    t49 = {"uni4": {l: [4] * 32 for l in REC}, "gga4": {l: alloc49["alloc"]["gga4"][li] for li, l in enumerate(REC)}}
    for k, idx in enumerate([x for i, x in enumerate(sitems) if i % NSH == K]):
        tr = tr49[idx]
        if len(tr["gen_ids"]) < 2:
            continue
        t0 = time.time()
        res = tf_forward(tr["prompt_ids"], tr["gen_ids"], ["uni4", "gga4"], t49)
        rows = []
        for arm, o in zip(["uni4", "gga4"], res):
            rows.append(item_row(dict(phase="sanity", idx=idx, arm=arm, n_tok=len(tr["gen_ids"]), nll=float(o["nll"].mean()),
                                      relerr_S0=o["relerr_S0"]), dict(nll=o["nll"], kl=o["kl"]), tr["gen_ids"]))
        write_jsonl(f, rows)
        torch.cuda.empty_cache()
        log("sanity", k, idx, f"{time.time() - t0:.1f}s", rows[1]["nll"] - rows[0]["nll"])

# ------------------------------------------------------------------------------------------------ trace
if "trace" in PH:
    d = ensure(os.path.join(a.res, "trace"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    WB.active = False
    tok.padding_side = "left"
    for s in range(0, len(mine), a.bs):
        chunk = mine[s: s + a.bs]
        texts = [math_prompt(tok, it["problem"], True) for it in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.trace_len, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=pad, eos_token_id=eos)
        rows = []
        for i, it in enumerate(chunk):
            pid = tok(texts[i], add_special_tokens=False)["input_ids"]
            g, fin = strip(out[i, enc["input_ids"].shape[1]:].tolist())
            rows.append(dict(idx=it["idx"], prompt_ids=pid, gen_ids=g, finished=fin, n_gen=len(g)))
        write_jsonl(f, rows)
        log("trace", s, [r["n_gen"] for r in rows])


def my_traces():
    return [json.loads(x) for x in open(os.path.join(a.res, "trace", f"shard{K}.jsonl"))]


meta = {it["idx"]: it for it in items}

# ------------------------------------------------------------------------------------------------ tf
if "tf" in PH:
    tables, alloc50 = tables50()
    log("arms", ARMS, "attn", impl)
    d = ensure(os.path.join(a.res, "tf"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    arrs = {}
    for k, tr in enumerate(my_traces()):
        P, G = tr["prompt_ids"], tr["gen_ids"]
        if len(G) < 2:
            continue
        t0 = time.time()
        res = tf_forward(P, G, ARMS, tables)
        rows, per_tok = [], []
        for arm, o in zip(ARMS, res):
            it = meta[tr["idx"]]
            r = dict(phase="tf", idx=tr["idx"], arm=arm, subject=it.get("subject"), level=it.get("level"), n_tok=len(G),
                     finished=tr["finished"], nll=float(o["nll"].mean()), kl=float(o["kl"].mean()),
                     top1_fp=float(o["top1_row0"].mean()), top1_tgt=float(o["top1_tgt"].mean()),
                     margin=float(o["margin"].mean()), relerr_S0=o["relerr_S0"])
            rows.append(item_row(r, o, G))
            per_tok.append(torch.stack([o["nll"], o["kl"], o["margin"]]).half().cpu().numpy())
        arrs[str(tr["idx"])] = np.stack(per_tok)   # [arm, (nll, kl, margin), token]
        write_jsonl(f, rows)
        torch.cuda.empty_cache()
        log("tf", k, tr["idx"], len(G), f"{time.time() - t0:.1f}s", {r["arm"]: round(r["nll"], 4) for r in rows})
    np.savez_compressed(os.path.join(d, f"per_token_shard{K}.npz"), arms=np.array(ARMS), **arrs)

# ------------------------------------------------------------------------------------------------ mech
if "mech" in PH:
    tables, alloc50 = tables50()
    hl = {}
    for l, h, _, _ in alloc50["mech_heads"]:
        hl.setdefault(l, []).append(h)
    MECH.heads = {l: torch.tensor(sorted(v), device=dev) for l, v in hl.items()}
    mech_idx = {it["idx"] for it in verdict_items()[: a.n_mech]}
    d = ensure(os.path.join(a.res, "mech"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    c49._quant = mech_quant
    ROWS = ["base", "m1", "m2"]
    arrs = {}
    for k, tr in enumerate([t for t in my_traces() if t["idx"] in mech_idx]):
        P, G = tr["prompt_ids"], tr["gen_ids"][: a.mech_len]
        if len(G) < 2:
            continue
        t0 = time.time()
        MECH.reset()
        MECH.on = True
        res = tf_forward(P, G, ["uni4", "uni4", "uni4"], tables)
        MECH.on = False
        st = dict(MECH.st)
        rows = []
        for name, o in zip(ROWS, res):
            r = dict(phase="mech", idx=tr["idx"], arm=name, n_tok=len(G), nll=float(o["nll"].mean()),
                     kl_to_base=float(o["kl"].mean()), margin=float(o["margin"].mean()), stats=st)
            rows.append(item_row(r, o, G))
        arrs[str(tr["idx"])] = np.stack([o["nll"].half().cpu().numpy() for o in res])
        write_jsonl(f, rows)
        torch.cuda.empty_cache()
        log("mech", k, tr["idx"], f"{time.time() - t0:.1f}s", {r["arm"]: round(r["nll"], 4) for r in rows},
            {x: st[x] for x in ("n_pairs", "n_F", "m1_applied", "m2_applied")})
    c49._quant = QUANT49
    np.savez_compressed(os.path.join(d, f"nll_tokens_shard{K}.npz"), rows=np.array(ROWS), **arrs)

# ------------------------------------------------------------------------------------------------ gen
if "gen" in PH:
    tables, alloc50 = tables50()
    from math_verify import parse, verify
    d = ensure(os.path.join(a.res, "gen"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    N = len(ARMS)
    tok.padding_side = "left"

    def boxed(text):
        i = text.rfind("\\boxed")
        if i < 0:
            return None
        j, depth, out = text.find("{", i), 0, []
        if j < 0:
            return None
        for ch in text[j:]:
            if ch == "{":
                depth += 1
                if depth == 1:
                    continue
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(out)
            out.append(ch)
        return None

    def periodic(ids, tail=400):
        t = ids[-tail:]
        if len(t) < tail:
            return False
        for p in range(1, 101):
            if all(t[i] == t[i - p] for i in range(p, len(t))):
                return True
        return False

    for s in range(0, len(mine), a.gen_items):
        chunk = mine[s: s + a.gen_items]
        texts = [math_prompt(tok, it["problem"], True) for it in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        n = len(chunk)
        ids = enc["input_ids"].repeat_interleave(N, 0)
        am = enc["attention_mask"].repeat_interleave(N, 0)
        set_rows([arm for _ in range(n) for arm in ARMS], tables, REC, W)
        L = ids.shape[1]
        WB.reset(L)
        WB.active = True
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=a.gen_len, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=pad, eos_token_id=eos)
        WB.active = False
        rows = []
        for ii, it in enumerate(chunk):
            gold = parse("$" + it["answer"] + "$")
            for j, arm in enumerate(ARMS):
                g, fin = strip(out[ii * N + j, L:].tolist())
                txt = tok.decode(g, skip_special_tokens=True)
                closed = "</think>" in txt
                ans = txt.split("</think>")[-1] if closed else ""
                bx = boxed(ans)
                try:
                    ok = bool(verify(gold, parse(ans))) if bx is not None else False
                except Exception:
                    ok = False
                rep = periodic(g)
                ftype = "correct" if ok else ("repetition" if rep else ("length_cap" if not fin else
                                                                         ("no_answer" if bx is None else "wrong_answer")))
                rows.append(dict(phase="gen", idx=it["idx"], arm=arm, level=it.get("level"), subject=it.get("subject"),
                                 gold=it["answer"], pred=bx, correct=ok, n_gen=len(g), finished=fin, cap_hit=not fin,
                                 think_closed=closed, n_think=len(tok(txt.split("</think>")[0], add_special_tokens=False)["input_ids"]) if closed else len(g),
                                 repetition=rep, ftype=ftype, text=txt))
        write_jsonl(f, rows)
        torch.cuda.empty_cache()
        log("gen", s, [it["idx"] for it in chunk], f"{time.time() - t0:.0f}s",
            {r["arm"]: (int(r["correct"]), r["n_gen"]) for r in rows[:N]})
log("done")
