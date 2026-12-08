"""E-0049 evaluation phases (Qwen3.5-4B; every arm is one batch row of the same input, quantized-writeback GDN):
  trace  : FP greedy thinking-mode traces on MATH-500 items (the teacher-forcing input)
  tf     : teacher-forced per-token NLL / KL-to-FP of each arm on those traces (writeback from the end of the prompt)
  gen    : free-running greedy generation per arm (thinking off), graded with math_verify
  lookup : synthetic multi-record lookups (gold-answer NLL, first-token margin, greedy answer)
Items are sharded k/n by position in the fixed item list."""
import argparse
import copy
import json
import os
import re
import time

import numpy as np
import torch

from common49 import (ARMS, EXP, WB, arm_tables, classify, install, load, load_w, log, make_lookups, math_items,
                      math_prompt, set_arms, wiki_paragraphs, write_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--phases", default="trace,tf,gen,lookup")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--res", default=EXP + "/results")
ap.add_argument("--calib", default=EXP + "/results/calib")
ap.add_argument("--n_items", type=int, default=200)
ap.add_argument("--trace_len", type=int, default=2048)
ap.add_argument("--gen_len", type=int, default=1536)
ap.add_argument("--n_lookup", type=int, default=200)
ap.add_argument("--lookup_seed", type=int, default=490491)
ap.add_argument("--lengths", default="4096,8192,16384")
ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--wait_calib", type=int, default=0, help="seconds to wait for alloc.json")
a = ap.parse_args()
K, NSH = [int(x) for x in a.shard.split("/")]
PH = a.phases.split(",")
model, tok, impl = load()
layers, REC = install(model)
eos = [x for x in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(x, int) and x >= 0]
pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
items = math_items(a.n_items)
mine = [it for i, it in enumerate(items) if i % NSH == K]
dev = "cuda:0"
BINS = [(0, 256), (256, 1024), (1024, 100000)]


def ensure(d):
    os.makedirs(d, exist_ok=True)
    return d


def arms_ready():
    f = os.path.join(a.calib, "alloc.json")
    t0 = time.time()
    while not os.path.exists(f):
        if time.time() - t0 > a.wait_calib:
            raise SystemExit(f"no {f}")
        time.sleep(30)
    time.sleep(2)
    alloc = json.load(open(f))
    tables = arm_tables(alloc, REC)
    set_arms(ARMS, tables, REC, load_w(os.path.join(a.calib, "w.pt"), REC))
    log("arms", ARMS, "attn", impl)


def strip(ids):
    out = []
    for t in ids:
        if t in eos:
            return out, True
        out.append(t)
    return out, False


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

# ------------------------------------------------------------------------------------------------ tf
if "tf" in PH:
    arms_ready()
    d = ensure(os.path.join(a.res, "tf"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    traces = [json.loads(x) for x in open(os.path.join(a.res, "trace", f"shard{K}.jsonl"))]
    arrs = {}
    N = len(ARMS)
    for k, tr in enumerate(traces):
        P, G = tr["prompt_ids"], tr["gen_ids"]
        if len(G) < 2:
            continue
        ids = torch.tensor([P + G], device=dev).expand(N, -1).contiguous()
        WB.reset(len(P))
        WB.active = True
        t0 = time.time()
        with torch.no_grad():
            lg = model(input_ids=ids, use_cache=False, logits_to_keep=len(G) + 1).logits[:, :-1]
        WB.active = False
        tgt = torch.tensor(G, device=dev)
        lpf = torch.log_softmax(lg[0].float(), -1)
        top_fp = lpf.argmax(-1)
        if k == 0:  # parity: fp arm (fp32 stepwise path) vs the stock chunk forward
            with torch.no_grad():
                ls = torch.log_softmax(model(input_ids=ids[:1], use_cache=False, logits_to_keep=len(G) + 1)
                                       .logits[0, :-1].float(), -1)
            par = dict(max_abs_dlp_target=float((ls.gather(1, tgt[:, None]) - lpf.gather(1, tgt[:, None])).abs().max()),
                       mean_kl_stock_fp=float((ls.exp() * (ls - lpf)).sum(-1).mean()),
                       top1_agree=float((ls.argmax(-1) == top_fp).float().mean()),
                       nll_stock=float(-ls.gather(1, tgt[:, None]).mean()), nll_fp_arm=float(-lpf.gather(1, tgt[:, None]).mean()))
            json.dump(par, open(os.path.join(d, f"parity_shard{K}.json"), "w"))
            log("parity", par)
            del ls
        rows, nll_all = [], []
        for i, arm in enumerate(ARMS):
            lpa = lpf if i == 0 else torch.log_softmax(lg[i].float(), -1)
            nll = -lpa.gather(1, tgt[:, None])[:, 0]
            kl = (lpf.exp() * (lpf - lpa)).sum(-1).clamp_min(0)
            top = lpa.argmax(-1)
            r = dict(phase="tf", idx=tr["idx"], arm=arm, n_tok=len(G), finished=tr["finished"],
                     nll=float(nll.mean()), kl=float(kl.mean()), top1_fp=float((top == top_fp).float().mean()),
                     top1_tgt=float((top == tgt).float().mean()),
                     relerr_S0=float(np.mean([v[i] for v in WB.relerr.values()])))
            for lo, hi in BINS:
                if len(G) > lo:
                    r[f"nll_{lo}"] = float(nll[lo:hi].mean())
                    r[f"kl_{lo}"] = float(kl[lo:hi].mean())
            rows.append(r)
            nll_all.append(nll.half().cpu().numpy())
            del lpa
        arrs[str(tr["idx"])] = np.stack(nll_all)
        write_jsonl(f, rows)
        del lg, lpf
        torch.cuda.empty_cache()
        log("tf", k, tr["idx"], len(G), f"{time.time() - t0:.1f}s", {r["arm"]: round(r["nll"], 4) for r in rows})
    np.savez_compressed(os.path.join(d, f"nll_tokens_shard{K}.npz"), arms=np.array(ARMS), **arrs)

# ------------------------------------------------------------------------------------------------ gen
if "gen" in PH:
    arms_ready()
    from math_verify import parse, verify
    d = ensure(os.path.join(a.res, "gen"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    N = len(ARMS)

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

    for k, it in enumerate(mine):
        text = math_prompt(tok, it["problem"], False)
        pid = tok(text, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([pid], device=dev).expand(N, -1).contiguous()
        WB.reset(len(pid))
        WB.active = True
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.gen_len,
                                 do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad,
                                 eos_token_id=eos)
        WB.active = False
        gold = parse("$" + it["answer"] + "$")
        rows = []
        for i, arm in enumerate(ARMS):
            g, fin = strip(out[i, len(pid):].tolist())
            txt = tok.decode(g, skip_special_tokens=True)
            ans = txt.split("</think>")[-1]
            bx = boxed(ans)
            try:
                ok = bool(verify(gold, parse(ans))) if bx is not None else False
            except Exception:
                ok = False
            rep = periodic(g)
            ftype = "correct" if ok else ("repetition" if rep else ("length_cap" if not fin else
                                                                     ("no_answer" if bx is None else "wrong_answer")))
            rows.append(dict(phase="gen", idx=it["idx"], arm=arm, level=it.get("level"), subject=it.get("subject"),
                             gold=it["answer"], pred=bx, correct=ok, n_gen=len(g), finished=fin, repetition=rep,
                             ftype=ftype, text=txt))
        write_jsonl(f, rows)
        torch.cuda.empty_cache()
        log("gen", k, it["idx"], f"{time.time() - t0:.0f}s", {r["arm"]: (int(r["correct"]), r["n_gen"]) for r in rows})

# ------------------------------------------------------------------------------------------------ lookup
if "lookup" in PH:
    arms_ready()
    d = ensure(os.path.join(a.res, "lookup"))
    f = os.path.join(d, f"shard{K}.jsonl")
    open(f, "w").close()
    N = len(ARMS)
    P_all = make_lookups(tok, a.n_lookup, a.lookup_seed, [int(x) for x in a.lengths.split(",")], wiki_paragraphs("train"))
    for k, pr in enumerate([p for i, p in enumerate(P_all) if i % NSH == K]):
        ids = torch.tensor([pr["ctx_ids"] + pr["q_ids"]], device=dev).expand(N, -1).contiguous()
        WB.reset(pr["n_ctx"])
        WB.active = True
        t0 = time.time()
        with torch.no_grad():
            o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values
            lp = torch.log_softmax(o.logits[:, -1].float(), -1)
            del o
            c2 = copy.deepcopy(cache)
            g0 = torch.full((N, 1), pr["gold_ids"][0], device=dev)
            lp2 = torch.log_softmax(model(input_ids=g0, past_key_values=c2, use_cache=True).logits[:, -1].float(), -1)
            del c2
            gen = [[] for _ in range(N)]
            cur = lp.argmax(-1)
            for s in range(6):
                for i in range(N):
                    gen[i].append(int(cur[i]))
                lg = model(input_ids=cur[:, None], past_key_values=cache, use_cache=True).logits[:, -1]
                cur = lg.argmax(-1)
        WB.active = False
        first = torch.tensor([r["adj_id"] for r in pr["recs"]], device=dev)
        rows = []
        for i, arm in enumerate(ARMS):
            rl = lp[i, first]
            gt = pr["target"]
            others = torch.cat([rl[:gt], rl[gt + 1:]])
            g, _ = strip(gen[i])
            text = tok.decode(g, skip_special_tokens=True)
            ft, rid = classify(text, pr)
            glp = [float(lp[i, pr["gold_ids"][0]]), float(lp2[i, pr["gold_ids"][1]])]
            rows.append(dict(phase="lookup", pid=pr["pid"], L=pr["L"], n_ctx=pr["n_ctx"], arm=arm, gold=pr["gold"],
                             gen_text=text, n_gen=len(g), ftype=ft, parsed_rec=rid, margin=float(rl[gt] - others.max()),
                             p_gold_first=float(rl[gt].exp()), gold_lp=glp, nll=-sum(glp),
                             relerr_S0=float(np.mean([v[i] for v in WB.relerr.values()]))))
        write_jsonl(f, rows)
        del cache
        torch.cuda.empty_cache()
        log("lookup", k, pr["pid"], pr["L"], f"{time.time() - t0:.0f}s", {r["arm"]: (r["ftype"][:4], round(r["nll"], 3)) for r in rows})
log("done")
