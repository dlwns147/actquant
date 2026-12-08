"""E-0047 Part B, C-0145 feasibility: wrong-record rates on synthetic multi-record lookup under recurrent-state
quantization (FP context prefill -> snapshot quant -> question / answer through the quantized recurrence).

Phases (outputs under --out):
  sel      64 selection prompts (seed_sel): FP + single-layer state-4 writeback per recurrent layer -> address layers
           (top 3 by mean first-token record-margin drop) and an NLL-matched control set of non-address layers.
  main     200 prompts (seed_main): arms fp, all4_wb, all4_snap, addr4_wb, ctrl4_wb, kv2 (--arms).
  restore  prompts whose all4_wb answer is a wrong record: all4_wb with one recurrent layer restored to FP, per layer.
"""
import argparse
import json
import math
import os

import torch

from common import classify, load, log, make_prompts, prefill, run_arm, wiki_paragraphs, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen3.5-4B")
ap.add_argument("--out", required=True)
ap.add_argument("--phases", default="sel,main,restore")
ap.add_argument("--arms", default="fp,all4_wb,all4_snap,addr4_wb,ctrl4_wb,kv2")
ap.add_argument("--n_sel", type=int, default=64)
ap.add_argument("--n_main", type=int, default=200)
ap.add_argument("--seed_sel", type=int, default=470451)
ap.add_argument("--seed_main", type=int, default=470452)
ap.add_argument("--lengths", default="4096,8192,16384")
ap.add_argument("--bits", type=int, default=4)
ap.add_argument("--restore_cap", type=int, default=40)
ap.add_argument("--restore_min", type=int, default=10)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="", help="main_rows file tag (jobs running different arms on the same prompts)")
ap.add_argument("--sel_from", default=None, help="sel_summary.json to use (default: <out>/sel_summary.json)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
si, sn = map(int, a.shard.split("/"))
lengths = [int(x) for x in a.lengths.split(",")]

model, tok, impl = load(a.model)
from model.hybrid import layer_kinds  # noqa: E402
kinds = layer_kinds(model)
REC = [i for i, k in kinds.items() if k == "recurrent"]
ATT = [i for i, k in kinds.items() if k == "attention"]
eos = set(x for x in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")] if isinstance(x, int) and x >= 0)
paras = wiki_paragraphs("train")
B = a.bits


def st(layers, regime="writeback", b=B):
    return {"state": {i: b for i in layers}, "regime": regime, "state_group": 128}


def eval_prompts(prompts, arms, phase, fname):
    rows = []
    for k, pr in enumerate(prompts):
        cache, lg = prefill(model, torch.tensor([pr["ctx_ids"]], device="cuda:0"))
        for an, cfg in arms.items():
            r = run_arm(model, cfg, cache, pr, lg, gen_tokens=6, eos_ids=eos)
            text = tok.decode(r["gen_ids"], skip_special_tokens=True)
            ft, rid = classify(text, pr)
            row = dict(phase=phase, model=a.model, attn=impl, pid=pr["pid"], L=pr["L"], n_ctx=pr["n_ctx"], P=pr["P"],
                       depth=round(pr["depth"], 3), arm=an, gold=pr["gold"], gen_text=text, n_gen=len(r["gen_ids"]),
                       ftype=ft, parsed_rec=rid, target=pr["target"], top_rec=r["top_rec"], margin=r["margin"],
                       p_gold_first=r["p_gold_first"], nll=r["nll"], gold_lp=r["gold_lp"],
                       state_relerr={str(i): round(v, 5) for i, v in r["state_relerr"].items()})
            rows.append(row)
        del cache
        torch.cuda.empty_cache()
        write_jsonl(fname, rows[-len(arms):])
        if k % 10 == 0:
            log(phase, k, pr["pid"], pr["L"], {r["arm"]: (r["ftype"][:5], round(r["margin"], 2)) for r in rows[-len(arms):]})
    return rows


def mean(x):
    return sum(x) / max(1, len(x))


sel_path = a.sel_from or os.path.join(a.out, "sel_summary.json")
if "sel" in a.phases.split(","):
    P = make_prompts(tok, a.n_sel, a.seed_sel, lengths, paras)
    arms = {"fp": {}}
    for l in REC:
        arms[f"L{l}_4wb"] = st([l])
    f = os.path.join(a.out, "sel_rows.jsonl")
    open(f, "w").close()
    rows = eval_prompts(P, arms, "sel", f)
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["pid"]] = r
    fp = by["fp"]
    md, en = {}, {}
    for l in REC:
        d = by[f"L{l}_4wb"]
        md[l] = mean([fp[p]["margin"] - d[p]["margin"] for p in fp])
        en[l] = mean([d[p]["nll"] - fp[p]["nll"] for p in fp])
    addr = sorted(REC, key=lambda l: -md[l])[:3]
    target = sum(en[l] for l in addr)
    rest = sorted([l for l in REC if l not in addr], key=lambda l: -en[l])
    ctrl, cum = [], 0.0
    for l in rest:
        if cum >= 0.9 * target:
            break
        if cum + en[l] <= 1.1 * target or not ctrl:
            ctrl.append(l)
            cum += en[l]
    # measure the combined arms once on the selection prompts; one adjustment step
    f2 = os.path.join(a.out, "sel_rows_combined.jsonl")
    open(f2, "w").close()
    meas = {}
    for it in range(3):
        rr = eval_prompts(P, {"fp": {}, "addr4_wb": st(addr), "ctrl4_wb": st(ctrl)}, f"sel_comb{it}", f2)
        bb = {}
        for r in rr:
            bb.setdefault(r["arm"], {})[r["pid"]] = r
        ea = mean([bb["addr4_wb"][p]["nll"] - bb["fp"][p]["nll"] for p in bb["fp"]])
        ec = mean([bb["ctrl4_wb"][p]["nll"] - bb["fp"][p]["nll"] for p in bb["fp"]])
        meas[it] = dict(addr_excess_nll=ea, ctrl_excess_nll=ec, ctrl=list(ctrl))
        log("combined", it, meas[it])
        left = [l for l in rest if l not in ctrl]
        if ec < 0.75 * ea and left:
            ctrl = ctrl + [left[0]]
        elif ec > 1.33 * ea and len(ctrl) > 1:
            ctrl = [l for l in ctrl if l != min(ctrl, key=lambda l: en[l])]
        else:
            break
    # final control = the measured set whose excess NLL is closest (log ratio) to the address arm's
    def gap(m):
        ea_, ec_ = m["addr_excess_nll"], m["ctrl_excess_nll"]
        return abs(math.log(max(ec_, 1e-9) / max(ea_, 1e-9)))
    best = min(meas.values(), key=gap)
    ctrl = best["ctrl"]
    json.dump(dict(model=a.model, rec_layers=REC, att_layers=ATT, margin_drop=md, excess_nll=en, address=addr,
                   control=ctrl, measured=meas, bits=B), open(sel_path, "w"), indent=1)
    log("address", addr, "control", ctrl)

if "main" in a.phases.split(","):
    P = make_prompts(tok, a.n_main, a.seed_main, lengths, paras)[si::sn]
    arms_all = {"fp": {}, "all4_wb": st(REC), "all4_snap": st(REC, "snapshot"),
                "kv2": {"kv": {i: (2, 2) for i in ATT}, "kv_group": 128, "kv_residual": 128}}
    want = a.arms.split(",")
    if "addr4_wb" in want or "ctrl4_wb" in want:
        sel = json.load(open(sel_path))
        arms_all["addr4_wb"] = st(sel["address"])
        arms_all["ctrl4_wb"] = st(sel["control"])
    arms = {k: arms_all[k] for k in want if k in arms_all}
    f = os.path.join(a.out, f"main_rows_{a.tag}{si}of{sn}.jsonl")
    open(f, "w").close()
    eval_prompts(P, arms, "main", f)

if "restore" in a.phases.split(","):
    rows = []
    for fn in sorted(os.listdir(a.out)):
        if fn.startswith("main_rows_"):
            rows += [json.loads(x) for x in open(os.path.join(a.out, fn))]
    by = {}
    for r in rows:
        by.setdefault(r["arm"], {})[r["pid"]] = r
    wb = by.get("all4_wb", {})
    wrong = [p for p, r in wb.items() if r["ftype"] == "wrong_record"][: a.restore_cap]
    extra = []
    if len(wrong) < a.restore_min:  # logit reading: add the prompts with the largest margin drop (flagged)
        cand = sorted([p for p in wb if p not in wrong], key=lambda p: wb[p]["margin"] - by["fp"][p]["margin"])
        extra = cand[: a.restore_min - len(wrong)]
    allP = {p["pid"]: p for p in make_prompts(tok, a.n_main, a.seed_main, lengths, paras)}
    todo = (wrong + extra)[si::sn]
    f = os.path.join(a.out, f"restore_rows_{si}of{sn}.jsonl")
    open(f, "w").close()
    arms = {"all4_wb": st(REC)}
    for l in REC:
        arms[f"restore_L{l}"] = st([x for x in REC if x != l])
    rr = eval_prompts([allP[p] for p in todo], arms, "restore", f)
    json.dump(dict(wrong=wrong, extra_margin_only=extra), open(os.path.join(a.out, f"restore_set_{si}of{sn}.json"), "w"))
log("done")
