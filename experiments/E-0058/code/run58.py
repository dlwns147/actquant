"""E-0058 runner: one length, the six registered arms, prompts of the locked manifest (in manifest order).

Per prompt: fp runs first (BF16 weights, BF16 KV) and its keys / recurrent states at the query position are the
reference for the key-error signals. Every other arm swaps in its weights (W4 RTN g128 everywhere, plus its BF16
restores), runs its own B=1 prefill (PF_CHUNK-token calls, KV BF16 during the prefill), applies KIVI at the snapshot
point (K2 V4, or K8 V4 for k8; G = R = 32) and after every later call, processes the question token by token, reads
the first-answer-token signals and decodes greedily (stops: EOS and any newline token; cap 64). b0 and k8 share the
W4 prefill (k8 on a clone; they differ only in the KIVI key bits). Rows -> <out>/rows_L<len>.jsonl (appended;
resumable). prodW_aff's rows come from the locked results/exchange.json (its sha256 is checked).
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common58 import (ARMS, HybridQ, WeightArms, answer, arm_specs, capture_keys, classify, clone_cache, ids_sha,  # noqa: E402
                      key_errors, layer_kinds, log, load_model, make_prompts, position_third, prefill, scored_text,
                      stop_ids, wiki_paragraphs, write_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--length", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default=",".join(ARMS))
ap.add_argument("--start", type=int, default=0, help="first prompt (index within this length, manifest order)")
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
man = {json.loads(x)["pid"]: json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))}
EX = os.path.join(E, "results", "exchange.json")
ex_sha = hashlib.sha256(open(EX, "rb").read()).hexdigest()
assert open(os.path.join(E, "results", "exchange.sha256")).read().split()[0] == ex_sha, "exchange.json changed"
exch = json.load(open(EX))

model, tok, impl = load_model()
kinds = layer_kinds(model)
REC = [i for i, k in kinds.items() if k == "recurrent"]
ATT = [i for i, k in kinds.items() if k == "attention"]
SPEC = arm_specs(model, exch, a.length)
wa = WeightArms(model)
want = a.arms.split(",")
assert all(w in SPEC for w in want) and want[0] == "fp", want  # fp first: the key-error reference
stops = stop_ids(tok)
log("recurrent", len(REC), "attention", ATT, "stop ids", len(stops), "exchange", ex_sha[:16],
    "prodW_aff rows", sum(len(v) for v in SPEC["prodW_aff"]["w"]["rows"].values()))
P = [p for p in make_prompts(tok, wiki_paragraphs("train")) if p["L"] == a.length][a.start:a.start + a.n]
for p in P:
    assert ids_sha(p) == man[p["pid"]]["ids_sha"], p["pid"]  # the locked manifest
fname = os.path.join(a.out, f"rows_L{a.length}.jsonl")
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["pid"], r["arm"]))


def row(pr, an, sig, gen, stopped, kq, ks, sd, dt):
    text = scored_text(tok, gen)
    ft, rid, sub = classify(text, pr)
    gr = pr["doc_rank"][pr["target"]]
    pr_rank = pr["doc_rank"][rid] if rid is not None else None
    return dict(pid=pr["pid"], L=pr["L"], n_ctx=pr["n_ctx"], arm=an, attn=impl, gold=pr["gold"], target=pr["target"],
                position=position_third(pr), gold_doc_rank=gr, gen_ids=gen, gen_raw=tok.decode(gen), answer=text,
                n_gen=len(gen), stop=("cap" if stopped is None else int(stopped)), ftype=ft, subtype=sub,
                parsed_rec=rid, parsed_doc_rank=pr_rank, rank_dist=(None if pr_rank is None else pr_rank - gr),
                **sig, key_relerr_q=kq, key_relerr_stored=ks, state_relerr_q=sd, exchange_sha=ex_sha[:16],
                sec=round(dt, 2))  # sec: this arm's prefill (shared for b0 / k8) + answer phase


# group arms by prefill weights (b0 and k8 share one W4 prefill)
groups = []
for an in want:
    wk = SPEC[an]["wkey"]
    if groups and groups[-1][0] == wk:
        groups[-1][1].append(an)
    elif any(g[0] == wk for g in groups):
        next(g for g in groups if g[0] == wk)[1].append(an)
    else:
        groups.append((wk, [an]))
log("prefill groups", groups)

for k, pr in enumerate(P):
    todo = [w for w in want if (pr["pid"], w) not in done]
    if not todo:
        continue
    t0 = time.time()
    ctx = pr["ctx_ids"]
    out, ref = [], None
    for wk, arms in groups:
        if not any(x in todo for x in arms) and wk != "fp":  # fp always runs (the key reference); its row only once
            continue
        t1 = time.time()
        wa.set(wk, SPEC[arms[0]]["w"])
        base, _ = prefill(model, ctx)
        tp = time.time() - t1
        for j, an in enumerate(arms):
            t2 = time.time()
            cache = base if j == len(arms) - 1 else clone_cache(base)
            sess = HybridQ(model, SPEC[an]["kv"])
            sess.snapshot(cache, record=False)
            box, cb = capture_keys(ATT, REC)
            sig, gen, stopped, _ = answer(model, sess, cache, pr, stops, after_q=cb)
            if an == "fp":
                ref = box
            kq, ks, sd = key_errors(box, ref)
            if (pr["pid"], an) not in done:
                out.append(row(pr, an, sig, gen, stopped, kq, ks, sd, time.time() - t2 + (tp if j == 0 else 0)))
            del cache, sess, box
        del base
    wa.set("fp", {"w4": False})
    del ref
    torch.cuda.empty_cache()
    write_jsonl(fname, out)
    log(k, pr["pid"], pr["L"], pr["n_ctx"], f"{time.time() - t0:.1f}s",
        {r["arm"]: (r["ftype"][:5], r["answer"][:24], round(r["margin"], 2)) for r in out})
log("done", len(P))
