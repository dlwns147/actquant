"""E-0057 runner: one length, the registered arms, prompts of the locked manifest (in manifest order).

Per prompt: an FP chunked prefill (64-token calls, B=1) is shared by fp / s3_dec / kv2 (each on its own copy); each
ingestion arm (s4_ing / s3_ing / s2_ing) runs its own chunked prefill at B=1 (same 64-token chunks, same batch size
as fp), its state rounded with its own bits after every chunk (common57.batched_ingest with one cfg).
All arms then process the question token by token and decode greedily with writeback (state arms) / KIVI (kv2) after
every call; stops: EOS and any newline token; cap 64. Rows -> <out>/rows_L<len>.jsonl (appended; resumable).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common57 import (answer, arm_cfgs, batched_ingest, chunked_prefill, classify, clone_cache, HybridQ, ids_sha, layer_kinds, log,  # noqa: E402
                      load_model, make_prompts, position_third, scored_text, state_drift, stop_ids, wiki_paragraphs,
                      write_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--length", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default="s4_ing,s3_ing,s2_ing,fp,s3_dec,kv2")
ap.add_argument("--start", type=int, default=0, help="first prompt (index within this length, manifest order)")
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
man = {json.loads(x)["pid"]: json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))}

model, tok, impl = load_model()
kinds = layer_kinds(model)
REC = [i for i, k in kinds.items() if k == "recurrent"]
ATT = [i for i, k in kinds.items() if k == "attention"]
ARMS = arm_cfgs(REC, ATT)
want = a.arms.split(",")
assert all(w in ARMS for w in want), want
stops = stop_ids(tok)
log("recurrent", len(REC), "attention", ATT, "stop ids", len(stops))
P = [p for p in make_prompts(tok, wiki_paragraphs("train")) if p["L"] == a.length][a.start:a.start + a.n]
for p in P:
    assert ids_sha(p) == man[p["pid"]]["ids_sha"], p["pid"]  # the locked manifest
fname = os.path.join(a.out, f"rows_L{a.length}.jsonl")
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["pid"], r["arm"]))


def row(pr, an, sig, gen, stopped, relerr, drift, dt):
    text = scored_text(tok, gen)
    ft, rid, sub = classify(text, pr)
    gr = pr["doc_rank"][pr["target"]]
    pr_rank = pr["doc_rank"][rid] if rid is not None else None
    return dict(pid=pr["pid"], L=pr["L"], n_ctx=pr["n_ctx"], arm=an, attn=impl, gold=pr["gold"], target=pr["target"],
                position=position_third(pr), gold_doc_rank=gr, gen_ids=gen, gen_raw=tok.decode(gen), answer=text,
                n_gen=len(gen), stop=("cap" if stopped is None else int(stopped)), ftype=ft, subtype=sub,
                parsed_rec=rid, parsed_doc_rank=pr_rank, rank_dist=(None if pr_rank is None else pr_rank - gr),
                **sig, state_relerr={str(k): round(v, 5) for k, v in relerr.items()},
                state_drift={str(k): round(v, 5) for k, v in drift.items()}, sec=round(dt, 2))  # sec: answer phase (+ copy) only


for k, pr in enumerate(P):
    todo = [w for w in want if (pr["pid"], w) not in done]
    if not todo:
        continue
    t0 = time.time()
    ctx = pr["ctx_ids"]
    fp_cache, _ = chunked_prefill(model, ctx)  # FP, B=1 (shared by fp / s3_dec / kv2)
    out = []
    for an in todo:
        t1 = time.time()
        spec = ARMS[an]
        sess = HybridQ(model, spec["cfg"])
        if spec["ingest"]:  # its own B=1 chunked prefill (same batch size as fp), rounded after every chunk
            caches, rels = batched_ingest(model, ctx, [spec["cfg"]])
            cache, relerr = caches[0], rels[0]
            del caches
        else:
            cache = clone_cache(fp_cache)
            sess.snapshot(cache, record=True)
            relerr = dict(sess.stats["state_relerr"])
        drift = state_drift(cache, fp_cache)
        sig, gen, stopped, _ = answer(model, sess, cache, pr, stops)
        out.append(row(pr, an, sig, gen, stopped, relerr, drift, time.time() - t1))
        del cache, sess
    del fp_cache
    torch.cuda.empty_cache()
    write_jsonl(fname, out)
    log(k, pr["pid"], pr["L"], pr["n_ctx"], f"{time.time() - t0:.1f}s",
        {r["arm"]: (r["ftype"][:5], r["answer"][:24], round(r["margin"], 2)) for r in out})
log("done", len(P))
