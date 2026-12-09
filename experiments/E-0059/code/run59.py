"""E-0059 runner: one task, a list of weight arms, development items in generator order.

Per item and arm: swap in the arm's weights (RTN g128 per linear; restores from results/<arms>.json), B=1 prefill in
1024-token calls (KV and recurrent state BF16: no cache quantization in any arm), question token by token, the
first-answer-token signals (margin of the gold value's first token over the other records' / needles' first tokens,
log p of the gold first token, top-5), greedy decoding with the locked stops (EOS, any newline token; cap 64). Scorer:
MK-NIAH = exact match of the extracted value (+ wrong_record = another needle's value); lookup = the E-0057 locked
answer rule (whole record, case-preserving) + wrong_record. Rows -> <out>/rows_<task>.jsonl (appended; resumable).
Arms: bf16 (base 16), ref (8), base3 (3), base2 (2), and any arm named in --arms-file (spike / fisher / rand).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common59 import (LK_SEED, MK_SEED, HybridQ, WeightArms, answer, decile, ids_sha, load_model, log,  # noqa: E402
                      make_lk, make_mk, prefill, score, scored_text, stop_ids, wiki_paragraphs, write_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["mkniah16k", "lookup8k"], required=True)
ap.add_argument("--arms", required=True)
ap.add_argument("--arms-file", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
FIXED = {"bf16": {"base": 16}, "ref": {"base": 8}, "base3": {"base": 3}, "base2": {"base": 2}}
SPEC = dict(FIXED)
arms_sha = None
if a.arms_file:
    import hashlib
    arms_sha = hashlib.sha256(open(a.arms_file, "rb").read()).hexdigest()[:16]
    for k, v in json.load(open(a.arms_file))["arms"].items():
        SPEC[k] = v["spec"]
want = a.arms.split(",")
assert all(w in SPEC for w in want), want
model, tok, impl = load_model()
bits = sorted({SPEC[w]["base"] for w in want if SPEC[w]["base"] < 16} |
              {SPEC[w].get("restore_bits", 8) for w in want if SPEC[w].get("restore")} - {16})
wa = WeightArms(model, bits=tuple(bits))
built = {}
for w in want:
    built[w] = wa.build(SPEC[w])
    log("arm", w, "base", SPEC[w]["base"], "bytes", wa.bytes(SPEC[w]),
        "restored rows", sum(len(r.get("rows") or []) for r in (SPEC[w].get("restore") or {}).values()))
stops = stop_ids(tok)
paras = wiki_paragraphs("train")
P = (make_mk(tok, paras, n=a.start + a.n, seed=MK_SEED) if a.task == "mkniah16k"
     else make_lk(tok, paras, n=a.start + a.n, seed=LK_SEED))[a.start:a.start + a.n]
fname = os.path.join(a.out, f"rows_{a.task}.jsonl")
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["pid"], r["arm"]))
for k, pr in enumerate(P):
    out = []
    t0 = time.time()
    for w in want:
        if (pr["pid"], w) in done:
            continue
        t1 = time.time()
        for name, m in wa.mods.items():
            m.weight.data = built[w][name]
        cache, _ = prefill(model, pr["ctx_ids"])
        tp = time.time() - t1
        sess = HybridQ(model, {})
        sig, gen, stopped, _ = answer(model, sess, cache, pr, stops)
        text = scored_text(tok, gen)
        ft, rid, sub = score(text, pr)
        out.append(dict(pid=pr["pid"], task=pr["task"], arm=w, n_ctx=pr["n_ctx"], depth=round(pr["depth"], 4),
                        decile=decile(pr), gold=pr["gold"], target=pr["target"], answer=text, gen_ids=gen,
                        gen_raw=tok.decode(gen), n_gen=len(gen), stop=("cap" if stopped is None else int(stopped)),
                        ftype=ft, subtype=sub, parsed_rec=rid, correct=int(ft == "correct"),
                        wrong_record=int(ft == "wrong_record"), **sig, ids_sha=ids_sha(pr), arms_sha=arms_sha,
                        sec_prefill=round(tp, 2), sec=round(time.time() - t1, 2)))
        del cache, sess
    torch.cuda.empty_cache()
    write_jsonl(fname, out)
    log(k, pr["pid"], pr["n_ctx"], f"{time.time() - t0:.1f}s",
        {r["arm"]: (r["ftype"][:5], r["answer"][:16], round(r["margin"], 2)) for r in out})
log("done", len(P))
