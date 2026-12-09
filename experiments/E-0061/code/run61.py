"""E-0061 long-context runner: MK-NIAH 16K / lookup 8K (E-0059 generators, locked answer rule), a list of cells.

Per item: for each weight set used by the cells (bf16 / awqgptq{4,3,2} / rtn{3,4}) one BF16-cache chunked prefill
(1024-token calls, B=1); every cell of that weight set forks the prefilled cache, applies its session at the snapshot
point (S8EF state store + KIVI K=V=bits G=R=32), then processes the question token by token and decodes greedily with
the locked stops (EOS / any newline token, cap 64) via common59.answer(), the session acting after every call.
Signals: first-answer-token margin (gold first token vs the other records' / needles' first tokens), log p of the gold
first token, top-5. Rows -> <out>/rows_<task>.jsonl (appended; resumable on (pid, cell)).
"""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common59 import (answer, decile, ids_sha, load_model, log, make_lk, make_mk, prefill, score,  # noqa: E402
                      scored_text, stop_ids, wiki_paragraphs)
from e61 import CELLS, Sess61, WeightSets, wkey, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["mkniah16k", "lookup8k"], required=True)
ap.add_argument("--cells", default="all")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
want = list(CELLS) if a.cells == "all" else a.cells.split(",")
assert all(w in CELLS for w in want), want
model, tok, impl = load_model()
wkeys = []
for c in want:
    k = wkey(CELLS[c])
    if k not in wkeys:
        wkeys.append(k)
ws = WeightSets(model, wkeys)
log("cells", want, "weight sets", wkeys, "sha", ws.sha)
stops = stop_ids(tok)
paras = wiki_paragraphs("train")
P = (make_mk(tok, paras, n=a.start + a.n, seed=a.seed) if a.task == "mkniah16k"
     else make_lk(tok, paras, n=a.start + a.n, seed=a.seed))[a.start:a.start + a.n]
if os.environ.get("E61_MEM_GIB"):  # hard cap on this process's allocator (r3: never grow into a co-tenant)
    torch.cuda.set_per_process_memory_fraction(float(os.environ["E61_MEM_GIB"]) * 2**30 /
                                               torch.cuda.get_device_properties(0).total_memory)
fname = os.path.join(a.out, f"rows_{a.task}.jsonl")
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["pid"], r["cell"]))
for k, pr in enumerate(P):
    out = []
    t0 = time.time()
    for wk in wkeys:
        cells = [c for c in want if wkey(CELLS[c]) == wk and (pr["pid"], c) not in done]
        if not cells:
            continue
        ws.set(wk)
        t1 = time.time()
        cache0, _ = prefill(model, pr["ctx_ids"])
        tp = time.time() - t1
        for c in cells:
            t2 = time.time()
            cache = copy.deepcopy(cache0) if c != cells[-1] else cache0
            sess = Sess61(model, CELLS[c])
            sess.after_forward(cache, record=True)  # snapshot point
            sig, gen, stopped, _ = answer(model, sess, cache, pr, stops)
            text = scored_text(tok, gen)
            ft, rid, sub = score(text, pr)
            cc = CELLS[c]
            out.append(dict(pid=pr["pid"], task=pr["task"], cell=c, w=cc["w"], wq=cc["wq"], kv=cc["kv"],
                            state=cc["state"], n_ctx=pr["n_ctx"], depth=round(pr["depth"], 4), decile=decile(pr),
                            gold=pr["gold"], target=pr["target"], answer=text, gen_ids=gen, gen_raw=tok.decode(gen),
                            n_gen=len(gen), stop=("cap" if stopped is None else int(stopped)), ftype=ft, subtype=sub,
                            parsed_rec=rid, correct=int(ft == "correct"), wrong_record=int(ft == "wrong_record"),
                            malformed=int(ft == "malformed"), cap=int(stopped is None), **sig, ids_sha=ids_sha(pr),
                            state_relerr_snap=(sum(sess.stats["state_relerr"].values()) /
                                               max(1, len(sess.stats["state_relerr"]))) if sess.stats["state_relerr"]
                            else None, sec_prefill_shared=round(tp, 2), n_cells_shared=len(cells),
                            sec=round(time.time() - t2 + tp / len(cells), 2)))
            del cache, sess
        del cache0
        torch.cuda.empty_cache()
    write_jsonl(fname, out)
    log(k, pr["pid"], pr["n_ctx"], f"{time.time() - t0:.1f}s", f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f}",
        {r["cell"]: (r["ftype"][:4], r["answer"][:12], round(r["margin"], 2)) for r in out})
log("done", len(P))
