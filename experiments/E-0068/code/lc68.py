"""E-0068 long-context retrieval runner (endpoint 3): E-0061 / E-0059 generators (common59.make_mk = RULER-style
MK-NIAH, 4 needles, 7-digit values; common59.make_lk = 64-record lookup) at L = 16K or 64K tokens, all seven arms per
item, B = 1, locked answer rule (greedy, stop at EOS / any newline token, cap 64; common59.answer / score).

Per item and weight set (bf16 / awqgptq4 / awqgptq3; e61.WeightSets, all three on the GPU):
  a0          BF16 chunked prefill (1024-token calls), then question + answer on the BF16 cache.
  a1          prefill under the HybridQuant hooks: K/V of every token rounded at write (KV4 g128); the state is rounded
              only at the end of the prompt (state hook enabled on the last prefill call only, = the single-call
              prefill HybridQuant measures), then every question / answer step under KV4 + S8EF.
  a2 a3 a5    one shared W4 BF16-cache prefill (KIVI's published semantics: the prompt is processed in full precision
  (a6 on W3)  and stored quantized), forked per arm; the arm's session (e61.Sess61: KIVI on complete groups, S8EF
              state) acts at the snapshot (prompt end) and after every later call.
  a4          its own W4 prefill under statequant.apply(pace48) (PACE rounds at its own positions every 256 prompt
              tokens / 8 decoded tokens), KIVI KV4 at the snapshot and after every call.
Signals (common59.answer): first-answer-token margin (gold first token vs the other records' / needles' first
tokens), log p of the gold first token, top-5. Rows -> <out>/rows_<task>.jsonl (appended; resumable on (pid, arm))."""
import argparse
import copy
import json
import os
import time

import torch

import arms68 as R
from common59 import answer, decile, ids_sha, log, make_lk, make_mk, score, scored_text, stop_ids, wiki_paragraphs
from e61 import WeightSets, write_jsonl

PF_CHUNK = 1024
SEEDS = {("mk", 16384): 68116, ("mk", 65536): 68164, ("lk", 16384): 68016, ("lk", 65536): 68064}
SMOKE_SEEDS = {("mk", 16384): 68916, ("mk", 65536): 68964, ("lk", 16384): 68816, ("lk", 65536): 68864}

ap = argparse.ArgumentParser()
ap.add_argument("--gen", choices=["mk", "lk"], required=True)
ap.add_argument("--L", type=int, choices=[16384, 65536], required=True)
ap.add_argument("--arms", default=",".join(R.ARMS))
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
want = a.arms.split(",")
assert all(x in R.ARMS for x in want), want
R.cap_memory()
model, tok = R.load_model(os.environ["M4B"])
keys = []
for x in want:
    if R.wkey(x) not in keys:
        keys.append(R.wkey(x))
ws = WeightSets(model, [k for k in keys if k != "bf16"])
pace = pinfo = None
if "a4" in want:
    ws.set("awqgptq4")
    pace, pinfo = R.calibrate_pace(model, tok)
    ws.set("bf16")
seed = (SMOKE_SEEDS if a.smoke else SEEDS)[(a.gen, a.L)]
paras = wiki_paragraphs("train")
P = (make_mk if a.gen == "mk" else make_lk)(tok, paras, n=a.n, seed=seed, L=a.L)
task = f"{a.gen}{a.L // 1024}k"
stops = stop_ids(tok)
fname = os.path.join(a.out, f"rows_{task}.jsonl")
json.dump({"task": task, "seed": seed, "n": a.n, "arms": want, "weights_sha": ws.sha, "pace": pinfo,
           "mem_cap_gib": os.environ.get("E68_MEM_GIB")}, open(os.path.join(a.out, f"info_{task}.json"), "w"),
          default=str)
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["pid"], r["arm"]))


@torch.no_grad()
def prefill(ids, cache):
    """Chunked prefill (1024-token calls) into `cache`, under whatever store-time context the caller holds."""
    dev = next(model.parameters()).device
    for s0 in range(0, len(ids), PF_CHUNK):
        model(input_ids=torch.tensor([ids[s0:s0 + PF_CHUNK]], device=dev), past_key_values=cache, use_cache=True,
              logits_to_keep=1)
    return cache


def last_cut(ids):
    """Start of the last prefill call (a1: the state hook is enabled from this call on)."""
    return ((len(ids) - 1) // PF_CHUNK) * PF_CHUNK


def run_arm(arm, pr, cache, rt):
    """Snapshot + question + answer. a1 / a4 run their own prefill here, inside ONE store-time context with the
    answer (statequant counts positions inside one apply(); HybridQuant's EF residual lives inside one context):
    a1: prompt up to the last prefill call under the KV-only hooks, then the last call + answer under KV4 + S8EF."""
    sess = rt.session()
    c = R.ARMS[arm]
    t = time.time()
    if c["kv"] == "hq":
        cut = last_cut(pr["ctx_ids"])
        if cut:
            with rt.context(state=False):
                prefill(pr["ctx_ids"][:cut], cache)
        with rt.context(state=True):
            prefill(pr["ctx_ids"][cut:], cache)
            sig, gen, stopped, _ = answer(model, sess, cache, pr, stops)
    elif c["state"] == "pace48":
        with rt.context():
            prefill(pr["ctx_ids"], cache)
            sess.after_forward(cache, record=True)        # KIVI snapshot (state left to PACE)
            sig, gen, stopped, _ = answer(model, sess, cache, pr, stops)
    else:
        sess.after_forward(cache, record=True)            # snapshot: KIVI on complete groups, S8EF state store
        sig, gen, stopped, _ = answer(model, sess, cache, pr, stops)
    text = scored_text(tok, gen)
    ft, rid, sub = score(text, pr)
    st = sess.stats["state_relerr"]
    hq = rt.last_stats.last_state_rel_err if rt.last_stats is not None else {}
    return dict(pid=pr["pid"], task=task, gen=a.gen, L=a.L, arm=arm, n_ctx=pr["n_ctx"], depth=round(pr["depth"], 4),
                decile=decile(pr), gold=pr["gold"], target=pr["target"], answer=text, gen_ids=gen,
                gen_raw=tok.decode(gen), n_gen=len(gen), stop=("cap" if stopped is None else int(stopped)), ftype=ft,
                subtype=sub, parsed_rec=rid, correct=int(ft == "correct"), wrong_record=int(ft == "wrong_record"),
                malformed=int(ft == "malformed"), cap=int(stopped is None), **sig, ids_sha=ids_sha(pr),
                state_relerr_snap=(sum(st.values()) / len(st)) if st else None,
                hq_state_relerr_last=(sum(hq.values()) / len(hq)) if hq else None, sec=round(time.time() - t, 2))


for k, pr in enumerate(P):
    out, t0 = [], time.time()
    todo = [x for x in want if (pr["pid"], x) not in done]
    for wk in keys:
        arms_w = [x for x in todo if R.wkey(x) == wk]
        if not arms_w:
            continue
        ws.set(wk)
        shared = [x for x in arms_w if R.ARMS[x]["kv"] != "hq" and R.ARMS[x]["state"] != "pace48"]
        if shared:
            tp = time.time()
            cache0 = prefill(pr["ctx_ids"], R.ArmRuntime(model, shared[0]).make_cache())
            tp = time.time() - tp
            for x in shared:
                cache = copy.deepcopy(cache0) if x != shared[-1] else cache0
                out.append(run_arm(x, pr, cache, R.ArmRuntime(model, x)))
                out[-1]["sec_prefill_shared"] = round(tp, 2)
                del cache
            del cache0
        for x in [x for x in arms_w if x not in shared]:
            rt = R.ArmRuntime(model, x, pace if R.ARMS[x]["state"] == "pace48" else None)
            out.append(run_arm(x, pr, rt.make_cache(), rt))
        torch.cuda.empty_cache()
    write_jsonl(fname, out)
    log(k, pr["pid"], pr["n_ctx"], f"{time.time() - t0:.1f}s", f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f}",
        {r["arm"]: (r["ftype"][:4], r["answer"][:14], round(r["margin"], 2)) for r in out})
log("done", len(P))
