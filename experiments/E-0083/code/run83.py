"""E-0083 runner, one cell = task x length. Per item, inside one statequant.apply(PACE48) context:
 whole  : BF16-cache prefill of the context (E-0068 a4), the cache copied to 3 rows, KIVI on rows KV4 / KV2 at the snapshot (row
          KV16 untouched), then the question (one call) and greedy decoding in one batch of 3, KIVI after every call.
 stream : (--stream) rows KV4 / KV2 only: 1,024-token prefill calls, KIVI after every call, then the same.
Rows are batched, so the KV arms see identical prompts, states and kernels. PACE rounds rows independently (per head / vector)."""
import argparse, json, os, time
import torch
import arms as A, arms68 as R, statequant as sq
from common59 import eos_ids, fq_asym, layer_kinds, log, stop_ids
from tasks83 import build, score
ap = argparse.ArgumentParser()
ap.add_argument("--cells", required=True, help="task:L[:stream],...")
ap.add_argument("--n", type=int, default=50); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", required=True)
ap.add_argument("--deadline_h", type=float, default=99); ap.add_argument("--chunk", type=int, default=1024)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False)
T0 = time.time()
R.cap_memory()
model, tok = R.load_model(os.environ["M4B"])
R.set_weights(model, "awqgptq4")
pace, _ = R.calibrate_pace(model, tok)
EOS, NLS = eos_ids(tok), stop_ids(tok)
kinds = layer_kinds(model); ATT = [i for i, k in kinds.items() if k == "attention"]
G = Rw = 32


class Kivi:
    def __init__(s, bits): s.bits, s.done = bits, 0

    def __call__(s, cache):
        n = cache.layers[ATT[0]].keys.shape[-2]; t = ((n - Rw) // G) * G if n > Rw else 0
        if t <= s.done: return
        for i in ATT:
            K, V = cache.layers[i].keys, cache.layers[i].values
            for r, b in enumerate(s.bits):
                if b < 16:
                    K[r:r+1, :, s.done:t] = fq_asym(K[r:r+1, :, s.done:t], b, G, -2)
                    V[r:r+1, :, s.done:t] = fq_asym(V[r:r+1, :, s.done:t], b, G, -1)
        s.done = t


def expand(cache, b):
    for l in cache.layers:
        for n in ("keys", "values"):
            x = getattr(l, n, None)
            if torch.is_tensor(x): setattr(l, n, x.repeat(b, 1, 1, 1))
        for n in ("recurrent_states", "conv_states"):
            x = getattr(l, n, None)
            if isinstance(x, (list, tuple)): setattr(l, n, [y.repeat(b, *[1] * (y.dim() - 1)) if torch.is_tensor(y) else y for y in x])
            elif isinstance(x, dict): setattr(l, n, {k: (y.repeat(b, *[1] * (y.dim() - 1)) if torch.is_tensor(y) else y) for k, y in x.items()})
            elif torch.is_tensor(x): setattr(l, n, x.repeat(b, *[1] * (x.dim() - 1)))


def fwd(ids, cache):
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()


def run(it, bits, stream):
    t0 = time.time(); B = len(bits); kv = Kivi(bits); cache = A.make_cache(model); ids = it["ctx_ids"]; step = 1024 if stream else a.chunk
    X = torch.tensor([ids], device="cuda")
    if stream: X = X.repeat(B, 1)
    with sq.apply(model, pace):
        for s in range(0, len(ids), step):
            fwd(X[:, s:s + step], cache)
            if stream: kv(cache)
        if not stream:
            expand(cache, B); sq.set_positions(model, [len(ids)] * B); kv(cache)
        torch.cuda.synchronize(); tp = time.time() - t0
        lg = fwd(torch.tensor([it["q_ids"]] * B, device="cuda"), cache); kv(cache)
        lp = torch.log_softmax(lg, -1); t2 = lp.topk(5); gf = it["gold_first"]
        sig = [dict(margin=float(t2.values[r, 0] - t2.values[r, 1]), gold_first_lp=float(lp[r, gf]), top5_ids=t2.indices[r].tolist(),
                    top5_lp=[round(v, 3) for v in t2.values[r].tolist()]) for r in range(B)]
        gen, lps, stop = [[] for _ in bits], [[] for _ in bits], [None] * B
        st = NLS if it["nl"] else EOS
        for k in range(it["cap"]):
            p, c = lp.max(-1)
            for r in range(B):
                if stop[r] is None:
                    t = int(c[r]); gen[r].append(t); lps[r].append(float(p[r]))
                    if t in st: stop[r] = t
            if all(x is not None for x in stop) or k == it["cap"] - 1: break
            lg = fwd(c[:, None], cache); kv(cache); lp = torch.log_softmax(lg, -1)
    td = time.time() - t0 - tp; rows = []
    for r, b in enumerate(bits):
        g = gen[r][:-1] if stop[r] is not None else gen[r]
        text = tok.decode(g, skip_special_tokens=False).strip() if it["task"] == "mrcr" else tok.decode(g, skip_special_tokens=False)
        rows.append(dict(id=it["id"], task=it["task"], L=it["L"], arm=f"KV{b}", prefill="stream" if stream else "whole", n_ctx=len(ids), n_q=len(it["q_ids"]),
                         score=score(it["task"], text, it), text=text, gold=it["gold"], n_gen=len(gen[r]), cap=int(stop[r] is None), mean_lp=sum(lps[r]) / len(lps[r]),
                         min_lp=min(lps[r]), **sig[r], sha=it["sha"], sec_prefill=round(tp, 2), sec_decode=round(td, 2), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1)))
    del cache
    return rows


for cell in a.cells.split(","):
    f = cell.split(":"); task, L, stream = f[0], int(f[1]) * 1024, "stream" in f
    name = f"{task}_{f[1]}k"; its = build(task, L, a.n, tok, a.smoke)
    if not a.smoke:
        json.dump([dict(id=x["id"], key=x["key"], sha=x["sha"], n=len(x["ctx_ids"]) + len(x["q_ids"])) for x in its], open(f"{os.environ['E83']}/results/items/{name}.json", "w"), indent=0)
    fn = f"{a.out}/rows_{name}.jsonl"; done = {(json.loads(l)["id"], json.loads(l)["prefill"]) for l in open(fn)} if os.path.exists(fn) else set()
    log("cell", cell, "n", len(its), "len", len(its[0]["ctx_ids"]), "cap", its[0]["cap"])
    for j, it in enumerate(its):
        for bits, s in [((16, 4, 2), False)] + ([((4, 2), True)] if stream else []):
            if (it["id"], "stream" if s else "whole") in done: continue
            if time.time() - T0 > a.deadline_h * 3600:
                log("DEADLINE reached, stopping in", cell, "item", j); raise SystemExit(0)
            torch.cuda.reset_peak_memory_stats(); rows = run(it, bits, s)
            with open(fn, "a") as o:
                for x in rows: o.write(json.dumps(x) + "\n")
            log(name, j, rows[0]["prefill"], "pre", rows[0]["sec_prefill"], "dec", rows[0]["sec_decode"], [(x["arm"], round(x["score"], 2), x["n_gen"], x["text"][:40]) for x in rows])
log("done")
