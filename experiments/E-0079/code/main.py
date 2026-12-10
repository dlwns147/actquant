"""python main.py A|B (one process each; B waits for results/picks.json). All streams token by token (step = 1). Items 1-4. Split A: fp, kv2/3/4, per-layer incremental and read-only scores (b = 2, 3),
picks -> results/picks.json (written before any split-B stream). Split B: fp, kv2/3/4, both picks incrementally.
Item 4 (both splits) at the 8K window. Per-token NLL / margin / argmax -> results/raw_<split>.npz."""
import itertools, json, os, sys, time, numpy as np, torch
from core import *
d = torch.load("results/traces.pt"); m = load(); H8 = 7680
sp = np.array([x["split"] for x in d["meta"]])


def mean(o, w=H8): return o[f"nll.{w}"].mean(1)


def base(split):
    ids = d["ids"][np.where(sp == split)[0]].cuda(); out = {}; sn = {}
    out["fp"], cf = run(m, ids, {}, snaps=sn, snap_at=WINS)
    clean = {l: (cf.layers[l].keys, cf.layers[l].values) for l in ATT}
    for b in (2, 3, 4):
        s2, raw = {}, ({} if b == 2 else None)
        out[f"kv{b}"], _ = run(m, ids, {l: b for l in ATT}, snaps=s2, snap_at=(H8,) if b == 2 else (), raw=raw)
        if b == 2: k2s, k2r = s2[H8], raw_rows(raw, s2[H8], H8)
        print(split, f"kv{b}", time.strftime("%T"), flush=True)
    for w in WINS:
        for b in (2, 3, 4):
            r = run_read(m, ids, w, sn[w], clean, {l: b for l in ATT}); out.setdefault(f"readall{b}", {}).update(r)
    # item 4: reads at 4 b from the window start on, unless named otherwise
    f4 = {l: 4 for l in ATT}; fr = {l: (clean[l][0][:, :, :H8], clean[l][1][:, :, :H8]) for l in ATT}
    cont = lambda st, rows, b: run(m, ids, {l: b for l in ATT}, cache=splice(st, rows, b), start=H8)[0]
    out["H_kv2rows4_kv2state"] = cont(k2s, k2r, 4)           # registered: rows written under KV2 reads, stored at 4 b
    out["H_kv2rows4_fpstate"] = cont(sn[H8], k2r, 4)         # same rows, FP recurrent state at the window start
    out["fprows4_kv2state"] = cont(k2s, fr, 4)               # state share alone
    out["fprows4_fpstate"] = cont(sn[H8], fr, 4)             # 4-bit storage floor
    out["fprows2_fpstate"] = cont(sn[H8], fr, 2)             # read share: clean rows at 2 b
    out["noop_kv2"] = cont(k2s, k2r, 2)
    chk = {"kv2rows_at_2b_eq_kv2": bool(np.array_equal(out["noop_kv2"][f"nll.{H8}"], out["kv2"][f"nll.{H8}"]))}
    for w in WINS:
        chk[f"read_noround_eq_fp_{w}"] = bool(np.array_equal(run_read(m, ids, w, sn[w], clean, {})[f"nll.{w}"], out["fp"][f"nll.{w}"]))
    print("CHECK", chk, flush=True); json.dump(chk, open(f"results/smoke/check_{split}.json", "w")); save(split, out)
    raw, cq, cfs = write_cleanstate(m, ids, 2, H8, log=f"{split} cleanstate")
    cr = raw_rows(raw, cq, H8)
    out["H_cleanstate_rows4_fpstate"] = cont(sn[H8], cr, 4)  # rows written under KV2 reads with the clean state supplied
    out["cleanstate_kv2"] = cont(sn[H8], cr, 2)
    return ids, out, sn, clean


def save(split, out):
    np.savez_compressed(f"results/raw_{split}.npz", idx=np.array([x["idx"] for x in d["meta"] if x["split"] == split]),
                        **{f"{a}|{k}": v.astype(np.float16 if k.startswith("mar") else v.dtype) for a, o in out.items() for k, v in o.items()})


t0 = time.time(); who = sys.argv[1]; BITS = (2, 3)
ids, out, sn, clean = base(who); save(who, out)
if who == "A":
    for l in ATT:
        for b in BITS:
            out[f"inc.{l}.{b}"], _ = run(m, ids, {l: b})
            for w in WINS: out.setdefault(f"read.{l}.{b}", {}).update(run_read(m, ids, w, sn[w], clean, {l: b}))
        print("layer", l, time.strftime("%T"), flush=True)
        save("A", out)
    fp = mean(out["fp"]); cost = {k: {(l, b): float((mean(out[f"{k}.{l}.{b}"]) - fp).mean()) for l in ATT for b in BITS} for k in ("inc", "read")}

    def pick(k):
        """min summed score over the 3^8 assignments with sum of bits <= 24 (equal layer shapes = KV3's bytes); b = 4
        costs 0: the prereg scores b in {2, 3} only."""
        best = min((sum(cost[k].get((l, b), 0.) for l, b in zip(ATT, c)), c)
                   for c in itertools.product((2, 3, 4), repeat=8) if sum(c) <= 24)
        return dict(score=best[0], bits=list(best[1]))
    picks = {k: pick(k) for k in ("inc", "read")}
    json.dump(dict(picks=picks, layers=ATT, cost={k: {f"{l}.{b}": v for (l, b), v in c.items()} for k, c in cost.items()}), open("results/picks.tmp", "w"), indent=1)
    os.rename("results/picks.tmp", "results/picks.json"); print(picks, flush=True)
else:
    del sn, clean; torch.cuda.empty_cache()
    log = "results/logs/E-0079-A.log"
    while not os.path.exists("results/picks.json"):
        if time.time() - t0 > 4 * 3600 or "\nEXIT" in open(log).read(): sys.exit("split A gave no picks")
        time.sleep(20)
    for k, p in json.load(open("results/picks.json"))["picks"].items():
        out[f"pick_{k}"], _ = run(m, ids, dict(zip(ATT, p["bits"]))); save("B", out); print("pick", k, flush=True)
print("DONE", (time.time() - t0) / 3600, "h; peak GiB", torch.cuda.max_memory_allocated() / 2**30)
