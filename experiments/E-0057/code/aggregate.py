"""E-0057 aggregation: raw rows -> per_unit.jsonl, outputs.jsonl, registered_verdict.json, summary.json / summary.md.

Usage: python code/aggregate.py <raw dir with rows_L*.jsonl> <results dir> [--expect N]
Registered decision (prereg "Scorer" / "Other cells"): per cell (arm vs fp, one length) the paired net count
  net = sum_p (wrong_arm[p] - wrong_fp[p])  over the prompts in manifest order;
bootstrap: numpy default_rng(57001) (fresh per cell), 10,000 draws of n prompt indices with replacement, each draw's
net count; endpoints = the 250th and 9,750th values of the sorted draws counting from one (s[249], s[9749]).
  revive / WIN : net >= 20 and lower >= 11;  close / KILL : net <= 9 and upper <= 19;  else HOLD.
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_ARMS = ["s2_ing", "s3_ing", "s4_ing", "s3_dec"]
ARMS = ["fp", "s4_ing", "s3_ing", "s2_ing", "s3_dec", "kv2"]
LTAG = {8192: "8k", 32768: "32k"}
N_DRAWS, SEED = 10000, 57001


def boot_counts(d, seed=SEED, draws=N_DRAWS):
    """d: per-prompt paired differences (ints) in manifest order -> (net, lower, upper, sorted draws)."""
    d = np.asarray(d, dtype=np.int64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    s = np.sort(d[idx].sum(1))
    return int(d.sum()), int(s[249]), int(s[9749]), s


def decide(net, lo, hi):
    if net >= 20 and lo >= 11:
        return "WIN"
    if net <= 9 and hi <= 19:
        return "KILL"
    return "HOLD"


def main(raw, res, expect=None):
    man = [json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))]
    order = {m["pid"]: i for i, m in enumerate(man)}
    rows = []
    for fn in sorted(os.listdir(raw)):
        if fn.startswith("rows_L") and fn.endswith(".jsonl"):
            rows += [json.loads(x) for x in open(os.path.join(raw, fn))]
    rows = [r for r in rows if r["arm"] in ARMS]
    seen = Counter((r["pid"], r["arm"]) for r in rows)
    dup = [k for k, c in seen.items() if c > 1]
    assert not dup, f"duplicate rows {dup[:3]}"
    by = defaultdict(dict)  # (L, arm) -> pid -> row
    for r in rows:
        by[(r["L"], r["arm"])][r["pid"]] = r
    complete = {}
    for L in LTAG:
        for an in ARMS:
            complete[f"{an}@{LTAG[L]}"] = len(by[(L, an)])
    if expect is not None:
        bad = {k: v for k, v in complete.items() if v != expect}
        assert not bad, f"incomplete cells (expected {expect}): {bad}"
    os.makedirs(res, exist_ok=True)
    # per_unit.jsonl
    with open(os.path.join(res, "per_unit.jsonl"), "w") as f:
        for r in sorted(rows, key=lambda r: (order[r["pid"]], ARMS.index(r["arm"]))):
            t = LTAG[r["L"]]
            b = {"length": t, "position": r["position"]}
            for m, v in ((f"wrong_record_{t}", r["ftype"] == "wrong_record"), (f"malformed_{t}", r["ftype"] == "malformed"),
                         (f"correct_{t}", r["ftype"] == "correct")):
                f.write(json.dumps({"metric": m, "group": r["arm"], "unit": r["pid"], "value": int(v), "by": b}) + "\n")
    with open(os.path.join(res, "outputs.jsonl"), "w") as f:
        for r in sorted(rows, key=lambda r: (order[r["pid"]], ARMS.index(r["arm"]))):
            f.write(json.dumps(r) + "\n")
    # registered verdict
    cells = {}
    for L, t in LTAG.items():
        fp = by[(L, "fp")]
        for an in ARMS[1:]:
            ar = by[(L, an)]
            pids = sorted(set(fp) & set(ar), key=lambda p: order[p])
            if not pids:
                continue
            d = [int(ar[p]["ftype"] == "wrong_record") - int(fp[p]["ftype"] == "wrong_record") for p in pids]
            net, lo, hi, _ = boot_counts(d)
            dec = decide(net, lo, hi)
            role = "state" if an in STATE_ARMS else "comparator (kv2: cannot revive or close C-0145)"
            cells[f"{an}@{t}"] = dict(arm=an, length=t, n=len(pids), net=net, lower_250th=lo, upper_9750th=hi,
                                      rate_diff=net / len(pids), wrong_arm=sum(ar[p]["ftype"] == "wrong_record" for p in pids),
                                      wrong_fp=sum(fp[p]["ftype"] == "wrong_record" for p in pids), decision=dec,
                                      g0164_action=(("revive C-0145 in this regime" if dec == "WIN" else
                                                     "close this cell" if dec == "KILL" else "open (HOLD)")
                                                    if an in STATE_ARMS else "comparator only"), role=role)
    inc = None
    a3, d3 = by[(32768, "s3_ing")], by[(32768, "s3_dec")]
    pids = sorted(set(a3) & set(d3), key=lambda p: order[p])
    if pids:
        d = [int(a3[p]["ftype"] == "wrong_record") - int(d3[p]["ftype"] == "wrong_record") for p in pids]
        net, lo, hi, _ = boot_counts(d)
        inc = dict(n=len(pids), net=net, lower_250th=lo, upper_9750th=hi, rate_diff=net / len(pids),
                   note="reported, not a verdict row")
    prim = cells.get("s3_ing@32k")
    ver = dict(primary=dict(cell="s3_ing@32k vs fp", **(prim or {}), verdict=(prim or {}).get("decision", "NO DATA")),
               cells=cells, ingestion_increment_s3ing_minus_s3dec_32k=inc, n_per_cell=complete,
               rule="WIN: net>=20 & lower>=11; KILL: net<=9 & upper<=19; else HOLD; bootstrap default_rng(57001), "
                    "10,000 draws, sorted[249] / sorted[9749], manifest order",
               revived_regimes=[k for k, c in cells.items() if c["arm"] in STATE_ARMS and c["decision"] == "WIN"],
               closed_cells=[k for k, c in cells.items() if c["arm"] in STATE_ARMS and c["decision"] == "KILL"])
    json.dump(ver, open(os.path.join(res, "registered_verdict.json"), "w"), indent=1)
    # breakdown summary
    summ = {}
    for L, t in LTAG.items():
        for an in ARMS:
            rr = [by[(L, an)][p] for p in sorted(by[(L, an)], key=lambda p: order[p])]
            if not rr:
                continue
            ft = Counter(r["ftype"] for r in rr)
            sub = Counter(r["subtype"] for r in rr if r["subtype"])
            stops = Counter("cap" if r["stop"] == "cap" else ("eos" if r["stop"] in (248044, 248046) else "newline")
                            for r in rr)
            pos = {s: dict(n=sum(r["position"] == s for r in rr),
                           wrong=sum(r["position"] == s and r["ftype"] == "wrong_record" for r in rr),
                           malformed=sum(r["position"] == s and r["ftype"] == "malformed" for r in rr))
                   for s in ("first", "middle", "last")}
            dist = Counter()
            for r in rr:
                if r["ftype"] == "wrong_record":
                    a = abs(r["rank_dist"])
                    dist[("+" if r["rank_dist"] > 0 else "-") + ("1" if a == 1 else "2-3" if a <= 3 else "4-10" if a <= 10 else ">10")] += 1
            layers = sorted({k for r in rr for k in r["state_drift"]}, key=int)
            summ[f"{an}@{t}"] = dict(
                n=len(rr), correct=ft["correct"], wrong_record=ft["wrong_record"], malformed=ft["malformed"],
                splice=sub["splice"], stops=dict(stops), mean_n_gen=float(np.mean([r["n_gen"] for r in rr])),
                mean_margin=float(np.mean([r["margin"] for r in rr])),
                mean_gold_first_lp=float(np.mean([r["gold_first_lp"] for r in rr])),
                top_rec_is_gold=sum(r["top_rec"] == r["target"] for r in rr), by_position=pos,
                wrong_rank_dist=dict(dist),
                mean_state_drift={k: round(float(np.mean([r["state_drift"].get(k, 0) for r in rr])), 4) for k in layers},
                mean_state_relerr={k: round(float(np.mean([r["state_relerr"].get(k, 0) for r in rr])), 4)
                                   for k in sorted({k for r in rr for k in r["state_relerr"]}, key=int)})
    json.dump(summ, open(os.path.join(res, "summary.json"), "w"), indent=1)
    with open(os.path.join(res, "summary.md"), "w") as f:
        f.write("| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | "
                "mean gold first lp | wrong by position f/m/l | wrong rank dist | mean drift (all rec layers) |\n|" + "---|" * 12 + "\n")
        for k, s in summ.items():
            md = np.mean(list(s["mean_state_drift"].values())) if s["mean_state_drift"] else 0
            f.write(f"| {k} | {s['n']} | {s['correct']} | {s['wrong_record']} | {s['malformed']} ({s['splice']}) | "
                    f"{s['stops'].get('cap', 0)}/{s['stops'].get('eos', 0)}/{s['stops'].get('newline', 0)} | "
                    f"{s['mean_n_gen']:.1f} | {s['mean_margin']:.2f} | {s['mean_gold_first_lp']:.2f} | "
                    f"{'/'.join(str(s['by_position'][p]['wrong']) for p in ('first', 'middle', 'last'))} | "
                    f"{s['wrong_rank_dist']} | {md:.3f} |\n")
        f.write("\n| cell | n | net | lower (250th) | upper (9,750th) | decision |\n|---|---|---|---|---|---|\n")
        for k, c in cells.items():
            f.write(f"| {k} | {c['n']} | {c['net']} | {c['lower_250th']} | {c['upper_9750th']} | {c['decision']} "
                    f"({c['g0164_action']}) |\n")
        if inc:
            f.write(f"\nIngestion increment s3_ing - s3_dec @32k: net {inc['net']} / {inc['n']}, "
                    f"[{inc['lower_250th']}, {inc['upper_9750th']}]\n")
    print(json.dumps(ver["primary"]), "\nrevived", ver["revived_regimes"], "closed", ver["closed_cells"])
    return ver


if __name__ == "__main__":
    ex = None
    if "--expect" in sys.argv:
        ex = int(sys.argv[sys.argv.index("--expect") + 1])
    main(sys.argv[1], sys.argv[2], ex)
