"""E-0058 aggregation: raw rows -> per_unit.jsonl, outputs.jsonl, registered_verdict.json, summary.json / summary.md.

Usage: python code/aggregate.py <raw dir with rows_L*.jsonl> <results dir> [--expect N]

Registered decision (prereg "Decision", "Equal spend"), per length L (prompts in manifest order):
  net(b0 - fp) = sum_p (wrong_b0[p] - wrong_fp[p]); count bootstrap: numpy default_rng(58001) (fresh per cell),
  10,000 draws of n prompt indices with replacement, endpoints = sorted draws s[249] (250th) and s[9749] (9,750th).
  AVAIL(L): net >= 20 and lower >= 11.   rescue by arm A on p: b0 wrong_record on p and A correct (gold) on p.
  DISC(L) = #prompts rescued by exactly one of prodW_aff and k8.
  TESTABLE(L) / SATURATED(L) from the locked results/exchange.json (pre-generation).
  QUALIFIES(L): TESTABLE and AVAIL and DISC >= 20.  CLOSES(L): TESTABLE and ((net <= 9 and upper <= 19) or DISC <= 9).
  A saturated (not testable) length neither qualifies nor closes. Verdict over testable lengths: WIN when any
  qualifies; KILL (of the locked comparison) when every testable length closes; HOLD otherwise; no testable length ->
  INFEASIBLE. AVAIL is reported at both lengths whatever their testability; parking for lack of events needs BOTH
  lengths to meet the availability closure (net <= 9 and upper <= 19).
  Newly wrong / newly malformed (b0 correct -> arm wrong_record / malformed) are reported per arm and length, never
  counted as rescues. Full prodW and attnQK rescues are descriptive.
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["fp", "b0", "prodW", "attnQK", "k8", "prodW_aff"]
RESCUERS = ["prodW_aff", "k8", "prodW", "attnQK"]
LTAG = {8192: "8k", 32768: "32k"}
N_DRAWS, SEED = 10000, 58001
EOS = (248044, 248046)


def boot_counts(d, seed=SEED, draws=N_DRAWS):
    """d: per-prompt paired differences (ints) in manifest order -> (net, lower, upper, sorted draws)."""
    d = np.asarray(d, dtype=np.int64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    s = np.sort(d[idx].sum(1))
    return int(d.sum()), int(s[249]), int(s[9749]), s


def length_decision(net, lo, hi, disc, testable):
    avail = net >= 20 and lo >= 11
    avail_close = net <= 9 and hi <= 19
    if not testable:
        return dict(AVAIL=avail, avail_closure=avail_close, qualifies=False, closes=False,
                    status="saturated (equal-spend contrast infeasible: neither qualifies nor closes)")
    q = avail and disc >= 20
    c = avail_close or disc <= 9
    return dict(AVAIL=avail, avail_closure=avail_close, qualifies=q, closes=c,
                status="qualifies" if q else ("closes" if c else "open"),
                close_reason=([x for x, f in (("availability (net<=9, upper<=19)", avail_close), ("DISC<=9", disc <= 9)) if f]
                              if c else []))


def verdict(per_len):
    T = [t for t, v in per_len.items() if v["testable"]]
    if not T:
        return "INFEASIBLE (no testable length)"
    if any(per_len[t]["decision"]["qualifies"] for t in T):
        return "WIN"
    if all(per_len[t]["decision"]["closes"] for t in T):
        return "KILL"
    return "HOLD"


def main(raw, res, expect=None):
    man = [json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))]
    order = {m["pid"]: i for i, m in enumerate(man)}
    exch = json.load(open(os.path.join(E, "results", "exchange.json")))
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
    complete = {f"{an}@{LTAG[L]}": len(by[(L, an)]) for L in LTAG for an in ARMS}
    if expect is not None:
        bad = {k: v for k, v in complete.items() if v != expect}
        assert not bad, f"incomplete cells (expected {expect}): {bad}"
    os.makedirs(res, exist_ok=True)
    srt = sorted(rows, key=lambda r: (order[r["pid"]], ARMS.index(r["arm"])))
    with open(os.path.join(res, "per_unit.jsonl"), "w") as f:
        for r in srt:
            t = LTAG[r["L"]]
            b = {"length": t, "position": r["position"]}
            for m, v in ((f"wrong_record_{t}", r["ftype"] == "wrong_record"), (f"malformed_{t}", r["ftype"] == "malformed"),
                         (f"correct_{t}", r["ftype"] == "correct")):
                f.write(json.dumps({"metric": m, "group": r["arm"], "unit": r["pid"], "value": int(v), "by": b}) + "\n")
    with open(os.path.join(res, "outputs.jsonl"), "w") as f:
        for r in srt:
            f.write(json.dumps(r) + "\n")

    per_len = {}
    for L, t in LTAG.items():
        fp, b0 = by[(L, "fp")], by[(L, "b0")]
        pids = sorted(set(fp) & set(b0), key=lambda p: order[p])
        if not pids:
            continue
        d = [int(b0[p]["ftype"] == "wrong_record") - int(fp[p]["ftype"] == "wrong_record") for p in pids]
        net, lo, hi, _ = boot_counts(d)
        b0_wrong = [p for p in pids if b0[p]["ftype"] == "wrong_record"]
        b0_corr = [p for p in pids if b0[p]["ftype"] == "correct"]
        resc, newerr, armnet = {}, {}, {}
        for an in RESCUERS:
            ar = by[(L, an)]
            resc[an] = [p for p in b0_wrong if p in ar and ar[p]["ftype"] == "correct"]
            newerr[an] = dict(newly_wrong=[p for p in b0_corr if p in ar and ar[p]["ftype"] == "wrong_record"],
                              newly_malformed=[p for p in b0_corr if p in ar and ar[p]["ftype"] == "malformed"],
                              b0_wrong_to_malformed=[p for p in b0_wrong if p in ar and ar[p]["ftype"] == "malformed"],
                              b0_wrong_to_other_wrong=[p for p in b0_wrong if p in ar and ar[p]["ftype"] == "wrong_record"
                                                       and ar[p]["parsed_rec"] != b0[p]["parsed_rec"]])
            pa = [p for p in pids if p in ar]
            if pa:
                dd = [int(ar[p]["ftype"] == "wrong_record") - int(fp[p]["ftype"] == "wrong_record") for p in pa]
                n2, l2, h2, _ = boot_counts(dd)
                armnet[an] = dict(n=len(pa), net_vs_fp=n2, lower_250th=l2, upper_9750th=h2, note="descriptive")
        A, K = set(resc["prodW_aff"]), set(resc["k8"])
        disc = len(A ^ K)
        ex = exch["per_length"][t]
        dec = length_decision(net, lo, hi, disc, ex["testable"])
        per_len[t] = dict(
            n=len(pids), wrong_b0=sum(b0[p]["ftype"] == "wrong_record" for p in pids),
            wrong_fp=sum(fp[p]["ftype"] == "wrong_record" for p in pids), net_b0_minus_fp=net, lower_250th=lo,
            upper_9750th=hi, rate_diff=net / len(pids), n_b0_wrong=len(b0_wrong),
            rescues={an: len(v) for an, v in resc.items()}, rescued_pids=resc,
            DISC=disc, prodW_aff_only=sorted(A - K, key=lambda p: order[p]), k8_only=sorted(K - A, key=lambda p: order[p]),
            both=sorted(A & K, key=lambda p: order[p]), new_errors={an: {k: len(v) for k, v in x.items()} for an, x in newerr.items()},
            new_error_pids=newerr, arm_net_vs_fp=armnet,
            testable=ex["testable"], saturated=ex["saturated"], k8_increment_bytes=ex["k8_increment_bytes"],
            prodW_aff_realized_increment_bytes=ex["prodW_aff_realized_increment_bytes"],
            prodW_rows_affordable=ex["prodW_rows_affordable"], decision=dec)
    ver = dict(verdict=verdict(per_len) if per_len else "NO DATA", per_length=per_len, n_per_cell=complete,
               parked_for_lack_of_events=(len(per_len) == 2 and all(v["decision"]["avail_closure"] for v in per_len.values())),
               rule="rescue = b0 wrong_record -> arm correct; DISC = rescued by exactly one of prodW_aff / k8; AVAIL: "
                    "net(b0-fp)>=20 & lower>=11; qualify: testable & AVAIL & DISC>=20; close: testable & ((net<=9 & "
                    "upper<=19) | DISC<=9); WIN any testable qualifies; KILL all testable close; else HOLD; no testable "
                    "-> INFEASIBLE; bootstrap default_rng(58001), 10,000 draws, sorted[249] / sorted[9749], manifest order")
    json.dump(ver, open(os.path.join(res, "registered_verdict.json"), "w"), indent=1)

    # breakdown: length x arm x failure type x position, which record a wrong answer names, signals
    summ = {}
    for L, t in LTAG.items():
        for an in ARMS:
            rr = [by[(L, an)][p] for p in sorted(by[(L, an)], key=lambda p: order[p])]
            if not rr:
                continue
            ft = Counter(r["ftype"] for r in rr)
            sub = Counter(r["subtype"] for r in rr if r["subtype"])
            stops = Counter("cap" if r["stop"] == "cap" else ("eos" if r["stop"] in EOS else "newline") for r in rr)
            pos = {s: dict(n=sum(r["position"] == s for r in rr),
                           **{k: sum(r["position"] == s and r["ftype"] == k for r in rr)
                              for k in ("correct", "wrong_record", "malformed")}) for s in ("first", "middle", "last")}
            dist = Counter()
            for r in rr:
                if r["ftype"] == "wrong_record":
                    a = abs(r["rank_dist"])
                    dist[("+" if r["rank_dist"] > 0 else "-") + ("1" if a == 1 else "2-3" if a <= 3 else "4-10" if a <= 10 else ">10")] += 1
            lay = sorted({k for r in rr for k in r["key_relerr_q"]}, key=int)
            summ[f"{an}@{t}"] = dict(
                n=len(rr), correct=ft["correct"], wrong_record=ft["wrong_record"], malformed=ft["malformed"],
                splice=sub["splice"], stops=dict(stops), mean_n_gen=float(np.mean([r["n_gen"] for r in rr])),
                mean_margin=float(np.mean([r["margin"] for r in rr])),
                mean_gold_first_lp=float(np.mean([r["gold_first_lp"] for r in rr])),
                top_rec_is_gold=sum(r["top_rec"] == r["target"] for r in rr), by_position=pos,
                wrong_rank_dist=dict(dist),
                mean_key_relerr_q={k: round(float(np.mean([r["key_relerr_q"][k] for r in rr])), 4) for k in lay},
                mean_key_relerr_stored={k: round(float(np.mean([r["key_relerr_stored"][k] for r in rr])), 4) for k in lay},
                mean_state_relerr_q=round(float(np.mean([np.mean(list(r["state_relerr_q"].values())) for r in rr])), 4),
                mean_sec=round(float(np.mean([r["sec"] for r in rr])), 2))
    json.dump(summ, open(os.path.join(res, "summary.json"), "w"), indent=1)
    with open(os.path.join(res, "summary.md"), "w") as f:
        f.write("| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | "
                "mean gold first lp | wrong by position f/m/l | wrong rank dist | mean key err q (att layers) | "
                "mean stored-K err | mean state err q |\n|" + "---|" * 14 + "\n")
        for k, s in summ.items():
            f.write(f"| {k} | {s['n']} | {s['correct']} | {s['wrong_record']} | {s['malformed']} ({s['splice']}) | "
                    f"{s['stops'].get('cap', 0)}/{s['stops'].get('eos', 0)}/{s['stops'].get('newline', 0)} | "
                    f"{s['mean_n_gen']:.1f} | {s['mean_margin']:.2f} | {s['mean_gold_first_lp']:.2f} | "
                    f"{'/'.join(str(s['by_position'][p]['wrong_record']) for p in ('first', 'middle', 'last'))} | "
                    f"{s['wrong_rank_dist']} | {np.mean(list(s['mean_key_relerr_q'].values())):.4f} | "
                    f"{np.mean(list(s['mean_key_relerr_stored'].values())):.4f} | {s['mean_state_relerr_q']:.4f} |\n")
        f.write("\n| length | n | net b0-fp | [250th, 9750th] | AVAIL | rescues aff/k8/prodW/attnQK | DISC (aff-only, k8-only) "
                "| testable | decision |\n|---|---|---|---|---|---|---|---|---|\n")
        for t, v in per_len.items():
            rs = v["rescues"]
            f.write(f"| {t} | {v['n']} | {v['net_b0_minus_fp']} | [{v['lower_250th']}, {v['upper_9750th']}] | "
                    f"{v['decision']['AVAIL']} | {rs['prodW_aff']}/{rs['k8']}/{rs['prodW']}/{rs['attnQK']} | {v['DISC']} "
                    f"({len(v['prodW_aff_only'])}, {len(v['k8_only'])}) | {v['testable']} | {v['decision']['status']} |\n")
        f.write(f"\nVerdict: {ver['verdict']}; parked for lack of events: {ver['parked_for_lack_of_events']}\n")
        f.write("\nNew errors (b0 correct -> arm wrong / malformed):\n")
        for t, v in per_len.items():
            f.write(f"- {t}: {json.dumps(v['new_errors'])}\n")
    print("verdict", ver["verdict"], json.dumps({t: dict(net=v["net_b0_minus_fp"], lo=v["lower_250th"], hi=v["upper_9750th"],
                                                         DISC=v["DISC"], status=v["decision"]["status"])
                                                 for t, v in per_len.items()}))
    return ver


if __name__ == "__main__":
    ex = None
    if "--expect" in sys.argv:
        ex = int(sys.argv[sys.argv.index("--expect") + 1])
    main(sys.argv[1], sys.argv[2], ex)
