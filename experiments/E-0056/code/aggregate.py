"""E-0056 aggregation (CPU): per_unit.jsonl, metrics.json, breakdown.json, outputs.jsonl, registered_verdict.json.
    python3 -u aggregate.py --gen DIR --arms DIR --heads DIR --out RESULTS_DIR [--allocs 0,1,...] [--sanity]
per_unit rows: {metric: recovery, group: <arm>, unit: "<alloc>/<item>", value: 0/1,
                by: {budget, allocation, divergence_type, layer}} for the 7 registered arms (every eligible event).
by.layer = layer of the head of S with the lowest r0 read-back source-minus-distractor margin (frozen, outcome-free).
registered_verdict.json applies the prereg Decision rule literally (stats56: exact two-sided McNemar on discordant pairs,
95% Tango score interval) and the Stage-attribution rule (denominator = all rescues of the arm)."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats56 as ST

ARMS = ("r0", "qkS", "kG", "kcG", "kR", "qkR", "full_qk")
ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--arms", required=True)
ap.add_argument("--heads", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--allocs", default=",".join(map(str, range(10))))
args = ap.parse_args()
A = [int(x) for x in args.allocs.split(",")]
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def load(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


gen = {a: load(Path(args.gen) / f"gen_{a}.jsonl") for a in A}
arms = [e for a in A for e in load(Path(args.arms) / f"arms_{a}.jsonl")]
heads = json.loads((Path(args.heads) / "heads.json").read_text())
S = [tuple(x) for x in heads["S"]]
uid = lambda e: f"{e['alloc']}/{e['item']}"

# ---------------- per_unit ----------------
with open(OUT / "per_unit.jsonl", "w") as f:
    for e in arms:
        by = dict(budget=e["budget"], allocation=e["name"], divergence_type=e["divergence_type"], layer=str(e["layer"]))
        for g in ARMS:
            f.write(json.dumps(dict(metric="recovery", group=g, unit=uid(e), value=int(e["arms"][g]["recovered"]), by=by)) + "\n")

rec = {g: [int(e["arms"][g]["recovered"]) for e in arms] for g in ARMS}
n = len(arms)
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
P = lambda a, b: ST.paired(rec[a], rec[b]) if n else None

# ---------------- decision rule (literal) ----------------
if n:
    t = {k: P(*k.split("-")) for k in ("qkS-kcG", "qkS-qkR", "qkS-kG", "kG-kcG", "kG-kR", "kcG-qkS", "kcG-kG")}
    win_q = dict(qkS_minus_kcG=t["qkS-kcG"]["diff"] > 0.15 and t["qkS-kcG"]["dir_a_gt_b"],
                 qkS_minus_qkR=t["qkS-qkR"]["diff"] > 0.15 and t["qkS-qkR"]["dir_a_gt_b"],
                 qkS_above_045=mean(rec["qkS"]) > 0.45,
                 dir_qkS_gt_kG=t["qkS-kG"]["dir_a_gt_b"])
    win_kv = dict(kG_minus_kcG=t["kG-kcG"]["diff"] > 0.15 and t["kG-kcG"]["dir_a_gt_b"],
                  kG_minus_kR=t["kG-kR"]["diff"] > 0.15 and t["kG-kR"]["dir_a_gt_b"],
                  kG_above_045=mean(rec["kG"]) > 0.45)
    kill_random = dict(ci_qkS_minus_qkR_upper_below_005=t["qkS-qkR"]["ci"][1] < 0.05,
                       ci_kG_minus_kR_upper_below_005=t["kG-kR"]["ci"][1] < 0.05)
    kill_cache = dict(dir_kcG_gt_qkS=t["kcG-qkS"]["dir_a_gt_b"], dir_kcG_gt_kG=t["kcG-kG"]["dir_a_gt_b"])
    WQ, WK, KR, KC = all(win_q.values()), all(win_kv.values()), all(kill_random.values()), all(kill_cache.values())
    if WQ or WK:
        verdict = "WIN"
    elif KR or KC:
        verdict = "KILL"
    else:
        verdict = "HOLD"
    levels = [x for x, ok in (("WIN-KVgroup", WK), ("WIN-query (adding W_q in G helps)", WQ),
                              ("KILL-random", KR), ("KILL-cache", KC)) if ok]
else:
    t, win_q, win_kv, kill_random, kill_cache, verdict, levels = {}, {}, {}, {}, {}, "HOLD (no events)", []

# ---------------- stage attribution ----------------
stage = {}
for A_ in ("qkS", "kG"):
    resc = [e for e in arms if e["arms"][A_]["recovered"]]
    cnt = Counter()
    for e in resc:
        r0, x = e["arms"]["r0"], e["arms"][A_]
        m0r, m0p, mar, map_ = r0["m_read_mean"], r0["m_pre_mean"], x["m_read_mean"], x["m_pre_mean"]
        if not (m0r < 0 < mar):
            cnt["non_crossing"] += 1
            continue
        Pc = map_ - m0p
        Cc = (mar - map_) - (m0r - m0p)
        ps, cs = m0r + Pc > 0, m0r + Cc > 0
        cnt["unique_P" if ps and not cs else "unique_C" if cs and not ps else "both" if ps else "neither"] += 1
    tot = len(resc)
    fp = cnt["unique_P"] / tot if tot else float("nan")
    fc = cnt["unique_C"] / tot if tot else float("nan")
    stage[A_] = dict(rescues=tot, counts=dict(cnt), frac_unique_P=fp, frac_unique_C=fc,
                     advances=("pre-compression margin score" if tot and fp >= 2 / 3 else
                               "readback margin score" if tot and fc >= 2 / 3 else "none"))
adv = {stage[a]["advances"] for a in stage if rec.get(a) and stage[a]["rescues"]}
stage["arms_point_to_different_stages"] = len(adv - {"none"}) > 1

# ---------------- rescue patterns ----------------
def pattern(a, b):
    c = Counter()
    for e in arms:
        x, y = e["arms"][a]["recovered"], e["arms"][b]["recovered"]
        c["both" if x and y else "first_only" if x else "second_only" if y else "neither"] += 1
    return dict(c)


patterns = {"qkS,kcG": pattern("qkS", "kcG"), "qkS,kG": pattern("qkS", "kG")}
ser = lambda d: {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()}
reg = dict(n_events=n, verdict=verdict, levels=levels, means={g: mean(rec[g]) for g in ARMS},
           tests={k: v for k, v in t.items()}, win_query=win_q, win_kvgroup=win_kv, kill_random=kill_random,
           kill_cache=kill_cache, stage_attribution=stage, rescue_patterns=patterns,
           r0_reproduces=mean([int(e["r0_reproduces"]) for e in arms]),
           note="WIN-query does not establish within-G query localization (prereg); heads matched on identity, not bytes")
(OUT / "registered_verdict.json").write_text(json.dumps(reg, indent=1))

# ---------------- metrics + breakdown ----------------
lv = defaultdict(lambda: defaultdict(list))
for e in arms:
    for fct in ("budget", "name", "divergence_type", "layer"):
        lv[fct][str(e[fct])].append(e)
brk = {fct: {k: dict(n=len(es), **{g: mean([int(e["arms"][g]["recovered"]) for e in es]) for g in ARMS},
                     qkS_minus_kcG=mean([int(e["arms"]["qkS"]["recovered"]) - int(e["arms"]["kcG"]["recovered"]) for e in es]),
                     kG_minus_kR=mean([int(e["arms"]["kG"]["recovered"]) - int(e["arms"]["kR"]["recovered"]) for e in es]))
             for k, es in sorted(v.items())} for fct, v in lv.items()}
# margins by layer of S (per head, mean over events) for r0 / kG / qkS / kcG
mlay = {}
for j, (l, h) in enumerate(S):
    for g in ("r0", "kG", "qkS", "kcG"):
        for kind in ("m_pre", "m_read"):
            xs = [e["arms"][g][kind][j] for e in arms]
            mlay.setdefault(f"L{l}H{h}", {})[f"{g}.{kind}"] = round(mean(xs), 4) if xs else None
gstat = {}
for a in A:
    labs = Counter(r["label"] for r in gen[a])
    gstat[a] = dict(n=len(gen[a]), labels=dict(labs), eligible=sum(bool(r["event"] and r["event"]["eligible"]) for r in gen[a]),
                    mean_tokens=mean([r["n_gen"] for r in gen[a]]))
brk["margins_by_head_of_S"] = mlay
brk["generation"] = gstat
brk["gold_lp_mean"] = {g: mean([e["arms"][g]["summary"]["gold_lp"] for e in arms]) for g in ARMS}
brk["status_counts"] = {g: dict(Counter(e["arms"][g]["status"] for e in arms)) for g in ARMS}
(OUT / "breakdown.json").write_text(json.dumps(brk, indent=1))
(OUT / "metrics.json").write_text(json.dumps(dict(n_events=n, recovery={g: mean(rec[g]) for g in ARMS},
                                                  verdict_registered=verdict, levels=levels), indent=1))

# ---------------- outputs.jsonl ----------------
with open(OUT / "outputs.jsonl", "w") as f:
    for a in A:
        for r in gen[a]:
            f.write(json.dumps(dict(kind="prompt", alloc=a, item=r["item"], item_id=r["item_id"], label=r["label"],
                                    text=r["text"], n_gen=r["n_gen"], answer=r["answer"])) + "\n")
    for e in arms:
        for g in ARMS:
            x = e["arms"][g]
            f.write(json.dumps(dict(kind="arm", unit=uid(e), arm=g, recovered=x["recovered"], status=x["status"],
                                    replay_text=x["replay_text"], gold_lp=x["summary"]["gold_lp"],
                                    gold_str=x["summary"]["gold_str"], top5_str=x["summary"]["top5_str"],
                                    top5_lp=x["summary"]["top5_lp"], top2_margin=x["summary"]["margin"],
                                    m_pre=x.get("m_pre"), m_read=x.get("m_read"))) + "\n")
print(json.dumps(dict(n_events=n, verdict=verdict, levels=levels, means=reg["means"])))
