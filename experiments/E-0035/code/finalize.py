#!/usr/bin/env python3
"""E-0035 finalize: raw cal / dense rows -> results/per_unit.jsonl, metrics.json, outputs.jsonl.

CPU only, no model. Implements the prereg's Metrics section:
- pick_gain_pp: per dense query, 100 * (EM[skipped pick] - EM[ordinary pick]); 128 rows.
- pick_gain_lcb_pp / pick_gain_ucb_pp: two-sided 95% interval from inversion of the paired multinomial
  likelihood-ratio test (profile likelihood over the 2x2 paired table, chi2_1 0.95 = 3.8415).
- rho_skipped / rho_ordinary: Spearman (midranks) of calibration EM rates vs dense EM rates over the 8 allocations.
  Undefined (constant ranking) -> scientific value None in metrics.json, engine value RHO_UNDEFINED (-2, outside
  [-1, 1]) in per_unit.jsonl so the `above` rank gates stay closed.
- rho_gain = rho_skipped - rho_ordinary (RHO_UNDEFINED if either is undefined).
- same_pick: 1 if the two locked hashes are equal else 0.
- Rank intervals: paired query resampling within each split (cal queries resampled jointly for both layouts; dense
  queries resampled on their own), 2000 reps, percentile. Split-half stability: dense EM on even vs odd query index.

Scoring (fix round after audit_1): the registered exact match is the whole stripped response == answer, stored by the
runner as `smoke_text_match`. Decision rows (group "transfer", dense_em groups "alloc<i>") use it; both calibration
picks are recomputed from it with the locked ascending-hash tie-break. The earlier parsed-value scoring (runner field
`exact_match`, value extracted from the response) is kept only as diagnostics under group "parsed_diag" /
"parsed_alloc<i>", which no predictions row reads. lock.json's picks came from the parsed scoring and are reported, not used.
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ED = Path(__file__).resolve().parents[1]
RAW = ED / "results" / "raw"
RES = ED / "results"
RHO_UNDEFINED = -2.0
CHI2 = 3.841458820694124
BOOT = 2000
GROUP = "transfer"
DIAG = "parsed_diag"


def load(prefix):
    rows, envs = [], []
    for f in sorted(RAW.glob(f"{prefix}_*.jsonl")):
        for ln in f.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            (rows if r["kind"] == "row" else envs).append(r)
    return rows, envs


def qidx(qid):
    return int(qid.split("/")[1])


def rho(a, b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    v = spearmanr(a, b).correlation
    return None if v is None or math.isnan(v) else float(v)


def xlogy(n, p):
    if n == 0:
        return 0.0
    return n * math.log(p) if p > 0 else -math.inf


def profile_ll(n10, n01, m, d):
    """max over q=p01 of the paired multinomial log-lik with p10 = q + d (p11 + p00 = 1 - 2q - d, split freely)."""
    lo, hi = max(0.0, -d), (1.0 - d) / 2.0
    if hi < lo:
        return -math.inf
    f = lambda q: xlogy(n10, q + d) + xlogy(n01, q) + xlogy(m, 1 - 2 * q - d)
    a, b = lo, hi
    for _ in range(200):  # concave in q: ternary search
        c1, c2 = a + (b - a) / 3, b - (b - a) / 3
        if f(c1) < f(c2):
            a = c1
        else:
            b = c2
    return max(f((a + b) / 2), f(lo), f(hi))


def lr_interval(n10, n01, n):
    m = n - n10 - n01
    dhat = (n10 - n01) / n
    llhat = profile_ll(n10, n01, m, dhat)
    stat = lambda d: 2 * (llhat - profile_ll(n10, n01, m, d))

    def root(a, b):  # stat(a) > CHI2 >= stat(b) or vice versa
        for _ in range(200):
            mid = (a + b) / 2
            if (stat(mid) > CHI2) == (stat(a) > CHI2):
                a = mid
            else:
                b = mid
        return (a + b) / 2

    lo = -1.0 if stat(-1.0 + 1e-12) <= CHI2 else root(-1.0 + 1e-12, dhat)
    hi = 1.0 if stat(1.0 - 1e-12) <= CHI2 else root(dhat, 1.0 - 1e-12)
    return 100 * lo, 100 * hi, stat(0.0)


def em_table(rows, field):
    t = defaultdict(dict)  # (layout, alloc_index) -> {qid: em}
    for r in rows:
        k = (r["layout"], r["alloc_index"])
        assert r["query_id"] not in t[k], ("duplicate", k, r["query_id"])
        t[k][r["query_id"]] = 1.0 if r[field] else 0.0
    return t


def rates(t, layout, qs):
    return [sum(t[(layout, i)][q] for q in qs) / len(qs) for i in range(8)]


def analyze(cal, dense, cq, dq, pool, field, problems, lock=None):
    ct, dt = em_table(cal, field), em_table(dense, field)
    cal_ord, cal_skip = rates(ct, "ordinary", cq), rates(ct, "skipped", cq)
    dense_rate = rates(dt, "dense", dq)
    # recompute the picks: highest calibration EM, ties by ascending hash (locked rule)
    pick = lambda rs: sorted(range(8), key=lambda i: (-rs[i], pool[i]))[0]
    io, isk = pick(cal_ord), pick(cal_skip)
    if lock is not None and (pool[io] != lock["ordinary_pick"] or pool[isk] != lock["skipped_pick"]):
        problems.append("recomputed parsed picks differ from lock.json")
    # per-query gain
    gains = {q: 100 * (dt[("dense", isk)][q] - dt[("dense", io)][q]) for q in dq}
    n10 = sum(1 for g in gains.values() if g > 0)
    n01 = sum(1 for g in gains.values() if g < 0)
    n11 = sum(1 for q in dq if dt[("dense", isk)][q] and dt[("dense", io)][q])
    lcb, ucb, lr0 = lr_interval(n10, n01, len(dq))
    gain = sum(gains.values()) / len(dq)

    r_skip, r_ord = rho(cal_skip, dense_rate), rho(cal_ord, dense_rate)
    r_gain = None if r_skip is None or r_ord is None else r_skip - r_ord

    # bootstrap rank intervals
    rng = random.Random(0)
    bs = {"rho_skipped": [], "rho_ordinary": [], "rho_gain": []}
    undefined = Counter()
    for _ in range(BOOT):
        cs = [rng.choice(cq) for _ in cq]
        ds = [rng.choice(dq) for _ in dq]
        dr = rates(dt, "dense", ds)
        a, b = rho(rates(ct, "skipped", cs), dr), rho(rates(ct, "ordinary", cs), dr)
        for name, v in (("rho_skipped", a), ("rho_ordinary", b), ("rho_gain", None if a is None or b is None else a - b)):
            if v is None:
                undefined[name] += 1
            else:
                bs[name].append(v)
    pct = lambda xs: None if len(xs) < 2 else [sorted(xs)[int(0.025 * (len(xs) - 1))], sorted(xs)[int(0.975 * (len(xs) - 1))]]
    block = lambda q: f"{(qidx(q) // 32) * 32:03d}-{(qidx(q) // 32) * 32 + 31:03d}"
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    even = [q for q in dq if qidx(q) % 2 == 0]
    odd = [q for q in dq if qidx(q) % 2 == 1]
    de, do = rates(dt, "dense", even), rates(dt, "dense", odd)

    res = {
        "field": field, "ordinary_pick": {"index": io, "hash": pool[io]}, "skipped_pick": {"index": isk, "hash": pool[isk]},
        "same_pick": io == isk,
        "pick_gain_pp": gain, "pick_gain_lr95_pp": [lcb, ucb], "lr_stat_at_zero": lr0,
        "paired_table": {"both_right": n11, "skip_right_ord_wrong": n10, "skip_wrong_ord_right": n01,
                         "both_wrong": len(dq) - n11 - n10 - n01},
        "rho_skipped": r_skip, "rho_ordinary": r_ord, "rho_gain": r_gain,
        "rho_boot95": {k: pct(v) for k, v in bs.items()}, "rho_boot_undefined_reps": dict(undefined), "boot_reps": BOOT,
        "cal_em_ordinary": cal_ord, "cal_em_skipped": cal_skip, "dense_em": dense_rate,
        "dense_em_even": de, "dense_em_odd": do, "split_half_rho_dense": rho(de, do),
        "rho_by_half": {"even": {"skipped": rho(cal_skip, de), "ordinary": rho(cal_ord, de)},
                        "odd": {"skipped": rho(cal_skip, do), "ordinary": rho(cal_ord, do)}},
        "dense_em_by_block": {b: rates(dt, "dense", [q for q in dq if block(q) == b]) for b in sorted({block(q) for q in dq})},
        "pick_gain_by_block": {b: mean([gains[q] for q in dq if block(q) == b]) for b in sorted({block(q) for q in dq})},
        "pick_gain_by_half": {"even": mean([gains[q] for q in even]), "odd": mean([gains[q] for q in odd])},
    }
    return res, dt, gains


def per_rows(res, dt, gains, dq, by, group, alloc_prefix):
    per = []
    for q in dq:
        per.append({"metric": "pick_gain_pp", "group": group, "unit": q, "value": gains[q], "by": by(q)})
    for i in range(8):
        for q in dq:
            per.append({"metric": "dense_em", "group": f"{alloc_prefix}{i}", "unit": q, "value": dt[("dense", i)][q],
                        "by": by(q)})
    eng = lambda v: RHO_UNDEFINED if v is None else v
    lcb, ucb = res["pick_gain_lr95_pp"]
    for metric, v in (("pick_gain_lcb_pp", lcb), ("pick_gain_ucb_pp", ucb), ("rho_skipped", eng(res["rho_skipped"])),
                      ("rho_ordinary", eng(res["rho_ordinary"])), ("rho_gain", eng(res["rho_gain"])),
                      ("same_pick", 1.0 if res["same_pick"] else 0.0)):
        per.append({"metric": metric, "group": group, "unit": "aggregate", "value": v})
    return per


def main():
    lock = json.loads((RAW / "lock.json").read_text())
    pool = lock["pool_hashes"]
    cal, cal_env = load("cal")
    dense, dense_env = load("dense")
    problems = []
    # completeness / audit
    cq = sorted({r["query_id"] for r in cal}, key=qidx)
    dq = sorted({r["query_id"] for r in dense}, key=qidx)
    if len(cq) != 64 or len(dq) != 128:
        problems.append(f"query counts cal {len(cq)} dense {len(dq)}")
    if len(cal) != 8 * 64 * 2 or len(dense) != 8 * 128:
        problems.append(f"row counts cal {len(cal)} dense {len(dense)}")
    for r in cal + dense:
        if pool[r["alloc_index"]] != r["alloc_hash"]:
            problems.append(f"alloc hash mismatch {r['query_id']} {r['alloc_index']}")
    if {r["layout"] for r in dense} != {"dense"} or {r["layout"] for r in cal} != {"ordinary", "skipped"}:
        problems.append("unexpected layouts")
    ph = defaultdict(set)
    for r in dense:
        ph[r["query_id"]].add(r["prompt_hash"])
    for r in cal:
        ph[r["query_id"]].add(r["prompt_hash"])
    if any(len(v) != 1 for v in ph.values()):
        problems.append("prompt hash differs across allocations/layouts for some query")
    geom = {(r["layout"], r["n_prompt"], r["rotary_last"], r["cache_slots"]) for r in cal + dense}
    envkeys = ("torch", "transformers", "gpu", "param_dtype", "model_class", "attn_class")
    envset = {tuple(e[k] for k in envkeys) for e in cal_env + dense_env}
    if len(envset) != 1:
        problems.append(f"environment differs across workers: {envset}")
    kivi = defaultdict(set)
    for e in cal_env + dense_env:
        kivi[e["alloc_hash"]].add(json.dumps(e["kivi"], sort_keys=True))
    if any(len(v) != 1 for v in kivi.values()):
        problems.append("KV config differs between cal and dense workers for some allocation")

    strict, sdt, sgains = analyze(cal, dense, cq, dq, pool, "smoke_text_match", problems)
    parsed, pdt, pgains = analyze(cal, dense, cq, dq, pool, "exact_match", problems, lock=lock)
    io, isk = strict["ordinary_pick"]["index"], strict["skipped_pick"]["index"]
    pio, pisk = parsed["ordinary_pick"]["index"], parsed["skipped_pick"]["index"]

    # labels / signals per allocation and layout
    lab = defaultdict(Counter)
    slab = defaultdict(Counter)
    sig = defaultdict(lambda: defaultdict(list))
    for r in cal + dense:
        k = f"{r['layout']}/{r['alloc_index']}"
        lab[k][r["label"]] += 1
        st = "strict_match" if r["smoke_text_match"] else (
            "noncompliant_contains_answer" if r["expected"] in r["raw_text"] else "strict_wrong/" + r["label"])
        slab[k][st] += 1
        for f in ("first_gold_logit", "boundary_gold_logit", "tf_gold_logprob"):
            sig[k + "/" + r["label"]][f].append(r[f])
        sig[k + "/" + r["label"]]["n_gen"].append(len(r["generated_ids"]))
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    sig_out = {k: {f: mean(v) for f, v in d.items()} | {"n": len(d["n_gen"])} for k, d in sorted(sig.items())}

    block = lambda q: f"{(qidx(q) // 32) * 32:03d}-{(qidx(q) // 32) * 32 + 31:03d}"
    by = lambda q: {"half": "even" if qidx(q) % 2 == 0 else "odd", "query_block": block(q)}

    per = per_rows(strict, sdt, sgains, dq, by, GROUP, "alloc") + per_rows(parsed, pdt, pgains, dq, by, DIAG, "parsed_alloc")
    (RES / "per_unit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per))

    # outputs.jsonl (every cal / dense row; arm marks the two locked picks on dense)
    with open(RES / "outputs.jsonl", "w") as fo:
        for r in sorted(cal + dense, key=lambda r: (r["phase"], r["layout"], r["alloc_index"], qidx(r["query_id"]))):
            arm = parm = None
            if r["phase"] == "dense":
                arm = [a for a, i in (("skipped_pick", isk), ("ordinary_pick", io)) if i == r["alloc_index"]] or None
                arm = ",".join(arm) if arm else None
                parm = [a for a, i in (("skipped_pick", pisk), ("ordinary_pick", pio)) if i == r["alloc_index"]] or None
                parm = ",".join(parm) if parm else None
            fo.write(json.dumps({
                "phase": r["phase"], "layout": r["layout"], "query_id": r["query_id"], "alloc_index": r["alloc_index"],
                "alloc_hash": r["alloc_hash"], "arm": arm, "parsed_diag_arm": parm, "raw_text": r["raw_text"], "n_generated": len(r["generated_ids"]),
                "generated_ids": r["generated_ids"], "parsed_answer": r["parsed_answer"], "expected": r["expected"],
                "text_match": r["smoke_text_match"], "parsed_match": r["exact_match"], "label": r["label"], "prefix_chars": r["prefix_chars"],
                "first_gold_logit": r["first_gold_logit"], "boundary_step": r["boundary_step"],
                "boundary_kind": r["boundary_kind"], "boundary_gold_logit": r["boundary_gold_logit"],
                "tf_gold_logprob": r["tf_gold_logprob"], "margin": None}) + "\n")

    metrics = {
        "note": "margin (gold vs top competitor logit) was not recorded by the runner; gold logits and teacher-forced gold log-prob are.",
        "scoring": "decision = smoke_text_match (whole stripped response == answer, registered); parsed_diag = runner exact_match on the parsed value (diagnostic only)",
        **strict,
        "parsed_diag": parsed,
        "lock_json_picks_parsed": {"ordinary": lock["ordinary_pick"], "skipped": lock["skipped_pick"]},
        "rho_undefined_engine_value": RHO_UNDEFINED,
        "labels": {k: dict(v) for k, v in sorted(lab.items())},
        "strict_labels": {k: dict(v) for k, v in sorted(slab.items())},
        "signals_by_layout_alloc_label": sig_out,
        "geometry": sorted(geom),
        "audit_problems": problems,
        "n_rows": {"cal": len(cal), "dense": len(dense)},
    }
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    keys = ("ordinary_pick", "skipped_pick", "pick_gain_pp", "pick_gain_lr95_pp", "paired_table", "rho_skipped",
            "rho_ordinary", "rho_gain", "same_pick")
    print(json.dumps({"strict": {k: metrics[k] for k in keys}, "parsed_diag": {k: parsed[k] for k in keys},
                      "audit_problems": problems}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
