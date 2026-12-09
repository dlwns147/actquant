"""E-0064 aggregate (prereg code change ii): raw rows -> per_unit.jsonl, outputs.jsonl, metrics.json, table.md.
usage: python aggregate.py <results_dir> [--full] [--raw <dir with <model>_<arm>.jsonl>] [run ids ... -> finalize.done (--full only)]

Registered rule (4B decides; 2B reported with the same numbers, never deciding):
  acc = correct by scorer.score_ids (stop within the cap, </think> before it, answer after </think> == gold).
  R = (acc_weyl8 - acc_rtn8) / (acc_ef8 - acc_rtn8); joint paired bootstrap over items (one resample of item indices
  used for every arm), 10,000 resamples, numpy default_rng(64001), percentiles 2.5 / 97.5.
  Precondition: acc_ef8 - acc_rtn8 >= 0.10 and its lower 95% > 0, else INCONCLUSIVE.
  WIN : R >= 0.8 and R lower 95% >= 0.5 and cap_rate(weyl8) <= cap_rate(ef8) + 0.05.
  KILL: R <= 0.3 and R upper 95% < 0.5.
  else HOLD.
  Prerequisite (prereg code change iv): the table-free Weyl phase gives E-0063's table codes on 1 item
  (results/smoke/sanity.json H_hash_equals_table, both models); otherwise the decision is INCONCLUSIVE.
  Adoption is NOT decided by E-0064 (prereg rev 4); weyl8 - ef62 and weyl8 - pace48 (paired, 95%) are reported only.
  fp (FP32 state) is the reference check: its accuracy and interval are reported next to E-0054's 4B fp.
exec_2: point gates on integer counts; R's interval keeps every nonzero-denominator resample (negative ones included),
zero-denominator resamples count as -inf for the lower and +inf for the upper percentile (see decide / _ci_R).
--full (finalize.sh; exec_2 fix 5): before anything is written, every model {4B, 2B} x arm {rtn8, weyl8, ef8, ef62,
pace48, fp} must have exactly one split-"test" row per verdict draw id (300) and nothing else; otherwise exit 2 with
nothing written (no per_unit.jsonl, no flags, no finalize.done). Without --full, test-split rows are refused.
Per-unit flags verdict_win_flag / verdict_kill_flag (group "all") carry the 4B decision on every 4B unit row.
"""
import json, math, os, sys
import numpy as np
from hybridquant.eval import normalize_answer

ARMS = ["rtn8", "weyl8", "ef8", "ef62", "pace48", "fp"]
DECISION_ARMS = ["rtn8", "weyl8", "ef8", "ef62", "pace48"]
MODELS = ["4B", "2B"]
NBOOT, BSEED = 10_000, 64001


def _ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


BIG = 1e18   # stands in for +-inf inside np.percentile (|R| from integer counts is <= n = 300)


def _ci_R(dn, dd):
    """R interval from integer paired count differences per resample: dn = c_weyl8 - c_rtn8, dd = c_ef8 - c_rtn8.
    Every draw with dd != 0 keeps its ratio dn / dd (negative denominators included; exec_2 fix 3).
    Draws with dd == 0 (R undefined: the resampled EF gain is exactly zero) count against BOTH outcomes: they enter the
    lower percentile as -inf and the upper percentile as +inf, so they can only widen the interval (an endpoint that
    reaches such a draw is -inf / +inf). Their number is reported."""
    nz = dd != 0
    r = np.where(nz, dn / np.where(nz, dd, 1), 0.0)
    lo = float(np.percentile(np.where(nz, r, -BIG), 2.5))
    hi = float(np.percentile(np.where(nz, r, BIG), 97.5))
    fix = lambda x: -math.inf if x <= -1e6 else (math.inf if x >= 1e6 else x)
    return [fix(lo), fix(hi)], int((~nz).sum()), int((dd < 0).sum())


def decide(acc, cap, phase_identity_ok=True):
    """acc, cap: {arm: np.array over the same items (0/1)}; arms rtn8, weyl8, ef8 required, ef62 / pace48 optional.
    exec_2 fix 2: every point gate is decided on integer counts (no float subtraction):
      gap >= 0.10            <=> 10 * (c_ef8 - c_rtn8) >= n
      R >= 0.8 (den > 0)     <=> 5 * (c_weyl8 - c_rtn8) >= 4 * (c_ef8 - c_rtn8)
      R <= 0.3 (den > 0)     <=> 10 * (c_weyl8 - c_rtn8) <= 3 * (c_ef8 - c_rtn8)
      cap_w <= cap_e + 0.05  <=> 20 * (k_weyl8 - k_ef8) <= n
    Bootstrap: per resample the integer counts of each arm (one shared index draw), paired count differences; gap
    bounds from (c_ef8 - c_rtn8) / n; R from the integer differences (see _ci_R)."""
    n = len(acc["rtn8"])
    idx = np.random.default_rng(BSEED).integers(0, n, (NBOOT, n))
    c = {k: int(round(v.sum())) for k, v in acc.items()}
    k_ = {k: int(round(v.sum())) for k, v in cap.items()}
    cb = {k: np.rint(v).astype(np.int64)[idx].sum(1) for k, v in acc.items()}
    m = {k: c[k] / n for k in acc}
    dn, dd = c["weyl8"] - c["rtn8"], c["ef8"] - c["rtn8"]
    dnb, ddb = cb["weyl8"] - cb["rtn8"], cb["ef8"] - cb["rtn8"]
    R = dn / dd if dd != 0 else float("nan")
    Rci, n_zero, n_neg = _ci_R(dnb, ddb)
    gap_ci = [float(np.percentile(ddb, 2.5)) / n, float(np.percentile(ddb, 97.5)) / n]
    out = {"n": n, "counts": c, "cap_counts": k_, "acc": m, "cap_rate": {k: v / n for k, v in k_.items()},
           "gap_ef8_rtn8": {"diff": dd / n, "diff_count": dd, "ci95": gap_ci},
           "gain_weyl8_rtn8": {"diff": dn / n, "diff_count": dn,
                               "ci95": [float(np.percentile(dnb, 2.5)) / n, float(np.percentile(dnb, 97.5)) / n]},
           "R": R, "R_ci95": Rci, "R_zero_denominator_resamples": n_zero, "R_negative_denominator_resamples": n_neg,
           "R_zero_denominator_convention": "zero-denominator resamples count as -inf for the lower and +inf for the upper percentile"}
    pre = 10 * dd >= n and gap_ci[0] > 0
    capok = 20 * (k_["weyl8"] - k_["ef8"]) <= n
    win_pt = dd > 0 and 5 * dn >= 4 * dd
    kill_pt = dd > 0 and 10 * dn <= 3 * dd
    if not pre or not phase_identity_ok:
        dec = "INCONCLUSIVE"
    elif win_pt and Rci[0] >= 0.5 and capok:
        dec = "WIN"
    elif kill_pt and Rci[1] < 0.5:
        dec = "KILL"
    else:
        dec = "HOLD"
    out.update({"precondition_met": bool(pre), "cap_rule_met": bool(capok), "R_point_win": bool(win_pt),
                "R_point_kill": bool(kill_pt), "phase_identity_ok": bool(phase_identity_ok), "decision": dec})
    for rival in ("ef62", "pace48"):
        if rival in acc:
            d = cb["weyl8"] - cb[rival]
            out[f"weyl8_minus_{rival}"] = {"diff": (c["weyl8"] - c[rival]) / n, "diff_count": c["weyl8"] - c[rival],
                                           "ci95": [float(np.percentile(d, 2.5)) / n, float(np.percentile(d, 97.5)) / n]}
    if "ef62" in acc:
        e = out["weyl8_minus_ef62"]
        out["ef_dominated_at_matched_bytes"] = bool(e["diff_count"] > 0 and e["ci95"][0] > 0)
    return out


def validate(rows, full):
    """exec_2 fix 5. full: every expected model x arm present, every row split "test", exactly one row per draw id, ids
    == the 300 draw ids, no unexpected raw file. Not full: no test-split row may be aggregated (smoke / synthetic only)."""
    errs = []
    if not full:
        for (mdl, arm), v in rows.items():
            if any(r["split"] == "test" for r in v):
                errs.append(f"{mdl}/{arm}: test-split rows outside a --full finalization")
        return errs
    import items as I
    want = I.ids_for("test")
    if len(want) != 300 or len(set(want)) != 300:
        return [f"draw ids: {len(want)} ({len(set(want))} unique), expected 300"]
    want = set(want)
    for mdl in MODELS:
        for arm in DECISION_ARMS + ["fp"]:
            v = rows.get((mdl, arm))
            if v is None:
                errs.append(f"{mdl}/{arm}: missing")
                continue
            got = [r["idx"] for r in v]
            bad_split = sum(r["split"] != "test" for r in v)
            dup = len(got) - len(set(got))
            miss, extra = want - set(got), set(got) - want
            if bad_split or dup or miss or extra or len(got) != 300:
                errs.append(f"{mdl}/{arm}: rows {len(got)}, non-test {bad_split}, duplicates {dup}, missing {len(miss)}, extra {len(extra)}")
    return errs


def load_raw(raw):
    rows = {}
    for mdl in MODELS:
        for arm in ARMS:
            f = os.path.join(raw, f"{mdl}_{arm}.jsonl")
            if os.path.exists(f):
                rows[(mdl, arm)] = [json.loads(l) for l in open(f) if l.strip()]
    return rows


def main():
    R = sys.argv[1]
    args = sys.argv[2:]
    raw = R
    full = "--full" in args
    args = [x for x in args if x != "--full"]
    if args[:1] == ["--raw"]:
        raw, args = args[1], args[2:]
    rows = load_raw(raw)
    san = "/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/smoke/sanity.json"
    phase_ok = os.path.exists(san) and all(v["codes_identical"] and v["persistent_phase_tensors_hash_mode"] == 0
                                           for v in json.load(open(san))["H_hash_equals_table"].values())
    problems, pu, outs = [], [], []
    met = {"models": {}, "problems": problems}
    errs = validate(rows, full)
    if errs:                          # exec_2 fix 5: nothing is written when validation fails
        print("VALIDATION FAILED, nothing written:\n  " + "\n  ".join(errs))
        return 2
    for mdl in MODELS:
        have = [a for a in ARMS if (mdl, a) in rows]
        if not have:
            continue
        by = {a: {r["idx"]: r for r in rows[(mdl, a)]} for a in have}
        ids = sorted(set.intersection(*[set(v) for v in by.values()]))
        if any(set(by[a]) != set(ids) for a in have):
            problems.append(f"{mdl}: arms cover different ids")
        mm = {"arms": {}}
        for a in have:
            rs = [by[a][i] for i in ids]
            ft = {}
            for r in rs:
                k = r["ftype"] + ("+loop" if r["repeat_ratio"] > 0.5 else "")
                ft[k] = ft.get(k, 0) + 1
            ok = [r for r in rs if r["correct"]]
            bad = [r for r in rs if not r["correct"]]
            mm["arms"][a] = {"n": len(rs), "acc": float(np.mean([r["correct"] for r in rs])),
                             "cap_rate": float(np.mean([r["hit_cap"] for r in rs])),
                             "acc_any_answer_stored_style": float(np.mean([normalize_answer(r["answer_any"]) == r["gold"] for r in rs])),
                             "tok_median": float(np.median([r["n_tokens"] for r in rs])),
                             "tok_mean": float(np.mean([r["n_tokens"] for r in rs])),
                             "stop_token_counts": {str(t): sum(r["stop_token"] == t for r in rs) for t in {r["stop_token"] for r in rs}},
                             "ent_mean": float(np.mean([r["ent_mean"] for r in rs])),
                             "margin_median": float(np.median([r["margin_median"] for r in rs])),
                             "ent_mean_correct": float(np.mean([r["ent_mean"] for r in ok])) if ok else None,
                             "ent_mean_wrong": float(np.mean([r["ent_mean"] for r in bad])) if bad else None,
                             "margin_median_correct": float(np.median([r["margin_median"] for r in ok])) if ok else None,
                             "margin_median_wrong": float(np.median([r["margin_median"] for r in bad])) if bad else None,
                             "repeat_ratio_mean": float(np.mean([r["repeat_ratio"] for r in rs])), "ftypes": ft}
            info_f = os.path.join(raw, f"{mdl}_{a}.info.json")
            if os.path.exists(info_f):
                inf = json.load(open(info_f))
                mm["arms"][a]["measured"] = inf.get("measured")
                mm["arms"][a]["wall_s"], mm["arms"][a]["tok_per_s"] = inf.get("wall_s"), inf.get("tok_per_s")
                mm["arms"][a]["peak_mem_GiB"] = max(b["peak_mem_GiB"] for b in inf["batches"])
            for r in rs:
                u = f"{mdl}:{r['idx']}"
                for metric, v in (("acc", float(r["correct"])), ("cap_hit", float(r["hit_cap"])),
                                  ("n_tokens", float(r["n_tokens"]))):
                    pu.append({"metric": metric, "group": a, "unit": u, "value": v, "by": {"model": mdl}})
                o = {k: v for k, v in r.items() if k != "ids"}
                o["ids_file"] = os.path.join(raw, f"{mdl}_{a}.jsonl")
                o["traces_file"] = os.path.join(raw, f"{mdl}_{a}.traces.npz")
                outs.append(o)
        if all(a in by for a in ("rtn8", "weyl8", "ef8")):
            acc = {a: np.array([float(by[a][i]["correct"]) for i in ids]) for a in have}
            cap = {a: np.array([float(by[a][i]["hit_cap"]) for i in ids]) for a in have}
            mm["rule"] = decide({a: v for a, v in acc.items() if a != "fp"}, {a: v for a, v in cap.items() if a != "fp"},
                                phase_identity_ok=phase_ok)
            if "fp" in acc:
                mm["fp_reference"] = {"acc": float(acc["fp"].mean()), "ci95": _ci(acc["fp"][np.random.default_rng(BSEED).integers(0, len(ids), (NBOOT, len(ids)))].mean(1)),
                                      "E0054_4B_fp_capped_wrong": 0.410, "E0054_4B_fp_stored": 0.585,
                                      "note": "E-0054: 200 other test items, batch-seeded T 1.0, capped = wrong / stored scoring (E-0063 item 2)"}
            if mdl == "4B":
                d = mm["rule"]["decision"]
                for i in ids:
                    for metric, v in (("verdict_win_flag", float(d == "WIN")), ("verdict_kill_flag", float(d == "KILL"))):
                        pu.append({"metric": metric, "group": "all", "unit": f"4B:{i}", "value": v, "by": {"model": "4B"}})
        met["models"][mdl] = mm
    if "4B" in met["models"] and "rule" in met["models"]["4B"]:
        met["decision_4B"] = met["models"]["4B"]["rule"]["decision"]
    os.makedirs(R, exist_ok=True)
    with open(os.path.join(R, "per_unit.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in pu)
    with open(os.path.join(R, "outputs.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in outs)
    def clean(x):  # strict JSON: non-finite numbers -> strings ("nan", "inf", "-inf")
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return str(x) if isinstance(x, float) and not math.isfinite(x) else x
    json.dump(clean(met), open(os.path.join(R, "metrics.json"), "w"), indent=1, allow_nan=False)
    L = ["| model | arm | n | acc | cap hits | median tok | stop tokens | ent mean (ok / wrong) | margin med (ok / wrong) | bits/value | ftypes |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    f2 = lambda x: "-" if x is None else f"{x:.2f}"
    for mdl, mm in met["models"].items():
        for a, s in mm["arms"].items():
            me = s.get("measured") or {}
            L.append(f"| {mdl} | {a} | {s['n']} | {s['acc']:.3f} | {s['cap_rate']:.3f} | {s['tok_median']:.0f} | "
                     f"{s['stop_token_counts']} | {f2(s['ent_mean_correct'])} / {f2(s['ent_mean_wrong'])} | "
                     f"{f2(s['margin_median_correct'])} / {f2(s['margin_median_wrong'])} | "
                     f"{me.get('bits_per_value', float('nan')):.4f} | {s['ftypes']} |")
    open(os.path.join(R, "table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({m: mm.get("rule") for m, mm in met["models"].items()}, indent=1))
    print("problems:", problems)
    if full and args and not problems:
        open(os.path.join(R, "finalize.done"), "w").write("\n".join(args) + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
