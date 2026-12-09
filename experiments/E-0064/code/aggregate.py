"""E-0064 aggregate (prereg code change ii): raw rows -> per_unit.jsonl, outputs.jsonl, metrics.json, table.md.
usage: python aggregate.py <results_dir> [--raw <dir with <model>_<arm>.jsonl>] [run ids ... -> finalize.done]

Registered rule (4B decides; 2B reported with the same numbers, never deciding):
  acc = correct by scorer.score_ids (stop within the cap, </think> before it, answer after </think> == gold).
  R = (acc_weyl8 - acc_rtn8) / (acc_ef8 - acc_rtn8); joint paired bootstrap over items (one resample of item indices
  used for every arm), 10,000 resamples, numpy default_rng(64001), percentiles 2.5 / 97.5.
  Precondition: acc_ef8 - acc_rtn8 >= 0.10 and its lower 95% > 0, else INCONCLUSIVE.
  WIN : R >= 0.8 and R lower 95% >= 0.5 and cap_rate(weyl8) <= cap_rate(ef8) + 0.05.
  KILL: R <= 0.3 and R upper 95% < 0.5.
  else HOLD.
  ADOPTION (separate): WIN and weyl8 - ef62 >= 0 with its lower 95% > -0.03, and weyl8 - pace48 >= -0.03 (paired
  point estimate; its interval is reported).
Resamples whose denominator acc_ef8 - acc_rtn8 is <= 0 leave R undefined; R's interval is taken over the defined
resamples, and if more than 2.5% are undefined the interval is (-inf, +inf) (neither WIN nor KILL can be met).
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


def decide(acc, cap):
    """acc, cap: {arm: np.array over the same items (0/1)}; arms rtn8, weyl8, ef8 required, ef62 / pace48 optional."""
    n = len(acc["rtn8"])
    idx = np.random.default_rng(BSEED).integers(0, n, (NBOOT, n))
    mb = {k: v[idx].mean(1) for k, v in acc.items()}
    m = {k: float(v.mean()) for k, v in acc.items()}
    num, den = m["weyl8"] - m["rtn8"], m["ef8"] - m["rtn8"]
    numb, denb = mb["weyl8"] - mb["rtn8"], mb["ef8"] - mb["rtn8"]
    R = num / den if den > 0 else float("nan")
    ok = denb > 0
    n_undef = int((~ok).sum())
    if n_undef > 0.025 * NBOOT or not ok.any():
        Rci = [-math.inf, math.inf]
    else:
        Rci = _ci(numb[ok] / denb[ok])
    out = {"n": n, "acc": m, "cap_rate": {k: float(v.mean()) for k, v in cap.items()},
           "gap_ef8_rtn8": {"diff": den, "ci95": _ci(denb)}, "gain_weyl8_rtn8": {"diff": num, "ci95": _ci(numb)},
           "R": R, "R_ci95": Rci, "R_undefined_resamples": n_undef}
    pre = den >= 0.10 and out["gap_ef8_rtn8"]["ci95"][0] > 0
    capok = out["cap_rate"]["weyl8"] <= out["cap_rate"]["ef8"] + 0.05
    if not pre:
        dec = "INCONCLUSIVE"
    elif R >= 0.8 and Rci[0] >= 0.5 and capok:
        dec = "WIN"
    elif R <= 0.3 and Rci[1] < 0.5:
        dec = "KILL"
    else:
        dec = "HOLD"
    out.update({"precondition_met": bool(pre), "cap_rule_met": bool(capok), "decision": dec})
    for rival in ("ef62", "pace48"):
        if rival in acc:
            d = mb["weyl8"] - mb[rival]
            out[f"weyl8_minus_{rival}"] = {"diff": m["weyl8"] - m[rival], "ci95": _ci(d)}
    if "ef62" in acc and "pace48" in acc:
        e, pc = out["weyl8_minus_ef62"], out["weyl8_minus_pace48"]
        adopt_ef62 = e["diff"] >= 0 and e["ci95"][0] > -0.03
        adopt_pace = pc["diff"] >= -0.03
        out["adoption"] = {"vs_ef62_met": bool(adopt_ef62), "vs_pace48_met": bool(adopt_pace),
                           "adopt_weyl8": bool(dec == "WIN" and adopt_ef62 and adopt_pace)}
        out["ef_dominated_at_matched_bytes"] = bool(e["diff"] > 0 and e["ci95"][0] > 0)
    return out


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
    if args[:1] == ["--raw"]:
        raw, args = args[1], args[2:]
    rows = load_raw(raw)
    problems, pu, outs, met = [], [], [], {"models": {}, "problems": problems}
    split = {r["split"] for v in rows.values() for r in v}
    if split == {"test"}:
        import items as I
        want = set(I.ids_for("test"))
        assert len(want) == 300
        for (mdl, arm), v in rows.items():
            got = [r["idx"] for r in v]
            if len(got) != len(set(got)) or set(got) != want:
                problems.append(f"{mdl}/{arm}: ids != the 300 verdict draw ids ({len(set(got))} unique)")
        for mdl in MODELS:
            for arm in DECISION_ARMS + ["fp"]:
                if (mdl, arm) not in rows:
                    problems.append(f"{mdl}/{arm}: missing")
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
            mm["rule"] = decide({a: v for a, v in acc.items() if a != "fp"}, {a: v for a, v in cap.items() if a != "fp"})
            if mdl == "4B":
                d = mm["rule"]["decision"]
                for i in ids:
                    for metric, v in (("verdict_win_flag", float(d == "WIN")), ("verdict_kill_flag", float(d == "KILL"))):
                        pu.append({"metric": metric, "group": "all", "unit": f"4B:{i}", "value": v, "by": {"model": "4B"}})
        met["models"][mdl] = mm
    if "4B" in met["models"] and "rule" in met["models"]["4B"]:
        met["decision_4B"] = met["models"]["4B"]["rule"]["decision"]
        met["adoption_4B"] = met["models"]["4B"]["rule"].get("adoption")
    os.makedirs(R, exist_ok=True)
    with open(os.path.join(R, "per_unit.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in pu)
    with open(os.path.join(R, "outputs.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in outs)
    json.dump(met, open(os.path.join(R, "metrics.json"), "w"), indent=1)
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
    if args and not problems:
        open(os.path.join(R, "finalize.done"), "w").write("\n".join(args) + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
