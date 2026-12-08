"""E-0050 finalize (stdlib only): raw shard rows -> results/per_unit.jsonl, metrics.json, summary.md, outputs.jsonl.

per_unit rows:
  per item (unit = MATH-500 index): trace_nll_4bit / trace_nll_6bit (per-token NLL mean of the item), greedy_acc_4bit /
    greedy_acc_6bit (0/1), groups uniform / GGA / DIR / ACC; plus per-bin NLL metrics trace_nll_{b}bit_bin{lo}.
    by = {state_bits, position_bin, subject, level}.
  registered upper-bound rows, one row PER ITEM (fix round exec_2, so score.py can resample them):
    greedy_acc_4bit_upper95 (group DIR_vs_GGA, 300 items) and mech_m1_minus_m2_upper95 (group all, 100 items):
    value_i = d_i + 1.96 SE(d), d_i the item's paired difference (correct(DIR)-correct(GGA); NLL(M1)-NLL(M2)), SE the
    paired SE over all items. The row mean is exactly mean(d) + 1.96 SE = the registered paired 95% upper bound; the
    plain d_i go to info_*_paired_diff rows (same units). Other aggregates stay informational (unit = metric name)."""
import argparse
import collections
import glob
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--expect_items", type=int, default=0)
ap.add_argument("--expect_mech", type=int, default=0)
a = ap.parse_args()
M = "Qwen3.5-4B"
ARMS = ["fp", "uni4", "gga4", "dir4", "acc4", "uni6", "gga6", "dir6", "acc6"]
GROUP = {"uni": "uniform", "gga": "GGA", "dir": "DIR", "acc": "ACC"}
BINS = [("[0,256)", "nll_0"), ("[256,1024)", "nll_256"), ("[1024,2048)", "nll_1024")]


def rows(phase):
    out = []
    for f in sorted(glob.glob(os.path.join(a.res, phase, "shard*.jsonl"))):
        out += [json.loads(x) for x in open(f) if x.strip()]
    return out


def mse(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return m, (sd / math.sqrt(n) if n > 1 else float("nan")), n


TF, GEN, MECH, SAN = rows("tf"), rows("gen"), rows("mech"), rows("sanity")
per_unit, metrics, L = [], {}, []


def idx_by(rs):
    d = collections.defaultdict(dict)
    for r in rs:
        d[r["idx"]][r["arm"]] = r
    return d


def emit_unit(metric, group, unit, value, by):
    if value is None or not math.isfinite(value):
        return
    per_unit.append(dict(metric=metric, group=group, unit=str(unit), value=value, by=by))


def emit_agg(metric, value, by, group="all"):
    if value is None or not math.isfinite(value):
        return
    metrics[metric] = value
    per_unit.append(dict(metric=metric, group=group, unit=metric, value=value, by=by))


def emit_upper_items(metric, group, items, by_of):
    """items: [(unit, d_i, idx)]. Per-item rows whose mean is mean(d) + 1.96 SE(d) (registered upper bound)."""
    m, se, n = mse([d for _, d, _ in items])
    if n < 2 or not math.isfinite(se):
        return m, se, n
    for unit, d, idx in items:
        emit_unit(metric, group, unit, d + 1.96 * se, by_of(idx))
        emit_unit(f"info_{metric.removeprefix('info_')}_paired_diff", group, unit, d, by_of(idx))
    metrics[metric] = m + 1.96 * se
    return m, se, n


def fmt(x, p=5):
    return "nan" if x is None or not math.isfinite(x) else f"{x:+.{p}f}"


tf, gen = idx_by(TF), idx_by(GEN)
# ------------------------------------------------------------------ per-item rows (registered arm contrasts)
for idx, v in tf.items():
    for arm, r in v.items():
        if arm == "fp":
            continue
        b, g = arm[-1], GROUP[arm[:3]]
        by = dict(model=M, state_bits=b, position_bin="all", subject=r.get("subject"), level=str(r.get("level")))
        emit_unit(f"trace_nll_{b}bit", g, f"{b}bit:all:{idx}", r["nll"], by)
        for name, key in BINS:
            if key in r:
                emit_unit(f"trace_nll_{b}bit_bin{key.split('_')[1]}", g, f"{b}bit:{name}:{idx}", r[key],
                          dict(by, position_bin=name))
for idx, v in gen.items():
    for arm, r in v.items():
        if arm == "fp":
            continue
        b, g = arm[-1], GROUP[arm[:3]]
        by = dict(model=M, state_bits=b, position_bin="all", subject=r.get("subject"), level=str(r.get("level")))
        emit_unit(f"greedy_acc_{b}bit", g, f"{b}bit:gen:{idx}", float(r["correct"]), by)
        emit_unit(f"greedy_caphit_{b}bit", g, f"{b}bit:gencap:{idx}", float(r["cap_hit"]), by)

# ------------------------------------------------------------------ summary: teacher-forced traces
L.append(f"## Teacher-forced thinking traces, verdict panel ({len(tf)} items)\n")
L.append("| arm | nll/tok | nll [0,256) | nll [256,1024) | nll [1024,2048) | KL to fp | top1 = fp | margin | S0 relerr |")
L.append("|---|---|---|---|---|---|---|---|---|")
for arm in ARMS:
    rs = [v[arm] for v in tf.values() if arm in v]
    if not rs:
        continue
    f = lambda k: mse([r.get(k) for r in rs])[0]  # noqa: E731
    L.append(f"| {arm} | {f('nll'):.4f} | {f('nll_0'):.4f} | {f('nll_256'):.4f} | {f('nll_1024'):.4f} | {f('kl'):.4f} | "
             f"{f('top1_fp'):.4f} | {f('margin'):.3f} | {f('relerr_S0'):.4f} |")
    metrics[f"tf_nll__{arm}"] = f("nll")
PAIRS = [("dir", "gga"), ("dir", "acc"), ("acc", "gga"), ("dir", "uni"), ("gga", "uni"), ("acc", "uni")]
L.append("\nPaired per-item differences (mean, SE, 95% CI; negative = first arm better):\n")
L.append("| pair | bits | metric | window | mean | SE | lower95 | upper95 | n | first better on |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for b in ("4", "6"):
    for x, y in PAIRS:
        X, Y = x + b, y + b
        for met in ("nll", "kl"):
            for win, key in [("all", met)] + [(w, k.replace("nll", met)) for w, k in BINS]:
                ds = [v[X][key] - v[Y][key] for v in tf.values() if X in v and Y in v and key in v[X] and key in v[Y]]
                m, se, n = mse(ds)
                if n == 0:
                    continue
                L.append(f"| {X}-{Y} | {b} | {met} | {win} | {fmt(m)} | {se:.5f} | {fmt(m - 1.96 * se)} | {fmt(m + 1.96 * se)} | {n} | "
                         f"{sum(d < 0 for d in ds)}/{n} |")
                metrics[f"tf_{met}_diff__{X}__{Y}__{win}"] = m
                if met == "nll" and win == "all" and x == "dir" and y in ("gga", "acc"):
                    emit_agg(f"info_trace_nll_{b}bit_{X}_minus_{Y}_lower95", m - 1.96 * se,
                             dict(model=M, state_bits=b, position_bin="all", subject="all", level="all"))
                    emit_agg(f"info_trace_nll_{b}bit_{X}_minus_{Y}_upper95", m + 1.96 * se,
                             dict(model=M, state_bits=b, position_bin="all", subject="all", level="all"))


def by_factor(rs_by_idx, X, Y, key, fac):
    out = collections.defaultdict(list)
    for v in rs_by_idx.values():
        if X in v and Y in v and key in v[X] and key in v[Y]:
            out[str(v[X].get(fac))].append(float(v[X][key]) - float(v[Y][key]))
    return out


for fac in ("level", "subject"):
    L.append(f"\nTrace NLL dir - gga by {fac} (all positions): mean [95% CI] n\n")
    L.append(f"| {fac} | dir4-gga4 | dir6-gga6 | dir4-acc4 |")
    L.append("|---|---|---|---|")
    d4, d6, da = by_factor(tf, "dir4", "gga4", "nll", fac), by_factor(tf, "dir6", "gga6", "nll", fac), by_factor(tf, "dir4", "acc4", "nll", fac)
    for lev in sorted(d4):
        cells = []
        for d in (d4, d6, da):
            m, se, n = mse(d.get(lev, []))
            cells.append(f"{fmt(m)} [{fmt(m - 1.96 * se)}, {fmt(m + 1.96 * se)}] {n}")
        L.append(f"| {lev} | " + " | ".join(cells) + " |")

# ------------------------------------------------------------------ greedy generation
if gen:
    L.append(f"\n## Free-running greedy, thinking on ({len(gen)} items)\n")
    L.append("| arm | acc | cap hits | think closed | mean len | repetition | length_cap | no_answer | wrong_answer |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        rs = [v[arm] for v in gen.values() if arm in v]
        if not rs:
            continue
        c = collections.Counter(r["ftype"] for r in rs)
        acc = sum(r["correct"] for r in rs) / len(rs)
        L.append(f"| {arm} | {acc:.3f} | {sum(r['cap_hit'] for r in rs)} | {sum(r['think_closed'] for r in rs)} | "
                 f"{sum(r['n_gen'] for r in rs) / len(rs):.0f} | {c['repetition']} | {c['length_cap']} | {c['no_answer']} | "
                 f"{c['wrong_answer']} |")
        metrics[f"gen_acc__{arm}"] = acc
    L.append("\n| pair | acc diff | SE | lower95 | upper95 | n | wins/losses | cap-hit diff |")
    L.append("|---|---|---|---|---|---|---|---|")
    for b in ("4", "6"):
        for x, y in PAIRS:
            X, Y = x + b, y + b
            ds = [int(v[X]["correct"]) - int(v[Y]["correct"]) for v in gen.values() if X in v and Y in v]
            cd = [int(v[X]["cap_hit"]) - int(v[Y]["cap_hit"]) for v in gen.values() if X in v and Y in v]
            m, se, n = mse(ds)
            if n == 0:
                continue
            se0 = se if math.isfinite(se) else 0.0
            L.append(f"| {X}-{Y} | {m:+.3f} | {se:.3f} | {m - 1.96 * se0:+.3f} | {m + 1.96 * se0:+.3f} | {n} | "
                     f"{sum(d > 0 for d in ds)}/{sum(d < 0 for d in ds)} | {sum(cd):+d} |")
            metrics[f"gen_acc_diff__{X}__{Y}"] = m
            if (x, y) == ("dir", "gga"):
                gby = lambda i, b=b, X=X: dict(model=M, state_bits=b, position_bin="all",  # noqa: E731
                                               subject=gen[i][X].get("subject"), level=str(gen[i][X].get("level")))
                emit_upper_items(f"greedy_acc_{b}bit_upper95" if b == "4" else "info_greedy_acc_6bit_upper95",
                                 "DIR_vs_GGA", [(f"{b}bit:gen:{i}", int(v[X]["correct"]) - int(v[Y]["correct"]), i)
                                                for i, v in sorted(gen.items()) if X in v and Y in v], gby)
                emit_agg(f"info_greedy_acc_{b}bit_dir_minus_gga_lower95", m - 1.96 * se0,
                         dict(model=M, state_bits=b, position_bin="all", subject="all", level="all"), group="DIR_vs_GGA")
    for fac in ("level", "subject"):
        L.append(f"\nGreedy accuracy by {fac}\n")
        L.append(f"| {fac} | n | " + " | ".join(ARMS) + " |")
        L.append("|---" * (len(ARMS) + 2) + "|")
        levs = sorted({str(v[ARMS[1]].get(fac)) for v in gen.values() if ARMS[1] in v})
        for lev in levs:
            vs = [v for v in gen.values() if ARMS[1] in v and str(v[ARMS[1]].get(fac)) == lev]
            L.append(f"| {lev} | {len(vs)} | " + " | ".join(
                f"{sum(v[arm]['correct'] for v in vs if arm in v) / max(1, sum(arm in v for v in vs)):.2f}" for arm in ARMS) + " |")
    for b in ("4", "6"):
        X, Y = "dir" + b, "gga" + b
        tr = collections.Counter((v[Y]["ftype"], v[X]["ftype"]) for v in gen.values() if X in v and Y in v and v[X]["ftype"] != v[Y]["ftype"])
        L.append(f"\n{Y} -> {X} ftype transitions: " + ", ".join(f"{p}->{q}: {n}" for (p, q), n in sorted(tr.items())))

# ------------------------------------------------------------------ mechanism
mech = idx_by(MECH)
if mech:
    m, se, n = emit_upper_items(
        "mech_m1_minus_m2_upper95", "all",
        [(f"4bit:mech:{i}", v["m1"]["nll"] - v["m2"]["nll"], i) for i, v in sorted(mech.items()) if "m1" in v and "m2" in v],
        lambda i: dict(model=M, state_bits="4", position_bin="all", subject=tf.get(i, {}).get("dir4", {}).get("subject"),
                       level=str(tf.get(i, {}).get("dir4", {}).get("level"))))
    emit_agg("info_mech_m1_minus_m2_mean", m, dict(model=M, state_bits="4", position_bin="all", subject="all", level="all"))
    emit_agg("info_mech_m1_minus_m2_lower95", m - 1.96 * se, dict(model=M, state_bits="4", position_bin="all",
                                                                   subject="all", level="all"))
    L.append(f"\n## Mechanism intervention ({n} items, rows base / M1 / M2 = uni4 with edits on the 64 heads)\n")
    L.append("| contrast | window | mean | SE | lower95 | upper95 | n | first lower on |")
    L.append("|---|---|---|---|---|---|---|---|")
    for x, y in (("m1", "m2"), ("m1", "base"), ("m2", "base")):
        for win, key in [("all", "nll")] + BINS:
            dd = [v[x][key] - v[y][key] for v in mech.values() if x in v and y in v and key in v[x] and key in v[y]]
            mm, ss, nn = mse(dd)
            if nn:
                L.append(f"| {x}-{y} | {win} | {fmt(mm)} | {ss:.5f} | {fmt(mm - 1.96 * ss)} | {fmt(mm + 1.96 * ss)} | {nn} | "
                         f"{sum(d < 0 for d in dd)}/{nn} |")
                metrics[f"mech_{x}_minus_{y}__{win}"] = mm
    tot = collections.Counter()
    for v in mech.values():
        for k2, x in v["base"]["stats"].items():
            tot[k2] += x
    st = {k2: tot[k2] for k2 in tot}
    npair, nF = max(1, st["n_pairs"]), max(1, st["n_F"])
    a1, a2 = max(1, st["m1_applied"]), max(1, st["m2_applied"])
    ver = dict(pairs=st["n_pairs"], feasible_F=st["n_F"], F_share=st["n_F"] / npair,
               m1_applied_share_of_F=st["m1_applied"] / nF, m2_applied_share_of_F=st["m2_applied"] / nF,
               m1_norm_dev_max=max(v["base"]["stats"]["m1_norm_dev_max"] for v in mech.values()),
               m2_norm_reduced_share=st["m2_norm_reduced"] / a2, m2_counts_exact_share=st["m2_counts_exact"] / a2,
               budget_within_2pct_share=st["budget_ok"] / a2,
               budget_dev_max=max(v["base"]["stats"]["budget_dev_max"] for v in mech.values()),
               base_bad_frac=st["base_bad_frac"] / npair, base_lost_frac=st["base_lost_frac"] / npair,
               base_rev_frac=st["base_rev_frac"] / npair, m1_bad_after_frac=st["m1_bad_after_frac"] / a1,
               m1_change_rel_to_error=st["m1_change_rel"] / a1, m2_alpha_mean=st["m2_alpha_mean"] / a2,
               m2_edited_element_share=st["m2_edit_frac"] / a2)
    metrics["mech_verification"] = ver
    L.append("\nVerification on the realized writebacks (all items pooled): " + json.dumps(
        {k2: (round(x, 5) if isinstance(x, float) else x) for k2, x in ver.items()}))

# ------------------------------------------------------------------ sanity
san = idx_by(SAN)
if san:
    ds = [v["gga4"]["nll"] - v["uni4"]["nll"] for v in san.values() if "gga4" in v and "uni4" in v]
    m, se, n = mse(ds)
    metrics["sanity_gga4_minus_uni4"] = m
    L.append(f"\n## Sanity (E-0049's items): gga4 - uni4 trace NLL = {fmt(m)} (SE {se:.5f}, n {n}); E-0049: -0.01166")

res = a.res
with open(os.path.join(res, "per_unit.jsonl"), "w") as f:
    for r in per_unit:
        f.write(json.dumps(r) + "\n")
json.dump(metrics, open(os.path.join(res, "metrics.json"), "w"), indent=1)
open(os.path.join(res, "summary.md"), "w").write("\n".join(L) + "\n")
with open(os.path.join(res, "outputs.jsonl"), "w") as f:
    for r in TF + GEN + MECH:
        f.write(json.dumps(r) + "\n")
ok = ("mech_m1_minus_m2_upper95" in metrics and "greedy_acc_4bit_upper95" in metrics
      and (a.expect_items == 0 or (len(tf) >= a.expect_items and len(gen) >= a.expect_items))
      and (a.expect_mech == 0 or len(mech) >= a.expect_mech))
print("\n".join(L))
print("per_unit rows", len(per_unit), "tf items", len(tf), "gen items", len(gen), "mech items", len(mech), "ok", ok)
raise SystemExit(0 if ok else 1)
