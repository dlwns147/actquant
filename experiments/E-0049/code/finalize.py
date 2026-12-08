"""E-0049 finalize: raw shard rows -> per_unit.jsonl, metrics.json, summary.md, outputs.jsonl.
v2 (exec_3 fix round): the registered rows are written per item (see per_item_rows); the v1 aggregate file is kept as
results/per_unit.v1.jsonl. Other descriptive rows stay aggregate (one row per metric). Registered rows: gga_minus_uniform_nll_4bit (+ _lower95) = paired mean over MATH-500 traces of the per-token
NLL difference gga4 - uni4 (teacher-forced FP thinking trace, writeback from the end of the prompt)."""
import argparse
import collections
import glob
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--expect_items", type=int, default=0)
a = ap.parse_args()
M = "Qwen3.5-4B"


def rows(phase):
    out = []
    for f in sorted(glob.glob(os.path.join(a.res, phase, "shard*.jsonl"))):
        out += [json.loads(x) for x in open(f) if x.strip()]
    return out


TF, GEN, LK, TFB = rows("tf"), rows("gen"), rows("lookup"), rows("tf_bm")
ARMS = ["fp", "naive4", "uni4", "uni4p", "gga4_eq", "gga4", "uni6", "uni6p", "gga6_eq", "gga6"]
BITS = {"gga4_bm": "4", "gga4_bm_eq": "4", "gga6_bm": "6", "fp": "32", "naive4": "4", "uni4": "4", "uni4p": "4", "gga4_eq": "4", "gga4": "4", "uni6": "6", "uni6p": "6",
        "gga6_eq": "6", "gga6": "6"}
PAIRS = [("gga4", "uni4"), ("gga4_eq", "uni4"), ("gga4", "uni4p"), ("uni4", "naive4"), ("gga6", "uni6"),
         ("gga6_eq", "uni6"), ("gga6", "uni6p")]
per_unit, metrics, lines = [], {}, []


def mse(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return m, sd / math.sqrt(n) if n > 1 else float("nan"), n


def emit(metric, value, by, group="all"):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return
    metrics[metric] = value
    per_unit.append(dict(metric=metric, group=group, unit=metric, value=value, by=by))


def index(rs, key):
    d = collections.defaultdict(dict)
    for r in rs:
        d[r[key]][r["arm"]] = r
    return d


def per_item_rows(x, y, nb, tf, suffix="", arms_all=None):
    """v2 scoring contract (fix round exec_3): one row per MATH-500 trace item, so score.py sees n = #items.
    - trace_nll_<nb>bit: groups = every non-naive arm at nb bits, unit = item ('m<idx>@<nb>'), value = per-token NLL.
    - gga_minus_uniform_nll_<nb>bit (group all): value_i = d_i = NLL_gga(i) - NLL_uni(i); its mean is the paired mean
      difference and score.py's bootstrap over items is the paired interval.
    - gga_minus_uniform_nll_<nb>bit_lower95 (group all): value_i = d_i - 1.96 * SE(d), SE = sd(d)/sqrt(n) over all n
      items, so the mean over items equals the paired lower 95% bound mean(d) - 1.96 SE(d) (analytic normal bound;
      score.py's bootstrap ci95 of the win row is the nonparametric cross-check)."""
    items = sorted(k for k, v in tf.items() if x in v and y in v)
    ds = [tf[k][x]["nll"] - tf[k][y]["nll"] for k in items]
    m, se, n = mse(ds)
    ctx = lambda k: "trace_2048cap" if tf[k][x].get("n_tok", 0) >= 2048 else "trace_lt2048"  # noqa: E731
    by = lambda k: dict(model=M, state_bits=nb, task="math500_trace", context_length=ctx(k))  # noqa: E731
    arms = [a_ for a_ in (arms_all or ARMS) if BITS[a_] == nb]
    for k in items:
        u = f"m{k}@{nb}"
        for a_ in arms:
            if a_ in tf[k] and math.isfinite(tf[k][a_]["nll"]):
                per_unit.append(dict(metric=f"trace_nll_{nb}bit{suffix}", group=a_, unit=u, value=tf[k][a_]["nll"], by=by(k)))
    for k, d in zip(items, ds):
        u = f"m{k}@{nb}"
        per_unit.append(dict(metric=f"gga_minus_uniform_nll_{nb}bit{suffix}", group="all", unit=u, value=d, by=by(k)))
        per_unit.append(dict(metric=f"gga_minus_uniform_nll_{nb}bit{suffix}_lower95", group="all", unit=u, value=d - 1.96 * se,
                             by=by(k)))
    metrics[f"gga_minus_uniform_nll_{nb}bit{suffix}"] = m
    metrics[f"gga_minus_uniform_nll_{nb}bit{suffix}_lower95"] = m - 1.96 * se
    metrics[f"gga_minus_uniform_nll_{nb}bit{suffix}_se"] = se
    metrics[f"gga_minus_uniform_nll_{nb}bit{suffix}_n"] = n
    metrics[f"gga_minus_uniform_nll_{nb}bit{suffix}_pair"] = f"{x} - {y}"


# ---------------- bit accounting (payload + scale bits per state value; layout of common49.q_state)
DK = DV = 128  # Qwen3.5-4B GDN key / value head dim (config linear_key_head_dim / linear_value_head_dim)


def head_bits(b):
    """Bits of one [DK, DV] head state: codes + FP16 scales (R per key row; INT2: per key row and 32-value group;
    c per value column); FP16 pivot = 16 bits/value, no scales."""
    if b == 16:
        return 16 * DK * DV, 0
    r = DK * DV // 32 if b == 2 else DK
    return b * DK * DV, 16 * (r + DV)


alloc_path = os.path.join(a.res, "calib", "alloc.json")
if os.path.exists(alloc_path):
    AL = json.load(open(alloc_path))
    nh = len(AL["rec_layers"]) * AL["heads"]
    hists = dict(AL["hist"])
    hists.update({"uni4": {"4": nh}, "uni6": {"6": nh}})
    for nb in ("4", "6"):
        piv = len(AL["pivots"][nb])
        hists[f"uni{nb}p"] = {nb: nh - piv, "16": piv}
    lines.append(f"## Bit accounting per state value ({nh} GDN heads x {DK}x{DV}; FP16 scales counted)\n")
    lines.append("| arm | histogram | payload bits/value | scale bits/value | total bits/value | nominal (paper: pivot = INT8 slot) |")
    lines.append("|---|---|---|---|---|---|")
    for arm in ("uni4", "gga4_eq", "gga4", "uni4p", "uni6", "gga6_eq", "gga6", "uni6p"):
        h = hists[arm]
        pay = sum(int(c) * head_bits(int(b))[0] for b, c in h.items()) / (nh * DK * DV)
        sc = sum(int(c) * head_bits(int(b))[1] for b, c in h.items()) / (nh * DK * DV)
        nom = sum(int(c) * (8 if int(b) == 16 else int(b)) for b, c in h.items()) / nh
        lines.append(f"| {arm} | {h} | {pay:.4f} | {sc:.4f} | {pay + sc:.4f} | {nom:.4f} |")
        metrics[f"bits_payload__{arm}"], metrics[f"bits_scale__{arm}"], metrics[f"bits_nominal__{arm}"] = pay, sc, nom
    lines.append("")

# ---------------- teacher-forced traces
tf = index(TF, "idx")
lines.append(f"## Teacher-forced MATH-500 thinking traces ({len(tf)} items)\n")
lines.append("| arm | nll/tok | nll [0,256) | nll [256,1024) | nll [1024,) | KL to fp | top1 = fp | S0 relerr |")
lines.append("|---|---|---|---|---|---|---|---|")
for arm in ARMS:
    rs = [v[arm] for v in tf.values() if arm in v]
    if not rs:
        continue
    f = lambda k: mse([r[k] for r in rs if k in r])[0]  # noqa: E731
    lines.append(f"| {arm} | {f('nll'):.4f} | {f('nll_0'):.4f} | {f('nll_256'):.4f} | {f('nll_1024'):.4f} | "
                 f"{f('kl'):.4f} | {f('top1_fp'):.4f} | {f('relerr_S0'):.4f} |")
    emit(f"tf_nll__{arm}", f("nll"), dict(model=M, state_bits=BITS[arm], task="math500_trace", context_length="all"), arm)
    emit(f"tf_kl__{arm}", f("kl"), dict(model=M, state_bits=BITS[arm], task="math500_trace", context_length="all"), arm)
lines.append("\nPaired differences (mean, SE, lower95, n; negative = first arm better):\n")
lines.append("| pair | metric | window | mean | SE | lower95 | upper95 | n | first better on |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for x, y in PAIRS:
    for met in ("nll", "kl"):
        for win, key in (("all", met), ("[0,256)", f"{met}_0"), ("[256,1024)", f"{met}_256"), ("[1024,)", f"{met}_1024")):
            ds = [v[x][key] - v[y][key] for v in tf.values() if x in v and y in v and key in v[x] and key in v[y]]
            m, se, n = mse(ds)
            if n == 0:
                continue
            nb = sum(d < 0 for d in ds)
            lines.append(f"| {x}-{y} | {met} | {win} | {m:+.5f} | {se:.5f} | {m - 1.96 * se:+.5f} | {m + 1.96 * se:+.5f} | {n} | {nb}/{n} |")
            by = dict(model=M, state_bits=BITS[x], task="math500_trace", context_length=win)
            emit(f"tf_{met}_diff__{x}__{y}__{win}", m, by)
            if (x, y) in (("gga4", "uni4"), ("gga6", "uni6")) and met == "nll" and win == "all":
                # fix round exec_5 (audit_2): the nominal-budget pair is kept as a separate, labelled reading
                per_item_rows(x, y, BITS[x], tf, suffix="_nominal")

# ---------------- free-running generation
gen = index(GEN, "idx")
if gen:
    lines.append(f"\n## Free-running MATH-500 (thinking off, greedy; {len(gen)} items)\n")
    lines.append("| arm | acc | mean len | finished | repetition | length_cap | no_answer | wrong_answer |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        rs = [v[arm] for v in gen.values() if arm in v]
        if not rs:
            continue
        c = collections.Counter(r["ftype"] for r in rs)
        acc = sum(r["correct"] for r in rs) / len(rs)
        ml = sum(r["n_gen"] for r in rs) / len(rs)
        lines.append(f"| {arm} | {acc:.3f} | {ml:.0f} | {sum(r['finished'] for r in rs)/len(rs):.3f} | {c['repetition']} | "
                     f"{c['length_cap']} | {c['no_answer']} | {c['wrong_answer']} |")
        emit(f"gen_acc__{arm}", acc, dict(model=M, state_bits=BITS[arm], task="math500_gen", context_length="all"), arm)
        emit(f"gen_len__{arm}", ml, dict(model=M, state_bits=BITS[arm], task="math500_gen", context_length="all"), arm)
    lines.append("\n| pair | acc diff | SE | n | len diff | wins/losses (correct) |")
    lines.append("|---|---|---|---|---|---|")
    for x, y in PAIRS:
        ds = [int(v[x]["correct"]) - int(v[y]["correct"]) for v in gen.values() if x in v and y in v]
        ls = [v[x]["n_gen"] - v[y]["n_gen"] for v in gen.values() if x in v and y in v]
        m, se, n = mse(ds)
        if n == 0:
            continue
        lines.append(f"| {x}-{y} | {m:+.3f} | {se:.3f} | {n} | {mse(ls)[0]:+.1f} | {sum(d > 0 for d in ds)}/{sum(d < 0 for d in ds)} |")
        emit(f"gen_acc_diff__{x}__{y}", m, dict(model=M, state_bits=BITS[x], task="math500_gen", context_length="all"))

# ---------------- lookups
lk = index(LK, "pid")
if lk:
    Ls = sorted({r["L"] for r in LK})
    lines.append(f"\n## Synthetic lookups ({len(lk)} prompts; lengths {Ls})\n")
    lines.append("| arm | acc all | " + " | ".join(f"acc {L}" for L in Ls) + " | wrong_rec | malformed | splice | answer NLL | margin |")
    lines.append("|---" * (7 + len(Ls)) + "|")
    for arm in ARMS:
        rs = [v[arm] for v in lk.values() if arm in v]
        if not rs:
            continue
        c = collections.Counter(r["ftype"] for r in rs)
        acc = c["correct"] / len(rs)
        accL = []
        for L in Ls:
            rl = [r for r in rs if r["L"] == L]
            aL = sum(r["ftype"] == "correct" for r in rl) / max(1, len(rl))
            accL.append(aL)
            emit(f"lookup_acc__{arm}__L{L}", aL, dict(model=M, state_bits=BITS[arm], task="lookup", context_length=str(L)), arm)
        nll = mse([r["nll"] for r in rs])[0]
        mg = mse([r["margin"] for r in rs])[0]
        lines.append(f"| {arm} | {acc:.3f} | " + " | ".join(f"{x:.3f}" for x in accL) +
                     f" | {c['wrong_record']} | {c['malformed']} | {c['splice']} | {nll:.3f} | {mg:.2f} |")
        emit(f"lookup_acc__{arm}", acc, dict(model=M, state_bits=BITS[arm], task="lookup", context_length="all"), arm)
        emit(f"lookup_nll__{arm}", nll, dict(model=M, state_bits=BITS[arm], task="lookup", context_length="all"), arm)
    lines.append("\n| pair | NLL diff | SE | n | acc diff | " + " | ".join(f"NLL diff {L}" for L in Ls) + " |")
    lines.append("|---" * (5 + len(Ls)) + "|")
    for x, y in PAIRS:
        ds = [v[x]["nll"] - v[y]["nll"] for v in lk.values() if x in v and y in v]
        m, se, n = mse(ds)
        if n == 0:
            continue
        ad = mse([int(v[x]["ftype"] == "correct") - int(v[y]["ftype"] == "correct") for v in lk.values() if x in v and y in v])[0]
        byL = []
        for L in Ls:
            dl = [v[x]["nll"] - v[y]["nll"] for v in lk.values() if x in v and y in v and v[x]["L"] == L]
            byL.append(mse(dl)[0])
            emit(f"lookup_nll_diff__{x}__{y}__L{L}", mse(dl)[0], dict(model=M, state_bits=BITS[x], task="lookup", context_length=str(L)))
        lines.append(f"| {x}-{y} | {m:+.4f} | {se:.4f} | {n} | {ad:+.3f} | " + " | ".join(f"{b:+.4f}" for b in byL) + " |")
        emit(f"lookup_nll_diff__{x}__{y}", m, dict(model=M, state_bits=BITS[x], task="lookup", context_length="all"))
        emit(f"lookup_acc_diff__{x}__{y}", ad, dict(model=M, state_bits=BITS[x], task="lookup", context_length="all"))

# ---------------- fix round exec_5 (audit_2): byte-matched GGA arms (results/tf_bm, code/run_bm.py, alloc_bytes.json)
# Registered rows gga_minus_uniform_nll_4bit(_lower95) = gga4_bm - uni4, both from the same tf_bm batch (equal stored
# bits per state value: 4.2500); 6-bit counterpart gga6_bm - uni6 (6.2500).
ARMS_BM = ["fp", "uni4", "gga4", "gga4_bm", "gga4_bm_eq", "uni6", "gga6_bm"]
PAIRS_BM = [("gga4_bm", "uni4"), ("gga4_bm_eq", "uni4"), ("gga4_bm", "gga4_bm_eq"), ("gga4", "gga4_bm"),
            ("gga4", "uni4"), ("gga6_bm", "uni6")]
tfb = index(TFB, "idx")
ab_path = os.path.join(a.res, "calib", "alloc_bytes.json")
if os.path.exists(ab_path):
    AB = json.load(open(ab_path))
    lines.append("\n## Bit accounting incl. byte-matched arms (alloc_bytes.json; stored bits per state value)\n")
    lines.append("| arm | histogram | payload | scale | total |")
    lines.append("|---|---|---|---|---|")
    for arm, x in AB["accounting"].items():
        lines.append(f"| {arm} | {x['hist']} | {x['payload']:.4f} | {x['scale']:.4f} | {x['total']:.4f} |")
        metrics[f"bits_total__{arm}"] = x["total"]
if tfb:
    lines.append(f"\n## Byte-matched arms, teacher-forced on the saved traces ({len(tfb)} items; tf_bm batch)\n")
    lines.append("| arm | bits/value | nll/tok | nll [0,256) | nll [256,1024) | nll [1024,) | KL to fp | top1 = fp | margin top1-top2 | S0 relerr |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS_BM:
        rs = [v[arm] for v in tfb.values() if arm in v]
        if not rs:
            continue
        f = lambda k: mse([r[k] for r in rs if k in r])[0]  # noqa: E731
        lines.append(f"| {arm} | {rs[0]['bits_per_value']:.4f} | {f('nll'):.4f} | {f('nll_0'):.4f} | {f('nll_256'):.4f} | "
                     f"{f('nll_1024'):.4f} | {f('kl'):.4f} | {f('top1_fp'):.4f} | {f('margin_top12'):.3f} | {f('relerr_S0'):.4f} |")
        emit(f"tfbm_nll__{arm}", f("nll"), dict(model=M, state_bits=BITS[arm], task="math500_trace", context_length="all"), arm)
    lines.append("\nPaired differences, byte-matched batch (negative = first arm better):\n")
    lines.append("| pair | metric | window | mean | SE | lower95 | upper95 | n | first better on |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for x, y in PAIRS_BM:
        for met in ("nll", "kl"):
            for win, key in (("all", met), ("[0,256)", f"{met}_0"), ("[256,1024)", f"{met}_256"), ("[1024,)", f"{met}_1024")):
                ds = [v[x][key] - v[y][key] for v in tfb.values() if x in v and y in v and key in v[x] and key in v[y]]
                m, se, n = mse(ds)
                if n == 0:
                    continue
                nb = sum(d < 0 for d in ds)
                lines.append(f"| {x}-{y} | {met} | {win} | {m:+.5f} | {se:.5f} | {m - 1.96 * se:+.5f} | {m + 1.96 * se:+.5f} | {n} | {nb}/{n} |")
                emit(f"tfbm_{met}_diff__{x}__{y}__{win}", m, dict(model=M, state_bits=BITS[x], task="math500_trace", context_length=win))
    # reproduction check: same arm in the original tf batch vs the tf_bm batch (w.pt regenerated)
    lines.append("\nReproduction (original tf batch vs tf_bm batch, same items): max |Δ nll| per arm\n")
    for arm in ("fp", "uni4", "gga4", "uni6"):
        ds = [abs(tfb[k][arm]["nll"] - tf[k][arm]["nll"]) for k in tfb if k in tf and arm in tf[k] and arm in tfb[k]
              and tfb[k][arm]["n_tok"] == tf[k][arm]["n_tok"]]
        if ds:
            lines.append(f"- {arm}: max {max(ds):.2e}, mean {sum(ds) / len(ds):.2e}, n {len(ds)}")
            metrics[f"repro_max_abs_dnll__{arm}"] = max(ds)
    per_item_rows("gga4_bm", "uni4", "4", tfb, suffix="", arms_all=ARMS_BM)
    per_item_rows("gga6_bm", "uni6", "6", tfb, suffix="", arms_all=ARMS_BM)

res = a.res
with open(os.path.join(res, "per_unit.jsonl"), "w") as f:
    for r in per_unit:
        f.write(json.dumps(r) + "\n")
json.dump(metrics, open(os.path.join(res, "metrics.json"), "w"), indent=1)
open(os.path.join(res, "summary.md"), "w").write("\n".join(lines) + "\n")
with open(os.path.join(res, "outputs.jsonl"), "w") as f:
    for r in TF + TFB + GEN + LK:
        f.write(json.dumps(r) + "\n")
ok = "gga_minus_uniform_nll_4bit" in metrics and (a.expect_items == 0 or len(tfb) >= a.expect_items)
print("\n".join(lines))
print("per_unit rows", len(per_unit), "tf items", len(tf), "tf_bm items", len(tfb), "gen items", len(gen), "lookups", len(lk), "ok", ok)
raise SystemExit(0 if ok else 1)
