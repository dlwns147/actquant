"""E-0049 finalize: raw shard rows -> per_unit.jsonl (aggregate rows; prereg 'Units per arm: 1'), metrics.json, summary.md,
outputs.jsonl. Registered rows: gga_minus_uniform_nll_4bit (+ _lower95) = paired mean over MATH-500 traces of the per-token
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


TF, GEN, LK = rows("tf"), rows("gen"), rows("lookup")
ARMS = ["fp", "naive4", "uni4", "uni4p", "gga4_eq", "gga4", "uni6", "uni6p", "gga6_eq", "gga6"]
BITS = {"fp": "32", "naive4": "4", "uni4": "4", "uni4p": "4", "gga4_eq": "4", "gga4": "4", "uni6": "6", "uni6p": "6",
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
            if (x, y) == ("gga4", "uni4") and met == "nll" and win == "all":
                emit("gga_minus_uniform_nll_4bit", m, dict(model=M, state_bits="4", task="math500_trace", context_length="all"))
                emit("gga_minus_uniform_nll_4bit_lower95", m - 1.96 * se,
                     dict(model=M, state_bits="4", task="math500_trace", context_length="all"))
            if (x, y) == ("gga6", "uni6") and met == "nll" and win == "all":
                emit("gga_minus_uniform_nll_6bit", m, dict(model=M, state_bits="6", task="math500_trace", context_length="all"))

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

res = a.res
with open(os.path.join(res, "per_unit.jsonl"), "w") as f:
    for r in per_unit:
        f.write(json.dumps(r) + "\n")
json.dump(metrics, open(os.path.join(res, "metrics.json"), "w"), indent=1)
open(os.path.join(res, "summary.md"), "w").write("\n".join(lines) + "\n")
with open(os.path.join(res, "outputs.jsonl"), "w") as f:
    for r in TF + GEN + LK:
        f.write(json.dumps(r) + "\n")
ok = "gga_minus_uniform_nll_4bit" in metrics and (a.expect_items == 0 or len(tf) >= a.expect_items)
print("\n".join(lines))
print("per_unit rows", len(per_unit), "tf items", len(tf), "gen items", len(gen), "lookups", len(lk), "ok", ok)
raise SystemExit(0 if ok else 1)
