"""E-0068 finalize: raw rows -> results/{per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md,
memory.json}. No interpretation, no verdict rule (measurement prereg: no win / kill rows).

Inputs (--raw): gsm/<arm>_<mode>_<decoder>.jsonl (+ .info.json), lc/rows_<task>.jsonl, lc/info_<task>.json.
Per-unit metrics (group = arm, unit = item id; `by` = endpoint factors):
  gsm_nothink_greedy_correct, gsm_nothink_sample_correct, gsm_think_correct      (unit = GSM8K test idx)
  think_cap, think_loop, think_closed, think_tokens (generated tokens), think_end_pos (tokens to </think>, closed only)
  lc_correct (unit = item pid; by task = mk16k / lk16k / mk64k / lk64k, gen, L, depth decile), lc_margin
Paired gaps: every arm vs a0 and vs a5 on the shared units: diff of means, discordant counts labelled by event (correct / hit cap /
looped; arm-only vs reference-only), jointly-closed think_end_pos gap, paired bootstrap 95% CI (2000 resamples, seed 0), exact two-sided sign-test p on the
discordant pairs."""
import argparse
import glob
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict

ARMS = ["a0", "a1", "a2", "a3", "a4", "a5", "a6"]
GSM_RUNS = [("nothink", "greedy"), ("nothink", "sample"), ("think", "sample")]
EVENT = {"think_cap": "hit cap", "think_loop": "looped"}
LC_TASKS = ["mk16k", "lk16k", "mk64k", "lk64k"]


def paired(x, y, boot=2000, seed=0):
    """x, y: {unit: value}. Shared units only."""
    u = sorted(set(x) & set(y), key=str)
    n = len(u)
    if not n:
        return dict(n=0, diff=None)
    d = [x[k] - y[k] for k in u]
    diff = sum(d) / n
    rng = random.Random(seed)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    ao = sum(1 for k in u if x[k] > y[k])
    ro = sum(1 for k in u if x[k] < y[k])
    m = ao + ro
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(0, min(ao, ro) + 1)) / 2 ** m) if m else 1.0
    return dict(n=n, arm=sum(x[k] for k in u) / n, ref=sum(y[k] for k in u) / n, diff=diff,
                ci95=[bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]], arm_only=ao, ref_only=ro, sign_p=p)


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def fmt(v, k=3):
    return "-" if v is None else (f"{v:.{k}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--expect_gsm", type=int, default=300)
    ap.add_argument("--expect_lc", type=int, default=100)
    ap.add_argument("--memory", default=None, help="memory68 output json (optional)")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    pu, outs, problems = [], [], []
    vals = defaultdict(lambda: defaultdict(dict))      # metric -> arm -> unit -> value
    tab = []
    gsm = {}
    # ------------------------------------------------------------------ GSM8K
    for arm in ARMS:
        for mode, dec in GSM_RUNS:
            rows = load_jsonl(os.path.join(a.raw, "gsm", f"{arm}_{mode}_{dec}.jsonl"))
            ids = [r["idx"] for r in rows]
            if len(set(ids)) != len(ids):
                problems.append(f"duplicate idx in {arm}_{mode}_{dec}")
                rows = list({r["idx"]: r for r in rows}.values())
            if rows and len(rows) != a.expect_gsm:
                problems.append(f"{arm}_{mode}_{dec}: {len(rows)} rows (expected {a.expect_gsm})")
            if not rows:
                problems.append(f"{arm}_{mode}_{dec}: missing")
                continue
            gsm[(arm, mode, dec)] = rows
            ep = f"{mode}_{dec}"
            for r in rows:
                by = {"endpoint": f"gsm_{ep}", "arm": arm}
                u = str(r["idx"])
                ms = {f"gsm_{ep}_correct": int(r["correct"])}
                if mode == "think":
                    ms.update(think_cap=int(r["hit_cap"]), think_loop=int(r["loop"]), think_closed=int(r["think_closed"]),
                              think_tokens=r["n_tokens"])
                    if r["think_end_pos"] is not None:
                        ms["think_end_pos"] = r["think_end_pos"]
                for m, v in ms.items():
                    pu.append(dict(metric=m, group=arm, unit=u, value=v, by=by))
                    vals[m][arm][u] = v
                outs.append(dict(endpoint=f"gsm_{ep}", arm=arm, unit=u, gold=r["gold"], answer=r["answer"],
                                 correct=r["correct"], ftype=r["ftype"], n_tokens=r["n_tokens"],
                                 think_end_pos=r["think_end_pos"], hit_cap=r["hit_cap"], loop=r["loop"],
                                 repeat_ratio=r["repeat_ratio"], ent_mean=r["ent_mean"], top1_mean=r["top1_mean"],
                                 margin_median=r["margin_median"], low_margin_frac=r["low_margin_frac"],
                                 logp_tok_sum=r["logp_tok_sum"], ids_file=f"raw/gsm/{arm}_{mode}_{dec}.jsonl",
                                 traces_file=f"raw/gsm/{arm}_{mode}_{dec}.traces.npz"))
    # ------------------------------------------------------------------ long context
    lc = {}
    for t in LC_TASKS:
        rows = load_jsonl(os.path.join(a.raw, "lc", f"rows_{t}.jsonl"))
        if not rows:
            problems.append(f"lc {t}: missing")
            continue
        for arm in ARMS:
            ra = [r for r in rows if r["arm"] == arm]
            if len(ra) != a.expect_lc:
                problems.append(f"lc {t} {arm}: {len(ra)} rows (expected {a.expect_lc})")
            lc[(t, arm)] = ra
            for r in ra:
                by = {"endpoint": "lc", "task": t, "gen": r["gen"], "L": r["L"], "decile": r["decile"], "arm": arm}
                u = r["pid"]
                for m, v in (("lc_correct", r["correct"]), ("lc_margin", r["margin"])):
                    pu.append(dict(metric=m, group=arm, unit=u, value=v, by=by))
                    vals[f"{m}:{t}"][arm][u] = v
                outs.append(dict(endpoint="lc", task=t, arm=arm, unit=u, gold=r["gold"], answer=r["answer"],
                                 correct=r["correct"], ftype=r["ftype"], subtype=r["subtype"], n_gen=r["n_gen"],
                                 depth=r["depth"], margin=r["margin"], gold_first_lp=r["gold_first_lp"],
                                 top5_ids=r["top5_ids"], top5_lp=r["top5_lp"], state_relerr_snap=r["state_relerr_snap"]))
    with open(os.path.join(a.dest, "per_unit.jsonl"), "w") as f:
        for r in pu:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.dest, "outputs.jsonl"), "w") as f:
        for r in outs:
            f.write(json.dumps(r) + "\n")
    # ------------------------------------------------------------------ tables
    L = ["# E-0068 tables (generated by finalize68.py; facts only)\n"]
    metrics = {"problems": problems, "gsm": {}, "lc": {}, "paired": {}}
    L.append("## GSM8K per arm (300 fresh test items)\n")
    L.append("| arm | endpoint | n | acc | cap rate | loop rate | think closed | tokens mean | tokens median | "
             "tokens to </think> median (closed) | failure types |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for (arm, mode, dec), rows in gsm.items():
        n = len(rows)
        acc = sum(r["correct"] for r in rows) / n
        cap = sum(r["hit_cap"] for r in rows) / n
        loop = sum(bool(r["loop"]) for r in rows) / n
        clo = sum(bool(r["think_closed"]) for r in rows) / n if mode == "think" else None
        tk = [r["n_tokens"] for r in rows]
        te = [r["think_end_pos"] for r in rows if r["think_end_pos"] is not None]
        ft = Counter(r["ftype"] for r in rows)
        metrics["gsm"][f"{arm}_{mode}_{dec}"] = dict(n=n, acc=acc, cap_rate=cap, loop_rate=loop, think_closed=clo,
                                                     tokens_mean=statistics.mean(tk), tokens_median=statistics.median(tk),
                                                     think_end_median=statistics.median(te) if te else None,
                                                     ftypes=dict(ft))
        L.append(f"| {arm} | {mode} {dec} | {n} | {acc:.3f} | {cap:.3f} | {loop:.3f} | {fmt(clo)} | "
                 f"{statistics.mean(tk):.0f} | {statistics.median(tk):.0f} | "
                 f"{fmt(statistics.median(te) if te else None, 0) if te else '-'} | "
                 f"{', '.join(f'{k} {v}' for k, v in ft.most_common())} |")
    L.append("\n## Long-context retrieval per arm (100 items per task)\n")
    L.append("| task | arm | n | acc | wrong_record | malformed | cap | margin median | gold first log p median | "
             "acc by depth decile (0..9) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for (t, arm), rows in lc.items():
        if not rows:
            continue
        n = len(rows)
        dec_acc = []
        for d in range(10):
            rd = [r["correct"] for r in rows if r["decile"] == d]
            dec_acc.append(f"{sum(rd)}/{len(rd)}")
        m = dict(n=n, acc=sum(r["correct"] for r in rows) / n, wrong_record=sum(r["wrong_record"] for r in rows) / n,
                 malformed=sum(r["malformed"] for r in rows) / n, cap=sum(r["cap"] for r in rows) / n,
                 margin_median=statistics.median(r["margin"] for r in rows),
                 gold_lp_median=statistics.median(r["gold_first_lp"] for r in rows),
                 subtypes=dict(Counter(str(r["subtype"]) for r in rows if r["ftype"] != "correct")))
        metrics["lc"][f"{t}_{arm}"] = m
        L.append(f"| {t} | {arm} | {n} | {m['acc']:.3f} | {m['wrong_record']:.3f} | {m['malformed']:.3f} | "
                 f"{m['cap']:.3f} | {m['margin_median']:.2f} | {m['gold_lp_median']:.2f} | {' '.join(dec_acc)} |")
    L.append("\n## Paired gaps vs a0 and vs a5 (arm - ref; discordant counts are labelled by the metric's event: "
             "correct / hit cap / looped)\n")
    L.append("| metric | arm | ref | n | arm | ref | diff | 95% CI (paired bootstrap) | event | arm-only event | "
             "ref-only event | sign p |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    keys = [k for k in vals if k.endswith("_correct") or k.startswith("lc_correct:") or k in ("think_cap", "think_loop")]
    for k in keys:
        for ref in ("a0", "a5"):
            for arm in ARMS:
                if arm == ref or arm not in vals[k] or ref not in vals[k]:
                    continue
                pg = paired(vals[k][arm], vals[k][ref])
                metrics["paired"][f"{k}|{arm}|{ref}"] = pg
                if pg["n"]:
                    ev = EVENT.get(k, "correct" if "correct" in k else k)
                    pg["event"] = ev
                    L.append(f"| {k} | {arm} | {ref} | {pg['n']} | {pg['arm']:.3f} | {pg['ref']:.3f} | {pg['diff']:+.3f} | "
                             f"[{pg['ci95'][0]:+.3f}, {pg['ci95'][1]:+.3f}] | {ev} | {pg['arm_only']} | {pg['ref_only']} | "
                             f"{pg['sign_p']:.3g} |")
    # think_end_pos is defined only for items whose </think> closed: pair by item over the jointly closed items
    L.append("\n## Tokens to </think>, paired by item (arm - ref in tokens; only items closed in BOTH arms count)\n")
    L.append("| arm | ref | jointly closed | arm closed | ref closed | arm mean | ref mean | gap (tokens) | "
             "arm-only closed | ref-only closed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for ref in ("a0", "a5"):
        for arm in ARMS:
            if arm == ref or arm not in vals["think_end_pos"] and arm not in vals["think_closed"]:
                continue
            xa, xr = vals["think_end_pos"].get(arm, {}), vals["think_end_pos"].get(ref, {})
            joint = sorted(set(xa) & set(xr), key=str)
            n = len(joint)
            gap = sum(xa[k] - xr[k] for k in joint) / n if n else None
            ca, cr = vals["think_closed"].get(arm, {}), vals["think_closed"].get(ref, {})
            sh = set(ca) & set(cr)
            ao = sum(1 for k in sh if ca[k] and not cr[k])
            ro = sum(1 for k in sh if cr[k] and not ca[k])
            metrics["paired"][f"think_end_pos|{arm}|{ref}"] = dict(
                n_joint=n, arm_closed=len(xa), ref_closed=len(xr), gap_tokens=gap if n else "undefined",
                arm_mean=sum(xa[k] for k in joint) / n if n else None, ref_mean=sum(xr[k] for k in joint) / n if n else None,
                arm_only_closed=ao, ref_only_closed=ro)
            L.append(f"| {arm} | {ref} | {n} | {len(xa)} | {len(xr)} | "
                     f"{fmt(sum(xa[k] for k in joint) / n, 1) if n else 'undefined'} | "
                     f"{fmt(sum(xr[k] for k in joint) / n, 1) if n else 'undefined'} | "
                     f"{f'{gap:+.1f}' if n else 'undefined'} | {ao} | {ro} |")
    if a.memory and os.path.exists(a.memory):
        mem = json.load(open(a.memory))
        metrics["memory"] = mem["per_arm"]
        L.append("\n## Memory (GiB; weights once + per-sequence KV + state + conv; basis per component in memory.json)\n")
        L.append("| arm | weights GiB | state MiB/seq (bits/value) | KV KiB/token @128K | " +
                 " | ".join(f"{T // 1024}K x{B}" for T in (16384, 32768, 65536, 131072) for B in (1, 16)) + " |")
        L.append("|---|---|---|---|" + "---|" * 8)
        for arm in ARMS:
            pa = mem["per_arm"][arm]
            cells = [r for r in mem["rows"] if r["arm"] == arm]
            cells = sorted(cells, key=lambda r: (r["seqlen"], r["batch"]))
            L.append(f"| {arm} | {pa['weights_bytes'] / 2**30:.2f} | {pa['state_bytes'] / 2**20:.1f} "
                     f"({pa['state_bits_per_value']:.2f}) | {pa['kv_bytes_per_token'] / 1024:.2f} | " +
                     " | ".join(f"{r['total_GiB']:.2f}" for r in cells) + " |")
    L.append(f"\nproblems: {problems if problems else 'none'}\n")
    open(os.path.join(a.dest, "tables.md"), "w").write("\n".join(L) + "\n")
    # ------------------------------------------------------------------ examples: per arm a win and a loss vs a0
    E = ["# E-0068 examples (per arm: a win and a loss vs a0, think 16K and long context; quoted outputs)\n"]
    for arm in ARMS[1:]:
        E.append(f"## {arm}\n")
        ref = {r["idx"]: r for r in gsm.get(("a0", "think", "sample"), [])}
        rows = gsm.get((arm, "think", "sample"), [])
        for want, lab in ((1, "win (arm correct, a0 wrong)"), (0, "loss (arm wrong, a0 correct)")):
            ex = [r for r in rows if r["idx"] in ref and r["correct"] == want and ref[r["idx"]]["correct"] != want]
            if ex:
                r, q = ex[0], ref[ex[0]["idx"]]
                E.append(f"- think {lab}: idx {r['idx']} gold {r['gold']} | arm: answer {r['answer']!r}, {r['ftype']}, "
                         f"{r['n_tokens']} tok, </think> at {r['think_end_pos']}, loop {r['loop']}, margin median "
                         f"{r['margin_median']:.2f}, low-margin frac {r['low_margin_frac']:.3f}, ent {r['ent_mean']:.3f} | "
                         f"a0: answer {q['answer']!r}, {q['ftype']}, {q['n_tokens']} tok, margin median "
                         f"{q['margin_median']:.2f}, ent {q['ent_mean']:.3f}")
        for t in LC_TASKS:
            refl = {r["pid"]: r for r in lc.get((t, "a0"), [])}
            for want, lab in ((1, "win"), (0, "loss")):
                ex = [r for r in lc.get((t, arm), []) if r["pid"] in refl and r["correct"] == want
                      and refl[r["pid"]]["correct"] != want]
                if ex:
                    r, q = ex[0], refl[ex[0]["pid"]]
                    E.append(f"- {t} {lab}: {r['pid']} depth {r['depth']} gold {r['gold']!r} | arm {r['answer']!r} "
                             f"({r['ftype']}, margin {r['margin']:.2f}, gold lp {r['gold_first_lp']:.2f}) | a0 "
                             f"{q['answer']!r} ({q['ftype']}, margin {q['margin']:.2f})")
        E.append("")
    open(os.path.join(a.dest, "examples.md"), "w").write("\n".join(E) + "\n")
    json.dump(metrics, open(os.path.join(a.dest, "metrics.json"), "w"), indent=1, default=str)
    print("per_unit", len(pu), "outputs", len(outs), "problems", problems)
    return 0 if not problems else 3


if __name__ == "__main__":
    raise SystemExit(main())
