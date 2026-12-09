"""E-0076 finalize: raw rows -> per_unit.jsonl, outputs.jsonl, metrics.json, tables.md, examples.md (facts only).
Refuses (exit 1, nothing written) unless every required cell is present and pairable. Arms: w4 = E-0068 a4 and bf16 = E-0068 a0 (reused rows), plus every E-0076 arm present. Paired vs w4, w3-awqgptq, bf16."""
import argparse, json, os, statistics, sys
from collections import Counter, defaultdict
X = "/SSD/actquant_rloop/work/rloop/experiments"
sys.path.insert(0, f"{X}/E-0068/code")
from finalize68 import paired
import memory68 as M
import cells76 as C
ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--dest", required=True)
ap.add_argument("--refraw", default=C.REFRAW)
ap.add_argument("--sanity", required=True, help="sanity76.py output covering every evaluated weight set")
ap.add_argument("--think", default="", help="arms that must have (and alone may have) thinking rows")
ap.add_argument("--smoke_think_cap", type=int, default=0, help="smoke: 2 train items, all primary arms, this common thinking cap")
a = ap.parse_args()
# Required cells: all or nothing. Any missing / mislabelled / unpairable cell ends here, before any result file is written.
EP, REFS, SMOKE = C.EP, ["w4", "w3-awqgptq", "bf16"], a.smoke_think_cap > 0
split = "train" if SMOKE else "test"
capof = lambda mode: a.smoke_think_cap if SMOKE and mode == "think" else C.CAP[mode]
think = [x for x in a.think.split(",") if x]
data, prob = {}, []
if SMOKE:
    ARMS = list(C.PRIMARY)
else:
    acc, b = C.first_stage(a.raw)
    prob += b
    ARMS = [x for x in C.PRIMARY + ["w2-awqclip-g32", "w2-ar-g32"] if x in acc]
    gate = {x for x in ARMS if acc[x] >= C.GATE}
    if set(think) != gate:
        prob.append(f"--think {sorted(think)} is not the gate's {sorted(gate)}")
san = {}
if os.path.exists(a.sanity):
    san = json.load(open(a.sanity))
    prob += C.sanity_problems(san, ARMS)
else:
    prob.append(f"missing {a.sanity}")
for arm, d, f in [(r, a.refraw, C.REFS[r]) for r in ("bf16", "w4")] + [(x, a.raw, x) for x in ARMS]:
    eps = [e for e in EP if e[0] == "nothink" or arm in C.REFS or arm in think]
    for mode, dec in eps:
        data[(arm, mode, dec)], b = C.load_cell(d, f, mode, dec, split, capof(mode))
        prob += b
    if arm not in C.REFS:
        prob += C.config(arm, d, eps, san.get(C.SAN(arm), {}).get("file_sha16"))
for (arm, mode, dec), rows in data.items():
    for ref in REFS:
        q = data.get((ref, mode, dec))
        if ref != arm and rows and q:
            prob += C.same_cell(rows, q)
        elif ref != arm and arm in ARMS and not q and (ref in C.REFS or ref in think):
            prob.append(f"no {ref} cell to pair {arm} {mode} {dec} with")
prob = list(dict.fromkeys(prob))
if prob:
    sys.exit("FINALIZE REFUSED, nothing written:\n  " + "\n  ".join(prob))
os.makedirs(a.dest, exist_ok=True)
pu, outs, met = [], [], {"problems": prob, "cells": {}, "paired": {}, "weights": {}}
val = defaultdict(dict)
for (arm, mode, dec), rows in data.items():
    ep = f"{mode}_{dec}"
    for r in rows:
        ms = {"correct": int(r["correct"]), "cap": int(r["hit_cap"]), "loop": int(r["loop"]), "tokens": r["n_tokens"]}
        if r["think_end_pos"] is not None:
            ms["think_end_pos"] = r["think_end_pos"]
        for m, v in ms.items():
            pu.append(dict(metric=f"{ep}_{m}", group=arm, unit=str(r["idx"]), value=v, by={"endpoint": ep}))
            val[(f"{ep}_{m}", arm)][r["idx"]] = v
        outs.append({"endpoint": ep, "arm": arm, "unit": str(r["idx"]),
                     "ids_file": f"{'E-0068/results/raw/gsm/' + ('a0' if arm == 'bf16' else 'a4') if arm in ('bf16', 'w4') else 'E-0076/results/raw/gsm/' + arm}_{ep}.jsonl",
                     **{k: r[k] for k in ("gold", "answer", "correct", "ftype", "n_tokens", "think_end_pos", "hit_cap", "loop",
                        "repeat_ratio", "ent_mean", "top1_mean", "margin_median", "low_margin_frac", "logp_tok_sum")}})
    n = len(rows)
    te = [r["think_end_pos"] for r in rows if r["think_end_pos"] is not None]
    med = lambda k: statistics.median(r[k] for r in rows)
    met["cells"][f"{arm}|{ep}"] = dict(n=n, acc=sum(r["correct"] for r in rows) / n, cap=sum(r["hit_cap"] for r in rows) / n,
        loop=sum(bool(r["loop"]) for r in rows) / n, tokens_mean=statistics.mean(r["n_tokens"] for r in rows), tokens_median=med("n_tokens"),
        think_end_median=statistics.median(te) if te else None, n_closed=len(te), ftypes=dict(Counter(r["ftype"] for r in rows)),
        margin_median=med("margin_median"), ent_mean_median=med("ent_mean"), low_margin_frac=med("low_margin_frac"))
L = ["# E-0076 tables (finalize76.py; facts only; bf16 = E-0068 a0, w4 = E-0068 a4)\n",
     "| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |", "|" + "---|" * 11]
for k, c in met["cells"].items():
    arm, ep = k.split("|")
    L.append(f"| {arm} | {ep} | {c['n']} | {c['acc']:.3f} | {c['cap']:.3f} | {c['loop']:.3f} | {c['tokens_mean']:.0f} / {c['tokens_median']:.0f} | "
             f"{c['think_end_median'] if c['think_end_median'] is not None else '-'} ({c['n_closed']}) | {c['margin_median']:.2f} | {c['ent_mean_median']:.3f} | "
             + ", ".join(f"{x} {y}" for x, y in Counter(c["ftypes"]).most_common()) + " |")
L += ["\n## Paired (arm - ref; discordant = arm-only / ref-only event)\n", "| endpoint | metric | arm | ref | n | diff | 95% CI | arm-only / ref-only | sign p |", "|" + "---|" * 9]
for mode, dec in EP:
    for m in ("correct", "cap", "loop"):
        for ref in REFS:
            for arm in ARMS:
                k = f"{mode}_{dec}_{m}"
                if arm == ref or (k, arm) not in val or (k, ref) not in val:
                    continue
                pg = paired(val[(k, arm)], val[(k, ref)])
                met["paired"][f"{k}|{arm}|{ref}"] = pg
                if pg["n"]:
                    L.append(f"| {mode} {dec} | {m} | {arm} | {ref} | {pg['n']} | {pg['diff']:+.3f} | [{pg['ci95'][0]:+.3f}, {pg['ci95'][1]:+.3f}] | {pg['arm_only']} / {pg['ref_only']} | {pg['sign_p']:.3g} |")
pc = M.param_counts("/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B/model.safetensors.index.json")
L += ["\n## Weights (packed-equivalent: b-bit codes + fp16 scale + fp16 zero per group; everything else BF16)\n",
      "| set | GiB | linears GiB | quantization wall s | rel output error mean / median | rel Frobenius | NLL wikitext |", "|" + "---|" * 7]
for s, b, g in [("bf16", 16, 128), ("w4", 4, 128)] + [(x, int(x[1]), 32 if x.endswith("g32") else 128) for x in ARMS]:
    per = 2.0 if b == 16 else b / 8 + 4 / g
    lin, tot = pc["n_lin"] * per, pc["n_lin"] * per + pc["n_other"] * 2
    mp = f"{X}/E-0076/results/qweights/{s}.json" if s not in ("w4", "w3-awqgptq") else f"{X}/E-0068/results/qweights/w{b}_meta.json"
    sec = json.load(open(mp))["sec_total"] if b < 16 and os.path.exists(mp) else None
    q = san[C.SAN(s)]
    met["weights"][s] = dict(bytes=tot, linear_bytes=lin, sec=sec, **{k: q.get(k) for k in ("nll", "rel_out_err_mean", "rel_out_err_median", "relerr_frob", "by_type", "file_sha16")})
    f = lambda v: "-" if v is None else f"{v:.4f}"
    L.append(f"| {s} | {tot / 2**30:.3f} | {lin / 2**30:.3f} | {sec} | {f(q.get('rel_out_err_mean'))} / {f(q.get('rel_out_err_median'))} | {f(q.get('relerr_frob'))} | {f(q.get('nll'))} |")
types = sorted({t for v in san.values() for t in v.get("by_type", {})})
if types:
    L += ["\n## Relative output error, mean over layers, per linear type\n", "| set | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 1)]
    L += [f"| {s} | " + " | ".join(f"{v['by_type'][t]:.4f}" for t in types) + " |" for s, v in san.items() if "by_type" in v]
L.append(f"\nproblems: {prob or 'none'}\n")
open(f"{a.dest}/tables.md", "w").write("\n".join(L))
E = ["# E-0076 examples: a win and a loss vs w4 per arm and endpoint (last 300 characters of the decoded generation)\n"]
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B")
    for (arm, mode, dec), rows in data.items():
        ref = {r["idx"]: r for r in data.get(("w4", mode, dec), [])}
        if arm in ("w4", "bf16"):
            continue
        for want, lab in ((True, "win"), (False, "loss")):
            for r in [r for r in rows if r["idx"] in ref and bool(r["correct"]) == want and bool(ref[r["idx"]]["correct"]) != want][:1]:
                q = ref[r["idx"]]
                for nm, z in ((arm, r), ("w4", q)):
                    E.append(f"- {mode} {dec} {lab} idx {r['idx']} gold {r['gold']} | {nm}: answer {z['answer']!r} {z['ftype']} {z['n_tokens']} tok, margin {z['margin_median']:.2f}, ent {z['ent_mean']:.3f}, loop {z['loop']}; text: {tok.decode(z['ids'])[-300:]!r}")
except Exception as e:
    E.append(f"decode failed: {e}")
open(f"{a.dest}/examples.md", "w").write("\n".join(E) + "\n")
for fn, rows in (("per_unit.jsonl", pu), ("outputs.jsonl", outs)):
    with open(f"{a.dest}/{fn}", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
json.dump(met, open(f"{a.dest}/metrics.json", "w"), indent=1)
print("per_unit", len(pu), "outputs", len(outs), "problems", prob)
sys.exit(3 if prob else 0)
