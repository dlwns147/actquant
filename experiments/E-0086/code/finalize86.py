"""E-0086 finalize (facts only). Two new arms (w4-awqonly, w4-awqclipstd), 300 registered test items per endpoint, checked
(cap, arm label, config = E-0068 a4's, weight fingerprint = sanity file's) and paired with the reused rows: w4 (E-0068 a4),
bf16 (E-0068 a0), w4-awqclip (E-0081 merged rows). Pairs: each new arm vs each reference; clip effect = awqclipstd - awqonly;
GPTQ effect = w4 - awqonly. Refuses (exit 3, nothing written) on any problem. --smoke: 2 train items, think cap 2048."""
import argparse, json, os, statistics, sys
from collections import Counter
X = "/SSD/actquant_rloop/work/rloop/experiments"
sys.path.insert(0, f"{X}/E-0068/code"); sys.path.insert(0, f"{X}/E-0086/code")
from finalize68 import paired
import cells76 as C
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=f"{X}/E-0086/results/raw"); ap.add_argument("--dest", default=f"{X}/E-0086/results")
ap.add_argument("--sanity", default=f"{X}/E-0086/results/sanity.json")
ap.add_argument("--smoke_cap", type=int, default=0)
a = ap.parse_args()
SM = a.smoke_cap > 0
split = "train" if SM else "test"
cap = lambda m: a.smoke_cap if SM and m == "think" else C.CAP[m]
NEW = ["w4-awqonly", "w4-awqclipstd"]
EP = C.EP
E81 = f"{X}/E-0081/results/raw/merged"
SRC = [("bf16", C.REFRAW, "a0"), ("w4", C.REFRAW, "a4"), ("w4-awqclip", E81, "w4-awqclip")] + [(n, f"{a.raw}/{n}", n) for n in NEW]
prob, data = [], {}
san = json.load(open(a.sanity)) if os.path.exists(a.sanity) else {}
if not san: prob.append(f"missing {a.sanity}")
else: prob += C.sanity_problems(san, NEW)
a4 = json.load(open(f"{C.REFRAW}/a4_nothink_greedy.info.json"))
for arm, d, f in SRC:
    for mode, dec in EP:
        if SM and arm in ("bf16", "w4", "w4-awqclip"):
            data[(arm, mode, dec)] = []; continue
        data[(arm, mode, dec)], b = C.load_cell(d, f, mode, dec, split, cap(mode)); prob += b
        if arm in NEW:
            p = f"{d}/{f}_{mode}_{dec}.info.json"
            if not os.path.exists(p): continue
            i = json.load(open(p)); sha = san.get(arm, {}).get("file_sha16")
            for k, got, want in (("arm_spec", i["arm_spec"], a4["arm_spec"]), ("pace_report", i.get("pace_report"), a4["pace_report"]),
                                 ("weight fingerprint", i["weights"].get("sha16_first16MiB"), sha), ("n_linears", i["weights"].get("n_linears"), 200)):
                if got != want: prob.append(f"{p}: {k} is {got}, registered {want}")
if not SM:
    for mode, dec in EP:
        for arm in NEW + ["w4-awqclip"]:
            for ref in ("w4", "bf16"):
                x, y = data[(arm, mode, dec)], data[(ref, mode, dec)]
                if x and y: prob += C.same_cell(x, y)
prob = list(dict.fromkeys(prob))
if prob:
    sys.exit("FINALIZE REFUSED, nothing written:\n  " + "\n  ".join(prob))
os.makedirs(a.dest, exist_ok=True)
pu, outs, val = [], [], {}
met = {"problems": prob, "cells": {}, "paired": {}, "sanity": {k: {x: y for x, y in v.items() if x != "per_linear"} for k, v in san.items()}}
for (arm, mode, dec), rows in data.items():
    ep = f"{mode}_{dec}"
    for r in rows:
        ms = {"correct": int(r["correct"]), "cap": int(r["hit_cap"]), "loop": int(r["loop"]), "tokens": r["n_tokens"]}
        if r["think_end_pos"] is not None: ms["think_end_pos"] = r["think_end_pos"]
        for m, v in ms.items():
            pu.append(dict(metric=f"{ep}_{m}", group=arm, unit=str(r["idx"]), value=v, by={"endpoint": ep}))
            val.setdefault((f"{ep}_{m}", arm), {})[r["idx"]] = v
        outs.append({"endpoint": ep, "arm": arm, "unit": str(r["idx"]), **{k: r[k] for k in ("gold", "answer", "correct", "ftype", "n_tokens", "think_end_pos", "hit_cap", "loop", "repeat_ratio", "ent_mean", "top1_mean", "margin_median", "low_margin_frac", "logp_tok_sum")}})
    if not rows: continue
    n = len(rows); te = [r["think_end_pos"] for r in rows if r["think_end_pos"] is not None]
    med = lambda k: statistics.median(r[k] for r in rows)
    met["cells"][f"{arm}|{ep}"] = dict(n=n, acc=sum(r["correct"] for r in rows) / n, cap=sum(r["hit_cap"] for r in rows) / n, loop=sum(bool(r["loop"]) for r in rows) / n,
        tokens_mean=statistics.mean(r["n_tokens"] for r in rows), tokens_median=med("n_tokens"), think_end_median=statistics.median(te) if te else None, n_closed=len(te),
        ftypes=dict(Counter(r["ftype"] for r in rows)), margin_median=med("margin_median"), ent_mean_median=med("ent_mean"), low_margin_frac=med("low_margin_frac"))
L = ["# E-0086 tables (finalize86.py; facts only; w4 = E-0068 a4 reused rows, bf16 = E-0068 a0, w4-awqclip = E-0081 reused rows)\n", "| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |", "|" + "---|" * 11]
for k, c in met["cells"].items():
    arm, ep = k.split("|")
    L.append(f"| {arm} | {ep} | {c['n']} | {c['acc']:.3f} | {c['cap']:.3f} | {c['loop']:.3f} | {c['tokens_mean']:.0f} / {c['tokens_median']:.0f} | {c['think_end_median'] if c['think_end_median'] is not None else '-'} ({c['n_closed']}) | {c['margin_median']:.2f} | {c['ent_mean_median']:.3f} | " + ", ".join(f"{x} {y}" for x, y in Counter(c["ftypes"]).most_common()) + " |")
PAIRS = [(n, r) for n in NEW for r in ("w4", "w4-awqclip", "bf16")] + [("w4-awqclipstd", "w4-awqonly"), ("w4", "w4-awqonly"), ("w4-awqclip", "w4-awqclipstd")]
L += ["\n## Paired (arm - ref); clip effect = w4-awqclipstd - w4-awqonly, GPTQ effect = w4 - w4-awqonly\n", "| endpoint | metric | arm | ref | n | arm value | ref value | diff | 95% CI | arm-only / ref-only | sign p |", "|" + "---|" * 11]
for mode, dec in EP:
    for m in ("correct", "cap", "loop", "tokens"):
        for arm, ref in PAIRS:
            k = f"{mode}_{dec}_{m}"
            if (k, arm) not in val or (k, ref) not in val: continue
            pg = paired(val[(k, arm)], val[(k, ref)]); met["paired"][f"{k}|{arm}|{ref}"] = pg
            if pg["n"]:
                L.append(f"| {mode} {dec} | {m} | {arm} | {ref} | {pg['n']} | {pg['arm']:.3f} | {pg['ref']:.3f} | {pg['diff']:+.3f} | [{pg['ci95'][0]:+.3f}, {pg['ci95'][1]:+.3f}] | {pg['arm_only']} / {pg['ref_only']} | {pg['sign_p']:.3g} |")
if not SM:
    use = {}
    for n in NEW:
        pg = met["paired"].get(f"think_sample_correct|{n}|w4")
        use[n] = dict(diff_vs_w4=pg["diff"], ci=pg["ci95"], within_03=bool(pg["diff"] > -0.03), loses_more_than_05=bool(pg["diff"] < -0.05))
    met["use_rule_thinking"] = use
types = sorted(san["w4-awqonly"]["by_type"])
L += ["\n## Relative output error vs BF16 (mean over layers), per linear type\n", "| set | mean | frob | NLL | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 4)]
for s in ("w4-awqgptq(E-0068)", "w4-awqonly", "w4-awqclipstd"):
    q = san[s]; L.append(f"| {s} | {q['rel_out_err_mean']:.4f} | {q['relerr_frob']:.4f} | {q['nll']:.4f} | " + " | ".join(f"{q['by_type'][t]:.4f}" for t in types) + " |")
open(f"{a.dest}/tables.md", "w").write("\n".join(L) + "\n")
E = ["# E-0086 examples: a win and a loss of each new arm vs w4 per endpoint (last 300 characters)\n"]
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B")
    for arm in NEW:
        for mode, dec in EP:
            ref = {r["idx"]: r for r in data[("w4", mode, dec)]}
            for want, lab in ((True, "win"), (False, "loss")):
                for r in [r for r in data[(arm, mode, dec)] if r["idx"] in ref and bool(r["correct"]) == want and bool(ref[r["idx"]]["correct"]) != want][:2]:
                    for nm, z in ((arm, r), ("w4", ref[r["idx"]])):
                        E.append(f"- {mode} {dec} {lab} idx {r['idx']} gold {r['gold']} | {nm}: answer {z['answer']!r} {z['ftype']} {z['n_tokens']} tok, margin {z['margin_median']:.2f}, ent {z['ent_mean']:.3f}, loop {z['loop']}; text: {tok.decode(z['ids'])[-300:]!r}")
except Exception as e:
    E.append(f"decode failed: {e}")
open(f"{a.dest}/examples.md", "w").write("\n".join(E) + "\n")
for fn, rows in (("per_unit.jsonl", pu), ("outputs.jsonl", outs)):
    open(f"{a.dest}/{fn}", "w").writelines(json.dumps(r) + "\n" for r in rows)
json.dump(met, open(f"{a.dest}/metrics.json", "w"), indent=1)
print("per_unit", len(pu), "outputs", len(outs), "use_rule", met.get("use_rule_thinking"))
