"""E-0081 finalize (facts only). Merges the two thinking halves, checks each cell (300 registered items, cap, arm label, config
equal to E-0068 a4's with w=4, weight fingerprint = sanity file's), pairs w4-awqclip with the reused E-0068 a4 (W4) and a0 (BF16)
rows, checks the reference rerun against the reused rows, writes per_unit.jsonl, outputs.jsonl, metrics.json, tables.md,
examples.md. Refuses (exit 3, nothing written) on any problem. --smoke DIR: the 2 train items, think cap 2048, no reference rerun."""
import argparse, json, os, shutil, statistics, sys
from collections import Counter
X = "/SSD/actquant_rloop/work/rloop/experiments"
sys.path.insert(0, f"{X}/E-0068/code"); sys.path.insert(0, f"{X}/E-0081/code")
from finalize68 import paired
import cells76 as C
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=f"{X}/E-0081/results/raw"); ap.add_argument("--dest", default=f"{X}/E-0081/results")
ap.add_argument("--sanity", default=f"{X}/E-0081/results/sanity.json")
ap.add_argument("--smoke_cap", type=int, default=0)
a = ap.parse_args()
SM = a.smoke_cap > 0
split = "train" if SM else "test"
cap = lambda m: a.smoke_cap if SM and m == "think" else C.CAP[m]
ARM = "w4-awqclip"
EP = C.EP
prob, data = [], {}
# merge the thinking halves (disjoint batches of the same arm / cell) and the nothink dir into one dir of cells
M = f"{a.raw}/merged"
shutil.rmtree(M, ignore_errors=True); os.makedirs(M)
parts = {"nothink": [f"{a.raw}/nothink"], "think": [f"{a.raw}/think_a", f"{a.raw}/think_b"]} if not SM else {"nothink": [f"{a.raw}/smoke"], "think": [f"{a.raw}/smoke"]}
for mode, dec in EP:
    rows, infos = [], []
    for d in parts[mode]:
        p = f"{d}/{ARM}_{mode}_{dec}.jsonl"
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p) if l.strip()]
            infos.append(json.load(open(p.replace(".jsonl", ".info.json"))) if os.path.exists(p.replace(".jsonl", ".info.json")) else None)
    if any(i is None for i in infos) or not rows:
        prob.append(f"{ARM} {mode} {dec}: missing rows or info in {parts[mode]}"); continue
    open(f"{M}/{ARM}_{mode}_{dec}.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows)
    json.dump(infos[0], open(f"{M}/{ARM}_{mode}_{dec}.info.json", "w"))
    for i in infos[1:]:
        for k in ("arm_spec", "pace_report", "weights", "max_new", "bs", "split", "sampler"):
            if i.get(k) != infos[0].get(k):
                prob.append(f"{ARM} {mode} {dec}: halves differ in {k}")
if SM:
    ids = C.ITEMS["train"]
else:
    ids = C.ITEMS["test"]
san = json.load(open(a.sanity)) if os.path.exists(a.sanity) else {}
if not san:
    prob.append(f"missing {a.sanity}")
else:
    prob += C.sanity_problems(san, [ARM])
sha = san.get(ARM, {}).get("file_sha16")
for arm, d, f in [("bf16", C.REFRAW, "a0"), ("w4", C.REFRAW, "a4"), (ARM, M, ARM)]:
    for mode, dec in EP:
        if SM and arm in C.REFS:
            data[(arm, mode, dec)] = []; continue
        data[(arm, mode, dec)], b = C.load_cell(d, f, mode, dec, split, cap(mode))
        prob += b
prob += C.config(ARM, M, EP, sha) if False else []
a4 = json.load(open(f"{C.REFRAW}/a4_nothink_greedy.info.json"))
for mode, dec in EP:
    p = f"{M}/{ARM}_{mode}_{dec}.info.json"
    if not os.path.exists(p): continue
    i = json.load(open(p))
    for k, got, want in (("arm_spec", i["arm_spec"], a4["arm_spec"]), ("pace_report", i.get("pace_report"), a4["pace_report"]),
                         ("weight fingerprint", i["weights"].get("sha16_first16MiB"), sha), ("n_linears", i["weights"].get("n_linears"), 200)):
        if got != want: prob.append(f"{p}: {k} is {got}, registered {want}")
if not SM:
    for mode, dec in EP:
        for ref in ("w4", "bf16"):
            x, y = data[(ARM, mode, dec)], data[(ref, mode, dec)]
            if x and y: prob += C.same_cell(x, y)
# reference rerun: same runner, same items / batch / seeds -> reused rows reproduce?
repro = {}
if not SM:
    for mode, dec, bs in (("nothink", "greedy", 100), ("nothink", "sample", 100), ("think", "sample", 50)):
        p = f"{a.raw}/ref/a4_{mode}_{dec}.jsonl"
        if not os.path.exists(p):
            prob.append(f"missing {p}"); continue
        new = {r["idx"]: r for r in map(json.loads, open(p)) if r.strip()} if False else {json.loads(l)["idx"]: json.loads(l) for l in open(p) if l.strip()}
        old = {r["idx"]: r for r in data[("w4", mode, dec)]}
        want = ids[:bs]
        if sorted(new) != sorted(want): prob.append(f"{p}: items are not the first {bs} registered ids")
        sh = [i for i in new if i in old]
        same_ids = sum(new[i]["ids"] == old[i]["ids"] for i in sh)
        repro[f"{mode}_{dec}"] = dict(n=len(sh), identical_token_ids=same_ids, same_correct=sum(new[i]["correct"] == old[i]["correct"] for i in sh),
            same_ftype=sum(new[i]["ftype"] == old[i]["ftype"] for i in sh), acc_new=sum(new[i]["correct"] for i in sh) / max(1, len(sh)),
            acc_reused=sum(old[i]["correct"] for i in sh) / max(1, len(sh)),
            first_divergence_tokens=sorted(next((k for k, (u, v) in enumerate(zip(new[i]["ids"], old[i]["ids"])) if u != v), min(len(new[i]["ids"]), len(old[i]["ids"]))) for i in sh if new[i]["ids"] != old[i]["ids"])[:20])
prob = list(dict.fromkeys(prob))
if prob:
    sys.exit("FINALIZE REFUSED, nothing written:\n  " + "\n  ".join(prob))
os.makedirs(a.dest, exist_ok=True)
pu, outs, val = [], [], {}
met = {"problems": prob, "cells": {}, "paired": {}, "repro": repro, "sanity": {k: san[k] for k in (ARM, C.SAN("w4"), "bf16") if k in san}}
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
L = ["# E-0081 tables (finalize81.py; facts only; w4 = E-0068 a4 reused rows, bf16 = E-0068 a0)\n", "| arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |", "|" + "---|" * 11]
for k, c in met["cells"].items():
    arm, ep = k.split("|")
    L.append(f"| {arm} | {ep} | {c['n']} | {c['acc']:.3f} | {c['cap']:.3f} | {c['loop']:.3f} | {c['tokens_mean']:.0f} / {c['tokens_median']:.0f} | {c['think_end_median'] if c['think_end_median'] is not None else '-'} ({c['n_closed']}) | {c['margin_median']:.2f} | {c['ent_mean_median']:.3f} | " + ", ".join(f"{x} {y}" for x, y in Counter(c["ftypes"]).most_common()) + " |")
L += ["\n## Paired (w4-awqclip - ref)\n", "| endpoint | metric | ref | n | arm | ref value | diff | 95% CI | arm-only / ref-only | sign p |", "|" + "---|" * 10]
for mode, dec in EP:
    for m in ("correct", "cap", "loop", "tokens"):
        for ref in ("w4", "bf16"):
            k = f"{mode}_{dec}_{m}"
            if (k, ARM) not in val or (k, ref) not in val: continue
            pg = paired(val[(k, ARM)], val[(k, ref)]); met["paired"][f"{k}|{ARM}|{ref}"] = pg
            if pg["n"]:
                L.append(f"| {mode} {dec} | {m} | {ref} | {pg['n']} | {pg['arm']:.3f} | {pg['ref']:.3f} | {pg['diff']:+.3f} | [{pg['ci95'][0]:+.3f}, {pg['ci95'][1]:+.3f}] | {pg['arm_only']} / {pg['ref_only']} | {pg['sign_p']:.3g} |")
pg = met["paired"].get(f"think_sample_correct|{ARM}|w4")
if pg: met["use_rule"] = dict(diff=pg["diff"], ci_low=pg["ci95"][0], threshold=0.03, met=bool(pg["diff"] >= 0.03 and pg["ci95"][0] > 0))
if repro:
    L += ["\n## Reference rerun (E-0076 runner, a4 weights, first batch) vs reused E-0068 a4 rows\n", "| cell | n | identical token ids | same correct | same failure type | acc rerun | acc reused | first divergence (token index) |", "|" + "---|" * 8]
    L += [f"| {k} | {v['n']} | {v['identical_token_ids']} | {v['same_correct']} | {v['same_ftype']} | {v['acc_new']:.3f} | {v['acc_reused']:.3f} | {v['first_divergence_tokens']} |" for k, v in repro.items()]
types = sorted(san[ARM]["by_type"])
L += ["\n## Relative output error vs BF16 (mean over layers), per linear type; w4 = E-0068 AWQ-scale + GPTQ\n", "| set | mean | median | frob | NLL | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 5)]
for s in (C.SAN("w4"), ARM):
    q = san[s]; L.append(f"| {s} | {q['rel_out_err_mean']:.4f} | {q.get('rel_out_err_median', float('nan')):.4f} | {q['relerr_frob']:.4f} | {q['nll']:.4f} | " + " | ".join(f"{q['by_type'][t]:.4f}" for t in types) + " |")
L.append("| ratio clip / w4 | " + " | ".join("" for _ in range(4)) + " | | " + " | ".join(f"{san[ARM]['by_type'][t] / san[C.SAN('w4')]['by_type'][t]:.3f}" for t in types) + " |")
open(f"{a.dest}/tables.md", "w").write("\n".join(L) + "\n")
E = ["# E-0081 examples: a win and a loss of w4-awqclip vs w4 per endpoint (last 300 characters)\n"]
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B")
    for mode, dec in EP:
        ref = {r["idx"]: r for r in data[("w4", mode, dec)]}
        for want, lab in ((True, "win"), (False, "loss")):
            for r in [r for r in data[(ARM, mode, dec)] if r["idx"] in ref and bool(r["correct"]) == want and bool(ref[r["idx"]]["correct"]) != want][:2]:
                for nm, z in ((ARM, r), ("w4", ref[r["idx"]])):
                    E.append(f"- {mode} {dec} {lab} idx {r['idx']} gold {r['gold']} | {nm}: answer {z['answer']!r} {z['ftype']} {z['n_tokens']} tok, margin {z['margin_median']:.2f}, ent {z['ent_mean']:.3f}, loop {z['loop']}; text: {tok.decode(z['ids'])[-300:]!r}")
except Exception as e:
    E.append(f"decode failed: {e}")
open(f"{a.dest}/examples.md", "w").write("\n".join(E) + "\n")
for fn, rows in (("per_unit.jsonl", pu), ("outputs.jsonl", outs)):
    open(f"{a.dest}/{fn}", "w").writelines(json.dumps(r) + "\n" for r in rows)
json.dump(met, open(f"{a.dest}/metrics.json", "w"), indent=1)
print("per_unit", len(pu), "outputs", len(outs), "use_rule", met.get("use_rule"))
