"""E-0095 finalize (facts only). Reads results/raw/<MK>/<arm>/{arm}_{mode}_{decoder}.jsonl (arms awqonly, awqclipstd, bf16 when run), writes
results/per_unit.jsonl (score.py rows: metric acc_think / acc_nothink / cap_think / cap_nothink / tokens_think, group <model>/<ours|awqonly|bf16>, unit = item idx,
by = {model, endpoint}), metrics.json (decision table per model), tables.md, outputs.jsonl (per unit and arm: generated ids path-free summary + signals), examples.md.
  python code/finalize95.py [--raw results/raw] [--dest results] [--first N]   (pilot: --raw results/pilot/raw --dest results/pilot --first 8)
Refuses (exit 3, nothing written) on a missing / duplicate item, a cap or sampler mismatch, or unpaired items between the arms of a model."""
import argparse, json, os, random, statistics, sys
from collections import Counter
E = "/SSD/actquant_rloop/work/rloop/experiments/E-0095"; X = os.path.dirname(E)
ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=f"{E}/results/raw"); ap.add_argument("--dest", default=f"{E}/results"); ap.add_argument("--first", type=int, default=None)
ap.add_argument("--boot", type=int, default=4000); ap.add_argument("--smoke_cap", type=int, default=0, help="smoke: the 2 train items, think cap = this"); a = ap.parse_args()
MODELS = {"q35_4b": "qwen35_4b", "q35_2b": "qwen35_2b", "q3_4b": "qwen3_4b", "q3_17b": "qwen3_1.7b"}
GRP = {"awqonly": "awqonly", "awqclipstd": "ours", "bf16": "bf16"}
EPS = [("nothink", "greedy", 1024), ("think", "sample", a.smoke_cap or 16384)]
_it = json.load(open(f"{X}/E-0068/results/items.json"))
ids = _it["smoke_ids"] if a.smoke_cap else _it["ids"]
if a.first: ids = ids[:a.first]
prob, rows = [], {}
for K in MODELS:
    for arm in GRP:
        d = f"{a.raw}/{K}/{arm}"
        if not os.path.isdir(d): continue
        for mode, dec, cap in EPS:
            p = f"{d}/{arm}_{mode}_{dec}.jsonl"
            if not os.path.exists(p): continue
            r = [json.loads(l) for l in open(p) if l.strip()]
            if sorted(x["idx"] for x in r) != sorted(ids): prob.append(f"{p}: {len(r)} rows, {len({x['idx'] for x in r})} ids, registered {len(ids)}")
            for x in r:
                if x["max_new"] != cap or x["arm"] != arm or x["model_key"] != K: prob.append(f"{p}: idx {x['idx']} cap/arm/model mismatch")
            rows[(K, arm, mode)] = {x["idx"]: x for x in r}
for K in MODELS:
    for mode, _, _ in EPS:
        s = [set(rows[(K, arm, mode)]) for arm in GRP if (K, arm, mode) in rows]
        if len({frozenset(x) for x in s}) > 1: prob.append(f"{K} {mode}: arms have different items")
if prob: sys.exit("FINALIZE REFUSED, nothing written:\n  " + "\n  ".join(dict.fromkeys(prob)))
os.makedirs(a.dest, exist_ok=True)
pu, outs = [], []
med = lambda v: statistics.median(v) if v else float("nan")
T = ["# E-0095 tables (finalize95.py; facts only)", "", "| model | arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (K, arm, mode), R in sorted(rows.items()):
    g = f"{MODELS[K]}/{GRP[arm]}"; ep = f"{mode}"; v = list(R.values()); n = len(v)
    for x in v:
        for m, val in (("correct", int(x["correct"])), ("cap", int(x["hit_cap"])), ("tokens", x["n_tokens"])):
            pu.append(dict(metric=f"{m}_{ep}" if m != "correct" else f"acc_{ep}", group=g, unit=str(x["idx"]), value=val, by={"model": MODELS[K], "endpoint": ep}))
        outs.append({"model": MODELS[K], "arm": GRP[arm], "endpoint": ep, "unit": x["idx"], "gold": x["gold"], "answer": x["answer"], "ftype": x["ftype"], "n_tokens": x["n_tokens"],
                     "think_end_pos": x["think_end_pos"], "hit_cap": x["hit_cap"], "loop": x["loop"], "margin_median": x["margin_median"], "ent_mean": x["ent_mean"], "ptok_logsum": x["logp_tok_sum"]})
    cl = [x["think_end_pos"] for x in v if x["think_end_pos"] is not None]
    T.append(f"| {MODELS[K]} | {GRP[arm]} | {ep} | {n} | {sum(x['correct'] for x in v) / n:.3f} | {sum(x['hit_cap'] for x in v) / n:.3f} | {sum(bool(x['loop']) for x in v) / n:.3f} | "
             f"{statistics.mean(x['n_tokens'] for x in v):.0f} / {med([x['n_tokens'] for x in v]):.0f} | {med(cl) if cl else '-'} ({len(cl)}) | {med([x['margin_median'] for x in v]):.2f} | "
             f"{med([x['ent_mean'] for x in v]):.3f} | {', '.join(f'{k} {c}' for k, c in Counter(x['ftype'] for x in v).most_common())} |")


def boot(d, B, seed):
    rng = random.Random(seed); n = len(d); s = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)); return s[int(.025 * B)], s[int(.975 * B) - 1]


T += ["", "## Paired ours - awqonly per model (95% paired bootstrap over items)", "", "| model | endpoint | n | ours | awqonly | diff | 95% CI | ours-only / awqonly-only | discordance | cap diff (ours - awqonly) | decision |", "|---|---|---|---|---|---|---|---|---|---|---|"]
dec_t = {}
for K in MODELS:
    for mode, _, _ in EPS:
        if (K, "awqclipstd", mode) not in rows or (K, "awqonly", mode) not in rows: continue
        o, b = rows[(K, "awqclipstd", mode)], rows[(K, "awqonly", mode)]; us = sorted(o)
        d = [int(o[i]["correct"]) - int(b[i]["correct"]) for i in us]; n = len(d); df = sum(d) / n; lo, hi = boot(d, a.boot, 95)
        dc = [int(o[i]["hit_cap"]) - int(b[i]["hit_cap"]) for i in us]
        disc = sum(1 for x in d if x) / n; verdict = ""
        if mode == "think":
            verdict = "HARM" if (df <= -0.05 and hi < -0.02) else ("NO HARM" if lo > -0.05 else "UNRESOLVED")
            dec_t[MODELS[K]] = dict(diff=df, lo=lo, hi=hi, n=n, decision=verdict, discordance=disc, ours_only=sum(1 for x in d if x > 0), awqonly_only=sum(1 for x in d if x < 0),
                                    halfwidth_at_n=1.96 * (disc / n) ** .5)
        T.append(f"| {MODELS[K]} | {mode} | {n} | {sum(int(o[i]['correct']) for i in us) / n:.3f} | {sum(int(b[i]['correct']) for i in us) / n:.3f} | {df:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                 f"{sum(1 for x in d if x > 0)} / {sum(1 for x in d if x < 0)} | {disc:.3f} | {sum(dc) / n:+.3f} | {verdict} |")
json.dump(dict(decision_by_model=dec_t, n_items=len(ids)), open(f"{a.dest}/metrics.json", "w"), indent=1)
open(f"{a.dest}/tables.md", "w").write("\n".join(T) + "\n")
with open(f"{a.dest}/per_unit.jsonl", "w") as f:
    for r in pu: f.write(json.dumps(r) + "\n")
with open(f"{a.dest}/outputs.jsonl", "w") as f:
    for r in outs: f.write(json.dumps(r) + "\n")
# examples: 5 per model where ours capped and awqonly finished (think), with the end of the generated text and signals
from transformers import AutoTokenizer
EX = ["# E-0095 examples (think, ours capped / awqonly finished; first 5 per model by idx; last 400 characters of the generation)\n"]
sys.path.insert(0, f"{E}/code"); MPD = {"q35_4b": "/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B", "q35_2b": "/SSD/huggingface/Qwen/Qwen3.5-2B", "q3_4b": "/SSD/huggingface/Qwen/Qwen3-4B", "q3_17b": "/SSD/huggingface/Qwen/Qwen3-1.7B"}
for K in MODELS:
    if (K, "awqclipstd", "think") not in rows or (K, "awqonly", "think") not in rows: continue
    tk = AutoTokenizer.from_pretrained(MPD[K]); o, b = rows[(K, "awqclipstd", "think")], rows[(K, "awqonly", "think")]; k = 0
    EX.append(f"\n## {MODELS[K]}\n")
    for i in sorted(o):
        if o[i]["hit_cap"] and not b[i]["hit_cap"] and k < 5:
            k += 1
            for nm, x in (("ours (capped)", o[i]), ("awqonly (finished)", b[i])):
                EX.append(f"- idx {i} {nm}: ftype {x['ftype']}, tokens {x['n_tokens']}, correct {x['correct']}, margin median {x['margin_median']:.2f}, entropy mean {x['ent_mean']:.3f}, loop {x['loop']}\n  ...{tk.decode(x['ids'][-120:])[-400:]!r}")
    if k == 0: EX.append("(no item where ours capped and awqonly finished)")
open(f"{a.dest}/examples.md", "w").write("\n".join(EX) + "\n")
print("\n".join(T))
