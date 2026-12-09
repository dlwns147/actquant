"""E-0065 finalize: <results>/raw/{arm}_{decoder}.jsonl -> <results>/per_unit.jsonl, metrics.json, summary.md.
per_unit: metric in {correct, hit_cap, loop, n_tokens}, group = '<arm>_<decoder>', unit = GSM8K train idx,
by = {arm, decoder}. loop = repeat_ratio(8-gram) > 0.5 (E-0064's convention). Paired with kv16 of the same decoder:
discordant counts (FP right / arm wrong, FP wrong / arm right), gap = acc(kv16) - acc(arm) with a paired bootstrap 95%
interval (2000 resamples, seed 0)."""
import collections, glob, json, os, random, sys

res = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(res, "raw", "*.jsonl"))):
    name = os.path.basename(f)[:-6]
    rows[name] = {r["idx"]: r for r in map(json.loads, open(f))}
pu, met, md = [], {}, []
for g, rr in rows.items():
    for i, r in rr.items():
        by = {"arm": r["arm"], "decoder": r["decoder"]}
        for m, v in (("correct", int(r["correct"])), ("hit_cap", int(r["hit_cap"])),
                     ("loop", int(r["repeat_ratio"] > 0.5)), ("n_tokens", r["n_tokens"])):
            pu.append({"metric": m, "group": g, "unit": str(i), "value": v, "by": by})
    info_f = os.path.join(res, "raw", g + ".info.json")
    info = json.load(open(info_f)) if os.path.exists(info_f) else {}
    n = len(rr)
    ft = collections.Counter(r["ftype"] + ("+loop" if r["repeat_ratio"] > 0.5 else "") for r in rr.values())
    met[g] = {"n": n, "acc": sum(r["correct"] for r in rr.values()) / n,
              "cap_rate": sum(r["hit_cap"] for r in rr.values()) / n,
              "loop_rate": sum(r["repeat_ratio"] > 0.5 for r in rr.values()) / n,
              "mean_tokens": sum(r["n_tokens"] for r in rr.values()) / n,
              "mean_tokens_correct": (sum(r["n_tokens"] for r in rr.values() if r["correct"]) /
                                      max(1, sum(r["correct"] for r in rr.values()))),
              "margin_median_mean": sum(r["margin_median"] for r in rr.values()) / n,
              "low_margin_frac_mean": sum(r["low_margin_frac"] for r in rr.values()) / n,
              "ent_last256_mean": sum(r["ent_last256"] for r in rr.values()) / n,
              "ftypes": dict(ft), "tok_per_s": info.get("tok_per_s"), "wall_s": info.get("wall_s"),
              "gen_tokens": info.get("gen_tokens"), "bs": info.get("bs"),
              "peak_mem_GiB": max((b["peak_mem_GiB"] for b in info.get("batches", [])), default=None)}
    ref = rows.get("kv16_" + g.split("_")[-1])
    if ref is not None and g != "kv16_" + g.split("_")[-1]:
        common = sorted(set(ref) & set(rr))
        a10 = sum(ref[i]["correct"] and not rr[i]["correct"] for i in common)
        a01 = sum((not ref[i]["correct"]) and rr[i]["correct"] for i in common)
        d = [int(ref[i]["correct"]) - int(rr[i]["correct"]) for i in common]
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
        met[g]["vs_kv16"] = {"n_paired": len(common), "gap": sum(d) / len(d), "ci95": [bs[49], bs[1949]],
                             "fp_right_arm_wrong": a10, "fp_wrong_arm_right": a01}
with open(os.path.join(res, "per_unit.jsonl"), "w") as f:
    for r in pu:
        f.write(json.dumps(r) + "\n")
json.dump(met, open(os.path.join(res, "metrics.json"), "w"), indent=1)
hdr = "| arm_decoder | n | acc | gap vs kv16 [95% CI] | FP✓arm✗ / FP✗arm✓ | cap | loop | mean tok | tok/s | ftypes |"
md = [hdr, "|" + "---|" * 10]
for g, m in met.items():
    v = m.get("vs_kv16")
    md.append(f"| {g} | {m['n']} | {m['acc']:.2f} | " + (f"{v['gap']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
              if v else "—") + " | " + (f"{v['fp_right_arm_wrong']} / {v['fp_wrong_arm_right']}" if v else "—") +
              f" | {m['cap_rate']:.2f} | {m['loop_rate']:.2f} | {m['mean_tokens']:.0f} | "
              f"{(m['tok_per_s'] or 0):.0f} | {', '.join(f'{k} {c}' for k, c in sorted(m['ftypes'].items()))} |")
open(os.path.join(res, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
