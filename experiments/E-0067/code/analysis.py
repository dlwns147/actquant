"""E-0067 analysis (finalize): dev accuracies at the 8K cap and at 4K (the same ids truncated at 4,096 and rescored with
the E-0064 scorer at cap 4,096; exact for a causal decoder with per-item seeds), cap rates, failure types, paired
discordances, the three decision conditions, throughput / GPU-h projection, recency-signature measurability.
usage: analysis.py <results dir with raw/*.jsonl [+ tf/]> [--tf <tf dir>] [--heplus <dir>]
Writes <dir>/per_unit.jsonl, metrics.json, table.md."""
import argparse, glob, json, math, os
import numpy as np
from transformers import AutoTokenizer
import scorer as S

ARMS = ["fp", "gga-rtn", "gga-weyl", "gga+pw-rtn", "gga+pw-weyl", "pace48"]
PAIRS = [("gga+pw-rtn", "gga-rtn"), ("gga-weyl", "gga-rtn"), ("gga+pw-weyl", "gga-weyl"), ("fp", "gga-weyl"),
         ("gga+pw-weyl", "gga+pw-rtn"), ("pace48", "gga-weyl"), ("fp", "gga+pw-weyl")]
BINS = [(0, 128), (128, 512), (512, 1024), (1024, 2048)]
p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--tf", default=None)
p.add_argument("--heplus", default=None)
p.add_argument("--n300", type=int, default=300)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
dec = lambda x: tok.decode(x, skip_special_tokens=False)
rows, info = {}, {}
for arm in ARMS:
    f = f"{a.dir}/raw/{arm}.jsonl"
    if os.path.exists(f):
        rows[arm] = {r["idx"]: r for r in map(json.loads, open(f))}
        info[arm] = json.load(open(f.replace(".jsonl", ".info.json")))
arms = [x for x in ARMS if x in rows]
ids = sorted(set.intersection(*[set(rows[x]) for x in arms]))
cap8 = info[arms[0]]["cap"]
caps = {f"{cap8 // 1024}K": cap8} | ({"4K": 4096} if cap8 > 4096 else {})
res = {"n": len(ids), "caps": caps, "per_arm": {}, "pairs": {}, "conditions": {}}
out = {c: {x: {} for x in arms} for c in caps}
for c, cv in caps.items():
    for x in arms:
        for i in ids:
            r = rows[x][i]
            if cv == cap8:
                s = {k: r[k] for k in ("correct", "ftype", "hit_cap", "n_tokens")}
            else:
                s = S.score_ids(r["ids"][:cv], r["gold"], cv, dec)
                s = {k: s[k] for k in ("correct", "ftype", "hit_cap", "n_tokens")}
            out[c][x][i] = s
        v = out[c][x]
        ft = {}
        for s in v.values():
            ft[s["ftype"]] = ft.get(s["ftype"], 0) + 1
        res["per_arm"][f"{c}|{x}"] = {"acc": np.mean([s["correct"] for s in v.values()]),
                                      "cap_rate": np.mean([s["hit_cap"] for s in v.values()]),
                                      "mean_tokens": np.mean([s["n_tokens"] for s in v.values()]),
                                      "ftypes": ft,
                                      "repeat_ratio_mean": np.mean([rows[x][i]["repeat_ratio"] for i in ids]),
                                      "margin_median_mean": np.mean([rows[x][i]["margin_median"] for i in ids]),
                                      "ent_last256_mean": np.mean([rows[x][i]["ent_last256"] for i in ids])}
    for hi, lo in PAIRS:
        if hi not in rows or lo not in rows:
            continue
        d = np.array([out[c][hi][i]["correct"] - out[c][lo][i]["correct"] for i in ids], float)
        n = len(d); se = d.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
        res["pairs"][f"{c}|{hi} - {lo}"] = {"diff": d.mean(), "only_hi": int((d > 0).sum()), "only_lo": int((d < 0).sum()),
                                            "se": se, "se_at_300": se * math.sqrt(n / a.n300),
                                            "z_at_300": d.mean() / (se * math.sqrt(n / a.n300)) if se > 0 else float("nan")}
# decision conditions
cond_a = {}
for c in caps:
    fpcap = res["per_arm"].get(f"{c}|fp", {}).get("cap_rate", float("nan"))
    g = res["pairs"].get(f"{c}|gga+pw-rtn - gga-rtn", {}).get("diff", float("nan"))
    cond_a[c] = {"fp_cap_rate": fpcap, "pw_minus_rtn": g, "met": bool(fpcap <= 0.25 and g >= 0.15)}
res["conditions"]["a"] = {"by_cap": cond_a, "met": any(v["met"] for v in cond_a.values())}
cond_b = {}
for c in caps:
    pr = res["pairs"].get(f"{c}|fp - gga-weyl", {})
    cond_b[c] = {"fp_minus_weyl": pr.get("diff"), "se_at_300": pr.get("se_at_300"), "z_at_300": pr.get("z_at_300"),
                 "met": bool(pr and pr["z_at_300"] >= 3)}
res["conditions"]["b"] = {"by_cap": cond_b}
# throughput / GPU-h: measured wall of the 100-item 8K run per arm; 300 items = 3x the batches; 4K = wall to step 4096
gh = {}
for x in arms:
    b = info[x]["batches"]
    wall = sum(bb["wall_s"] for bb in b)
    steps = sum(bb["steps"] for bb in b)
    gh[x] = {"wall_s_100": wall, "steps": steps, "s_per_step": wall / steps, "tok_per_s": info[x]["tok_per_s"],
             "bs": info[x]["bs"], "peak_mem_GiB": max(bb["peak_mem_GiB"] for bb in b),
             "gpu_h_300_8K": 3 * wall / 3600,
             "gpu_h_300_4K_upper": 3 * wall * min(1.0, 4096 / max(1, max(bb["steps"] for bb in b))) / 3600}
res["throughput"] = gh
for c in caps:
    key = "gpu_h_300_8K" if c != "4K" else "gpu_h_300_4K_upper"
    tot = sum(v[key] for v in gh.values())
    res["conditions"].setdefault("c", {})[c] = {"gpu_h_300x6": tot, "met": bool(tot <= 64)}
res["conditions"]["b"]["met"] = any(v["met"] for v in cond_b.values())
res["conditions"]["all_met_at_same_cap"] = {c: bool(cond_a[c]["met"] and cond_b[c]["met"] and res["conditions"]["c"][c]["met"])
                                            for c in caps}
# recency signature
if a.tf and os.path.exists(f"{a.tf}/tf_fp.npz"):
    tf = {x: np.load(f"{a.tf}/tf_{x}.npz") for x in arms if os.path.exists(f"{a.tf}/tf_{x}.npz")}
    tau = tf["fp"]["tau"]
    rng = np.random.default_rng(67001)
    rec = {"first_div": {}, "kl_bins": {}, "pw_gain_bins": {}, "head": {}}
    for x, z in tf.items():
        if x == "fp":
            continue
        fd = z["first_div"]
        rec["first_div"][x] = {"median": float(np.median(fd[fd >= 0])) if (fd >= 0).any() else None,
                               "q25_q75": np.quantile(fd[fd >= 0], [.25, .75]).tolist() if (fd >= 0).any() else None,
                               "never": int((fd < 0).sum())}
        kl, v = z["kl"].astype(np.float64), z["valid"]
        rec["kl_bins"][x] = {f"{s}-{e}": float(np.nanmean(np.where(v[:, s:e], kl[:, s:e], np.nan))) for s, e in BINS}
        e = z["err"]                                                   # [n, CK, L, H]
        rec["head"][x] = {f"ck{c}": float(np.nanmean(e[:, j])) for j, c in enumerate(z["CK"])}

    def item_bins(x):
        kl, v = tf[x]["kl"].astype(np.float64), tf[x]["valid"]
        return np.stack([np.nanmean(np.where(v[:, s:e], kl[:, s:e], np.nan), 1) for s, e in BINS], 1)   # [n, nb]
    for hi, lo in [("gga+pw-rtn", "gga-rtn"), ("gga+pw-weyl", "gga-weyl"), ("gga-weyl", "gga-rtn")]:
        if hi not in tf or lo not in tf:
            continue
        gain = item_bins(lo) - item_bins(hi)                          # KL reduction per item and bin
        ok = ~np.isnan(gain).all(1)                                    # items with >= 1 valid bin (short ones: early bins)
        g = gain[ok]; base = item_bins(lo)[ok]; n = len(g)
        share = lambda gg: np.nanmean(gg, 0)[0] / np.nanmean(gg, 0).sum()   # early (first bin) share of the reduction
        rel = lambda gg, bb=None: np.nanmean(gg, 0) / np.nanmean(base if bb is None else bb, 0)   # relative per bin
        draws = [rng.integers(0, n, n) for _ in range(2000)]
        bs = np.array([share(g[d]) for d in draws])
        relb = np.array([rel(g[d], base[d]) for d in draws])
        early_late = relb[:, 0] - relb[:, -1]
        se = early_late.std(); se300 = se * math.sqrt(n / a.n300)
        rec["pw_gain_bins"][f"{hi} vs {lo}"] = {
            "n_items": int(n), "n_items_by_bin": (~np.isnan(g)).sum(0).tolist(), "gain_by_bin": np.nanmean(g, 0).tolist(), "rel_gain_by_bin": rel(g).tolist(),
            "early_share": float(share(g)), "early_share_ci": np.quantile(bs, [.025, .975]).tolist(),
            "uniform_share_by_width": BINS[0][1] / BINS[-1][1],
            "rel_early_minus_late": float(rel(g)[0] - rel(g)[-1]), "se_100": float(se), "se_at_300": float(se300),
            "z_at_300": float((rel(g)[0] - rel(g)[-1]) / se300) if se300 > 0 else None}
        # per head: error reduction vs time constant (Spearman over heads; bootstrap over items)
        eh, el = tf[hi]["err"], tf[lo]["err"]                           # [n, CK, L, H]
        lt = np.log(tau).ravel()

        def rho(idx):
            r = np.log(np.nanmean(el[idx], 0) / np.nanmean(eh[idx], 0))   # [CK, L, H] log error ratio (>0: hi better)
            out = []
            for j in range(r.shape[0]):
                rr = r[j].ravel(); m = np.isfinite(rr) & np.isfinite(lt)
                ra, rb = np.argsort(np.argsort(rr[m])), np.argsort(np.argsort(lt[m]))
                out.append(float(np.corrcoef(ra, rb)[0, 1]))
            return out
        full = rho(np.arange(eh.shape[0]))
        bsr = np.array([rho(rng.integers(0, eh.shape[0], eh.shape[0])) for _ in range(300)])
        rec["head"][f"{hi} vs {lo}"] = {"spearman_logratio_vs_logtau_by_ck": full,
                                        "se_100": bsr.std(0).tolist(),
                                        "se_at_300": (bsr.std(0) * math.sqrt(eh.shape[0] / a.n300)).tolist(),
                                        "ck": tf[hi]["CK"].tolist(),
                                        "mean_log_ratio_by_ck": np.nanmean(np.log(np.nanmean(el, 0) / np.nanmean(eh, 0)), (1, 2)).tolist()}
    rec["tau_quantiles"] = np.quantile(tau, [0, .1, .5, .9, 1]).tolist()
    res["recency"] = rec
if a.heplus:
    he = {}
    for f in sorted(glob.glob(f"{a.heplus}/*.graded.jsonl")):
        g = [json.loads(l) for l in open(f)]
        g = [x for x in g if x["task_id"] != "HumanEval/130"]       # canonical times out in our grader
        he[os.path.basename(f).split(".graded")[0]] = {"n": len(g), "pass_rate": float(np.mean([x["pass"] for x in g])),
                                                     "cap_rate": float(np.mean([x["hit_cap"] for x in g])),
                                                     "mean_tokens": float(np.mean([x["n_tokens"] for x in g]))}
    res["heplus"] = he
# per_unit rows (feasibility: no predictions; by cap)
with open(f"{a.dir}/per_unit.jsonl", "w") as f:
    for c in caps:
        for x in arms:
            for i in ids:
                s = out[c][x][i]
                for met, val in (("acc", float(s["correct"])), ("cap", float(s["hit_cap"])), ("tokens", float(s["n_tokens"]))):
                    f.write(json.dumps({"metric": met, "group": x, "unit": f"{c}:{i}", "value": val, "by": {"cap": c}}) + "\n")
json.dump(res, open(f"{a.dir}/metrics.json", "w"), indent=1, default=float)
L = ["| cap | arm | acc | cap rate | mean tokens | failure types |", "|---|---|---|---|---|---|"]
for k, v in res["per_arm"].items():
    c, x = k.split("|")
    L.append(f"| {c} | {x} | {v['acc']:.3f} | {v['cap_rate']:.3f} | {v['mean_tokens']:.0f} | {v['ftypes']} |")
L += ["", "| cap | pair | diff | only hi / only lo | SE(100) | z at 300 |", "|---|---|---|---|---|---|"]
for k, v in res["pairs"].items():
    c, pr = k.split("|")
    L.append(f"| {c} | {pr} | {v['diff']:+.3f} | {v['only_hi']} / {v['only_lo']} | {v['se']:.3f} | {v['z_at_300']:.2f} |")
open(f"{a.dir}/table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(json.dumps(res["conditions"], default=float, indent=1))
