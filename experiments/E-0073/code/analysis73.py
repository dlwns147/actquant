"""E-0073 analysis (items 2-4 and the three decision conditions). Reads tf73.py outputs; development data only.

Per closing trace i and option o (reference: fp for decode-path options, fpsf for single-forward weight options):
  s_stop_dlogp   log p_ref(</think> | c) - log p_o(</think> | c)            (drop; + = the option is less ready to stop)
  s_stop_dmargin margin_ref(c) - margin_o(c)   (margin = log p(</think>) - best other log p)
  s_stop_kl      KL(ref || o) at c
  s_ord_dnll     mean over i's donors j of NLL_o - NLL_ref of j's forced token at position c_i
  s_ord_kl       mean over donors of KL(ref || o) at (j, c_i)
  whole_dnll     mean over positions 0..c_i of trace i of NLL_o - NLL_ref
S_x(o) = mean over traces.  Item 2: Spearman across arms of each S with the arm's dev cap rate, partial Spearman
(S_stop | whole_dnll); split-half reliability (Spearman-Brown) over traces.  Item 3: multiple-choice knapsack at one
peak-memory cap (E-0068 memory model, 4B, 16K, batch 1) with S_stop and with S_ord as costs.  Item 4: cost."""
import argparse
import glob
import json
import os
import re
import struct

import numpy as np
from scipy import stats

E67 = "/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/raw"
E64 = "/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/dev_recheck"
METRICS = ("s_stop_dlogp", "s_stop_dmargin", "s_stop_kl", "s_ord_dnll", "s_ord_kl", "whole_dnll")


def load_dir(d):
    """-> {opt: {trace_idx: {metric: value}}}, {opt: wall_s}, {opt: bucket per trace}"""
    per, walls, bk = {}, {}, {}
    files = sorted(glob.glob(f"{d}/*.b*.npz"))
    ref = {}
    for f in files:
        opt, k = re.match(r"(.*)\.b(\d+)\.npz", os.path.basename(f)).groups()
        if opt in ("fp", "fpsf"):
            ref[(opt, int(k))] = np.load(f)
    for f in files:
        opt, k = re.match(r"(.*)\.b(\d+)\.npz", os.path.basename(f)).groups()
        k = int(k)
        if opt in ("fp", "fpsf"):
            continue
        r = ref.get(("fpsf" if opt.startswith("w_") else "fp", k))
        if r is None:
            continue
        x = np.load(f)
        nr, nx = r["nll"].astype(np.float64), x["nll"].astype(np.float64)
        lr, lx = r["lpte"].astype(np.float64), x["lpte"].astype(np.float64)
        mr, mx = r["mte"].astype(np.float64), x["mte"].astype(np.float64)
        kind, row, pos, anc, kl = x["a_kind"], x["a_row"], x["a_pos"], x["a_anchor"], x["a_kl"]
        out = per.setdefault(opt, {})
        for a in np.nonzero(kind == "stop")[0]:
            i, c = int(row[a]), int(pos[a])
            don = np.nonzero((kind == "ord") & (anc == anc[a]))[0]
            dn = [nx[row[b], pos[b]] - nr[row[b], pos[b]] for b in don]
            out[int(anc[a])] = dict(
                s_stop_dlogp=lr[i, c] - lx[i, c], s_stop_dmargin=mr[i, c] - mx[i, c], s_stop_kl=float(kl[a]),
                s_ord_dnll=float(np.mean(dn)) if dn else np.nan,
                s_ord_kl=float(np.mean([kl[b] for b in don])) if dn else np.nan,
                whole_dnll=float((nx[i, :c + 1] - nr[i, :c + 1]).mean()), n_donors=len(dn), c=c, bucket=k,
                lpte_ref=lr[i, c], lpte_opt=lx[i, c], top3_ids=x["top3_ids"][list(np.nonzero(kind == "stop")[0]).index(a)].tolist(),
                top3_lp=x["top3_lp"][list(np.nonzero(kind == "stop")[0]).index(a)].tolist())
        walls[opt] = walls.get(opt, 0.0) + float(x["wall"])
    for k_ in {k for (_, k) in ref}:
        for o in ("fp", "fpsf"):
            if (o, k_) in ref:
                walls[o] = walls.get(o, 0.0) + float(ref[(o, k_)]["wall"])
    return per, walls


def S(per, opt, m, ids=None):
    v = [per[opt][i][m] for i in (ids if ids is not None else per[opt]) if i in per[opt]]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def cap_rates():
    """Dev cap rates (development data: GSM8K TRAIN ids, E-0067 8K run; 4K = finished within 4,096 tokens)."""
    out = {}
    for f in glob.glob(f"{E67}/*.jsonl"):
        arm = os.path.basename(f)[:-6]
        rows = [json.loads(l) for l in open(f)]
        out[arm] = dict(ids=[r["idx"] for r in rows],
                        cap8k={r["idx"]: int(r["hit_cap"]) for r in rows},
                        cap4k={r["idx"]: int(r["hit_cap"] or r["n_tokens"] >= 4096) for r in rows})
    for arm in ("rtn8", "ef8"):
        rows = [json.loads(l) for l in open(f"{E64}/4B_{arm}.jsonl")]
        out[arm] = dict(ids=[r["idx"] for r in rows], cap4k={r["idx"]: int(r["hit_cap"]) for r in rows})
    return out


def pspear(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((rx, ry), (rx, rz), (ry, rz)))
    den = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return float((rxy - rxz * ryz) / den) if den > 0 else np.nan


def split_half(per, opts, m, n, reps=500, seed=73):
    common = sorted(set.intersection(*[set(k for k, v in per[o].items() if np.isfinite(v[m])) for o in opts]))
    if len(common) < n or len(opts) < 3:
        return dict(n_traces=n, available=len(common), sb_mean=None)
    rng = np.random.default_rng(seed)
    sb, rs = [], []
    for _ in range(reps):
        sub = rng.permutation(common)[:n]
        h1, h2 = sub[: n // 2], sub[n // 2:]
        a = [np.mean([per[o][i][m] for i in h1]) for o in opts]
        b = [np.mean([per[o][i][m] for i in h2]) for o in opts]
        r = np.corrcoef(a, b)[0, 1]
        rs.append(r); sb.append(2 * r / (1 + r))
    return dict(n_traces=n, available=len(common), n_options=len(opts), r_half_mean=float(np.mean(rs)),
                sb_mean=float(np.mean(sb)), sb_p05=float(np.quantile(sb, .05)), sb_median=float(np.median(sb)))


# ------------------------------------------------------------------------------------------------ memory / knapsack
def comp_params():
    """Decoder-linear parameter counts per (layer group of 8, class) from the 4B checkpoint headers; other params."""
    d = os.environ["M4B"]
    idx = json.load(open(f"{d}/model.safetensors.index.json"))
    shapes = {}
    for fn in sorted(set(idx["weight_map"].values())):
        with open(os.path.join(d, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        shapes.update({k: v["shape"] for k, v in h.items() if k != "__metadata__"})
    text = {k: s for k, s in shapes.items() if "visual" not in k and "mtp" not in k}
    comp, other = {}, 0
    pat = re.compile(r".*\.layers\.(\d+)\.(self_attn|linear_attn|mlp)\.(\w+)\.weight$")
    for k, s in text.items():
        m = pat.match(k)
        n = int(np.prod(s))
        if m and len(s) == 2 and m.group(3) not in ("in_proj_a", "in_proj_b"):
            cls = {"self_attn": "attn", "linear_attn": "gdn", "mlp": "mlp"}[m.group(2)]
            key = f"w:{int(m.group(1)) // 8}:{cls}"
            comp[key] = comp.get(key, 0) + n
        else:
            other += n
    return comp, other


def menu(pace_bits, T=16384):
    import memory68 as M
    import statecodecs as C
    import torch
    comp, other = comp_params()
    c = M.CFG
    plan = torch.load(os.environ["GGA_PLAN"], map_location="cpu")["plan"]
    items = {}
    for key, n in comp.items():
        items[key] = {"bf16": (n * 2.0, None), "W4": (n * M.w_bytes_per_value(4), f"{key}:4"),
                      "W3": (n * M.w_bytes_per_value(3), f"{key}:3")}
    for i in range(8):
        items[f"kv:{i}"] = {"bf16": (M.kv_bytes_layer(dict(kv="bf16"), c["kv_heads"], c["head_dim"], T), None),
                            "KIVI4": (M.kv_bytes_layer(dict(kv="kivi", kvb=4), c["kv_heads"], c["head_dim"], T), f"kv:{i}:4"),
                            "KIVI2": (M.kv_bytes_layer(dict(kv="kivi", kvb=2), c["kv_heads"], c["head_dim"], T), f"kv:{i}:2")}
    nS = 6 * c["s_heads"] * c["dk"] * c["dv"]
    for g in range(4):
        sub = {k: plan[k] for k in range(6 * g, 6 * g + 6)}
        items[f"st:{g}"] = {"fp32": (nS * 4.0, None), "RTN8": (nS * (1 + 6 / 128), f"st:{g}:rtn8"),
                            "PACE48": (nS * pace_bits / 8, f"st:{g}:pace48"),
                            "GGA+PW": (C.bytes_formula(sub, pw_m=8)["bytes"], f"st:{g}:ggapw")}
    fixed = other * 2.0 + c["n_rec"] * c["conv_dim"] * (c["conv_k"] - 1) * 2
    # the registered cap: E-0068 arm a2 (AWQ+GPTQ W4, KIVI4, S8EF) total at 16K, batch 1, from memory68's formula
    a2 = (sum(comp.values()) * M.w_bytes_per_value(4) + other * 2.0 + c["n_att"] * M.kv_bytes_layer(
        dict(kv="kivi", kvb=4), c["kv_heads"], c["head_dim"], T) + 24 * c["s_heads"] * c["dk"] * c["dv"] *
        M.state_bytes_per_value("s8ef") + c["n_rec"] * c["conv_dim"] * (c["conv_k"] - 1) * 2)
    return items, fixed, a2


def knapsack(items, cost, cap, fixed, unit=1 << 16):
    """Multiple-choice knapsack: min sum cost s.t. fixed + sum bytes <= cap. bytes rounded UP to `unit`."""
    comps = sorted(items)
    W = int((cap - fixed) // unit)
    if W < 0:
        return None
    INF = 1e18
    best = np.full(W + 1, INF); best[0] = 0.0
    choice = []
    for k in comps:
        nb = np.full(W + 1, INF); arg = np.full(W + 1, -1, int)
        opts = list(items[k].items())
        for j, (nm, (b, key)) in enumerate(opts):
            w = int(np.ceil(b / unit))
            cst = cost(key)
            if w > W or not np.isfinite(cst):
                continue
            cand = np.full(W + 1, INF)
            cand[w:] = best[: W + 1 - w] + cst
            m = cand < nb - 1e-15
            nb[m] = cand[m]; arg[m] = j
        best = nb
        choice.append(arg)
    if not np.isfinite(best).any() or best.min() >= INF:
        return None
    w = int(np.argmin(best))
    tot = best[w]
    pick = {}
    for k, arg in zip(reversed(comps), reversed(choice)):
        j = arg[w]
        nm, (b, key) = list(items[k].items())[j]
        pick[k] = nm
        w -= int(np.ceil(b / unit))
    bytes_ = fixed + sum(items[k][pick[k]][0] for k in comps)
    return dict(pick=pick, total_cost=float(tot), bytes=float(bytes_), GiB=bytes_ / 2 ** 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms_dirs", default="")
    ap.add_argument("--comp_dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_unit", required=True)
    ap.add_argument("--outputs", default=None)
    a = ap.parse_args()
    res, pu = {}, []
    # ------------------------------------------------------------------------------------------------ item 2
    per2, walls2 = {}, {}
    for d in [x for x in a.arms_dirs.split(",") if x]:
        p, w = load_dir(d)
        for o, v in p.items():
            per2.setdefault(o, {}).update(v)
        for o, v in w.items():
            walls2[o] = walls2.get(o, 0) + v
    per3, walls3 = load_dir(a.comp_dir) if a.comp_dir else ({}, {})
    for item, per in (("2", per2), ("3", per3)):
        for o, d in per.items():
            for i, v in d.items():
                for m in METRICS:
                    if np.isfinite(v[m]):
                        cls = o.split("_")[0] if item == "3" else "arm"
                        pu.append(dict(metric=m, group=o, unit=f"{item}:{i}", value=float(v[m]),
                                       by=dict(item=item, bucket=int(v["bucket"]), cls=cls)))
    arms = [o for o in per2 if o not in ("fp2",) and not o.startswith("bias") and not o.startswith("st_")
            and not o.startswith("kv_")]
    res["item2"] = {o: {m: S(per2, o, m) for m in METRICS} | {"n_traces": len(per2[o])} for o in per2}
    cr = cap_rates()
    corr = {}
    for label, cap_key, pool in (("8K_100ids", "cap8k", None), ("4K_100ids", "cap4k", None), ("4K_40ids", "cap4k", 40)):
        names = [o for o in arms if o in cr and cap_key in cr[o]]
        if pool:
            ids40 = cr["rtn8"]["ids"]
            names = [o for o in names if all(i in cr[o][cap_key] for i in ids40)]
        else:
            names = [o for o in names if len(cr[o][cap_key]) == 100]
        if len(names) < 3:
            continue
        ids = cr["rtn8"]["ids"] if pool else cr["fp"]["ids"]
        capv = {o: float(np.mean([cr[o][cap_key][i] for i in ids])) for o in names}
        capv["fp"] = float(np.mean([cr["fp"][cap_key][i] for i in ids]))
        rows = {o: dict(cap=capv[o], **{m: S(per2, o, m) for m in METRICS}) for o in names}
        rows["fp"] = dict(cap=capv["fp"], **{m: 0.0 for m in METRICS})
        nm = list(rows)
        cap = [rows[o]["cap"] for o in nm]
        c = {"arms": nm, "cap": dict(zip(nm, cap))}
        for m in METRICS:
            c[f"spearman_{m}"] = float(stats.spearmanr([rows[o][m] for o in nm], cap)[0])
            c[f"spearman_{m}_no_fp"] = float(stats.spearmanr([rows[o][m] for o in nm if o != "fp"],
                                                              [rows[o]["cap"] for o in nm if o != "fp"])[0])
        c["partial_stop_given_whole"] = pspear([rows[o]["s_stop_dlogp"] for o in nm], cap,
                                               [rows[o]["whole_dnll"] for o in nm])
        c["partial_whole_given_stop"] = pspear([rows[o]["whole_dnll"] for o in nm], cap,
                                               [rows[o]["s_stop_dlogp"] for o in nm])
        corr[label] = c
    res["item2_corr"] = corr
    rel = {}
    a2opts = [o for o in arms if o != "fp"]
    for m in ("s_stop_dlogp", "s_stop_dmargin", "whole_dnll", "s_ord_dnll"):
        rel[m] = [split_half(per2, a2opts, m, n) for n in (64, max([len(per2[o]) for o in a2opts] or [0]))] if a2opts else []
    res["item2_reliability"] = rel
    sanity = {}
    for o in per2:
        if o == "fp2" or o.startswith("bias") or o.startswith("st_none"):
            sanity[o] = {m: S(per2, o, m) for m in METRICS} | {
                "max_abs_dlogp": float(max(abs(v["s_stop_dlogp"]) for v in per2[o].values()))}
    res["sanity"] = sanity
    # ------------------------------------------------------------------------------------------------ item 3
    if per3:
        c3 = [o for o in per3 if o.startswith(("st_", "kv_", "w_")) and not o.startswith("st_none")]
        res["item3"] = {o: {m: S(per3, o, m) for m in METRICS} | {"n_traces": len(per3[o]), "wall_s": walls3.get(o)}
                        for o in c3}
        res["item3_reliability"] = {m: split_half(per3, c3, m, max(len(per3[o]) for o in c3))
                                    for m in ("s_stop_dlogp", "s_ord_dnll", "s_stop_kl", "s_ord_kl")}
        res["item3_reliability_by_class"] = {
            cls: {m: split_half(per3, [o for o in c3 if o.startswith(cls)], m,
                                max(len(per3[o]) for o in c3 if o.startswith(cls)))
                  for m in ("s_stop_dlogp", "s_ord_dnll")} for cls in ("st_", "kv_", "w_") if any(o.startswith(cls) for o in c3)}
        pb = float(json.load(open(f"{a.comp_dir}/pace_report.json"))["resident_bits_per_value"])
        items, fixed, a2cap = menu(pb)
        lo = fixed + sum(min(b for b, _ in v.values()) for v in items.values())
        hi = fixed + sum(max(b for b, _ in v.values()) for v in items.values())
        ks = {}
        for label, cap in [("a2_16K_b1 (registered)", a2cap)] + [(f"frac{f:.2f}", lo + f * (hi - lo))
                                                                  for f in (0.1, 0.25, 0.5, 0.75)]:
            row = {"cap_GiB": cap / 2 ** 30}
            for pairs in (("s_stop_dlogp", "s_ord_dnll"), ("s_stop_kl", "s_ord_kl")):
                picks = {}
                for m in pairs:
                    def cost(key, m=m):
                        if key is None:
                            return 0.0
                        o = key.replace(":", "_")
                        return res["item3"].get(o, {}).get(m, np.nan)
                    picks[m] = knapsack(items, cost, cap, fixed)
                p1, p2 = picks[pairs[0]], picks[pairs[1]]
                diff = None if (p1 is None or p2 is None) else {k: (p1["pick"][k], p2["pick"][k]) for k in p1["pick"]
                                                                if p1["pick"][k] != p2["pick"][k]}
                row[f"{pairs[0]}_vs_{pairs[1]}"] = dict(picks=picks, differ=None if diff is None else bool(diff),
                                                        diff=diff)
            ks[label] = row
        res["item3_knapsack"] = ks
        res["memory_menu"] = {k: {nm: b / 2 ** 20 for nm, (b, _) in v.items()} for k, v in items.items()}
        res["memory_fixed_MiB"] = fixed / 2 ** 20
        res["memory_bounds_GiB"] = [lo / 2 ** 30, hi / 2 ** 30]
    # ------------------------------------------------------------------------------------------------ item 4 cost
    res["walls_item2_s"] = walls2
    res["walls_item3_s"] = walls3
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    with open(a.per_unit, "w") as f:
        for r in pu:
            f.write(json.dumps(r) + "\n")
    if a.outputs:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
        with open(a.outputs, "w") as f:
            for item, per, dirs in (("2", per2, a.arms_dirs), ("3", per3, a.comp_dir)):
                for o, d in per.items():
                    for i, v in d.items():
                        f.write(json.dumps(dict(item=item, option=o, trace=i, bucket=v["bucket"], c=v["c"],
                                                n_tokens_to_close=v["c"] + 1, n_donors=v["n_donors"],
                                                lpte_ref_at_c=v["lpte_ref"], lpte_opt_at_c=v["lpte_opt"],
                                                top3_at_c=[[tok.decode([t]), round(l, 4)] for t, l in
                                                           zip(v["top3_ids"], v["top3_lp"])],
                                                **{m: v[m] for m in METRICS},
                                                arrays=f"{dirs} <option>.b{v['bucket']}.npz (nll, lpte, mte per position)"),
                                           default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("sanity", "item2_corr") if k in res}, default=float)[:3000])


if __name__ == "__main__":
    main()
