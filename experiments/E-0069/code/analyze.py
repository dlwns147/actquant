"""E-0069 analysis: raw batch*.npz -> per_unit.jsonl, metrics.json, outputs.jsonl, analysis.md, curve.csv.

usage: python code/analyze.py <raw dir> <out dir>
Excess NLL of stream A at decode step i = nll_A[i] - nll_fp[i] (nats, paired per document).
Half-lives (prereg item 1): from the FP stream's decode gates of layer 0, per head h: gbar_h = mean log-gate over
docs and steps, hl_h = ln 2 / -gbar_h tokens. Windows after release are given in units of a reference half-life
(the slowest layer-0 head = 'hmax', primary, and the median head = 'hmed'): k in {1, 5, 20, 100} -> post-release
steps [k*h, 2k*h) (at least 16 steps wide), plus 'ge20' = [20h, end) and fixed windows; clipped to the 1024 decode
steps after release; a window that starts past them is reported as not measurable.
Addition (not in the prereg): effective half-lives from the propagated RTN error E of run69.ErrTrack (gate + delta-rule
erasure): per doc and head the first step with ||E_t|| <= ||E_0|| / 2, median over docs; refs 'emed' / 'emax' (median /
slowest layer-0 head), used for the same windows when finite.
Fractions (item 3) in a post window W: removed = 1 - E_kvswap / E_l0q4, carried = E_recip / E_l0q4 (ratio of means
over docs), paired bootstrap over documents (10000), n for a +/-t half-width = ceil(64 (hw / t)^2).
"""
import glob
import json
import math
import os
import sys

import numpy as np

TR, S = 1024, 2048
PERT = ["l0q4", "l12q4", "l20q4", "l0q6"]
SPL = ["kvswap", "recip"]
FIXED = {"pre_all": (-TR, 0), "pre_last256": (-256, 0), "post_0_16": (0, 16), "post_16_64": (16, 64),
         "post_64_256": (64, 256), "post_256_1024": (256, 1024)}
rng = np.random.default_rng(0)


def load(raw):
    fs = sorted(glob.glob(os.path.join(raw, "batch*.npz")), key=lambda f: int(f.split("batch")[-1][:-4]))
    zs = [np.load(f) for f in fs]
    keys = set(zs[0].files)
    for z in zs[1:]:
        keys &= set(z.files)
    out = {k: np.concatenate([z[k] for z in zs]) for k in keys if k != "A_log0"}
    out["docs"] = np.concatenate([z["docs"] for z in zs])
    for k in set(zs[0].files) - keys:                 # no-op splices: first batch only (rows = its leading docs)
        out[k] = np.concatenate([z[k] for z in zs if k in z.files])
    return out


def half_lives(D):
    g = D["gmean.0"]                                # [n, H]
    gbar = g.mean(0)
    hl = math.log(2) / -gbar
    per_doc = math.log(2) / -g
    return hl, per_doc


def eff_half_lives(D, layer):
    """Steps until ||E_t|| <= ||E_0|| / 2 per doc and head (inf if never within the S steps); median over docs."""
    e = D[f"enorm.{layer}"]                              # [S, n, H]
    below = e <= 0.5 * e[:1]
    first = np.where(below.any(0), below.argmax(0), np.inf)   # [n, H]
    return np.median(first, 0), first


def windows(h_ref):
    w = dict(FIXED)
    for k in (1, 5, 20, 100):
        a = int(round(k * h_ref)); b = max(int(round(2 * k * h_ref)), a + 16)
        w[f"hl{k}"] = (a, b)
    w["ge20"] = (int(round(20 * h_ref)), TR)
    return w


def wmean(x, w):
    """x [n, S] per-step values; w = (a, b) relative to release; returns [n] (nan if not measurable)."""
    a, b = TR + w[0], min(TR + w[1], S)
    if a >= S or a >= b:
        return np.full(x.shape[0], np.nan)
    return np.nanmean(x[:, a:b], 1)


def ci(v):
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return dict(n=n)
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(n))
    bs = rng.choice(v, (10000, n)).mean(1)
    return dict(n=n, mean=m, se=se, lo95=m - 1.96 * se, hi95=m + 1.96 * se,
                boot_lo=float(np.quantile(bs, .025)), boot_hi=float(np.quantile(bs, .975)),
                n_neg=int((v < 0).sum()))


def frac_ci(ep, ek, er):
    """ep, ek, er [n] per-doc window excess of l0q4, kvswap, recip."""
    ok = np.isfinite(ep) & np.isfinite(ek) & np.isfinite(er)
    ep, ek, er = ep[ok], ek[ok], er[ok]
    n = len(ep)
    if n < 2:
        return {}
    i = rng.integers(0, n, (10000, n))
    P, K, R = ep[i].mean(1), ek[i].mean(1), er[i].mean(1)
    out = {}
    for name, pt, bs in (("removed", 1 - ek.mean() / ep.mean(), 1 - K / P), ("carried", er.mean() / ep.mean(), R / P),
                         ("sum_removed_minus_carried", (1 - ek.mean() / ep.mean()) - er.mean() / ep.mean(),
                          (1 - K / P) - R / P)):
        lo, hi = np.quantile(bs, [.025, .975])
        hw = (hi - lo) / 2
        out[name] = dict(value=float(pt), lo=float(lo), hi=float(hi), halfwidth=float(hw), n=n,
                         n_for_012=int(math.ceil(n * (hw / .12) ** 2)), n_for_015=int(math.ceil(n * (hw / .15) ** 2)))
    return out


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    D = load(raw)
    run = json.load(open(os.path.join(raw, "run.json")))
    meta = {m["doc"]: m for m in run["docs"]}
    docs = list(D["docs"])
    src = np.array([meta[d]["source"] for d in docs])
    n = len(docs)
    hl, hl_doc = half_lives(D)
    hmax, hmed = float(hl.max()), float(np.median(hl))
    M = dict(n_docs=n, half_lives_l0=dict(per_head=[float(x) for x in hl], max=hmax, median=hmed, min=float(hl.min())),
             half_lives_all_gdn={k.split(".")[1]: dict(max=float((math.log(2) / -D[k].mean(0)).max()),
                                                       median=float(np.median(math.log(2) / -D[k].mean(0))))
                                 for k in D if k.startswith("gmean.")})
    eff = {}
    for k in sorted((k for k in D if k.startswith("enorm.")), key=lambda k: int(k.split(".")[1])):
        l = int(k.split(".")[1])
        med, first = eff_half_lives(D, l)
        e = D[k]
        eff[l] = dict(per_head=[float(x) for x in med], median=float(np.median(med)), max=float(med.max()),
                      n_censored_heads=int(np.isinf(med).sum()),
                      norm_ratio_at=dict(**{str(t): float(np.median(e[t] / e[0])) for t in (16, 64, 256, 1024, S - 1)}))
    M["eff_half_lives"] = eff
    REFS = [("hmax", hmax), ("hmed", hmed)]
    if 0 in eff:
        REFS += [("emed", eff[0]["median"]), ("emax", eff[0]["max"])]
        fin = [x for l in eff for x in eff[l]["per_head"] if np.isfinite(x)]
        M["eff_half_life_all_layers_max_finite"] = max(fin) if fin else None
    REFS = [(r, h) for r, h in REFS if np.isfinite(h)]
    M["refs"] = dict(REFS)
    fp = D["fp.nll"]
    ex = {a: D[f"{a}.nll"] - fp for a in PERT + SPL if f"{a}.nll" in D}
    flips = {a: (D[f"{a}.argmax"] != D["fp.argmax"]).astype(float) for a in ex}
    for a in SPL:
        flips[a][:, :TR] = np.nan
    # no-op splice checks
    M["noop"] = {}
    for nm, ref in (("noop_fp", "fp"), ("noop_l0q4", "l0q4")):
        if f"{nm}.nll" in D:
            k = len(D[f"{nm}.nll"])
            a, b = D[f"{nm}.nll"][:, TR:], D[f"{ref}.nll"][:k, TR:]
            M["noop"][nm] = dict(docs=k, identical=bool(np.array_equal(a, b)), max_abs_diff=float(np.abs(a - b).max()))
    M["step0_excess_l0q4_maxabs"] = float(np.abs(ex["l0q4"][:, 0]).max())
    M["fp_nll_mean"] = float(np.nanmean(fp))
    per_unit, tab = [], {}
    for ref_name, h in REFS:
        W = windows(h)
        M[f"windows_{ref_name}"] = {k: list(v) for k, v in W.items()}
        for a in ex:
            for wn, w in W.items():
                if ref_name != "hmax" and wn in FIXED:
                    continue
                v = wmean(ex[a], w)
                key = wn if wn in FIXED else f"{wn}_{ref_name}"
                if ref_name == "hmax" or wn not in FIXED:
                    tab[(a, key)] = dict(all=ci(v), **{s: ci(v[src == s]) for s in sorted(set(src))},
                                         flip=float(np.nanmean(wmean(flips[a], w))) if np.isfinite(v).any() else None)
                    if np.isfinite(v).all():
                        for j, d in enumerate(docs):
                            per_unit.append(dict(metric=f"excess_nll_{key}", group=a, unit=d, value=float(v[j]),
                                                 by=dict(source=src[j])))
    M["excess"] = {f"{a}|{k}": v for (a, k), v in tab.items()}
    # fractions (item 3)
    M["fractions"] = {}
    for ref_name, h in REFS:
        W = windows(h)
        for wn in ("ge20", "hl20", "hl5", "post_64_256", "post_256_1024", "post_0_16"):
            if ref_name != "hmax" and wn in FIXED:
                continue
            key = wn if wn in FIXED else f"{wn}_{ref_name}"
            e = [wmean(ex[a], W[wn]) for a in ("l0q4", "kvswap", "recip")]
            if not np.isfinite(e[0]).any():
                M["fractions"][key] = "not measurable"
                continue
            M["fractions"][key] = dict(all=frac_ci(*e),
                                       **{s: frac_ci(*[x[src == s] for x in e]) for s in sorted(set(src))})
    # cost
    tm = run["timing"]
    per = {}
    for t in tm:
        per.setdefault(t["stream"], []).append(t["sec"] / t["B"])
    M["cost"] = dict(gpu=run["gpu"], max_mem_gb=run["max_mem_gb"], batches=[t for t in tm],
                     sec_per_doc={k: float(np.mean(v)) for k, v in per.items()},
                     total_sec=float(sum(t["sec"] for t in tm)))
    with open(os.path.join(out, "per_unit.jsonl"), "w") as f:
        for r in per_unit:
            f.write(json.dumps(r) + "\n")
    json.dump(M, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    # per-step curve (mean excess, all docs)
    with open(os.path.join(out, "curve.csv"), "w") as f:
        f.write("step," + ",".join(ex) + "\n")
        for i in range(S):
            f.write(f"{i}," + ",".join(f"{np.nanmean(ex[a][:, i]):.5f}" for a in ex) + "\n")
    # outputs.jsonl: per doc and stream (rule 10b)
    with open(os.path.join(out, "outputs.jsonl"), "w") as f:
        for j, d in enumerate(docs):
            for a in ["fp"] + list(ex):
                nll = D[f"{a}.nll"][j]
                r = dict(doc=d, source=src[j], stream=a, n_tokens=int(np.isfinite(nll).sum()),
                         nll_mean_pre=float(np.nanmean(nll[:TR])) if a not in SPL else None,
                         nll_mean_post=float(np.nanmean(nll[TR:])),
                         margin_mean_post=float(np.nanmean(D[f"{a}.margin"][j, TR:].astype(float))),
                         arrays=os.path.relpath(raw, out) + f" ({a}.nll/.margin/.argmax, row of doc {d})")
                if a != "fp":
                    e = ex[a][j]
                    r.update(excess_pre=None if a in SPL else float(np.nanmean(e[:TR])),
                             excess_post=float(np.nanmean(e[TR:])),
                             argmax_flips_pre=None if a in SPL else int(np.nansum(flips[a][j, :TR])),
                             argmax_flips_post=int(np.nansum(flips[a][j, TR:])),
                             max_excess_step=int(np.nanargmax(e)), max_excess=float(np.nanmax(e)))
                f.write(json.dumps(r) + "\n")
    print(json.dumps(dict(n=n, hl=M["half_lives_l0"], eff0=eff.get(0), refs=M["refs"], noop=M["noop"], step0=M["step0_excess_l0q4_maxabs"]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
