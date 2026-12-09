"""E-0070 aggregate: raw streams -> per-document window excess, T / R / F_rm / F_car per source and window with the
registered paired bootstrap, pricing and carrier labels, claim verdict; per_unit.jsonl, metrics.json, outputs.jsonl.

usage: python code/aggregate.py --raw 4b=<dir> [--raw 2b=<dir>] --clock results/clock.json --out <dir>
                                [--docs <ids .pt for examples>] [--sources pg19,freelaw]
Registered (prereg 'Primary metric and rule'):
  E_x (per doc) = mean over post-release steps W of nll_x - nll_fp; W in units of the model's clock h:
  W20_40 = [20h, 40h) primary; W2_5, W5_10, W10_20 secondary (bounds round(k h), relative to T_r).
  Per source s: T = mean E_pert; R = mean E_pert - mean E_kvswap; F_rm = 1 - mean E_kvswap / mean E_pert;
  F_car = mean E_recip / mean E_pert. Paired bootstrap over documents within source: 10,000 resamples,
  numpy default_rng(70001) (a fresh generator for every model / family / window / source), percentile 2.5 / 97.5,
  ratios per resample.
  Pricing (ONLY at W20_40, where tau applies): PRICE = T lo > tau and R lo > tau; NO-PRICE = T hi < tau or R hi < tau;
  else UNRESOLVED. tau = 0.002. NO-TAIL = T hi < tau, also only at W20_40. Other windows: pricing / no_tail None.
  Carrier (every window, only when T lo > 0): DOMINANT-KV = F_rm lo >= .5 and F_car lo >= .3; RECURRENT = F_rm hi < .25
  and F_car hi < .25; REDUNDANT = F_rm hi < .25 and F_car lo >= .3; else MIXED. T lo <= 0: no carrier label and the
  fractions F_rm / F_car are omitted; the paired removal R and the reciprocal mean E_recip (C) are reported in
  nats/token with intervals.
  Claim (4B, W20_40, family pert): WIN = PRICE and DOMINANT-KV on both sources; KILL = NO-PRICE on both; else HOLD.
  The same claim rule is reported (never deciding) at W20_40 for the 2B level and the wpert family.
  Revival flag (W5_10, from the KILL row of the decision table): 1 iff on BOTH sources T lo > 0 and carrier DOMINANT-KV
  (no pricing floor). Computed directly from the two sources' W5_10 T intervals and carrier labels.
Sanity gate (launch_2 issue 2; runs BEFORE anything is written): for every model, the no-op splices noop_fp and
  noop_pert must exist and, for EVERY tested document, have finite NLLs identical (bit for bit) to the reference stream
  over the FULL no-op window [T_r, T_r + noop_steps) (noop_steps from run.json); the reference must be finite there too;
  fp must be identical across the main / w processes (when two are given); the step-0 excess of pert must be 0 (wpert's
  is reported only: its W3 linears act at step 0);
  every window mean must be over finite steps only. With --expect_n / --expect_streams also the document count and the
  stream set. If any check fails: per_unit.jsonl / metrics.json / outputs.jsonl are NOT written (stale copies in --out
  are removed at the start), <out>/sanity_failed.json lists the failures, exit code 2.
Per-unit decision flags (score.py rows): verdict_win_flag / verdict_kill_flag, group 'all', one line per 4B panel
document, value = the claim's flag (1 / 0), by {model, source}.
"""
import argparse
import glob
import json
import math
import os

import numpy as np

TAU = 0.002
TR = 1024
NBOOT, BSEED = 10000, 70001
FAMILIES = {"pert": ("pert", "kvswap", "recip"), "wpert": ("wpert", "wkvswap", "wrecip")}
WINDOWS = ("W20_40", "W2_5", "W5_10", "W10_20")


def load1(raw):
    fs = sorted(glob.glob(os.path.join(raw, "batch*.npz")), key=lambda f: int(f.split("batch")[-1][:-4]))
    zs = [np.load(f) for f in fs]
    keys = set().union(*[set(z.files) for z in zs])
    out = {}
    for k in keys:
        out[k] = np.concatenate([z[k] for z in zs if k in z.files])    # noop_*: first batch only (its leading rows)
    out["docs"] = np.concatenate([z["docs"] for z in zs])
    return out, json.load(open(os.path.join(raw, "run.json")))


def load(raws):
    """raws = 'dirA+dirB' (the main and w processes of one model): merged; their fp streams must be identical."""
    parts = [load1(r) for r in raws.split("+")]
    D, run = dict(parts[0][0]), dict(parts[0][1])
    run["timing"] = list(run["timing"])
    D["_fp_equal_across_processes"] = None
    for d2, r2 in parts[1:]:
        assert list(d2["docs"]) == list(D["docs"]) and r2["S"] == run["S"], "processes ran different documents / horizons"
        D["_fp_equal_across_processes"] = bool(np.array_equal(d2["fp.nll"], D["fp.nll"], equal_nan=True)
                                               and np.array_equal(d2["fp.argmax"], D["fp.argmax"]))
        for k, v in d2.items():
            if k not in D:
                D[k] = v
        run["timing"] += [dict(t, stream=t["stream"] + ("" if t["stream"] != "fp" else "(dup)")) for t in r2["timing"]]
        run["max_mem_gb"] = max(run["max_mem_gb"], r2["max_mem_gb"])
    return D, run


def boot_stats(ep, ek, er, seed=BSEED):
    """ep, ek, er [n] per-doc E of the perturbed stream, its kvswap and its recip (paired)."""
    n = len(ep)
    pt = dict(T=ep.mean(), K=ek.mean(), C=er.mean())
    pt.update(R=pt["T"] - pt["K"], F_rm=1 - pt["K"] / pt["T"], F_car=pt["C"] / pt["T"])
    out = dict(n=int(n))
    if n < 2:
        for k, v in pt.items():
            out[k] = dict(value=float(v), lo=None, hi=None)
        return out
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, (NBOOT, n))
    T, K, C = ep[i].mean(1), ek[i].mean(1), er[i].mean(1)
    bs = dict(T=T, K=K, C=C, R=T - K, F_rm=1 - K / T, F_car=C / T)
    for k, v in pt.items():
        lo, hi = np.quantile(bs[k], [.025, .975])
        out[k] = dict(value=float(v), lo=float(lo), hi=float(hi))
    out["n_neg_pert"] = int((ep < 0).sum())
    return out


def labels(st, priced=True):
    """priced: the window is W20_40 (tau and the pricing label apply); otherwise pricing / no_tail are None."""
    T, R = st["T"], st["R"]
    if T["lo"] is None:
        return dict(pricing="UNRESOLVED" if priced else None, carrier=None, no_tail=None)
    if not priced:
        pricing = None
    elif T["lo"] > TAU and R["lo"] > TAU:
        pricing = "PRICE"
    elif T["hi"] < TAU or R["hi"] < TAU:
        pricing = "NO-PRICE"
    else:
        pricing = "UNRESOLVED"
    if T["lo"] > 0:
        Fr, Fc = st["F_rm"], st["F_car"]
        if Fr["lo"] >= .5 and Fc["lo"] >= .3:
            carrier = "DOMINANT-KV"
        elif Fr["hi"] < .25 and Fc["hi"] < .25:
            carrier = "RECURRENT"
        elif Fr["hi"] < .25 and Fc["lo"] >= .3:
            carrier = "REDUNDANT"
        else:
            carrier = "MIXED"
    else:
        carrier = None             # report R and E_recip in nats (st['R'], st['C']); fractions omitted (strip_fractions)
    return dict(pricing=pricing, carrier=carrier, no_tail=bool(T["hi"] < TAU) if priced else None)


def strip_fractions(st):
    """prereg rev 6: when T lo <= 0 (or no interval), the fractions are not reported; R and the reciprocal excess C are
    the reported estimands (nats/token, with intervals)."""
    if st["T"]["lo"] is None or st["T"]["lo"] <= 0:
        st.pop("F_rm", None)
        st.pop("F_car", None)
        st["fractions_omitted"] = "T lo95 <= 0: R (paired removal) and C (mean reciprocal excess) in nats/token"
    return st


def revival(lab, T):
    """W5_10 revival flag: T lo95 > 0 AND DOMINANT-KV on both registered sources. lab {source: labels}, T {source: T}."""
    srcs = ("pg19", "freelaw")
    per = {s: dict(T_lo=T[s]["lo"] if s in T else None, carrier=lab[s]["carrier"] if s in lab else None) for s in srcs}
    flag = all(per[s]["T_lo"] is not None and per[s]["T_lo"] > 0 and per[s]["carrier"] == "DOMINANT-KV" for s in srcs)
    return dict(flag=int(flag), per_source=per)


def claim(lab):
    """lab {source: labels} for the two registered sources, at W20_40 (the only priced window)."""
    srcs = ("pg19", "freelaw")
    if not all(s in lab for s in srcs):
        return dict(verdict="HOLD", reason="a registered source is missing", win=0, kill=0)
    win = all(lab[s]["pricing"] == "PRICE" and lab[s]["carrier"] == "DOMINANT-KV" for s in srcs)
    kill = all(lab[s]["pricing"] == "NO-PRICE" for s in srcs)
    v = "WIN" if win else "KILL" if kill else "HOLD"
    note = None
    if v == "HOLD" and all(lab[s]["pricing"] == "PRICE" for s in srcs):
        note = "priceable but not dominant"
    return dict(verdict=v, win=int(win), kill=int(kill), note=note,
                per_source={s: lab[s] for s in srcs})


def win_bounds(h, k1, k2):
    return int(round(k1 * h)), int(round(k2 * h))


def wmean(x, a, b):
    seg = x[:, TR + a:TR + b]
    assert np.isfinite(seg).all(), f"non-finite excess NLL inside window [{a}, {b})"
    return seg.mean(1)


def noop_check(D, nm, ref, ns):
    """Full-window no-op check: every tested document, every step of [T_r, T_r + ns): both finite and identical."""
    x = D[f"{nm}.nll"]
    k = len(x)
    xw, yw = x[:, TR:TR + ns], D[f"{ref}.nll"][:k, TR:TR + ns]
    fin_x, fin_y = np.isfinite(xw), np.isfinite(yw)
    same = bool(xw.shape == (k, ns) and fin_x.all() and fin_y.all() and np.array_equal(xw, yw))
    am_same = bool(np.array_equal(D[f"{nm}.argmax"][:, TR:TR + ns], D[f"{ref}.argmax"][:k, TR:TR + ns]))
    d = np.abs(xw - yw)
    return dict(docs=int(k), window=[TR, TR + ns], steps=int(ns), nonfinite_noop=int((~fin_x).sum()),
                nonfinite_ref=int((~fin_y).sum()), identical=bool(same and am_same and k > 0), argmax_identical=am_same,
                max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="append", required=True, help="<model>=<raw dir>")
    ap.add_argument("--clock", required=True)
    ap.add_argument("--panel", default="", help="panel.json (source of every doc); default: from run.json meta")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default="", help="ids .pt for quoted examples (optional)")
    ap.add_argument("--expect_n", type=int, default=0, help="required n_docs per model (0 = not checked)")
    ap.add_argument("--expect_streams", default="", help="comma list: required stream set per model")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("per_unit.jsonl", "metrics.json", "outputs.jsonl", "sanity_failed.json"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))          # no stale verdict rows survive a failed gate
    clock = json.load(open(a.clock))
    KS = {"W20_40": (20, 40), "W2_5": (2, 5), "W5_10": (5, 10), "W10_20": (10, 20)}
    M = dict(tau=TAU, nboot=NBOOT, boot_seed=BSEED, models={})
    per_unit, outputs = [], []
    examples = {}
    for spec in a.raw:
        m, raw = spec.split("=", 1)
        D, run = load(raw)
        h = clock[m]["h"]
        docs = [str(x) for x in D["docs"]]
        meta = {x["doc"]: x for x in run["docs"]}
        src = np.array([meta[d]["source"] for d in docs])
        S = run["S"]
        W = {k: win_bounds(h, *v) for k, v in KS.items()}
        for k, (lo, hi) in W.items():
            assert TR + hi <= S - 1, f"{m}: window {k} {lo, hi} reaches the target-less final step S-1={S - 1}"
        fp = D["fp.nll"]
        streams = [s for s in ("pert", "kvswap", "recip", "wpert", "wkvswap", "wrecip") if f"{s}.nll" in D]
        ex = {s: D[f"{s}.nll"] - fp for s in streams}
        flips = {s: (D[f"{s}.argmax"] != D["fp.argmax"]).astype(float) for s in streams}
        MM = dict(h=h, S=S, windows=W, n_docs=len(docs), sources={s: int((src == s).sum()) for s in sorted(set(src))},
                  streams=streams, gpu=run["gpu"], max_mem_gb=run["max_mem_gb"], batch=run.get("batch"))
        # sanity
        san, fails = {}, []
        ns = int(run["noop_steps"])
        for nm, ref in (("noop_fp", "fp"), ("noop_pert", "pert")):
            if f"{nm}.nll" not in D or ref not in ("fp",) + tuple(streams):
                fails.append(f"{m}: {nm} missing")
                continue
            san[nm] = noop_check(D, nm, ref, ns)
            if not san[nm]["identical"]:
                fails.append(f"{m}: {nm} not finite+identical over [{TR}, {TR + ns}): {san[nm]}")
        san["fp_equal_across_processes"] = D["_fp_equal_across_processes"]
        if len(raw.split("+")) > 1 and san["fp_equal_across_processes"] is not True:
            fails.append(f"{m}: fp differs across processes")
        for s in ("pert", "wpert"):
            if s in ex:
                v = ex[s][:, 0]
                san[f"step0_excess_{s}_maxabs"] = float(np.abs(v).max()) if np.isfinite(v).all() else None
                if s == "pert" and san[f"step0_excess_{s}_maxabs"] != 0.0:     # wpert: W3 acts at step 0 (reported)
                    fails.append(f"{m}: step-0 excess of {s} not 0 ({san[f'step0_excess_{s}_maxabs']})")
        san["splice_nan_before_TR"] = bool(np.isnan(D["kvswap.nll"][:, :TR]).all())
        san["final_step_nll_nan"] = bool(np.isnan(fp[:, S - 1]).all())     # the target-less final step
        san["fp_finite_before_final_step"] = bool(np.isfinite(fp[:, :S - 1]).all())
        if not san["fp_finite_before_final_step"]:
            fails.append(f"{m}: fp NLL non-finite before the final step")
        if a.expect_n and len(docs) != a.expect_n:
            fails.append(f"{m}: n_docs {len(docs)} != {a.expect_n}")
        if a.expect_streams and set(streams) != set(a.expect_streams.split(",")):
            fails.append(f"{m}: streams {streams} != {a.expect_streams}")
        san["gate_pass"] = not fails
        MM["sanity"] = san
        if fails:
            json.dump(dict(failures=fails, sanity=san, model=m), open(os.path.join(a.out, "sanity_failed.json"), "w"),
                      indent=1, default=float)
            print("SANITY GATE FAILED (nothing written):\n" + "\n".join(fails), flush=True)
            raise SystemExit(2)
        # per-doc window excess
        E = {s: {w: wmean(ex[s], *W[w]) for w in W} for s in streams}
        Epre = {s: np.nanmean(ex[s][:, :TR], 1) for s in streams if s in ("pert", "wpert")}
        # stats + labels
        tab = {}
        for fam, (sp, sk, sr) in FAMILIES.items():
            if sp not in E:
                continue
            for w in W:
                for s in sorted(set(src)):
                    sel = src == s
                    st = boot_stats(E[sp][w][sel], E[sk][w][sel], E[sr][w][sel])
                    st["labels"] = labels(st, priced=(w == "W20_40"))
                    tab.setdefault(fam, {}).setdefault(w, {})[s] = strip_fractions(st)
                st = boot_stats(E[sp][w], E[sk][w], E[sr][w])
                st["labels"] = labels(st, priced=(w == "W20_40"))
                tab[fam][w]["all (pooled, reported only)"] = strip_fractions(st)
        MM["stats"] = tab
        MM["claim_W20_40"] = {fam: claim({s: tab[fam]["W20_40"][s]["labels"] for s in tab[fam]["W20_40"]}) for fam in tab}
        MM["revival_W5_10"] = {fam: revival({s: tab[fam]["W5_10"][s]["labels"] for s in tab[fam]["W5_10"]},
                                            {s: tab[fam]["W5_10"][s]["T"] for s in tab[fam]["W5_10"]}) for fam in tab}
        # failure types in W20_40 (token counts) and per-window flip rates / margins
        a0, b0 = W["W20_40"]
        ft = {}
        for s in streams:
            e = ex[s][:, TR + a0:TR + b0]
            fl = flips[s][:, TR + a0:TR + b0]
            mg = D[f"{s}.margin"][:, TR + a0:TR + b0].astype(float)
            mfp = D["fp.margin"][:, TR + a0:TR + b0].astype(float)
            ft[s] = dict(tokens=int(e.size), excess_gt_1=int((e > 1).sum()), excess_lt_m1=int((e < -1).sum()),
                         excess_gt_01=int((e > .1).sum()), excess_lt_m01=int((e < -.1).sum()),
                         argmax_flips=int(fl.sum()), flip_rate=float(fl.mean()),
                         flips_where_fp_margin_lt1=int((fl * (mfp < 1)).sum()),
                         mean_margin=float(np.nanmean(mg)), mean_margin_fp=float(np.nanmean(mfp)),
                         per_source={x: dict(flip_rate=float(fl[src == x].mean()), excess_gt_1=int((e[src == x] > 1).sum()))
                                     for x in sorted(set(src))})
        MM["failure_types_W20_40"] = ft
        tm = run["timing"]
        per = {}
        for t in tm:
            if t["steps"]:
                per.setdefault(t["stream"], []).append(t["sec"] / (t["B"] * t["steps"]) * 1e3)
        MM["cost"] = dict(ms_per_doc_step={k: float(np.mean(v)) for k, v in per.items()},
                          total_sec=float(sum(t["sec"] for t in tm)))
        M["models"][m] = MM
        # per_unit lines
        for s in streams:
            for w in W:
                for j, d in enumerate(docs):
                    per_unit.append(dict(metric=f"E_{w}", group=s, unit=f"{m}:{d}", value=float(E[s][w][j]),
                                         by=dict(model=m, source=str(src[j]))))
        if m == "4b":
            c = M["models"]["4b"]["claim_W20_40"]["pert"]
            for flag in ("win", "kill"):
                for j, d in enumerate(docs):
                    per_unit.append(dict(metric=f"verdict_{flag}_flag", group="all", unit=f"{m}:{d}", value=float(c[flag]),
                                         by=dict(model=m, source=str(src[j]))))
        # outputs.jsonl
        for j, d in enumerate(docs):
            for s in ["fp"] + streams:
                nll = D[f"{s}.nll"][j]
                r = dict(model=m, doc=d, source=str(src[j]), stream=s, n_tokens=int(np.isfinite(nll).sum()),
                         nll_mean_pre=float(np.nanmean(nll[:TR])) if np.isfinite(nll[:TR]).any() else None,
                         nll_mean_post=float(np.nanmean(nll[TR:])),
                         margin_mean_W20_40=float(np.nanmean(D[f"{s}.margin"][j, TR + a0:TR + b0].astype(float))),
                         arrays=f"{raw} ({s}.nll/.margin/.argmax, row {j})")
                if s != "fp":
                    r.update({f"E_{w}": float(E[s][w][j]) for w in W})
                    r.update(excess_pre=float(Epre[s][j]) if s in Epre else None,
                             flips_W20_40=int(flips[s][j, TR + a0:TR + b0].sum()),
                             worst_step_W20_40=int(TR + a0 + np.nanargmax(ex[s][j, TR + a0:TR + b0])),
                             worst_excess_W20_40=float(np.nanmax(ex[s][j, TR + a0:TR + b0])))
                outputs.append(r)
        # examples: per stream, doc with the largest / smallest E_W20_40, its worst token in the window
        if a.docs:
            import torch
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
            dd = torch.load(a.docs)
            row = {x["doc"]: i for i, x in enumerate(dd["meta"])}
            P = 4096
            for s in streams:
                for kind, j in (("largest", int(np.nanargmax(E[s]["W20_40"]))), ("smallest", int(np.nanargmin(E[s]["W20_40"])))):
                    st = int(TR + a0 + np.nanargmax(ex[s][j, TR + a0:TR + b0]))
                    ids = dd["ids"][row[docs[j]]]
                    examples.setdefault(m, []).append(dict(
                        stream=s, kind=kind, doc=docs[j], E_W20_40=float(E[s]["W20_40"][j]), step=st,
                        context=tok.decode(ids[P + st - 15:P + st + 1]), target=tok.decode(ids[P + st + 1:P + st + 2]),
                        nll_fp=float(fp[j, st]), nll_x=float(D[f"{s}.nll"][j, st]),
                        margin_fp=float(D["fp.margin"][j, st]), margin_x=float(D[f"{s}.margin"][j, st]),
                        argmax_fp=tok.decode([int(D["fp.argmax"][j, st])]), argmax_x=tok.decode([int(D[f"{s}.argmax"][j, st])])))
    M["examples"] = examples
    if "4b" in M["models"]:
        M["claim"] = M["models"]["4b"]["claim_W20_40"]["pert"]
        M["revival_W5_10"] = M["models"]["4b"]["revival_W5_10"]["pert"]
    with open(os.path.join(a.out, "per_unit.jsonl"), "w") as f:
        for r in per_unit:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "outputs.jsonl"), "w") as f:
        for r in outputs:
            f.write(json.dumps(r) + "\n")
    json.dump(M, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(claim=M.get("claim"), revival_W5_10=M.get("revival_W5_10"), sanity={m: mm["sanity"] for m, mm in M["models"].items()}), indent=1))


if __name__ == "__main__":
    main()
