"""E-0078 items 1-4 and the decision rule -> results/metrics.json, results/tables.md, results/outputs.jsonl, per_unit.jsonl."""
import argparse, collections, glob, json, os
import numpy as np
B = 10000


def ci(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [None, None]
    g = np.random.default_rng(78)
    return [float(x) for x in np.percentile(d[g.integers(0, len(d), (B, len(d)))].mean(1), [2.5, 97.5])]


def contrast(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    return dict(n=len(d), acc_x=float(np.mean(x)) if len(d) else None, acc_y=float(np.mean(y)) if len(d) else None,
                diff=float(d.mean()) if len(d) else None, ci95=ci(d), x_only=int((d > 0).sum()), y_only=int((d < 0).sum()),
                sd=float(d.std(ddof=1)) if len(d) > 1 else None)


def kv_bytes(bits, T, n_att=8, heads=4, hd=256):
    """Formula (memory68.kv_bytes_layer) checked against the packed measurement."""
    q = ((T - 32) // 32) * 32 if T > 32 else 0
    return n_att * 2 * heads * hd * (q * (bits / 8 + 4 / 32) + (T - q) * 2)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--raw", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=120); p.add_argument("--ts", type=int, default=8192); a = p.parse_args()
    D, infos, bad = {}, {}, []
    for arm in ("kv4", "kv2", "prog"):
        fs = sorted(glob.glob(f"{a.raw}/{arm}_b*.jsonl"))
        D[arm] = {r["idx"]: r for f in fs for r in map(json.loads, open(f))}
        infos[arm] = [json.load(open(f)) for f in sorted(glob.glob(f"{a.raw}/{arm}_b*.info.json"))]
        if len(D[arm]) != a.n or sum(x["bs"] for x in infos[arm]) != a.n:
            bad.append(f"{arm}: {len(D[arm])} rows")
    if bad:
        raise SystemExit("incomplete: " + "; ".join(bad))
    ids = sorted(D["kv4"]); assert ids == sorted(D["kv2"]) == sorted(D["prog"])
    c = lambda arm, I: [int(D[arm][i]["correct"]) for i in I]
    L, R = [], {"n": len(ids)}
    L += ["## 1. Per arm", "| arm | group | n | acc | cap | loop | tokens mean | median | unfinished at T_s | failure types | margin median | entropy |", "|" + "---|" * 12]
    groups = [("all", ids)] + [(v, [i for i in ids if D["kv4"][i][k] == v]) for k in ("level", "subject") for v in sorted({r[k] for r in D["kv4"].values()})]
    R["per_arm"] = {}
    for g, I in groups:
        for arm in D:
            r = [D[arm][i] for i in I]; f = lambda k: float(np.mean([x[k] for x in r]))
            ft = dict(collections.Counter(x["ftype"] for x in r if not x["correct"]))
            d = dict(n=len(r), acc=f("correct"), cap=f("hit_cap"), loop=f("loop"), tokens=f("n_tokens"), med=float(np.median([x["n_tokens"] for x in r])),
                     unfinished=float(np.mean([x["n_tokens"] > a.ts for x in r])), ftypes=ft, margin=f("margin_median"), ent=f("ent_mean"))
            R["per_arm"][f"{arm}|{g}"] = d
            L.append(f"| {arm} | {g} | {d['n']} | {d['acc']:.3f} | {d['cap']:.3f} | {d['loop']:.3f} | {d['tokens']:.0f} | {d['med']:.0f} | {d['unfinished']:.3f} | {ft} | {d['margin']:.2f} | {d['ent']:.3f} |")
    L += ["", "### Paired, all problems", "| pair | group | diff [95% CI] | x only | y only |", "|---|---|---|---|---|"]
    pairs = [("kv4", "kv2"), ("prog", "kv2"), ("kv4", "prog")]
    R["paired"] = {}
    for g, I in groups:
        for x, y in pairs:
            d = R["paired"][f"{x}-{y}|{g}"] = contrast(c(x, I), c(y, I))
            L.append(f"| {x}-{y} | {g} | {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {d['x_only']} | {d['y_only']} |")
    # identity of prog and kv4 through token T_s+1
    same = [D["kv4"][i]["ids"][:a.ts + 1] == D["prog"][i]["ids"][:a.ts + 1] for i in ids]
    R["prefix_identity"] = dict(identical=sum(same), n=len(ids), differ=[i for i, s in zip(ids, same) if not s])
    L += ["", f"prog == kv4 token-for-token through T_s+1: {sum(same)} of {len(ids)}", "",
          "## 2. Survivors (n_tokens > T_s in KV4 and KV2)", "| T_s | set | eligible | rate | proj/450 | acc kv4 | acc prog | acc kv2 | ceiling kv4-kv2 | gain prog-kv2 | kv2 failures | prog failures |", "|" + "---|" * 12]
    R["survivors"] = {}
    surv = lambda t, I: [i for i in I if D["kv4"][i]["n_tokens"] > t and D["kv2"][i]["n_tokens"] > t]
    for t, lab in ((a.ts, "registered"), (6000, "post hoc (6K); prog still shrinks at 8192")):
        for g, I in groups:
            E = surv(t, I)
            if not E:
                continue
            ce, ga = contrast(c("kv4", E), c("kv2", E)), contrast(c("prog", E), c("kv2", E))
            ft = lambda arm: dict(collections.Counter(D[arm][i]["ftype"] for i in E if not D[arm][i]["correct"]))
            R["survivors"][f"{t}|{g}"] = dict(label=lab, n=len(E), rate=len(E) / len(I), proj450=450 * len(E) / len(I), ceiling=ce, gain=ga, ids=E)
            h = lambda d: f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({d['x_only']}/{d['y_only']})"
            L.append(f"| {t} {lab} | {g} | {len(E)} | {len(E)/len(I):.3f} | {450*len(E)/len(I):.0f} | {ce['acc_x']:.3f} | {ga['acc_x']:.3f} | {ce['acc_y']:.3f} | {h(ce)} | {h(ga)} | {ft('kv2')} | {ft('prog')} |")
    R["each_arm_unfinished"] = {arm: dict(n=len(E := [i for i in ids if D[arm][i]["n_tokens"] > a.ts]), acc=float(np.mean(c(arm, E))) if E else None) for arm in D}
    # 3 memory
    meas = {arm: [x["kv_bytes"] for x in infos[arm]] for arm in D}; chk = []
    for arm in D:
        for m in meas[arm]:
            for k in ("at_Ts", "after_shrink", "at_cap"):
                if k in m:
                    chk.append(dict(arm=arm, at=k, T=m[k]["T"], bits=m[k]["bits"], packed=m[k]["bytes"], formula=kv_bytes(m[k]["bits"], m[k]["T"], infos[arm][0]["n_att"]),
                                    codes=m[k]["codes"], scales=m[k]["scales"], fp_window=m[k]["fp_window"]))
    P = round(float(np.mean([x for i in infos["kv4"] for x in i["prompt_lens"]])))
    tgt = kv_bytes(2, P + 16384); cross = max(t for t in range(1, 16385) if kv_bytes(4, P + t) <= tgt)
    R["memory"] = dict(checks=chk, prompt_mean=P, kv4_at_8K=kv_bytes(4, P + a.ts), kv2_at_8K=kv_bytes(2, P + a.ts), kv2_at_16K=tgt, kv4_at_16K=kv_bytes(4, P + 16384), Ts_equal_peak=cross)
    R["memory"]["prog_whole_run_peak"] = max(R["memory"]["kv4_at_8K"], tgt)
    L += ["", "## 3. KV bytes per sequence", f"mean prompt {P} tokens. KV4 at 8K (prog max before the shrink) {kv_bytes(4,P+a.ts)/2**20:.2f} MiB; after the shrink {kv_bytes(2,P+a.ts)/2**20:.2f}; KV2 at 16K {tgt/2**20:.2f}; KV4 at 16K {kv_bytes(4,P+16384)/2**20:.2f}. prog whole-run peak {R['memory']['prog_whole_run_peak']/2**20:.2f}. Largest T_s with KV4 peak <= KV2 16K peak: {cross}.",
          "packed real cache (longest prompt of the batch):", "| arm | at | T | bits | packed B | formula B | codes | scales | FP window |", "|" + "---|" * 9]
    L += [f"| {x['arm']} | {x['at']} | {x['T']} | {x['bits']} | {x['packed']} | {x['formula']:.0f} | {x['codes']} | {x['scales']} | {x['fp_window']} |" for x in chk]
    # 4 precision
    s = R["survivors"].get(f"{a.ts}|all")
    wall = sum(x["wall_s"] for v in infos.values() for x in v) / 3600
    R["gpu_h_generation"] = wall
    if s:
        sd = s["gain"]["sd"]; n4 = s["proj450"]
        hw = 1.96 * sd / np.sqrt(n4) if sd is not None and n4 > 0 else None
        R["precision"] = dict(proxy="paired sd of prog - kv2 on joint survivors", sd=sd, eligible_450=n4, half_width=hw,
                              eligible_needed_for_0p027=float((1.96 * sd / 0.027) ** 2) if sd is not None else None,
                              cost_450x4_gpu_h=wall / (3 * len(ids)) * 450 * 4)
        c0 = s["ceiling"]["diff"] < 0.08; c1 = n4 < 120
        R["decision"] = dict(ceiling=s["ceiling"]["diff"], ceiling_lt_0p08=bool(c0), proj_eligible=n4, proj_lt_120=bool(c1),
                             outcome="graveyard" if c0 or c1 else ("carrier-contrast prereg" if hw is not None and hw < 0.027 else "survivor-efficacy question only"))
        L += ["", "## 4. Precision and cost", json.dumps(R["precision"]), "", "## Decision rule", json.dumps(R["decision"])]
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(f"{a.out}/metrics.json", "w"), indent=1); open(f"{a.out}/tables.md", "w").write("\n".join(L) + "\n")
    with open(f"{a.out}/outputs.jsonl", "w") as f, open(f"{a.out}/per_unit.jsonl", "w") as u:
        for arm in D:
            for i in ids:
                r = D[arm][i]
                f.write(json.dumps({**{k: v for k, v in r.items() if k != "ids"}, "ids_file": f"{a.raw}/{arm}_b{r['batch']}.jsonl"}) + "\n")
                for m, v in (("acc", int(r["correct"])), ("cap", int(r["hit_cap"])), ("tokens", r["n_tokens"])):
                    u.write(json.dumps(dict(metric=m, group=arm, unit=i, value=v, by=dict(level=r["level"], subject=r["subject"]))) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
