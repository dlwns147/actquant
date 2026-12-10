"""Items 2 and 4 -> per_unit.jsonl, outputs.jsonl, metrics.json, tables.md. Paired bootstrap over documents (10,000
resamples, seed 70001, percentile 2.5 / 97.5)."""
import json, os, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "results"
def ci(x):
    x = np.asarray(x); b = x[np.random.default_rng(70001).integers(0, len(x), (10000, len(x)))].mean(1)
    return [float(x.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
f3 = lambda c: f"{c[0]:+.5f} [{c[1]:+.5f}, {c[2]:+.5f}]"
ld = lambda m, sp, n: dict(np.load(f"{D}/raw/{m}/{sp}.{n}.npz"))
src = lambda docs: np.array([str(d).rsplit("-", 1)[0] for d in docs])
pu, ou, md, M = [], [], [], {"item2": {}, "item4": {}}
# item 2
sp = ["alloc", "held"]; fp = [ld("item2", s, "fp") for s in sp]; w = slice(1280, 2048)
docs = np.concatenate([x["docs"] for x in fp]); so = src(docs); half = np.repeat(sp, 32)
F = np.concatenate([x["nll"] for x in fp])
md += ["## Item 2: excess NLL in [256, 1024) after release (nats/token, 64 docs)", "| GDN | before release | tail T | KV-removable R | rest | R alloc | R held | R pg19 | R freelaw |", "|" + "---|" * 9]
for l in range(24):
    g = lambda n: np.concatenate([ld("item2", s, f"{n}{l}")["nll"] for s in sp])
    p, k = g("pert"), g("kvswap"); T = (p - F)[:, w].mean(1); R = (p - k)[:, w].mean(1); Q = (k - F)[:, w].mean(1); pre = (p - F)[:, :1024].mean(1)
    M["item2"][l] = dict(pre=ci(pre), T=ci(T), R=ci(R), rest=ci(Q), **{f"R_{h}": ci(R[half == h]) for h in sp}, **{f"R_{s}": ci(R[so == s]) for s in ("pg19", "freelaw")})
    md.append(f"| {l} | " + " | ".join(f3(M["item2"][l][x]) for x in ("pre", "T", "R", "rest", "R_alloc", "R_held", "R_pg19", "R_freelaw")) + " |")
    for j, d in enumerate(docs):
        for nm, v in (("tail_T", T), ("kv_removable_R", R), ("rest", Q)):
            pu.append(dict(metric=nm, group=f"gdn{l}", unit=str(d), value=float(v[j]), by=dict(source=so[j], split=half[j], layer=l)))
# item 4
B = ld("item4", "held", "fp"); ds = B["docs"]; s4 = src(ds); arms = ["gga", "lam1", "lam10", "layer0"]
A = {a: ld("item4", "held", a) for a in arms}; N = {a: A[a]["nll"] for a in arms}; N["fp"] = B["nll"]
md += ["", "## Item 4: held-out (32 docs, 2048 steps)", "| arm | NLL | excess over fp | argmax flips vs fp | flips at fp margin < 1 | median margin |", "|---|---|---|---|---|---|"]
for a in arms:
    fl = A[a]["argmax"] != B["argmax"]
    M["item4"][a] = dict(nll=float(N[a].mean()), excess=ci((N[a] - N["fp"]).mean(1)), flips=float(fl.mean()), flips_low=float((B["margin"] < 1)[fl].mean()), margin=float(np.median(A[a]["margin"])))
    m = M["item4"][a]; md.append(f"| {a} | {m['nll']:.5f} | {f3(m['excess'])} | {m['flips']:.4f} | {m['flips_low']:.3f} | {m['margin']:.3f} |")
    for j, d in enumerate(ds):
        pu.append(dict(metric="nll", group=a, unit=str(d), value=float(N[a][j].mean()), by=dict(source=s4[j])))
        x = (N[a] - N["fp"])[j]; t = np.argsort(x)
        ou.append(dict(arm=a, doc=str(d), source=s4[j], nll=float(N[a][j].mean()), nll_fp=float(N["fp"][j].mean()), flips=int(fl[j].sum()), n_tokens=2048,
                       margin=float(A[a]["margin"][j].mean()), worst=[dict(step=int(i), dnll=float(x[i]), fp_margin=float(B["margin"][j, i]), arm_margin=float(A[a]["margin"][j, i]), fp_tok=int(B["argmax"][j, i]), arm_tok=int(A[a]["argmax"][j, i])) for i in (t[-1], t[0])]))
pairs = [("lam1", "gga"), ("lam1", "layer0"), ("lam10", "gga"), ("lam10", "layer0"), ("layer0", "gga")]
cuts = {"all": (slice(None), slice(0, 2048)), "pg19": (s4 == "pg19", slice(0, 2048)), "freelaw": (s4 == "freelaw", slice(0, 2048)), **{f"steps {a}-{b}": (slice(None), slice(a, b)) for a, b in ((0, 256), (256, 1024), (1024, 2048))}}
md += ["", "| paired NLL difference | " + " | ".join(cuts) + " | docs lower |", "|" + "---|" * (len(cuts) + 2)]
M["pairs"] = {}
for a, b in pairs:
    dd = N[a] - N[b]; M["pairs"][f"{a}-{b}"] = r = {c: ci(dd[q][:, w2].mean(1)) for c, (q, w2) in cuts.items()}
    md.append(f"| {a} - {b} | " + " | ".join(map(f3, r.values())) + f" | {int((dd.mean(1) < 0).sum())}/{len(dd)} |")
win = {a: all(M["pairs"][f"{a}-{b}"]["all"][2] < 0 for b in ("gga", "layer0")) for a in ("lam1", "lam10")}
M["decision"] = dict(rule="hi95 < 0 against gga AND layer0", per_arm=win, continue_to_method=any(win.values()))
md += ["", f"Decision inputs: {json.dumps(M['decision'])}"]
for fn, rows in (("per_unit.jsonl", pu), ("outputs.jsonl", ou)):
    open(f"{D}/{fn}", "w").writelines(json.dumps(r, default=str) + "\n" for r in rows)
json.dump(M, open(f"{D}/metrics.json", "w"), indent=1); open(f"{D}/tables.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
