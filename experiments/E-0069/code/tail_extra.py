"""Extra readout: last-256-step window [768, 1024) after release (the latest measurable), per arm and source."""
import json
import numpy as np
import analyze as A
D = A.load("results/raw")
src = np.array([d.split("-")[0] for d in D["docs"]])
out = {}
for a in ("l0q4", "kvswap", "recip", "l12q4", "l20q4", "l0q6"):
    v = A.wmean(D[f"{a}.nll"] - D["fp.nll"], (768, 1024))
    out[a] = dict(all=A.ci(v), pg19=A.ci(v[src == "pg19"]), freelaw=A.ci(v[src == "freelaw"]))
e = [A.wmean(D[f"{a}.nll"] - D["fp.nll"], (768, 1024)) for a in ("l0q4", "kvswap", "recip")]
out["fractions_768_1024"] = A.frac_ci(*e)
json.dump(out, open("results/tail_extra.json", "w"), indent=1)
for a in ("l0q4", "kvswap", "recip", "l12q4", "l20q4", "l0q6"):
    x = out[a]["all"]; print(a, f"{x['mean']:+.4f} se {x['se']:.4f} lo95 {x['lo95']:+.4f} n<0 {x['n_neg']}",
                              "pg19", f"{out[a]['pg19']['mean']:+.4f}", "freelaw", f"{out[a]['freelaw']['mean']:+.4f}")
for k, v in out["fractions_768_1024"].items(): print(k, {kk: round(vv, 3) for kk, vv in v.items()})
