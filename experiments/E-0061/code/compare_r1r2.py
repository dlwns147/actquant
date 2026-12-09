"""E-0061 r2: per-bit reconstruction error with GDN gates quantized (r1, results/discarded_r1/qweights) vs kept BF16
(r2, results/qweights). Per linear type: mean over layers of tr(dW H dW^T)/tr(W H W^T) (each run's own calibration
inputs: sequential, so r2's later layers see BF16-gate upstream); per layer: block output rel. MSE vs the BF16 layer.
Writes results/qweights/r1_vs_r2.md and .json."""
import json
import statistics as st

out, md = {}, ["| bits | type | r1 (gates W-bit) | r2 (gates BF16) |", "|---|---|---|---|"]
blk = ["| bits | block rel. MSE | r1 | r2 |", "|---|---|---|---|"]
for b in (4, 3, 2):
    r = {k: json.load(open(p)) for k, p in (("r1", f"results/discarded_r1/qweights/w{b}_meta.json"),
                                            ("r2", f"results/qweights/w{b}_meta.json"))}
    types = {}
    for k, m in r.items():
        for i, L in m["layers"].items():
            for n, x in L["linears"].items():
                t = ("gdn " if L["kind"] == "gdn" else "attn ") + n.split(".")[-1] if not n.startswith("mlp") else n
                types.setdefault(t, {}).setdefault(k, []).append(x["rel_out_err"])
    out[b] = {"types": {t: {k: st.mean(v) for k, v in d.items()} for t, d in types.items()}}
    for t in sorted(types):
        d = out[b]["types"][t]
        md.append(f"| W{b} | {t} | {d.get('r1', float('nan')):.4g} | " + (f"{d['r2']:.4g}" if "r2" in d else "BF16 (0)") + " |")
    bl = {k: [m["layers"][str(i)]["block_rel_mse"] if str(i) in m["layers"] else m["layers"][i]["block_rel_mse"]
              for i in range(len(m["layers"]))] for k, m in r.items()}
    out[b]["block"] = bl
    for lab, f in (("median", st.median), ("mean", st.mean), ("max", max), ("layer 0", lambda v: v[0]),
                   ("last layer", lambda v: v[-1])):
        blk.append(f"| W{b} | {lab} | {f(bl['r1']):.4g} | {f(bl['r2']):.4g} |")
    gdn = [i for i, L in r["r1"]["layers"].items() if L["kind"] == "gdn"]
    out[b]["sec"] = {k: m["sec_total"] for k, m in r.items()}
    out[b]["n_linears"] = {k: m["n_linears"] for k, m in r.items()}
json.dump(out, open("results/qweights/r1_vs_r2.json", "w"), indent=1)
open("results/qweights/r1_vs_r2.md", "w").write("\n".join(md + [""] + blk + [""] + [
    f"W{b}: n quantized linears r1 {out[b]['n_linears']['r1']} / r2 {out[b]['n_linears']['r2']}; time r1 "
    f"{out[b]['sec']['r1']} s / r2 {out[b]['sec']['r2']} s" for b in (4, 3, 2)]) + "\n")
print(open("results/qweights/r1_vs_r2.md").read())
