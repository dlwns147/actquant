"""E-0095 sanity (build checks; CPU). Per model: clip on / off counts per module type from the build meta, tensor equality of awqonly vs awqclipstd per type
(layer 0 exact: same inputs; deeper layers differ through the sequential calibration), clipped / unclipped rule check. Writes results/sanity.json."""
import json, os, sys
from safetensors import safe_open
Q = os.environ["QROOT"]; E = os.environ["E95"]; out = {}
STD = {"q_proj", "k_proj", "in_proj_qkv"}
for K in (sys.argv[1:] or ["q35_4b", "q35_2b", "q3_4b", "q3_17b"]):
    o = json.load(open(f"{E}/results/qweights/{K}-w4-awqonly.json")); c = json.load(open(f"{E}/results/qweights/{K}-w4-awqclipstd.json"))
    rec = dict(n_linears=o["n_linears"], n_linears_clip=c["n_linears"], clip_counts_awqonly=o["clip_counts_by_type"], clip_counts_awqclipstd=c["clip_counts_by_type"], problems=[])
    if o["n_clipped"] != 0: rec["problems"].append(f"awqonly has {o['n_clipped']} clipped linears")
    for t, v in c["clip_counts_by_type"].items():
        if (t in STD) != (v["clipped"] == 0) or (t not in STD and v["unclipped"] != 0): rec["problems"].append(f"clip rule broken for {t}: {v}")
    fa = safe_open(f"{Q}/{K}/w4-awqonly/w4.safetensors", "pt"); fb = safe_open(f"{Q}/{K}/w4-awqclipstd/w4.safetensors", "pt")
    assert set(fa.keys()) == set(fb.keys())
    same = {}; l0 = {}
    for k in sorted(fa.keys()):
        t = k.split(".")[-1]; eq = bool((fa.get_tensor(k) == fb.get_tensor(k)).all()); layer = int(k.split(".")[2])
        same.setdefault(t, [0, 0])[0 if eq else 1] += 1
        if layer == 0: l0[t] = eq
    rec["tensors_equal_vs_different_by_type"] = same; rec["layer0_equal_by_type"] = l0
    for t, eq in l0.items():
        if (t in STD) != eq: rec["problems"].append(f"layer 0 {t}: equal={eq} but rule says unclipped={t in STD}")
    rec["dtype"] = str(fa.get_tensor(next(iter(fa.keys()))).dtype)
    out[K] = rec; print(K, json.dumps(rec)[:600], flush=True)
json.dump(out, open(f"{E}/results/sanity{"" if not sys.argv[1:] else "_part"}.json", "w"), indent=1)
sys.exit(1 if any(v["problems"] for v in out.values()) else 0)
