"""Timing of one layer-score and the unit tests -> results/smoke/unit.json"""
import json, time, torch, numpy as np
from core import *
_r, _rr = run, run_read
def run(*a, step=G, **k): return _r(*a, step=step, **k)      # block mode here (the main run uses step = 1)
def run_read(*a, **k): return _rr(*a, step=G, **k)
d = torch.load("results/traces.pt"); m = load(); R = {}
ids = d["ids"][:16].cuda(); A2 = {l: 2 for l in ATT}
def mean(o, w=7680): return o[f"nll.{w}"].mean(1)
t = time.time(); sn = {}; fp, cf = run(m, ids, {}, snaps=sn, snap_at=WINS); R["fp_block_s"] = time.time() - t
t = time.time(); run(m, ids, {3: 2}); R["layer_score_incremental_s"] = time.time() - t
clean = {l: (cf.layers[l].keys, cf.layers[l].values) for l in ATT}
t = time.time(); ro = run_read(m, ids, 7680, sn[7680], clean, {3: 2}); R["layer_score_read_s"] = time.time() - t
t = time.time(); c = new_cache(m)
with torch.no_grad():
    for p in range(64): forward(m, ids, c, p, 1, None)
R["step_s_B16"] = (time.time() - t) / 64
R["projected_gpu_h"] = (R["layer_score_incremental_s"] * 40 + R["layer_score_read_s"] * 48 + 2 * 2 * 7680 * R["step_s_B16"]) / 3600
print(json.dumps(R), flush=True); json.dump(R, open("results/smoke/unit.json", "w"), indent=1)
# no-op swap, 16-bit, read-only with no rounding
x, _ = run(m, ids, {l: 16 for l in ATT}); R["inc16_eq_fp"] = all(np.array_equal(x[k], fp[k]) for k in fp)
rows = {l: (clean[l][0][:, :, :7680], clean[l][1][:, :, :7680]) for l in ATT}
x, _ = run(m, ids, {}, cache=splice(sn[7680], rows, 16), start=7680); R["noop_swap_eq_fp"] = bool(np.array_equal(x["nll.7680"], fp["nll.7680"]))
x = run_read(m, ids, 7680, sn[7680], clean, {}); R["read_noround_eq_fp"] = bool(np.array_equal(x["nll.7680"], fp["nll.7680"]))
# known answer: rows written under KV2 reads stored at 2 b + that run's state, 2-bit reads = the full KV2 run (H = 1)
s2, raw = {}, {}; k2, _ = run(m, ids, A2, snaps=s2, snap_at=(7680,), raw=raw)
x, _ = run(m, ids, A2, cache=splice(s2[7680], raw_rows(raw, s2[7680], 7680), 2), start=7680)
R["kv2rows_at_2b_eq_kv2"] = bool(np.array_equal(x["nll.7680"], k2["nll.7680"]))
R["kv2rows_at_2b_maxdiff"] = float(np.abs(x["nll.7680"] - k2["nll.7680"]).max())
print(json.dumps(R), flush=True); json.dump(R, open("results/smoke/unit.json", "w"), indent=1)
del sn, s2, raw, cf, clean, rows; torch.cuda.empty_cache()
# block vs step-by-step, 2 traces
two = ids[:2]; R["block_vs_step"] = {}
for nm, wd in (("fp", {}), ("kv2", A2), ("l3b2", {3: 2})):
    b, _ = run(m, two, wd); t = time.time(); s, _ = run(m, two, wd, step=1)
    R["block_vs_step"][nm] = {str(w): dict(block=mean(b, w).tolist(), step=mean(s, w).tolist(), diff=(mean(b, w) - mean(s, w)).tolist()) for w in WINS}
    R["block_vs_step"][nm]["step_run_s"] = time.time() - t
    print(nm, json.dumps(R["block_vs_step"][nm]), flush=True); json.dump(R, open("results/smoke/unit.json", "w"), indent=1)
