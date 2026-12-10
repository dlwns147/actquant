"""Sanity (results/smoke/sanity.json). On one 32K vt item, W4 + PACE48:
 1 run83's row-wise KIVI = e61.Sess61 (E-0068) bit for bit, KV4 and KV2, on the same cache (expected 0 differing values)
 2 row KV16 of the expanded cache is untouched by KIVI (expected 0 differing values)
 3 after expand + set_positions, the three state rows are identical to the B=1 state (expected 0 differing values)"""
import sys; sys.argv = ["run83.py", "--cells", "vt:32", "--n", "0", "--smoke", "--out", "/tmp/none"]
import copy, json, os, torch
src = open(os.path.join(os.path.dirname(__file__), "run83.py")).read().split("for cell in a.cells")[0].replace("os.makedirs(a.out, exist_ok=True); ", "")
exec(src)
from e61 import Sess61
it = build("vt", 32768, 1, tok, True)[0]; ids = it["ctx_ids"]; cache = A.make_cache(model)
with sq.apply(model, pace):
    for s in range(0, len(ids), 1024): fwd(torch.tensor([ids[s:s+1024]], device="cuda"), cache)
ref = {}
for b in (16, 4, 2):
    c = copy.deepcopy(cache); Sess61(model, dict(w=4, wq=None, kv=b, state="fp")).after_forward(c); ref[b] = c
expand(cache, 3); Kivi((16, 4, 2))(cache); out = {}
for r, b in enumerate((16, 4, 2)):
    out[f"kv{b}_diff_values"] = sum(int((cache.layers[i].keys[r] != ref[b].layers[i].keys[0]).sum() + (cache.layers[i].values[r] != ref[b].layers[i].values[0]).sum()) for i in ATT)
rec = [i for i, k in kinds.items() if k == "recurrent"]
out["state_rows_diff"] = sum(int((cache.layers[i].recurrent_states[0][r] != ref[16].layers[i].recurrent_states[0][0]).sum()) for i in rec for r in range(3))
out["kv2_vs_bf16_relerr"] = {i: float((cache.layers[i].keys[2].float() - cache.layers[i].keys[0].float()).norm() / cache.layers[i].keys[0].float().norm()) for i in ATT[:2]}
out["tolerance"] = 0; out["pass"] = all(out[k] == 0 for k in ("kv16_diff_values", "kv4_diff_values", "kv2_diff_values", "state_rows_diff"))
json.dump(out, open(f"{os.environ['E83']}/results/smoke/sanity.json", "w"), indent=1); print(out); raise SystemExit(0 if out["pass"] else 1)
