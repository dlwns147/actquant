"""E-0035: lock both calibration rankings and picks before any dense item is generated.
python3 lock.py <raw_dir>   -> raw_dir/lock.json (fails if calibration is incomplete or execution path differs)."""
import hashlib, json, sys
from pathlib import Path

RAW = Path(sys.argv[1])


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


pool = json.loads((RAW / "pool.json").read_text())
hashes = [p["hash"] for p in pool["pool"]]
rows, envs = {}, []
for f in sorted(RAW.glob("cal_*.jsonl")):
    for line in f.read_text().splitlines():
        d = json.loads(line)
        if d["kind"] == "env":
            envs.append(d)
        else:
            k = (d["alloc_hash"], d["query_id"], d["layout"])
            assert k not in rows, ("duplicate row", k)
            rows[k] = d
queries = [f"11997/{i}" for i in range(64)]
missing = [(h[:12], q, l) for h in hashes for q in queries for l in ("ordinary", "skipped") if (h, q, l) not in rows]
assert not missing, ("calibration incomplete", len(missing), missing[:5])
# execution-path audit: same software, dtype, classes, GPU type in every worker; KV config equals the arch
for key in ("torch", "transformers", "gpu", "param_dtype", "model_class", "attn_class"):
    assert len({e[key] for e in envs}) == 1, ("env differs", key, {e[key] for e in envs})
archs = {p["hash"]: p["arch"] for p in pool["pool"]}
for e in envs:
    a = archs[e["alloc_hash"]]
    assert e["kivi"]["k_bits"] == [x[0] for x in a["q"]["k"]] and e["kivi"]["v_bits"] == [x[0] for x in a["q"]["v"]]
    assert e["kivi"]["k_pruning_dim"] == a["p"]["k"] and e["kivi"]["v_pruning_dim"] == a["p"]["v"]
# prompts identical across layouts and allocations
for q in queries:
    assert len({rows[(h, q, l)]["prompt_hash"] for h in hashes for l in ("ordinary", "skipped")}) == 1, q

em = {l: {h: sum(rows[(h, q, l)]["exact_match"] for q in queries) / len(queries) for h in hashes} for l in ("ordinary", "skipped")}
rank = {l: sorted(hashes, key=lambda h: (-em[l][h], h)) for l in em}
lock = dict(pool_hashes=hashes, n_queries=len(queries), cal_seed=11997,
            cal_em={l: [em[l][h] for h in hashes] for l in em},
            ordinary_ranking=rank["ordinary"], skipped_ranking=rank["skipped"],
            ordinary_pick=rank["ordinary"][0], skipped_pick=rank["skipped"][0],
            env=dict((k, envs[0][k]) for k in ("torch", "transformers", "gpu", "param_dtype", "model_class", "attn_class")))
lock["lock_sha256"] = digest(lock)
out = RAW / "lock.json"
assert not out.exists(), "lock already written"
out.write_text(json.dumps(lock, indent=1))
print(json.dumps(dict(ordinary_pick=lock["ordinary_pick"][:12], skipped_pick=lock["skipped_pick"][:12],
                      cal_em=lock["cal_em"], lock_sha256=lock["lock_sha256"])))
