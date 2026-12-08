"""E-0044 (CPU): count eligible events per allocation, check prompt-hash freshness, select the restore panel.
    python3 -u select_panel.py --gen DIR --out DIR [--max 300] [--allocs 0-9]
Panel: <= 300 events, sampled within allocations in proportion to their eligible counts (largest remainder, at least
one per nonempty allocation, excess and deficit reconciled, total asserted <= 300), seed 44045. Writes panel.json and counts.json."""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max", type=int, default=300)
ap.add_argument("--allocs", default="0-9")
ap.add_argument("--expect", type=int, default=C.N_PROMPTS)
args = ap.parse_args()
lo, hi = map(int, args.allocs.split("-"))
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

rows = {}
for a in range(lo, hi + 1):
    p = Path(args.gen) / f"gen_{a}.jsonl"
    rows[a] = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    if args.expect:
        assert len({r["item"] for r in rows[a]}) == args.expect, f"alloc {a}: {len(rows[a])} rows"

# freshness: no prompt hash (text or ids) in the E-0022 / E-0029 panels, no gold key among their json_kv clusters
old_txt = ""
for f in ["E-0022/results/panel/prompt_sha256.json", "E-0022/results/panel2/prompt_sha256.json", "E-0029/results/prompt_check.jsonl",
          "E-0029/results/splice_rows.jsonl"]:
    # exec_5: E-0022's panel hash files are not on this site's NAS checkout; the staged copy holds all four. Missing = error.
    p = Path(os.environ.get("E0044_FRESH_ROOT", "/SSD/actquant_rloop/E-0044/nas/actquant/rloop/experiments")) / f
    assert p.exists(), f"freshness file missing: {p}"
    old_txt += p.read_text()
old_hashes = set(re.findall(r"[0-9a-f]{64}", old_txt))
all_rows = [r for a in rows for r in rows[a]]
hashes = [r["prompt_hash"] for r in all_rows]
overlap = sum(h in old_hashes or i in old_hashes for h, i in zip(hashes, [r["ids_hash"] for r in all_rows]))
key_overlap = sum(r["key"].replace("-", " ") in old_txt or r["key"] in old_txt for r in all_rows)
counts = {a: sum(bool(r["event"] and r["event"]["eligible"]) for r in rows[a]) for a in rows}
C_ = sum(counts.values())


def allocate(counts, cap):
    """Largest-remainder proportional quotas, >= 1 per nonempty allocation, <= its count, total <= cap (exec_7: both
    excess and deficit after rounding are reconciled; launch_1.md)."""
    tot = sum(counts.values())
    if tot <= cap:
        return dict(counts)
    nonempty = sorted(a for a in counts if counts[a])
    assert len(nonempty) <= cap, f"{len(nonempty)} nonempty allocations > panel cap {cap}"
    exact = {a: cap * counts[a] / tot for a in nonempty}
    q = {a: min(counts[a], max(1, int(exact[a]))) for a in nonempty}
    while sum(q.values()) > cap:                       # excess (from the minimum-one rule): take a seat from the
        a = min((a for a in nonempty if q[a] > 1),     # allocation most over its exact share, never below one
                key=lambda a: (exact[a] - q[a], a))
        q[a] -= 1
    while sum(q.values()) < cap:                       # deficit: add a seat to the allocation most under its share
        a = max((a for a in nonempty if q[a] < counts[a]), key=lambda a: (exact[a] - q[a], -a))
        q[a] += 1
    assert sum(q.values()) <= cap and all(1 <= q[a] <= counts[a] for a in nonempty), q
    return {a: q.get(a, 0) for a in counts}


if os.environ.get("E0044_QUOTA_TEST"):
    for cs in ([100, 100, 100, 94, 1, 1, 1, 1, 1, 1], [500, 1, 1, 1, 1, 1, 1, 1, 1, 1], [40, 30, 0, 0, 7, 3, 1, 0, 2, 9],
               [31, 31, 31, 31, 31, 31, 31, 31, 31, 31], [299, 1, 0, 0, 0, 0, 0, 0, 0, 1]):
        q = allocate(dict(enumerate(cs)), args.max)
        print("quota test", cs, "->", [q[a] for a in range(len(cs))], "total", sum(q.values()), flush=True)
        assert sum(q.values()) == min(args.max, sum(cs))
    sys.exit(0)
quota = allocate(counts, args.max)
assert sum(quota.values()) <= args.max
rng = random.Random(C.PANEL_SEED)
panel = {}
for a in rows:
    elig = [r["item"] for r in rows[a] if r["event"] and r["event"]["eligible"]]
    panel[a] = sorted(rng.sample(elig, min(quota[a], len(elig))))
res = dict(counts=counts, eligible_events=C_, n_rows=len(all_rows), distinct_prompt_hashes=len(set(hashes)),
           old_hashes=len(old_hashes), hash_overlap=overlap, key_overlap=key_overlap, quota=quota,
           panel_size=sum(len(v) for v in panel.values()),
           labels={a: {k: sum(r["label"] == k for r in rows[a]) for k in sorted({r["label"] for r in rows[a]})} for a in rows},
           divergence_events={a: sum(r["event"] is not None for r in rows[a]) for a in rows})
(OUT / "counts.json").write_text(json.dumps(res, indent=1))
(OUT / "panel.json").write_text(json.dumps(panel))
print(json.dumps(res), flush=True)
