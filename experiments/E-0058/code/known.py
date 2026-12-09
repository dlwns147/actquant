"""E-0058 known-answer contrast (smoke): constructed raw rows for 200 prompts per length -> aggregate.py and score.py.

Construction (manifest pids, manifest order; every other field minimal):
- 32k: fp wrong_record on prompts 0-1; b0 wrong_record on 0-1 and 10-34 (25 extra) -> registered score.py value
  wrong_record_32k b0 - fp = 25 / 200 = +0.125 (win row met, kill row not); net 25.
- 8k: fp wrong on none; b0 wrong on 0-29 (net 30); k8 correct on 0-19 (20 rescues); prodW_aff correct on 17-21
  (5 rescues; 17-19 shared with k8; 20-21 prodW_aff-only) -> DISC = 17 (k8-only) + 2 (aff-only) = 19 (< 20: open);
  k8 newly wrong on prompt 50 (b0 correct) -> reported as a new error, not a rescue.
Writes results/smoke/known/{raw/,per_unit.jsonl,registered_verdict.json,...}.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate  # noqa: E402

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = os.path.join(E, "results", "smoke", "known")
os.makedirs(os.path.join(K, "raw"), exist_ok=True)
man = [json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))]


def ft(L, arm, k):
    if L == 32768:
        if arm == "fp":
            return "wrong_record" if k < 2 else "correct"
        if arm == "b0":
            return "wrong_record" if k < 2 or 10 <= k < 35 else "correct"
        return "correct"
    if arm == "fp":
        return "correct"
    b0w = k < 30
    if arm == "b0":
        return "wrong_record" if b0w else "correct"
    if arm == "k8":
        return "correct" if k < 20 or not b0w else "wrong_record"
    if arm == "prodW_aff":
        return "correct" if 17 <= k < 22 or not b0w else "wrong_record"
    return "wrong_record" if b0w else "correct"


for L in (8192, 32768):
    with open(os.path.join(K, "raw", f"rows_L{L}.jsonl"), "w") as f:
        ps = [m for m in man if m["L"] == L]
        for k, m in enumerate(ps):
            for arm in aggregate.ARMS:
                t = ft(L, arm, k)
                if L == 8192 and arm == "k8" and k == 50:
                    t = "wrong_record"
                f.write(json.dumps(dict(pid=m["pid"], L=L, arm=arm, ftype=t, subtype=None, position=m["position"],
                                        target=m["target"], parsed_rec=(m["target"] if t == "correct" else (m["target"] + 1) % 64 if t == "wrong_record" else None),
                                        rank_dist=(0 if t == "correct" else 1 if t == "wrong_record" else None),
                                        stop=248046, n_gen=4, margin=0.0, gold_first_lp=0.0, top_rec=m["target"],
                                        key_relerr_q={"3": 0.0}, key_relerr_stored={"3": 0.0},
                                        state_relerr_q={"0": 0.0}, sec=0.0)) + "\n")
ver = aggregate.main(os.path.join(K, "raw"), K, 200)
v8, v32 = ver["per_length"]["8k"], ver["per_length"]["32k"]
chk = dict(net32=v32["net_b0_minus_fp"] == 25, net8=v8["net_b0_minus_fp"] == 30,
           resc_k8=v8["rescues"]["k8"] == 20, resc_aff=v8["rescues"]["prodW_aff"] == 5, disc=v8["DISC"] == 19,
           aff_only=len(v8["prodW_aff_only"]) == 2, k8_only=len(v8["k8_only"]) == 17,
           k8_newly_wrong=v8["new_errors"]["k8"]["newly_wrong"] == 1, status8=v8["decision"]["status"] == "open",
           status32=v32["decision"]["status"].startswith("saturated"), verdict=ver["verdict"] == "HOLD")
json.dump(dict(checks=chk, pass_=all(chk.values())), open(os.path.join(K, "known_checks.json"), "w"), indent=1)
print(chk, all(chk.values()))
