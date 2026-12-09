"""E-0064 known-answer contrast, end to end: synthetic raw rows (300 units, split "synthetic", no model output) with
known outcomes go through aggregate.py and then scripts/score.py.  Case: rtn8 correct on units 0-89 (0.30), ef8 on
0-179 (0.60), weyl8 on 0-173 (0.58), ef62 = rtn8, pace48 = ef8; capped = not correct.
Registered value: R = (0.58 - 0.30) / (0.60 - 0.30) = 0.9333 (sign +); WIN expected (R >= 0.8, lower 95% >= 0.5, cap
0.42 <= 0.40 + 0.05); reported weyl8 - ef62 = +0.28, weyl8 - pace48 = -0.02; flags win 1, kill 0.
A second case swaps weyl8 to units 0-94 (R = 0.0556): KILL expected, flags win 0, kill 1."""
import json, os, sys
OUT = sys.argv[1]
for case, w in (("win", 174), ("kill", 95)):
    raw = os.path.join(OUT, case, "raw"); os.makedirs(raw, exist_ok=True)
    for arm, c in (("rtn8", 90), ("weyl8", w), ("ef8", 180), ("ef62", 90), ("pace48", 180), ("fp", 180)):
        with open(os.path.join(raw, f"4B_{arm}.jsonl"), "w") as f:
            for i in range(300):
                ok = i < c
                f.write(json.dumps({"model": "4B", "arm": arm, "idx": i, "split": "synthetic", "gold": "1",
                                    "answer": "1" if ok else None, "answer_any": "1" if ok else None, "correct": ok,
                                    "ftype": "correct" if ok else "cap_open_think", "n_tokens": 100 if ok else 4096,
                                    "stopped": ok, "stop_token": 248046 if ok else None, "hit_cap": not ok,
                                    "repeat_ratio": 0.0, "ent_mean": 0.1, "margin_median": 5.0, "ids": []}) + "\n")
