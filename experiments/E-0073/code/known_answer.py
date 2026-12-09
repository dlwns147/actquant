"""E-0073 known-answer checks. (1) bias:d option: the logit of </think> lowered by d at every step, so at c
log p(</think>) drops by exactly d + log(1 - p + p e^-d) (p = fp's p(</think>)), the margin drops by exactly d, and the
forced non-</think> tokens at ordinary positions change NLL by log(1 - p' + p' e^-d) ~ 0. Registered difference
S_stop - S_ord predicted from fp's p alone. (2) the multiple-choice knapsack on a 3-component toy with a known optimum."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import analysis73 as A

d, D = sys.argv[1], float(sys.argv[2])
per, _ = A.load_dir(d)
o = f"bias_{D}"
pred, meas = [], []
for i, v in per[o].items():
    p = np.exp(v["lpte_ref"])
    pred.append(D + np.log(1 - p + p * np.exp(-D)))
    meas.append(v["s_stop_dlogp"])
pred, meas = np.array(pred), np.array(meas)
print(f"bias {D}: traces {len(pred)}; per-trace predicted dlogp {np.round(pred, 4).tolist()} measured {np.round(meas, 4).tolist()}")
print(f"  max |measured - predicted| = {np.abs(pred - meas).max():.4f} (tolerance 0.02: fp16 storage of log p)")
print(f"  margin drop: {[round(v['s_stop_dmargin'], 4) for v in per[o].values()]} (expected exactly {D})")
so = A.S(per, o, "s_ord_dnll")
print(f"  S_stop - S_ord: predicted {pred.mean() - 0:.4f} (S_ord ~ 0), measured {meas.mean() - so:.4f} (S_ord {so:.5f})")
ok1 = np.abs(pred - meas).max() < 0.02 and abs(so) < 0.01
items = {"a": {"hi": (4.0, None), "lo": (1.0, "a1")}, "b": {"hi": (4.0, None), "lo": (2.0, "b1")},
         "c": {"hi": (3.0, None), "mid": (2.0, "c1"), "lo": (1.0, "c2")}}
cost = {"a1": 5.0, "b1": 1.0, "c1": 0.5, "c2": 2.0}.get
# cap 8 (unit 1): options: (hi,lo,hi)=4+2+3=9 x; (hi,lo,mid)=8 cost 1.5 <- optimum; (lo,hi,hi)=8 cost 5
r = A.knapsack(items, lambda k: 0.0 if k is None else cost(k), 8.0, 0.0, unit=1)
print("knapsack toy:", r["pick"], r["total_cost"], "expected {'a': 'hi', 'b': 'lo', 'c': 'mid'} 1.5")
ok2 = r["pick"] == {"a": "hi", "b": "lo", "c": "mid"} and abs(r["total_cost"] - 1.5) < 1e-9
print("KNOWN_ANSWER", "PASS" if ok1 and ok2 else "FAIL")
