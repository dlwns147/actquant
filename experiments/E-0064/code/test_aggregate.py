"""Constructed-outcome tests for aggregate.decide (n = 300 items; arm k correct on the first c_k items)."""
import numpy as np
import aggregate as G

N = 300

def first(c):
    v = np.zeros(N); v[:c] = 1; return v

def case(rtn, weyl, ef, ef62, pace, cap_weyl_extra=0.0):
    acc = {"rtn8": first(rtn), "weyl8": first(weyl), "ef8": first(ef), "ef62": first(ef62), "pace48": first(pace)}
    cap = {k: 1 - v for k, v in acc.items()}
    if cap_weyl_extra:  # weyl8 cap rate set to ef8's + cap_weyl_extra (cap flags only; accuracy unchanged)
        cap["weyl8"] = (np.arange(N) >= N - round((cap["ef8"].mean() + cap_weyl_extra) * N)).astype(float)
    return G.decide(acc, cap)

T = [  # name, args, want decision, want adoption (None = not checked)
    ("WIN + adopt", (90, 174, 180, 90, 180), {}, "WIN", True),
    ("WIN, no adoption (pace48 0.07 above)", (90, 174, 180, 90, 195), {}, "WIN", False),
    ("WIN, no adoption (ef62 above weyl8)", (90, 174, 180, 190, 180), {}, "WIN", False),
    ("KILL", (90, 95, 180, 90, 180), {}, "KILL", False),
    ("HOLD (R = 0.5)", (90, 135, 180, 90, 180), {}, "HOLD", False),
    ("INCONCLUSIVE (gap 0.033)", (90, 89, 100, 90, 100), {}, "INCONCLUSIVE", False),
    ("cap rule blocks WIN -> HOLD", (90, 174, 180, 90, 180), {"cap_weyl_extra": 0.1}, "HOLD", False),
]
ok = True
for name, args, kw, want, adopt in T:
    r = case(*args, **kw)
    got_ad = r["adoption"]["adopt_weyl8"]
    good = r["decision"] == want and (adopt is None or got_ad == adopt)
    ok &= good
    print(f"{name:40s} R={r['R']:.3f} ci={[round(x, 3) for x in r['R_ci95']]} gap={r['gap_ef8_rtn8']['diff']:.3f} "
          f"cap w/e={r['cap_rate']['weyl8']:.3f}/{r['cap_rate']['ef8']:.3f} -> {r['decision']} adopt={got_ad} "
          f"{'OK' if good else 'FAIL'}")
print("ALL_PASS" if ok else "SOME_FAIL")
