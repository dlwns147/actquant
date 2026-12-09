"""Constructed-outcome tests for aggregate.decide (n = 300 items; arm k correct on the first c_k items)."""
import numpy as np
import aggregate as G

N = 300

def first(c):
    v = np.zeros(N); v[:c] = 1; return v

def case(rtn, weyl, ef, ef62, pace, cap_weyl_extra=0.0, phase_ok=True):
    acc = {"rtn8": first(rtn), "weyl8": first(weyl), "ef8": first(ef), "ef62": first(ef62), "pace48": first(pace)}
    cap = {k: 1 - v for k, v in acc.items()}
    if cap_weyl_extra:  # weyl8 cap rate set to ef8's + cap_weyl_extra (cap flags only; accuracy unchanged)
        cap["weyl8"] = (np.arange(N) >= N - round((cap["ef8"].mean() + cap_weyl_extra) * N)).astype(float)
    return G.decide(acc, cap, phase_identity_ok=phase_ok)

T = [  # name, case args, kwargs, want decision
    ("WIN", (90, 174, 180, 90, 180), {}, "WIN"),
    ("WIN with pace48 above weyl8 (adoption not decided here)", (90, 174, 180, 90, 195), {}, "WIN"),
    ("KILL", (90, 95, 180, 90, 180), {}, "KILL"),
    ("HOLD (R = 0.5)", (90, 135, 180, 90, 180), {}, "HOLD"),
    ("HOLD (R = 0.7)", (90, 153, 180, 90, 180), {}, "HOLD"),
    ("INCONCLUSIVE (gap 0.033)", (90, 89, 100, 90, 100), {}, "INCONCLUSIVE"),
    ("cap rule blocks WIN -> HOLD", (90, 174, 180, 90, 180), {"cap_weyl_extra": 0.1}, "HOLD"),
    ("phase identity failed -> INCONCLUSIVE", (90, 174, 180, 90, 180), {"phase_ok": False}, "INCONCLUSIVE"),
]
ok = True
for name, args, kw, want in T:
    r = case(*args, **kw)
    good = r["decision"] == want
    ok &= good
    print(f"{name:55s} R={r['R']:.3f} ci={[round(x, 3) for x in r['R_ci95']]} gap={r['gap_ef8_rtn8']['diff']:.3f} "
          f"cap w/e={r['cap_rate']['weyl8']:.3f}/{r['cap_rate']['ef8']:.3f} w-ef62={r['weyl8_minus_ef62']['diff']:+.3f} "
          f"w-pace={r['weyl8_minus_pace48']['diff']:+.3f} -> {r['decision']} {'OK' if good else 'FAIL'}")
print("ALL_PASS" if ok else "SOME_FAIL")
