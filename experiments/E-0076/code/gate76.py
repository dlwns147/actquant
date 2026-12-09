"""Prereg cost gate. First requires the complete first stage (both non-thinking endpoints of the five primary arms and of every
triggered W2 g32 fallback, registered configuration); anything missing or wrong: all problems on stderr, nothing on stdout,
nonzero exit. Then prints the arms whose non-thinking greedy accuracy is >= 0.70, one per line."""
import os, sys
sys.dont_write_bytecode = True
import cells76 as C
acc, bad = C.first_stage()
for arm in acc:
    p = C.weight_path(arm)
    # the failed W2 sets may be deleted at close; a passing arm's weights must be there to run it
    if os.path.exists(p):
        bad += C.config(arm, C.RAW, C.NOTHINK, C.sha16(p))
    elif acc[arm] >= C.GATE and "--done" not in sys.argv:
        bad.append(f"missing weights {p}")
if bad:
    sys.exit("GATE REFUSED, first stage incomplete or wrong:\n  " + "\n  ".join(bad))
for arm, v in acc.items():
    print(f"{arm} {v:.3f} {'passes' if v >= C.GATE else 'fails'}", file=sys.stderr)
    if v >= C.GATE:
        print(arm)
