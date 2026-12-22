Keep the six arms, but add **DB7 − F3 as the primary attribution contrast** before launching. It answers the forced-head question more cleanly using plans already prepared, at zero additional GPU cost.

### Why this matters

The amended plan correctly separates the published rule’s response to adding 3 bits from the effect of changing widths while retaining the original pivots. It now has enough controls to go further.

| Paired contrast | What it measures |
|---|---|
| G7M3 − G7 | Adding 3 bits to the published procedure |
| F3 − G7 | Adding 3 bits with the original pivots fixed |
| **DB7 − F3** | Removing the original FP16 reservation under the same byte-aware optimizer and expanded menu |
| G7M3 − F3 | Pivot reselection plus optimizer differences |
| HX1017q − q-G7M3 | Allocation advantage under matched rounding |

`code/fixpiv189.py` establishes that the byte-aware optimizer reproduces G7 exactly with its original menu and pivots. Consequently, the following decomposition is available directly:

**DB7 − G7 = (F3 − G7) + (DB7 − F3).**

The current `code/score189.py` omits the second contrast. Its existing DOM instead compares the whole published procedure’s menu response with a residual that includes optimizer differences. Keep that as a separate operational question.

### What the evidence supports

The hypothesis that FP16 reservation dominates is plausible. The calibration costs fall from 12.63 to 11.63 when adding 3 bits under the published procedure, versus 1.87 without pivots. But E-0169 measured an Eq. 8 MATH ordering error of 0.633, and HX1017 beat DB7 by 14.1 pp despite the cost ranking (`experiments/E-0169/results/probes/p5.md`). The optimizer’s 0.25 calibration-cost difference therefore cannot bound its accuracy effect.

E-0156 already measured the pivot-free menu benefit at +4.2 pp MATH and +2.5 pp Zebra. It leaves the fixed-pivot effect unknown (`ideas/i1/decision/facts.md`). F3 is worth running precisely because a few strategically promoted heads could reverse the calibration-based forecast.

The fresh panel is a reasonable substitute given the gs15 restriction. Keep the explicit qualification that it cannot retrospectively decompose E-0177’s +22.7 pp. With only 88 MATH items, expect some attribution intervals to remain unresolved. The pooled result cannot settle those MATH questions.

### Decision after measurement

- If DB7 − F3 dominates F3 − G7, attribute the larger share to the original reservation constraint at 7 MB.
- If F3 − G7 dominates, retire reservation dominance and strengthen the baseline accordingly.
- If F3 performs well but G7M3 does poorly, investigate pivot reselection and optimizer differences before assigning blame to FP16 reservation generally.
- If the intervals overlap zero, retain the strengthened baseline and leave attribution unresolved.

The decision to stop at measurement is sound. G-80 and G-107 require a better width cost model. This experiment establishes which baseline that model must beat.

```text
next: change the step: add paired DB7−F3 and its dominance contrast (DB7−F3)−(F3−G7) per task before launch. Keep the existing six arms and operational DOM.
why: code/fixpiv189.py reproduces G7 under byte-aware DP and constructs F3 with its original pivots. E-0169/results/probes/p5.md shows why Eq. 8 differences cannot substitute for accuracy attribution.
test: zero additional GPU-hours beyond the planned ~12 of 16. Bootstrap both contrasts jointly by item. Positive dominance supports reservation dominance, negative supports width dominance, crossing zero leaves attribution unresolved.
blocker: code/score189.py currently omits the available optimizer-matched reservation contrast. Its existing DOM alone cannot establish reservation dominance independently of optimizer and pivot-selection changes.
```