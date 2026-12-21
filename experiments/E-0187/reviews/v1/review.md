**Keep deferred commit, but separate the benefit of fewer re-encodes from the cost of funding them.** The proposed equal-byte contest is worth running. A small additional forced control would make a negative result substantially more informative and give the project a route toward the per-head cost model it actually wants.

### What the evidence supports

- E-0185 r42 found that sustained oracle correction recovered 0.0178 nats/step on T, while first-write-only correction recovered −0.0006. The real-codec feedback contrast recovered 0.0154. Repeated injections are a credible intervention target (`experiments/E-0185/log.md`, 22:11).
- The claim that future-read directions are unpredictable is too strong. In r51/r52, causal rank-eight bases captured 0.817/0.822 against oracle 0.951/0.954. The unresolved problem is converting substantial predictable read energy into useful correction of the actual residual. Deferred commit sensibly avoids depending on that conversion.
- The +8.3 pp accuracy headroom in r41 establishes that state improvement matters. It does not establish that reducing forced KL by 0.004 will translate into accuracy. Keep the fresh-generation verdict.

### The cheapest decisive improvement

Add a diagnostic arm **Dₚ at unchanged HX1017 widths**, permitting excess memory only for this forced diagnostic. Run it alongside the proposed funded Dₚ and width-only control on identical histories.

| Contrast | Question answered |
|---|---|
| Unfunded Dₚ vs HX | Does reducing commit frequency actually reduce damage? |
| Funded vs unfunded Dₚ | How much benefit does narrower storage consume? |
| Funded Dₚ vs WB and HX | Is the intervention competitive at deployment memory? |

If the first contrast fails, abandon the injection-count explanation for this implementation. A block commit can produce a larger, differently aligned residual. If only the funded arm fails, the next research question is which heads earn their replay bytes. Estimate marginal avoided read-visible damage per byte on independent calibration data and let the global allocator choose between width and replay. This would directly address G-80 without introducing a heuristic layer list.

Before GPU work, enumerate the reachable packed layouts. At the consultation's 516 B per head per pending write, p=4 costs **1,188,864 B** across 768 heads before alignment, roughly 17% of the entire budget. Check whether shared keys can be stored once, and include metadata and packing. Freeze the resulting WB allocation explicitly. If WB already equals HX, collapse that duplicate comparison.

### Implementation and novelty

The deployed recurrence matters here. `experiments/E-0185/code/hook185.py` and the 17:52 notebook entry describe an old matrix plus eight FP8 PW terms, with the oldest term folded into the matrix each step. Replay must advance that queue exactly once per logical write and decode the checkpoint using its actual stored quad phase. Test across queue rollover and commit boundaries against a reference that skips only the intermediate matrix quantizations. The proposed unquantized GDN parity check alone cannot detect every queue or dither error.

PACE is already identified as the nearest prior in `process/consults/1221-2330-solution/compare.md`. A globally fixed period selected by affordability establishes a codec feasibility result. A mechanism-derived allocation gain requires predicting when replay beats width. Preserve that distinction when interpreting success, consistent with `CHARTER.md` §1.1 and `process/goal_sources.md` G-80.

The ideas round was still unfinished when inspected, so its individual recommendations could not be evaluated.

```
next: change the step: add an unchanged-width deferred-commit diagnostic, freeze packed byte feasibility and PW/quad replay semantics, then retain the proposed equal-byte and generation gates
why: E-0185/log.md r42 establishes sustained correction benefit but does not measure periodic commits or their width opportunity cost. The 17:52 engine record and code/hook185.py establish the queue and phase dependencies. process/consults/1221-2330-solution/compare.md identifies PACE as nearest prior.
test: CPU layout enumeration and recurrence parity, then one additional forced arm over 55 × 256 writes. Budget approximately 1 GPU-h initially, subject to measured replay throughput. No unchanged-width gain ends this candidate. Gain lost to funding directs work toward calibrated per-head replay versus width allocation. Equal-byte success advances to fresh generation.
blocker: none for the proposed equal-byte contest. Its current contrasts cannot distinguish ineffective deferred commit from excessive width sacrifice if the candidate loses.
```