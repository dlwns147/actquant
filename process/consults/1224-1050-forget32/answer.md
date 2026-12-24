## 1. Why HX1017 wins

**HX1017 accidentally implements useful selective forgetting.** Its advantage comes partly from changing the model’s reasoning dynamics. The evidence does not establish that it preserves recurrent information best.

Forgetting alone explains 7.5 [4.5, 10.8] of the 13.2-point closing gap and 6.2 of the 6.9-point accuracy gap. Weak writes and their interactions explain most of the remaining closing gap, with little additional accuracy benefit.

I rank the mechanisms as follows.

1. **Useful forgetting cancelled by harmful forgetting.** L22 gains 14 points over exact. The remaining HX heads alone lose about 3, and adding them to L22 costs 8. Some heads may carry stale reasoning that prevents stopping, while others retain intermediate results. Predict that harmful forgetting reduces recovery of earlier correct intermediate answers and increases revisiting solved steps.
2. **Collective effects among heads.** The four missing L22 heads may complete a useful combination. Moving losses to similar heads drops closing to 41%. Forced-text single-head scores predict the wrong sign. Predict that jointly perturbing heads changes closing probability substantially more than their separate effects predict. The sign reversal alone does not prove interaction.
3. **Generic shortening through reduced memory.** S77 reaches 61.2% despite sharing just one head with L22. Multiple routes evidently exist. But DB7 at 44% and LP at 41% weaken any explanation based solely on total forgetting.

## 2. Most decisive next experiment

**Two new exact-state arms**, completing a factorial experiment. Let B contain the 403 shared heads. Run B alone and B+P+N. Existing arms supply B+P and B+N. Fix shared decay coefficients identically, checking the small existing differences.

Measure paired closing, correctness, closing hazard and intermediate-answer retention.

- B near 49.8% and B+P+N near 42.2% implicate harmful N. The reverse pattern implicates beneficial P.
- A near-zero interaction, `both − P − N + B`, refutes substantial P-by-N interaction. It leaves within-P synergy unresolved.
- Unchanged intermediate-answer retention weakens the working-memory explanation. Opposite effects at comparable decay doses weaken generic shortening.

If P dominates, next remove its four L22 heads alone.

## 3. What to build

**Separate forgetting from rounding.** Spend the byte budget preserving old state and new writes faithfully. Apply explicit head-specific decay before writing. Start with S77 and L22 separately, then validate held-out accuracy at equal total bytes.

[Forget Faster, Think Shorter](https://arxiv.org/abs/2611.40077) already demonstrates explicit global decay control. [LoReS](https://arxiv.org/abs/2611.01864) combines decay-aware precision with stochastic rounding. Neither establishes this selective combination.

HX1017 is evidence for discovering a useful forgetting policy. Its accidental rounding losses are a poor way to implement that policy.