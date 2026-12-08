**What changed.** The calibration-draw question for the knapsack's lead is now a registered, affordable experiment with a complete decision rule. Nothing has been measured yet.

**Question.** The knapsack baseline beat `s0le` by 0.87 points at 5.155 gibibytes (GiB) and 1.06 points at 5.762 GiB. `s0le` is the allocation our search picked by matching the full-precision model's predictions on prose. The score is the average over eight benchmark families. Each lead comes from a single run of the weight quantizer's calibration step. Could the lead flip if only the calibration sample changed? This is hypothesis C-0032, supported by reasoning only.

**Result.** Both models propose re-quantizing both allocations, unchanged, with three matched calibration samples (the same examples for both). Each is scored on the full benchmark at both budgets with tokens and logits. A short timed pilot decides whether the run fits the 64 GPU-hour cap. If it does not, we stop and the question stays untested.

**Why we think so.** Reasoning only. The archived confidence intervals reflect which benchmark items were drawn, not which calibration sample was used.

**What would prove it wrong.** At both budgets, all three gaps favour the knapsack, their standard deviation is below 0.3 points, and every item-level interval is narrower than ±0.5 points. That counts against variability of the proposed size under this calibration procedure. Rare flips would not be ruled out.

**Disagreements.** One model wanted a cheap log-probability screen to stop early. Both reviews rejected it because it cannot detect benchmark reversals.

**Next.** First, read the calibration code and check that the archive can be replayed. Then the full run, about 26–42 A100 GPU-hours (extrapolated). Please confirm that re-quantizing the unchanged knapsack allocation this way is allowed.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._
