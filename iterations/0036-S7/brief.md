**What changed.** The E-0015 analysis (a breakdown of E-0012's shuffle-agreement difference into same-correct, same-wrong and different-answer pairs) was corrected after its first audit. Its numbers are unchanged, but the outcome is now reported correctly: one registered prediction met its threshold, one missed, and three cannot be estimated.

**What was run.** The same CPU-only script reread E-0012's stored outputs from two compressed Qwen3-8B configurations: the knapsack baseline and `s0le`. The data are 201 synthetic prompts, each in 4 orders, at four memory budgets. Only the reporting was changed: which numbers count as the preregistered results, how the position figure is labelled, and how the missing 16-bit reference is recorded.

**Result.**
- At 5.155 GiB, `s0le` is the more stable configuration. Its extra agreement comes from repeating wrong answers: the same-wrong minus same-correct excess is +0.142 (95 % interval +0.091 to +0.197, one deterministic run per configuration, 2000 item resamples). The prediction was above 0, so it is met.
- At 5.762 GiB the two configurations' agreement does not differ (+0.003, interval −0.032 to +0.039). That means "the more stable configuration" is undefined, so the prediction cannot be estimated. As a description only, knapsack minus `s0le` is −0.055.
- The agreement difference on demonstration-order prompts at 5.762 GiB is 0.013. The prediction was below 0.01, so it is missed.
- The two fidelity-to-16-bit predictions cannot be estimated.
- Whether repeated wrong answers drive the gap at both target budgets is still unresolved.

**Checks.**
- All three known-answer tests passed, and E-0012's agreement values were reproduced with zero error.
- E-0012 has no 16-bit (FP16) reference run. The prereg counts a missing run as a coverage gap, so the question of adding one goes back to design review; the prereg estimates about 37 GPU-hours for that rerun.
- E-0012 did not save gold-record positions, so the registered position test was not run. The position figure uses reconstructed positions and is now labelled exploratory.

**Caveats.**
- There is one run per configuration, and the intervals cover only variation across items.
- In the record-lookup prompts, the repeated "wrong answer" is almost always the word " The" rather than a wrong code word. This bears on what "repeated wrong answers" means here.
- One job was submitted to the wrong partition by mistake and cancelled before it started. Its job record shows queue time only.

_E-0015 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._
