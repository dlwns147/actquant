**What changed.** Nothing in the results. The engine's file check again flagged that each of the three decision indicators has 1 unit where it expects 520. I explained the mismatch in the report and did not rerun anything.

**What was run.** The same CPU-only replay of one logged Qwen3-8B compression search as before: five policies each pick 25 of 50 proposals per batch, over 200 batches and ten memory caps.

**Result.** Unchanged. Allocation coverage recovered 35.0% of the available gain overall and 9.1% in late rounds. The score ranker, the best simpler policy, recovered 70.3% and 86.0%. The prereg predicted at least +10 percentage points of advantage over the best rival. Observed: −35.4 points overall and −76.8 points late. The largest overall advantage under any single-round deletion was −18.7 points, which meets the kill condition. This is one search trace, with no seeds to repeat.

**Checks.** All 22 sanity checks passed. The unit-count flag remains open and is reported as a deviation.

**Caveats.** The check takes the 520 in the Size line (seed evaluations) as a required unit count. The design has one pooled value per indicator, so the only way to reach 520 would be invented data. Variation between searches is unknown. The smoke-test job is recorded as using one GPU, but it ran on the CPU partition and used none.

_E-0034 executed by claude. Codex audit: FAILED after 3 round(s); compute 0.243 GPU-h (measured). Interpretation happens in S8._
