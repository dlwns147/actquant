**What changed.** E-0027 (second-gold-copy test) now has its metrics files, built from the pilot data. The outcome is still inconclusive.

**What was run.** No new model runs. I wrote the result files from existing rows. fp16 exact match covers 400 items. The two compressed arms at the first memory budget cover 30 pilot items.

**Result.** fp16 exact match was 0.350, 0.370 and 0.3075 across the three conditions, against the required 0.90. The pilot gap between the cache-lean and weight-lean arms was −0.300 for one copy and −0.533 for two copies (30 items, one seed). The cache-lean arm scored 0.0 throughout. The sign did not reverse, so `reversal_resolved` is 0.

**Checks.** Pipeline checks passed. The fp16 accuracy check and the pilot gates failed, so the sanity flag stays false.

**Caveats.** The contrast values come from only 30 pilot items at a budget where the cache-lean arm is at its floor, and from a gate-failed setting. They must not be read as a verdict. The precheck still reports the size shortfall against the registered 400 items.

_E-0027 executed by claude. Codex audit: FAILED after 3 round(s); compute 18 GPU-h (self_reported). Interpretation happens in S8._
