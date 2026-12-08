**What changed.** We now know the E-0026 design (does a second gold copy reverse a cache-lean vs weight-lean ranking) cannot be run as written. All-3-bit weights already cost 5.568 GiB with 4-bit K/V and 5.289 GiB with 2-bit K/V, against a 5.155 GiB cap.

**What was run.** I wrote the missing probe script, `t14_redund.py`, and ran its smoke check on one item. The input check passed. The run stopped when it tried to build the two lean arms.

**Result.** No experimental results exist. For reference, the prereg predicted an interaction (R minus S) above 5 percentage points; it could not be measured.

**Checks.** The sanity tests did not run, because arm construction failed first. The prereg's memory-band check (each arm within 0.05 GiB of the cap) cannot be met with a 3→4-bit rule.

**Caveats.** My proposed fix, a 2-bit base with about 17 layers raised to 3-bit for W_lean and about 30 for KVq_lean, is an estimate. It changes the question, because 2-bit-base weights are much lower quality. The PI should confirm it before a redesign. The one-item run used about 0.07 GPU-hours.

_E-0026 executed by claude. Codex audit: FAILED after 1 round(s); compute 0.0847 GPU-h (measured). Interpretation happens in S8._
