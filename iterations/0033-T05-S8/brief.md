**What changed.** The audited replay found that repeating the archived search settings failed to recover the first batch, leaving the final benchmark effect of search variation unknown.

**Question.** Does C-0033 (different searches select different allocations with similar prose fidelity but different benchmark scores) hold? Prose fidelity measures how closely a compressed model reproduces the 16-bit model’s next-token predictions on ordinary text.

**Result.** E-0003 (the Qwen3-8B search replay) stopped before selecting an allocation at either 5.155 or 5.762 gibibytes. The hypothesis remains open.

**Why we think so.** The ledger-recorded replay recovered 4 of 50 archived proposals. Two attempts with the same seed proposed different batches, although one lacks a job-ledger entry. Three new seeds recovered 8, 5 and 0 of 50 proposals. These audited first-round records cannot establish the cost or outcome of 200 rounds.

**What would prove it wrong.** At either target, convergence of all three final picks or a benchmark range below 0.4 macro points among distinct near-ties would defeat the registered prediction there.

**Disagreements.** The models differ on how strongly the two attempts establish fixed-seed variability, whether full runs would exceed 64 GPU-hours, and whether replay or archived near-ties deserve the next measurement.

**Next.** Inspect saved code, timings and scheduler records at zero additional GPU-hours. The 0.7996 GPU-hour charge already in the project budget matches counting the ledgered jobs twice plus the unverified run, within rounding. Confirm the source before correcting it.

_Synthesis by codex, checked by claude._
