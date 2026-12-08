**What changed.** The half-batch replay stopped at admission, leaving the allocation coverage hypothesis untested.

**Question.** Can selecting 25 of 50 proposals by how well they cover distinct feasible allocations recover more calibration improvement than simpler policies with the same evaluation count?

**Result.** E-0031 (half-batch compression-search replay) launched zero jobs and used zero GPU-hours. C-0120 (feasible allocation coverage improves batch yield) remains hypothesized.

**Why we think so.** The engine audit and execution record confirm the admission failure. The helper flagged as missing is readable at its absolute checkout path. We don’t know yet how the admission checker resolved the relative path. The cheapest check is to verify input paths in the admission environment.

**What would prove it wrong.** In a valid replay with enough productive rounds, the strongest equal-count rival would match or beat coverage on pooled recovery even after removing the round least favorable to coverage.

**Disagreements.** None with the engine’s no-verdict call. Independent scientific review is pending a result.

**Next.** Repair the input declaration and smoke-test setup, then replay without changing the scientific rule. Budget zero GPU-hours and up to two hours for the full central processing unit job after the smoke test.

_Written by codex (owner, no review this stage)._
