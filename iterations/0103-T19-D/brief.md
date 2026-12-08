**What changed.** The input checker now accepts the host paths for the replacement of E-0033 (the skipped-position calibration test), and the automatic smoke command has code it can run as soon as the ticket is created.

**Question.** Can short prompts with a gap in their position indices choose a better Qwen3-8B compression allocation for longer prompts?

**Result.** The redesign compares two selectors on the same eight allocations at a 5.762-gibibyte cap. Both use 64 short queries with identical tokens. One inserts an 8,192-position gap. The two locked choices are judged on 128 independent dense queries.

**Why we think so.** The engine audit recorded zero jobs for the original attempt, and a read-only check reproduced the missing-path errors and cleared them with the corrected paths. Published work used altered positions for short-context calibration. Whether that improves the selected allocation’s dense answer accuracy remains untested.

**What would prove it wrong.** In this pilot, identical locked choices or a paired 95% upper confidence bound below zero for the skipped selector’s accuracy gain would reject the proposed improvement.

**Disagreements.** None recorded at this solo design stage.

**Next.** Run one instrumented query, then measure runtime on an NVIDIA A100 graphics processing unit. We don’t know yet whether the container checks will pass or the full comparison will fit the 24 GPU-hour cap.

_Written by codex (owner, no review this stage)._
