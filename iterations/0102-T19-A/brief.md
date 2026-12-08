**What changed.** E-0033 (the skipped-position calibration test) stopped at input admission before using any graphics processing unit time.

**Question.** Can short prompts with long-distance position indices select a better Qwen3-8B compression allocation than the same prompts with ordinary positions?

**Result.** The engine rejected two input paths before launching a job. Both inputs exist at their host paths. We don’t know yet whether the engine accepts those paths or whether the checkpoint is visible inside the job container.

**Why we think so.** The engine audit recorded zero jobs, and a read-only host check found the two inputs. The hypothesis remains untested.

**What would prove it wrong.** Under the registered rule, identical allocation choices or a paired 95% upper confidence bound below zero for the skipped selector’s dense exact-match gain would reject improvement in this test.

**Disagreements.** None recorded for this analysis.

**Next.** Check admission with host paths at zero GPU-hours, then run the one-item smoke test. Use its timing to decide whether the full comparison fits the 24 A100 GPU-hour cap.

_Written by codex (owner, no review this stage)._
