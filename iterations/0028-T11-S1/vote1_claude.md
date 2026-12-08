Iteration 28 for thread T11 (C-0042: a configuration's answer agreement under answer-preserving shuffles predicts the benchmark ranking) designed its work, and three experiments are now queued. E-0015 is a zero-GPU breakdown of what the agreement is made of. E-0016 reruns archived items. E-0017 is a rank test over a uniform pool of configurations. All three depend on E-0012, the running experiment that applies C-0042's ranking rule, and E-0017 also needs E-0013. My vote is S8: wait for those results, because no other stage is cheaper or more informative right now. I'm fairly confident in this, but not certain.

Reasoning:
1. The inbox is empty and E-0015, E-0016 and E-0017 are all pending in this thread, so the S8 guard is met.
2. **S3 is not worth it now.** C-0042's ranking test and its three rival explanations are already preregistered. Those rivals are C-0049 (fidelity to the 16-bit model), C-0050 (repeated wrong answers) and C-0051 (where the gold document sits). New hypotheses written before E-0012 reports would rest on reasoning only.
3. **S5 is not worth it now either.** E-0016 and E-0017 are gated: they are cancelled unrun if E-0012 falsifies C-0042. Under the process rules, only an S8 synthesis can cancel or reshape them. So the critique the synthesis left open fits best inside S8. That critique asks whether E-0012 already covers what E-0016 and E-0017 measure, since E-0012's protocol was not in the bundle.
4. **Splitting is not worth it.** The pool test (C-0052, run as E-0017) already sits in its own queue ticket and cannot start before E-0012 and E-0013, so a separate thread would gain nothing.
5. **Priority goes from high to normal.** This thread waits on E-0012, which belongs to the main thread, and it adds no GPU cost until then.
6. **Open review issue, not fatal.** The codex model rejected this synthesis twice, and that is already logged as non-blocking for the PI (the human supervisor). The cheapest check is E-0015's Step 0, which reads E-0012's locked protocol and output schema. It costs 0 GPU-hours.

```vote
next: S8
focus: [C-0042, C-0049, C-0050, C-0051, C-0052, C-0053]
reason: "Wait for E-0012 (the running shuffle-agreement experiment). All three queued follow-ups for C-0042 (answer stability under shuffles predicts ranking) depend on it: E-0015, a zero-GPU breakdown of agreement; E-0016, an archived-item rerun; and E-0017, a uniform-pool rank test. New hypotheses or adversarial review before E-0012 reports would rest on reasoning only, and only an S8 analysis can cancel or reshape the gated follow-ups."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```