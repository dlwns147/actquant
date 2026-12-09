**E-0044 is unscorable under the full-run reference scorer.** The registered numerical comparisons yield **KILL** because targeted union recovery was 0.21685, with a 95% upper bound of 0.26382 against the required 0.50. Finalization bypassed the reference scorer’s validity check, which flags all seven decision rows because each contains one aggregate unit.

The count win also depends on two eligible events seen during smoke testing. Excluding the five reused prompts leaves 299 eligible events, which misses the strict `>299` threshold. The audit recomputes the weighted point estimates and row comparisons. Bootstrap intervals were inspected without rerunning code. [Completed audit](./audit_template.md)

```audit
pass: false
verdict: unscorable
interval: "Union 0.216853 [0.171656, 0.263820]. Disagreement 0.196919 [0.152728, 0.242977]. All seven reference-scorer row intervals are null."
blocking:
  - {class: D, flip: "kill -> unscorable", bound: "7/7 full-run checks trigger the single-unit validity rule.", finding: "Finalization uses a local verdict that skips the reference scorer's validity check.", fix: "Support the registered count and stratified confidence-bound rows in the reference scorer using the existing prompt and event records, then rescore."}
nonblocking:
  - {class: V, flip: "numerical kill -> numerical kill", bound: "Excluding five final-smoke prompts changes 301 eligible events to 299.", finding: "The count win depends on prompts reused from development.", fix: "Report both the full count and the 299 eligible events among the 995 remaining prompts."}
```