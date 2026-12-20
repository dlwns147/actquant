1. **The hybrid intervention cannot localize retention heads.** Restoring a block and compensating elsewhere changes two sets of heads simultaneously. Freeze the compensating exchanges and include a matched control for their effect. Even a successful rescue identifies a candidate block, with individual heads still unresolved. (`step.md`, `experiments/E-0178/report.md:27–32`)

2. **Check actual deployed bytes before comparing allocations.** The original DP uses a 6,998,368 B ceiling, 512 B above HX1017’s deployed 6,997,856 B. Verify B2, B2c and DB7 individually. If B2 must be reoptimized, its previous scores cannot serve as the parent reference. (`experiments/E-0178/code/dp178.py:6`, `experiments/E-0182/log.md:10`)

3. **The C5 advancement rule omits DB7.** The notebook explicitly asks whether C5 beats both DB7 and HX1017. Freeze paired comparisons against both, define what constitutes no Zebra loss, and record an unresolved outcome when the intervals cannot distinguish candidates. This is a screening experiment toward G-80, with published-method superiority still untested. (`experiments/E-0183/log.md:2–3`, `step.md`, `process/goal_sources.md:115–116`)

4. **Define the retention denominator before generation.** A 95% threshold among finished outputs can reward an arm that caps difficult items. Report retention among all items and among finished items, and require a cap-rate safeguard. B2 previously capped 21.5% versus HX1017’s 12.3%. (`experiments/E-0178/report.md:27–29`, `experiments/E-0180/results/finding.md:35`)

5. **Keep the selection panels separate from the eventual verdict.** The 200 MATH and 546 Zebra items already informed the B2 diagnosis and will now select candidates. Designate them as development data and reserve independent items for the locked published-method comparison. (`CHARTER.md:66`, `experiments/E-0178/report.md:6,25–29`)

```text
points: [
  Control compensating exchanges before attributing retention recovery to a block.
  Verify deployed bytes for every allocation, including reused parents.
  Require explicit C5 comparisons against both DB7 and HX1017.
  Freeze retention denominators and a cap-rate safeguard.
  Reserve independent verdict items after candidate selection.
]
would_start: yes after adding a compensation control to the hybrid intervention
```