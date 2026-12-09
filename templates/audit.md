# Audit {id}  (Codex, read-only, blind: no report, no PI notes)

## Recomputed verdict
<!-- from results/per_unit.jsonl and the locked prereg rows; value and its 95% interval per row -->

## Per level and outputs
<!-- each row per level of the Breakdown factors; where the verdict holds and where it does not; what the recorded
outputs and signals show; which intervals were recomputed and which only inspected -->

## Validity (applies to KILL as much as to PROMOTE)
- coverage (units per arm vs the prereg):
- scorer is the production path:
- no leakage between fit and evaluation units:
- baseline matched; rival as registered:
- every run in jobs.jsonl has an exit record matching its log / sacct:
- prereg.lock matches prereg.md:

```audit
pass: true            # false if any blocking issue
verdict: promote      # your recomputed promote | kill | hold | unscorable (say why)
interval: ""
full_run_verified: true   # false if the decision's full-run rows were not in the files (then pass: false)
scope: ""
published: []    # - {ref: "paper table/row", published: x, ours: y, diff: "d ± u", status: within | outside | not comparable, note: ""}        # the narrowest claim the evidence supports; the close records the claim at this scope
blocking: []      # - {class: D, flip: "promote -> hold", bound: "...", finding: "...", fix: "..."}
nonblocking: []   # same fields; 0-3 findings in all (none is valid when every check supports the verdict)
```
