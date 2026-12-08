**KILL for the registered 4-bit comparison.** At equal state bytes, the 32-pivot GGA allocation increased MATH-500 trace NLL by **0.006959** relative to uniform. The paired 95% interval was **[0.005817, 0.008101]** across 200 items. Both trace-length groups crossed the kill threshold. The loss was concentrated in the first 1,024 tokens.

The result leaves a viable rival for C-0146. Under the same byte cap, **no-pivot GGA beat uniform** by 0.00862 NLL and beat pivoted GGA on all 200 items. The byte-matched pivoted arms had no free-generation or lookup outputs, so their answer-quality effects remain undetermined.

The completed audit includes both registered rows, factor breakdowns, output examples, validity gates and verification limits. I recomputed the analytic intervals from the item records. Exact full-run production bootstrap intervals were unavailable. [Completed audit](audit_template.md)

```audit
pass: true
verdict: kill
interval: "Paired 4-bit trace NLL +0.006959, analytic 95% [+0.005817, +0.008101], n=200."
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill for 32-pivot GGA at 4 bits"
    bound: "No-pivot GGA minus uniform was −0.00862 [−0.00965, −0.00759] at the same byte cap."
    finding: "A general rejection of GGA would discard an allocation that beat uniform."
    fix: "Retain no-pivot GGA as a rival when restating C-0146."
  - class: V
    flip: "kill -> kill for FP-trace NLL"
    bound: "From token 1024 onward the difference was −0.00012 [−0.00188, +0.00165]. The registered arm had zero free-generation or lookup observations."
    finding: "The early trace loss establishes neither an equal-byte answer-accuracy loss nor a lookup loss."
    fix: "Record the trace endpoint explicitly and leave both answer-quality effects undetermined."
```