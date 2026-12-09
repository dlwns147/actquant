**E-0055 is HOLD.** The raw gap cleared the +20-item precondition at +41. No correction met the promotion rule. The literal-label correction’s upper bounds reached 0.4054 for gap removal and 0.3158 for credited discordance removal, both above the 0.30 kill threshold.

I recomputed the point estimates and flag intervals. I inspected the registered bootstrap intervals without rerunning the experiment. One abandoned job lacked an exit stamp. Its replacement supplied the complete s0le data. [Full audit](./audit_template.md)

```audit
pass: true
verdict: hold
interval: "WIN flag 0 [0, 0], KILL flag 0 [0, 0]. Literal f=.1220 [−.1429, .4054], d=.1463 [.0000, .3158]."
blocking: []
nonblocking:
  - class: V
    flip: "hold -> hold"
    bound: "Signed production coverage is 31/34 (91.2%). The reported 33/42 (78.6%) counts discordant questions equally."
    finding: "Production attribution loses the direction of each arm’s win."
    fix: "Report signed coverage and signed semantic, literal and joint reductions of 1/31, 2/31 and 1/31."
  - class: V
    flip: "hold -> hold"
    bound: "Per-item calibration closed 14/41 of the gap while knapsack lost 17 correct answers and s0le lost 3."
    finding: "The demonstration-dependent flag overstates what the per-item result establishes while the transferred literal correction remains unresolved."
    fix: "Report both accuracy changes and leave demonstration dependence unresolved."
```