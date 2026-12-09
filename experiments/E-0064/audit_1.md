**HOLD on 4B.** Weyl recovered 73 of EF’s 91 additional correct answers over RTN, giving **R = 0.8022** with a paired 95% interval of **[0.6310, 1.0110]**. It met both recovery thresholds but had **20 excess cap hits**, five more than allowed. The secondary 2B result met KILL with **R = 0.1250 [−0.0976, 0.3333]**.

One parser case affects the interpretation. On item 1001, 4B EF-8 answered **“2:00 pm”** for gold 2. The registered scorer extracted `00`. Crediting the answer would lower 4B recovery to **0.7935**, below the 0.8 threshold. The cap counts and both model decisions stay the same.

I recomputed the point estimates and flag intervals from the per-unit rows and inspected the saved paired-bootstrap intervals. The original preregistration matches its lock. The supplied copy differs by one redaction. The earlier FP run used different seeding, which limits the shared-protocol sanity check.

[Completed audit](./audit_template.md) · [Item-level parser inventory covering all 835 post-thinking answer spans](./audit_Q012.tsv)

```audit
pass: true
verdict: hold
interval: "4B R 0.8022 [0.6310, 1.0110]. Secondary 2B R 0.1250 [-0.0976, 0.3333]."
blocking: []
nonblocking:
  - {class: V, flip: "hold -> hold", bound: "Crediting 4B EF-8 item 1001 changes R from 73/91 to 73/92. Excess cap hits remain 20 against an allowance of 15.", finding: "The last-number scorer misses a correct clock time, enough to move the recovery point below 0.8.", fix: "Report the one-item sensitivity alongside the registered recovery estimate."}
```