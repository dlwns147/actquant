# Review findings the PI did not take (for both plan authors and the referee; process/review/*/findings.md)

## 1220-0736 F2 (PI: kit rule (scripts/idea.py selector rotation), not project code: reported as a kit issue; no selector call ran with Gemini since)
- claim: The selector rotation permits Gemini to judge despite its proposal-only assignment.
- evidence: process/directives.md D-153; scripts/idea.py:39,300–315; PROCESS.md Idea cycle.
- consequence: A scheduled selection can violate the recorded role constraint.
- fix: Exclude Gemini from selector rotation while D-153 applies.

## 1220-0840 F5 (PI: SR-q/B2 t=0 one-sided rounding is one write of ~16k per row and decays with the state's forgetting (p2.md: mean |bias|/s 0.0144 over 2000 t); changing the codec would re-lock a queued experiment; its size is reported instead (amend173.json))
- claim: E-0173's SR-q and B2 arms start with a deterministic one-sided rounding at t=0 (SR-q always rounds up, B2 always rounds down) that their shared control quad does not have, so the S2 contrast is confounded
- evidence: E-0173/code/dithlib170.py:56-65 and patch173.py:17: P_t=t²φ+tψ gives u=0 at t=0, rule z=l+2 if u<r rounds up every element with r>0, mean bias +1 half-step; B2 with d=-1/2 maps y in [-1,1) to -1; quad decodes z+1, unbiased; E-0173/results/probes/p2.md:4 records u=0 at t=0
- consequence: SR-q or B2 can be retired at the t=63 replay gate or lose on accuracy because of a phase bug, and the C1/C2 attribution and the G-105 contest are decided on a defect
- fix: use P_{t+1} (or any per-element offset at t=0) for DM 3/4, add a t=0 bias check to selftest173, re-hash the lock before the queued jobs 1845391-4 start

