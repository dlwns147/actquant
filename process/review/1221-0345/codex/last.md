# Research review 1220-0935 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: before a run: plan 1220-0838-G_80 agreed.
Reviewers: codex, claude (Gemini's share today is used (25 calls, 6 % a day left of 40 %): Gemini sits out).

Answer every finding in ONE decisions.jsonl row at the next regular check: {"review": "process/review/1220-0935", "taken": ["F1"], "not": {"F2": "why, with the file"}}. A finding not taken goes to the next plan (process/review/open.md, read by both plan authors and the referee).

## F1  NOW: the running step may be invalid
- claim: E-0176's BF16 KV arms retain K3 chunked prefill under the supplied launcher.
- evidence: experiments/E-0176/code/chunk169.py:10,53–57 defaults E169_KVW to 3; serve176.sh:7 sets only chunk size; run176.py:31 changes the packed label.
- consequence: The factorial cannot establish full KV restoration from prefill or a clean A0 reference.
- fix: Set prefill width explicitly per arm, verify long-prompt BF16 parity and enforce the registered preflight gates before releasing the queue.

## F2
- claim: Reference-length strata reuse the seed that selected them.
- evidence: experiments/E-0176/code/analyze176.py:53–65; one of two A0 observations in the capped bin is capped by construction.
- consequence: Length-specific restore effects can reflect selection even under a null intervention.
- fix: Define bins with one reference seed and estimate with the other, then swap and cluster by item.

## F3
- claim: MATH verdicts measure stopping more than reasoning, and no analysis separates gold-found-but-not-stopped caps
- evidence: E-0170 fin.md:15-17 finished accuracy 96-97 % in all arms so accuracy ~ 1 - cap; E-0153-p5 reading:3 48.2 % of cap gap has gold answer present; E-0176 report.md:8 analysis lacks this split
- consequence: width/codec gains and any cap-based price may optimise exit behaviour, which G-106 says must be shown causally first
- fix: before E-0176 scoring, add gold-boxed-before-cap per arm and transition to analyze176.py and store full text; re-lock

## F4
- claim: The width trial has limited resolution for its own forecast.
- evidence: process/ideas/1220-0719-G_80-S1/trial.md:12,38; forecast +4/+3 pp versus simultaneous half-widths 4.22/3.53 pp or larger.
- consequence: A failed superiority test can retire a useful model without excluding its predicted gain.
- fix: Keep the adoption gate and distinguish excluded forecast from unresolved superiority in the retirement decision.

## F5
- claim: E-0174 A1 cannot pass its 18 GPU-h gate at decode cadence; p4 qualification only confirms arithmetic
- evidence: fork174.py:1-4 token-by-token replay; p1.md:7 768 moves, 256 rollouts, 8,047 tok; 768*256*8047*0.5*2 = 1.58G tokens / 3,648 tok/s (E-0170-fin reading:8) = 120 GPU-h, 73 GPU-h even at 6,000 tok/s, vs gate 18
- consequence: S4, the plan's only new width-pricing method, is unreachable; Slurm slots and executor calls go to a foregone stop
- fix: apply E-0174's Stop-if now on this projection unless p4 measures >= 24k forced tok/s; move the pricing idea to a one-pass-per-plan quantity

## F6
- claim: S2's state-at-K3 branch is already decided by randomized interventions on file; its new information (KV-only, interaction) is underpowered
- evidence: cap_table.md:3,8 widths alone 72.2 -> 31.7 % caps at fixed K3; fin.md:15-16 codec alone 46.5 -> 28.7 %; E-0176 360 MATH/183 Zebra x2 seeds, paired SE ~2/3 pp, sup-t MDE ~7/10 pp
- consequence: a trivial forecast passes the go line and S3/S4 follow automatically; a few-pp KV effect reads as absent
- fix: freeze before scoring that the decision rests on the KV-only and interaction cells, with their MDE, and that unresolved KV is not 'no KV effect'

## I1 (idea)
- Measure cross-seed reproducibility of signed correct rescues to distinguish stable prompt susceptibility from sampling-dependent rescue.
- test: Compare paired rescue products against within-difficulty shuffled seed-two products on E-0170 rows. Reject stable susceptibility if the excess has no positive paired lower bound.; cost: Existing two-seed rows, CPU analysis, zero GPU-hours.

## I2 (idea)
- State quantization noise acts like a higher sampling temperature at the exit decision; price a plan by the logit variance it injects on its own rollouts
- test: DB7/K3 at ~25 % lower sampling temperature on the E-0176 MATH panel, one seed; reject if the cap reduction is < 1/3 of the DB7-A0 cap gap or caps rise; cost: ~0.5 GPU-h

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

