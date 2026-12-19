# Research review 1220-0736 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: before a run: plan 1220-0719-G_80 agreed.
Reviewers: codex, claude (Gemini's share today is used (23 calls, 7 % a day left of 46 %): Gemini sits out).

Answer every finding in ONE decisions.jsonl row at the next regular check: {"review": "process/review/1220-0736", "taken": ["F1"], "not": {"F2": "why, with the file"}}. A finding not taken goes to the next plan (process/review/open.md, read by both plan authors and the referee).

## F1
- claim: Quad damages easy completed answers despite a positive pooled ZebraLogic result.
- evidence: E-0170/results/fin/rows170.jsonl.gz: two-house grids −50/400, remaining grids +75/692, 2×2 −14/80 with zero caps in either arm.
- consequence: A pooled win can conceal systematic damage and reward the wrong rounding mechanism.
- fix: Freeze grid-stratified paired rescue and damage contrasts before S2 scoring.

## F2
- claim: The selector rotation permits Gemini to judge despite its proposal-only assignment.
- evidence: process/directives.md D-153; scripts/idea.py:39,300–315; PROCESS.md Idea cycle.
- consequence: A scheduled selection can violate the recorded role constraint.
- fix: Exclude Gemini from selector rotation while D-153 applies.

## F3
- claim: No unquantized-state reference on the current manifests, so no gain can be stated as recovery and S1/S2 headroom is unknown
- evidence: E-0170 reading:15; S2/evidence.md:38: fp32-state 75.21/90.00 only on E-0156 items vs quad 68.44/70.70 and HX1017 66.24/78.21 here
- consequence: cycles chase +4 pp margins that may lie at or beyond the reachable ceiling, or ignore a 12-20 pp ZebraLogic gap
- fix: score a W4/K3/fp32-state arm on E-0172's fresh manifests (~7 GPU-h) before S1/S2 forecasts are frozen

## F4
- claim: S1 authors use different incumbent scores for the changed MATH population.
- evidence: E-0172/results/lock/mathman172_info.json: 441 items. S1 claude.md:89 reweights HX1017 to 61.0, codex.md:33 uses 66.24.
- consequence: The admission threshold differs by 5.24 points, exceeding the illustrative 4.22-point half-width.
- fix: Use one frozen target population and reweighted control forecasts for every admission calculation.

## F5  NOW: the running step may be invalid
- claim: E-0172's frozen tie rule picks by lower Eq. 8, the rule E-0169 showed ranks DB7 above HX1017 backwards; a tie among 16 plans is likely
- evidence: E-0172/calls/exec_p1.PROMPT.md:8 tie rule = lower Eq. 8; readings/E-0169-p5/reading.md:3,5: last lead 0.586 pp with no SE (paired SEs vs DB7 0.60-0.79 pp), Eq. 8 5.3846/1.8681 = 2.88x yet HX1017 +14.09/+9.80 pp
- consequence: about 30 GPU-h ends in a pick known to be anti-correlated with accuracy, as A1 = DB7 did
- fix: before the run, change the tie rule to 'report the tied set and score its members (or the plan with higher empty-history exit), never Eq. 8'

## F6
- claim: S2's codec contest leaves out the nearest published method: conditionally unbiased stochastic rounding of recurrent-state writeback (Lost in Rounding); Claude's SR-q is that rule at 2 bits
- evidence: S2/evidence.md:112: 85.6 vs 70.8 % with fewer caps on Qwen3.5-9B; S2 goal.md:2 rivals = nearest and quad only; S2/claude.md:21-23 SR-q objective
- consequence: a win for SR-q would be a 2-bit replication credited as 'a codec of ours', missing G-81's 'beat the latest best published'
- fix: add published SR ported to 2 bits (same hash, no idempotence) as a required S2 arm; a remedy must beat it, quad and nearest

## I1 (idea)
- Use nearest rounding for the first 128 decode updates, then enable quadratic subtractive dither.
- test: On both existing captures reject if early error exceeds nearest or the step-255 and step-511 reductions fall below 20% versus nearest. Check the switching boundary exactly.; cost: Estimated 2–5 GPU-minutes for replay, no benchmark generation.

## I2 (idea)
- Loop-triggered dither: nearest rounding by default, switching a row to quad only once its output shows a repeated 64-gram loop, keeping DB7's finished accuracy while rescuing loop caps
- test: On stored DB7 and quad outputs: share of DB7-capped -> quad-correct rows whose DB7 text loops, and when the loop starts; drop the idea if under 50 % loop or the median start is after ~14K tokens; cost: CPU minutes; then ~7 GPU-h per task for one arm on HX1017 widths

