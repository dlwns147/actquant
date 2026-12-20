# Research review 1220-0840 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: before a run: trial of 1220-0719-G_80-S1 written, trial of 1220-0719-G_80-S2 written.
Reviewers: codex, claude (Gemini's share today is used (25 calls, 6 % a day left of 39 %): Gemini sits out).

Answer every finding in ONE decisions.jsonl row at the next regular check: {"review": "process/review/1220-0840", "taken": ["F1"], "not": {"F2": "why, with the file"}}. A finding not taken goes to the next plan (process/review/open.md, read by both plan authors and the referee).

## F1  NOW: the running step may be invalid
- claim: A1 and B2 cannot identify edge bias versus unchanged-content noise.
- evidence: E-0173/code/dithlib170.py:53–86; both direct decoders have variance 4s²r(1-r) under uniform phase.
- consequence: The S2 decision table can assign a causal mechanism that neither contrast isolates.
- fix: Keep accuracy comparisons, withdraw causal flags and test endpoint bias alone.

## F2
- claim: S2's falsifiers cannot resolve the effects it forecasts on ZebraLogic
- evidence: S2 trial.md:12,38,40,54: SR-q forecast +1.79 over 78.21 with SE about 1.6, so P(lower bound > 0) about 0.2; B2 retired only if observed gain < 2-3.1 = -1.1 pp, so it survives a true zero
- consequence: SR-q is killed about 80 % of the time even if right, B2 survives a null, and the C1 vs C2 attribution is a coin flip
- fix: freeze before scoring that ZebraLogic is a non-inferiority guard (lower bound > -2 pp) and read C1/C2 only from the paired 107-row finished-wrong transitions, not from the arm verdicts

## F3
- claim: The same E-0172 panel is promised for development and untouched confirmation.
- evidence: 1220-0719-G_80-S1/trial.md and S2/trial.md, Units; 441 versus 930 MATH items.
- consequence: Confirmation loses independence and precision.
- fix: Designate E-0172 development only and reserve a disjoint confirmation manifest.

## F4  NOW: the running step may be invalid
- claim: E-0174 qualifies prefill replay as decode replay.
- evidence: E-0174/code/fork174.py:3,41–56,127–137; E-0169/code/p1/chunk169.py:20; 8192 generated tokens get roughly 64 versus 8192 rounds.
- consequence: Both the exit price and its feasibility estimate can describe the wrong recurrence.
- fix: Preserve the prompt boundary and replay generated tokens through the live per-token queue. Compare against recorded decode before timing.

## F5  NOW: the running step may be invalid
- claim: E-0173's SR-q and B2 arms start with a deterministic one-sided rounding at t=0 (SR-q always rounds up, B2 always rounds down) that their shared control quad does not have, so the S2 contrast is confounded
- evidence: E-0173/code/dithlib170.py:56-65 and patch173.py:17: P_t=t²φ+tψ gives u=0 at t=0, rule z=l+2 if u<r rounds up every element with r>0, mean bias +1 half-step; B2 with d=-1/2 maps y in [-1,1) to -1; quad decodes z+1, unbiased; E-0173/results/probes/p2.md:4 records u=0 at t=0
- consequence: SR-q or B2 can be retired at the t=63 replay gate or lose on accuracy because of a phase bug, and the C1/C2 attribution and the G-105 contest are decided on a defect
- fix: use P_{t+1} (or any per-element offset at t=0) for DM 3/4, add a t=0 bias check to selftest173, re-hash the lock before the queued jobs 1845391-4 start

## F6
- claim: A1's forced replay quantizes the state at 128-token piece ends, while the decode that produced the rollouts and the verdict re-encodes every step, so exit-hazard prices are measured on a different error process; E-0174 p2's oracle compares replay with replay only
- evidence: E-0169/results/probes/path.md:7 (piece-end encode); E-0174/results/probes/p2.md:12-16; E-0170 fin reading:8 (codec cost per token, one encode per decode step); quad vs nearest per-step rule = +16.29 pp MATH
- consequence: even if p2 passes its 18 GPU-h gate, A1 prices heads on about 1/16 or fewer of the rounding events that cause caps; a win or a loss says nothing about the claimed C2 mechanism
- fix: add to E-0174 p2 an oracle stage comparing replay q_t with decode-time q_t on identical tokens; if they disagree, close A1 as built

## I1 (idea)
- Remove only the analytic endpoint contraction from quad during oracle replay, preserving its interior noise.
- test: On both E-0170 captures compare corrected quad, quad and direct decode. Reject endpoint contraction as the main state-error explanation if correction recovers little of direct decode's improvement.; cost: Estimated 0.2–0.5 GPU-h using the E-0173 replay budget.

## I2 (idea)
- Cadence contrast on identical histories: forced-replay stored DB7 capped rollouts once at the decode re-encode cadence and once at the 128-token piece cadence (same bits, same tokens), and compare the post-boxed exit probability p(</think>); this isolates accumulated rounding from width error for G-106
- test: 16 stored capped DB7 rollouts, paired window-summed q_t; reject 'rounding count suppresses exit' if the paired difference is within 2 SE of 0; cost: <1 GPU-h using E-0170's per-write torch replay; no generation

