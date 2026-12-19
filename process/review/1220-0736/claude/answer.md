I've finished the review. The main concern is that the plan's codec contest leaves out the published method its leading proposal copies. If that proposal wins, the result is a 2-bit replication of a published method, not a codec of the project's own.

**1. Research**

*Question now.* The user's short-term target is a state mixed-precision model that beats the best published state modelling (G-80/G-81, G-94 "왜 모델링안하냐고"). They have also allowed a hardware-friendly codec change at equal bits (G-97, G-104).

*Where the chain stands.* gap → idea → method → test → claim is stuck at **method**. Plan 1220-0719 writes `method: "none"`, `prediction: "none"`, `answer: "none"` (`process/plans/1220-0719-G_80.pi.md:5,9,18`). It has been stuck since E-0169 p5 and E-0170 fin.
- The two largest gains on file came from choices no model predicted:
  - HX1017 beats DB7 by +14.09/+9.80 pp (MATH/ZebraLogic), even though Eq. 8 prices it at 2.88× DB7's cost (`readings/E-0169-p5/reading.md:5,35`).
  - Quad dither adds +16.29 pp on MATH. Its forecast missed by 11.29 pp (`readings/E-0170-fin/reading.md:3,41`).
- Both gains are mostly fewer 16K-token caps (–14.78 and –17.74 pp). Last review's F1 (a finish-probability model) is therefore still open, and the new plan has dropped modelling entirely.

*Is the work in progress good?*
- **S1 (width-cost renewal).** Codex proposes nothing (`ideas/1220-0719-G_80-S1/codex.md:38`). Claude's R1 forecasts 65±4 against HX1017's 61.0 and admits the margin "is about the trial's simultaneous half-width" (`claude.md:51-53`). That is about 17 GPU-h for a test that probably cannot resolve its own effect.
- **S2 (codec).** Codex found the right diagnostic: of quad's 129 wrong ZebraLogic finishes, 107 were correct under DB7 and only 17 were previously capped (`S2/codex_1.md:5`). So the ZebraLogic loss is real damage, not hard rescued items. That makes S2's target sound. Its rivals are not (finding F2).
- **What nobody follows.** No unquantized-state score exists on the current manifests. The only fp32-state arm (75.21/90.00, E-0156, different manifests) hints that ZebraLogic still has 12–20 pp of headroom over quad and HX1017 (`S2/evidence.md:38`). Without that ceiling no recovery fraction is possible, and nobody can tell whether S1's +4 pp is worth chasing.

*What I would do next:*
1. Score a W4/K3/fp32-state arm on E-0172's fresh manifests (about 7 GPU-h).
2. Put the published stochastic-rounding rival into S2.
3. Fix E-0172's tie rule (F1).

**New idea: loop-triggered dither.** Keep nearest rounding by default. Switch a row to quad only once its own output shows a repetition loop, such as a repeated 64-gram (the E-0153 p2 metric).
- **Why it's plausible:**
  - Capped rows under compressed state are mostly confident loops (E-0072: 53–64 loops per 100 capped items, repeat ratio 0.59–0.91).
  - Quad's gain is cap rescue, while its harm hits rows DB7 already got right (107/129).
  - A trigger would keep DB7's 97.5 % finished accuracy on ZebraLogic and still break loops.
  - I found no triggered or conditional dither anywhere in process/, experiments/, knowledge/ or scouts/.
- **Smallest test that shows it wrong:** zero GPU, on the stored DB7 and quad outputs. If under half of the DB7-capped → quad-correct rows show a loop in DB7's text, or loops typically start after about 14K tokens (too late to recover), drop it. Cost: CPU minutes, then about 7 GPU-h per task for one arm.

**4. Operation**

Nothing stopped the research. In `S1/cycle.err`, Codex warns that its thread wants human approval and that `codex exec` rejects such requests, and calls queue at 8/8. Its outputs were still written, so the warnings did no damage. Gemini sat out on quota, leaving the cycles two-voiced.

**5. Usage**

E-0172 (about 30 GPU-h per `S1/claude.md:78`) runs the empty-history selector on at least 16 plans × 512 prompts × 2 seeds. Its last pick led by only 0.586 pp, with no paired SE given. If the top two tie, the frozen tie rule is "lower Eq. 8" (`E-0172/calls/exec_p1.PROMPT.md:8`). That is the same rule that turned A1 into DB7 and lost 14 pp. A likely tie would spend 30 GPU-h to choose by a rule already shown to rank these plans backwards (F1).

**6. Validity**

- quad, iid and HX1017 are all compared against quantized DB7, never against an unquantized-state reference on the same items. This is what blocks "useful gain" from being read as recovery.
- The reported quad speed (2,768 vs 3,648 tok/s) compares windows with different workloads, and 32 bits of per-row bookkeeping overrun the cap (E-0170 reading:11-12). G-97's "하드웨어 친화적" is still unquantified, and the user has not been asked for an allowed slowdown (last review's F6 is still open).
- The user's G-104(b) question was answered from theory only.

```review
findings:
  - {claim: "E-0172's frozen tie rule picks by lower Eq. 8, the rule E-0169 showed ranks DB7 above HX1017 backwards; a tie among 16 plans is likely", evidence: "E-0172/calls/exec_p1.PROMPT.md:8 tie rule = lower Eq. 8; readings/E-0169-p5/reading.md:3,5: last lead 0.586 pp with no SE (paired SEs vs DB7 0.60-0.79 pp), Eq. 8 5.3846/1.8681 = 2.88x yet HX1017 +14.09/+9.80 pp", consequence: "about 30 GPU-h ends in a pick known to be anti-correlated with accuracy, as A1 = DB7 did", fix: "before the run, change the tie rule to 'report the tied set and score its members (or the plan with higher empty-history exit), never Eq. 8'", now: true}
  - {claim: "S2's codec contest leaves out the nearest published method: conditionally unbiased stochastic rounding of recurrent-state writeback (Lost in Rounding); Claude's SR-q is that rule at 2 bits", evidence: "S2/evidence.md:112: 85.6 vs 70.8 % with fewer caps on Qwen3.5-9B; S2 goal.md:2 rivals = nearest and quad only; S2/claude.md:21-23 SR-q objective", consequence: "a win for SR-q would be a 2-bit replication credited as 'a codec of ours', missing G-81's 'beat the latest best published'", fix: "add published SR ported to 2 bits (same hash, no idempotence) as a required S2 arm; a remedy must beat it, quad and nearest", now: false}
  - {claim: "No unquantized-state reference on the current manifests, so no gain can be stated as recovery and S1/S2 headroom is unknown", evidence: "E-0170 reading:15; S2/evidence.md:38: fp32-state 75.21/90.00 only on E-0156 items vs quad 68.44/70.70 and HX1017 66.24/78.21 here", consequence: "cycles chase +4 pp margins that may lie at or beyond the reachable ceiling, or ignore a 12-20 pp ZebraLogic gap", fix: "score a W4/K3/fp32-state arm on E-0172's fresh manifests (~7 GPU-h) before S1/S2 forecasts are frozen", now: false}
idea: {text: "Loop-triggered dither: nearest rounding by default, switching a row to quad only once its output shows a repeated 64-gram loop, keeping DB7's finished accuracy while rescuing loop caps", test: "On stored DB7 and quad outputs: share of DB7-capped -> quad-correct rows whose DB7 text loops, and when the loop starts; drop the idea if under 50 % loop or the median start is after ~14K tokens", cost: "CPU minutes; then ~7 GPU-h per task for one arm on HX1017 widths"}
```
