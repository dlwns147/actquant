I'm a reviewer for **items 1, 6 and 2**. My sources: the user's words (goal_sources G-80/81, G-97, G-104–106), the readings for E-0170 fin and E-0174 p1, the S1 and S2 trial texts, the E-0173/174/175 probes and the E-0173 code. Earlier findings F3, F5 and F6 are left aside. F3 is being handled by plan 0838 S1, which restores FP32 state and BF16 KV. F6 is being handled by E-0175 and plan 0838 S3.

## 1. Research

**Where the chain stands.** The goal (G-81) is a state mixed-precision cost model that beats GGA+PW, PACE and STEP. The cost-model step has been stuck since the E-0169 p5 reading: the incumbent ranking rule (Eq. 8) put DB7 ahead of HX1017, but HX1017 did +14.09/+9.80 pp better on MATH/ZebraLogic. That is the wrong order.

The new idea, A1 in S1 (pricing each head by its effect on reasoning exits along the plan's own rollouts), stalled at the feasibility check. The E-0174 p1 reading projects 46–368 GPU-h against an 18 GPU-h gate. The re-check (p2) is still waiting in the queue.

The largest effect on file comes from changing the codec, not the cost model. Quad dither gives +16.29 pp on MATH (SE 1.15), almost all of it by turning capped answers into finished ones. On ZebraLogic, 81 % of the completion gain is lost to wrong finishes (E-0170 fin reading:3,6). So even if S2 wins, the user gets a better codec, not the cost model G-81 asks for.

**S2 (E-0173) as built is confounded at its first encode.** In `E-0173/code/dithlib170.py:56-65` and `patch173.py:17`, the phase is P_t = t²·φ + t·ψ, which is 0 at t=0 for every element, so u=0. The E-0173 p2 note says the same at line 4.
- **A1 (SR-q)** rounds up when u<r. With u=0 it rounds up every element with r>0. The prompt-end encode therefore becomes a ceiling, with a mean bias of +1 half-step on every element of every 2-bit head.
- **B2** uses quad's encode with d=−½ and a plain decode. That is a floor: y∈[−1,1) maps to −1, a mean bias of −1 half-step.
- **Quad** decodes z−2d = z+1, so its t=0 encode is unbiased.

SR-q is idempotent, so content that is not updated keeps this bias until the gate decay removes it. That is the "C1" mechanism the trial claims SR-q removes. Both remedies differ from their shared control by a one-sided error at t=0 that the control does not have. The Stage-0 gate (relative error at t=63 ≤ 0.3155) or the accuracy rows could then reject SR-q or B2 because of this bug, not because of the rule they are meant to test.

**The S1 forced replay prices under a different error process than the verdict.** `fork174.py` replays rollouts on the 128-token chunk path, which quantizes the state at piece ends (E-0169 `path.md:7`). Decode, which produced the rollouts and produces the verdict, re-encodes on every step (E-0170: one encode per decode step; per-step cost in ops per token). That is at least 16× fewer rounding events in the replay (8-slot queue vs 128-token piece). E-0170 showed that the per-step rounding rule alone is worth 16 pp. The oracle gates in E-0174 p2 (stages B and C) only compare replay with replay, so they cannot catch this.

**Precision against what S2 predicts.** S2 predicts SR-q at +1.8 pp on ZebraLogic over HX1017 nearest (80 vs 78.21), with SE about 1.6. Its falsifier, "ZebraLogic paired lower bound ≤ 0", therefore fires about 80 % of the time even if the forecast is exactly right: P(Z > 1.96 − 1.8/1.6). B2 is retired only if the upper bound excludes a +2 pp gain over quad, which needs an observed gain below about −1.1 pp. Under no effect at all, B2 survives. So the question of edge bias (C2) versus re-encode noise (C1) cannot be decided at n=546.

**What I would do next.**
1. Fix the t=0 phase (use P_{t+1}) and re-run the self-test and replay before any S2 GPU-hour.
2. Make S1 forks replay at decode cadence, or drop A1.
3. Put plan 0838's restore factorial ahead of both.

## 6. Validity and the user's requests

- **G-106** (did state or KV error cause the answers not to end?) is taken up correctly by plan 0838 S1. But E-0174 p2 can still hand A1 into "finish frozen S1" (E-0174 reading, "outcomes") before that restore evidence exists.
- **G-105** (must test and beat 2609.39185) is in E-0175, which is not launched. The S2 trial's own decision rule would name SR-q "the candidate codec" without it. Plan 0838 S3 repairs this only at plan level.
- There is still no unquantized reference, so no gain can be stated as recovery.

## 2. Process

**One check saved work.** The A1 selection claimed about 12 GPU-h. The E-0174 p1 reading recomputed 1.58 B variant-tokens per iteration and showed 46–368 GPU-h at zero GPU cost. That stopped roughly 20 GPU-h before any calibration was spent.

**One check caught the bug and it was explained away.** E-0173's p1 self-test failed exactly at t=0. The p2 diagnosis (`p2.md:4`) correctly found the fp32-ulp test artifact. It even wrote "at t=0, u_quad is 0 for every element", but then weakened the test instead of seeing that this makes the SR-q first encode a ceiling.

**Last review is unanswered.** There is no decisions row for review 1220-0736 yet, and no `process/review/open.md`, while S1 and S2 went on to trials.

**New idea: replay-cadence contrast.** On the same stored DB7 rollouts, compare a forced replay at the decode cadence with one at the 128-token piece cadence. Bits and tokens stay identical; only the number of rounding events changes. Measure the exit probability p(`</think>`) after the first `\boxed` answer. If it drops strongly at the decode cadence, accumulated rounding (not the width alone) suppresses exits. That answers G-106 with no sampling noise, and also says whether A1's replay can price anything. I found no cadence-contrast replay on stored rollouts in the records. Plan 0838 S2 swaps caches instead.

```review
findings:
  - {claim: "E-0173's SR-q and B2 arms start with a deterministic one-sided rounding at t=0 (SR-q always rounds up, B2 always rounds down) that their shared control quad does not have, so the S2 contrast is confounded", evidence: "E-0173/code/dithlib170.py:56-65 and patch173.py:17: P_t=t²φ+tψ gives u=0 at t=0, rule z=l+2 if u<r rounds up every element with r>0, mean bias +1 half-step; B2 with d=-1/2 maps y in [-1,1) to -1; quad decodes z+1, unbiased; E-0173/results/probes/p2.md:4 records u=0 at t=0", consequence: "SR-q or B2 can be retired at the t=63 replay gate or lose on accuracy because of a phase bug, and the C1/C2 attribution and the G-105 contest are decided on a defect", fix: "use P_{t+1} (or any per-element offset at t=0) for DM 3/4, add a t=0 bias check to selftest173, re-hash the lock before the queued jobs 1845391-4 start", now: true}
  - {claim: "A1's forced replay quantizes the state at 128-token piece ends, while the decode that produced the rollouts and the verdict re-encodes every step, so exit-hazard prices are measured on a different error process; E-0174 p2's oracle compares replay with replay only", evidence: "E-0169/results/probes/path.md:7 (piece-end encode); E-0174/results/probes/p2.md:12-16; E-0170 fin reading:8 (codec cost per token, one encode per decode step); quad vs nearest per-step rule = +16.29 pp MATH", consequence: "even if p2 passes its 18 GPU-h gate, A1 prices heads on about 1/16 or fewer of the rounding events that cause caps; a win or a loss says nothing about the claimed C2 mechanism", fix: "add to E-0174 p2 an oracle stage comparing replay q_t with decode-time q_t on identical tokens; if they disagree, close A1 as built", now: false}
  - {claim: "S2's falsifiers cannot resolve the effects it forecasts on ZebraLogic", evidence: "S2 trial.md:12,38,40,54: SR-q forecast +1.79 over 78.21 with SE about 1.6, so P(lower bound > 0) about 0.2; B2 retired only if observed gain < 2-3.1 = -1.1 pp, so it survives a true zero", consequence: "SR-q is killed about 80 % of the time even if right, B2 survives a null, and the C1 vs C2 attribution is a coin flip", fix: "freeze before scoring that ZebraLogic is a non-inferiority guard (lower bound > -2 pp) and read C1/C2 only from the paired 107-row finished-wrong transitions, not from the arm verdicts", now: false}
idea: {text: "Cadence contrast on identical histories: forced-replay stored DB7 capped rollouts once at the decode re-encode cadence and once at the 128-token piece cadence (same bits, same tokens), and compare the post-boxed exit probability p(</think>); this isolates accumulated rounding from width error for G-106", test: "16 stored capped DB7 rollouts, paired window-summed q_t; reject 'rounding count suppresses exit' if the paired difference is within 2 SE of 0", cost: "<1 GPU-h using E-0170's per-write torch replay; no generation"}
```
