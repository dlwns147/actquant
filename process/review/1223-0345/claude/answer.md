# Research review 1223-0345

## Recommendation

**Continue the current course: score stage 3, finish the stage 4 cells, and do not open a new state-side design until both are read. Add one measurement on the idle RTX PRO 6000 pool: carry read-shaped rounding to the attention KV cache, offline first.**

The last six hours produced the project's first own method that wins at equal bytes. RSR reaches 89.6 % against 83.8 % for HX1017 + quad on the 634 items, +5.8 [3.5, 8.2], with exact state at 92.4 % (`E-0190/results.jsonl` r16). The running steps are the right ones and I found no fact on file that invalidates them.

The KV addition follows from where the remaining headroom sits:

- **State side.** RSR is 2.8 points [0.8, 4.9] below exact at 7 MB. The whole compressed state is 7 MB of a 124.4 MB footprint at 16,384 tokens (`E-0190/plan.md:124`).
- **KV side.** Moving from 3-bit to 2-bit KV is worth 33.5 MB: S7/KV3 124.4 MB against S7/KV2 90.9 MB (`plan.md:124`). That is about five times the entire compressed state.
- **Same principle.** A key's rounding error is read as qᵀe, the same quadratic form in a read covariance that RSR minimises. Keys are written once, so there is no erase or decay to model and no cross-write build-up.

The joint deliverable D1 is judged at equal measured memory, so a rounding rule that lets KV2 behave like KV3 would move D1 more than any further state-side gain. Nobody has measured it here.

### Cheapest decisive test for the KV alternative

1. **Size the prize from stage 4, at no extra cost.** F3 − F2 (FP16 state, KV3 against KV2) and S7/KV3 − R2 give the accuracy lost by dropping KV to 2 bit. These cells are already running or queued (r30–r32, then R2).
2. **Offline replay, about 1 GPU-h.** On recorded histories, at KIVI g128 2-bit with unchanged bytes, compare three key-rounding rules:
   - nearest;
   - read-shaped, weighted by the calibrated E[qqᵀ] per attention head at rank 8;
   - the sign-broken control (FLIP), which E-0190 showed is the control that isolates the directions.
   
   The readout is attention-logit error and late KL to FP16 KV on the 18 long forced texts.
3. **Behaviour, only if step 2 separates read-shaped from FLIP.** Run one arm through the stage-1 harness (80 Zebra items × 3 seeds, about 20 minutes wall on four GPUs), since read error alone has misordered arms before.

This does not conflict with "state first" (G-81) or the 12-23 instruction that the joint plan is the main goal: it uses idle GPUs and delays nothing on the state line.

### What each outcome changes

- **Stage 3, HXR − DBR above 3 points.** The partner's preview makes this likely: 435 against 403 finishes of 478 on six chunks (`partner/p6.md`). Finishes are not graded accuracy, and the frozen rule waits for grading. If it holds, the width cost under RSR is the G-80 deliverable and worth about 6 points at 7 MB.
- **Stage 3, below 3 points.** DB7 + RSR is the benchmark-free state plan and the state line is essentially finished at 7 MB. Effort then moves to the joint cells and the published comparators.
- **Stage 4, KV2 loses 3 points or more to KV3 at fixed state.** The KV rounding prize is real; run the offline replay with priority.
- **Stage 4, KV2 about equal to KV3.** KV2 becomes the default, FP16 + KV2 (109.1 MB) undercuts S7/KV3, and the state question becomes what 18 MB of state compression buys at KV2 (R2 against F2).

### If stage 3 triggers the width cost

Two facts on file should shape it before any design work, because every earlier price failed (E-0182, E-0183, E-0185 r40).

- **Lifetime weighting carries information that Eq. 8 lacks.** Rounding weighted by E[qqᵀ] alone gave read error 1.121 × HX; the Gramian with erase and decay gave 0.647 (r2). DB7 is a DP on Eq. 8, a one-step cost.
- **Read and KL measures failed across rounding types, not within one.** The late-KL forecast was wrong only on the three pairs involving the quad arm; it called the large DPM4/DB7 gap correctly (r23). A cost measured closed-loop under RSR for every head compares within one rounding type.

Before any generation, check on CPU whether a DP on the candidate cost moves bits where HX1017 differs from DB7. If it does not reproduce that structure, it will not close the gap. Then use the stage-1 harness on the new plan against HXR and DBR, and only then the 634 items.

### Comparison

| Direction | What six hours could establish | My priority |
|---|---|---|
| Continue stages 3 and 4 as frozen | Whether a benchmark-free plan suffices under RSR; whether compressed state beats FP16 state + KV2 | Primary, already running |
| KV read-shaped rounding, offline | Whether the RSR principle transfers to the 94 % of bytes that are KV | Add now on the idle pool |
| Width cost under RSR | The G-80 model, about 6 points if the preview holds | Next, only if stage 3 says so |
| Harden the RSR claim | Published comparators, speed, second seed | Required before any "best" claim; see below |

## Progress

### Last six hours (21:45 to 03:45)

This was the fastest idea-to-verdict cycle in the three days.

- **21:51–22:2x, E-0187 step 6c.** Stopping quantization 4,096 tokens late still rescues: +630 tokens [458, 798], closed 75 → 95 % (`RESEARCH.md` Now). The failure is sustained by arriving error and stays reversible.
- **23:00–23:42, RSR proposed and gated offline.** Three blind idea answers replaced the PI's rotation question with rounding at fixed widths. Stage 0 passed: read error 0.647 × HX [0.612, 0.684].
- **00:39, stage 1.** RSR is 1,258 tokens [970, 1,556] shorter than HX and 1,025 [760, 1,308] shorter than FLIP at matched state error. It removes 88 % of the cost of later writes.
- **01:01, BDR control.** The published write-direction rule on this codec is 1,827 tokens longer than HX, despite read error of 0.934 × HX. Read error as a general predictor is refuted.
- **01:55, stage 2 WIN.** MATH +15.9 [6.8, 25.0], Zebra +4.2 [2.0, 6.6]; cap hits 14.5 → 8.5 %; length equal to exact.
- **02:16–03:35.** Stage 3 and stage 4 launched after two Codex consults.

### What the last chosen direction established

- **D1 (late stop): answered.** See 6c above.
- **D2 (gain against noise split): not run as specified.** The log says it "needs new hook code" (`E-0187/log.md:195`), and E-0190 opened instead. That was a good trade. E-0190 r20 also bears on D2's hypothesis: BDR shrinks the accumulated state along itself by 2.1 points [1.8, 2.3] more than HX and is the arm that lengthens most, while RSR and FLIP shrink it by only 0.2 points. That is consistent with loss of stored content being the damaging property. It rests on one arm and is not a test.
- **Left open:** why RSR works in free generation. Offline, about 60 % of its gain over HX is cross-write cancellation, yet FLIP has more cancellation and no behavioural gain (`plan.md:71-73`). The clean statement is narrower: single-write error in the calibrated read directions is what reaches behaviour.

### Over three days

On 12-20 the best result was an existing allocation plus an existing codec (the user's complaint, G-107). By 12-21 every own price had been rejected. On 12-22 the project found that the gap to exact is non-termination driven by arriving write error. On 12-23 it has a method built from that cause that recovers about two thirds of the gap at unchanged bytes.

### Root cause of the earlier stall, and what fixed it

The stall was the missing fast link between an error measure and free-generation behaviour. The step-6b harness supplied it: a causal, free-generation answer in about 20 minutes. Two things then made ideas arrive faster:

- The idea round asked for a method attacking a measured cause (+1,422 tokens from later writes) and not for a cost.
- A matched control (FLIP) was built in from the first run.

Keep both habits. The KV test above reuses them.

## Points that change the next steps

- **Speed is unmeasured and due.** The plan deferred speed until after stage 1 (`plan.md:29`); stages 1 and 2 have passed. RSR adds 9.0 ms per step at 48 rows, unoptimised (`log.md:27`). By my arithmetic the whole step budget at 6,000 tok/s with 48 rows is 8 ms. The inner loop is sequential over rows but independent per column, so one kernel should hold it; I have not verified that and G-97 requires the measured figure.
- **Published comparators.** STEP, PACE and LeapQuant have not run on these 634 items, so G-80 is not met as written (`RESEARCH.md` Now). LeapQuant targets 8-bit state per its abstract, so a 7 MB version is a deviation to state. GGA+PW at 25.4 % with forced FP16 heads may be a handicapped baseline at this budget; the E-0177 comparisons at 9.1 and 10.9 MB are the fairer frame for STEP and PACE.
- **RSR composes with any width plan.** The stage 3 contrast DBR − DBQ is the first check (25 more finishes of 478 in the preview). Showing it improves each published plan would be a stronger and simpler claim than one plan winning.
- **Stage 4 mixes two factors.** The F arms use unquantized prefill; the S7 arms carry HX-rounded prefill and RSR starts only at the first decode write (`plan.md:80, 120`). R2 − F2 therefore includes prefill rounding. The plan states this; keep it beside the verdict.
- **One seed, 88 MATH items.** The pooled win is 86 % Zebra. A second seed on the MATH chunk costs under 1 GPU-h.

## Uncertainties

- I read logs, plans and result lines only; no raw rows on `/data-store1`.
- The 8 ms step budget and the kernel judgement are my estimates.
- I could not confirm from abstracts that no paper already does read-weighted rounding of KV at fixed bits. The nearest I opened:
  - HeadQ (2605.03562) stores a low-rank side code, so it adds bytes; it is withdrawn.
  - QuantWM (2609.26425) compensates along dominant query directions on video models; its abstract does not say whether it stores extra data.
  - NOVA-KV (2608.04074, already in `facts.md`) uses a query second-moment transform with VQ. I saw only a search snippet in this session.
  
  A full-text check of these three is needed before any novelty claim.
- 2612.11997 studies non-termination under weight compression only and reports that forcing an answer recovers a median 20 % of lost accuracy. It does not cover recurrent state, so the mechanism here stays distinct. I read its abstract only.
- The KV prize may be zero if stage 4 shows KV2 already matches KV3.

Sources:
- [How Compression Breaks Long Chain-of-Thought (arXiv 2612.11997)](https://arxiv.org/abs/2612.11997)
- [LeapQuant (arXiv 2609.38166)](https://arxiv.org/abs/2609.38166)
- [HeadQ (arXiv 2605.03562)](https://arxiv.org/abs/2605.03562)
- [QuantWM (arXiv 2609.26425)](https://arxiv.org/abs/2609.26425)
- [Spend Bits Where Queries Look (arXiv 2608.04074)](https://arxiv.org/abs/2608.04074)

```review
direction: {next: "Continue: score E-0190 stage 3 on its frozen 3-point rule and finish stage 4 (F2, F3, then R2 or RH2). On the idle RTX PRO 6000 pool, test read-shaped rounding on the attention KV keys offline (nearest vs E[qq^T]-weighted rank 8 vs sign-broken FLIP control, KIVI g128 2 bit, unchanged bytes). Start a width cost under RSR only if stage 3 gives HXR - DBR above 3 points, and check on CPU that its DP reproduces where HX1017 differs from DB7 before any generation. Measure RSR tok/s in the packed engine now.", why: "RSR recovered two thirds of the state loss at unchanged bytes, leaving 2.8 points on a 7 MB state inside a 124.4 MB footprint; KV3 to KV2 is 33.5 MB and a key's error is read through the same quadratic form, so the same principle on KV can move the joint deliverable more than further state work.", evidence: "E-0190/results.jsonl r16 (89.6 vs 83.8, +5.8 [3.5, 8.2]; exact 92.4; RSR - exact -2.8 [-4.9, -0.8]), r8 (HX - RSR +1,258 [970, 1,556]; FLIP - RSR +1,025 [760, 1,308]), r14 (BDR +1,827 at read error 0.934), r2 (RSR-Q 1.121 vs RSR-W 0.647), r23 (late KL wrong only on quad pairs); plan.md:124 (124.4 / 109.1 / 90.9 / 142.6 MB); partner/p6.md (finishes 378 / 403 / 435 of 478); log.md:27 (9.0 ms per step at 48 rows)", test: "Stage 4 F3 - F2 and S7/KV3 - R2 size the KV2 loss; then offline replay of the three key-rounding rules on recorded histories: read-shaped vs FLIP on attention-logit error and late KL to FP16 KV on the 18 long forced texts; if separated, one stage-1 harness arm (80 Zebra items x 3 seeds).", cost: "Stage 3 and 4 already funded; KV offline replay about 1 GPU-h; harness arm about 1.5 GPU-h; tok/s measurement under 0.5 GPU-h; CPU check of the width cost minutes.", decide: "if KV2 loses 3 points or more to KV3 and read-shaped beats FLIP offline by CI then run the harness arm and make KV rounding part of the joint design; otherwise keep KV at KIVI and put the next effort on the stage 3 branch: above 3 points build the closed-loop width cost under RSR, below 3 points adopt DB7 + RSR and run STEP / PACE / LeapQuant on the 634 items."}
blockers: []
```
