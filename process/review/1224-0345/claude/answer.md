# Research review 1224-0345

## Recommendation

**Decide what the score measures before pricing any cut: apply the step 3a forced close to the capped texts of the recorded static cells (S7/KV2, S7/KV3, FP16/KV3), per task, alongside r19/r21. Keep step 4 / 4b running.**

Three facts on file make this the first decision under the goal set at 02:20.

1. **At 99 MB the KV-only rival already takes almost all the room.** Static KV2 scores 84.2, one-layer-at-a-time narrowing (FWD) 89.1, and never narrowing (NOSW, over the cap) 89.9 (`E-0193/step1.txt`). That leaves 0.8 pooled points, about 5 items of 634, above an arm that is not yet PM-KVQ. On the 121 forked texts FWD − NOSW is −4.1 [−10.6, 1.7]. The acceptance test ("beat progressive KV alone") cannot be shown inside that gap with one seed. No order or cost for KV cuts can earn more than this at this cap, however good.

2. **The exact state is the worst state on MATH.** FP16/KV3 scores 69.3 on MATH against 86.4 for the 7 MB codec, while on ZebraLogic it scores 93.6 against 90.1 (`process/consults/1224-0230/bound.txt`). E-0192 explains the sign: forgetting alone makes the exact model close 58.2 against 43.8 and be right 33.1 against 20.0 (step 5b, r38). On MATH, "accuracy at cap 16,384" is therefore largely a measure of whether the model leaves its thinking.

3. **Forced to close, never-ending MATH texts are right about 80 % of the time**, narrowed or not: 81.8 against 77.3 of 22 (`step3a.txt`). The answer is on hand and not delivered. ZebraLogic is the opposite: 4.9 / 2.4 % of 41, with censoring still open (partner p3).

Put together, my inference (not a result on file) is that about half of every gap the project has ranked plans by is a delivery effect. MATH is 15 of the 34 items between static KV2 and KV3. A one-line control, forcing `</think>` near the budget, may remove it. That control is published as budget forcing in [s1 (2501.19393)](https://arxiv.org/abs/2501.19393). By `prompts/gap.md`, a deficit that a simple control removes is an engineering issue, and the control becomes part of the strongest rival.

The same observation prices the state half of the goal. Taking the best cell per task (FP16 state on ZebraLogic, S7 on MATH) gives about 92.6 pooled against 89.6. That is roughly +3 points, the only room on file larger than the KV-order room. It exists only if the −17 on MATH is a delivery effect.

## The cheapest decisive test

- **What:** teacher-force the recorded tokens of every capped text in S7/KV2, S7/KV3 and FP16/KV3 to 14,336 cached tokens, force `</think>`, and continue to the original limit. This is the step 3a method with the p3 amendment, so the code exists (`code/mk193x.py`, `score193x.py`).
- **Size:** roughly 200 rows, about 1.5–2 GPU-h, in one job from a shared prefix (the speed note at log 02:36).
- **Read per task, paired on items, natural score beside forced score.** Freeze before output.

**Outcome A, delivery on MATH.** Under forced close the MATH gap S7/KV2 − S7/KV3 falls to a third or less of its 17.1 points, and FP16/KV3 − S7/KV3 rises from −17 to above −6. Then:

- Report both scorings, and ask the user whether a budget-forced close enters the suite and the rivals. The D-086 scorer counts capped as 0, so this is the user's call.
- The cost of a cut is priced on lost progress, which is the ZebraLogic pattern. There K-only narrowing costs 8.6 [1.4, 17.1] and V-only 0.0 (`step3b.txt`). Step 4's attention-shift cost is the right candidate and is validated on ZebraLogic.
- The held joint arm gets the mechanistic reason the user asked for. A precise state early gains on ZebraLogic without the MATH penalty, so the forecast for JOINT-FWD − FWD moves from +0.5 (plan, step 2) to about +3. That is the claim-bearing comparison of the new goal.

**Outcome B, gaps survive forced close.** Lost progress is real on both tasks. Continue steps 4 / 4b to the held-out one-layer test as planned. Fact 1 then still stands: the claim cannot come from KV order at 99 MB, and the user must be told the room is under 1 point unless the cap, length limit or floor moves.

**ZebraLogic rows still censored after continuation** are counted apart, as the plan already says.

## Compared with continuing, and with the strongest alternative

**Continuing (steps 3a extension, 4, 4b).** This is good work at high speed, and I would not stop any of it. Two limits:

- It measures the mechanism on 121 texts selected at one fork. It does not ask whether the 634-item score that defines success is a memory effect.
- Step 4b's push out of the recent window is published as the Jensen bias, with a zero-byte correction, in [2605.26266](https://arxiv.org/abs/2605.26266). The project's own E-0065 correction returned nothing. If the correction works here, it raises static KV2 and narrows the dynamic room further. Run it, but read it as strengthening the rival.

**Strongest unmeasured alternative: the joint arm (JOINT-FWD − FWD), held by the user at 02:58.** The cheapest observation that could change its standing is a subset of the test above: the roughly 28 capped FP16/KV3 MATH texts under forced close, well under 0.5 GPU-h. If two thirds or more are right, the joint arm's forecast changes sign, and it stops being a "loose plan comparison".

**PM-KVQ at 99 MB** is not worth buying before this. Its computed schedule is 4 bit until about 9,600 tokens, then 2 bit everywhere (`knowledge/literature/2505.18610.md`). That sits between BULK (87.4) and FWD (89.1) unless something surprising happens.

## Progress

**Last six hours (21:45 to 03:45).**

- *Last review's choice ("both").* D1's exact-law compensation ran. W5S fully compensated closes 42.8 against exact 43.8, but the same correction broke HX1017 (13.0), as recorded in `E-0192/plan.md` under "Known". D2's promotion / demotion split was cancelled unread at 22:51 on the user's word (`E-0191/log.md:343`), so it remains untested.
- *E-0192 established causes at fixed widths:*
  - W5S fails by the weak update. Curing it without overshoot lifts closing 30.8 → 45.0, +14.2 [9.8, 19.0], and right answers by +10.0 (r19/r20).
  - That explains about two thirds of the HX1017 − W5S closing gap (HC − WC +5.8 against 16.5).
  - HX1017's surplus over exact is its 2-bit forgetting (LHa, LUa).
  - The 2-bit loss of old content is clipping at ±3 s (`clip3b`).
  - DB7's harm sits in its 491 two-bit heads (step 6) and is mostly not the mean law (step 7: 1.8 of 10.2, OPEN).
  - The researcher corrected their own novelty claim against [2612.29580](https://arxiv.org/abs/2612.29580) (log 23:44).
- *E-0193, opened 02:23:* bound table, value-checked in-place narrowing (r7), step 1 (order matters, spreading helps), step 3b (K and V both; task split), step 4 smoke. A dither-phase fault in the state conversion was caught before any joint output (log 02:56).

**Three days.** RSR lifted HX1017 to 89.6 at 7 MB (12-22/23). The write law was measured and causally tested (12-23/24). The goal was replaced on 12-24.

**Left open:**

- No cost model exists for either part.
- Everything on state closing is on non-benchmark prompts.
- PM-KVQ and BreadthKV have not been run.
- Bytes are computed, not measured. FWD/BWD need a shared pool that is not built.

**Root cause of the stall.** Testing speed is not the constraint: about 45 E-0192 runs and 22 E-0193 runs in four hours, with frozen rules and partner catches taken. The weak link is the choice of problem and endpoint. Under the constraints on file (no eviction, 2-bit KV floor, cap 16,384), the feasible window is 98 to about 128 MB. Inside it the whole prize is 84.2 → about 90, and the simplest progressive arm takes 4.9 of those 5.7 points. The scored outcome also mixes a memory effect with a stopping effect that favours forgetting over the exact model. Three days of plan ranking have chased the stopping part without separating it at the level of the benchmark.

## Uncertainties

- I ran nothing. r19, r21 and r22 are unread by anyone.
- I did not read the later part of `E-0191/log.md` (steps 17c to 20) in full.
- The 80 % figure is 22 MATH texts selected as never ending in both arms. Texts that cap in the static cells may differ.
- The 92.6 "best per task" number is one seed and is not a method.
- A forced close changes the protocol and needs the user's word before it scores anything.
- Outcome A could also shrink the KV room further.
- Log clock times disagree with file stamps: RESEARCH.md says 02:31 but cites 03:26 results.
- I opened only the abstract pages of 2501.19393, 2505.18610, 2605.26266 and 2612.29580, through an automated summary. PM-KVQ's page did not state how it scores capped outputs.

```review
direction: {next: "Apply the step 3a forced close (teacher-forced to 14,336 cached tokens, </think> forced, continued to the original limit) to every capped text of the recorded static cells S7/KV2, S7/KV3 and FP16/KV3, per task, beside r19/r21; keep steps 4/4b running; read the result as the endpoint decision before any cost or order work", why: "At 99 MB the simplest KV-only arm is within 0.8 pooled points of the no-narrowing ceiling, so no KV order or cost can meet the acceptance there; and the exact state loses 17 points on MATH to the 7 MB codec while never-ending MATH texts are about 80 % right when forced to close, so about half of every plan gap may be delivery, removable by a published one-line control (budget forcing), and the state's only sizeable room (about +3 pooled) exists only if that is so", evidence: "E-0193/step1.txt (static 84.2, FWD 89.1, NOSW 89.9; FWD - NOSW -4.1 [-10.6, 1.7] on 121); consults/1224-0230/bound.txt (MATH FP16/K3 69.3 vs S7/K3 86.4, S7/K2 69.3; Zebra 93.6 / 90.1 / 86.6); E-0193/step3a.txt (MATH forced right 81.8 / 77.3 of 22; Zebra 4.9 / 2.4 of 41, censored); step3b.txt (Zebra K only 8.6 [1.4, 17.1], V only 0.0); E-0192 r38 (LUa 58.2 vs 43.8), r19/r20 (WC +14.2 [9.8, 19.0]); arXiv 2501.19393, 2605.26266", test: "Natural vs forced-close accuracy, paired per item and per task, for S7/KV2, S7/KV3, FP16/KV3 (about 200 capped rows from a shared forced prefix), thresholds frozen before output", cost: "about 1.5-2 GPU-h; the FP16/KV3 MATH subset alone (about 28 rows) under 0.5 GPU-h", decide: "if on MATH the forced-close gap S7/KV2 - S7/KV3 is at most one third of 17.1 points and FP16/KV3 - S7/KV3 rises above -6, then treat MATH gaps as delivery, ask the user whether budget-forced close enters the suite and rivals, price cuts on lost progress (ZebraLogic, K routing, step 4) and lift the hold on JOINT-FWD - FWD with a forecast of about +3 pooled; otherwise continue steps 4/4b to the held-out one-layer test and tell the user the 99 MB room above KV-only narrowing is under 1 point"}
blockers: []
```
