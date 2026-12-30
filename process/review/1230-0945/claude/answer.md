# Research review 1230-0945 (blind reviewer: claude)

## Recommendation

**Let round 2 of step 294 (r3811–r3818) finish on its frozen rule, then stop buying price variants near X. Spend the next six hours on what the dynamic queue is worth in content, and on whether the frozen procedure transfers to the 9B.**

Three days of records agree that the score is not where the room is.

- **Answers have almost no room for a better order.** Step 257 put the room at +1.5 / +3.2 / −3.2 points at N4 / N8 / N16 .50 and +1.0 / +1.5 / −1.2 at .60, no interval above 0 (log 12-29 11:56, `room257.txt`).
- **A real KL gain did not reach answers.** Step 288 gave the early queue P 13 % less KL than X at N4 .50 (.87 [.85, .89]). Step 289 then gave P +1.0 [−4.5, 6.2] points (log 04:00, 04:56).
- **X's price is already nearly right where it is used.** Summed over a real queue the forecast is within about 5 % of measured (log 08:02). Prices retaken at the reached plan give the same queue, 99 % of bytes and 95 % of state bytes (step 293, log 07:57).
- **The measured-pick loop found nothing.** None of 42 real queues is 3 % below X; the best is .984 [.928, 1.030]. The learned predictor orders unseen queues worse than the gradient price alone (.65/.67 against .96/.74; log 09:37).
- **On the content instrument X is at its ceiling at .60.** Counters: X 70.6, nothing cut 70.6 (RESEARCH.md table, r3570–r3593).

So the 3 % KL bar of step 294 can be passed or failed without moving any number the user's goal is judged by. That is the honest answer to the user's 05:45 question, and it is a positive finding: X's queue is a measured stationary point under every test tried.

What remains unproven is the goal's own wording, "dynamically", and "one model":

- **Goal (a), against the best static plan, is the weakest claim on file.** X against its own end widths applied at once (arm Z) is +3.5 / +4.0 / +4.8 at N4 / N8 / N16 .50, each interval touching 0 (RESEARCH.md rows r2980, r3018, r3020). Those items score reach, and Z has the same reach.
- **I found no record of Z on the counters.** That is the one task on file where content, not ending, is graded.
- **Nothing has run on the 9B** since its exact gate passed (r2087). Pricing now costs about 1.6 GPU-h with `price271f.py` (last.md, D3).

### The cheapest decisive test

1. **Z on the counters at .50 and .60**, 100 texts, graded by `grade269b.py` as frozen, against X on file. Z is X's final widths from the first token, with the same cap, codec and KV. Cost is about 0.45 GPU-h an arm (r3584 timing), so about 1 GPU-h.
2. **In parallel, the 9B**: price with the frozen procedure, then X, Z, PM-KVQ on a plain 8-bit state, and PM-KVQ on GGA+PW mean 5 bit, at N4 .50 and .60 plus the counters. Nothing in step 1 blocks it; eight cards are available.

| Outcome of step 1 | Meaning | Next |
|---|---|---|
| X − Z at least 3 points of right lines, interval above 0 | Gradual lowering pays in content; goal (a) is shown where reach cannot explain it | Carry X, Z and the rivals to the 9B and to fresh items; the claim is the criterion plus the evidence that it is locally optimal |
| X level with Z | Timing adds nothing beyond the final plan; the problem is a static allocation plus reach | Move the score question to the choice of the final plan, where three label-free prices already beat GGA+PW's price for static plans (below) |

### Against continuing, and the strongest alternative

- **Continuing as is** means round 2, then, if a slope passes, a 3 % check on texts 16–32. Finishing round 2 is right: the user asked for the loop, it costs 3.5 GPU-h, and it ends by rule. Opening a third round or another price form is not, for the reasons above.
- **Kept key rows (arm M)** is the only lever that moved answers: +7.2 [4.8, 10.0] at N4 .50 and +4.5 [2.5, 6.8] at N8 .50 (r3757–r3761). It is reach by published row cuts, and the user called it pruning at 05:43. It waits on their word on the menu; no further work is right.
- **Strongest alternative nobody has measured: a different state price inside the joint queue.** `score_history.md` (log 05:53) records three label-free prices that beat GGA+PW's price for static 7 MB plans:
  - loss of old content (A2): +8.2 [5.5, 11.0];
  - deployed-error gradient with equal window weights (E32): +5.0 [2.3, 7.6];
  - group JSD with KV at 3 bit (HG7): +3.5 [0.5, 6.5].

  The entry says none is in the present queue. Steps 293 and 294 then tested the retaken gradient and a fitted predictor instead. The cheapest observation is one arm on the counters at .50 with X's state ranking replaced by the A2 or E32 ranking, about 0.45 GPU-h. I rank it second because those wins were scored on items where right means ended, and each lost at a neighbouring budget (6 MB, 9 MB). If step 1 comes out level, it becomes first.

## Progress

**Six hours (03:45 to 09:45).** The last review's chosen direction (D1 + D2: judge kept rows by answers, late-only policy) was run within two hours and answered.

- **Early queue P: dropped.** N4 .50 +1.0 [−4.5, 6.2]; counters +2.0 [−0.1, 3.9] (r3751–r3754).
- **Late arm L: void by a driver fault.** It sent 145 dear heads to 2 bit first (log 04:52). It was repaired as arm M within the hour.
- **Arm M: passes on answers twice, fails the content bar.** Its added text on the counters keeps .24 of the uncut model's right lines against a bar of .5 (r3756).
- **Step 292 (r3759): X's own end plan does not hold.** Held with no further cut, it keeps .18 of the uncut model's added right lines; right lines fall 33 → 17 → 8 → 4 % by 128-token block. This is the most informative result of the window: the plan every order ends in at .50 is not sustainable, and no price sees it because the text ends there.
- **Measured peak: charged.** X docked its extra 1.84 MiB a text keeps its .50 lead: +12.0, +9.8, +10.8 at N4, N8, N16 (log 04:56, saved answers, no GPU).
- **Score line, after the user's words at 05:40–05:47.** Rounds i7, i9, i10, a score history, a literature report and priors k89–k92 all landed in about three hours. Step 293 is dead by its rule. Step 294 test 0 failed, test 0b passed, and round 1 is null.
- **Arm N of step 293: no stored-up damage.** With no further cut after half the state is freed, KL a token stays flat at 2.7–3.2 m nats while X rises to 23.1 (r3763). X's later loss is made by its later cuts.

**Three days.** 12-27 built X. 12-28 gave the baseline table: X leads at .50 by reach and ties the fixed 5-bit state with PM-KVQ at .60. 12-29 exposed right = ended and built the counters. 12-30 closed order, exchange rate, repricing, and now the retaken and learned prices.

**What the last direction's test left open.** Whether a menu floor below 2 bit belongs in the method is the user's decision. The content collapse at X's end is unexplained: partner p140 notes that error gathered from earlier cuts is not excluded.

**Root cause of the stall.** The problem as measured is too small for the idea being sought. At .50 every order ends in the same all-floor plan at the same token. At .60 X equals the uncut model on content. The search for a better price runs between those two walls.

## Records missed, work bought twice, GPU time

- **One cause covers the largest spend.** A KL gate was frozen without the answer-level room beside it. Step 289's result (13 % KL, no answers) was on file at 04:56. Steps 293 and 294 froze 3 % KL bars at 06:00 and 07:29 and used about 8 GPU-h (r3762–r3810). The warning was noted twice (log 07:29, and the k90 decision at 06:52) but not applied to the bar. The work was owed to the user, so it was not waste, but its bar could not change the method. One change ends it: each open-decision row in `plan.md` carries the answer room from step 257 or the counters ceiling, and a KL gate smaller than the gain that last failed to reach answers is not opened.
- **Cards 3–7 stood free with ready work unstarted.** They were kept "on purpose" from 05:49 to 06:55 and again around 08:15–08:54, roughly 5 card-hours. `gpu_use.txt` shows the cards that were held worked well (70 % mean utilization, 1 % idle). The 9B pricing and the Z arm were ready and independent. The last review named the same pattern at 22:23 and 02:17. One change ends it: when a design round is out, the plan names one independent run to start.
- **Smaller.** Step 293's X arm subtracted a KV price twice (p141), caught the same hour. Round 1's held-plan cost was misjudged at 8 minutes a text against 30, and r3791–r3794 were stopped. Fitted prices were closed on 12-29 by a "no third fit" rule and reopened on the user's word.

## Uncertainties

- "None of 19 directions passes Holm" on 16 texts is weak evidence of a stationary point. It bounds broad directions, not single units.
- Z on the counters may exist under a name I did not find. I searched the notebook, not every result file.
- The counters are one own task, one sample a text, one model. A published content task is still owed: countdown and belief tracking failed the reference gate (log lines 5747–5748). [LongProc](https://arxiv.org/abs/2501.05414) lists four more tasks (HTML to TSV, pseudocode to code, path traversal, travel planning); I read only its abstract and did not check their input lengths against the long-input deferral.
- The 9B cost per arm is my estimate from 4B timings.
- I ran no code and wrote nothing.

```review
direction: {next: "Finish step 294 round 2 on its frozen rule and open no further price variant near X; run X against its own end widths from the first token (Z) on the counters at .50 and .60, and in parallel price the 9B with the frozen procedure and run X, Z, PM-KVQ on a plain 8-bit state and PM-KVQ on GGA+PW 5 bit there", why: "Answers have no room for a better order (step 257) and a 13 % KL gain gave +1.0 points (steps 288, 289); X equals the uncut model on the counters at .60; what is unproven is that gradual lowering beats the static end plan in content (X - Z +3.5 to +4.8 on reach-scored items, intervals touching 0) and that the procedure holds on a second model", evidence: "room257.txt +1.5/+3.2/-3.2; r3741 .87 [.85,.89] then r3752 +1.0 [-4.5,6.2]; r3775 same queue 99 %; r3803 best .984 [.928,1.030], predictor .65/.67 vs gradient .96/.74; counters X 70.6 = nothing cut 70.6 (r3570-r3593); Z rows r2980, r3018, r3020; r3759 X's end plan keeps .18; 9B gate r2087; score_history.md A2 +8.2, E32 +5.0, HG7 +3.5 for static plans", test: "Z vs X on file, counters .50 and .60, 100 texts, grade269b.py as frozen", cost: "about 1 GPU-h for Z; 9B pricing about 1.6 GPU-h plus arms, my estimate under 10 GPU-h in all", decide: "if X - Z is at least 3 points of right lines with the interval above 0 then carry X, Z and the rivals to the 9B and fresh items and claim the criterion with its evidence of local optimality; otherwise treat timing as worth nothing beyond the final plan and test the A2 / E32 state rankings as the chooser of that plan on the counters"}
blockers: []
```

Sources:
- [LongProc: Benchmarking Long-Context Language Models on Long Procedural Generation (arXiv 2501.05414)](https://arxiv.org/abs/2501.05414)
