# Research review 1223-1545

## Recommendation

**Let step 5 finish, then stop scoring mechanisms on borrowed text. Next, test whether unfinished runs are a trap in the plan's own state trajectory, with W5S as the primary case instead of the held-out afterthought.**

Three times today an account built on the HX1017 – DB7 contrast failed on W5S:

- **Cue odds (step 2c, r16):** W5S shift −0.002, yet 69 % unfinished.
- **Systematic push (step 4c b, r37):** W5S has the smallest leftover (+0.19) and more closing odds than exact, yet finishes least.
- **Gain (step 4a, r30):** W5S shrinks least in layers 10–14, 0.05–0.1 % per write against DB7's 0.5–0.9 %.

Every forced-text measure says W5S should finish most. Step 3 (r17–r19) already says why they miss: the failure is in the plan's own text, and unfinished texts are ones the exact reader would not close either. Steps 4a–4c then spent about three hours on cue log-odds over 16 borrowed texts.

### The hypothesis the records point to (my reading, not on file)

Unfinished runs may be a trap that some runs fall into, not a uniform tilt. Four records fit that and fit a tilt badly:

- **Bimodal lengths.** W5S is 722 tokens shorter than DB7 on the 634 items yet hits the cap more, 120 against 96 (`E-0190/plan.md:187`).
- **Unfinished texts are a different kind.** The exact reader expects 0.006–0.039 closes per whole 16k text on them, and only 5–12 % ever pass p = 0.01 (log 14:40, exploratory).
- **A runaway head exists.** HG7 layer 22 head 16 grows 10⁶–10⁷ times in 2 of 16 forced texts, at 3 bits with plain rounding (log 15:05, 15:10).
- **W5S is worse than HX1017 in one place.** Its per-write error is lower in layers 0–15 and similar in 17–21, but 1.7 times higher in layer 22: 0.0150 against 0.0088, DB7 0.0057 (`results/step4a.json` lines 28, 378, 553). Layer 22 gamma is −0.0105 against −0.0065 (lines 137, 662).

Runaway has only been looked for on 4,096-token forced texts. Free runs last 16,384 tokens, and nobody has recorded state norms on them.

The quantity that would unify DB7 and W5S is each head's effective retention under the quantizer, a·(1+γ):

- **Shrink (γ < 0, about 90 % of heads):** memory is cut short. A 0.9 % shrink per write, if it compounds, caps the horizon near 110 writes whatever the head's own decay. That is DB7 in layers 10–14.
- **Growth or self-reinforcement (the other 10 %, or plain-rounded slow heads):** the head leaves its range and the run never returns.

This is benchmark-free, per head and per width, and has both signs, which every failed cost lacked. The compounding is my assumption. Log 16:25 says gamma is measured against a state whose last 8 unrounded writes carry most of the norm, so the matrix's own shrink is larger than these figures.

### The cheapest decisive test

Replay each plan's own saved free texts with its own state, full length, for W5S, DB7 and HX1017. Record per-head state norm against the exact state on the same text every 256 tokens. Use the same 80 maths texts as step 3, split into finished and unfinished.

- **Cost:** about 2 GPU-h. Step 3 budgeted 2.1 for five plans.
- **Freeze first:** "trap" means a head set whose norm ratio exceeds 30 times in at least half of the unfinished texts and under 10 % of the finished ones, with the excursion before the exact reader's closing readiness falls. The 30 comes from the log's own note that no other plan has a head above 30 times.
- **Also add a GW arm to step 5:** exact state times W5S's gain, about 0.7 GPU-h. Without it step 5 is a fourth two-plan verdict.

### What each outcome changes

- **Trap found.** The width rule becomes a stability constraint per head (retention under the codec stays below 1 and near the exact value) plus a price for horizon loss. The 15:10 test (that head at 2 bit, 3 bit, 3 bit dithered) becomes the confirmation. It also says more bits can hurt, which no rival allocation method prices.
- **No trap, norms track exact in unfinished runs.** The cause is diffuse drift in the text. Then use the tool nobody has pointed at W5S: free generation with layer blocks exact, on the 200 prompts, to find where its finishing is lost.
- **Trap in W5S, not in DB7.** Two routes, as step 2c already suggested: shrink in 10–14 for DB7, instability late for W5S. Both are still one quantity.

### Compared with continuing

The current course is nearly right, and step 5 is its best step: free generation, exact state, one clean factor. Keep it. What I would change:

- **The trim arms.** The check failed: gamma fell 26 %, and the rule needs it below one third of its size (log 16:25). Do not spend the next hours repairing the trim until the add arms and the norm replay say gain is worth it.
- **The expected sign of a trim.** Step 4b's own numbers predict a trim makes finishing worse. Removing the systematic part leaves cue +0.32 / +0.34 and closing −0.74 / −0.71 in both plans.

### One thing to put to the user

HX1017 beats exact on MATH by stopping 2,182 tokens earlier (r52), and step 4b reads its advantage as a bias away from re-checking. A cost model built to reproduce HX1017's rank would then price a bias that a longer cap may reverse. The benchmark-free target that orders all five plans today is distance from exact in free generation:

| Plan | Unfinished vs exact (56.0 %) | 634 items |
|---|---|---|
| HX1017 | −3.0 | 89.6 |
| HG7 | −0.8 | 85.5 |
| DB7 | +11.5 | 82.0 |
| W5S | +13.2 | 80.3 |

Whether the goal is accuracy at this cap or fidelity to exact is the user's call.

### Strongest alternative nobody has measured

KV key rounding at 2 bit is still unopened. KV is 94 % of the bytes and KV2 costs 14–20 points on MATH (r63). The cheapest observation is unchanged: offline replay of nearest, read-shaped and sign-broken rounding, about 1 GPU-h. I rank it second because the user ordered state first at 11:01 and called KV2 a side issue.

## Progress

### Last six hours (09:45 to 15:45)

- **Last review's test (r67, r68):** the plan gap moves with KV width, 7.6 at KV3 to 18.6 at KV2, +11.0 [7.1, 15.0]. The sign is opposite by task: Zebra +13.6, MATH −8.3 [−15.5, −1.1]. So costs are not additive across plans, but HX1017 wins at both widths, so no different optimum is shown.
- **HG7 (r65):** 85.5, beats DB7 by 3.5 [0.5, 6.5], loses to HX1017 by 4.1 through letter-case slips. That side line is closed.
- **E-0191, opened 11:01, 46 runs:**
  - The gap is in what is written, not the stop probability: r 12.2 [8.8, 15.9], h 1.2.
  - Cue mass carries 4.0 [1.4, 6.8] of 11.2.
  - The lasting shift comes from error renewed at every write; stored error fades in 500–1,000 tokens.
  - About 1.5 % of the write error energy is systematic and gives half or most of the forced KL.
  - Gain reproduces the between-plan cue difference, +0.47 against +0.47.

### Three days

The project went from "no own method wins" to RSR at +5.8, and from "exact is the ceiling" to "the gap is non-finishing, and the best plan carries a helpful bias". No benchmark-free width cost exists yet; the best accuracy-free plan is HG7 at 85.5.

### Root cause of the stall

Testing is fast and honest: rules are frozen, forecasts are scored, partner points are taken. The weak link is the readout. Mechanisms are fitted on one plan pair and one token set on borrowed text, and the plan that contradicts them is checked last. Ideas are not lacking; the gain decomposition and the text-by-reader test both came from the 14:09 round. They are scored on a quantity that step 2c and step 3 had already demoted.

## Uncertainties

- I read logs, plans, result files and partner notes. I read no raw rows and ran nothing.
- The trap reading rests on one head in one plan, a length statistic, and an exploratory split.
- `step4a.json` gives per-layer values; a layer figure can hide a few extreme heads.
- Several log entries carry hand-written times up to 16:25, later than this review window, so entry order is uncertain.
- One web search found only classical work on limit cycles in quantized recursive filters, nothing on recurrent state in language models. I opened none of those results and cite none. The 2612.29580 abstract is quoted from the project's files, not checked by me.

```review
direction: {next: "Finish step 5 add arms with a W5S gain arm added; then replay W5S, DB7 and HX1017 own free texts with their own state, full 16k, recording per-head state norm against exact, split by finished and unfinished. Score every later mechanism on own text or free generation with W5S as a primary plan.", why: "Three accounts built on HX1017 vs DB7 on borrowed text failed on W5S; step 3 says the failure is in the plan's own text; bimodal lengths, never-closable unfinished texts and a runaway 3-bit head point to a trap in the state trajectory that 4,096-token forced texts cannot show. Effective retention a(1+gamma) per head would cover both DB7 (shrink in 10-14) and W5S.", evidence: "E-0191 r16 (W5S cue -0.002, 69 % unfinished), r37 (W5S leftover +0.19), r17-r19 (W5S text drift 0.27 [0.08, 0.73]; unfinished texts 0.006-0.039 expected closes per 16k), results/step4a.json lines 28/378/553 (layer 22 error HX 0.0088, DB7 0.0057, W5S 0.0150) and 475-479 vs 650-654 (DB7 vs W5S gamma in 10-14), log 15:05-15:10 (HG7 head 22.16 runaway at 3 bit), E-0190 plan.md:187 (W5S 722 tokens shorter than DB7, caps 120 vs 96), log 16:25 (trim check 26 %)", test: "Per-head norm ratio to exact on own free texts: trap if a head set exceeds 30x in at least half of unfinished and under 10 % of finished texts, before the exact reader's closing readiness falls; frozen before reading", cost: "about 2 GPU-h replay plus 0.7 GPU-h for the W5S gain arm", decide: "if a trap is found then build the width rule as a per-head stability constraint plus horizon-loss price and confirm with the 2 bit / 3 bit / 3 bit dithered head test; otherwise run free generation with layer blocks exact on W5S to locate the loss, and drop forced-text tilt as a width price"}
blockers: []
```
