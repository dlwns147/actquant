# Research review 1226-2145

## Recommendation

**Stop contesting state plans at 7 MB once step 133 is read, and run the one cell nobody has measured under a cap: the long class (original answers in 8K–16K tokens) at a 16K budget with a cap sized for 16K.** In the cell where the original fits (answers by 8,192, 8K cap, 60 MB), the records now show nothing left to win:

| Lever at 60 MB / 8K | Result | Source |
|---|---|---|
| KV 4 bit throughout (over cap) − lowered when full, 155 items the original answers by 8,192, natural, 2 seeds | +1.9 [-1.9, 6.1] | E-0198 r6 |
| Lowered when full − prefix static, natural / enforced, 2 seeds | +1.3 [-1.0, 3.7] / +1.2 [-1.1, 3.4] | E-0197, told 20:38 |
| More precise state, natural, every length group | −4 to −10 | r1387, split133.py |
| 48 MB with oldest blocks dropped: does the cap bind (enforced) | +1.7 [-1.7, 4.9] | r1367 |
| State worth more once KV is dropped | −1.2 [-6.1, 3.7] | r1367 |

Every large effect on file sits in the long class or beyond:

- KV 4 bit − lowered when full on the 90 items the original answers in 8K–16K: +10.0 [2.2, 18.3], though read at an 8K cut (E-0198 r6).
- HX1017 − DB7 at 16K natural by the original's length: +0.7 / +7.5 / +28.2 / +18.6 (len130.py, log 18:4x).
- At 185 MB / 32K: KV 4 bit 60.5 against PM-KVQ whole 53.1 (E-0194 log lines 2126, 2142, from track kv).

The user's 18:33 rule says each bin is read at a budget the original fits. Steps 132 and 133 still read the 16K bin at an 8,192 cut, where a gain means "ends sooner than the original would".

### The test

- **Items:** the 90 hard items of the 8K–16K class, plus the 78 development items of that class.
- **Setup:** cap 16,384 tokens, bytes sized to the same mean KV bits at the end (2.31), two seeds, natural first.
- **Arms with HX1017:**
  1. KV 4 bit throughout (reference, over the cap).
  2. KV lowered when full.
  3. Prefix static.
- **Joint arms under lowering:**
  4. Exact state.
  5. The 8.54 MB state (G8).

Arms 4 and 5 carry the one joint prediction the records support. KV damage follows what is stored now (hist198.py, E-0198 20:05), while state damage persists (step 104: .67 still there 1,024–2,048 tokens later). So the state's worth should grow with length, and 1.5 MB is about 1.4 % of a 16K cap.

Cost is roughly 3 GPU-h an arm, about 15 in all, scaled from E-0198 r4. That is an estimate; I did not check that joint197.py runs at 16,384.

### What each outcome changes

- **Reference − best in-cap arm ≥ 5 with the interval above 0.** The problem lives here. E-0198's read × error law then has a loss to predict, and a state effect under long lowering gives the first joint result.
- **No room here either.** With this codec and its 2-bit floors, a fixed 7 MB state plus simple KV lowering is lossless at every allowed length. Tell the user so. The contribution must then come from below the floor (their word is still owed since 15:5x) or be the negative result itself.

### Against continuing

The chain after step 133 (D32, QBitDelta, a second model) can at best confirm +5.7 natural / +2.1 enforced over DB7 at one budget, while E32 stays 10.9 below HX1017.

That gap is already explained on file. On 12-25 (step 80, log line 1664), widths from a score without added forgetting (A2u) gave 72.6 / 90.5. The same widths with forgetting put in by constants (A2F) gave 82.6 / 93.8, against HX1017 with compensation at 81.8 / 93.6. E32 today is 71.0 / 90.5.

So any reasonable score reaches about 71–73 / 90.5. The remaining +10 / +3 is the mean law, which is published in kind (2612.29580) and is not an allocation. The exact state scores 93.8 enforced, so widths have about 2 points left.

### Strongest unmeasured alternative

The alternative is early free bytes: start KV at 4 bit and go 4 → 3 → 2, as PM-KVQ does, where the 60 MB arm starts at 3. E-0198 saw 4 bit lead by +5.1 [0.6, 9.6] at 5,120 tokens, before any lowering.

The cheapest observation is the uniform 3-bit arm track kv already proposed (245 items × 2 seeds, about 1.7 GPU-h). It separates "3 → 4 pays" from "lowering to 2 costs". I rank it second because on the 155 main items the whole lead is only +1.9.

## Progress

### Six hours

About 115 runs, steps 123–133, plus E-0197 closed and E-0198 opened.

- **Step 123 (the last chosen direction):** all four frozen readings null at 48 MB. It established that even dropping 20 % of KV does not bind under the enforced end. Natural fell from 42.0 to 37.6, and that difference was never given an interval.
- **Left untested:** the last review's own branch for this outcome, stepping the cap down until it binds. The work went to the state score instead.
- **Score chain (steps 124–132):** calibration text decides; the codec's closed-loop error beats the plain error by +5.8 slip at equal places (r1404); equal window weights help. E32 then cured broken answers in generation (1 of 398 wrong) and beat DB7.
- **Step 131:** which text breaks is a draw (live-live correlation .12–.24), so one-run slips are single draws.
- **Track kv:** which blocks are low decides; past low precision leaves no visible damage; finished texts are right in either arm 98–100 % of the time.

### Three days

- 12-23/24: found the mean law and weak writes.
- 12-25: forgetting reproduces 95 % of HX1017's lead (r1095); a plan built from causes equals the hand-made one (step 80).
- 12-26: the first dynamic benchmark, then seven nulls for any state/KV exchange.

Goal status is unchanged: NOT MET.

## Root cause

The problem is too small at the cell being tested, and the endpoint moved under the work.

- **Two causes, two endpoints.** Delay (mean law, KV now) rules the natural score. Slips at sure tokens rule the enforced one.
- **The target did not follow the endpoint.** The user set enforced at 01:41 and natural in bins at 18:33. The score target, slip, was chosen under the first and judged under the second. E32 did what it was built for, and the gap that remains is the other cause.
- **The working model does not predict.** The researcher's own forecasts missed at steps 121, 123, 127, 128, 129, 130 and 131.

## Record not applied

Steps 124–132 requested roughly 40–50 GPU-h by the run sizes in log.md and arrived at the accuracy level of 12-25's A2u. The same day's A2F row already showed where the rest lies.

It is not a pure repeat. The closed-loop-error finding is new, and A2's score failed at 6 MB (r1165).

It could happen because step 132's frozen references were only KC and KI, and RESEARCH.md "Now" is about 180 chronological lines in which step 80 has scrolled away.

**The one change:** a standing table of 7 MB plans at the top of RESEARCH.md (exact, HX1017 + compensation, A2u, A2F, DB7, E32; natural / enforced, same items). Every new plan's forecast is written against it before GPU is spent.

## Faster tests

Most verdicts today are OPEN with half-widths of 3–4 points on effects of 1–3. Since finished texts are nearly always right, the natural signal is the finishing time.

One pre-declared statistic on files already on disk would do it: paired tokens-to-answer, censored at the cap. It can re-read lowered-when-full against prefix static, and 4 bit against lowered, with no GPU, and it avoids "seven looks at one curve".

Outside work agrees that length is the channel:

- [Quantization Hurts Reasoning?](https://arxiv.org/html/2504.04823v2) §4.1: outputs lengthen only under aggressive quantization; 4-bit KV is near-lossless.
- [Hold Onto That Thought](https://arxiv.org/html/2512.12008v1) §4.5, 4.7: eviction at low budgets lengthens reasoning traces. It covers eviction only.

## Uncertainties

- **Comparability.** A2u / A2F (12-25) and E32 (today) ran under KV settings that may differ. HX1017 is 81.8 and 81.9 in the two, which suggests they are comparable.
- **Power.** 168 items × 2 seeds gives a half-width of about ±6, so only effects of 6 or more are readable by right/wrong.
- **State room at 16K may be nil.** On development items HX1017 with compensation equals the original at 16K (r996).
- **What I read.** E-0194 log from 14:20 and selected 12-25 lines, the plans of steps 93–102 and 130–133, all of E-0198, RESEARCH.md "Now", and the user's words in goal_sources.md. I read E-0195–0197 only through what was told to the lead. I opened no raw outputs and ran nothing.

```review
direction: {next: "After step 133 is read, stop state-plan contests at 7 MB and run the long class at its own budget: the 90 hard + 78 development items the original answers in 8K-16K, cap 16,384 tokens, bytes sized to the same mean KV bits at the end (2.31), two seeds, natural first: KV 4 bit throughout (reference), lowered when full, prefix static, all with HX1017; then exact state and the 8.54 MB state under lowering. Before it, with no GPU: re-read the open KV contrasts by paired tokens-to-answer (censored at the cap), and put a standing table of 7 MB state plans at the top of RESEARCH.md.", why: "In the bin where the original fits at 8K nothing is left: KV 4 bit - lowered +1.9, lowered - prefix static +1.3, more precise state negative in every group, 48 MB with dropping does not bind. Every large effect on file sits in the long class, which is still read at an 8K cut against the user's 18:33 rule. State widths are exhausted: E32 71.0 / 90.5 equals 12-25's A2u 72.6 / 90.5, and the gap to HX1017 is the forgetting that A2F put in by constants (82.6 / 93.8).", evidence: "E-0198 r6 (+1.9 [-1.9, 6.1] on 155; +10.0 [2.2, 18.3] on the 90); E-0197 two seeds (+1.3 [-1.0, 3.7] / +1.2 [-1.1, 3.4]); E-0194 r1367 step 123 (four nulls); r1387 split133.py (exact - 7 MB -4.2 / -9.2 / -10.0 / -4.8); len130.py (HX1017 - DB7 at 16K +28.2 in the 8K-16K bin); step 132 r1430-r1452 (E32 71.0 / 90.5, HX1017 81.9 / 92.6); step 80 log line 1664 (A2u 72.6 / 90.5, A2F 82.6 / 93.8, HC 81.8 / 93.6); step 104 and hist198.py (state damage lasts, KV damage does not); log lines 2126, 2142 (185 MB: 4 bit 60.5, PM-KVQ whole 53.1)", test: "On the 168 long-class items at 16K, two seeds, natural: KV 4 bit reference minus the better of lowered-when-full and prefix static; beside it exact state - HX1017 and 8.54 MB - HX1017 under lowering", cost: "About 3 GPU-h an arm, 15 GPU-h for five arms, 2 h wall in parallel (estimate from E-0198 r4; joint197.py at 16,384 not checked); the tokens-to-answer re-read and the table need no GPU", decide: "If the reference leads the best in-cap arm by 5 or more with its interval above 0, the problem lives in the long class: E-0198's read x error law is tested there, and a state effect of 5 or more under long lowering becomes the joint result to derive (state damage accumulates, KV damage does not). Otherwise the fixed 7 MB state with simple KV lowering is lossless at every allowed length: tell the user, and choose between going below the 2-bit floor (their word is owed) and reporting the negative result with the closed-loop-error score as the state part."}
blockers: []
```
