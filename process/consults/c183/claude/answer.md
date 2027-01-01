# Screening D on the plans whose answers are on file: corrections, frozen list, forecasts, J

## 1. What would make a pass or a fail mean nothing, and the repairs

**Checking the draft's numbers against results.jsonl**
- **Og − Op is not a shown gap any more.** The +3.75 [0.9, 6.6] came from Og's first pair of samples only. With new draws it is +2.2 [−1.0, 5.4] (step 389). At 4K it is −4.2 [−9.2, 0.8], which is correct. Over 4K, 8K and 16K it is +1.1. **Repair:** report it only; it does not enter the bar.
- **Of − Og −5.7 [−9.9, −1.5] is correct, but post hoc** (step 419). It counts only texts still open at the first cut. The whole cell is −7.25 [−11.8, −2.5]. All of that loss is maths texts that end later; among texts both ended the gap is +0.68 [−0.3, 1.8]. So it is a pair about when texts end, not about content.
- **Og − Oh (KV price × 4)** +4.5 [1.4, 7.6] and **Og − Oy (KV heads permuted)** +3.81 [1.0, 6.6] are correct. Both gaps are mostly texts ending, not content.
- **Og − PM-KVQ at 8K** (step 383): @5 is +13.8 [7.4, 20.1], and +7.2 [0.2, 14.0] inside its own length limit; @4 is +19.5.
- **Counters:**
  - One KV unit at a time − two lots: +2.68 [1.06, 4.25] is correct.
  - Method − PM-KVQ @5: the right figure is **+3.55 [1.64, 5.45]**, not [1.1, 6.0].
  - Nothing lowered − method: +1.02 [−0.23, 2.25] is correct.
  - The counters have **100 texts and one sample**, not 400.
- **Two pairs are missing that our price misordered:** V − X at 16K −8.2 [−13.0, −3.5] and T − X at 4K −7.0 [−12.5, −1.5]. T is the only main-task pair with a content sign: right among ended 95.8 against 100. Add both if their saved texts carry the stored fields (checking costs 0 GPU-h).

**Design flaws**
- **Whole-vocabulary D mixes in the ending signal.**
  - **Repair:** split D into two parts.
    - Ending part: E_t = binary KL between q and p of </think>, computed exactly at every position.
    - Content part: d^c_t = [log q(x) − log(1−q_end)] − [log p(x) − log(1−p_end)], over tokens that are not </think>.
  - This needs log p(</think>) at every position, so the scoring pass must expose that logit. vLLM prompt log-probs give only the top-k and the chosen token.
  - **Credit content only on d^c.**
- **Each arm cutting at its own token** makes the two windows different.
  - **Repair:** take one start per item, c_i = the earlier first cut of the two arms.
  - Before c_i the prefixes are identical, so d cancels exactly there.
- **Only looking at texts open in both arms selects a subset.**
  - **Repair:** an item enters if it is open at c_i in both arms, and the share dropped is reported.
  - For pairs that share a prefix this selects nothing.
- **Window (a) misses late losses.** The Og/Op gap was made between 10,000 and 11,320 tokens. **Repair:** the primary window runs from c_i to the end of the text or the target length.
- **Subtracting the entropy term would bias D and add noise.**
  - Tokens were drawn top-k/top-p, so E[log q(x)] ≠ −H(q), and the gap differs by arm.
  - Subtracting −H(q) also removes the cancellation between log q(x) and log p(x), which is where d_t's low variance comes from.
  - **Variance is cut instead by:** pairing by item; exact cancellation before c_i; one weight per text; and capping d at 20 nats, because some heads run away at 3 and 2 bit.
- **The engine offset does not need measuring.** It cancels in paired differences, and step 402 puts it at 4e-4 nat a token. Oz includes the starting codes, so it does not measure the engine offset anyway.
- **Distance from p caps what D can credit.** Nothing lowered − method is +1.06 [−1.44, 3.59]. Every arm here sits below p, so D can order them; it cannot endorse a plan that beats p.

## 2. Final frozen list
- **Statistic:** for each text, the mean over the window; averaged over that item's draws; then the paired item difference. Bootstrap over items (10,000), with draws resampled within each item, 95 %.
- **Pass:** every bar pair has the right sign with its interval off zero. On the main tasks that is judged on D and on E; on the counters it is judged on D^c.
- **Fail:** any bar pair off zero on the wrong side, or Of − Og on the wrong side at its point estimate.
- **Open:** anything else.
- **If D passes but D^c does not:** the verdict is "D sees ending", which is a fail for content.
- **Windows (a) and (c):** reported only.

## 3. Forecasts, made before the run
| Pair | D | D^c | E | Why |
|---|---|---|---|---|
| Of − Og, 8K | **wrong** | wrong | right | KL is 0.38–0.42× for once in 9; its gap is later endings |
| V − X, T − X | right | right | right | more error or dither noise, and T's content loss |
| Og − Oh, Og − Oy | right | right | right | a worse state or KV choice means more divergence |
| Og − H/A, 8K | right, large | right | right | all 64 units at once |
| Counters Oa − On, Og − H | right, small | right | right | the delay lowers exposure |
| Og − Op (reported) | wrong | wrong | right | KL 1.70×, rising to 2.12× in the last quarter |

**Expected outcome: FAIL, about 65 %, driven by Of − Og.** That would tell us D^c tracks content but not the reach losses that make up most of the main-task gaps.

## 4. J
**Do not run J now.**
- Step 6b showed answer log-probability moving only −0.014 nat while the closing hazard doubled. So J is expected to be blind exactly where D is likely to fail (endings).
- **When J runs:** only if D^c passes the counters and controls but D fails M1 (Of − Og) or M2 (V − X, T − X).
- **Pairs:** Of − Og at 8K and Og − Oy.
- **Computation:**
  - Take 64 W4 traces, common to all plans. Teacher-force each plan through them with its own ledger cuts.
  - At t = c, c+1,024, …, append the answer-opening instruction.
  - Score the trace's own answer and 31 alternatives of the same format: s = log p / length.
  - J = mean of [s_ii − log-mean-exp_j s_ij].
- **GPU cost:** about 1 to 3 GPU-h for 4 plans, an estimate. D's own scoring pass is about 1.5 GPU-h (about 45M tokens, also an estimate).

```
PAIRS   bar: Of-Og 8K(-7.25); V-X 16K(-8.2), T-X 4K(-7.0) if fields stored;
        Og-Oh(+4.5); Og-Oy(+3.81); Og-H 8K inside limit(+7.2); Og-A 8K(+19.5);
        counters Oa-On(+2.68), Og-H(+3.55)
        reported: Og-Op 8K+16K (+2.2 [-1.0,5.4]; 4K -4.2); Og/Ol/Ot; Oz-Og ctr
        (+1.02); Of-Og ctr (+1.76)
WINDOW  per item c_i = earlier first cut of the pair; primary [c_i, end/target];
        (a) [c_i, c_i+2048), (c) all: reported; open at c_i in both arms
STATISTIC d_t=log q-log p capped 20 nat; split E (end binary KL) + D^c
        (renormalised non-end); per-text mean, per-item draw mean, paired item
        bootstrap 10k, 95 %; no entropy subtraction
BAR     PASS: all bar pairs right sign, CI off 0 (main: D and E; counters: D^c);
        FAIL: any CI off 0 wrong side, or Of-Og wrong sign; else OPEN;
        D pass with D^c fail = "sees ending" = content FAIL
J       not now; only if D^c passes counters+controls and fails M1/M2;
        Of-Og 8K, Og-Oy; 64 W4 traces, 32 answers, prefixes every 1,024;
        about 1-3 GPU-h (estimate)
```
