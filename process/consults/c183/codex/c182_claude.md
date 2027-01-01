I recommend one thing, and it builds no codec. We first test whether a label-free closeness measure, taken on the model's own output, ranks the plans whose answers are already on file. Only if it does would it become the new price for the joint queue (contribution 1).

**1. What I accept from Codex and what I withdraw**

I accept from Codex:
- **The ceiling point.** Codex says that even a precisely measured zero would not close anything, because a compressed run can beat the uncompressed one. The records bear this out. GGA's state order had 1.70× our KL and still scored +3.75 [0.9, 6.6] points more. The corrected write law had worse KL (35.4 against 21.2) and better answers (84.4 against 77.0).
- **The KOR split is already on file:** +1.68 [−1.44, 4.81].

I withdraw from my own judgement:
- **The sixfold redraw of the two reference rows.** It costs about 6× their GPU-h, and it is exactly the re-measuring the user has objected to. By the point above, upper ends below 3 would not close contributions 1 or 2.
- **The scale per value row as my fallback.** Step 360 measured it at 3.03× the KL of the plain code on Falcon at 8 bit.

I do not sign Codex's test:
- **Nearest rounding already wins everywhere on Qwen:** stochastic / nearest is 1.14 to 26, and 0 of 8 texts came out lower. A history-dependent switch on Qwen has nothing to switch to.
- **Its outcome is read error, which misorders codes.** In step 410e, code K has less error than the plain code (.068 against .093) yet 1.36–1.47× its KL.
- **Codec closeness has already failed to reach answers.** Read-shaped rounding cut KL to .71, and answers moved 0.0 and −2.5 points.

**2. Proposal: a price on the model's own text (contribution 1)**

*Observed:* for a plan P, its own sampled tokens x ~ q_P on calibration texts, in a common window W. W is the first 2,048 tokens after the first cut, on texts still open in both plans of a pair.

*Computed:*
D(P) = E over x ~ q_P of (1/|W|) · Σ_{t∈W} KL( q_P(·|x<t) ‖ p(·|x<t) ),
where p is the uncompressed model, scored on the same prefix x<t.

This is a reverse KL on the plan's own output instead of the fixed texts we use now. It uses no labels and no ending or length. It therefore includes what the current price may miss: feedback through the model's own words.

*Decided, only if the test passes:*
- Price of unit u: π_u = ½ g_uᵀ Σ_u g_u per freed byte, as now, but g_u is taken on prefixes sampled from the current method X.
- Rebuild the queue greedily on π_u, then re-sample from the new queue and re-price, twice at most, to a fixed point.

*Nearest published work:*
- [TraceKV](https://arxiv.org/pdf/2611.15569) uses an on-policy Fisher KL, but for low-rank KV, static, with no state.
- [Right On Q](https://arxiv.org/pdf/2610.29378) uses self-generated rollouts for training, not for allocation.

Neither re-prices as the falling widths change the text. One search found no work that allocates mixed precision on this objective.

*Against it in the records:*
- Ended texts are 95–100 % right, so D may only be tracking whether texts run on. That would be honest, but it adds nothing over reach.
- Some pairs may have no saved texts.
- Stochastic arms replay only in distribution, not bit for bit.

*Possible gain:* 0 to +4 points. The evidence is the spread between attainable plans the present price misordered: GGA +3.75, and +2.3 measured for the write correction. Against the reference rows, the order ceiling of +1.06 [−1.44, 3.59] does not bind, by the point in section 1.

**3. Kill test**

Five pairs have answer gaps whose interval excludes zero, and the present price or fixed-text KL got every one backwards (0 of 5):

| Pair | Answer gap |
|---|---|
| GGA order vs ours | +3.75 |
| Corrected write law vs not | 84.4 vs 77.0 |
| V at 16K | −8.2 [−13.0, −3.5] |
| T at 4K | −7.0 [−12.5, −1.5] |
| Once in 9 vs every write, 8K .50 | −5.7 [−9.9, −1.5] |

- **Pass:** D orders all 5 the way the answers do, each with a paired 95 % interval over texts that excludes zero. By chance that is 1/32.
- **Kill:** 3 or fewer right. Score work on closeness ends, and we tell the user that no label-free closeness measure on file orders answers.
- **4 of 5:** score one more shown pair, and stop there.

*Cost:*
- Checking that the saved texts exist costs 0 GPU-h.
- The replay is about 2 GPU-h, an estimate. Each plan's codec is teacher-forced on its own texts, with an exact prefill: 16 texts × 2,048 tokens × 10 plans, using the step-377 harness.

```
PROPOSAL: label-free on-policy price. D(P) = mean reverse KL(q_P || p) on P's own
sampled tokens in the first 2,048 tokens after the first cut; unit price = 1/2 g'Σg per
freed byte with g on prefixes sampled from the current queue, re-priced to a fixed point
(at most 2 rounds). Contribution 1, setting unchanged, no labels, no length term.
KILL TEST: rank 5 plan pairs with shown answer gaps (GGA, write law, V 16K, T 4K,
once-in-9 8K) using D on saved texts. Pass = 5/5 with paired 95% CI excluding 0
(chance 1/32); <=3/5 = stop closeness-based score work.
COST: 0 GPU-h to check the texts exist; about 2 GPU-h of replay (estimate).
WITHDRAWN: my 6x reference-row redraw (re-measuring; a zero would not close anything,
GGA 1.70x KL / +3.75); row-scale fallback (3.03x KL, step 360).
```
