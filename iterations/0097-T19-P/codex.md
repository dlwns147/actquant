The historical results show that the advantage of a compression procedure changes with context length. They do not establish that the **same two feasible configurations** reverse order. I propose testing that distinction on Qwen3-8B by changing the distance to an answer first in its position indices and then by inserting real tokens. The leading hypothesis predicts a reversal from the position change alone. Confidence is low enough that I would spend at most 32 GPU-hours on this test before proposing a selector. [OBS:knowledge/INDEX.md] [INFER]

## Analysis

C-0117 (whether short-context measurements predict long-context configuration rankings) rests on C-0010 (historical length-dependent benchmark margins). On the four-family HELMET benchmark average, the historical search pick’s advantage over knapsack grew from 1.29 to 3.17 score points between 16K and 64K tokens on Llama. On Qwen3 it fell from −0.82 to −1.84 points between 16K and 32K. Every historical 128K box pick exceeded its cap. Those are comparisons between procedures at each length. They leave open what happens when configuration identity, budget, query and answer are held fixed. The ledger gives no independent search-seed count for these contrasts. [OBS:knowledge/INDEX.md]

For rotary position embeddings, a query and key interact through a score proportional to \(q^\top R_{j-i}k\), where \(R_{j-i}\) rotates by their relative displacement. Moving two unchanged token blocks apart can therefore change how a fixed key reconstruction error projects onto the query. Filling the gap with real tokens does something additional: it supplies competing keys, changes the softmax denominator and changes intermediate hidden states. These operations give different predictions for generated answers, even at the same final position index. [FACT:arXiv:2309.10400] [INFER]

The closest verified work, *PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training*, uses skipped positions during training to expose short sequences to long distances. The proposed test uses a frozen model and asks whether that intervention reproduces the **ordering of two compressed deployments** on physically long prompts. The paper supplies the intervention, with no evidence for the predicted ordering. [FACT:arXiv:2309.10400] [PoSE](https://arxiv.org/abs/2309.10400)

The closest internal attempt, G-0128 (historical length laws and rotary-position checks), obtained three successes in six length comparisons and withdrew its broad reach claim. Its reopening condition requires a different mechanism with a different observable prediction. The new prediction concerns a reversal **with the same physical cache and different position indices**, followed by independent confirmation with real intervening records. It uses no historical allocation move. G-0073 (top-key routing flips) already showed why observing more attention flips at long lengths is insufficient. G-0002 (deployment-length prose loss) and G-0096 (a transferred Gaussian-process selector) remain closed. The experiment below measures generated-answer correctness and proposes no calibration objective. [OBS:knowledge/graveyard.jsonl] [INFER]

### Ranked shortlist and discrimination table

Each row predicts the sign of the **key-rich minus weight-rich exact-answer accuracy** for the same intact pair at both memory caps. “Positive” and “negative” mean an advantage of at least five percentage points in the indicated direction. A single budget cannot establish the two-budget prediction. [SPEC]

| Rank and hypothesis | Ordinary short prompt | Same tokens, skipped positions | Physically long prompt | What would change the decision |
|---|---|---|---|---|
| 1. C-0118 (position-induced allocation reversal) | Negative | Positive | Positive | A physical reversal with a reliably negative skipped-position contrast falsifies the proposed positional explanation. |
| 2. C-0119 (real intervening content induces reversal) | Negative | Negative | Positive | A reversal on skipped positions alone falsifies the claim that real intervening content is necessary. |
| 3. C-0120 (stable ordering under matched eligibility) | Same winning arm across conditions | Same winning arm | Same winning arm | Opposite, resolved short and physical-long winners at either cap falsify stable ordering for the tested pairs. |

The first mechanism has a plausible mathematical route but a weak directional prior. The rotation formula alone does not imply that extra key bits will win. The second has a moderate prior because only physical insertion introduces additional records and changes the hidden states downstream of them. Its prediction groups those effects together. The third is the strongest mundane rival because historical searches could change both eligibility and the winning configuration with length. The all-overspending 128K panel is particularly poor evidence against it. None has an audited result on the proposed pairs. [OBS:CHARTER.md] [INFER]

**Highest information per GPU-hour:** measure the change in the *paired accuracy difference* after skipping positions on an otherwise byte-identical short prompt, alongside the physical insertion on the same query. The skipped-position condition costs approximately a short prefill and distinguishes the first two mechanisms where an ordinary short/long comparison cannot. This is a verdict-only diagnosis. Even a win would leave open whether a benchmark-free search metric could exploit it. [INFER]

## Open questions

We do not know whether the production quantized-cache path honors noncontiguous rotary positions while keeping physical cache slots contiguous. The cheapest check is to inspect the actual rotary indices and cache occupancy in both prefill and decode on one item. We also lack a paired variance estimate for these configurations. The design therefore targets a large reversal and allows an inconclusive result. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0118","kind":"hypothesis","title":"Position alone reverses allocation preference","statement":"For two target-length-feasible Qwen3-8B allocations trading weight precision for key precision, increasing the rotary distance to a unique answer record reverses their exact-answer ordering even with a short physical cache, and physical insertion reproduces the reversal.","status":"hypothesized","evidence":[],"parents":["C-0117"],"predictions":["At both 5.155 and 5.762 GiB, key-rich minus weight-rich exact-match accuracy is at most −5 percentage points on ordinary short prompts and at least +5 points with either skipped positions or real intervening records."],"falsified_by":"A resolved failure of any required five-point contrast falsifies the quantitative prediction, including a physical reversal accompanied by a reliably negative skipped-position contrast.","if_true":"Compression researchers could test position-induced ranking changes cheaply with short physical caches before paying for dense long-context validation.","source":"A"}
{"op":"add","id":"C-0119","kind":"hypothesis","title":"Real intervening content induces allocation reversal","statement":"For two target-length-feasible Qwen3-8B allocations trading weight precision for key precision, a longer physical sequence of competing records is necessary for the key-rich allocation to overtake the weight-rich allocation on exact answers.","status":"hypothesized","evidence":[],"parents":["C-0117"],"predictions":["At both 5.155 and 5.762 GiB, key-rich minus weight-rich exact-match accuracy is at most −5 percentage points on ordinary and position-skipped short prompts, and at least +5 points after real insertion."],"falsified_by":"A resolved failure of any required five-point contrast falsifies the quantitative prediction, particularly a key-rich victory of at least five points on the skipped-position prompts.","if_true":"Designers of compression evaluations would include physically occupied long caches when judging allocation rankings, even when short prompts already span the deployment position range.","source":"A"}
{"op":"add","id":"C-0120","kind":"hypothesis","title":"Matched eligibility preserves allocation ordering","statement":"At each of two deployment memory caps, the same Qwen3-8B allocation wins a fixed-pair exact-answer comparison across ordinary short, position-skipped short and physically long unique-record prompts.","status":"hypothesized","evidence":[],"parents":["C-0117"],"predictions":["Within each of 5.155 and 5.762 GiB, one arm leads by at least five exact-match percentage points in all three conditions, with the identity of the winning arm allowed to differ by cap."],"falsified_by":"Resolved opposite winners on ordinary short and physically long prompts at either cap falsify stable ordering, and a resolved contrast smaller than five points in magnitude falsifies the stipulated minimum advantage.","if_true":"Teams comparing compression procedures would separate candidate eligibility and candidate replacement from intrinsic rank changes before investing in length-specific calibration.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training"}
```

```searches-jsonl
{"query":"PoSE efficient context window extension RoPE skip wise position indices quantization ranking short sequences long contexts STRING RULER","where":"web","purpose":"Locate the closest positional intervention and check whether it establishes transfer of compression rankings.","found":[{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training","relevance":"high","note":"The authors train with skipped positions. Their result does not establish that skipped positions predict an intact compressed pair's exact-answer ordering."}],"conclusion":"The positional intervention has a verified precedent. The located paper leaves the frozen-allocation ranking question open."}
```

```matrix-csv
arXiv:2309.10400,"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training","Context-window extension","Short chunks can expose the model to long relative distances","Skip-wise position indices during training","Language-model and downstream evaluations","Transfer of frozen compression rankings was not established","Provides the intervention for separating distance from physical occupancy"
```

~~~prereg
# Preregistration — Does a position gap reproduce a physical-length reversal?

Run the same two compressed models on the same retrieval query under three conditions. First move the answer farther away using only position indices. Then fill that distance with real records and check which model generates the correct value.

- Type: discriminative
- Target claims: C-0118, C-0119, C-0120
- Code change: small
- Depends on: none
- Size: 256 independently generated base queries, one deterministic generation seed (11997), paired across every arm, budget and condition. The six primary contrasts have item values −1, 0 or +1. Their per-item standard deviation is at most 1, giving a worst-case standard error of 6.25 points per contrast. At 25% discordance the standard error is at most 3.13 points. Discordance is unknown. Five points is the smallest worthwhile true advantage. This screen can resolve large reversals and may hold on a genuine small reversal.
- Inputs: Repository root `/login2-data/leesangjun/SJ/actquant/search`. Existing inputs under it are `tests/rloop/e0028_swap.py`, `tests/rloop/t14_redund.py`, `tests/rloop/e0013_frame.py`, `config/qwen3.json`, `evaluator.py`, the production code under `model/`, `quant/`, `utils/`, and `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`. The base checkpoint and tokenizer are in `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/` (`/SSD/huggingface/Qwen/Qwen3-8B/` in the container). The two wheels in the command below exist under host `/login2-data/leesangjun/SJ/wheels/`. The job wrapper exists at the path shown. Build all prompts and allocations inside the experiment. Initialize the evaluator with empty datasets to avoid loading calibration corpora.
- Start from: `tests/rloop/e0028_swap.py` for two-arm construction and native-cache loading, and `tests/rloop/t14_redund.py` for greedy decode and gold-span scoring. Create `tests/rloop/t19_gap.py`. Keep native cache packing. Pass rotary positions separately from dense cache offsets at prefill and every decode step.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t19_gap.py --seed 11997 --n 1 --all-arms --all-conditions --sanity --out /tmp/t19_gap_smoke.jsonl"`
- Expected fields: item and prompt hashes, configuration hash and bytes at both lengths, cap, condition, physical length, observed rotary indices and physical slots, generated token IDs, parsed value, exact match, gold-token logits and gold-span log probability.
- Question: Does skipping the positions of intervening tokens reproduce the change in which feasible allocation answers correctly?

## Machine-readable predictions

For each hypothesis, `margin_lcb_pp` and `margin_ucb_pp` are bounds on its minimum required signed advantage over the measured rival, computed from the six simultaneous paired intervals below. Positive margins favor the ordering that the hypothesis predicted. These are contrasts already, so no second baseline subtraction is appropriate.

```predictions
- {claim: C-0118, role: win, metric: margin_lcb_pp, group: positional, direction: above, threshold: 5, why: "All required signed advantages exceed five exact-match points."}
- {claim: C-0118, role: kill, metric: margin_ucb_pp, group: positional, direction: below, threshold: 5, why: "At least one required positional advantage is reliably too small."}
- {claim: C-0119, role: win, metric: margin_lcb_pp, group: physical, direction: above, threshold: 5, why: "Only physical insertion produces the required reversal at both caps."}
- {claim: C-0119, role: kill, metric: margin_ucb_pp, group: physical, direction: below, threshold: 5, why: "At least one required physical-only contrast is reliably too small."}
- {claim: C-0120, role: win, metric: margin_lcb_pp, group: stable, direction: above, threshold: 5, why: "The same arm leads under all three conditions within each cap."}
- {claim: C-0120, role: kill, metric: margin_ucb_pp, group: stable, direction: below, threshold: 5, why: "At least one cap excludes a common five-point winner across conditions."}
```

## Hypotheses and design

- Manipulate ordinary short (S), skipped-position short (G), and physical long (L). Build S from two complete blocks totaling 16,320 tokens: a head block with one unique gold record and a tail block ending with its query. In L insert exactly 16,384 tokens of independently generated distractor records between the blocks. In G use exactly the S token IDs and assign the tail the same indices it has in L. Construct at token level, use predeclared neutral separator padding to hit lengths, and reserve 64 generated tokens. Reject accidental duplicate keys before running any model. No row exclusions based on responses.
- Compare two measured, tuning-matched arms per cap. Both start with 2-bit weights, 2-bit values, groups of 128 and zero pruning. Keys use 4 bits in key-rich and 2 in weight-rich. With the byte counter set to 32,768 tokens, upgrade weights from 2 to 3 and then 3 to 4 in config-file linear order and six-bit bit-reversed layer order. Keep each individually feasible upgrade. Freeze the resulting hashes across conditions. The verified project-formula totals in bytes are 5,534,709,760 versus 5,534,914,560 at 5.155 GiB and 6,186,399,744 versus 6,186,604,544 at 5.762 GiB, key-rich first. Recount at both lengths before inference. This tests a single allocation contrast per cap with fixed pruning.
- Use one Qwen3-8B checkpoint, one A100-80GB GPU type, identical decoding and scoring, and fresh verdict-only queries. No configuration selection. Each generated base query supplies all 12 responses. An unanswered or malformed generation scores zero.
- Known answers: enforce identical S/G token hashes, matching G/L tail indices, and exactly 16,384 fewer physical slots in G than L. Verify rotary arguments inside the model and dense slot counts during generation. With a zero gap, S and G must give the same generated IDs and numerically matching logits. An identical-arm fixture must give zero paired differences. An injected accuracy table with signs (−,+,+) and 20-point margins at both caps must pass only the positional rule.

## Metrics and decision

Primary outcome is generated-value exact match. At each cap compute \(d_S,d_G,d_L\), the key-rich minus weight-rich accuracy differences in percentage points. Construct simultaneous 95% paired intervals across the six contrasts by Bonferroni-adjusted paired multinomial inference, using an exact unconditional interval for the difference of the two discordance probabilities. For each signed contrast, reverse endpoints when reversing sign. Take the minimum of the signed bounds across both caps using signs (−,+,+) for positional and (−,−,+) for physical. For stable ordering, within each cap take the larger of the all-positive and all-negative minimum bounds, then the minimum over caps. Apply the same operations separately to lower and upper endpoints.

Report exact match, discordance, complete generated tokens, malformed outputs, wrong-record copies, suffix errors and paired gold-span log probability in every tested cell. For each claimed winning cell, verify scoring against decoded tokens. If a win rests on parser discrepancies or the gold-token logits were taken at inconsistent answer boundaries, invalidate the comparison and hold. Report a valid logit/accuracy disagreement explicitly; log probability alone cannot promote a claim. This diagnostic covers one task at two budgets. All other task/budget cells are unmeasured.

| Outcome | Interpretation | Claim and next stage |
|---|---|---|
| Lower bound exceeds five points | The predicted ordering holds throughout the specified comparison. | Submit that hypothesis for support at analysis; require independent items and allocations before a method trial. |
| Upper bound falls below five points | The quantitative prediction fails in at least one required cell. | Submit that hypothesis for refutation at analysis and identify the failed cell. |
| Interval touches the boundary, implementation check fails, or budget expires before completion | The comparison is unresolved. | Keep the affected hypothesis hypothesized; redesign only for an identified correctable failure. |

## Budget and pseudocode

Maximum 32 A100 GPU-hours total, at most eight execution hours using four A100s in parallel, excluding queue time. Time the one-item run before submission. If the projected complete comparison exceeds the cap, return for redesign without scoring a selectively shortened panel.

```text
build and hash four architectures; recount bytes at 16384 and 32768
generate paired prompts once; check positions, keys, hashes and size
run one complete paired item and all known-answer controls
for each frozen architecture, score every query in S, G and L
join all twelve responses by base query; audit logits and exact-match parser
compute six paired intervals, three hypothesis bounds and per-cell reports
```
~~~

~~~brief
**What changed.** We now have a test that can distinguish a change caused by the distance to an answer from one that requires storing and processing more text.

**Question.** In C-0117 (whether short-context measurements predict long-context configuration rankings), does a compressed model benefit more from precise keys than from precise weights when the answer moves farther away?

**Result.** The proposed test compares the same two allocations on Qwen3-8B under two memory caps. Each query is answered three times: with a short prompt, with the identical tokens assigned positions farther apart, and with real records filling that gap.

**Why we think so.** A verified paper showed that skipped positions can expose a model to long distances during training. The proposed change in compression rankings is reasoning only. Historical benchmark margins changed with length, but the winning configurations could also change.

**What would prove it wrong.** If real insertion reverses the winner while skipped positions reliably preserve the short-prompt winner, position alone fails to explain the reversal.

**Disagreements.** None recorded. Independent gate review is pending.

**Next.** We do not know yet whether the quantized model honors skipped positions throughout generation. Check one query first. The complete paired experiment is capped at 32 graphics processing unit hours.
~~~

~~~research-md
# Does compression ranking transfer to longer contexts?

## Problem

C-0117 (transfer of compression rankings across context lengths) asks whether a short measurement can tell us which allocation will answer correctly at deployment length. A historical comparison can change because different configurations fit in memory, because the search picks different configurations, or because the same two configurations genuinely reverse order. Only the last explanation requires a length-dependent account of their relative accuracy.

## What is established

The verified paper *PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training* (arXiv:2309.10400, training with position gaps) demonstrated a way to expose short sequences to long positional distances. No audited experiment establishes that this technique predicts compression rankings.

C-0010 (historical length-dependent benchmark margins) motivates the work. Across the historical four-family benchmark average, Llama’s search pick gained relative to knapsack as context grew, while Qwen3’s pick lost ground. Every historical 128K box pick exceeded the memory cap. These are archived observations; the fixed-pair mechanism remains untested.

## Current hypotheses

C-0118 (position alone reverses allocation preference) predicts that an allocation with higher key precision overtakes one with higher weight precision when the answer’s position is moved farther from its query. C-0119 (real intervening content induces the reversal) predicts that the change requires processing actual additional records. C-0120 (stable ordering at matched eligibility) predicts that one arm keeps its lead once the configuration pair and memory cap are fixed. All three are hypothesized.

One experiment distinguishes them. At each of two caps, freeze both configurations before generating responses. Compare exact answers to the same queries using ordinary short prompts, physically short prompts with skipped positions, and physically long prompts. A five-percentage-point advantage in the required direction is the minimum meaningful effect. Report both budgets separately with generated tokens and answer logits.

## Tried and dropped

G-0002 (matching prose-loss evaluation to deployment length) missed its adoption gate. G-0073 (counting top-key routing flips) found that more flips with length did not identify the winning configuration. G-0096 (transferring a fitted selector) missed its long-context gate. G-0128 (historical length-law and rotary-position checks) did not sustain its broad prediction. The current test changes position and physical occupancy separately and judges complete answers.

## Open questions and next step

We do not know yet whether a position gap reproduces the physically long winner. The cheapest check is one instrumented query verifying rotary indices, occupied cache slots and answer logits. The proposed full experiment uses 256 independent queries on one model and one retrieval task. Even a decisive result would need replication on additional allocations, tasks and Llama before it justified a search procedure.
~~~

```threads
threads:
  - problem: C-0117
    key_hypothesis: C-0118
    key_solution: null
    why: "Changing only rotary distance gives a cheap test of whether a short physical cache can reproduce a long-context allocation reversal."
```

One paired experiment tests all three hypotheses. Splitting them would duplicate the model runs. The next decision depends on measured exact-answer differences and the position and cache checks. [INFER]

```vote
next: A
focus: [C-0118, C-0119, C-0120]
reason: "Analyze whether skipped positions reproduce a physical-length reversal, whether real intervening records are necessary, or whether the same feasible allocation keeps winning."
est_cost_gpu_h: 32
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```