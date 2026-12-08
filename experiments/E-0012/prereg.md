# Preregistration — Answer stability under answer-preserving shuffles

**In plain words.** Reorder demonstrations or documents while keeping the correct answer fixed. Test whether the more stable compressed configuration follows the archived score ordering, and measure how often it gives a stable but wrong answer. [INFER]

- Type: discriminative
- Target claims: C-0042 (shuffle agreement tracks the historical winner).
- Depends on: none
- Question: Does reference-free answer agreement favor the knapsack at the two targets and `s0le` at the two controls?

## Machine-readable predictions

```predictions
- claim: C-0042
  metric: budgets_with_shuffle_agreement_matching_archived_point_order
  group: knapsack_vs_s0le
  direction: above
  threshold: 3
  why: "The registered prediction requires higher knapsack agreement at both targets and higher s0le agreement at both controls."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted observation | Competing observation |
|---|---|---|
| Shuffle stability tracks the historical ordering. | Agreement favors the knapsack at 5.155 and 5.762 GiB and `s0le` at 4.548 and 5.357 GiB. | At least two orders reverse, or agreement exceeds 0.98 for every arm. |
| Stability carries information about correctness. | More stable arms can be more accurate on prompts where stability and geometry disagree. | Stable wrong answers, ties or sparse disagreement can leave the comparison unresolved. |

## Design

- Manipulated variable: Change demonstration or document order while holding the gold answer, content, model configuration and greedy decoding fixed. Repeating the identical order is the simple baseline. [INFER]
- Model and data: Use the same frozen, classification-inclusive synthetic manifest, single-token answers and intact arm pairs as the geometry test. Start with 32 base prompts and two counterbalanced orders across three fixed generator seeds. Extend on timing grounds alone to approximately 200 prompts and four orders. The primary stability analysis requires no FP16 outputs. [INFER]
- Known answers: Repeating an identical prompt must return identical tokens under deterministic decoding. Verify answer invariance against the synthetic generator. A scripted constant wrong answer must receive full agreement and zero correctness. [INFER]

## Metrics

For each prompt, compute the fraction of order pairs with identical greedy answers and the fraction of orders answered correctly. Average within arm and budget. Report ties, stable wrong answers, all four signed contrasts and paired uncertainty over base prompts. Report the shared discordance analysis when geometry outputs exist. The control winners are defined by archived point estimate; the 4.548 GiB historical interval includes zero. [OBS:CHARTER.md] [INFER]

## Decision rule

| Outcome | Interpretation and next stage after audit |
|---|---|
| All four agreement signs match and the saturation falsifier is absent. | Retain C-0042 for independent prospective replication. |
| At least two signs oppose the historical ordering, or every arm exceeds 0.98 agreement. | Record the registered falsifier after audit. |
| One sign is wrong, signs tie, intervals are wide or discordant prompts are sparse. | Report partial agreement and correctness separately. Keep comparative explanatory power unresolved. |

## Budget

- Max GPU-hours: 8 on L40S hardware, with a one-prompt smoke test and reuse of identical cached outputs. This is a per-experiment ceiling; the candidates estimated 2–4 GPU-hours for the shared pilot and 4–8 for the larger shared design. [INFER]
- Max wall-clock: 8 hours on one GPU. [INFER]

## Pseudocode

```
verify each permutation retains the generator's gold answer
time one prompt and check identical-order repeatability
decode frozen orders and summarize agreement and correctness per base prompt
compare four budget signs and check saturation separately
report discordance counts and paired correctness if geometry outputs exist
```
