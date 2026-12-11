# T14 — Stage P final (after gate review): redundant evidence and allocation ranking

## Summary
Problem C-0098 asks whether a second, independently sufficient copy of the evidence can reverse which of two memory-matched compressed allocations of Qwen3-8B answers better. The reviewer's main criticism was right. My draft's headline metric, a "rescue fraction" of gold-answer log-probability damage, can pass while the complete-answer ranking never changes. Its planted-noise controls also changed the injection site and the correlation structure together, so they could not isolate noise independence.

The final design therefore tests the ranking question directly, at the ledger's 5.155 GiB target, with a smaller experiment. It compares a cache-lean and a weight-lean allocation against the 16-bit reference, on complete-answer exact match, with one or two copies of the evidence. The independent-noise mechanism is kept only as a follow-up that runs after a resolved reversal. Support for everything below is reasoning only; no experiment on this model has measured any of it.

## Response to the review

**I1 (accept).** The rescue fraction can pass without any accuracy reversal. The reviewer's example: single-copy damage of 2 nats for the cache-lean arm and 1 nat for the weight-lean arm, falling to 1.4 and 1 nat with two copies. The rescue fractions differ by 0.30 although the weight-lean arm wins throughout. A small or signed denominator also makes the ratio unstable, and my 80% power estimate was a guess. The primary quantity becomes the interaction R−S, with decisions made on intervals.
- S is the cache-lean minus weight-lean exact-match gap, averaged over the early-only and late-only placements.
- R is the same gap with both copies.

**I2 (accept, with one reservation).** The planted arms change the injection site and the correlation structure together, so matching their single-copy damage does not isolate correlation. The pruning arm and the archived comparator arms are not needed for the first decision.
- I drop the two planted-noise arms, the prune-lean arm and the knapsack and s0le arms from this ticket.
- Early-only and late-only runs are reported separately, with the 16-bit reference checking that each placement can support a correct answer.
- Reservation: the reviewer's follow-up (vary residual correlation at one cache injection site with matched marginal perturbations) is the right mechanism test. I defer it to its own ticket and do not preregister it now, since it is only worth running after a resolved reversal.

**I3 (accept).** The reused runner predicts one token, so it does not exercise complete-answer generation or the alignment of generated answers with teacher-forced gold spans. The one-item command now runs all three prompt conditions for both allocations and the reference, and asserts token placement, parser behaviour and memory. The reviewer reproduced the weight-fill arithmetic at 5.155 GiB with the project's memory helper. It reported 5.141226 GiB for the weight-lean arm and 5.154303 GiB for the cache-lean arm, a spread of about 0.013 GiB. That is reviewer-reported and I have not re-run it. The reviewer could not see the checkpoint and wheel paths, so the smoke command checks them inside the container.

**Critique of the counter-proposal.** The interval rule is sound, but it needs a large sample to resolve R−S inside ±5 percentage points. I estimate a paired difference-of-differences on binary outcomes with about 30% discordant items at SE ≈ 0.03 for 400 items. That figure is a planning guess, not a measurement. A kill (interval inside ±5 percentage points) may therefore stay unresolved, and the run would return HOLD. I accept that outcome. The 30-item pilot measures the real discordance and reports the projected interval width before the full run. The sample is capped at 400 items and is not enlarged afterwards.

## Divergences and rival explanations kept
- **C-0099 (redefined):** the ranking of the cache-lean and weight-lean allocations flips between one and two copies.
- **C-0100 and C-0101** stay as diagnostic rivals, read from the same run. C-0100: the second copy only widens the FP16 margin, so any flip is an exact-match ceiling artifact. C-0101: the gain is only a nearer copy. The reviewer noted their readouts can overlap, so they are labelled diagnostic and no kill is attached to them.
- **Competing rival from the review (KVDiagnosis, arXiv:2608.09412):** a second record may help by increasing attention to the answer even when the errors at the two records are correlated. A flip therefore would not by itself show noise averaging. This is the reason the mechanism test is a separate ticket.
- **Closest prior work:** the redundancy paper (arXiv:2608.13956) found no significant correctness gain from exact duplication in RAG, without compression. No located paper compares complete-answer rankings of memory-matched joint weight and cache allocations. Nearest project attempt: G-0088 (direct-path error energy plus query-key noise), withdrawn with correlation unmodelled. This design makes no per-configuration score, so it does not revive it.

## Targets 2 and 3
- **C-0093 (audit status of the shuffle experiment E-0012):** the ledger is left unchanged, as the reviewer proposed. If a decision ever needs E-0012's evidentiary credit, run a zero-GPU audit scoped to its locked comparison. My earlier parking of the claim is withdrawn.
- **C-0090 (classify stored answer failures):** no new result and no experiment from this thread. The run below records prefix-correct versus wrong-from-the-start failures for its own synthetic outputs.

## Ranked shortlist
1. **C-0099:** complete-answer ranking reversal under redundancy. Cheap, decisive for the ranking question, and the only candidate that can lead to a method.
2. **C-0100:** uniform margin rescue. This is the most probable boring explanation. It is read from the gold log-probabilities in the same run.
3. **C-0101:** nearest-copy recency, read from the same run.

```claims-jsonl
{"op":"add","id":"C-0099","kind":"hypothesis","title":"Second copy reverses allocation ranking","statement":"On Qwen3-8B at 16K tokens and a 5.155 GiB cap, a cache-lean and a weight-lean allocation have opposite signs of complete-answer exact-match gap when the gold record appears once versus twice, so single-source retrieval can misrank memory-matched allocations for workloads with redundant evidence.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2608.14191"},{"type":"citation","ref":"arXiv:2402.02750"}],"parents":["C-0098"],"predictions":["Simultaneous 95% paired item-bootstrap intervals put the cache-lean minus weight-lean exact-match gap on opposite sides of zero for the single-copy conditions (S) and the two-copy condition (R), and the interval for R minus S lies outside plus or minus five percentage points."],"falsified_by":"The paired 95% interval for R minus S lies entirely inside plus or minus five percentage points, with the 16-bit reference answering correctly in every condition on at least 90% of items.","if_true":"Authors of mixed-precision weight and cache allocators would keep candidates that single-source retrieval eliminates, and benchmark designers would control evidence multiplicity when ranking compression configurations.","source":"both"}
{"op":"add","id":"C-0100","kind":"hypothesis","title":"Redundancy rescues all allocations equally","statement":"On Qwen3-8B at 16K tokens and 5.155 GiB, a second identical copy of the gold record shrinks the FP16-referenced gold-answer log-probability damage of the weight-lean and cache-lean allocations by the same fraction, so any exact-match ranking change under redundancy is a ceiling artifact.","status":"hypothesized","evidence":[],"parents":["C-0098"],"predictions":["The ratio of summed two-copy damage to mean summed single-copy damage differs by less than 0.05 between the cache-lean and weight-lean allocations, and no exact-match reversal appears on the gold-span log-probability scale."],"falsified_by":"A paired 95% interval for the difference of those damage ratios between the two allocations lies entirely outside plus or minus 0.05.","if_true":"Benchmark designers comparing compressed long-context models could ignore evidence redundancy and report gold log-probability margins instead of exact match.","source":"A"}
{"op":"add","id":"C-0101","kind":"hypothesis","title":"Apparent redundancy gain is nearest-copy recency","statement":"On Qwen3-8B at 16K tokens and 5.155 GiB, the exact-match accuracy of each allocation with two gold copies equals its accuracy with the gold record at the better single placement, so redundancy gains are positional recency effects rather than evidence aggregation.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2503.04388"}],"parents":["C-0098"],"predictions":["For each compressed allocation, two-copy exact-match accuracy exceeds the better single-placement accuracy by at most 2 percentage points."],"falsified_by":"For either allocation, two-copy accuracy exceeds the better single-placement accuracy by more than 5 percentage points with a paired 95% interval excluding zero.","if_true":"Authors of multi-needle and multi-document compression evaluations would have to control the distance from the query to the nearest evidence copy.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2608.14191","title":"KV Cache Compression Through the Lens of Transform Coding"}
{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"}
{"id":"arXiv:2503.04388","title":"More Documents, Same Length: Isolating the Challenge of Multiple Documents in RAG"}
{"id":"arXiv:2610.26401","title":"One Fact, Many Places: Redundant Evidence in Long Visual Documents Breaks Single-Gold Evaluation of Retrieval, Citation and Attribution"}
{"id":"arXiv:2608.13956","title":"How retriever redundancy and diversity impact RAG effectiveness"}
{"id":"arXiv:2608.09412","title":"KVDiagnosis: A Diagnostic Benchmark for KV-Cache Compression in Long-Context Language Models"}
```

```searches-jsonl
{"query":"KV cache quantization error independent across tokens averaging attention versus weight quantization correlated error","where":"web","purpose":"novelty of the independent-noise mechanism behind C-0099","found":[{"id":"arXiv:2608.14191","title":"KV Cache Compression Through the Lens of Transform Coding","relevance":"partial","note":"Models per-token KV error as independent white noise and states this is an idealization."}],"conclusion":"No located work compares cross-position error correlation of KV and weight quantization or tests it under duplicated evidence."}
{"query":"language model repeated identical evidence duplicate documents RAG redundancy answer accuracy","where":"web","purpose":"closest prior work for C-0099 (found during review)","found":[{"id":"arXiv:2608.13956","title":"How retriever redundancy and diversity impact RAG effectiveness","relevance":"high","note":"Exact duplication gave no significant correctness gain in its setup, without compression."}],"conclusion":"Controlled duplication exists without compression; the memory-matched allocation ranking question is open."}
```

~~~prereg
# Preregistration — Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB?

**In plain words:** Qwen3-8B gets a 16K-token list of key–value records and must output one value. The gold record appears once (early, with a same-length distractor late, or the reverse) or twice (both slots). We compare two compressed configurations of equal memory, one that spends its compression on the KV cache and one on the weights, on whether the complete answer is exactly right. If the cache-lean configuration is behind with one copy and ahead with two (or the reverse), single-source retrieval tests can misrank allocations. If the gap barely moves, redundancy is irrelevant to ranking at this scale.

- Type: discriminative
- Target claims: C-0099, C-0100, C-0101 (problem C-0098)
- Code change: small (new probe `tests/rloop/t14_redund.py` adapted from `tests/rloop/e0012_shuffle.py`: UUID record generator, complete greedy decode with parser, teacher-forced gold-span log-probability, arm construction via `tests/rloop/e0013_frame.py` `memory()`)
- Depends on: none
- Size: pilot of 30 base items, then a fixed 400 base items, each in 3 conditions (S_early, S_late, R) for 3 arms (fp16, W_lean, KVq_lean). The unit is the base item, paired across arms and conditions.
  - Decision: promote or drop a ranking-reversal risk. The smallest effect that matters is 5 percentage points in R−S.
  - Expected noise: with about 30% discordant items the SE of R−S is about 0.03 at 400 items. This is a planning guess. The pilot measures the actual discordance and reports the projected interval width. No enlargement beyond 400 items.
  - A kill (interval inside ±5 points) may stay unresolved at this size, and the outcome is then HOLD.
- Inputs (all must exist in the job container; the smoke command checks them first):
  - `/SSD/huggingface/Qwen/Qwen3-8B`
  - `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`
  - `config/qwen3.json`
  - `tests/rloop/e0012_shuffle.py`
  - `tests/rloop/e0013_frame.py`
  - `/NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl` and `/NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl`
- Start from: `tests/rloop/e0012_shuffle.py` (evaluator setup, `ev.sample(arch)`, cache-path forward under `torch.no_grad`). Replace `gen_prompt` with the UUID record generator. Replace the one-token `answer()` with greedy decoding of at most 48 new tokens plus a teacher-forced gold-span log-probability. Add `--arm fp16|W_lean|KVq_lean`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t14_redund.py --arm all --n 1 --smoke --check-inputs --out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke.jsonl"`
  - It must check input paths, then emit all three conditions for one seeded item in each of the three arms.
  - It asserts equal token length across conditions, slot offsets, and the parser on a known and a corrupted UUID.
  - It asserts that prompt plus up to 48 generated tokens fits 16,384 total tokens.
  - A failed check gives an inconclusive smoke result before any full run.
- Expected fields: `arm`, `cond`, `item_id`, `n_tok`, `slot_offsets`, `gold_lp_span`, `pred_text`, `exact`, `prefix_correct_chars`, `arch_mem_bytes`, `arch_hash`, `prompt_hash`.
- Question: at matched 5.155 GiB, does the cache-lean minus weight-lean exact-match gap change sign, or by more than 5 percentage points, when the gold record appears twice?

## Machine-readable predictions
```predictions
- claim: C-0099
  role: win
  metric: interaction_R_minus_S
  group: KVq_lean
  vs: W_lean
  direction: above
  threshold: 0.05
  why: "The cache-lean minus weight-lean exact-match gap changes by more than 5 percentage points between single-copy and two-copy conditions, with opposite signs resolved by simultaneous 95% intervals."
- claim: C-0099
  role: kill
  metric: interaction_R_minus_S
  group: KVq_lean
  vs: W_lean
  direction: below
  threshold: 0.05
  why: "The 95% interval for R minus S lies entirely inside plus or minus 5 percentage points, so a practically important ranking interaction is ruled out for this allocation pair."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted if true | Predicted if false |
|---|---|---|
| C-0099 ranking reverses under redundancy | S and R gaps have opposite resolved signs; R−S outside ±5 points | R−S interval inside ±5 points |
| C-0100 uniform margin rescue (diagnostic) | damage ratios within ±0.05 between arms; no flip on the log-probability scale | resolved ratio difference |
| C-0101 recency (diagnostic) | two-copy accuracy ≤ better single placement + 2 points | exceeds it by more than 5 points, interval excluding zero |

## Design
- **Manipulated:** evidence condition (S_early, S_late, R) and allocation arm.
- **Prompts:** fresh synthetic, seeded from `t14|seed|j`, no verdict data. About 16K tokens of `Key: <uuid4>  Value: <uuid4>` records with unique keys and values. The query asks for one key's value. The distractor record has an unqueried key and a unique value of matched token length. Prompts differ across conditions only in the two slots. Gold uniqueness is asserted per prompt.
- **Arms** (both lean arms must fall within [cap − 0.05 GiB, cap] at cap = 5.155 GiB by `memory()`; the two measured byte counts are reported):
  - *W_lean:* K and V at 4 bits, group 128, no pruning. Whole layers are raised from 3 to 4 weight bits at evenly spaced indices as far as the cap allows.
  - *KVq_lean:* K and V at 2 bits, group 128, no pruning. The weight rule is the same.
  - *fp16* reference (no compression).
- **Controlled:** prompt text outside the slots, token length, greedy decoding, L40S for every arm, cache path identical to e0012.
- **Strongest simple baseline:** the fp16 arm, plus the single-copy conditions of each arm.
- **Seeds / items:** 400 base items over 4 generator seeds, one deterministic run per arm.
- **Sanity tests (any failure gives outcome I):**
  - (a) FP16 exact match ≥ 0.90 in each of S_early, S_late and R.
  - (b) The gold recomputed from the rendered text matches on 100% of prompts.
  - (c) The measured memory band holds and the byte counts are reported.
  - (d) The parser accepts a known UUID and rejects a corrupted one.
  - (e) FP16 log-probabilities are identical across two runs of 5 items.

## Metrics
- **Primary:** S = cache-lean minus weight-lean exact-match gap averaged over S_early and S_late. R = the same gap under the two-copy condition. R−S with a paired item bootstrap (10,000 draws, items resampled jointly across conditions and arms) and simultaneous 95% intervals for S, R and R−S.
- **Secondary and diagnostic:**
  - Two-copy accuracy against each single placement separately, per arm (C-0101).
  - FP16-referenced gold-span log-probability damage (summed over value tokens) per arm and condition, and the ratio of two-copy damage to mean single-copy damage (C-0100).
  - Failure classes per arm and condition (correct-prefix-then-wrong versus wrong from the first character).
- Tokens, logits and generated text are stored per item.

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Any sanity check fails | The setting cannot decide | none (outcome I) | D (redesign) |
| S and R have opposite resolved signs and R−S resolves beyond ±5 points | Ranking reverses under redundancy for this pair | C-0099 proposed supported | P: a separate mechanism ticket varying residual correlation at one cache injection site with matched marginal perturbations, and a zero-GPU count of KILT items with two or more gold-bearing passages |
| R−S interval wholly inside ±5 points | No practically important interaction for this pair | C-0099 proposed refuted; C-0100 or C-0101 read from the diagnostics | STOP this thread |
| Anything else | Unresolved | none (HOLD) | A: report intervals and the projected size needed |

## Budget
- Cost per arm: 400 items × 3 conditions × (16K prefill ≈ 5 s + decode ≈ 1.5 s) ≈ 2.2 GPU-h. Three arms ≈ 6.5 GPU-h, plus the 30-item pilot and model loads. **Cap: 10 GPU-h** on L40S, QOS normal, one job per arm.

## Pseudocode
```
items = [gen(seed, j) for seed in 0..3 for j in 0..99]
for arm in [fp16, W_lean, KVq_lean]:            # one job each
    model = build(arm)                           # memory() checked against the band
    for it in items:
        for c in [S_early, S_late, R]:
            prefill through the cache path (no_grad); decode greedily (<= 48 tokens)
            lp_span = teacher-forced sum log p(gold value tokens)
            write(arm, it.id, c, lp_span, pred, exact, prefix_chars, n_tok, mem, hashes)
analysis: S, R, R-S with a joint item bootstrap; damage ratios; per-placement comparison
```
~~~

~~~concept
flowchart LR
  P["16K records: gold once (early or late) or twice (changed)"] --> M[Qwen3-8B]
  A["Cache-lean vs weight-lean at 5.155 GiB"] --> M
  F[FP16 reference] --> E
  M --> E[complete-answer exact match]
  E --> S["gap S (one copy)"]
  E --> R["gap R (two copies)"]
  S --> I["R minus S with 95% interval"]
  R --> I
~~~

~~~brief
**What changed.** The redundant-evidence question is now a direct test of whether a second copy reverses the ranking of two equal-memory configurations, after the reviewing model showed that my first metric could pass without any ranking change.
**Question.** When a second passage that independently answers the question is added, does the ordering of a cache-lean and a weight-lean compressed configuration of Qwen3-8B at 5.155 GiB change?
**Result.** One experiment compares the two configurations and the full-precision model on complete-answer accuracy, with the gold record once (early or late) or twice, on 400 fresh 16K-token lookup prompts. It is reported with intervals. The explanation of why (independent cache noise averaging out) is deferred to a follow-up that runs only if the ranking flips.
**Why we think so.** Reasoning only. A published analysis models per-token cache error as independent, but no paper we found tests duplicate evidence under compression at equal memory. A rival explanation is that a second copy simply raises attention to the answer.
**What would prove it wrong.** The change in the accuracy gap between the two configurations stays within plus or minus 5 percentage points, with the full-precision model answering correctly on at least 90% of items.
**Disagreements.** Resolved: the other model's critique was accepted in full. The remaining uncertainty is that 400 items may not be enough to rule an effect out, in which case the answer is "unresolved".
**Next.** Run it, about 10 GPU-hours on L40S, then analyze.
~~~

~~~research-md
# actquant T14 — redundant evidence and allocation ranking — research overview
## Problem
The project looks for search metrics and methods that choose weight-bit, KV-cache-bit and key-pruning allocations for Qwen3-8B at 16K context, beating knapsack and grid search at equal memory. Retrieval-style prompts often carry the answer in more than one passage. Problem C-0098 (redundant evidence and allocation ranking) asks whether a second, independently sufficient passage can reverse which of two memory-matched allocations gives more complete correct answers. If it can, scoring candidates on single-source retrieval could misrank them.
## What is established
Nothing in this thread yet. Related results from elsewhere in the project:
- E-0013 (audited pilot with random allocations): most failed key-value outputs began with the correct value and then went wrong (C-0079).
- E-0004 (audited archive re-analysis): the knapsack's 5.155 GiB lead over the project's own pick depends on the retrieval, in-context-learning and single-document-QA families (C-0081).
## Current hypotheses
- **C-0099, second copy reverses the ranking** (hypothesized, reasoning only). The cache-lean versus weight-lean gap in exact-match accuracy changes sign or by more than 5 percentage points when the gold record appears twice. Tested by the experiment below.
- **C-0100, uniform margin rescue** and **C-0101, nearest-copy recency** (hypothesized, diagnostic rivals read from the same run).
- Deferred mechanism: cache error being independent across copies while weight error is shared. It is tested only after a resolved reversal, by varying correlation at one injection site with matched marginal perturbations.
## Tried and dropped
- Rescue-fraction primary metric: it can pass without any accuracy reversal.
- Planted-noise and pruning arms in the first test: they change several factors at once.
- Paraphrased-copy variant: deferred until the first result.
## Open questions and next step
Run the three-arm redundancy experiment (about 10 GPU-hours). If the ranking reverses, run the mechanism ticket and count KILT items with two or more gold-bearing passages (no GPU). If not, close C-0098 for this allocation pair. We do not know yet whether ThinK pruning behaves like shared or independent error.
~~~

```threads
threads:
  - problem: C-0098
    key_hypothesis: C-0099
    key_solution: null
    why: "A resolved reversal under redundant evidence would show that single-source retrieval scoring can misrank equal-memory allocations."
```

```response
- id: I1
  issue: "The rescue-fraction primary can pass while the complete-answer ranking stays fixed, and the 80% power estimate is unsupported."
  decision: accept
  reason: "The reviewer's numeric example is correct, so the primary quantity becomes the complete-answer gap interaction R minus S with interval-based promote and kill rules and a pilot-based size check."
  changed: "Prereg predictions block (win and kill rows now on interaction_R_minus_S); prereg Size (30-item pilot, fixed 400 items); C-0099 statement, predictions and falsified_by rewritten around ranking; rescue-fraction rows removed."
- id: I2
  issue: "The planted arms and joint weight and cache allocations change several factors, so they cannot identify noise independence as the cause."
  decision: accept
  reason: "Matching single-copy damage does not isolate correlation; the first test should only answer the ranking question, and the mechanism test belongs in a separate ticket after a reversal. I keep that mechanism test unregistered until then."
  changed: "Prereg Arms (plant_iid, plant_shared, P_lean, knapsack and s0le removed; fp16, W_lean, KVq_lean remain); early-only and late-only reported separately; decision-table next stage now names the separate mechanism ticket; C-0100 and C-0101 relabelled diagnostic."
- id: I3
  issue: "The existing runner predicts one token, the smoke design covers one allocation, and some inputs could not be verified."
  decision: accept
  reason: "A single one-item command that checks inputs and exercises all three conditions for all three arms is cheap and prevents a wasted run."
  changed: "Prereg One-item command (--arm all --check-inputs; asserts token length, slot offsets, parser, and the 16,384-token cap with 48 new tokens); Expected fields now include prompt_hash, slot_offsets and arch_mem_bytes."
```

## Vote
The experiment is queued, so the thread moves to analysis. C-0093 stays open and unchanged, as the reviewer proposed.

```vote
next: A
focus: [C-0099, C-0100, C-0101]
reason: "Analyze the three-arm redundancy experiment, which tests whether a second copy of the evidence reverses the ranking of an equal-memory cache-lean and weight-lean configuration of Qwen3-8B at 5.155 GiB (about 10 GPU-hours)."
est_cost_gpu_h: 10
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