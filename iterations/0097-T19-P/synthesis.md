I revised the experiment for C-0117 (whether compression rankings transfer across context lengths) from a hand-built pair comparison to a fixed-pool ranking test. It compares ordinary short prompts with prompts that use the same tokens at longer rotary distances, then checks both rankings on fresh, physically long prompts. The position intervention has published precedent. Its ability to select better compressed allocations remains untested. [OBS:draft.md] [OBS:review.md] [FACT:arXiv:2309.10400] [INFER]

```response
- id: I1
  issue: "Six simultaneous five-point margins can leave the experiment inconclusive even when length materially changes allocation rankings."
  decision: alternative
  reason: "A short-prompt sign requirement is unnecessary, and dividing by a potentially near-zero long-minus-short contrast makes the proposed fractions unstable. A paired comparison of the two locked picks on independent long items directly tests whether the position intervention changes a useful decision."
  changed: "Replaced the six signed-margin rows with C-0122 win and kill rows for long-prompt exact-match gain, plus a rank-transfer win criterion. Retained paired differences for interpreting the mechanism."
- id: I2
  issue: "The draft commits the full run before checking runtime, position handling, or paired outcome noise."
  decision: alternative
  reason: "A one-item integration and timing check can establish whether the test is runnable. Stopping the experiment on a noisy, observed short-versus-long accuracy gap could discard a useful selector and would make a small gap hard to interpret."
  changed: "Added a complete one-item smoke command and pre-run timing gate. Fixed sample sizes and prohibited continuation decisions based on measured accuracy."
- id: I3
  issue: "A result on one hand-built pair does not test a useful ranking procedure."
  decision: accept
  reason: "A frozen independent pool allows the positional probe to make a real selection decision against an ordinary short-prompt rival. Measuring both picks on fresh dense prompts also checks whether improved global rank agreement helps at the top of the pool."
  changed: "Added C-0122 and replaced the hand-built pairs with eight byte-matched archive allocations. The preregistration freezes the pool and requires independent calibration and verdict seeds."
- id: I4
  issue: "A comparison at the assumed native window edge could confound the positional result."
  decision: accept
  reason: "The checked-in checkpoint declares a 40,960-token window. A 24,576-token ceiling keeps the initial test inside that window and reduces dense-prefill cost."
  changed: "Set the dense ceiling to 24,576 tokens including decode. The skipped prompt uses the dense tail's exact positions."
```

## Analysis

The archived results motivating C-0117 compare search procedures whose chosen configurations could change with length. C-0010 (historical length-dependent benchmark margins) records that, relative to knapsack, the four-family benchmark margin rose from +1.29 to +3.17 score points between approximately 16,000 and 64,000 tokens on Llama and fell from −0.82 to −1.84 points between approximately 16,000 and 32,000 tokens on Qwen3. The ledger gives no independent search-seed count for those comparisons. The history motivates freezing the candidate pool and checking each configuration’s memory at the target length. [OBS:knowledge/INDEX.md] [INFER]

With rotary position embeddings, an attention score contains a term proportional to \(q^\top R_{j-i}k\), where \(R_{j-i}\) depends on relative displacement. A position gap changes how key reconstruction error projects onto a query even when the input tokens are fixed. Actual insertion also adds keys and values, changes the attention denominator and can change later hidden states. The positional proxy is plausible if the first effect carries enough information to distinguish allocations by complete-answer accuracy. [INFER]

*PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training* uses gaps to train short sequences across longer distances. *Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long* is closer because it uses position skipping to improve length transfer for attention routing and also studies quantized indexer keys. *PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs* documents a short-context calibration limitation linked to rotary key distributions. The remaining gap in the located work is a comparison of ordinary and skipped-position rankings of **frozen joint weight, key/value cache and pruning allocations**, judged by independent full-length answers. *Evaluating Quantized Large Language Models* supplies evidence that quantization outcomes depend on length. [FACT:arXiv:2309.10400] [FACT:arXiv:2611.29664] [FACT:arXiv:2505.18610] [FACT:arXiv:2402.18158] [INFER] [PoSE](https://arxiv.org/abs/2309.10400) · [Position-Skipped Distillation](https://arxiv.org/abs/2611.29664) · [PM-KVQ](https://arxiv.org/abs/2505.18610) · [Evaluating Quantized Large Language Models](https://arxiv.org/abs/2402.18158)

The nearest internal precedent is G-0128 (historical length-law and rotary-position checks), which missed its gate. Its different-mechanism criterion motivates a distinct observable here: changing indices alone must improve selection within a frozen, target-length-feasible pool on independent dense items. G-0073 (top-key routing flips), G-0002 (deployment-length prose loss), and G-0096 (a transferred fitted selector) remain closed. The new experiment uses complete generated answers and an explicit positional intervention. It leaves those earlier methods out of the comparison. [OBS:knowledge/graveyard.jsonl] [INFER]

### Competing interpretations

| Interpretation | Prediction | Observation that would undermine it |
|---|---|---|
| Position carries transferable ranking information | The skipped ranking agrees more closely with the dense ranking, and its locked pick answers more dense items correctly than the ordinary short pick. | A resolved absence of either rank improvement or dense-answer gain. [SPEC] |
| Real intervening content drives the material ranking changes | The dense ranking is reproducible across independent item halves, while skipped positions add little agreement over ordinary short prompts. | Skipping positions improves agreement and the locked pick wins on fresh, physically long prompts. [SPEC] |
| Ranking differences are too small or noisy at this resolution | The dense ranking is unstable across independent item halves, or the ordinary and skipped procedures select the same configuration. | A reproducible dense ranking and a resolved gain for the skipped pick. [SPEC] |

The most informative measurement per graphics processing unit hour is the paired dense exact-match difference between the two picks, using dense responses already needed to assess the pool ranking. Dense split-half agreement helps interpret a weak transfer result. It cannot isolate the effects of cache occupancy, distractor competition, and changed intermediate representations from one another. [INFER]

## Open questions

It is unknown whether the loaded quantized model honors separate rotary indices and dense cache offsets throughout generation. The one-item check tests that directly. The inspected archive has 118 distinct allocations within 16 MiB below the 5.762 GiB cap at 24,576 tokens. The eight closest eligible allocations span 932,576 bytes under the project memory formula. No verified historical verdict exists for this exact eight-arm pool. The retrospective oracle shortfall reported in the Charter applies to a different pool. A positive result here would justify evaluating a prospective selector only after computing the relevant pool’s benchmark upper bound. [OBS:CHARTER.md] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [INFER]

## Dropped

The draft’s directional claims about key-rich versus weight-rich allocations and its six-margin gate are withdrawn. The two-arm contrast did not test pool selection, and neither the rotary identity nor existing measurements establish the assumed direction on ordinary short prompts. Mechanism alternatives remain in the interpretation table without ledger status changes. [OBS:draft.md] [OBS:review.md] [INFER]

## Ranked shortlist

1. **C-0122 (skipped-position ranking transfer).** Test whether an otherwise identical short calibration prompt improves the choice of allocation at longer deployment length. The ordinary short selector is the compute- and tuning-matched rival. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0122","kind":"hypothesis","title":"Skipped positions improve length-transfer ranking","statement":"For a frozen byte-matched pool of eight Qwen3-8B joint compression allocations at 5.762 GiB, calibrating with skipped rotary positions improves agreement with the dense 24,576-token synthetic retrieval ranking and improves the selected allocation's exact-match accuracy relative to ordinary short calibration.","status":"hypothesized","evidence":[],"parents":["C-0117"],"predictions":["Skipped calibration achieves Spearman agreement of at least 0.60 with dense exact-match ranking and exceeds ordinary short calibration by at least 0.20 in Spearman correlation.","The skipped calibration winner gains at least 10 exact-match percentage points on independent dense items, with a positive paired 95% lower confidence bound, over the ordinary short calibration winner."],"falsified_by":"The two calibration procedures select the same allocation under the frozen tie rule, or the paired 95% upper bound on dense exact-match gain falls below zero.","if_true":"Compression researchers could use short physical prompts with deployment-scale rotary distances to screen allocations before paying for dense context evaluations.","source":"both"}
```

```refs-jsonl
{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training"}
{"id":"arXiv:2611.29664","title":"Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long"}
{"id":"arXiv:2505.18610","title":"PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs"}
{"id":"arXiv:2402.18158","title":"Evaluating Quantized Large Language Models"}
```

```searches-jsonl
{"query":"LLM KV quantization mixed precision allocation ranking skipped position sparse rotary synthetic retrieval long context proxy PoSE","where":"web","purpose":"Check whether skipped rotary positions have been used to rank frozen joint compression allocations by dense answer accuracy.","found":[{"id":"arXiv:2611.29664","title":"Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long","relevance":"high","note":"Uses skipped positions for sparse attention indexer training and studies indexer key quantization."},{"id":"arXiv:2505.18610","title":"PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs","relevance":"partial","note":"Identifies a length-dependent rotary key calibration issue and proposes progressive cache quantization."},{"id":"arXiv:2401.18079","title":"KVQuant: Towards 10 Million Context Length LLM Inference","relevance":"partial","note":"Uses pre-rotation key quantization to mitigate rotary effects on key distributions."}],"conclusion":"The located work establishes close precedents for positional transfer and quantizer interaction. The search did not locate the frozen joint-allocation ranking comparison."}
```

~~~prereg
# Preregistration — Skipped-position calibration versus ordinary short calibration

Use two inexpensive versions of the same short prompts to choose among eight allocations. Then score the locked choices on independent dense prompts to test whether exposing the model to longer rotary distances improves selection.

- Type: poc
- Target claims: C-0122
- Code change: small
- Depends on: none
- Size: 64 independent calibration queries and 128 independent dense verdict queries, generated using disjoint deterministic seeds 11997 and 12097. Every query is paired across applicable arms. For the locked picks, the paired exact-match difference has item values −1, 0, or +1. At 25% discordance, an unmeasured planning assumption, its standard error is at most 4.42 percentage points across 128 items. The worst-case bound is 8.84 points. A 10-point gain with a positive confidence bound advances the proxy. Smaller effects or high discordance can lead to HOLD. The eight configurations are a fixed pool, with rank statistics conditional on that pool.
- Inputs: In `/login2-data/leesangjun/SJ/actquant/search`, use `tests/rloop/e0013_frame.py`, `config/qwen3.json`, `evaluator.py`, the `model/`, `quant/`, and `utils/` directories, `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`, and `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`. The checkpoint and tokenizer are under `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, mounted at `/SSD/huggingface/Qwen/Qwen3-8B/`. Use the existing job wrapper and two wheels named below. Generate both query sets inside the run and initialize the evaluator with empty datasets.
- Start from: Use `tests/rloop/e0013_frame.py` for memory accounting and adapt the native inference path from `tests/rloop/t14_redund.py` and `tests/rloop/e0028_swap.py` into new `tests/rloop/t19_gap.py`. Keep native key and value grouping and disable the swap intervention. The two inference scripts are implementation references. The new runner does not import them.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t19_gap.py --n-cal 1 --n-verdict 1 --sanity --out /tmp/t19_gap_smoke.jsonl"`
- Expected fields: allocation hash, memory in bytes at each physical length, cap, arm and query identifiers, prompt hash, observed rotary indices and physical cache offsets, generated token IDs, parsed answer, exact match, per-token gold logits and timing.
- Question: Can skipped-position calibration choose a better dense-context allocation than ordinary short calibration from the same pool?

## Machine-readable predictions

`pick_gain_pp`, `pick_gain_lcb_pp`, and `pick_gain_ucb_pp` already subtract the measured ordinary short selector from the skipped selector. `rho_gain` subtracts ordinary short from skipped Spearman agreement with the same dense ranking. `same_pick` is 1 for identical locked configuration hashes and 0 otherwise.

```predictions
- {claim: C-0122, role: win, metric: pick_gain_pp, group: transfer, direction: above, threshold: 10, why: "The skipped selector yields a practically meaningful dense exact-answer gain over the ordinary short selector."}
- {claim: C-0122, role: win, metric: pick_gain_lcb_pp, group: transfer, direction: above, threshold: 0, why: "The paired dense verdict excludes zero gain."}
- {claim: C-0122, role: win, metric: rho_skipped, group: transfer, direction: above, threshold: 0.60, why: "Skipped calibration substantially agrees with the dense ranking."}
- {claim: C-0122, role: win, metric: rho_gain, group: transfer, direction: above, threshold: 0.20, why: "Skipped positions add substantial rank agreement over the ordinary short rival."}
- {claim: C-0122, role: kill, metric: pick_gain_ucb_pp, group: transfer, direction: below, threshold: 0, why: "The skipped selector reliably loses to the measured rival on dense answers."}
- {claim: C-0122, role: kill, metric: same_pick, group: transfer, direction: above, threshold: 0.5, why: "Identical locked picks make the positional intervention unable to improve the tested decision."}
```

## Hypotheses under test and predictions

| Explanation | Expected result |
|---|---|
| C-0122, position transfers useful ranking information | Rank agreement improves and the skipped selector wins on dense exact match. |
| Real intervening content matters | The dense ranking is reproducible but skipped calibration adds little rank agreement. |
| Weak separation or item noise | Dense rankings vary across item halves, calibration scores tie, or the two procedures select the same allocation. |

## Design

- **Manipulated variable.** Ordinary and skipped calibration see exactly the same 16,320 prompt tokens. Insert an 8,192-position gap between a head block containing a unique target record and the tail block containing its query in the skipped condition. Dense verdict prompts built from independent queries contain 8,192 actual intervening tokens, yielding 24,512 prompt tokens. Reserve 64 tokens for decoding. Match tail positions between the skipped and dense layouts. Dense insertion jointly changes content and physical cache occupancy.
- **Controlled variables.** Use deterministic greedy decoding, the same prompt grammar and cache implementation, the same short query for both calibrators, and the same dense query for all eight configurations. Use a standalone synthetic record generator with no benchmark files or templates. Use distinct seeds and reject duplicate keys and any cross-split collision before inference. Malformed outputs count as incorrect.
- **Pool and baseline.** Read only architecture fields from the knapsack-independent archive. Deduplicate using SHA-256 of sorted compact JSON. With `NTOK=24576`, retain feasible architectures within 16 MiB below the cap, sort by descending bytes then ascending hash, and freeze the first eight. Recount bytes at 16,384 and 24,576 tokens. Select maximum calibration exact match, breaking ties by ascending hash, separately for ordinary and skipped calibration. Freeze both picks and the two rankings before the dense verdict. The ordinary selector has the same data, physical token count, number of model evaluations, and tie rule.
- **Model and seeds.** One Qwen3-8B checkpoint on A100-80GB throughout. The 64 calibration queries and 128 verdict queries are the independent units. The one-item smoke run is excluded from the full analysis if it changes implementation or scoring.
- **Known answers.** Check identical ordinary and skipped token hashes, dense-length tail indices, and contiguous physical cache slots at prefill and decode. A zero-gap replay must match ordinary generated IDs and logits within the fixed inference tolerance. Assert 8,192 fewer occupied slots for the skipped layout than the corresponding dense layout in an instrumented fixture. Inject a known rank ordering, a tied ranking, and a known paired accuracy gain to verify metrics and gate outcomes. Check the hard memory cap before inference.

## Metrics

Primary outcome is the 128-item paired dense exact-match gain of the locked picks, with a two-sided 95% paired interval for the difference of discordance probabilities obtained by inversion of the paired multinomial likelihood-ratio test. Report Spearman agreement using midranks, paired item-bootstrap intervals for the two agreements and their difference, and dense split-half rank stability using a split fixed by item index. If a ranking is constant, report its correlation as undefined and withhold rank-based promotion. Identical valid picks still trigger the same-pick kill criterion.

Report scores, malformed outputs, wrong-record copies, suffix errors, full generated token IDs, answer-boundary gold logits, and paired gold-span log probabilities for every scored arm and condition. Audit score parsing and logit alignment before emitting any decision metrics. This pilot measures one synthetic task at one budget. It does not fill any unmeasured benchmark task or budget cell.

## Decision rule

| Outcome | Interpretation | Claim status and next action |
|---|---|---|
| All win rows pass and no kill row passes | Skipped calibration improves both the ranking and the actual selection on the fixed pool. | Analyze for support after audit. Establish the benchmark oracle bound for the proposed candidate set before any prospective benchmark selector trial. |
| A kill row passes on valid data | Skipping positions failed to improve the tested decision. | Analyze for refutation of C-0122 at this model, pool, length and task. Use rank stability and output errors to guide any substantially different proposal. |
| Mixed or unresolved results, failed sanity check, or incomplete run | The evidence cannot establish a useful transfer effect. | Keep C-0122 hypothesized. Redesign for an identified implementation or sizing failure. |

## Budget

Maximum 24 A100 GPU-hours and six execution hours on up to four A100s, excluding queue time. The cap is a spending limit, not a runtime estimate. Time loading, prefill and decode in the one-item smoke run and extrapolate the full 2,048 arm-query evaluations before submitting. Return for redesign if the full comparison exceeds the cap. Complete each scored prompt and do not change sample size based on intermediate accuracy.

## Pseudocode

```text
read architecture fields, count target-length bytes, freeze eight hashes
generate disjoint calibration and verdict queries from the registered seeds
run the instrumented smoke test and check the full-job cost projection
score each allocation on all ordinary and skipped calibration queries
lock both rankings and both winners, then open the dense verdict split
score every allocation on every dense verdict query
audit token alignment and parse, then compute paired gain and rank transfer
```
~~~

~~~brief
**What changed.** The proposed test now asks whether skipped positions improve the choice of compression allocation from a fixed pool.

**Question.** C-0117 (whether compression rankings transfer across lengths) asks whether we can measure at a short physical length and still choose well for longer deployment prompts.

**Result.** Compare eight Qwen3-8B allocations under one 5.762-gibibyte cap. Both selection procedures use the same short tokens. One moves the tail to its long-context positions. Judge both choices on 128 fresh synthetic prompts that actually contain the intervening text.

**Why we think so.** Verified papers show that skipped positions can help models and attention indexers learn across longer distances. The claim that they improve compression rankings is reasoning only. We do not know yet whether the position change preserves the answer behavior that matters for selection.

**What would prove it wrong.** The two procedures choose the same allocation, or the skipped procedure’s choice reliably answers fewer dense prompts correctly.

**Disagreements.** The draft prioritized explaining a reversal between two allocations. The review favored testing whether the intervention helps rank a pool. The revised experiment measures both ranking agreement and the result of the actual choice.

**Next.** Check one instrumented query from each split to verify that rotary positions and physical cache offsets are handled separately. The full run is capped at 24 graphics processing unit hours.
~~~

~~~research-md
# Does compression ranking transfer to longer contexts?

## Problem

C-0117 (whether compression rankings transfer across lengths) asks whether inexpensive short prompts can guide allocation for long-context deployment. Historical benchmark margins vary with length, but candidate eligibility and search picks can vary with them. The immediate test freezes eight joint compression allocations and asks whether assigning long-distance positions to physically short prompts improves the choice.

## What is established

The verified paper *PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training* demonstrated that position gaps can expose short sequences to longer distances during training. *Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long* applied the intervention to attention indexers and studied indexer key quantization. Neither paper tested how the intervention ranks the fixed joint compression pool proposed here. No audited experiment has established the ranking result.

## Current hypotheses

C-0122 (skipped-position ranking transfer) is hypothesized. Rotary position embeddings change how a query interacts with key reconstruction error when displacement changes. If that effect carries useful information about full-answer correctness, a physically short prompt with skipped positions should choose a better allocation than the same short prompt with ordinary positions.

Other explanations remain open. Actual insertion supplies competing records and changes intermediate model states. It could drive ranking changes that skipped positions cannot reproduce. The differences among the eight allocations may also be too small to resolve with a modest independent sample. Agreement between two halves of the dense item set helps distinguish those outcomes.

## Tried and dropped

The project graveyard records failed adoption gates for matching prose-loss evaluation to deployment length, counting changes in the highest-scoring attention key, and transferring a fitted selector. Earlier historical length-law checks also missed their gate. The present experiment changes position indices on identical tokens and judges complete generated answers on fresh dense prompts.

## Open questions and next step

We do not know yet whether the quantized model uses the requested rotary indices while preserving dense physical cache offsets. The cheapest check is one instrumented query from each split. Then compare two choices made from 64 independent synthetic calibration queries on 128 fresh dense verdict queries at up to 24,576 tokens. The graphics processing unit budget is capped at 24 hours. A win would establish a screening result for one pool, one model, and one synthetic task. The charter-level benchmark comparison remains open.
~~~

The same experiment measures ranking agreement and the downstream selection decision. Separate tickets would repeat the dense verdict runs. [INFER]

```vote
next: A
focus: [C-0122]
reason: "Analyze whether skipped-position calibration selects a Qwen3-8B allocation that answers more fresh dense-context queries correctly than ordinary short calibration."
est_cost_gpu_h: 24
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