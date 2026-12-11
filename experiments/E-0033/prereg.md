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
