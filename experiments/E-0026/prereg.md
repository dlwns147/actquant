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
