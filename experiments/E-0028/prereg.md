# Preregistration — E-T15a: Packing-swap reversal screen for one allocation pair

**In plain words:** We take lookup prompts whose text never changes. We then change only which keys share a quantization block, putting an extreme-range span either with the answer's block or away from it. We compare a 2-bit-key and a 4-bit-key allocation at the same memory and count complete answers. If the better allocation flips, key-scale sharing can reorder allocations and is worth a search-metric idea. If it does not flip, this route is closed for the tested pair.

- Type: poc
- Target claims: C-0113 (problem C-0108)
- Code change: new (probe under `tests/rloop/`; it reuses the repository's quantized loader, KIVI cache and byte calculator)
- Depends on: none
- Size: up to 100 fresh synthetic json_kv prompts at 16,384 tokens, each scored for both allocations in both layouts, so 100 paired items. S needs two gaps of about 10 points each. The paired spread of an exact-match difference is unknown, so the first 10 items record it. Hold if the simultaneous interval stays wide after 100; extend to 200 items only if the first-10 spread predicts a decisive bound (pre-stated).
- Inputs (not verified by listing; the engine must check): the Qwen3-8B checkpoint and AWQ table under `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/`; `search/model/KIVICache.py`; `search/quant/kivi_utils/new_pack.py`; the json_kv generator in `search/utils/helmet.py` (new seed, disjoint from verdict manifests by value hash); `search/tests/rloop/t14_redund.py` as the runner pattern.
- Start from: `search/tests/rloop/t14_redund.py` (it scores complete lookup answers with the cache populated and the last prompt token held back); add the key-slot swap before the quantizer and restore afterwards.
- One-item command: none (new code); the executor smoke-tests one item and writes the exact wrapped line into the exec report
- Expected fields: per item × allocation × layout: `em`, `gen_tokens`, `gold_span_lp`, `first_wrong_token_logit_gap`, `exposure_ratio`; per allocation: `memory_gib`, config hash
- Question: With the prompt fixed, does moving an extreme-key-range span into the answer's quantization block reverse the exact-match order of two byte-matched allocations by at least 10 points on each side?

```predictions
- claim: C-0113
  role: win
  metric: reversal_S_lower95
  group: key_lean
  vs: key_rich
  direction: above
  threshold: 10
  why: "The simultaneous paired lower bound on the smaller of the two oriented gaps exceeds 10 points, so the ordering of the two allocations reverses materially with layout."
- claim: C-0113
  role: win
  metric: exposure_ratio
  group: key_lean
  direction: above
  threshold: 2
  why: "The swap must actually raise the packed key range at the answer tokens by 2x or more, otherwise the test is void."
- claim: C-0113
  role: kill
  metric: reversal_S_upper95_if_exposed
  group: key_lean
  vs: key_rich
  direction: below
  threshold: 10
  why: "With verified exposure, an upper bound below 10 points means no material reversal for this pair."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0113 packing reverses order | exposure ≥ 2; lower bound on S > 10 | upper bound on S < 10 with exposure ≥ 2 |
| Boring: no material exposure (decided by this run, no claim) | exposure < 1.5; gaps unchanged | exposure ≥ 2 |
| Boring: weight and value error dominate (decided by this run, no claim) | exposure ≥ 2; same allocation wins in both layouts | sign flips |

## Design
- **Manipulated variable:** key-to-block assignment only. For each item, the 8 non-sink prompt tokens outside the answer record with the largest FP16 per-channel key range are selected per layer. This uses no verdict labels. "Together": their key slots are swapped with 8 non-answer filler slots inside the answer value's block. "Apart": swapped with filler slots in a block at least two blocks away. Scales are fitted on the swapped layout and the reconstructed keys are written back to their original token indices before attention.
- **Controlled variables:** the tokenized prompt, positions, values, answer, ThinK pruning off, greedy decoding, the same L40S for every arm, and value precision.
- **Arms** (both ≤ 5.762 GiB and within 0.02 GiB of each other by the repository byte calculator): key_rich (K 4-bit) and key_lean (K 2-bit, with deterministically spaced per-linear weight upgrades to match bytes). Neither uses knapsack configs or allocations. Config hashes and actual bytes are logged.
- **Strongest simple baseline:** the native layout of the same two arms (no swap), which gives their ordinary gap.
- **Known-answer and sanity tests:**
  1. Plant a 20× key spike at position p. The rounding error must rise only for tokens in p's block, which also fixes the true block size and offsets.
  2. A within-block permutation must be an exact no-op after restoration.
  3. Native layout must match the repository's own cache on one real item.
  4. Both arms must meet the byte match.
  5. FP16 exact match must be ≥ 0.9.
  Any failure sends the design to redesign (stage D).

## Metrics
- **Primary:** S = min(D_apart, −D_together) in exact-match percentage points, with simultaneous paired 95% bounds from item resampling on all four outcomes together; `exposure_ratio`, the packed-key range ratio at the answer tokens, together over apart.
- **Secondary:** gold-span log-probability damage per arm and layout, the first-wrong-token logit gap, all generated tokens, per-item failure type.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| exposure ≥ 2 and lower bound on S > 10 | Packing reverses this pair's order materially | C-0113 → supported (on review) | P: three-pair replication, then a tail-of-block-range key cost |
| exposure ≥ 2 and upper bound on S < 10, different allocation wins per layout but small | Real but immaterial | C-0113 → refuted for this pair | A, then close T15 |
| exposure ≥ 2 and the same allocation wins in both layouts | Weight and value error dominate | C-0113 → refuted | A, then close T15 |
| exposure < 1.5 | No material outliers beyond sinks | C-0113 → refuted | A, then close T15 |
| exposure between 1.5 and 2, or the interval is wide | Weak or unresolved | none (HOLD) | A: extend to 200 items or stop |
| any sanity test fails | Pipeline invalid | none | D |

## Budget
- Max GPU-hours: 10 (L40S). About 100 items × 2 layouts × 2 arms of 16K teacher-forced and greedy passes of ≤ 64 tokens, plus model builds.
- Max wall-clock: 24 h including queue.

## Pseudocode
```
check_blocks(quantizer); check_parity(); check_noop(); check_bytes(key_rich, key_lean)
for item in synthetic_jsonkv(seed=NEW, n=100):
    for layout in [apart, together]:
        K = fp16_keys(prompt); slots = pick_outlier_and_filler(K, layout)   # prompt fixed
        for arm in [key_rich, key_lean]:
            Kq = restore(quantize(swap(K, slots)), slots)
            save(item, layout, arm, em, lp, gap, exposure)
report D_apart, D_together, S with simultaneous paired 95% bounds
```
