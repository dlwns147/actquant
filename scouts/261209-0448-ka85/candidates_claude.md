# Candidates (anonymous)

## K2
```yaml
- title: Does precision buy a better retrieval query or a better stored record?
  root_question: At fixed total memory, can protecting the Gated DeltaNet weights that construct a lookup query recover more
    exact answers than spending the same bytes on the attention KV cache?
  contribution: If the hypothesis wins, hybrid allocators should price the computation that identifies the requested record
    alongside the memory that stores it. A controlled query intervention would show why that allocation wins.
  source_type: bridge (our observation x a paper's account)
  source: 'E-0047, feasibility only: across 200 hybrid lookups, 2-bit KV produced wrong-record answers on 5.0% of Qwen3.5-4B
    queries and 4-bit state writeback on 3.0%. The observed errors were complete alternative records. Removing this observation
    removes the empirical reason to distinguish a misaddressed lookup from damage to the stored record and to score decoded
    record identity. arXiv:2611.01909, Encode–Address intervention: transplanting the final-position representation between
    prompts redirected retrieval in 97–99% of cases. Removing it removes the identified query pathway and the basis for intervening
    at the softmax reader. arXiv:2611.38968, §§4.1 and 6.6: on 4B at 16K, 4-bit state and 4-bit KV each retained 50/50 retrieval
    accuracy, while 2-bit KV scored 46/50. Weights stayed in bf16. Removing it removes the measured storage-first rival and
    its published hybrid baseline.'
  first_pass: 'The stage-one claim about GDN weights writing an incorrect context cache does not survive as the leading explanation.
    Its transplant held the question-side computation fixed, which would hide a precision-induced error in constructing the
    query. E-0056 reinforces that ambiguity: on a Transformer, restoring W_q and W_k together recovered 0.485 of copy divergences,
    restoring cached keys recovered 0.471, and W_k alone recovered 0.401. Those conditional rescue fractions do not establish
    a hybrid allocation advantage. The revised test retains the original cache-producer intervention as a control.'
  thesis: T-4 hybrid W/KV/state allocation, with a causal criterion for deciding which weights enter the T-2 byte-capped search.
  hypothesis: Coarse GDN address weights can cause a reader to request a valid competing record even when the target remains
    retrievable from the stored KV. The prediction is a positive paired exact-answer advantage for the address-weight allocation.
    On the same coarse prompt cache, supplying its same-prompt reader queries should recover more correct records than supplying
    only its prefilled KV to the coarse-weight reader.
  rival: The storage-limited account predicts that preserving finer KV wins or ties on the same intact queries, and that changing
    the reader query while holding coarse KV fixed gives little rescue. A separate possibility is that higher-precision GDN
    weights improve the KV written during prefill. That account can also predict a weight-allocation win, but predicts that
    the rescue follows the prefilled KV donor. Neither published paper measured this equal-byte contrast.
  estimand: Paired difference in the probability of decoding the correct record value, intact address-weight allocation minus
    intact KV-storage allocation, over all fresh eligible 16K queries.
  poc: 'On Qwen3.5-2B, use disjoint synthetic dictionaries to identify the published address-to-reader pathway by cross-key
    query redirection. Freeze that identification rule, quantizers, byte cap, scorer and allocations before the 4B verdict.
    Start from the published joint KV/state recipe with a common weight quantizer. Compare two intact spends at the same batch
    size and realized packed bytes: retain finer KV, or exchange KV bytes for higher precision in the identified GDN projections.
    Hold state format fixed and count scales, padding and feedback buffers. Verify the byte match from tensor shapes before
    scoring. Use 1,024 independent fresh 16K dictionaries on 4B, one query per dictionary, all eligible regardless of either
    arm''s answer. Greedily decode and extract the unique record value with a frozen parser; count absent or ambiguous values
    as incorrect. For the diagnostic, use the same prompts and a common coarse-weight, coarse-KV recipient. Cross two interventions:
    prefilled KV from higher-precision GDN weights encoded at the recipient''s KV precision, and same-prompt reader queries
    from a higher-precision question-side GDN pass over the recipient''s original cache. Keep terminal recurrent and convolution
    states identical at the start of the question. Include the unmodified recipient and both interventions together. Retain
    answer tokens and logits. At 10% paired discordance, 1,024 independent queries give an approximate 95% half-width of 1.9
    percentage points for the intact contrast; at 20%, 2.7 points. Planning estimate: 24–48 A100-80GB GPU-hours with shared
    prefills and short answers. Throughput and discordance are unverified.'
  win_kill: Advance address-aware allocation only if the paired 95% lower bound for the intact advantage exceeds zero and
    the paired query-only rescue exceeds the KV-donor-only rescue with a positive lower bound. Zero is the decision boundary
    because the intact arms spend equal bytes. An intact weight win with rescue following the KV donor supports the original
    prefill mechanism instead. An upper bound at or below zero for the intact contrast rejects preferential address-weight
    spending at this cap. An interval spanning zero, or rescue only when both interventions are applied, leaves the allocation
    mechanism unresolved.
```

