No gap survives. My one first-pass entry fails the counterexample test, and our own observations remove most of its use for ranking. I ran no new searches because the kill needs none.

```gaps
gaps: []
died:
- first_pass: "Low-bit key noise acts like a longer full-precision context (length multiplier k)"
  why:
    - "Counterexample test failed. Suppose local misranking (arXiv:2607.16248) is true: rounding lifts a few of many filler keys above the evidence. Filler-only noise then reproduces the loss and the loss grows with length, because the maximum over more noisy keys is larger. Subtracting the Jensen term from filler scores lowers every competitor, so it rescues under any competition account. Three of the four WIN conditions therefore fire under the rival. My stage-1 claim that misranking predicts evidence-only loss was wrong."
    - "E-0065: the Jensen bias of KIVI KV2 keys is constant within a key group, accounts for 7-15% of KV2's attention perturbation, and zero-byte corrections recover about 0; C-0152 is parked. My variant (one noise draw on the evidence vs a self-averaging filler sum) is not identical, but it uses the same noise term and adds no new observation or deployable intervention. E-0065 is unaudited, and its line does not say which model the bias result used."
    - "No held-out decision changes. Within a cap at fixed 16K, filler length is the same for every configuration, so only key noise varies. E-0044 (audit pass): the full FP16 key cache recovers only .52-.56 of json_kv copy divergences, against .60-.67 for FP16 W_q/W_k. E-0056 (audit pass): weights tie the cache, the winner flips by allocation and layer, and most rescues do not move the mean selected-head margin across zero. A key-noise scalar misses the weight half, and routing weight error through one margin D conflicts with E-0056."
    - "The failures are the wrong kind for dilution. E-0022: 70.3% of json_kv failures share the gold value's first characters and then diverge, so the record was found before the copy broke."
  what_could_revive_it: "The matched-length prediction alone, accuracy(N, bits) = FP16 accuracy(k*N) with k fixed beforehand, is not implied by misranking. It would need a task whose losses are whole wrong records and grow with length at fp weights. E-0057 is a weak start: 5 extra wrong records with KV2 alone, pooled line for 8K / 32K, on the hybrid 2B. No dense measurement exists in observations.md."
considered_and_rejected:
- "Rounding-realization variance as large as the gap between allocations. For: E-0060 (audit pending), json_kv band_02 moves 8 pp between machines. Against: E-0051 (audit pass), 20-30% of json_kv outputs differ between packed and fake quantization, yet exact match stays within 1 pp; published seed spread is a few tenths of a point. It is also close to 'more seeds' and to defending an evaluation."
- "Clipped vs GPTQ weights reverse between short answers and long thinking (E-0076, E-0081). These are hybrid 4B results and E-0076 is audit pending. Checking the dense AWQ table on long generation is needed, but it is a re-measurement, not a question with a rival mechanism."
- "Progressive KV on the dense model (E-0078). Already with the gate as PI-6."
leads:
- "Dense long generation: the AWQ table uses clipping and has never been judged there (E-0081). Check before any dense long-output verdict."
- "ThinK axis: KVDiagnosis (arXiv:2608.09412) reports ThinK at 50% flips all 951 FullCache-correct RULER-16K sources, while E-0036/E-0037 score prune depth by attention-output error only. Confirm task accuracy at the chosen depths before spending search budget on that axis."
unverified:
- "All paper claims come from fetched-page summaries, several truncated. I did not check arXiv:2607.16248's misranking experiment at source."
- "E-0029, E-0022 and E-0036 carry no audit status in observations.md; I relied on E-0022's failure split as stated."
```

```searches
searches: []
refs: []
papers: []
```
