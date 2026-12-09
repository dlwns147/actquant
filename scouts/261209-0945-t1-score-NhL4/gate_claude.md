# Value gate: batch 261209-0945-t1-score-NhL4, candidate K1

**Recommendation: REJECT K1.** The question is incremental. The mechanism is already known, the test is a narrower case of a line of work this project has already tried and refuted, and the selector it would lead to is a subset of the obvious rival score.

One thing about the inputs first: `HISTORY.md` and the knowledge files (graveyard, outcomes, literature) are not in this folder. Only `knowledge/claims_index.md` is. So I judged the internal record from its one-line summaries and from `experiments/index.md`.

## K1: does the text a model has just copied pull it onto another record?

**Nearest published result.** The candidate's hypothesis, "the emitted substring can act as a new lookup key", is how induction-style copying already works:
- **Olsson et al. 2022 (induction heads):** the model finds the previous occurrence of the current token and copies the token that followed it.
- **Jelassi et al. 2024, "Repeat After Me" (arXiv:2402.01032):** Transformers copy by looking up n-grams. They fail where the source contains the same n-gram more than once, because the lookup key is ambiguous.

These predict the outcome in FP16 before any compression. When the last emitted tokens are shared with a decoy, the decoy becomes a candidate source, and a record that only has a similar key does not. The candidate's main mechanism is therefore already established. The only open part is the compression-minus-FP16 difference, and that is a stratum of a known effect.

**Problems with the cited papers.**
- **arXiv:2607.16072:** its abstract is about length generalization of copying with 2D-RoPE. I could not confirm the "repeated-substring copy" passage the candidate relies on for the decoy-takeover prediction.
- **arXiv:2608.09412:** the abstract confirms 28/96 failures repaired versus 6/96 under a sham. But that intervention boosts attention to the target. It says nothing about which competing record supplies the wrong text.

**Nearest internal work.** This line has already been pursued and refuted at the same failure event, the json_kv copy divergence:
- **C-0144 / G-0167 (E-0044 kill):** restoring a targeted key subspace at the first divergence recovers at most 26% (upper 95% bound) of events.
- **C-0148 / G-0168 (E-0056 hold):** a selected-head W_q/W_k restore ties the same heads' FP16 key cache.
- **E-0029:** found the donor suffixes in the first place (143 of 1,586 json_kv failures). Its other result, G-0157, closed the "early-correct, then cut off" reading.

The candidate adds something the parents did not test: a causal mask on the competing record after the model has identified the target. So this is not a MERGE. But it is another way of locating json_kv suffix errors, with no new account of how error reaches the scored decision beyond n-gram re-lookup.

**Strongest case against.**
1. **The step to a selector does not follow (`split` / `measurement-only`).** Even if the result is +2 points with a positive lower bound, the planned score is "the rate of attributable donor suffixes during ordinary decoding". Those suffixes are a subset of the exact-match failures on the same task-format inputs, and the comparator is ordinary synthetic exact-match at equal calibration GPU time. Counting a subset of the comparator's errors can beat the full count only if the other json_kv failures are noise with respect to the verdict. Nothing in the hypothesis predicts that. So the mechanism test can pass while saying nothing about whether the selector wins. The candidate's own win/kill text admits that a synthetic donor effect does not establish selection value.
2. **The share is too small to move an allocation.** Donor suffixes are about 9% of json_kv failures (143/1,586), and json_kv is one task of the HELMET + LongBench verdict (CHARTER §4). Suppose the mechanism fully explains these failures and separates the allocations. It still touches roughly one task's sub-failure rate, not the §7 macro at 5.155 / 5.762 GiB, where the knapsack's lead is about 1 point.
3. **The construction partly decides the result.** The tables are built so that the substring decoy is the only decoy that shares the target's interior at the fork. Masking the similar-key decoy at that token removes something that is not a plausible copy source. So the contrast mostly measures how often compressed models go wrong at the fork. The FP16 subtraction controls for this only to the extent that FP16 also reaches the fork and fails, which is the thin case. The rival's "similar-key" route can also be read off directly by identifying donors in the untouched continuations, which the design already does. The intervention adds causal confirmation of an attribution the untouched outputs already give, not a different prediction.
4. **Relevance to the charter's priority.** The main topic is now hybrid W/KV quantization (T-4). This is a json_kv-specific diagnostic under T-1 and would take the 64 GPU-h single-experiment cap.

**If it wins.** The best one-sentence contribution I can write: "Under W/KV quantization, exact-retrieval errors partly come from induction re-lookup on the emitted n-gram instead of the query." A main-venue reviewer would call that a known copying mechanism measured on one synthetic task: incremental.

**If it loses.** One task-specific selector idea is dropped, and none of T-1's competing accounts changes.

**Can the test decide?** Precision may be attainable: a half-width of about 2.1 points if the per-table SD is 0.35. That SD needs roughly 12% of tables to land differently under the two masks, which is optimistic given that tables where the model never reaches the fork contribute zero. But the more basic problem is that a decisive result on the estimand does not decide the selection question.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "split", parent: "", nearest: "Jelassi et al. 2024 arXiv:2402.01032 (n-gram-lookup copying fails on repeated n-grams); Olsson et al. 2022 induction heads; arXiv:2608.09412 (target-evidence boost 28/96 vs sham 6/96, target-side only); internal E-0029 census, C-0144/G-0167, C-0148/G-0168, E-0044, E-0056", reason: "The emitted-n-gram re-lookup mechanism is established copying behaviour (induction / n-gram hashing), so the question reduces to a compression-minus-FP16 stratum of the json_kv copy-divergence line already refuted twice on the target side. The planned selector (donor-suffix rate) is a subset of the task-format exact-match failures its comparator counts, so a mechanism win does not imply a selection win (measurement-only). Donor suffixes are about 9% of json_kv failures on one task of the verdict, too little to move the 5.155/5.762 macro. The constructed decoys make the substring-vs-similar-key contrast close to positive by design. Cited arXiv:2607.16072 does not visibly support the decoy-takeover prediction.", contribution: "Under W/KV quantization, some exact-retrieval suffix errors come from induction re-lookup on the just-emitted n-gram rather than from query-key confusion (a known mechanism measured on one synthetic task; incremental)."}
```
