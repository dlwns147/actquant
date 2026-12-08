I reviewed both candidates against the records. Neither should get a claim id.

## K1 — Does Q/K weight precision preserve a document-specific pruning decision?

**Strongest case against.**
- **Nearest internal result:** E-0037 / C-0129. On Qwen3-8B with ThinK masks over rotated 2–4-bit keys at 16–64 pruned channels, a mask built from the same document and one transferred from other documents share only 75–90% of channels. Yet their continuation attention-output errors are within about 2% (median-over-layers ratio 0.986–1.017). The pooled ratio at 64 pruned channels and 2-bit keys was 0.998, with a CI of 0.983–1.015. No layer changed its chosen option.
- **Nearest published result:** LeanK (arXiv:2508.02215, §2.2 / Table 9). A static channel mask matches dynamic selection, and per-head channel counts carry much of the recovery. Together with C-0129, this already says document-specific channels have almost no value at attention-output level.
- **This settles the question from the records.** The interaction is (A_hi,same − A_lo,same) − (A_hi,foreign − A_lo,foreign). C-0129 measured a high-precision (fp32-scored) same-document mask against a foreign mask and found them equal: A_hi,same ≈ A_hi,foreign. So the interaction reduces to A_lo,foreign − A_lo,same. That is at most the value of the document-specific channels, which C-0129 puts at about 2% attention error.
  - A gap that small cannot produce an exact-answer effect larger than the 4.9 pp half-width at 256 pairs.
  - The one possible escape is that post-prefill fact queries behave unlike gov_report continuation queries. That is a stratum of E-0037, not a new mechanism.
- **The arm is not something a search can choose.** "Raise precision only in mask construction" is not in the search space. The ThinK scorer uses the same Q/K weights the reader stores. Higher precision for scoring alone would need a second weight copy, which the memory cap does not cover. A win therefore does not become an allocation decision; the follow-up trial in the candidate is two steps away.
- **Patterns:** `split` (precision crossed onto E-0037's same-versus-transferred question; parent thread C-0116 / C-0124 / C-0109) and `peripheral`.
- **Contribution if it wins:** "In one synthetic setting, the scorer precision of the mask matters slightly more for same-document masks." A main-venue reviewer would call that incremental. If it loses, it repeats C-0129.

## K2 — Position-argmax margin against a competing key as the search metric

**Strongest case against.**
- **The mechanism covers a small share of the failures, on a task that does not drive the target-budget wins.**
  - C-0118 / E-0029: splices from another record are only 9.0% of json_kv failures. In E-0022 only 5.8% of failures returned another record's whole value.
  - C-0055: 70.3% of failures are near-miss copies of the gold value. That means the correct record was selected and the copy was then corrupted. The position argmax was right in most failures, so a position margin measures the wrong event.
  - C-0056 / E-0010: json_kv's contribution to the knapsack-minus-s0le macro is −0.125 and −0.0625 points at 5.155 and 5.762. Those are the budgets the charter is decided on.
  - G-0140 / G-0141: TREC carries most of the gap.
- **The ICL extension has no competitor key.** The candidate uses random label names, so there is no shared prefix and the prefix-length prediction cannot apply. R17 shows the errors are class decisions, not position copies.
- **Internal parents already state this mechanism.** C-0043 (keys collide in retrieval) and C-0054 (position-dependent access captures queries) are both still untested hypotheses. G-0086 closed margin and erosion scores. The only new term is reading the margin at head level instead of at the output.
- **"Scored against the known answer on synthetic retrieval" is close to a continuous version of rival (a), E-0015's synthetic-lookup accuracy.** That is a `wording-only` risk.
- **Stage A cannot decide.** It has 12 pairs on an over-used panel. The 5.357 sign gate passes about half of all arbitrary metrics, and grid ordering is unresolved (C-0088).
- **Stage B is unlikely to find a winner as designed.** It is uniform-seeded with 300 evaluations. E-0022 and E-0030 show that uniform sampling never reaches configs at the knapsack's level: none of 40 random draws matched it (nearest misses −13.8 or worse).
- **Patterns:** `split` / `association-as-mechanism`: it builds a metric from a minority failure mode on one task.
- **Contribution if it wins:** "A head-level, answer-referenced retrieval margin ranks configs on synthetic lookup." Incremental beside KVTuner and the LM-head-margin result (arXiv:2609.26621). If it loses, it restates C-0055 and C-0056.

The PI decides and records any override.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "split", parent: "C-0124/C-0129 (E-0037, kill); thread C-0116", nearest: "LeanK arXiv:2508.02215 §2.2/Table 9; C-0129, C-0124, C-0131, C-0109, E-0036", reason: "Settled by derivation from C-0129: high-precision same-document and foreign masks already give continuation attention error within ~2% (ratio 0.986-1.017, 0 layers switch). So the interaction is bounded by that ~2% gap and cannot clear a 4.9 pp half-width at 256 pairs. Post-prefill fact queries are only a stratum of E-0037. Raising precision only for the mask scorer is not an option the search can choose under the memory cap (the scorer uses the stored Q/K weights), so even a win changes no allocation.", contribution: "Precision used only to score ThinK channels matters slightly more for same-document masks in one synthetic setting (incremental; no allocation decision follows)."}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "association-as-mechanism", parent: "C-0043 / C-0054 (record-collision and position-capture hypotheses, untested); G-0086 margin erosion", nearest: "arXiv:2609.26621 (LM-head top-2 margin sets flips); KVTuner arXiv:2502.04420; C-0055, C-0056, C-0118, E-0015, E-0022", reason: "The targeted failure is a minority: splices from another record are 9.0% of json_kv failures (C-0118) and whole wrong-record values 5.8% (E-0022), while 70.3% are near-miss copies after the correct record was chosen (C-0055), so the position argmax was mostly right. json_kv contributes -0.125/-0.0625 macro points at 5.155/5.762 (C-0056/E-0010), where TREC carries the gap (G-0140/G-0141). The ICL extension has no competitor sharing a prefix, and R17 shows class-decision errors. An answer-referenced margin on synthetic retrieval is a continuous re-read of E-0015's proxy. The 12-pair Stage A gate on an over-used panel cannot decide, and the uniform-seeded Stage B is unlikely to find knapsack-level configs (E-0022/E-0030).", contribution: "A head-level retrieval margin against a competing key ranks compressed configs on synthetic lookup (incremental beside KVTuner and LM-head-margin results; it targets a failure mode that does not drive the target-budget verdict)."}
```
