**What changed.** An audited experiment refuted the idea that a pruning mask built from other documents' query statistics prices ThinK channel pruning better than the document's own prompt. One hypothesis remains live in the pruning–quantization thread.

**Question.** Does a ThinK key-channel mask built from query statistics pooled on other documents give lower attention-output error on later tokens than a mask built from the same document's full prompt? And does it change which key bit width and prune depth win under a fixed byte budget?

**Result.** No. E-0037 (transferred-versus-full-prompt mask probe; Qwen3-8B, 8 held-out long gov_report documents) measured full-prompt error divided by transferred error at 0.998, with a 95 % interval of 0.983–1.015. This is the median over 36 layers, at 2-bit keys and 64 pruned channels. The win needed 1.08, and the kill line was 1.03. No layer changed its chosen option. Side findings:
- The two masks prune quite different channels but give almost the same error.
- Under a cap equal to the 3-bit unpruned cache, no layer ever chose 2-bit keys.
- ThinK's own last-32-query mask looked about 4 % worse at shallow depths, but it was scored at lower numeric precision, so this is unconfirmed.

**Why we think so.** Tested by an audited experiment (one deterministic run, 8 documents × 64 queries; all sanity checks passed; both models recomputed the numbers).

**What would prove it wrong.** A ratio of at least 1.08 at much longer decode distances, longer contexts or across tasks. None of these was tested.

**Disagreements.** None. Both models read the result as a refutation and keep ThinK's own mask comparison as secondary.

**Next.** Analyze E-0036 (does pruning delete 2-bit key quantization noise), already running at no extra cost. Close this thread if it also misses.

_Written by claude, checked by codex._
