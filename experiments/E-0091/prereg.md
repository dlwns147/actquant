# E-0091 — at long input (>= 16K), does the quantization damage grow with output length? (measurement, user-requested)
kind: measurement (no win / kill predictions). User 2026-12-10: "LongProc 처럼 출력 조금 늘렸을 떄랑 RULER babilong 처럼
출력이 짧을 떄의 영향을 조금 분석해봐" (long context = >= 16K input). Where: co-located on GPUs 0, 3, 7 (E-0090's
hybrid jobs use ~15 GB each) with a per-process memory cap, then freed lanes; <= 24 GPU-h.

## Why
Long-generation results so far have short input (MATH, GSM8K: hybrid KV2 -32.5 at 32K output; dense W4+KV2 = fp16).
Long-input results have short output (E-0068 retrieval 98-100% in every arm; E-0085 RULER vt at 32K with ~1K output:
fp16 99.6, W4+KV2 97.6, knapsack 94.4, grid 85.2). Whether the damage of a given W / KV config depends on how much it
must generate over a long input is unmeasured; it decides whether a long-input allocation can be judged on
short-output tasks.

## Design
Models: dense Qwen3-8B, hybrid Qwen3.5-4B; non-thinking (so output length is set by the task, not by reasoning),
greedy. Input lengths 16K and 32K tokens.
Output tiers at the same input length:
- short (<= 64 tokens): RULER variable tracking and multi-key NIAH (E-0083 / E-0085 generators), BABILong qa1-qa3.
- medium (~0.5K) and long (~2K): LongProc tasks with those output tiers that reach the input length (html_to_tsv,
  path_traversal, and a third if available at 16K / 32K; the executor lists which exist; none is synthesized here).
Items: 40 per task x length (new seeds 91091; not E-0083 / E-0085 items).
Arms: FP reference (dense BF16 + KV16; hybrid BF16 + KV16 + FP32 state); W4 + KV4; W4 + KV2 (dense: project AWQ table,
KIVI as E-0085; hybrid: W4 AWQ-only, PACE48, KIVI as E-0084). Dense also E-0085's knapsack and grid picks (5.155 GiB).
Scoring: each task's official scorer applied to every returned prediction, truncated ones included; finishing within
the cell's token budget (identical across arms in a cell) is a separate endpoint; stop reason, generated length,
missing and extra entries are kept.

## Report
Per model x task x length x arm: score, output tokens mean / median, cap rate, failure types, 2 examples per arm with
the largest loss. Main read: gap(arm) = FP - arm per output tier, paired 95% bootstrap interval, and the change of the
gap from short to medium to long tier (difference of gaps with interval; same model and input length). For LongProc,
score by output position (first / second half of the required rows) to see whether errors accumulate along the output.

## Use
Descriptive (the user's analysis). If the gap grows with output tier for an arm (difference of gaps with interval
excluding 0), long-input allocations must be judged with long-output tasks; if flat, short-output tasks suffice at long
input. It sizes the long-context stage after Q-019 stage 2. Development items only.

## Revision after review 1
- Length contrast (issue 1): the length claim comes only from a WITHIN-TASK design: the same long document, extraction
  rule, scorer and arms, with the prompt requesting k entries, k in {8, 64, all} (LongProc html_to_tsv rows; and
  path_traversal steps if its documents allow a prefix request; RULER vt with 1 vs 8 chains on the same haystack).
  The 8-row request is a block drawn uniformly from a random partition of the document's gold rows into blocks of 8
  (a partial last block merged so every row has equal inclusion probability), seed per document; pairing and resampling
  by document. The native
  benchmark tiers (RULER / BABILong short, LongProc 0.5K / 2K) are reported descriptively, conclusions restricted to the
  named workloads.
- Decision (issue 2): the decision is about ABSOLUTE quality loss (FP - arm), not choosing an allocation (the arms are
  not budget-matched). Smallest consequential growth = 5 points. Per task x model x input bin x arm: D_k = (FP - arm at k)
  - (FP - arm at 8) for k = 64 and k = all, paired bootstrap 95% intervals by document. "8 suffices within 5 points"
  only if BOTH intervals lie strictly inside (-5, +5); "consequential growth" if a lower bound >= +5; "consequential
  decline" if an upper bound <= -5; otherwise the estimate with "unresolved". RULER: the 1-vs-8-chain contrast is
  registered separately with the same rule. Missing / unestimable cells
  reported separately. For dense, the knapsack-vs-grid-vs-uniform ordering at k=8 and k=all is reported descriptively.
- Inventory (issue 3): before launch the executor tokenizes prompts and gold outputs for both models, locks input
  bins ([16K, 17.6K] and [32K, 35.2K] formatted tokens, no prompt below 16K), eligible item ids per task x bin x k, and verifies prompt + budget fits under the
  memory cap; measures prefill / decode time on the longest cell and projects GPU-h. Priority if over 24 GPU-h:
  (1) within-task html_to_tsv at 16K, both models, all arms; (2) the same at 32K; (3) RULER vt 1 vs 8 chains;
  (4) descriptive native tiers. Cells left out are marked unestimable before any accuracy is seen. Required tokens and
  realized generation length are reported separately.
- Scoring (issue 4): official scorer on every prediction incl. truncated; finish rate separate (see Design).
Review 1: issues 1-4 accepted as above.
- Review 2: issue 1 accepted (uniform block from a random partition, resample by document); 2 accepted (two-sided
  margin on D); 3 accepted (both D_64 and D_all must meet it); 4 accepted (16K floor; the executor's inventory of
  complete paired documents per tokenizer, gold rows / tokens per k and projected GPU-h goes to review 3 before lock).

## Revision after the inventory (exec_1, results/prep/longproc_bins.json)
- Facts: of LongProc, only html_to_tsv reaches >= 16K input; path_traversal (max 12.8K) and the other tasks do not.
  Native html 0.5k has 15 dense / 20 hybrid items in [16K, 32K) and ~1 at 32K; html 2k has 80 / 69 in [16K, 32K) and
  20 / 33 in [32K, 37.9K); html 8k 52 / 12. Co-location on E-0090's GPUs slowed it by 39-81%: whole GPUs only.
- Within-task contrast (the length claim): html_to_tsv documents from the 2k and 8k tiers with >= 64 gold rows and
  input >= 16K; the same document asked for k = 8, 64 and all rows (8-row block as in revision 2). Input bins
  [16K, 24K) and [24K, 37.9K) (the latter bounded by Qwen3-8B's 40,960 positions minus the output budget); 40 documents
  per bin per model where available, fewer reported as such. Output budget per k identical across arms: 1.5 x the
  longest gold output for that k, capped at 8K tokens. path_traversal is dropped from the within-task design.
- Native tiers (descriptive only): RULER vt / mk3 and BABILong qa1-3 at 16K and 32K; html 0.5k (16K bin only, n as
  available) and html 2k at both bins; tier confounded with item set, said so.
- Short-tier score: the official scorer on the raw output (string_match_all for RULER), as revision 1 already states;
  hitting the token cap is the separate finish endpoint.
- GPUs: whole empty GPUs (5 and 6 after E-0089 ends, then any freed). Budget unchanged (24 GPU-h); priority order of
  revision 1 applies to the within-task cells.
- Review 3 issue 1: accepted — the output allowance per k (1.5 x longest gold output for k, cap 8K) is computed first;
  a document is eligible only if EVERY formatted prompt (k = 8, 64, all) plus its full allowance fits the model window
  (Qwen3-8B 40,960; Qwen3.5-4B its own); the same eligible ids across k and arms within a model. Issue 2: accepted —
  probe p1 (complete paired counts per tokenizer x bin, rows > 64, gold tokens and allowances per k, projected whole-GPU
  hours) goes to review 4 before lock; where 64 and all coincide, only the 8-vs-64 decision is registered.
## Revision after probe p1 (results/probes/p1.md)
- Eligible complete documents (all three k fit with allowances, >= 64 rows, >= 16K): Qwen3-8B 30 in [16K, 24K) and 26 in
  [24K, 40,960); Qwen3.5-4B 24 and 22 (matched to 40,960). All of them, not 40; they come from 10-12 websites per bin,
  so intervals resample by WEBSITE (cluster bootstrap), not by document. k=64 differs from k=all in every document.
- Cost: p1 projects 53-72 GPU-h at batch 1 (decode 11-18 tok/s). Runs are batched (dense batch >= 8 as E-0089's engine;
  hybrid as large as fits); budget 30 GPU-h. Order (fixed now, before any accuracy): (1) [16K, 24K) both models, all
  arms; (2) [24K, 40,960) both models, all arms; (3) native descriptive tiers. A cell not reached is "not run".
- The 2 hybrid documents whose k=all gold exceeds 8,192 tokens are outside the matched bin and are not used.
- The k=8 / k=64 request sentence is code/p1.py `req` (locked with this text).

## Revision 5 (user 2026-12-10 10:10: "긴 입력 하나 긴 출력 하나 태스크씩 돌리면 될거 같은데 ... 16K/2K 랑 8K/8K 정도?") —
## this section REPLACES Design, Report, Use and the earlier revisions' within-task contrast
- Two cells, descriptive only (no causal claim about output length: task, scorer and items differ between cells):
  A. long input / medium output: LongProc html_to_tsv, 2k tier, formatted prompt in [16K, 24K) for each model's
     tokenizer, all eligible items (Qwen3-8B 52, Qwen3.5-4B per p1-style count), official row-F1 scorer.
  B. medium input / long output: LongProc countdown, 8k tier (prompt ~6.5K, required output ~8K), all items of that
     tier, official scorer.
- Arms as in Design (dense: fp16, W4+KV4, W4+KV2, knapsack 5.155, grid 5.155; hybrid: fp, W4+KV4, W4+KV2), non-thinking,
  greedy, output budget per cell identical across arms (1.5 x longest gold output in the cell, capped at the tier's
  native limit). Official scorer on every returned prediction incl. truncated; finishing within budget a separate
  endpoint; stop reason, length, missing / extra entries kept. Batched decoding.
- Cost: the first 8 items of each cell x arm run first and are timed; the full cells follow if the projection is
  <= 15 GPU-h total, else n per cell is cut (same n for all arms of a cell) from that timing, before any accuracy of
  the rest is seen.
- Report per model x cell x arm: score, finish rate, output tokens, failure types, examples; paired FP - arm with 95%
  bootstrap intervals (cell A resampled by website, cell B by item); arm ordering per cell next to E-0089's MATH
  ordering (dense) and E-0090's (hybrid). Development items.
- Use: shows which configs lose under long input vs under long output; sizes the long-context stage. The registered
  within-task design (revisions 1-4) is set aside, not run.
- Review 5 issue 2: accepted — timing items are the first 8 of a seeded random order (seed 91092) per cell; their
  timings fix n for the rest; gaps and orderings are estimated on the remaining items only; timing items are reported
  separately as pilot. If only the timing items fit, no ordering is reported. Issue 1: accepted — cell B conclusions
  are about Countdown solution accuracy; paired generated lengths, stop reasons and the split (valid short solution /
  completed long trace / capped failure) are reported per arm; decode cap for cell B fixed at 9,216 tokens (1.5 x ~6K
  typical gold trace, below the tier's limit), the same for all arms.
- Reviewed: review_5 (fixes applied as specified; locked), sha256 246ba20983b36cbe0eb96ad08ce71428edcc522b969c4ae2b35b8346bc6a0329

## Revision 6 (engines only; user D-055 / D-058 / D-059, Q-026, 2026-12-10 21:55 KST)
- r5 lanes stopped before any non-timing item ran (Q-026). Cells, items, seed 91092 order, budgets, scorers, timing
  rule and report are unchanged. Changed: the engine and the codec, for every arm.
- Dense: engine93 / engine93x packed (E-0093; KIVI 2 / 3 / 4 + Hadamard K and V, batch-invariant, variable length),
  W4 = our AWQ (actquant asymmetric clipping; the project table). Uniform arms (fp16, W4+KV4, W4+KV2) start at once on
  engine93 (step-5 acceptance passed); knapsack / grid 5.155 picks start when engine93x step 6 passes (mixed / 3-bit
  layers); if 3-bit fails there, the picks are re-run by the frozen E-0085 searches restricted to K / V in {2, 4, 8}
  and that is reported.
- Hybrid: engine93hp (E-0093 step 8: packed, batch-invariant, KIVI + Hadamard, PACE48 as before) with W4 = our AWQ
  (D-059); arms start when step 8 passes. Until then no hybrid arm runs.
- The r5 timing items ran on engine85 / hybrid90: they are discarded; the 8 timing items rerun on the new engines and
  fix n as registered (<= 15 GPU-h total).
- Batch: as large as the 96 GB card allows on the packed engine (results are batch-invariant, so batch is a speed
  choice only).
- Review 6 issue 1 (accepted; resolved by data): E-0093 step 6 PASSED (results/s6: mixed per-layer K / V incl. 3-bit,
  bitwise B 1 / 8 / 24 / 128, 3-bit roundtrip exact), so the knapsack / grid picks run as frozen on engine93x; no
  fallback search. Before timing, the runner logs each pick's selected per-layer K / V widths and the widths actually
  dispatched in prefill and decode; a mismatch marks the pick unavailable (uniform arms kept).
- Review 6 issue 2 (accepted): orderings are reported per LongProc cell. Comparison with MATH orderings only for arm
  pairs whose weight recipe, KV codec, state format and layer allocation match across runs: dense E-0089 used engine85
  with the same codec (KIVI + Hadamard K / V) and the same weight table, so dense pairs match if the picks are identical
  (checked by config hash); hybrid E-0090 rows (no rotation, AWQ-only baseline weights) are context only.
- Reviewed: review_6 (fixes applied as specified; locked), sha256 f194533fbcdf4d779563130dab427bb5f44678ec034e7f652a6835478dc19297
