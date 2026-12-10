status: infeasible        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0091

## Headline for the PI (exec_1)
1. **The prereg's medium / long LongProc tiers cannot be filled as written at >= 16K input without synthesis.** Source: the
   official LongProc release (GitHub princeton-pli/LongProc @ 673ec4c; same files as HF PrincetonPLI/LongProc). Prompt
   tokens are counted with the chat template (`results/prep/longproc_lengths.json`, `longproc_bins.json`):

   | task | output tiers | Qwen3-8B prompt tokens | items in [16K, 32K) / [32K, 40K) |
   |---|---|---|---|
   | html_to_tsv | 0.5k, 2k, 8k | 1.8K - 91K (median 11K / 20K / 33K) | **0.5k: 15 / 1 (Qwen3.5-4B: 22 / 1); 2k: 80 / 20 (4B: 69 / 33)**; 8k: 52 / 12 |
   | path_traversal | 0.5k, 2k, 8k | 1.6K / 4.6K / 12.6-12.8K | 0 |
   | tom_tracking | 0.5k, 2k, 8k | 2.1K - 4.7K | 0 |
   | countdown | 0.5k, 2k, 8k | 6.5K (all tiers) | 0 |
   | travel_planning | 2k, 8k | 5.9K - 6.3K | 0 |
   | pseudo_to_code | 0.5k, 2k | 0.2K - 3.2K | 0 |

   path_traversal, which the prereg names, never reaches 16K. Its longest prompts are 12.8K, in the 8k tier. No third
   task reaches 16K. Only html_to_tsv does, and its 0.5k (medium) tier has fewer than 40 items there (15 dense, 20 hybrid
   in the built sets) and about 1 at 32K.
   **Smallest change that stays within "no synthesis":**
   - medium tier = html_to_tsv 0.5k, every item in [16K, 32K): n = 15 dense / 20 hybrid. This is one wide input bin, and
     it has no 32K cell.
   - long tier = html_to_tsv 2k: 40 items in [16K, 32K), plus every item in [32K, 37.9K): 10 dense / 24 hybrid. The
     37.9K bound is Qwen3-8B's 40,960 positions minus the 3,072 cap.
   - The prereg should state two limits. First, the LongProc bins are wide (median prompt about 22K, not 16K). Second,
     the medium and long tiers use different webpages, so the tier is confounded with the item set.

   These candidate sets are already built. Revise the prereg, lock it, and the run is one command (below).
2. **Co-location on GPUs 0 / 3 / 7 broke the brief's 30% rule within minutes, so the smoke is partial.** E-0090's time
   per 2000 decode steps went 217 -> >369 s on GPU 0, 204 -> 370 s on GPU 3 (+81%) and 241 -> 334 s on GPU 7 (+39%). I
   stopped all three smoke jobs by exact PID. Both workloads are compute-bound at about 94% utilisation, so the full
   run needs whole empty GPUs. `code/launch.sh` refuses any GPU with >= 1 GB in use.
3. **The registered cap rule decides short-tier scores.** In the smoke, vt at 32K (dense knap5.155 and hybrid fp) gave
   all 5 correct names and then kept explaining until the 60-token cap. The registered score is 0; the official
   string-match is 1. finalize records both (`score`, `score_raw`). The PI should say which one the gap uses.

## Probe p1 (exec_p1, tokenizer only)
See results/probes/p1.md (code/p1.py, code/p1_report.py). Eligible docs: Qwen3-8B 30 / 26, Qwen3.5-4B 24 / 84 per bin [16K,24K) / [24K,window); projected 53-72 GPU-h decode-only for all arms vs the 24 GPU-h cap.

## Milestones
- [x] code written. Files: code/lp_lengths.py, lp_bins.py, tasks91.py, prep91.py, run91.py (dense), hybrid91.py,
      finalize91.py, sanity91.py, known_answer.py, env_dense.sh, env_hybrid.sh, job.sh, smoke.sh, launch.sh, finalize.sh
- [x] sanity test: the official scorers on known answers pass 48 / 48 (`results/smoke/sanity.json`)
- [x] known-answer contrast through finalize91: gap +0.600 / +0.600 / 0.000 and change -0.600, all as the formula
      predicts (`results/smoke/known_answer.json`)
- [~] smoke through the production scorer, partial (see 2.). 46 rows: per_unit.jsonl, outputs.jsonl, metrics.json and
      tables.md are in results/smoke. `score.py` runs. Its `problems` are "no predictions block" (this is a measurement
      prereg with no win / kill rows) and "prereg.lock missing".
- [ ] full run: not launched, because prereg.lock does not exist
- Code hash now: `bcdd2a2003048b7a295d1755f40d0005e9971f3798b141512be704a66e8168b6`. The GPU smoke ran on code_rev
  101d2fe7c6afb437. Since then hybrid91.py changed (html batch 1) and has **not been re-smoked**.

## Items built (`results/items/info.json`; texts in /SSD/actquant_rloop/E-0091/items, sha256 in info.json)
Each model uses its own tokenizer and the non-thinking chat template. There are 40 items per task x input length unless
stated otherwise.
- **vt and mk3** (RULER: vt imported from E-0085 tasks85; mk3 copied verbatim from E-0083 tasks83).
  - L = 16,384 and 32,768, giving prompts of 16.2K and 32.5K.
  - Seeds 91091*100 + 10*task + length; none of E-0083's or E-0085's seeds are reused.
  - Caps 60 / 100 (E-0083's). Score: RULER string_match_all.
- **BABILong qa1-qa3**, from the official RMT-team/babilong 16k / 32k files.
  - Prompts and scorer: repo booydar/babilong @ 7a6efee, DEFAULT_TEMPLATE with instruction, examples and post_prompt;
    official compare_answers; official max_new_tokens 20.
  - Indices: random.Random(91091 + 10*task + length).sample(range(100), 40), the same for both models.
  - Their "16k" files are 12.4-17.0K Qwen tokens (median 15.7K); their "32k" files are 24.1-33.1K (median 31.4K).
- **html_to_tsv**: official loader and eval_html_to_tsv (row-level F1); HELMET longproc_addon caps of 1024 / 3072 tokens.
  - Dense sets: 0.5k|16K n = 15, 2k|16K n = 40, 2k|32K n = 10. Hybrid sets: 20 / 40 / 24.
  - Position read: recall of the first and second halves of the gold rows, using the official parser.
- **Smoke items** are never used in the full run: they come from other seeds and indices, and the html smoke items are not
  in the sets (for 0.5k they come from [12K, 16K)).
- **Arms.** Dense: fp16, w4kv4, w4kv2, knap5.155, grid5.155, all on E-0085's engine85 unchanged. Hybrid: fp, kv4, kv2,
  using E-0090's arm code (arms68 / e61 Sess61 / PACE48, W4 AWQ-only $QW).
- Greedy decoding, non-thinking. Every token records its margin, log-prob and entropy.

## Launch after the prereg is revised and locked
`bash code/launch.sh <gpu> [<gpu> ...]`. Pass whole GPUs that are empty; the script refuses otherwise and refuses
without prereg.lock.
- The 8 arm units are dealt round-robin over the GPUs given; each GPU runs one detached job that chains its units.
- Each unit has a 4 h timeout, so the hard bound is <= 32 GPU-h. Expect about 14 GPU-h: smoke timings under contention
  were html_0.5k at B = 2 taking 106-134 s and short items taking 4-20 s each.
- The run is resumable.
- finalize.sh runs after each lane. It writes results/finalize.done only when every item x arm row exists, then
  runs score.py.
- If the cap stays 24 GPU-h, pass >= 3 GPUs; the 4 h per-unit timeout is the guard.
- First, re-smoke hybrid html at batch 1: `bash code/smoke.sh` with the GPUs edited.

## Calls
- 2026-12-10 exec_1: fetched LongProc and BABILong; listed LongProc tiers against input length; built the items; wrote
  the runners, scorers, finalize and launch scripts; ran the sanity test and the known-answer contrast; ran a partial
  smoke (stopped under the 30% rule).
  - Files changed inside the experiment: experiments/E-0091/{code/*, results/prep/*, results/items/info.json,
    results/smoke/*, results/logs/E-0091-smoke-*.log, jobs.jsonl, report.md}.
  - Outside it: /SSD/huggingface/datasets/E-0091/ (LongProc_repo, babilong qa1-3 16k/32k, babilong_repo) and
    /SSD/actquant_rloop/E-0091/{items, raw_smoke}.

- 2026-12-10 exec_p1: tokenizer-only probe p1. Files: code/p1.py, code/p1_report.py, results/probes/{p1.md,p1_raw.json,p1_cells.json}, report.md. No GPU used; prereg.md untouched.

## Breakdown and outputs (smoke only; n = 1-2 per cell, nothing to read as a result)
Per-cell table: `results/smoke/tables.md`. Smoke gaps, for illustration only: dense knap5.155 short +0.200 at 16K and at
32K, medium 0.000; hybrid kv4 short -0.200.

Failure types counted in the 46 smoke rows (by finalize91):
- correct: 26
- wrong_label: 11 (BABILong qa2 / qa3, both FP and quantized arms)
- capped: 5 (3 vt / qa2 short items, 2 html_0.5k)
- perfect: 2, missing_rows: 1, wrong_rows: 1 (html)

Examples, with their signals:
- **Loss, dense knap5.155, `vt|32768|…|0`.** FP output: " VMTOL KZFTN ERCPM WPYAM ONRGP" (17 tokens, first margin 3.25).
  Arm output: the same 5 names + "\n\n**Explanation:**…", capped at 60 tokens (first margin 2.5, 11 tokens with margin < 1).
  Registered score 0, raw score 1.
- **Loss, dense knap5.155, `qa2|16k|1`.** "The milk is44444444444444444", capped at 20 tokens (first margin 25.0), score 0.
- **Win, hybrid kv4, `qa3|16k|2`.** FP: "Before the garden the apple was in the office." (wrong, first margin 7.12). kv4 answer
  correct (score 1).
- **html_0.5k `W308_0.5k_1`.** Dense fp16 and knap5.155 both perfect (486 tokens). Hybrid fp dropped the TSV header line,
  so the official parser took row 1 as the header: recall 8/9, F1 0.941, first-half recall 0.8, second-half recall 1.0.
- **html_0.5k `W54_0.5k_2`.** Dense fp16 and knap5.155 both hit the 1024 cap while still writing rows (15 gold rows),
  F1 0. knap5.155's first margin was 0.5 against fp16's 9.75.

## Deviations from the prereg
- LongProc tiers: see headline 1. The medium and long tiers can only be html_to_tsv. path_traversal and a third task do
  not exist at >= 16K. The medium tier has n < 40 and no 32K cell. Nothing was synthesized. This changes what the
  tier-gap comparison compares, because tier is confounded with the item set and the input bin is wide.
- The 32K html cell is bounded at 37.9K (Qwen3-8B positions minus the cap). The 16K html cell is the bin [16K, 32K).
- BABILong's "16k / 32k" files are what the release provides; their Qwen lengths are listed above.

## Problems / what a fix round needs
- PI: revise the prereg's Design (LongProc tier sets; whether the cap rule applies to the short tier) and lock it.
- GPUs: the full run needs empty whole GPUs. Co-location with E-0090 exceeds the 30% slowdown rule.
- Re-smoke hybrid html_2k at batch 1 and the arms never smoked (dense w4kv4 / w4kv2 / grid5.155, hybrid kv2) before
  launch.

## Cleanup
- Deleted:
  - /SSD/huggingface/datasets/E-0091/LongProc (HF parquet copy, 34 MB; not used, since the GitHub release is the source)
  - LongProc_repo/.git (12 MB; commit kept in COMMIT)
  - scratchpad clones of babilong and HELMET (only the babilong/ module was kept)
- Left on purpose:
  - /SSD/huggingface/datasets/E-0091 (LongProc_repo 99 MB, babilong 55 MB, babilong_repo): the item source and the
    official scorers that finalize imports
  - /SSD/actquant_rloop/E-0091/items (79 MB): the full-run and smoke inputs
  - /SSD/actquant_rloop/E-0091/raw_smoke (192 KB): cited smoke rows
- Stopped smoke processes remain as defunct entries, because PID 1 never reaps them; they hold no GPU memory.
- No GPU process of this experiment is running.
