status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0091

## Headline for the PI (exec_1)
**The registered medium / long LongProc tiers cannot be filled as written at >= 16K input without synthesis.** Official
LongProc release (GitHub princeton-pli/LongProc @ 673ec4c, = HF PrincetonPLI/LongProc), prompt tokens with the chat
template (`results/prep/longproc_lengths.json`, `longproc_bins.json`):

| task | tiers | prompt tokens, Qwen3-8B (min / median / max over all tiers) | items >= 16K input |
|---|---|---|---|
| html_to_tsv | 0.5k, 2k, 8k | 1.8K / 11-33K / 91K | **0.5k: 15 (8B) / 22 (4B) in [16K, 32K), 1 in [32K, 40K); 2k: 80 / 69 in [16K, 32K), 20 / 33 in [32K, 40K)** |
| path_traversal | 0.5k, 2k, 8k | 1.6K / 4.6K / 12.8K (8k tier max) | 0 |
| tom_tracking | 0.5k, 2k, 8k | 2.1K - 4.7K | 0 |
| countdown | 0.5k, 2k, 8k | 6.5K (fixed) | 0 |
| travel_planning | 2k, 8k | 5.9K - 6.3K | 0 |
| pseudo_to_code | 0.5k, 2k | 0.2K - 3.2K | 0 |

So: path_traversal (named in the prereg) never reaches 16K (max 12.8K, 8k tier); no third task exists; only html_to_tsv
has items at >= 16K, and its 0.5k (medium) tier has fewer than 40 there (15 dense / 20-22 hybrid) and ~1 at 32K.
Smallest change that keeps "no synthesis": medium tier = html_to_tsv 0.5k, every item in [16K, 32K) (n = 15 / 20, one
input bin "16-32K", no 32K cell); long tier = html_to_tsv 2k, 40 items in [16K, 32K) plus every item in [32K, 37.9K)
(dense 10, hybrid 24; 37.9K = Qwen3-8B 40,960 positions - the 3,072 cap); state that the LongProc bins are wide
(median 22K, not 16K) and that medium and long tiers are different webpages (tier and item set are confounded). These
candidate sets are built (below); the prereg must be revised and locked before a full run.

## Milestones
- [x] code written (files: code/lp_lengths.py, lp_bins.py, tasks91.py, prep91.py, run91.py, hybrid91.py, finalize91.py, sanity91.py, env_dense.sh, env_hybrid.sh, job.sh, smoke.sh)
- [x] sanity test: official scorers on known answers, 48 / 48 OK (`results/smoke/sanity.json`)
- [ ] smoke through the production scorer
- [ ] full run launched — not allowed: prereg.lock does not exist (prereg under review)
- [ ] done

## Items built (`results/items/info.json`; texts at /SSD/actquant_rloop/E-0091/items, sha256 in info.json)
Per model, its own tokenizer, non-thinking chat template; 40 items per task x input length unless stated.
- vt, mk3 (RULER, E-0085 tasks85.vt via import / E-0083 tasks83.mk3 verbatim): L 16,384 and 32,768 (prompt 16.2K / 32.5K),
  seeds 91091*100 + 10*task + length (none of E-0083 / E-0085's). Caps 60 / 100 (E-0083). Score: RULER string_match_all.
- BABILong qa1-qa3 (RMT-team/babilong official 16k / 32k files, repo booydar/babilong @ 7a6efee prompts + compare_answers;
  official max_new_tokens 20): indices random.Random(91091 + 10*task + length).sample(range(100), 40); same indices both
  models. Their "16k / 32k" are 12.4-17.0K / 24.1-33.1K Qwen tokens (median 15.7K / 31.4K).
- html_to_tsv (official loader and eval_html_to_tsv, row-level F1; HELMET longproc_addon caps 1024 / 3072): candidate sets as
  in the headline: dense 0.5k|16K n=15, 2k|16K n=40, 2k|32K n=10; hybrid 20 / 40 / 24.
- Smoke items (never in the full run): other seeds / indices; html smoke from items not in the sets (0.5k: [12K, 16K)).

## Calls
- 2026-12-10 exec_1 · fetched LongProc (GitHub + HF) and BABILong qa1-3 16k/32k into /SSD/huggingface/datasets/E-0091; listed
  LongProc tiers vs input length; built items; wrote dense / hybrid runners, scorers, finalize; sanity; smoke · files: everything
  under experiments/E-0091/{code,results,jobs.jsonl,report.md}; outside: /SSD/huggingface/datasets/E-0091 (data),
  /SSD/actquant_rloop/E-0091 (items, raw smoke).

## Breakdown and outputs
(pending the smoke)

## Deviations from the prereg
- LongProc tiers: see headline (medium / long tiers only html_to_tsv; path_traversal and a third task do not exist at >= 16K;
  medium tier n < 40, no 32K cell). Not synthesized.

## Problems / what a fix round needs
- PI: revise the prereg's Design (LongProc tier sets) and lock it; then `bash code/launch.sh`.

## Cleanup
(pending)
