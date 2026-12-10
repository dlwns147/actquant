status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0091 (revision 5: cell A = html_to_tsv 2k at 16-24K input, cell B = countdown 8k with ~8K output)

## Headline for the PI (exec_2)
- Status: code written and CPU checks pass. Waiting for GPUs 5 / 6 (E-0089 B lanes still running there at 10:18 UTC).
- Next: GPU smoke, then launch (see "How it runs").

## Items (code/prep5.py -> /SSD/actquant_rloop/E-0091/items/r5_{dense,hybrid}.json; index + sha256 in results/items/r5_info.json)
| model | cell | n | prompt tokens | gold output tokens min / median / max | decode cap (all arms) | websites |
|---|---|---|---|---|---|---|
| Qwen3-8B | A html_to_tsv_2k | 52 | 16,120 - 23,822 | 470 / 1,601 / 3,984 | 3,072 | 15 |
| Qwen3.5-4B | A html_to_tsv_2k | 42 | 16,214 - 23,541 | 434 / 1,585 / 3,958 | 3,072 | 13 |
| Qwen3-8B | B countdown_8k | 200 | 6,548 - 6,551 | 4,652 / 7,706 / 9,680 | 9,216 | - |
| Qwen3.5-4B | B countdown_8k | 200 | 6,751 - 6,754 | 4,797 / 7,932 / 9,964 | 9,216 | - |

- Cell A bin: [16000, 24000) chat-template tokens per model. These are the edges that give the prereg's counts (52 dense; 42 hybrid,
  results/prep/longproc_bins.json "16000-24000").
- Cell A cap: min(3072 = HELMET native 2k cap, ceil(1.5 x 3,984)) = 3,072. Gold outputs above 2,048 tokens can still finish; the
  longest gold (3,984) is above the cap.
- Cell B cap: 9,216 (prereg). Some gold traces (max 9,680 / 9,964) are longer than the cap. A model that follows the reference
  search procedure on those items cannot finish. finalize counts them per arm (`gold>cap`).
- Order: per model x cell, ids sorted, then `random.Random(91092).shuffle`. Positions 0-7 are the timing (pilot) items; 8.. are the
  rest. The timing ids are listed in r5_info.json.
- Smoke items are never in a cell: 2 html_2k items with prompts in [14000, 16000) and 2 countdown_0.5k items.

## Rule that fixes n (written before any timing exists; code/plan5.py, reads only timing.jsonl and jobs.jsonl)
- `t[model, cell, arm]` = measured seconds per timing item (cell wall time / 8). `load` = measured model-ready seconds.
- `N` = cell items - 8.
- `P_full` = sum of N x t + loads. This is conservative, because the rest runs at a larger batch than 8.
- `used` = GPU-seconds of every rev 5 job of E-0091 so far (smoke, plus the lanes up to now).
- `B` = 0.9 x (15 GPU-h - used). The factor 0.9 covers the idle tail of 2 lanes.
- If `P_full` <= B, then n = N. Otherwise f = (B - loads) / (P_full - loads), and n = floor(f x N) per model x cell. The same n is used
  for every arm of a cell, and the same f for all cells.
- Per-unit timeout = 1.5 x the projected unit seconds + 900 s.
- Gaps and orderings use the rest items only. The timing items are reported separately as pilot. If n = 0, no ordering is
  reported.

## How it runs
- `bash code/launch.sh 5 6` starts one detached job per GPU (`E-0091-r5-g5`, `E-0091-r5-g6`). Each job runs code/lane5.sh:
  1. Timing units (8 arm units: dense fp16 / w4kv4 / w4kv2 / knap5.155 / grid5.155; hybrid fp / kv4 / kv2) come from a shared
     flock'd queue. Each unit runs cell A then cell B, 8 items each.
  2. A barrier waits until both lanes have finished timing.
  3. plan5.py writes results/plan.json and plan.md (the first lane writes them; the second leaves them unchanged).
  4. The rest units run from the shared queue, largest first, each with its timeout.
  5. finalize.sh runs.
- Raw rows: /SSD/actquant_rloop/E-0091/raw5/{dense,hybrid}/<arm>.jsonl. The runs are resumable: finished ids are skipped.
- Dense: engine85 unchanged, continuous batching, B <= 24, memory cap 88 GiB.
- Hybrid: E-0090 arm code, HF generate, batch 4 (A) / 16 (B). A batch that runs out of memory is split and retried.

## Milestones
- [x] code written: code/prep5.py, score5.py, sanity5.py, known5.py, run5d.py, run5h.py, finalize5.py, plan5.py, lane5.sh,
      launch.sh (rev 5), smoke5.sh, finalize.sh (rev 5)
- [x] sanity (CPU): the official scorers on known answers over every cell item of both models pass 1910 / 1910
      (results/smoke/sanity5.json).
  - html: the reference gives F1 1. The first half of the rows gives recall = h/n plus duplicates; the halves are 1 / 0 plus
    duplicates. Empty output gives 0.
  - countdown: the reference gives accuracy 1 and partial 1. The reference cut at 50% gives accuracy 0 and partial in (0, 1). A wrong
    solution gives 0. An unsafe solution text gives 0 without calling eval.
- [x] known-answer contrast through finalize5 (results/smoke/known5.json):
  - cell B gap +0.600 (expected +0.600), finish gap +0.300 (expected +0.300), n 10 (expected 10)
  - cell A gap 0.000 (expected 0.000)
  - pilot rows (arm wrong) stay out of the gap
- [ ] GPU smoke (2 items per cell x arm)
- [ ] launch
- Code hash (pre-smoke): `75a19e2b9af1cca39a1eb507548fce3f114b369ae5c42fe14976610e569f544a`

## Deviations from the prereg
- Countdown scorer guard: the official validator calls `eval()` on the model's equation text. A <Solution> block with any
  character other than digits, `+ - * / = . ( )` and whitespace, or with `**`, is scored 0 without calling eval. On such text the
  official code would either crash (NameError) or compute a power. These items are counted as `unsafe_solution_text`.
- Cell A bin edges are 16000 / 24000 (not 16384), to match the prereg's item counts.

## Calls
- 2026-12-10 exec_1: fetched LongProc and BABILong; inventory; runners and scorers of the set-aside design; partial co-located
  smoke. Files: experiments/E-0091/{code/*, results/prep/*, results/items/info.json, results/smoke/*, results/logs/E-0091-smoke-*.log,
  jobs.jsonl, report.md}; outside: /SSD/huggingface/datasets/E-0091/, /SSD/actquant_rloop/E-0091/{items, raw_smoke}.
- 2026-12-10 exec_p1: tokenizer-only probe p1. Files: code/p1.py, code/p1_report.py, results/probes/*.
- 2026-12-10 exec_2: revision 5 build (cells A / B, seeded order, cap rules, plan rule), CPU sanity and known-answer contrast.
  Files: code/{prep5.py, score5.py, sanity5.py, known5.py, run5d.py, run5h.py, finalize5.py, plan5.py, lane5.sh, launch.sh,
  smoke5.sh, finalize.sh}, results/items/r5_info.json, results/smoke/{sanity5.json, known5.json}, report.md;
  outside: /SSD/actquant_rloop/E-0091/items/r5_*.json.

## Breakdown and outputs
(after the run)

## Problems / what a fix round needs

## Cleanup
(at the end of this call)
