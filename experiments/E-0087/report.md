status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0087

**The hybrid run is going on GPU 3; the dense run is not started and needs a GPU from the PI.** No accuracy result yet.

| run id | state | GPU | pid (host 163f1ef530de) | work |
|---|---|---|---|---|
| E-0087-full-hybrid | running since 04:51 UTC | 3 | 471179 | Qwen3.5-4B: MATH, GPQA, AIME; FP then KV2 for each |
| E-0087-full-dense | **not started** | - | - | Qwen3-8B: FP then KV2, all 110 items in one queue |

**To start dense:** `bash code/launch.sh dense <gpu>`. It needs an empty GPU (it refuses one with 1 GB or more in use) and about 90 GiB.

**Time (estimates):** hybrid about 1.1 h per batch, 6 batches, 6.7 GPU-h; dense 3-4 GPU-h. Hard limits: hybrid 9 h, dense 4.6 h, so 13.7 of the 14 GPU-h with the smoke.

**Next call:** each job runs `code/finalize.sh` when it ends. After the first one it exits 4 and writes partial tables; that is expected.
- When `results/finalize.done` exists: read `results/tables.md` (main table, labels) and `results/examples.md`, fill "Breakdown and outputs", set `status: done`.
- If both jobs ended without it: the SHORT line at the end of `results/tables.md` names the missing cells. To resume, use a new run id in launch.sh (it refuses the old
  one). Dense keeps every finished item. Hybrid keeps only finished batches, so a batch that passes its 1.5 h limit is lost.

Code hash: ae3faf2938e75c9c1b308c24bfc90dda2233af69613084b885f9667d38863b10. Raw rows: `/SSD/actquant_rloop/E-0087/raw`.

## Milestones
- [x] code written: `code/` (prep87, hybrid87, dense87, engine87 = E-0085's engine, finalize87, known_answer; job / launch / finalize / env)
- [x] sanity test: scorer, label rule and gap formula equal their known answers
- [x] smoke: 2 items per cell, 24 runs, through the scorer (`results/smoke/smoke.md`)
- [ ] full run launched: hybrid yes, dense no
- [ ] done

## Items
Ids in `results/items/items.json` (GPQA rows also in `info.json`). **The 40 GPQA rows must stay out of any later verdict**; 158 rows remain, 2 of them used in the smoke.
- MATH: 40 of 3,082 eligible (12 level 3, 14 level 4, 14 level 5); MATH-500, E-0078 and E-0085 excluded by problem text.
- GPQA: options reshuffled per item with a fixed seed. Correct letters: A 11, B 3, C 14, D 12.
- AIME 2024: all 30.

## Breakdown and outputs
Pending. The smoke decides nothing: at its 4,096-token cap, 20 of 24 runs were cut off.

## Choices the prereg leaves open
1. **Label order:** CAPPED first, then TOO EASY / TOO HARD, then COSTLY, then USE. A capped accuracy is not read as hard or easy.
2. **GPU-h per arm** = items needed x the slower arm's seconds per item. With no discordant pair the size uses one discordant pair, so it is never 0.
3. **Items needed is noisy:** its spread comes from 30-40 pairs. It can also exceed what exists (GPQA 198, AIME 2024 30); the label does not check that.
4. **Seconds per item are not comparable between models.** A hybrid batch runs until its longest item ends; dense refills its rows, and its time is split by tokens.
5. **Samplers:** hybrid T 1.0, top-p .95, top-k 20 (E-0078's); dense T 0.6, top-p .95, top-k 20.
6. **Arms:** hybrid FP is BF16 weights and KV with FP32 state; hybrid KV2 is E-0078's `kv2`. Dense FP is BF16 with no KV quantization; KV2 is E-0085's `w4kv2`.

## Deviations from the prereg and brief
- None from the prereg. The hybrid run started without the kit's pre-launch code check, because the brief says to launch after the smoke.

## Problems / what a fix round needs
- No GPQA smoke run finished, so the letter scorer has only been tested on hand-made answers. Look at the first hybrid GPQA rows for `no_letter`.
- `scripts/score.py` reports "no predictions block". Expected: the prereg is a measurement.

## Calls
- 2026-12-10 exec_1: wrote the code, ran the smoke, launched hybrid. Files: experiments/E-0087/{code, results, jobs.jsonl, report.md} and /SSD/actquant_rloop/E-0087.

## Against published work

## Cleanup
Nothing to delete. Kept: `results/smoke/` and `/SSD/actquant_rloop/E-0087/raw_smoke` (2.4 MB, the smoke's rows).
