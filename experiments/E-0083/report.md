status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0083

**Three lanes run on gs15 GPU 1; no screening result yet.** Estimate: about 4.5 h from 03:05 UTC, so about 4.5 of the 8 GPU-h (each lane stops
itself at 7 h). Next call, once `results/finalize.done` exists: read `results/tables.md` and `examples.md`, fill "Breakdown", run score.py,
set `status: done`. If it does not exist: read `results/finalize.log`, then `bash code/finalize.sh` (exit 4 = a lane hit its deadline and some
cells are short; the tables are still written. To resume: launch.sh skips finished items, but needs new run ids, because finalize.sh accepts any
earlier "done" line).

| run id | pid | cells, in order (50 items x KV16 / KV4 / KV2) |
|---|---|---|
| E-0083-full-a | 450580 | 32K: icl_banking77, icl_clinic150, fwe, vt, mk3 + stream; 128K: json_kv, icl_banking77, cwe |
| E-0083-full-b | 450596 | 32K: kilt_nq, kilt_hotpotqa, cwe, mv, json_kv + stream; 128K: fwe, vt, mk3 |
| E-0083-full-c | 450612 | 32K: mrcr + stream; 128K: icl_clinic150, mv, mrcr |
| helper E-0083/autofinal (9 h limit) | 450628 | runs finalize.sh once all lanes have ended |

Code hash (code/): 069b34872f424f70, the same at smoke and launch.

## Milestones
- [x] code written: code/{tasks83,run83,analyze83,sanity83,known_answer}.py, launch / finalize / autofinal / job / env.sh
- [x] sanity test and known-answer contrast pass (results/smoke/smoke.md)
- [x] smoke: 13 cells x 2 items (results/smoke/)
- [x] full run launched
- [ ] done

## Breakdown and outputs
Pending. With 2 items per cell the smoke decides no label.

## Deviations from the prereg and brief
1. **KILT items are easier than HELMET's.** All NQ dev questions are in a verdict draw or its reserve pool (992 of 993 by count), so
   KILT uses TRAIN-file questions. No 32K (k220) file is on disk, so distractors are the question's hard negatives plus random train passages
   without the answer. Scores are not comparable with HELMET; a SATURATED label there would not carry over to HELMET's retrieval distractors.
   Yes/no questions are dropped. KILT has no 128K cell (no such file).
2. json_kv: fresh UUID pairs at HELMET's template, sized to 32K / 128K (disk has only k220, ~16K). ICL queries: banking77 from TRAIN (removed from
   the demos), clinic150 from the TEST split; HELMET judges on the other split. 50 different labels, not HELMET's draw.
3. RULER generators are on disk (search_tf5/utils/ruler_utils) but need nltk punkt and the Paul Graham essays, both absent: ported into tasks83.py.
   Multi-value NIAH therefore uses wikitext as haystack.
4. MRCR was not under hf_home/hub; used /SSD/huggingface/datasets/datasets--openai--mrcr. Shortest prompts >= 32K run to ~50K tokens, >= 128K to ~189K.
5. The three KV arms share one prefill and decode as one batch of 3 (same state, same kernels); E-0068 ran them separately at B = 1.
   The question is one forward call, not token by token, so PACE rounds it on its prompt schedule.
6. Prompts are chat, non-thinking, with each benchmark's answer prefix opening the assistant turn. Caps: vt 60 (RULER 30), mv 128, mk3 100, cwe 120,
   fwe 50, json_kv 100, KILT / ICL 20; MRCR 1.15 x the longest gold + 32.
7. Stream prefill (1,024-token chunks quantized as written) runs on mk3, json_kv, mrcr at 32K; KV16 is shared with the whole-prompt run.

## Problems / what a fix round needs
- Cap rate: in the smoke vt runs on after a correct answer and KILT sometimes answers in sentences, so a cap there is not always a failure.
  Cap rate in the label is pooled over the three arms; in-range but capped cells print CAPPED (the prereg names no label for it).
- `gold_first_lp` is uninformative where the gold starts with a digit (the first token is a space); use `margin`.

## Calls
- 2026-12-10 exec_1: wrote and smoked the code, launched three lanes and the helper. Files: E-0083/{code, results, jobs.jsonl, report.md};
  process/helpers* (helper entry).

## Cleanup
- Deleted: code/__pycache__. Nothing written outside the project root.
- Kept: results/smoke/ (cited), results/items/*.json (ids used; these must never enter a verdict set).
