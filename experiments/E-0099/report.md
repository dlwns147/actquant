status: running

# Report E-0099 (pre-lock probes; the prereg is not locked and no screen was run)

**State.** Data, scorers and manifest are done. The throughput jobs are detached and still running. Job E-0099-post-table appends the throughput table and cost projection to the END of this page when they finish (jobs.jsonl: E-0099-thr-{dense,hybrid}-{fp,kv4,kv2}, -thr-dense-kv3, -thr-hybrid-kv3b, -post-prep, -post-lcb, -post-table). If no table appears, check post-lcb (it runs only if post-prep succeeded).

## Read before rewriting the prereg
1. **Newer user directives than this brief.** process/directives.md gained D-067..D-070 during this call. D-068 drops html_to_tsv. D-069 adds HELMET judge-free (RAG, re-rank, ICL, LongQA) at 32K, and asks for long-output tasks by length tier with run time. D-070 asks for the largest batch memory allows. I followed the brief: html_to_tsv is still included (projection also given without it), **HELMET is not fetched, wired or priced**, and throughput is measured at B 16 only.
2. **html_to_tsv 2k cannot carry a screen** anyway: 9 eligible dense items (3 screen / 6 judge) and 20 hybrid. E-0091 used 88 of its 189 items (ids from its item files, a superset of the 39 it ran), and all remaining hybrid-eligible items but 6 share a website with a used one.
3. **No YaRN needed:** Qwen3-8B has 40,960 native positions, so 32,768 thinking tokens fit after the longest thinking prompt (about 1.8K), and RULER-32K fits. Dense long-input cells admit prompt + generation <= 40,960; hybrid admits <= 65,536 (my choice).
4. **LongBench v2's answer call omits the document** (official 0shot_cot_ans.txt), so it needs no headroom: question + reasoning + 128 tokens.
5. **Brief template defect:** exec_1.PROMPT.md's rules name experiments/E-0086 (a finished experiment) and include a stray "E-0099 exec_4 ... SealKV" paragraph. I wrote only in E-0099 and ignored that paragraph.

## exec_1
### Manifest (results/probes/manifest.{md,json}; seed 99099; split by source document, judging >= 2x screen)
Cells are "eligible (screen / judge) | prompt tokens median / max". "used" = excluded because E-0087..E-0098 used the item.

| task | total | used | dense eligible | dense n_in | hybrid eligible | hybrid n_in | cap | thinking |
|---|---|---|---|---|---|---|---|---|
| math | 3669 | 1228 | 2441 (200 / 2241) | 75 / 1078 | 2441 (200 / 2241) | 78 / 1119 | 32768 | yes |
| lcb | 175 | 0 | 175 (58 / 117) | 555 / 1732 | 175 (58 / 117) | 579 / 1766 | 32768 | yes |
| zebra | 160 | 0 | 160 (53 / 107) | 1196 / 1457 | 160 (53 / 107) | 1295 / 1568 | 32768 | yes |
| countdown_8k | 200 | 80 | 120 (40 / 80) | 6550 / 6551 | 120 (40 / 80) | 6753 / 6754 | 9216 | no |
| travel_8k | 239 | 0 | 239 (79 / 160) | 6203 / 6343 | 239 (79 / 160) | 6487 / 6622 | 9216 | no |
| path_2k | 200 | 0 | 200 (66 / 134) | 4655 / 4749 | 200 (66 / 134) | 4816 / 4895 | 3072 | no |
| html_2k | 189 | 88 | 9 (3 / 6) | 26561 / 31071 | 20 (6 / 14) | 35932 / 59353 | 3072 | no |
| lbv2 | 503 | 0 | 104 (34 / 70) | 24941 / 39927 | 159 (53 / 106) | 30177 / 64506 | 1024 | no |
| ru_mk3 | 300 | 0 | 300 (100 / 200) | 32476 / 32645 | 300 (100 / 200) | 30967 / 31107 | 128 | no |
| ru_vt | 300 | 0 | 300 (100 / 200) | 32667 / 32673 | 300 (100 / 200) | 32517 / 32528 | 30 | no |
| ru_cwe | 300 | 0 | 300 (100 / 200) | 32444 / 32697 | 300 (100 / 200) | 32377 / 32624 | 120 | no |
| ru_qa2 | 300 | 0 | 300 (100 / 200) | 31775 / 32748 | 300 (100 / 200) | 31667 / 32731 | 32 | no |

- Shared documents: LiveCodeBench has 175 problems in 40 contests (split by contest). ZebraLogic 5x5-6x6 has only 160 puzzles, countdown 8k 120 unused. RULER is generated (300 per subtask; more can be made).
- The throughput-probe items (results/probes/probe_items.json, taken from the end of each judge split) must be removed from judging; the counts above still include them.
- LongBench v2 over-context drops: dense 176, hybrid 126.

### Scorers (code/tasks99.py, code/lcb99.py) and how a truncated output scores
| task | per-item score | truncated output | gold / empty / first half of gold (20 items) |
|---|---|---|---|
| MATH L3-5 | E-0074 mathscore, as E-0087 | 0 (needs end token, </think>, boxed) | 1 / 0 / 0 |
| LiveCodeBench v6 | official testing_util, all public + private tests | 0 unless a complete fenced block exists | 1 (harness) / 0 / - |
| ZebraLogic | all cells exact (ZeroEval parse) | 0 unless a complete JSON object exists | 1 / 0 / 0 |
| countdown 8k, travel 8k, path 2k | LongProc `accuracy` (partial_accuracy recorded) | 0 without the closing tag | 1 / 0 / 0 |
| html_to_tsv 2k | LongProc row F1 | **keeps partial credit** | 1 / 0 / .65 |
| LongBench v2 | official extract_answer on the answer call | reasoning cut at 1024 still gets the answer call | 1 / 0 / 0 |
| RULER mk3, vt, cwe, qa_2 | repo's RULER string match (all references; qa_2 any) | keeps what was written | 1 / 0 / 0, .40, .46, 0 |

Caveats:
- LiveCodeBench ships no reference solutions. Its gold test uses programs that look up each test's expected output, so it checks the harness and comparator, not real solutions.
- ZebraLogic gold comes from WildEval/ZebraLogic (public solutions); allenai/ZebraLogicBench masks them and ZeroEval scores against a gated private copy. I could not find ZeroEval's builder for the prompt's JSON skeleton and reconstructed it from the solution header.
- LongProc tasks and RULER run non-thinking; LongBench v2 also non-thinking (my choice: its own CoT is the reasoning).
- LiveCodeBench pickled private tests are loaded with an unpickler that refuses all globals; model code runs in a container with no network and read-only code and data.

### Data (results/probes/data_sources.json has every file's sha256; files under /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/data)
| name | source | revision |
|---|---|---|
| longbench_v2 | hf:THUDM/LongBench-v2 | 2b48e494f2c7 |
| livecodebench | hf:livecodebench/code_generation_lite | 0fe84c3912ea |
| zebralogic | hf:allenai/ZebraLogicBench | 2f94a445d707 |
| zebralogic_wildeval | hf:WildEval/ZebraLogic | 0a473f5a0054 |
| math | hf:EleutherAI/hendrycks_math | 21a5633873b6 |
| math500 | hf:HuggingFaceH4/MATH-500 | 6e4ed1a2a79a |
| longproc | github:princeton-pli/LongProc | 673ec4c23087 |
| longbench_v2_code | github:THUDM/LongBench | 2e00731f8d0b |
| livecodebench_code | github:LiveCodeBench/LiveCodeBench | 28fef95ea8c9 |
| zeroeval_code | github:WildEval/ZeroEval | 8c1485edf12c |

RULER builders and SQuAD / HotpotQA files come from search_tf5/utils/ruler_utils (the builder downloaded nltk punkt_tab at run time, unpinned).

### Throughput probe design
Per (model, arm): three blocks of 16 items at B 16: thinking (math 6, lcb 5, zebra 5; sampled), LongProc (countdown 6, travel 5, path 5; greedy), long input (html 4, lbv2 4, RULER 2 x 4; greedy). Dense on A100-80GB (engine93x fp / engine93sw packed), hybrid on RTXPro6000 (hyb93b fp / engine93hq; kv2 = engine97), sdpa, reference GDN path. Rows with text, token ids, margins, entropies, log-probs in results/probes/thr/.
- Limits of the projection: 2-6 items per cell; thinking outputs censored at 10,240 (so a second column assumes capped items run to 32,768); step time is read from the shortest items of each block (full batch) and assumes the screen refills slots; H200 / ZT / B200 not measured; B above 16 not measured.
- Smoke (results/smoke/smoke.md): **packed KV3 runs on both engines.** The hybrid reference GDN path is slow (long-input smoke at B 2: 338 s for 3,875 tokens, against 106 s for 2,823 tokens dense). D-065 allows flash-linear-attention once it is shown to match.

## Calls
- 2026-12-11 · exec_1 · data, scorers, manifest, throughput probes launched. Files: experiments/E-0099/{report.md, jobs.jsonl, code/{fetch99.py, tasks99.py, lcb99.py, lcbscore.sh, gold99.py, manifest99.py, thr99.py, thr.sh, post99.py, sjob.sh, slurm99.sbatch}, results/}. Nothing outside E-0099 in the project.

## Deviations from the brief
- Throughput blocks are 16 items (not 8) to fill B 16; thinking cap 10,240 in the probe only, to stay within 6 GPU-h.
- For about 3 minutes 5 GPU jobs ran (limit 4): my dependency flags were missing. I cancelled hybrid-kv3 (job 1753878), queued the ghost cleanup (1753903), resubmitted as kv3b and chained the rest.

## Problems / what a fix round needs
- HELMET (D-069) needs fetching, scorers, manifest and pricing.
- jobs.jsonl: E-0099-gold and -lcbgold failed at submission (bad partition name) and never ran; -gold2 / -lcbgold3 are the valid runs.

## Cleanup
- Deleted: session scratch files (a few KB); partial rows of the cancelled hybrid-kv3 job.
- Left: data/ (685 MB) and items/ (302 MB) for the screen; triton/ (11 MB) in use by running jobs, delete after post-table; results/smoke/; the cancelled job's log.
