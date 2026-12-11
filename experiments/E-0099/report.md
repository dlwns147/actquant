status: running

# Report E-0099 (pre-lock probes; the prereg is not locked and no screen was run)

**State (exec_2 is the newest section, near the end).** exec_1: data, scorers and manifest are done. The throughput jobs are detached and still running. Job E-0099-post-table appends the throughput table and cost projection to the END of this page when they finish (jobs.jsonl: E-0099-thr-{dense,hybrid}-{fp,kv4,kv2}, -thr-dense-kv3, -thr-hybrid-kv3b, -post-prep, -post-lcb, -post-table). If no table appears, check post-lcb (it runs only if post-prep succeeded).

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

## exec_1 throughput and projection (appended by job E-0099-post-table; also results/probes/throughput.md)

### Blocks
| model | arm | block | B | n | sec | tokens | peak GiB | s/step (full batch) | GPU |
|---|---|---|---|---|---|---|---|---|---|
| dense | fp | lo_proc | 16 | 16 | 660 | 69864 | 51.7 | 0.0968 | NVIDIA A100-SXM4-80GB |
| dense | fp | lo_think | 16 | 16 | 765 | 136426 | 41.5 | 0.0620 | NVIDIA A100-SXM4-80GB |
| dense | kv2 | li | 16 | 16 | 250 | 14335 | 59.6 | 1.5754 | NVIDIA A100-SXM4-80GB |
| dense | kv2 | lo_proc | 16 | 16 | 390 | 83670 | 26.6 | 0.0472 | NVIDIA A100-SXM4-80GB |
| dense | kv2 | lo_think | 16 | 16 | 396 | 133571 | 21.5 | 0.0353 | NVIDIA A100-SXM4-80GB |
| dense | kv3 | lo_proc | 16 | 16 | 424 | 70199 | 36.4 | 0.0578 | NVIDIA A100-SXM4-80GB |
| dense | kv3 | lo_think | 16 | 16 | 458 | 136346 | 28.7 | 0.0398 | NVIDIA A100-SXM4-80GB |
| dense | kv4 | lo_proc | 16 | 16 | 402 | 77656 | 44.0 | 0.0456 | NVIDIA A100-SXM4-80GB |
| dense | kv4 | lo_think | 16 | 16 | 403 | 131257 | 34.4 | 0.0371 | NVIDIA A100-SXM4-80GB |
| hybrid | fp | li | 16 | 16 | 160 | 11555 | 84.7 | 0.7359 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | fp | lo_proc | 16 | 16 | 289 | 92283 | 27.1 | 0.0345 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | fp | lo_think | 16 | 16 | 409 | 157294 | 21.3 | 0.0398 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv2 | li | 16 | 16 | 230 | 12055 | 35.0 | 0.7507 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv2 | lo_proc | 16 | 16 | 410 | 106485 | 13.2 | 0.0446 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv2 | lo_think | 16 | 16 | 598 | 154570 | 7.3 | 0.0586 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv3 | li | 16 | 16 | 488 | 11552 | 39.8 | 0.8281 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv3 | lo_proc | 16 | 16 | 590 | 100561 | 14.9 | 0.0649 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv3 | lo_think | 16 | 16 | 671 | 155787 | 8.0 | 0.0657 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv4 | li | 16 | 16 | 250 | 13655 | 44.6 | 0.7618 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv4 | lo_proc | 16 | 16 | 407 | 92466 | 16.7 | 0.0464 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| hybrid | kv4 | lo_think | 16 | 16 | 593 | 152394 | 8.8 | 0.0613 | NVIDIA RTX PRO 6000 Blackwell Server Edition |

### Cells (score = official per-item score; descriptive only at this n)
| model | task | arm | n | score | capped | loop | n_tokens mean (min-max) | margin med | entropy mean | GPU-s/item | GPU-s/item if capped run to 32768 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | countdown_8k | fp | 6 | 0.5 | 2 | 0 | 7366 (4543-9216) | 18.56 | 0.003 | 44.9 | 44.9 |
| dense | countdown_8k | kv2 | 6 | 0.0 | 5 | 2 | 8068 (2325-9216) | 15.12 | 0.007 | 25.1 | 25.1 |
| dense | countdown_8k | kv3 | 6 | 0.5 | 3 | 0 | 8118 (5684-9216) | 18.62 | 0.003 | 30.8 | 30.8 |
| dense | countdown_8k | kv4 | 6 | 0.17 | 5 | 0 | 9073 (8357-9216) | 18.12 | 0.003 | 27.2 | 27.2 |
| dense | html_2k | kv2 | 4 | 0.07 | 3 | 1 | 2702 (1591-3072) | 14.62 | 0.016 | 271.5 | 271.5 |
| dense | lbv2 | kv2 | 4 | 0.5 | 1 | 0 | 824 (693-1024) | 4.50 | 0.529 | 88.0 | 88.0 |
| dense | lcb | fp | 5 | 0.0 | 5 | 0 | 10240 (10240-10240) | 3.12 | 0.453 | 39.7 | 127.1 |
| dense | lcb | kv2 | 5 | 0.0 | 4 | 0 | 9131 (4694-10240) | 3.25 | 0.450 | 20.4 | 60.1 |
| dense | lcb | kv3 | 5 | 0.2 | 4 | 0 | 10137 (9726-10240) | 3.25 | 0.452 | 25.5 | 70.3 |
| dense | lcb | kv4 | 5 | 0.2 | 4 | 0 | 9242 (5251-10240) | 3.00 | 0.474 | 21.7 | 63.5 |
| dense | math | fp | 6 | 0.83 | 1 | 0 | 6175 (2883-10240) | 10.50 | 0.221 | 24.0 | 38.6 |
| dense | math | kv2 | 6 | 0.67 | 2 | 0 | 6120 (2693-10240) | 9.00 | 0.250 | 13.7 | 30.3 |
| dense | math | kv3 | 6 | 0.83 | 1 | 0 | 5743 (2725-10240) | 9.00 | 0.248 | 14.5 | 23.9 |
| dense | math | kv4 | 6 | 0.83 | 1 | 0 | 6126 (2834-10240) | 9.75 | 0.235 | 14.5 | 23.2 |
| dense | path_2k | fp | 5 | 0.0 | 4 | 1 | 2617 (795-3072) | 22.75 | 0.001 | 16.1 | 16.1 |
| dense | path_2k | kv2 | 5 | 0.0 | 5 | 2 | 3072 (3072-3072) | 17.88 | 0.005 | 10.0 | 10.0 |
| dense | path_2k | kv3 | 5 | 0.0 | 2 | 0 | 1467 (86-3072) | 20.62 | 0.003 | 6.4 | 6.4 |
| dense | path_2k | kv4 | 5 | 0.0 | 1 | 0 | 985 (277-3072) | 22.62 | 0.003 | 3.8 | 3.8 |
| dense | ru_cwe | kv2 | 2 | 0.75 | 0 | 0 | 59 (45-73) | 13.18 | 0.286 | 12.9 | 12.9 |
| dense | ru_mk3 | kv2 | 2 | 1.0 | 0 | 0 | 36 (34-37) | 21.38 | 0.041 | 10.6 | 10.6 |
| dense | ru_qa2 | kv2 | 2 | 0.5 | 0 | 0 | 5 (4-6) | 9.19 | 0.075 | 7.1 | 7.1 |
| dense | ru_vt | kv2 | 2 | 1.0 | 0 | 0 | 16 (16-17) | 14.88 | 0.070 | 8.8 | 8.8 |
| dense | travel_8k | fp | 5 | 0.0 | 0 | 0 | 2517 (2170-3225) | 18.25 | 0.011 | 15.5 | 15.5 |
| dense | travel_8k | kv2 | 5 | 0.0 | 1 | 0 | 3981 (2241-9216) | 14.00 | 0.011 | 13.0 | 13.0 |
| dense | travel_8k | kv3 | 5 | 0.0 | 0 | 0 | 2832 (2209-3669) | 17.38 | 0.006 | 11.6 | 11.6 |
| dense | travel_8k | kv4 | 5 | 0.0 | 1 | 0 | 3658 (1834-9216) | 16.00 | 0.006 | 11.7 | 11.7 |
| dense | zebra | fp | 5 | 0.2 | 4 | 0 | 9635 (7215-10240) | 4.38 | 0.359 | 37.4 | 107.3 |
| dense | zebra | kv2 | 5 | 0.0 | 5 | 0 | 10240 (10240-10240) | 3.88 | 0.391 | 22.9 | 72.6 |
| dense | zebra | kv3 | 5 | 0.0 | 5 | 0 | 10240 (10240-10240) | 3.88 | 0.394 | 25.8 | 81.8 |
| dense | zebra | kv4 | 5 | 0.2 | 4 | 0 | 9658 (7330-10240) | 4.12 | 0.380 | 22.8 | 64.6 |
| hybrid | countdown_8k | fp | 6 | 0.83 | 2 | 0 | 6022 (2112-9216) | 11.75 | 0.110 | 13.5 | 13.5 |
| hybrid | countdown_8k | kv2 | 6 | 0.0 | 6 | 2 | 9216 (9216-9216) | 12.38 | 0.033 | 26.2 | 26.2 |
| hybrid | countdown_8k | kv3 | 6 | 0.17 | 4 | 0 | 8528 (6762-9216) | 11.88 | 0.063 | 35.1 | 35.1 |
| hybrid | countdown_8k | kv4 | 6 | 0.0 | 4 | 0 | 6698 (1275-9216) | 12.00 | 0.027 | 19.9 | 19.9 |
| hybrid | html_2k | fp | 4 | 0.5 | 1 | 1 | 2033 (1490-3072) | 13.25 | 0.011 | 97.1 | 97.1 |
| hybrid | html_2k | kv2 | 4 | 0.45 | 1 | 0 | 2078 (1086-3072) | 12.00 | 0.018 | 101.1 | 101.1 |
| hybrid | html_2k | kv3 | 4 | 0.66 | 1 | 0 | 2134 (1307-3072) | 12.75 | 0.014 | 114.0 | 114.0 |
| hybrid | html_2k | kv4 | 4 | 0.63 | 2 | 0 | 2574 (2077-3072) | 13.00 | 0.013 | 126.2 | 126.2 |
| hybrid | lbv2 | fp | 4 | 0.25 | 2 | 0 | 804 (336-1024) | 5.25 | 0.439 | 40.7 | 40.7 |
| hybrid | lbv2 | kv2 | 4 | 0.5 | 2 | 0 | 885 (599-1024) | 5.88 | 0.414 | 45.6 | 45.6 |
| hybrid | lbv2 | kv3 | 4 | 0.25 | 1 | 0 | 703 (377-1024) | 5.00 | 0.460 | 40.4 | 40.4 |
| hybrid | lbv2 | kv4 | 4 | 0.25 | 1 | 0 | 788 (560-1024) | 5.12 | 0.447 | 41.3 | 41.3 |
| hybrid | lcb | fp | 5 | 0.2 | 5 | 0 | 10240 (10240-10240) | 3.25 | 0.572 | 25.6 | 81.7 |
| hybrid | lcb | kv2 | 5 | 0.2 | 4 | 0 | 10111 (9593-10240) | 3.12 | 0.585 | 37.1 | 103.1 |
| hybrid | lcb | kv3 | 5 | 0.0 | 5 | 0 | 10240 (10240-10240) | 3.25 | 0.575 | 42.1 | 134.6 |
| hybrid | lcb | kv4 | 5 | 0.2 | 4 | 0 | 9434 (6208-10240) | 3.12 | 0.599 | 36.3 | 105.4 |
| hybrid | math | fp | 6 | 0.5 | 3 | 1 | 9308 (6419-10240) | 7.00 | 0.368 | 23.3 | 51.3 |
| hybrid | math | kv2 | 6 | 0.17 | 5 | 0 | 8803 (1617-10240) | 5.88 | 0.390 | 32.3 | 101.1 |
| hybrid | math | kv3 | 6 | 0.33 | 4 | 0 | 8923 (5058-10240) | 6.00 | 0.380 | 36.7 | 98.4 |
| hybrid | math | kv4 | 6 | 0.33 | 4 | 0 | 9049 (4536-10240) | 5.88 | 0.386 | 34.8 | 92.4 |
| hybrid | path_2k | fp | 5 | 0.0 | 3 | 0 | 2830 (1916-3072) | 12.75 | 0.027 | 6.6 | 6.6 |
| hybrid | path_2k | kv2 | 5 | 0.0 | 3 | 0 | 2281 (680-3072) | 11.38 | 0.026 | 6.9 | 6.9 |
| hybrid | path_2k | kv3 | 5 | 0.2 | 2 | 0 | 2347 (647-3072) | 11.75 | 0.038 | 10.0 | 10.0 |
| hybrid | path_2k | kv4 | 5 | 0.0 | 2 | 0 | 2485 (1526-3072) | 11.75 | 0.064 | 7.7 | 7.7 |
| hybrid | ru_cwe | fp | 2 | 1.0 | 0 | 0 | 44 (43-45) | 9.68 | 0.476 | 5.6 | 5.6 |
| hybrid | ru_cwe | kv2 | 2 | 1.0 | 0 | 0 | 44 (43-45) | 9.94 | 0.595 | 5.7 | 5.7 |
| hybrid | ru_cwe | kv3 | 2 | 1.0 | 0 | 0 | 44 (43-45) | 8.94 | 0.542 | 5.9 | 5.9 |
| hybrid | ru_cwe | kv4 | 2 | 1.0 | 0 | 0 | 44 (43-45) | 9.12 | 0.534 | 5.8 | 5.8 |
| hybrid | ru_mk3 | fp | 2 | 1.0 | 0 | 0 | 38 (37-38) | 14.12 | 0.025 | 5.3 | 5.3 |
| hybrid | ru_mk3 | kv2 | 2 | 1.0 | 0 | 0 | 38 (37-38) | 12.75 | 0.027 | 5.4 | 5.4 |
| hybrid | ru_mk3 | kv3 | 2 | 1.0 | 0 | 0 | 38 (37-38) | 13.25 | 0.032 | 5.6 | 5.6 |
| hybrid | ru_mk3 | kv4 | 2 | 1.0 | 0 | 0 | 38 (37-38) | 13.25 | 0.030 | 5.4 | 5.4 |
| hybrid | ru_qa2 | fp | 2 | 0.0 | 0 | 0 | 4 (3-6) | 4.25 | 0.354 | 3.8 | 3.8 |
| hybrid | ru_qa2 | kv2 | 2 | 0.0 | 0 | 0 | 4 (3-6) | 3.25 | 0.416 | 3.9 | 3.9 |
| hybrid | ru_qa2 | kv3 | 2 | 0.0 | 0 | 0 | 4 (3-6) | 3.00 | 0.438 | 3.9 | 3.9 |
| hybrid | ru_qa2 | kv4 | 2 | 0.0 | 0 | 0 | 4 (3-6) | 3.62 | 0.403 | 3.9 | 3.9 |
| hybrid | ru_vt | fp | 2 | 1.0 | 0 | 0 | 16 (16-17) | 11.50 | 0.051 | 4.3 | 4.3 |
| hybrid | ru_vt | kv2 | 2 | 1.0 | 0 | 0 | 16 (16-17) | 10.50 | 0.080 | 4.4 | 4.4 |
| hybrid | ru_vt | kv3 | 2 | 1.0 | 0 | 0 | 16 (16-17) | 10.88 | 0.054 | 4.5 | 4.5 |
| hybrid | ru_vt | kv4 | 2 | 1.0 | 0 | 0 | 16 (16-17) | 11.00 | 0.055 | 4.4 | 4.4 |
| hybrid | travel_8k | fp | 5 | 0.2 | 4 | 0 | 8400 (5137-9216) | 11.88 | 0.125 | 18.6 | 18.6 |
| hybrid | travel_8k | kv2 | 5 | 0.0 | 4 | 1 | 7956 (2918-9216) | 11.38 | 0.095 | 22.7 | 22.7 |
| hybrid | travel_8k | kv3 | 5 | 0.2 | 3 | 0 | 7531 (2989-9216) | 10.62 | 0.146 | 31.0 | 31.0 |
| hybrid | travel_8k | kv4 | 5 | 0.0 | 4 | 0 | 7971 (2989-9216) | 10.88 | 0.148 | 23.6 | 23.6 |
| hybrid | zebra | fp | 5 | 0.2 | 4 | 0 | 10049 (9283-10240) | 6.12 | 0.365 | 25.1 | 70.0 |
| hybrid | zebra | kv2 | 5 | 0.0 | 5 | 0 | 10240 (10240-10240) | 5.25 | 0.409 | 37.6 | 120.1 |
| hybrid | zebra | kv3 | 5 | 0.2 | 4 | 0 | 10210 (10089-10240) | 5.12 | 0.408 | 42.0 | 116.0 |
| hybrid | zebra | kv4 | 5 | 0.2 | 4 | 0 | 10187 (9973-10240) | 5.25 | 0.390 | 39.2 | 108.2 |

### Projection (4 arms; cells without all 4 arms are marked incomplete)
- all briefed tasks; probe lengths: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 200 (30.8 GPU-h); n=50: 19.3; n=100: 25.4; full screen pools: 30.8 GPU-h; incomplete: ['dense|html_2k', 'dense|lbv2', 'dense|ru_cwe', 'dense|ru_mk3', 'dense|ru_qa2', 'dense|ru_vt']
- all briefed tasks; capped thinking run to 32768: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 115 (49.9 GPU-h); n=50: 36.6; n=100: 48.0; full screen pools: 60.7 GPU-h; incomplete: ['dense|html_2k', 'dense|lbv2', 'dense|ru_cwe', 'dense|ru_mk3', 'dense|ru_qa2', 'dense|ru_vt']
- without html_2k (D-068); probe lengths: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 200 (30.1 GPU-h); n=50: 18.5; n=100: 24.7; full screen pools: 30.1 GPU-h; incomplete: ['dense|lbv2', 'dense|ru_cwe', 'dense|ru_mk3', 'dense|ru_qa2', 'dense|ru_vt']
- without html_2k (D-068); capped thinking run to 32768: largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h = 121 (49.9 GPU-h); n=50: 35.9; n=100: 47.3; full screen pools: 60.0 GPU-h; incomplete: ['dense|lbv2', 'dense|ru_cwe', 'dense|ru_mk3', 'dense|ru_qa2', 'dense|ru_vt']

| cell | GPU-s per item, 4 arms | screen pool | GPU-h at n=100 or pool |
|---|---|---|---|
| dense|countdown_8k | 128 | 40 | 1.42 |
| dense|lcb | 107 | 58 | 1.73 |
| dense|math | 67 | 200 | 1.85 |
| dense|path_2k | 36 | 66 | 0.66 |
| dense|travel_8k | 52 | 79 | 1.14 |
| dense|zebra | 109 | 53 | 1.60 |
| hybrid|countdown_8k | 95 | 40 | 1.05 |
| hybrid|html_2k | 439 | 6 | 0.73 |
| hybrid|lbv2 | 168 | 53 | 2.47 |
| hybrid|lcb | 141 | 58 | 2.27 |
| hybrid|math | 127 | 200 | 3.53 |
| hybrid|path_2k | 31 | 66 | 0.57 |
| hybrid|ru_cwe | 23 | 100 | 0.64 |
| hybrid|ru_mk3 | 22 | 100 | 0.60 |
| hybrid|ru_qa2 | 15 | 100 | 0.43 |
| hybrid|ru_vt | 18 | 100 | 0.49 |
| hybrid|travel_8k | 96 | 79 | 2.10 |
| hybrid|zebra | 144 | 53 | 2.12 |

### Examples (per arm: one correct, one not)
- dense fp math|3514 score 1.0 finished_correct n=2883 margin_med 14.00 ent 0.165: `"5 Number\n\nThe digits of the base 5 number $2034_5$ are:\n\n- 2\n- 0\n- 3\n- 4\n\nAdding them together:\n\n$$\n2 + 0 + 3 + 4 = 9\n$$\n\n---\n\n### Final Answer\n\n$$\n\\boxed{9}\n$$"`
- dense fp lcb|3770 score 0.0 cap n=10240 margin_med 2.75 ent 0.488: `"pproach may have overlapping changes. For example, changing a character for one F constraint may affect another F constraint.\n\nBut since we need to find the lex"`
- dense kv4 math|3514 score 1.0 finished_correct n=2834 margin_med 12.50 ent 0.186: `"on of 269 is:  \n**2034\u2085**\n\n---\n\n### Step 2: Sum the Digits\n\nNow, we sum the digits of **2034**:\n\n$$\n2 + 0 + 3 + 4 = 9\n$$\n\n---\n\n### Final Answer\n\n$$\n\\boxed{9}\n$$"`
- dense kv4 lcb|3722 score 0.0 cap n=10240 margin_med 2.75 ent 0.506: `"the iteration.\n\nThis suggests that for each i, the s that can be considered for the current i is s = i - m + 1. But how to update the max_prev for j-1.\n\nThis is"`
- dense kv3 math|3514 score 1.0 finished_correct n=2725 margin_med 14.00 ent 0.154: `"the Sum of the Digits**\n\nThe digits of the base 5 number are: **2, 0, 3, 4**.\n\nAdding them:\n\n$$\n2 + 0 + 3 + 4 = 9\n$$\n\n---\n\n### **Final Answer**\n\n$$\n\\boxed{9}\n$$"`
- dense kv3 lcb|3770 score 0.0 cap n=10240 margin_med 3.00 ent 0.470: `"string, the character at j is not equal to the corresponding position in str2. \n\nBut how can that be? Because for the i-th constraint, the substring must not be"`
- dense kv2 math|3514 score 1.0 finished_correct n=2693 margin_med 11.50 ent 0.197: `" Sum of the Digits\n\nNow that we have the base 5 number **2034**, we find the sum of its digits:\n\n$$\n2 + 0 + 3 + 4 = 9\n$$\n\n---\n\n### Final Answer\n\n$$\n\\boxed{9}\n$$"`
- dense kv2 lcb|3705 score 0.0 finished_wrong n=4694 margin_med 5.25 ent 0.283: `"ent in all subarrays and determine the required result in a straightforward manner. The complexity is O(n * k), which is feasible given the problem constraints."`
- hybrid fp math|2886 score 1.0 finished_correct n=6419 margin_med 9.75 ent 0.245: `"ide $5x^3$ by $x^3$ to get $5$. Multiply $5(x^3-4x) = 5x^3 - 20x$. Subtracting this gives $5x^2 + 21x$.\n\nBoth methods yield the same result.\n\n\\boxed{5x^2 + 21x}"`
- hybrid fp math|2646 score 0.0 cap n=10240 margin_med 6.75 ent 0.359: `"+d}) + b}{c(\\frac{ax+b}{cx+d}) + d} = \\frac{a(ax+b) + b(cx+d)}{c(ax+b) + d(cx+d)} = \\frac{(a^2+bc)x + (ab+bd)}{(ac+cd)x + (bc+d^2)}$.\n    Wait, $b(cx+d) = bcx +"`
- hybrid kv4 math|3514 score 1.0 finished_correct n=4536 margin_med 7.62 ent 0.347: `" + 0(25) + 3(5) + 4(1) = 250 + 0 + 15 + 4 = 269.$$\n\nFinally, we calculate the sum of these digits:\n$$2 + 0 + 3 + 4 = 9$$\n\nThe sum of the digits is 9.\n\n\\boxed{9}"`
- hybrid kv4 math|2646 score 0.0 cap n=10240 margin_med 6.00 ent 0.378: `"of $f$: $x = \\frac{1}{1-x} \\implies 1-x = x \\implies 2x=1 \\implies x=1/2$.\n    Roots of $f(f(x))=x$: $x^2 - x + 1 = 0$.\n    So here the solutions are different!"`
- hybrid kv3 math|3514 score 1.0 finished_correct n=5058 margin_med 8.12 ent 0.321: `"0(25) + 3(5) + 4(1) = 250 + 0 + 15 + 4 = 269$$\n\n**Step 6: Calculate the sum of the digits**\nThe digits are 2, 0, 3, and 4.\nSum $= 2 + 0 + 3 + 4 = 9$.\n\n\\boxed{9}"`
- hybrid kv3 math|2646 score 0.0 cap n=10240 margin_med 6.12 ent 0.359: `" - 4\\Delta = 25 - 4(-23) = 117 \\neq 0$.\n    So $\\lambda_1 \\neq \\lambda_2$.\n    Also $\\tau \\neq 0$, so $\\lambda_1 \\neq -\\lambda_2$.\n    So the eigenvalues of $M^"`
- hybrid kv2 math|3514 score 1.0 finished_correct n=1617 margin_med 9.88 ent 0.192: `"e last step back to the first, we get the base 5 number:\n$$2034_5$$\n\nTo find the sum of the digits, we add the digits obtained:\n$$2 + 0 + 3 + 4 = 9$$\n\n\\boxed{9}"`
- hybrid kv2 math|2886 score 0.0 cap n=10240 margin_med 7.88 ent 0.292: `"tep 3: $5x^2 / x^2 = 5$.\n    $5 D'(x) = 5x^2 - 20$.\n    $(5x^2 + 4x + 1) - (5x^2 - 20) = 4x + 21$.\n    So $Q(x) = (x^2 + x + 5) D'(x) + (4x + 21)$.\n    \n    Now"`

## exec_2 (2026-12-11/12): max batch, HELMET, larger pools. Detached jobs still running; no screen was run
**State.** Not finished. Dense FP / KV3 / KV2 on A100 and hybrid FP / KV4 are measured. Everything else is queued as a dependency chain, and the tables are appended below by job E-0099-x2-post (again by -post-h200). If a table is missing: `bash code/sjob.sh <new id> cpu "source ../E-0098/code/env.sh && PYTHONPATH=code:$PYTHONPATH python3 -u code/post299.py"` (safe to re-run).
Run ids (jobs.jsonl): E-0099-x2-helmet4 (1754482) -> -manifest (1754652) -> -he-dense (1754654), -he-hybrid (1754655) -> -post (1754656) -> -post-h200 (1754657). Also -li-hybrid2 (1754442), -li-dense-h200 (1754444), -li-dense-a100-kv4 (1754653).
Check before using the tables: helmet4's log ends `DONE []` (an `error|<task>` cell in results/probes/helmet.json means that task was not built, and the probe skips it); each -he job's smoke passed.

### Findings that affect the prereg
1. **Hybrid KV4 tokens depend on the buffer length.** 8 math items, B 8, Tmax 4,096 vs 34,816: **1/8 identical** (first differing step 31-378). Hybrid FP 8/8; dense FP / KV3 / KV2 8/8. The engine is E-0093's engine93hq (not fixed; E-0098 fixed only its engine97 copies). KV3 uses the same engine: see its row in the max-batch table. So the screen must give every arm one Tmax per cell, or engine93hq needs the E-0098 fix in a copy (not done here).
2. **Packed dense allocates rows in slices of 32**, so B 1-32 costs the same memory. engine93s.alloc also keeps the replaced 128-wide buffers alive during alloc (twice the KV memory). thr299.py drops that reference at run time (memory only; no shared file edited). **A screen runner needs the same patch**, or long-input packed arms run out of memory.
3. **Max batch measured so far** (long input / long output): dense A100 FP 9 / 13, KV3 32 / 32, KV2 32 / 64 (Tmax 40,960 / 34,816); hybrid RTXPro6000 FP 32 / 64, KV4 95 / 128 (Tmax 65,536 / 34,816; 128 is the search ceiling).
4. **Dense KV4 does not fit on A100-80GB at Tmax 40,960** (32 rows + prefill of a 39.9K prompt). The rerun records a fallback to Tmax 33,280, which leaves out LongBench v2 items above about 32K. Either run dense LongBench v2 on H200 for all arms, or cap the cell's prompt length for all arms.
5. **LongProc ships no instance generators** (repo at 673ec4c23087: data, evaluators, demo builders only). The ">= 300 items by LongProc's own generators" step is infeasible. I wrote no substitute. Pools stay countdown 8k 120 unused, travel 8k 239, path 2k 200.
6. **path_2k (exec_1 rows):** dense FP 0/5 correct, 4/5 capped at 3,072; hybrid FP 0/5, 3/5 capped; hybrid KV3 1/5, KV4 and KV2 0/5. Not usable as a screen cell at this cap (FP at floor); the post table lists all 8.
7. **NarrativeQA's official HELMET metric is a GPT-4 judge**; it is scored here with rougeL_f1.

### HELMET
- Source: github princeton-nlp/HELMET@aeadacc6593e (tarball sha256 118c98bc2b94088b...), data hf princeton-nlp/HELMET@dddb209d data.tar.gz (sha256 checked against the LFS id; 10 files kept; per-file sha256 in results/probes/helmet.json). Built with HELMET's own data.py at the official 32768 entries of configs/*_short.yaml, per-model truncation as model_utils.
- Changes from the official run: Llama-2 tokenizer from NousResearch/Llama-2-7b-hf (meta-llama is gated); RAG / re-rank 200 questions (every gold-depth variant) instead of 100; ICL / LongQA up to 600 items; chat tasks with enable_thinking=False and no system message; newline stop = any token containing a newline.
- Exclusions: none of E-0087..E-0098 used these items (no HELMET item files found there). The project's older 200-item HELMET verdict panel draws from the same files; **item-level overlap was not computed**.

### Pools
- LiveCodeBench: v5 (test5.jsonl) added to v6, split by contest. Release windows and counts are written by the manifest job (manifest.md header). v5 gold test: 20/20 gold programs score 1, 0 empty programs score above 0, kinds {'fn': 10, 'stdin': 10}.
- ZebraLogic widened to 4x4-6x6; counts per size and a 4x4 gold test are in the manifest header.

### Deviations
- Dense max-batch / long-input full runs were launched after the dense smoke **failed** (alloc OOM) and the code was fixed, without a repeat smoke. FP / KV3 / KV2 then completed.
- The HELMET probe smoke runs inside the -he jobs just before the full run; I did not inspect it first.
- Foreground waiting exceeded the 20-minute guide (about an hour).
- Max-batch search: B items = longest prompt first and last, short prompts between; step time from a second run at that B.
- Long-output cells are not re-run: exec_1 time at B 16, decode part rescaled by the measured step-time ratio.
- Failed or cancelled runs: x2-smoke-dense (OOM), x2-helmet (HF offline), x2-helmet2 (read-only cache), x2-helmet3 (too slow), x2-li-hybrid (search underestimated B), x2-li-dense-a100 (rc 1: KV4 only).
- Brief template defect again: the rules name experiments/E-0086 and include a stray exec_4 SealKV paragraph. I wrote only in E-0099 and ignored that paragraph.
- ZT / B200 not used. GPU time so far about 1.5 GPU-h of 8 (hybrid2 still running).

### Calls
- 2026-12-11/12 · exec_2 · files changed (all in E-0099): code/{tasks99.py (lcb v5, zebra 4-6), lcb99.py (reads v6 + v5, LCB_V)}; new code/{helmet99.py, manifest299.py, thr299.py, thr2.sh, he2.sh, post299.py}; report.md; jobs.jsonl; results/{logs, probes/thr2, probes/helmet.json, probes/sandbox/gold_lcb_v5.json, smoke/}. Nothing outside E-0099 in the project. Code hash now 205b0b469c178f2b3abbb943a3260358bc1cf819460a601ed36276fc1208a9ec.

### Cleanup
- Deleted: HELMET repo tarball; partial hybrid rows of the cancelled job; one scratch script.
- Left on purpose (under /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/): data/helmet_data (repo, 10 data files, pylib) and livecodebench test5.jsonl for the screen; items/; triton/ (used by queued jobs, delete after -post-h200); tmp_hf/ (HF cache of helmet4, which removes it when it finishes; delete if it is still there after the job).
- Left: ghost-cleanup logs /login2-data/leesangjun/out/actquant/cpu/ghost_x2_*.out and ghost_n2_*.out (a few bytes, jobs 1754445 / 1754481).
