status: done  (exec_3: pre-lock fixes only; no screen run; one open item: dense stored-V check, see "## exec_3")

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

<!-- exec_2 begin -->
## exec_2 tables (written by code/post299.py)

### Max batch (long input Tmax 40,960 dense / 65,536 hybrid; long output Tmax 34,816; 128 = search ceiling; packed dense comes in 32-row slices)
| model | GPU | arm | max B long-input | Tmax | peak GiB | s/step | max B long-output | peak GiB | s/step | s/step at ref B | li block s (16 items) | Tmax short=full tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | a100 | fp | 9 | 40960 | 75.2 | 0.244 | 13 | 77.5 | 0.048 | 13: 0.048 | 159.0 | 8/8 |
| dense | a100 | kv4 | 32 | 33280 | 66.6 | 0.186 | 32 | 69.3 | 0.029 | 16: 0.028 | 146.0 | 8/8 |
| dense | a100 | kv3 | 32 | 40960 | 63.7 | 0.268 | 32 | 55.0 | 0.03 | 16: 0.029 | 176.0 | 8/8 |
| dense | a100 | kv2 | 32 | 40960 | 52.5 | 0.195 | 64 | 63.4 | 0.057 | 16: 0.028 | 157.0 | 8/8 |
| dense | h200 | fp | - | - | - | - | - | - | - | - | - | - |
| dense | h200 | kv4 | - | - | - | - | - | - | - | - | - | - |
| dense | h200 | kv3 | - | - | - | - | - | - | - | - | - | - |
| dense | h200 | kv2 | - | - | - | - | - | - | - | - | - | - |
| hybrid | rtx | fp | 32 | 65536 | 89.0 | 0.127 | 64 | 79.2 | 0.058 | 16: 0.026 | 83.0 | 8/8 |
| hybrid | rtx | kv4 | 95 | 65536 | 83.4 | 0.203 | 128 | 52.2 | 0.219 | 16: 0.052 | 117.0 | 1/8 |
| hybrid | rtx | kv3 | 126 | 65536 | 89.0 | 0.666 | 128 | 43.7 | 0.393 | 16: 0.095 | 209.0 | 3/8 |
| hybrid | rtx | kv2 | 123 | 65536 | 73.0 | 0.254 | 128 | 35.2 | 0.206 | 16: 0.048 | 112.0 | 8/8 |

### Token identity across GPU types (dense; greedy)
| arm | 8 math items, B 8, full buffer: identical (first differing step per item) | long-input block rows identical (B differs) |
|---|---|---|
| fp | not available (FileNotFoundError) | - |
| kv4 | not available (FileNotFoundError) | - |
| kv3 | not available (FileNotFoundError) | - |
| kv2 | not available (FileNotFoundError) | - |

### Long-input and HELMET cells (greedy; n is small: descriptive)
| model | GPU | task | arm | n | score | hit cap | empty | tokens mean | margin med | entropy mean | prefill s/item | GPU-s/item at max B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | a100 | he_banking77 | fp | 2 | 0.5 | 0 | 0 | 4 | 8.00 | 0.097 | 1.94 | 2.03 |
| dense | a100 | he_banking77 | kv2 | 2 | 0.5 | 0 | 0 | 4 | 7.62 | 0.106 | 5.99 | 6.01 |
| dense | a100 | he_banking77 | kv3 | 2 | 0.5 | 0 | 0 | 4 | 6.75 | 0.096 | 6.61 | 6.64 |
| dense | a100 | he_banking77 | kv4 | 2 | 0.5 | 0 | 0 | 4 | 6.88 | 0.100 | 6.12 | 6.14 |
| dense | a100 | he_clinic150 | fp | 2 | 1.0 | 0 | 0 | 4 | 9.19 | 0.003 | 2.01 | 2.11 |
| dense | a100 | he_clinic150 | kv2 | 2 | 1.0 | 0 | 0 | 4 | 9.94 | 0.003 | 6.18 | 6.21 |
| dense | a100 | he_clinic150 | kv3 | 2 | 1.0 | 0 | 0 | 4 | 9.38 | 0.003 | 6.82 | 6.86 |
| dense | a100 | he_clinic150 | kv4 | 2 | 1.0 | 0 | 0 | 4 | 9.63 | 0.003 | 6.32 | 6.34 |
| dense | a100 | he_hotpotqa | fp | 4 | 0.75 | 0 | 0 | 3 | 8.62 | 0.285 | 1.79 | 1.86 |
| dense | a100 | he_hotpotqa | kv2 | 4 | 0.75 | 0 | 0 | 3 | 9.00 | 0.289 | 5.61 | 5.63 |
| dense | a100 | he_hotpotqa | kv3 | 4 | 0.75 | 0 | 0 | 3 | 9.00 | 0.279 | 6.19 | 6.21 |
| dense | a100 | he_hotpotqa | kv4 | 4 | 0.75 | 0 | 0 | 3 | 9.00 | 0.278 | 5.73 | 5.75 |
| dense | a100 | he_infbench_mc | fp | 5 | 0.6 | 0 | 0 | 2 | 7.88 | 0.060 | 2.06 | 2.11 |
| dense | a100 | he_infbench_mc | kv2 | 5 | 0.6 | 0 | 0 | 2 | 6.94 | 0.079 | 6.31 | 6.32 |
| dense | a100 | he_infbench_mc | kv3 | 5 | 0.6 | 0 | 0 | 2 | 7.00 | 0.077 | 6.95 | 6.97 |
| dense | a100 | he_infbench_mc | kv4 | 5 | 0.6 | 0 | 0 | 2 | 6.94 | 0.076 | 6.44 | 6.45 |
| dense | a100 | he_infbench_qa | fp | 5 | 0.73 | 0 | 0 | 4 | 12.94 | 0.059 | 2.02 | 2.12 |
| dense | a100 | he_infbench_qa | kv2 | 5 | 0.68 | 0 | 0 | 4 | 9.38 | 0.117 | 6.25 | 6.27 |
| dense | a100 | he_infbench_qa | kv3 | 5 | 0.73 | 0 | 0 | 4 | 12.19 | 0.054 | 6.89 | 6.92 |
| dense | a100 | he_infbench_qa | kv4 | 5 | 0.73 | 0 | 0 | 4 | 11.07 | 0.057 | 6.37 | 6.40 |
| dense | a100 | he_msmarco | fp | 6 | 0.39 | 6 | 0 | 200 | 8.38 | 0.116 | 2.08 | 7.49 |
| dense | a100 | he_msmarco | kv2 | 6 | 0.36 | 6 | 0 | 200 | 8.25 | 0.140 | 6.37 | 7.59 |
| dense | a100 | he_msmarco | kv3 | 6 | 0.35 | 3 | 0 | 145 | 7.75 | 0.161 | 7.03 | 8.24 |
| dense | a100 | he_msmarco | kv4 | 6 | 0.38 | 6 | 0 | 200 | 8.50 | 0.112 | 6.50 | 7.67 |
| dense | a100 | he_nq | fp | 4 | 1.0 | 0 | 0 | 5 | 9.43 | 0.336 | 2.13 | 2.27 |
| dense | a100 | he_nq | kv2 | 4 | 1.0 | 0 | 0 | 5 | 7.44 | 0.263 | 6.62 | 6.65 |
| dense | a100 | he_nq | kv3 | 4 | 1.0 | 0 | 0 | 5 | 9.43 | 0.259 | 7.43 | 7.48 |
| dense | a100 | he_nq | kv4 | 4 | 1.0 | 0 | 0 | 5 | 9.57 | 0.264 | 6.77 | 6.80 |
| dense | a100 | he_popqa | fp | 4 | 1.0 | 0 | 0 | 2 | 4.44 | 0.382 | 1.39 | 1.45 |
| dense | a100 | he_popqa | kv2 | 4 | 1.0 | 0 | 0 | 2 | 2.94 | 0.397 | 4.48 | 4.49 |
| dense | a100 | he_popqa | kv3 | 4 | 1.0 | 0 | 0 | 2 | 2.94 | 0.396 | 4.96 | 4.98 |
| dense | a100 | he_popqa | kv4 | 4 | 1.0 | 0 | 0 | 2 | 2.94 | 0.405 | 4.60 | 4.61 |
| dense | a100 | he_trec_coarse | fp | 2 | 1.0 | 0 | 0 | 3 | 7.87 | 0.017 | 1.75 | 1.83 |
| dense | a100 | he_trec_coarse | kv2 | 2 | 1.0 | 0 | 0 | 3 | 8.50 | 0.020 | 5.48 | 5.50 |
| dense | a100 | he_trec_coarse | kv3 | 2 | 1.0 | 0 | 0 | 3 | 8.38 | 0.014 | 6.08 | 6.10 |
| dense | a100 | he_trec_coarse | kv4 | 2 | 1.0 | 0 | 0 | 3 | 8.31 | 0.014 | 5.61 | 5.63 |
| dense | a100 | he_trec_fine | fp | 2 | 1.0 | 0 | 0 | 4 | 6.12 | 0.097 | 1.88 | 1.98 |
| dense | a100 | he_trec_fine | kv2 | 2 | 0.5 | 0 | 0 | 4 | 5.94 | 0.238 | 5.82 | 5.84 |
| dense | a100 | he_trec_fine | kv3 | 2 | 1.0 | 0 | 0 | 4 | 5.69 | 0.155 | 6.46 | 6.49 |
| dense | a100 | he_trec_fine | kv4 | 2 | 1.0 | 0 | 0 | 4 | 5.69 | 0.169 | 5.97 | 5.99 |
| dense | a100 | he_triviaqa | fp | 4 | 1.0 | 0 | 0 | 2 | 2.44 | 0.413 | 2.23 | 2.28 |
| dense | a100 | he_triviaqa | kv2 | 4 | 1.0 | 0 | 0 | 2 | 2.81 | 0.462 | 6.79 | 6.80 |
| dense | a100 | he_triviaqa | kv3 | 4 | 1.0 | 0 | 0 | 2 | 2.81 | 0.420 | 8.79 | 8.81 |
| dense | a100 | he_triviaqa | kv4 | 4 | 1.0 | 0 | 0 | 2 | 2.75 | 0.417 | 6.94 | 6.95 |
| dense | a100 | lbv2 | fp | 4 | 0.5 | 1 | 0 | 761 | 8.12 | 0.393 | 2.07 | 22.86 |
| dense | a100 | lbv2 | kv2 | 4 | 0.5 | 1 | 0 | 824 | 4.50 | 0.529 | 6.22 | 11.96 |
| dense | a100 | lbv2 | kv3 | 4 | 0.5 | 1 | 0 | 834 | 3.50 | 0.606 | 6.83 | 14.19 |
| dense | a100 | lbv2 | kv4 | 4 | 0.5 | 1 | 0 | 797 | 9.25 | 0.339 | 4.06 | 9.02 |
| dense | a100 | ru_cwe | fp | 3 | - | 0 | 0 | 77 | 11.50 | 0.353 | 2.39 | 4.48 |
| dense | a100 | ru_cwe | kv2 | 3 | - | 1 | 0 | 79 | 10.00 | 0.510 | 7.14 | 7.63 |
| dense | a100 | ru_cwe | kv3 | 3 | - | 0 | 0 | 79 | 9.88 | 0.536 | 7.80 | 8.46 |
| dense | a100 | ru_cwe | kv4 | 3 | - | 1 | 0 | 95 | 9.57 | 0.545 | 7.14 | 7.69 |
| dense | a100 | ru_mk3 | fp | 3 | - | 0 | 0 | 36 | 23.00 | 0.027 | 2.40 | 3.36 |
| dense | a100 | ru_mk3 | kv2 | 3 | - | 0 | 0 | 36 | 21.88 | 0.042 | 7.15 | 7.37 |
| dense | a100 | ru_mk3 | kv3 | 3 | - | 0 | 0 | 36 | 23.00 | 0.040 | 7.85 | 8.15 |
| dense | a100 | ru_mk3 | kv4 | 3 | - | 0 | 0 | 36 | 22.75 | 0.036 | 7.13 | 7.34 |
| dense | a100 | ru_qa2 | fp | 3 | - | 0 | 0 | 9 | 10.50 | 0.116 | 2.25 | 2.50 |
| dense | a100 | ru_qa2 | kv2 | 3 | - | 0 | 0 | 12 | 9.19 | 0.180 | 6.77 | 6.85 |
| dense | a100 | ru_qa2 | kv3 | 3 | - | 0 | 0 | 11 | 9.88 | 0.143 | 7.42 | 7.51 |
| dense | a100 | ru_qa2 | kv4 | 3 | - | 0 | 0 | 12 | 10.19 | 0.159 | 6.79 | 6.86 |
| dense | a100 | ru_vt | fp | 3 | - | 0 | 0 | 17 | 17.44 | 0.044 | 2.42 | 2.89 |
| dense | a100 | ru_vt | kv2 | 3 | - | 0 | 0 | 17 | 14.44 | 0.078 | 7.20 | 7.31 |
| dense | a100 | ru_vt | kv3 | 3 | - | 0 | 0 | 17 | 15.00 | 0.054 | 7.87 | 8.01 |
| dense | a100 | ru_vt | kv4 | 3 | - | 0 | 0 | 17 | 14.88 | 0.054 | 7.20 | 7.30 |
| hybrid | rtx | he_banking77 | fp | 2 | 0.5 | 0 | 0 | 4 | 2.44 | 0.899 | 2.80 | 2.81 |
| hybrid | rtx | he_banking77 | kv2 | 2 | 0.5 | 0 | 0 | 3 | 3.19 | 0.715 | 2.88 | 2.88 |
| hybrid | rtx | he_banking77 | kv3 | 2 | 0.5 | 0 | 0 | 3 | 2.81 | 0.773 | 2.86 | 2.87 |
| hybrid | rtx | he_banking77 | kv4 | 2 | 0.5 | 0 | 0 | 3 | 2.75 | 0.783 | 2.87 | 2.88 |
| hybrid | rtx | he_clinic150 | fp | 2 | 0.5 | 0 | 0 | 4 | 4.38 | 0.649 | 2.75 | 2.77 |
| hybrid | rtx | he_clinic150 | kv2 | 2 | 0.5 | 0 | 0 | 4 | 5.62 | 0.867 | 2.83 | 2.84 |
| hybrid | rtx | he_clinic150 | kv3 | 2 | 0.5 | 0 | 0 | 10 | 6.00 | 0.463 | 2.81 | 2.87 |
| hybrid | rtx | he_clinic150 | kv4 | 2 | 0.5 | 0 | 0 | 10 | 6.00 | 0.474 | 2.82 | 2.85 |
| hybrid | rtx | he_hotpotqa | fp | 4 | 0.75 | 0 | 0 | 3 | 2.38 | 0.687 | 2.58 | 2.59 |
| hybrid | rtx | he_hotpotqa | kv2 | 4 | 0.75 | 0 | 0 | 3 | 3.50 | 0.579 | 2.64 | 2.65 |
| hybrid | rtx | he_hotpotqa | kv3 | 4 | 0.75 | 0 | 0 | 3 | 3.50 | 0.624 | 2.63 | 2.64 |
| hybrid | rtx | he_hotpotqa | kv4 | 4 | 0.75 | 0 | 0 | 3 | 3.50 | 0.613 | 2.65 | 2.66 |
| hybrid | rtx | he_infbench_mc | fp | 5 | 0.6 | 0 | 0 | 2 | 5.06 | 0.237 | 2.85 | 2.86 |
| hybrid | rtx | he_infbench_mc | kv2 | 5 | 0.4 | 0 | 0 | 2 | 4.88 | 0.357 | 2.90 | 2.90 |
| hybrid | rtx | he_infbench_mc | kv3 | 5 | 0.4 | 0 | 0 | 2 | 5.00 | 0.356 | 2.89 | 2.90 |
| hybrid | rtx | he_infbench_mc | kv4 | 5 | 0.4 | 0 | 0 | 2 | 5.06 | 0.354 | 2.89 | 2.90 |
| hybrid | rtx | he_infbench_qa | fp | 5 | 0.73 | 0 | 0 | 4 | 5.69 | 0.214 | 2.83 | 2.84 |
| hybrid | rtx | he_infbench_qa | kv2 | 5 | 0.73 | 0 | 0 | 4 | 5.75 | 0.250 | 2.88 | 2.88 |
| hybrid | rtx | he_infbench_qa | kv3 | 5 | 0.73 | 0 | 0 | 4 | 6.00 | 0.222 | 2.87 | 2.89 |
| hybrid | rtx | he_infbench_qa | kv4 | 5 | 0.73 | 0 | 0 | 4 | 6.00 | 0.219 | 2.87 | 2.88 |
| hybrid | rtx | he_msmarco | fp | 6 | 0.47 | 2 | 0 | 126 | 4.88 | 0.427 | 2.85 | 3.36 |
| hybrid | rtx | he_msmarco | kv2 | 6 | 0.53 | 2 | 0 | 126 | 4.25 | 0.485 | 2.93 | 3.19 |
| hybrid | rtx | he_msmarco | kv3 | 6 | 0.5 | 3 | 0 | 161 | 4.50 | 0.454 | 2.91 | 3.76 |
| hybrid | rtx | he_msmarco | kv4 | 6 | 0.51 | 2 | 0 | 134 | 4.38 | 0.418 | 2.92 | 3.21 |
| hybrid | rtx | he_nq | fp | 4 | 0.25 | 0 | 3 | 2 | 1.06 | 1.962 | 2.89 | 2.90 |
| hybrid | rtx | he_nq | kv2 | 4 | 0.25 | 0 | 0 | 6 | 6.06 | 0.897 | 2.97 | 2.98 |
| hybrid | rtx | he_nq | kv3 | 4 | 0.25 | 0 | 0 | 6 | 6.38 | 0.922 | 2.95 | 2.98 |
| hybrid | rtx | he_nq | kv4 | 4 | 0.25 | 0 | 0 | 6 | 6.19 | 0.928 | 2.97 | 2.99 |
| hybrid | rtx | he_popqa | fp | 4 | 1.0 | 0 | 0 | 2 | 1.25 | 1.789 | 2.06 | 2.07 |
| hybrid | rtx | he_popqa | kv2 | 4 | 0.75 | 0 | 0 | 2 | 0.66 | 2.177 | 2.11 | 2.12 |
| hybrid | rtx | he_popqa | kv3 | 4 | 0.75 | 0 | 0 | 2 | 0.72 | 2.205 | 2.10 | 2.11 |
| hybrid | rtx | he_popqa | kv4 | 4 | 0.75 | 0 | 0 | 2 | 0.66 | 2.227 | 2.12 | 2.12 |
| hybrid | rtx | he_trec_coarse | fp | 2 | 1.0 | 0 | 0 | 3 | 8.12 | 0.016 | 2.63 | 2.64 |
| hybrid | rtx | he_trec_coarse | kv2 | 2 | 1.0 | 0 | 0 | 3 | 7.62 | 0.012 | 2.70 | 2.71 |
| hybrid | rtx | he_trec_coarse | kv3 | 2 | 1.0 | 0 | 0 | 3 | 7.68 | 0.018 | 2.68 | 2.70 |
| hybrid | rtx | he_trec_coarse | kv4 | 2 | 1.0 | 0 | 0 | 3 | 7.68 | 0.016 | 2.69 | 2.70 |
| hybrid | rtx | he_trec_fine | fp | 2 | 1.0 | 0 | 0 | 4 | 5.94 | 0.038 | 2.77 | 2.79 |
| hybrid | rtx | he_trec_fine | kv2 | 2 | 1.0 | 0 | 0 | 4 | 5.88 | 0.049 | 2.85 | 2.86 |
| hybrid | rtx | he_trec_fine | kv3 | 2 | 1.0 | 0 | 0 | 4 | 5.38 | 0.062 | 2.83 | 2.85 |
| hybrid | rtx | he_trec_fine | kv4 | 2 | 1.0 | 0 | 0 | 4 | 5.38 | 0.059 | 2.84 | 2.85 |
| hybrid | rtx | he_triviaqa | fp | 4 | 1.0 | 0 | 0 | 2 | 0.81 | 1.675 | 2.96 | 2.96 |
| hybrid | rtx | he_triviaqa | kv2 | 4 | 1.0 | 0 | 0 | 2 | 0.94 | 1.607 | 3.03 | 3.03 |
| hybrid | rtx | he_triviaqa | kv3 | 4 | 1.0 | 0 | 0 | 2 | 0.94 | 1.681 | 3.01 | 3.02 |
| hybrid | rtx | he_triviaqa | kv4 | 4 | 1.0 | 0 | 0 | 2 | 1.00 | 1.696 | 3.04 | 3.04 |
| hybrid | rtx | lbv2 | fp | 4 | 0.25 | 2 | 0 | 804 | 5.25 | 0.439 | 3.36 | 6.65 |
| hybrid | rtx | lbv2 | kv2 | 4 | 0.25 | 2 | 0 | 779 | 5.00 | 0.493 | 3.45 | 5.19 |
| hybrid | rtx | lbv2 | kv3 | 4 | 0.25 | 1 | 0 | 717 | 4.88 | 0.478 | 3.46 | 7.69 |
| hybrid | rtx | lbv2 | kv4 | 4 | 0.25 | 2 | 0 | 801 | 4.88 | 0.463 | 3.40 | 5.77 |
| hybrid | rtx | ru_cwe | fp | 3 | - | 0 | 0 | 44 | 9.50 | 0.477 | 3.14 | 3.32 |
| hybrid | rtx | ru_cwe | kv2 | 3 | - | 0 | 0 | 44 | 9.38 | 0.549 | 3.23 | 3.32 |
| hybrid | rtx | ru_cwe | kv3 | 3 | - | 0 | 0 | 44 | 8.88 | 0.523 | 3.24 | 3.48 |
| hybrid | rtx | ru_cwe | kv4 | 3 | - | 0 | 0 | 44 | 9.12 | 0.507 | 3.18 | 3.27 |
| hybrid | rtx | ru_mk3 | fp | 3 | - | 0 | 0 | 37 | 14.25 | 0.022 | 3.02 | 3.17 |
| hybrid | rtx | ru_mk3 | kv2 | 3 | - | 0 | 0 | 37 | 12.82 | 0.024 | 3.10 | 3.18 |
| hybrid | rtx | ru_mk3 | kv3 | 3 | - | 0 | 0 | 37 | 13.38 | 0.029 | 3.11 | 3.31 |
| hybrid | rtx | ru_mk3 | kv4 | 3 | - | 0 | 0 | 37 | 13.41 | 0.027 | 3.06 | 3.13 |
| hybrid | rtx | ru_qa2 | fp | 3 | - | 0 | 0 | 7 | 4.31 | 0.482 | 3.05 | 3.08 |
| hybrid | rtx | ru_qa2 | kv2 | 3 | - | 1 | 0 | 14 | 3.25 | 0.644 | 3.14 | 3.17 |
| hybrid | rtx | ru_qa2 | kv3 | 3 | - | 1 | 0 | 14 | 2.62 | 0.773 | 3.15 | 3.22 |
| hybrid | rtx | ru_qa2 | kv4 | 3 | - | 1 | 0 | 14 | 3.75 | 0.541 | 3.09 | 3.12 |
| hybrid | rtx | ru_vt | fp | 3 | - | 0 | 0 | 17 | 11.53 | 0.057 | 3.16 | 3.23 |
| hybrid | rtx | ru_vt | kv2 | 3 | - | 0 | 0 | 17 | 10.50 | 0.078 | 3.25 | 3.29 |
| hybrid | rtx | ru_vt | kv3 | 3 | - | 0 | 0 | 17 | 11.00 | 0.055 | 3.27 | 3.35 |
| hybrid | rtx | ru_vt | kv4 | 3 | - | 0 | 0 | 17 | 11.19 | 0.056 | 3.20 | 3.24 |

### Long-output cells (exec_1 lengths and step times at B 16, decode part multiplied by the max-batch factor measured here; "to 32768" = capped thinking items run to the cap)
| model | task | arm | FP/arm capped (exec_1) | GPU-s/item | GPU-s/item to 32768 |
|---|---|---|---|---|---|
| dense | math | fp | 1/6 | 29.5 | 47.4 |
| dense | math | kv4 | 1/6 | 7.5 | 12.0 |
| dense | math | kv3 | 1/6 | 7.6 | 12.4 |
| dense | math | kv2 | 2/6 | 7.2 | 15.7 |
| dense | lcb | fp | 5/5 | 48.9 | 156.4 |
| dense | lcb | kv4 | 4/5 | 11.2 | 32.7 |
| dense | lcb | kv3 | 4/5 | 13.2 | 36.3 |
| dense | lcb | kv2 | 4/5 | 10.6 | 31.1 |
| dense | zebra | fp | 4/5 | 46.0 | 132.0 |
| dense | zebra | kv4 | 4/5 | 11.8 | 33.3 |
| dense | zebra | kv3 | 5/5 | 13.5 | 42.3 |
| dense | zebra | kv2 | 5/5 | 12.0 | 37.6 |
| dense | countdown_8k | fp | 2/6 | 55.2 | 55.2 |
| dense | countdown_8k | kv4 | 5/6 | 14.6 | 14.6 |
| dense | countdown_8k | kv3 | 3/6 | 16.6 | 16.6 |
| dense | countdown_8k | kv2 | 5/6 | 13.6 | 13.6 |
| dense | travel_8k | fp | 0/5 | 19.1 | 19.1 |
| dense | travel_8k | kv4 | 1/5 | 6.6 | 6.6 |
| dense | travel_8k | kv3 | 0/5 | 6.7 | 6.7 |
| dense | travel_8k | kv2 | 1/5 | 7.3 | 7.3 |
| dense | path_2k | fp | 4/5 | 19.7 | 19.7 |
| dense | path_2k | kv4 | 1/5 | 2.4 | 2.4 |
| dense | path_2k | kv3 | 2/5 | 3.8 | 3.8 |
| dense | path_2k | kv2 | 5/5 | 5.6 | 5.6 |
| hybrid | math | fp | 3/6 | 12.9 | 28.4 |
| hybrid | math | kv4 | 4/6 | 18.4 | 48.9 |
| hybrid | math | kv3 | 4/6 | 19.0 | 50.8 |
| hybrid | math | kv2 | 5/6 | 17.2 | 53.7 |
| hybrid | lcb | fp | 5/5 | 14.2 | 45.2 |
| hybrid | lcb | kv4 | 4/5 | 19.2 | 55.9 |
| hybrid | lcb | kv3 | 5/5 | 21.8 | 69.5 |
| hybrid | lcb | kv2 | 4/5 | 19.7 | 54.8 |
| hybrid | zebra | fp | 4/5 | 13.9 | 38.8 |
| hybrid | zebra | kv4 | 4/5 | 20.8 | 57.4 |
| hybrid | zebra | kv3 | 4/5 | 21.8 | 60.0 |
| hybrid | zebra | kv2 | 5/5 | 20.0 | 63.9 |
| hybrid | countdown_8k | fp | 2/6 | 7.4 | 7.4 |
| hybrid | countdown_8k | kv4 | 4/6 | 10.5 | 10.5 |
| hybrid | countdown_8k | kv3 | 4/6 | 18.1 | 18.1 |
| hybrid | countdown_8k | kv2 | 6/6 | 13.9 | 13.9 |
| hybrid | travel_8k | fp | 4/5 | 10.4 | 10.4 |
| hybrid | travel_8k | kv4 | 4/5 | 12.6 | 12.6 |
| hybrid | travel_8k | kv3 | 3/5 | 16.1 | 16.1 |
| hybrid | travel_8k | kv2 | 4/5 | 12.2 | 12.2 |
| hybrid | path_2k | fp | 3/5 | 3.9 | 3.9 |
| hybrid | path_2k | kv4 | 2/5 | 4.3 | 4.3 |
| hybrid | path_2k | kv3 | 2/5 | 5.4 | 5.4 |
| hybrid | path_2k | kv2 | 3/5 | 3.9 | 3.9 |

### Screen price per cell (4 arms; dense on A100-80GB, hybrid on RTXPro6000)
| model | task | screen pool | GPU-s/item (4 arms) | to 32768 | GPU-h at n=100 or pool | to 32768 | arms not priced |
|---|---|---|---|---|---|---|---|
| dense | math | 200 | 51.8 | 87.5 | 1.44 | 2.43 | - |
| dense | lcb | 114 | 84.0 | 256.4 | 2.33 | 7.12 | - |
| dense | zebra | 120 | 83.3 | 245.1 | 2.31 | 6.81 | - |
| dense | countdown_8k | 40 | 99.9 | 99.9 | 1.11 | 1.11 | - |
| dense | travel_8k | 79 | 39.7 | 39.7 | 0.87 | 0.87 | - |
| dense | path_2k | 66 | 31.6 | 31.6 | 0.58 | 0.58 | - |
| dense | lbv2 | 34 | 58.0 | 58.0 | 0.55 | 0.55 | - |
| dense | ru_mk3 | 100 | 26.2 | 26.2 | 0.73 | 0.73 | - |
| dense | ru_vt | 100 | 25.5 | 25.5 | 0.71 | 0.71 | - |
| dense | ru_cwe | 100 | 28.3 | 28.3 | 0.78 | 0.78 | - |
| dense | ru_qa2 | 100 | 23.7 | 23.7 | 0.66 | 0.66 | - |
| dense | he_nq | 198 | 23.2 | 23.2 | 0.64 | 0.64 | - |
| dense | he_triviaqa | 198 | 24.8 | 24.8 | 0.69 | 0.69 | - |
| dense | he_hotpotqa | 198 | 19.4 | 19.4 | 0.54 | 0.54 | - |
| dense | he_popqa | 198 | 15.5 | 15.5 | 0.43 | 0.43 | - |
| dense | he_msmarco | 39 | 31.0 | 31.0 | 0.34 | 0.34 | - |
| dense | he_trec_coarse | 166 | 19.1 | 19.1 | 0.53 | 0.53 | - |
| dense | he_trec_fine | 166 | 20.3 | 20.3 | 0.56 | 0.56 | - |
| dense | he_banking77 | 200 | 20.8 | 20.8 | 0.58 | 0.58 | - |
| dense | he_clinic150 | 200 | 21.5 | 21.5 | 0.60 | 0.60 | - |
| dense | he_infbench_qa | 115 | 21.7 | 21.7 | 0.60 | 0.60 | - |
| dense | he_infbench_mc | 76 | 21.8 | 21.8 | 0.46 | 0.46 | - |
| hybrid | math | 200 | 67.4 | 181.8 | 1.87 | 5.05 | - |
| hybrid | lcb | 114 | 74.9 | 225.4 | 2.08 | 6.26 | - |
| hybrid | zebra | 120 | 76.5 | 220.1 | 2.13 | 6.11 | - |
| hybrid | countdown_8k | 40 | 49.8 | 49.8 | 0.55 | 0.55 | - |
| hybrid | travel_8k | 79 | 51.3 | 51.3 | 1.13 | 1.13 | - |
| hybrid | path_2k | 66 | 17.5 | 17.5 | 0.32 | 0.32 | - |
| hybrid | lbv2 | 53 | 25.3 | 25.3 | 0.37 | 0.37 | - |
| hybrid | ru_mk3 | 100 | 12.8 | 12.8 | 0.36 | 0.36 | - |
| hybrid | ru_vt | 100 | 13.1 | 13.1 | 0.36 | 0.36 | - |
| hybrid | ru_cwe | 100 | 13.4 | 13.4 | 0.37 | 0.37 | - |
| hybrid | ru_qa2 | 100 | 12.6 | 12.6 | 0.35 | 0.35 | - |
| hybrid | he_nq | 198 | 11.9 | 11.9 | 0.33 | 0.33 | - |
| hybrid | he_triviaqa | 198 | 12.1 | 12.1 | 0.34 | 0.34 | - |
| hybrid | he_hotpotqa | 198 | 10.5 | 10.5 | 0.29 | 0.29 | - |
| hybrid | he_popqa | 198 | 8.4 | 8.4 | 0.23 | 0.23 | - |
| hybrid | he_msmarco | 39 | 13.5 | 13.5 | 0.15 | 0.15 | - |
| hybrid | he_trec_coarse | 166 | 10.7 | 10.7 | 0.30 | 0.30 | - |
| hybrid | he_trec_fine | 166 | 11.4 | 11.4 | 0.32 | 0.32 | - |
| hybrid | he_banking77 | 200 | 11.4 | 11.4 | 0.32 | 0.32 | - |
| hybrid | he_clinic150 | 200 | 11.3 | 11.3 | 0.31 | 0.31 | - |
| hybrid | he_infbench_qa | 115 | 11.5 | 11.5 | 0.32 | 0.32 | - |
| hybrid | he_infbench_mc | 76 | 11.6 | 11.6 | 0.24 | 0.24 | - |

### Largest common n_screen (each cell min(n, pool)) with <= 50 GPU-h, both models
- all cells, probe lengths: n = 200 (42.4 GPU-h); n=50: 17.7; n=100: 31.1; full screen pools: 42.4. Incomplete cells (priced low): []
- all cells, capped thinking to 32768: n = 94 (49.9 GPU-h); n=50: 28.5; n=100: 52.7; full screen pools: 71.2. Incomplete cells (priced low): []
- without path_2k, probe lengths: n = 200 (41.5 GPU-h); n=50: 17.0; n=100: 30.2; full screen pools: 41.5. Incomplete cells (priced low): []
- without path_2k, capped thinking to 32768: n = 96 (50.0 GPU-h); n=50: 27.8; n=100: 51.8; full screen pools: 70.3. Incomplete cells (priced low): []

### path_2k usability (exec_1 rows)
| model | arm | n | score | hit the 3,072 cap |
|---|---|---|---|---|
| dense | fp | 5 | 0.00 | 4/5 |
| dense | kv2 | 5 | 0.00 | 5/5 |
| dense | kv3 | 5 | 0.00 | 2/5 |
| dense | kv4 | 5 | 0.00 | 1/5 |
| hybrid | fp | 5 | 0.00 | 3/5 |
| hybrid | kv2 | 5 | 0.00 | 3/5 |
| hybrid | kv3 | 5 | 0.20 | 2/5 |
| hybrid | kv4 | 5 | 0.00 | 2/5 |

### Examples (per model / arm: one scored 1, one scored 0)
- dense fp he_triviaqa score 1: out ' Switzerland\n'; gold "['Confederaziun Svizra', 'switzerland', 'environmental integ"; first margin 4.12, first entropy 0.115, 2 tok
- dense fp he_hotpotqa score 0: out ' Liverpool\n'; gold "['England']"; first margin 7.0, first entropy 0.018, 2 tok
- dense kv4 he_popqa score 1: out ' Lithuania\n\n'; gold "['Lithuania', 'Republic of Lithuania', 'Lietuva', '🇱🇹', 'LTU"; first margin 5.25, first entropy 0.089, 2 tok
- dense kv4 he_hotpotqa score 0: out ' Liverpool\n'; gold "['England']"; first margin 6.62, first entropy 0.018, 2 tok
- dense kv3 he_popqa score 1: out ' Lithuania\n\n'; gold "['Lithuania', 'Republic of Lithuania', 'Lietuva', '🇱🇹', 'LTU"; first margin 5.25, first entropy 0.089, 2 tok
- dense kv3 he_hotpotqa score 0: out ' Liverpool\n'; gold "['England']"; first margin 6.62, first entropy 0.018, 2 tok
- dense kv2 he_popqa score 1: out ' Lithuania\n\n'; gold "['Lithuania', 'Republic of Lithuania', 'Lietuva', '🇱🇹', 'LTU"; first margin 5.25, first entropy 0.089, 2 tok
- dense kv2 he_hotpotqa score 0: out ' Liverpool\n'; gold "['England']"; first margin 6.62, first entropy 0.018, 2 tok
- hybrid fp he_triviaqa score 1: out ' Switzerland\n\n'; gold "['Confederaziun Svizra', 'switzerland', 'environmental integ"; first margin 0.0, first entropy 2.219, 2 tok
- hybrid fp he_nq score 0: out '\n\n'; gold "['Chandan Shetty', 'rapper Chandan Shetty']"; first margin 0.06, first entropy 3.496, 1 tok
- hybrid kv4 he_triviaqa score 1: out ' Switzerland\n\n'; gold "['Confederaziun Svizra', 'switzerland', 'environmental integ"; first margin 0.75, first entropy 2.113, 2 tok
- hybrid kv4 he_hotpotqa score 0: out ' Liverpool\n\n'; gold "['England']"; first margin 2.12, first entropy 1.495, 2 tok
- hybrid kv3 he_triviaqa score 1: out ' Switzerland\n\n'; gold "['Confederaziun Svizra', 'switzerland', 'environmental integ"; first margin 0.75, first entropy 2.113, 2 tok
- hybrid kv3 he_hotpotqa score 0: out ' Liverpool\n\n'; gold "['England']"; first margin 2.12, first entropy 1.495, 2 tok
- hybrid kv2 he_triviaqa score 1: out ' Switzerland\n\n'; gold "['Confederaziun Svizra', 'switzerland', 'environmental integ"; first margin 0.75, first entropy 2.113, 2 tok
- hybrid kv2 he_hotpotqa score 0: out ' Liverpool\n\n'; gold "['England']"; first margin 2.12, first entropy 1.495, 2 tok

Rows scored: 448; scoring errors: 96 [('dense', 'fp', 'ru_vt|32k|s99099|256', 'ImportError("cannot import name \'get_tokenizer\' from \'data\' (/SSD/actquant_rloop/E-0099/data/helmet_data/repo/data.py)")'), ('dense', 'fp', 'ru_vt|32k|s99099|61', 'ImportError("cannot import name \'get_tokenizer\' from \'data\' (/SSD/actquant_rloop/E-0099/data/helmet_data/repo/data.py)")'), ('dense', 'fp', 'ru_vt|32k|s99099|153', 'ImportError("cannot import name \'get_tokenizer\' from \'data\' (/SSD/actquant_rloop/E-0099/data/helmet_data/repo/data.py)")')]

### HELMET data (results/probes/helmet.json) and gold test (HELMET post_process; 20 items: gold / empty / first half of gold)
| cell | config | metric | built | docs | truncated to 32K | prompt med / max | gold / empty / half |
|---|---|---|---|---|---|---|---|
| dense|he_nq | kilt_nq | substring_exact_match | 1200 | 200 | 18 | 28222 / 32749 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_nq | kilt_nq | substring_exact_match | 1200 | 200 | 18 | 28500 / 32748 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| dense|he_triviaqa | kilt_triviaqa | substring_exact_match | 1200 | 200 | 6 | 28571 / 32748 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_triviaqa | kilt_triviaqa | substring_exact_match | 1200 | 200 | 12 | 28849 / 32748 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| dense|he_hotpotqa | kilt_hotpotqa | substring_exact_match | 600 | 200 | 15 | 28287 / 32749 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_hotpotqa | kilt_hotpotqa | substring_exact_match | 600 | 200 | 12 | 28603 / 32748 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| dense|he_popqa | kilt_popqa_3 | substring_exact_match | 882 | 147 | 6 | 25244 / 32748 | {'gold': 1.0, 'empty': 0.0, 'half': 0.3} |
| hybrid|he_popqa | kilt_popqa_3 | substring_exact_match | 882 | 147 | 6 | 25457 / 32748 | {'gold': 1.0, 'empty': 0.0, 'half': 0.3} |
| dense|he_msmarco | msmarco_rerank_psg | NDCG@10 | 123 | 41 | 0 | 27413 / 32555 | {'gold': 1.0, 'empty': 0.0, 'half': 1.0} |
| hybrid|he_msmarco | msmarco_rerank_psg | NDCG@10 | 123 | 41 | 1 | 27622 / 32568 | {'gold': 1.0, 'empty': 0.0, 'half': 1.0} |
| dense|he_trec_coarse | icl_trec_coarse_1600shot_balance | exact_match | 500 | 500 | 0 | 25985 / 26370 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_trec_coarse | icl_trec_coarse_1600shot_balance | exact_match | 500 | 500 | 0 | 27533 / 27913 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| dense|he_trec_fine | icl_trec_fine_1600shot_balance | exact_match | 500 | 500 | 0 | 27473 / 27818 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_trec_fine | icl_trec_fine_1600shot_balance | exact_match | 500 | 500 | 0 | 29035 / 29378 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| dense|he_banking77 | icl_banking77_1450shot_balance | exact_match | 600 | 600 | 0 | 27857 / 28822 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_banking77 | icl_banking77_1450shot_balance | exact_match | 600 | 600 | 0 | 29106 / 30075 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| dense|he_clinic150 | icl_clinic150_1750shot_balance | exact_match | 600 | 600 | 0 | 28765 / 29041 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| hybrid|he_clinic150 | icl_clinic150_1750shot_balance | exact_match | 600 | 600 | 0 | 28741 / 29025 | {'gold': 1.0, 'empty': 0.0, 'half': 0.0} |
| error|nlu | ERROR DatasetNotFoundError("Dataset 'xingkunliuxtracta/nlu_evaluation_data' doesn't exist on the Hub or ca |
| error|narrativeqa | ERROR HfUriError("Invalid HF URI 'hf://datasets/narrativeqa@2e643e7363944af1c33a652d1c87320d0871c4e4/.hugg |
| dense|he_infbench_qa | infbench_qa_eng_32558 | rougeL_f1 | 351 | 69 | 0 | 29113 / 30635 | {'gold': 1.0, 'empty': 0.0, 'half': 0.280530303030303} |
| hybrid|he_infbench_qa | infbench_qa_eng_32558 | rougeL_f1 | 351 | 69 | 0 | 29433 / 30774 | {'gold': 1.0, 'empty': 0.0, 'half': 0.280530303030303} |
| dense|he_infbench_mc | infbench_choice_eng_32558 | exact_match | 229 | 58 | 0 | 29193 / 30740 | {'gold': 1.0, 'empty': 0.2, 'half': 0.0} |
| hybrid|he_infbench_mc | infbench_choice_eng_32558 | exact_match | 229 | 58 | 0 | 29527 / 30883 | {'gold': 1.0, 'empty': 0.2, 'half': 0.0} |

Pools (manifest.md): {"lcb_v6": {"n": 175, "first": "2025-01-04", "last": "2025-04-06"}, "lcb_v5": {"n": 167, "first": "2024-09-22", "last": "2025-01-04"}, "zebra_by_size": {"4*4": 40, "4*5": 40, "4*6": 40, "5*4": 40, "5*5": 40, "5*6": 40, "6*4": 40, "6*5": 40, "6*6": 40}, "zebra_gold": {"gold": 1.0, "empty": 0.0}}
<!-- exec_2 end -->

LOCKED-FOR-LAUNCH (PI 12-12 04:4x, D-074): when exec_3's fixes pass (LongBench v2 two-call counts, scorer gold tests,
Tmax-fix sanity), launch the screen immediately (long-input cells first) on Slurm (dense) and gs15 / RTXPro6000 (hybrid).
- PI 12-12 04:5x (D-076): the LOCKED-FOR-LAUNCH note above is WITHDRAWN: E-0099 runs only when E-0100 needs it. exec_3's
  fixes are kept; no screen launch.


## exec_3 (2026-12-12): LongBench v2 two-call eligibility, RULER / HELMET scorers, Tmax fix + sanity. No screen run, no launch.sh / finalize.sh (not asked for in this call).
Code hash after the call: `f099333535d1ae88`. smoke.md: results/smoke/smoke.md. Jobs (jobs.jsonl): E-0099-x3-manifest, -gold, -gold2 (CPU); -smoke-dense, -smoke-dense2, -smoke-hybrid, -san-dense, -san-hybrid, -store-dense, -store-dense2, -limit-dense, -limit-hybrid (GPU; about 2 GPU-h in total).
The brief and the generic rules name `experiments/E-0086` (a finished experiment) and carry a stray "exec_4 SealKV" paragraph; I wrote only in E-0099 and ignored it.

### 1. LongBench v2 under the official two-call template (review_2)
Rule applied before the document split (code/manifest399.py, job E-0099-x3-manifest; rows rewritten in results/probes/manifest.{json,md}, previous copies in /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/manifest.pre_exec3.*): items with >= 16,384 template tokens; call 1 = official 0shot_cot prompt + 1,024 reasoning tokens; call 2 = official 0shot_cot_ans prompt (question + choices + a 1,024-token reasoning, **document omitted by the template**) + 128 answer tokens; each call is its own sequence and must fit the model's context (dense 40,960; hybrid 65,536). headroom = limit - max(n1 + 1,024, n2 + 1,024 + 128). Split re-drawn by document (seed 99099, screen = documents up to 1/3 of the items, judge = the rest).

| model | limit | items >= 16K | eligible | screen items / docs | judge items / docs | judge / screen | min headroom (call 1 / call 2) | longest call-2 prompt (with 1,024-token reasoning) | exec_2 manifest: eligible / screen / judge |
|---|---|---|---|---|---|---|---|---|---|
| dense | 40,960 | 280 | 104 | 34 / 33 | 70 / 70 | 2.06 | 9 (screen, n1 39,927) / 38,887 | 1,945 | 104 / 34 / 70 |
| hybrid | 65,536 | 285 | 159 | 53 / 53 | 106 / 105 | 2.00 | 6 (judge, n1 64,506) / 63,455 | 1,953 | 159 / 53 / 106 |

- **The eligible sets and the splits did not change** (0 ids dropped, 0 added, same documents per split): the second call has no document, so it needs at most 1,953 tokens of context, and call 1 already carried the 1,024 reservation in exec_2. min headroom is nonnegative for both models (verified in the script).
- The reviewer's number comes from adding both reservations to the call-1 prompt (n1 + 1,152). Under that single-sequence arithmetic one item per model would be dropped (dense: lbv2|66ec5af0821e116aacb1ce41, screen, 39,927; hybrid: lbv2|66ec1aef821e116aacb1aa1a, judge, 64,506): 103 and 158 eligible. The official harness does not run that way; if the PI wants the stricter rule the dense screen is 33 items.
- Dense items that also fit the measured A100 KV4 buffer (Tmax 33,280): 89 eligible, 26 of the 34 screen items. The H200 KV4 fit is still unmeasured (jobs E-0099-x2-li-dense-h200 and -post-h200 are still queued); the dense LongBench v2 cell therefore needs H200 for the 8 screen items above 32,256 tokens.
- Limit test (results/sanity3/*.limit.json): the longest eligible item of each model ran both calls at Tmax = limit (headroom 9 / 6 tokens), 1,024 reasoning tokens (cap hit) and the 128-token answer call at buffer 4,096: dense fp and kv2 (A100), hybrid kv2 and kv4 (RTXPro6000); all four extracted answer C = gold C. Peak memory dense kv2 52.7 GiB, fp 30.4; hybrid kv2 30.6, kv4 38.6.

### 2. Scorers
- RULER ImportError: `common_utils` does `from data import get_tokenizer`; the HELMET repo's `data.py` (same module name, loaded by helmet99 / the he jobs) shadowed search_tf5/utils/data.py. Fixed in code/tasks99.py (`ruler_common()`: imports common_utils once with the RULER `data` bound, restores `data` afterwards; used by `score` and `load`). The 96 exec_2 rows (8 groups x 12; dense and hybrid, ru_mk3 / ru_vt / ru_cwe / ru_qa2) carry `score: null`; job E-0099-x2-post-h200 re-scores from the stored texts with the new code when it runs.
- Gold tests (code/gold399.py, results/probes/gold_tests3.json; a process that loads the HELMET `data` module first, 20 items per cell): RULER mk3 / vt / cwe / qa2: gold 1.0, empty 0.0 (half-gold 0.0 / 0.40 / 0.46 / 0.0). HELMET, both models, 11 cells (nq, triviaqa, hotpotqa, popqa, msmarco, trec_coarse, trec_fine, banking77, clinic150, infbench_qa, infbench_mc): gold 1.0 and empty 0.0 in all 22. No scorer errors.
- **New defect found and fixed: HELMET `infbench_mc` scored an empty output 1 on every gold-A item** (empty = 0.25 on these 20 items, 0.20 in exec_2's helmet.json): `normalize_answer` removes the article "a", so the gold letter "A" normalises to "" and equals the normalised empty prediction. Prediction "the" / "an" has the same effect. Guard in code/post299.py `helmet()` (the function scoring every he_* row): an empty output scores 0, and a candidate whose normalised form is empty counts only if it is the gold letter itself. Gold stays 1.0, empty 0.0, half 0.0. Rows already scored with the old function (exec_2 he_infbench_mc rows, 5 per arm) are re-scored when post299 runs again.

### 3. Tmax fix and sanity
- Hybrid engine (engine93hq, used by kv4 / kv3): code/engine93hq.py is a copy of E-0093's with E-0098's fix: softmax length and the value split count fixed at max(34,816, Tcap) in the 3-bit path, and a copy of hyb93hp's 2/4-bit `attend` (`_attend_b`) with the same fix. kv2 uses E-0098's engine97 (already fixed). hyb93hp / hyb93b and E-0093 files are untouched. Because the thr299 / sanity scripts put code/ first on PYTHONPATH, E-0098's engine97 imports this copy as `engine93hq`. Tmax above 34,816 still changes the softmax length (Tf = Tcap), so the arms of one comparison must share one Tmax (as in the prereg); the table shows token identity 34,816 vs 65,536 anyway on these 8 items.
- Dense engines (engine93sw / sp3 family, kv): no code change. In the split-K kernel each row only visits its own chunks and `_combine_s` loops over the row's own chunk count, so Tmax changes addresses, not values; the table is the empirical check. (exec_2 earlier: dense 8/8 identical.)
- Before the fix (exec_2, 600 tokens): hybrid kv4 1/8, kv3 3/8 identical short vs full buffer. After: 8/8 in every cell below.

Sanity (code/sanity399.py via sanity3.sh; 8 math items from the judge pool, greedy, 1,024 tokens, no stop tokens; B 1 = each item alone; max-B = the measured long-output max batch of exec_2 with filler items; GPU: dense A100-80GB, hybrid RTXPro6000; attention backend sdpa on all; results/sanity3/):

| model | GPU | arm | attn | max-B | B1 = max-B | Tmax 4,096 = 34,816 | B1 = B8 (34,816) | Tmax 34,816 = long-input Tmax | B1 = B8 | items ended before 1,024 | peak GiB | min | stored K/V vs oracle (2 items) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | a100 | fp | sdpa | 13 | 8/8 | 8/8 | 8/8 | TL40960: 8/8 | 8/8 | 0 | 77.5 | 10 | - |
| dense | a100 | kv2 | sdpa | 64 | 8/8 | 8/8 | 8/8 | TL40960: 8/8 | 8/8 | 0 | 63.5 | 7 | K maxabs 0.0, V maxabs 0.1015625 (V exact min 0.999712), masks equal True |
| dense | a100 | kv3 | sdpa | 32 | 8/8 | 8/8 | 8/8 | TL40960: 8/8 | 8/8 | 0 | 63.4 | 7 | - |
| dense | a100 | kv4 | sdpa | 32 | 8/8 | 8/8 | 8/8 | OOM at TL40960 | 8/8 | 0 | 78.2 | 6 | K maxabs 0.0, V maxabs 0.19921875 (V exact min 0.999712), masks equal True |
| hybrid | rtx | fp | sdpa | 64 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 79.2 | 6 | - |
| hybrid | rtx | kv2 | sdpa | 128 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 35.2 | 12 | K/V rows differing: 0/0 (2 items x 8 attn layers) |
| hybrid | rtx | kv3 | sdpa | 128 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 43.7 | 24 | - |
| hybrid | rtx | kv4 | sdpa | 128 | 8/8 | 8/8 | 8/8 | TL65536: 8/8 | 8/8 | 0 | 52.2 | 14 | K/V rows differing: 0/0 (2 items x 8 attn layers) |

- B 1 vs max-B, Tmax short vs full: **8/8 token-identical in all 8 (model, arm) cells** (64 / 64 item pairs for each comparison). No item ended before 1,024 tokens.
- Dense kv4 at Tmax 40,960 does not fit an A100-80GB (OOM in decode with 32-row slices, exec_2 finding 4): not run for that column.
- **Stored K / V vs the fake-quant oracle (2 items per model: the 2 longest of the 64 math judge items under each model's tokenizer; dense 538 and 307 tokens, hybrid 567 and 325):**
  - Hybrid kv4 and kv2 (accept93hq (a1) method on the real prefill K / V of 2 items, all 8 attention layers: pack -> unpack through the engine's own codec vs e61 fq_masked / fq_asym): 0 differing K values and 0 differing V values. This checks the pack / unpack codec on real K / V, not a buffer read back from a running engine.
  - Dense kv4 and kv2 (accept93sp3's `storage_check`, executed unchanged from its source, with the packed engine = engine93sw, M = 24 forced decode steps; items of 538 and 307 prompt tokens): stored K identical in all 72 layer-item pairs (maxabs 0.0, masks equal). **Stored V is not identical:** exactly one V row (one KV head x one position, 128 values) differs in 4 of 72 pairs for kv4 (layers 1, 13, 27, 28; positions 59, 73, 109, 91; maxabs 0.0056 / 0.0117 / 0.0469 / 0.1992) and in 2 of 72 for kv2 (layers 1, 28; positions 59, 91; maxabs 0.0068 / 0.1016); all on the 538-token item, none on the 307-token item; positions are inside the first 128 tokens. Repeating the check gave the same rows (results/sanity3/dense_kv{4,2}_a100.sanity_storage.json, first run in first_storage/). I did not find the cause; the rows are the same layers and positions for kv4 and kv2 (layers 1 and 28).
  So the prereg's sanity line (3) is **met for the hybrid and for dense K, not met for dense V at tolerance 0**: 6 rows of 2 x 36 layers x 8 heads x about 500 positions. Generated tokens are batch- and Tmax-invariant regardless (table); what the 6 rows change in the outputs was not measured.

### Calls
- 2026-12-12 · exec_3 · new: code/{manifest399.py, gold399.py, sanity399.py, sanity3.sh, engine93hq.py}; changed: code/tasks99.py (`ruler_common`, used in `score` and `load`), code/post299.py (infbench_mc guard); rewritten: results/probes/manifest.{json,md} (lbv2 rows only; other cells unchanged), report.md, jobs.jsonl, results/smoke/smoke.md (exec_1 content kept, exec_3 appended); new: results/probes/gold_tests3.json (+ .pre_mcfix.json), results/sanity3/, results/smoke/x3/, results/logs/E-0099-x3-*. Items files /SSD/actquant_rloop/E-0099/items/{dense,hybrid}/lbv2.json rewritten (same item set and splits as before, plus n2 / headroom fields). Nothing outside E-0099.

### Cleanup
- Deleted: scratch debug script and a temporary copy of the old smoke.md (scratchpad).
- Left on purpose: results/sanity3/first_storage/ (first storage run, cited), results/probes/gold_tests3.pre_mcfix.json and results/logs/E-0099-x3-gold.pre_mcfix.log (the run that showed the infbench_mc empty = 0.25), results/logs/E-0099-x3-store-dense.v1.log. Still present from exec_2 (not mine): /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0099/{tmp_hf, triton, items, data}; triton is used by queued jobs, tmp_hf is the HF cache of helmet4 (finished; delete it).
