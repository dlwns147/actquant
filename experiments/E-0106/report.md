status: smoke_pending  # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report {id}
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written (code/: common106.py, items106.py, helmet106.py, run106.py, score106.py, analyze106.py, launch106.sh, sjob.sh, slurm106.sbatch, lcb99.py copy); code hash a83a638a12b82426
- [x] sanity test: official scorers' gold / empty test on 32 cells (10 items each): gold 1.00, empty 0.00 everywhere (results/smoke/gold.json)
- [ ] smoke through the production scorer: smoke 1 failed (OOM, MF 128 arenas at 32K, fixed); smoke 2 (E-0106-smoke2-li / -lo) queued at the end of this call
- [ ] full run launched: NOT launched; engine98j (E-0098 exec_14) not accepted yet. The exact commands are under "## exec_1"
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
<!-- one line per executor call: date · what it did · files changed -->
- 2026-12-12 · exec_1 · harness + item builders + scorer tests + smoke (engine98i g32) + launch queue; production waits for engine98j · code/*, results/raw/items, results/smoke, jobs.jsonl, report.md

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->
- Decoding: not fixed by the prereg. Thinking cells (LCB, ZebraLogic) = production sampler (T 1, top-k 20, top-p 0.95; per-item seed = hash of the
  item id, the same in every arm, so the arms are paired); non-thinking cells (LongProc, RULER, HELMET, LongBench v2) = greedy (official RULER /
  HELMET decoding). Does not change what the steps compare.
- Prefill: the PROMPT asked for chunked prefill; the harness uses engine98i's batch-1 prefill of the whole prompt in one forward (last-token logits
  only), because the state codec's prefill path (statequant + FastStore pre_codes) quantizes the state at the end of each prefill call: one call =
  the prompt-end state quantized once, which is what the prereg's long-input hypothesis describes. Smoke 1 ran 32K prompts this way (2-4 s each,
  GDN chunk kernel = transformers' reference torch path, FLA not installed); 64K is checked by smoke 2. Chunking would change the S5 arm (a
  quantization per chunk), so it is not done silently.
- Rows per slice (E93_MF): engine98i's default 128 holds MF x Tmax arenas per slice; at 32K+ that alone OOMs (smoke 1). Production uses MF 8 for
  every long-input job, MF 32 (A0) / 128 (others) for LCB / ZebraLogic, MF 64 (A0) / 128 for LongProc. Batch = the largest multiple of MF that fits
  (D-070). Arms of one cell therefore may run at different batch sizes (D-081: small numerical differences accepted). No effect on the contrasts.
- RULER instances: generated anew at 8K / 16K / 32K / 64K with seed 106106 (E-0099's 32K instances, seed 99099, were screened / probed and are not
  reused); 50 per task and length as registered. Input lengths follow RULER's own budget (64K cells 61-65.7K tokens).
- HELMET: 32K items = E-0099's items (screen split, first 100 in manifest order); 16K / 64K items rebuilt with E-0099's builder at the official
  per-length files (RAG k105 / k440, MS MARCO k130 / k600, ICL 800-880 / 2900-3525 shots, InfBench *_16174 / *_65326) for the same question ids.
  Those data files were not in the offline copy: the builder (E-0106-items-helmet, CPU job with network) streams the pinned HELMET tarball
  (rev dddb209d) and the HF sets; files land in results/raw/helmet_data (gitignored). RAG / MS MARCO / InfBench items cluster heavily (100 items
  from 17-34 source documents: every gold-depth variant of a question is kept) -> the bootstrap over documents is wide for those cells.
- LongBench v2: n = 53 (the whole hybrid screen split; all <= 64K), not 100. The judge split (106 more) is untouched; PI decides whether to add it.
- MS MARCO 32K n = 39 and InfBench-MC 32K n = 76 (screen pools smaller than 100).
- MATH: not run here (prereg: joined from E-0100's g128 re-measure in the analysis).

## Problems / what a fix round needs
- engine98j (E-0098 exec_14) not accepted at the end of this call -> production not launched (commands below). Nothing in E-0106 depends on
  exec_14's code beyond `import engine98j` when E98_KVG is set; production rows record engine `e98j-g128` and kvg 128.
- Smoke 2 (E-0106-smoke2-li 1764593, E-0106-smoke2-lo 1764594) was still queued at the end (RTXPro6000 full; jobs from other experiments on this account were queued ahead).
  The next call must read results/smoke/smoke.md (written by the detached waiter E-0106-postsmoke, pid 4112851) before launching: check
  (a) no ARMFAIL / OOM in the two logs (64K prefill at MF 8 is the untested case), (b) S5 rows have state_bytes 9.09 MB, KV arms' kv_bytes ordered
  A0 > K4 > K3 > K2, (c) A0 vs E-0099 fp agreement.
- LCB is scored after generation by lcb99.py in the no-network sandbox: `python3 code/score106.py lcb-prep results/rows prod` then
  `bash code/sjob.sh E-0106-lcb-score sandbox "<printed command>"`; analyze106 reads results/lcb/out_prod_<arm>.json.

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->
- deleted: results/smoke/rows and results/raw/smoke_margins of smoke 1 (MF 128 OOM run, a few KB).
- left: results/raw/items (item JSON, ~0.3 GB with HELMET 64K; gitignored), results/raw/helmet_data (HELMET 16K / 64K source files, ~5 GB,
  gitignored; needed only to rebuild items; delete at close).

## exec_1
status (exec_1): **smoke_pending**. Harness, items and scorer tests done; smoke 2 queued; production NOT launched (engine98j not accepted).

### Harness (code/, hash a83a638a12b82426)
- `run106.py --arm A0|K4|K3|K2|S5|K2S5 --cells <cells or groups lo / ruler / helmet / lbv2>`: one model load + one engine per process
  (engine98i.build; with E98_KVG set, engine98j is imported first -> KV group 128), each cell = one `engine98i.run` at the largest batch that fits,
  its own Tmax (longest prompt + cap). Arms = prereg: A0 U16 + fp32 state; K4 / K3 / K2 = U4 / U3 / U2 (KIVI + Hadamard, packed) + fp32 state;
  S5 = U4 + S2_GGA_PW (FastStore); K2S5 = U2 + S2_GGA_PW. LongBench v2 = the official two calls on the same arm (CoT cap 1024, answer cap 128).
  HELMET RAG / re-rank / ICL stop at any newline token (stop_new_line).
- Rows (results/rows/<cell>/<arm>.jsonl, resumable by id): id, doc (bootstrap cluster), n_in, n_gen, cap, hit_cap, loop (last 2,048 tokens
  periodic with period <= 512 at >= 95% of positions), text, margin / entropy summaries (mean, p05, min, share < 1), kv_bytes at the item's final
  length and at its input length, state_bytes, bytes = kv + state, official score. Per-token margins / entropies / token ids:
  results/raw/margins/ (gitignored). Timing per cell: results/rows/<cell>/timing_<arm>.jsonl.
- Measured bytes per sequence: KV = sum over attention layers of packed codes + bf16 max / min per group of G for the completed groups
  t = ((n - G) // G) * G (KIVI residual rule) + bf16 for the n - t residual tokens (packed98.part_bytes at the engine's G); A0 = bf16 x n.
  State = the store's own tensors per sequence (S5: codes + aux + PW queue = 9,088,000 B) or fp32 [H, 128, 128] per GDN layer = 50,331,648 B.
  Conv states are equal in every arm and not counted.
- Scorers (common106.score): tasks99.score (ZebraLogic, LongProc, LongBench v2, RULER), E-0099 post299.helmet (HELMET metrics, InfBench-MC guard),
  lcb99.py (sandbox) for LCB.
- `analyze106.py [--smoke]`: per cell x bin x arm score / length / cap / loop / MB, the six prereg steps as paired differences with a 95% CI from
  2,000 resamples of source documents, MB freed and difference per MB, failure types (right / loop / cap / format / retrieval_miss / wrong),
  output-length shift vs A0. Bins: long output by A0's generated length of the same item (<4K, 4-8K, 8-16K, 16-32K, cap); RULER / HELMET by the
  nominal input length; LongBench v2 by its own prompt length.
- `items106.py`, `helmet106.py`: item sets (below). `score106.py`: gold / empty tests, LCB prep. `sanity106.py`: smoke table + A0 vs E-0099 fp.
- `launch106.sh list | drive`: the production queue (48 jobs) and a driver that keeps <= 8 E-0106 jobs queued.

### Items (results/raw/items; n / source documents / max input tokens)
| cell | n | docs | max input |
|---|---|---|---|
| lcb | 100 | 24 contests | 1,142 |
| zebra | 100 | 100 | 1,568 |
| countdown_8k | 40 | 40 | 6,754 |
| travel_8k | 79 | 79 | 6,622 |
| lbv2 | 53 | 53 | 62,550 |
| ru_{mk3, vt, cwe, qa2} @ 8K / 16K / 32K / 64K | 50 each | 50 | 8,153 / 16,361 / 32,773 / 65,700 |
| he_{nq, triviaqa, popqa} @32K | 100 | 17 | 31,831 |
| he_hotpotqa @32K | 100 | 34 | 31,880 |
| he_msmarco @32K | 39 | 13 | 30,143 |
| he_{trec_coarse, trec_fine, banking77, clinic150} @32K | 100 | 100 | 29,835 |
| he_infbench_qa / mc @32K | 100 / 76 | 20 / 19 | 30,434 |
| he_* @16K / 64K | E-0106-items-helmet (1764522) running at the end of the call (tarball streamed; ICL / InfBench next); results/raw/items/helmet_info.json | | |

Scorer gold / empty test (E-0106-gold, all 32 cells built at the time, 10 items each, official scorer): gold 1.00 / empty 0.00 in every cell
(results/smoke/gold.json); RULER builders' own check (first item) also 1 / 0 at every length. LCB: E-0099's lcb99 gold test stands (not re-run).

### Smoke
- Smoke 1 (E-0106-smoke-all, engine98i g32, MF 128, all arms in one job): ru_mk3 at 8K / 16K / 32K ran in every arm (B 2; 8K 2-3 s, 16K 3-14 s,
  32K 7-9 s for 2 items incl. decode), then every arm OOMed allocating the next slice (MF 128 x Tmax arenas; peaks 64-92 GiB at 32K). Rows deleted.
- Fix: E93_MF per job (see Deviations). Smoke 2 = two jobs on RTXPro6000, all six arms each, caps <= 1024, 2 items per cell:
  E-0106-smoke2-li (1764593; E93_MF=8; RULER 8K-64K, the 4 E-0099 RULER probe items at 32K, LongBench v2, HELMET 32K (+16K / 64K if built))
  and E-0106-smoke2-lo (1764594; LCB, ZebraLogic, countdown, travel; MF 32 for A0, 128 otherwise). Both were queued at the end of the call.
  The detached waiter E-0106-postsmoke (login node, pid 4112851) runs `code/sanity106.py` (results/smoke/smoke.md) and
  `code/analyze106.py --smoke` when both have ended.

### Cost projection (preliminary: smoke 1 prefill times + engine98i throughput of E-0098 x13; refine from smoke2 timing files)
| group | per arm (RTXPro6000) | basis |
|---|---|---|
| LCB (100, think, cap 32K) | 2-3 h (K arms), 3-5 h (S5 arms), 2-3 h (A0, B 64) | x13: 996 tok/s KV-only, 342 tok/s S5 at B 100; ~1.5 M tokens per arm; 32K tail |
| ZebraLogic (100, think, cap 32K) | same as LCB | |
| countdown + travel (119, cap 9,216, greedy) | ~0.5 h | |
| RULER (16 cells x 50) | ~1 h | prefill ~1.5 / 2 / 4 / ~10 s per item at 8K / 16K / 32K / 64K (64K extrapolated) |
| HELMET 16K / 32K / 64K (11 tasks, ~1,000 items per length) | ~0.6 / 1.2 / 3 h | prefill-bound, outputs <= 200 tokens |
| LongBench v2 (53, two calls) | ~0.3 h | |
| total | ~11-14 GPU-h per arm, ~75-85 GPU-h for 6 arms | ~10-12 h wall at 8 concurrent jobs |

### Launch (when engine98j is accepted; run from experiments/E-0106 on the login node)
```
bash code/launch106.sh list > results/queue106.txt          # 48 lines: lcb, zebra, lp, ruler, he16, he32, he64, lbv2 (x 6 arms), in this order
nohup bash code/launch106.sh drive results/queue106.txt > results/logs/E-0106-drive.log 2>&1 &   # <= 8 E-0106 jobs queued; sjob.sh writes jobs.jsonl lines
```
Each line is `<run_id>|E93_MF=<8|32|64|128> E98_KVG=128 python -u /SSD/actquant_rloop/work/rloop/experiments/E-0106/code/run106.py --arm <arm> --cells <cells>`,
submitted as `bash code/sjob.sh <run_id> rtx "<cmd>" --time=3-00:00:00` (all arms of a cell on RTXPro6000). The he16 / he64 jobs need
results/raw/items/he_*@16k.json / @64k.json (E-0106-items-helmet); if that job failed, rerun it (`bash code/sjob.sh E-0106-items-helmet2 cpu
"python -u /SSD/actquant_rloop/work/rloop/experiments/E-0106/code/items106.py helmet 16384,65536" --time=6:00:00`) before those lines.
After generation: LCB scoring (Problems) then `python3 code/analyze106.py` -> results/analysis.{json,md}.

### Analysis
No production rows yet; `analyze106.py --smoke` runs on the smoke rows (results/smoke/analysis.md, written by the waiter). Smoke rows are 2 items
per cell at reduced caps and are not estimates.

- PI 12-12 23:1x (user: "긴입력 긴출력 세팅 벤치마크는 오래 걸리는데 어떻게 할건데?"): STAGE 1 = 5 arms (A0 K4 K2 S5 K2S5; K3 deferred);
  long output lcb / zebra / lp (n as manifest) on H200 + H200-ZT (D-085; all arms of a cell on H200); long input ruler (8-64K) / he32 /
  lbv2 on RTXPro6000, launched only after smoke2-li EXIT 0. code/stage1_106.sh + results/queue106_s1.txt, driver helper E-0106/drive-s1
  (<= 16 E-0106 jobs queued). Stage 2 (HELMET 16K / 64K, K3, more n) only for cells where stage 1 separates arms. Engineering follow-up:
  share one bf16 prefill across the KV-only arms (A0/K4/K3/K2 differ only after prefill; S5 / K2S5 share their own) -> ~3x on long input.
- PI 12-12 23:2x (D-086: output cap 16K, inputs <= 32K): stage-1 queue rebuilt as results/queue106_s1b.txt (E-0106-q-*, 35 jobs):
  lcb / zebra --capmax 16384, lp unchanged (cap 9,216), RULER 8K / 16K / 32K, HELMET 16K + 32K, LongBench v2 items <= 100,000 chars
  (lbv2@32k, 22 of 53; ~<= 32K tokens). 5 arms A0 K4 K2 S5 K2S5. Long output on H200 / H200-ZT, long input on RTXPro6000. E-0106-p-* cancelled.
- PI 12-12 23:2x: long-input lines (ruler / he16 / he32 / lbv2) now go to free gs15 GPUs first (code/drive_li106.sh + code/job106g.sh;
  E-0106 code, items, E-0099 code / probes and the HELMET pylib / repo copied to gs15), else Slurm rtx. gs15 rows land in gs15
  /SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw (pull back before analysis). Long-output lines are on H200 (15 jobs).
- PI 12-12 23:5x (user: "kv state 나눠서 재지말고 joint 하게 재는게 낫지 않나?"): the design becomes a JOINT grid KV {4,3,2} x state {fp32,
  GGA+PW} (K4 K3 K2 S5 K3S5 K2S5, + A0 reference) on both benches (MATH cap 16K = E-0100 g128 with K3S5 added as j4 / j4h; RULER 8/16/32K
  with K3 and K3S5 added, queue106_ruler2.txt). Primary analysis per length bin: accuracy vs MEASURED total bytes per sequence (KV payload +
  g128 scales + bf16 window + state codes / PW queue) for all six cells, the joint Pareto front, and which cell is optimal at each memory
  budget; the per-lever steps are secondary reads of the same grid.
