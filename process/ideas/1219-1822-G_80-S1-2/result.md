# experiments/E-0168/results/probes/p1.md
# E-0168 p1: input check only; nothing built, nothing launched

## Answer
**Status: failed (not executed).** In this call I checked that the brief's inputs exist. I did not build the codec, the plans, the locks or any job, and I read no accuracy. The trial is a multi-stage engineering and scoring job of about 39 GPU-h projected (cap 64) plus a new Triton codec kernel. I could not responsibly finish or even qualify it in one call, and a half-built, unlocked path must not be scored. No GPU was used and no job was submitted.

## What I checked (read only)
- gs15 (aqrl_main) is reachable. GPUs 0-7 each showed 0 MiB at the time of the check. /SSD has 283 GB free, 92 % used.
- /SSD/actquant_rloop/E-0168 does not exist yet.
- `experiments/E-0162/results/data/sets162.json` exists in the repo (math_A, zebra_A).
- On gs15 the E-0163 files exist: `code/ref163.py`, `eng/e126/` (engine), `eng/auto159.json`. So do the E-0166 captures (`cap/`), the E-0157 folder (code, plans, out) and the E-0159 folder.
- `/SSD/actquant_rloop/E-0167` is not on gs15. E-0167's DP code is only in the repo (`experiments/E-0167/code/p1.py`, `p1_streams.py`). Its stored 2K Eq. 8 tables must be located before the DP can be reproduced.
- The reciprocal multiply the brief names is in `experiments/E-0126/code/gdn126.py` (docstring around line 29: row and column products use a rounded reciprocal, not bitwise equal to the quotient).

## Not done (the order the next call should follow)
1. Copy E-0163/E-0126/E-0159 engine files to /SSD/actquant_rloop/E-0168. Make a quotient-arithmetic codec variant (same operation order as `ref163.py`; see orc1/derivation.md). Check it on non-verdict inputs: prompt end, chunk-to-decode, queue, widths 2/3/4/6/8, item 30945 layer 5 step 11 head 19, G7 fp16 pivots. Budget 1 GPU-h.
2. Rebuild the DB7 DP (768/768) from the E-0167 code. Build G7 and the 24-trace drift table for A1 (about 6 GPU-h), the sham and B1's replay search (about 8 GPU-h).
3. Write results/lock/ (plans, byte ledgers, manifests, seeds, forecasts, analysis code, sha256). Smoke one item per plan. Then score the five plans in common batches over free GPUs, and run RULER-hard.

## Cleanup
Created `experiments/E-0168/results/probes/p1.md` only. No remote files, jobs or processes.

status: failed


# experiments/E-0168/results/probes/p2.md
# E-0168 p2: reference-codec scoring path in the E-0163 engine, qualified; launcher and scorers built and smoked

## Answer

**The scoring path is built and qualified on non-verdict inputs. No `Stop if:` condition fired. 0 unexplained values anywhere, and the one open case of E-0163 p2 (ZebraLogic item 30945, layer 5, step 11, head 19, width 2) is now equal.** No verdict item was generated; no accuracy of any remedy was read (the 1-item smoke scores are on non-verdict items and only show the scorers run).

1. **Variant.** `E168_QUOT=1` makes every class kernel of the engine's state codec use IEEE quotients (`tl.div_rn`, as the reference): `fd=0, dx=0` for every class (the E-0163 engine had `fd=1`, reciprocal products), with `E163_RC0=1` (pass 2 reads the stored tile; `rc=0`). `E168_REFFIT=1` replaces the prompt-end encode (the engine used the torch fit of E-0067, not the reference's Triton fit) by `ref163.fit_parts` itself (`code/fitref168.py`). `code/patch168.py` applies both to the copy `/SSD/actquant_rloop/E-0168/eng`; `ref163.py` is the frozen file, copied unchanged (sha256 `5accc9e80e45736d498e79fced0c3b957ad24e4163ddf92d8e167b016d8ce785`... verified: `5accc9e80e45736d` first 16 hex, full value printed in the call log).
2. **Parity against `ref163.py`** (DB7 = 5 widths, G7 = widths 2/4/6 + 32 fp16 pivots; 4 ZebraLogic items of the E-0159 capture, 24 layers): unexplained 0 in every width, phase and plan (tables below). E-0163 had 1 per plan at the transition.
3. **Cost, measured** (512 non-verdict items, MF 512, cap 16,384, one RTX PRO 6000 each): DB7 1,625 s, 6.49 M tokens, **3,996 tok/s**; G7 1,601 s, 7.49 M tokens, **4,679 tok/s**; device peak **91,521 / 91,335 MiB** (torch peak 86.0 GiB, 131.7 MiB per row). **Projection for the five plans: about 12.9 GPU-h for MATH + ZebraLogic (14,760 generations at 0.00088 GPU-h each) and about 3.0 GPU-h for RULER-hard (measured 175 s per 48 items, 0.61 GPU-h per plan): about 15.9 GPU-h, below the 64 GPU-h cap** (the brief's own figure for scoring is 23.8).
4. **Launcher, scorers, RULER path** work end to end: DB7, G7 and plan `d` (five widths) each scored 1 non-verdict item per task (`results/smoke/`); scorer known-answer test passes (`results/kat168.json`).
5. This call used **2.50 GPU-h (plus about 0.15 for the final ruler smoke) of the 3 GPU-h budget**, GPUs 0-2 (GPU 3 was occupied by another process the whole time and was not used).

## (a) What was copied and changed

- `/SSD/actquant_rloop/E-0168/{eng,code,code161}` = copies of E-0163 (`eng/`, `code/`, `code161/`), 1.5 MB. Changed files, all in the copy: `eng/e126/gdn126s.py` and `eng/code/w3/gdn126s.py` (`per_from`: env `E168_QUOT`), `eng/e126/engine98y.py` (env `E168_REFFIT`: prompt-end encode; codes oracle `_oracle` uses the same encode). `code/patch168.py` is idempotent and reproduces them. Nothing outside E-0168 was edited.
- Which arithmetic the E-0163 engine used where it differs from the reference: (i) class kernels `fd=1` (reciprocal products; this was the one unexplained code), (ii) prompt-end encode = torch fit T, not the Triton fit P (measured below: width 2 has 2 codes, 768-928 row factors and 23-34 column factors unequal per plan on the 4 prompt-end states; this difference was invisible in E-0163 because its checks used the Triton whole-tile encoder `init_state`, not the engine's join path).
- Not changed (and not needed): `fq=1` (changes only the layer output `o`, not the state), the column-sum order, `enable_fp_fusion=False` of the engine kernels versus default fusion in the reference fit: these are the "order of sums" differences the classifier already explains.

## (b) Parity with `ref163.py`

Harness = E-0163's `st163.py` (copy `code/st168b.py`: `E168_QUOT=1` selects `fd=0`, `init_state` also `FD=0`), same inputs and classifier as E-0163 p2 (frozen tolerances, not changed). T = chunk-path prompt-end states of 4 items (E-0163 `chunk_<plan>_S0.pt`, real 128-token vLLM chunk capture), 72 decode steps, 21 resync checkpoints (t = 0..11, 15-17, 24, 32, ..., 64), queue fill 0→8 and rollovers, plus a chain of 72 steps. R = `cap_a.pt` (E-0159), 2,048 steps, 51 checkpoints, chain of 2,048 steps. "Unequal" = counted by the harness, "unexplained" = left by the frozen classifier. Source: `results/tab168.md`, `results/sumTb_*.txt`, `results/sumRb_*.txt`, `results/unexplTb168.txt`, `results/unexplRb168.txt` (both lists have **0 lines**, and they include queue bytes/scales).

**T (chunk-to-decode transition)**

| plan | width | heads | E2 codes unequal | E2 codes **unexplained** | E2 row units unequal / unexpl | E2 col factors unequal / unexpl | E1 codes unequal / unexpl | queue bytes unequal | queue scales unequal |
|---|---|---|---|---|---|---|---|---|---|
| DB7 | 2 | 491 | 31 | **0** | 578 / 0 | 677 / 0 | 0 / 0 | 3,019 | 87,598 |
| DB7 | 3 | 69 | 2 | **0** | 21 / 0 | 85 / 0 | 0 / 0 | 394 | 9,615 |
| DB7 | 4 | 113 | 10 | **0** | 31 / 0 | 142 / 0 | 4 / 0 | 693 | 15,179 |
| DB7 | 6 | 76 | 79 | **0** | 24 / 0 | 116 / 0 | 28 / 0 | 415 | 9,901 |
| DB7 | 8 | 19 | 177 | **0** | 8 / 0 | 48 / 0 | 85 / 0 | 100 | 2,374 |
| G7 | 2 | 659 | 32 | **0** | 729 / 0 | 862 / 0 | 0 / 0 | 4,031 | 110,530 |
| G7 | 4 | 49 | 4 | **0** | 17 / 0 | 54 / 0 | 3 / 0 | 269 | 6,321 |
| G7 | 6 | 28 | 30 | **0** | 10 / 0 | 54 / 0 | 20 / 0 | 162 | 3,639 |
| G7 | 16 (pivot) | 32 | - | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 0 |

(E-0163 p2 with `fd=1`: DB7 width 2 had 30 unequal, **1 unexplained**; G7 width 2 31 unequal, **1 unexplained**. Now 31 and 32 unequal, 0 unexplained.) **The recorded case** (layer 5, t = 11, item 3 = id 30945, head 19, width 2): in E-0163's `T_DB7_0-11.pt` it is listed with `code_mis 1, unexpl 1`; in the new `Tb_DB7_0-11.pt` the (item 3, head 19) entry at t = 11 is **absent**, i.e. equal (the harness lists only unequal head-items). Same for G7. The unequal values that remain are the ones the frozen classifier explains by the row-sum, column-fit-sum and fp16/e4m3 boundary rules (E2 includes the tile produced by a different order of sums); each class count is in the tables, and `unexpl*168.txt` is empty, so there is no leftover value to print with operands.

**R (chain, 2,048 steps, 51 checkpoints)**

| plan | width | heads | E2 codes unequal | E2 codes **unexplained** | E2 row / col unexpl | E1 codes unequal / unexpl | queue bytes unequal | chain codes unequal (first / mid / last checkpoint) |
|---|---|---|---|---|---|---|---|---|
| DB7 | 2 | 491 | 82 | **0** | 0 / 0 | 5 / 0 | 7,510 | 4 / 3,021,241 / 3,285,010 |
| DB7 | 3 | 69 | 5 | **0** | 0 / 0 | 1 / 0 | 1,066 | 2 / 1,019,627 / 1,473,099 |
| DB7 | 4 | 113 | 25 | **0** | 0 / 0 | 4 / 0 | 1,741 | 9 / 3,002,262 / 3,949,980 |
| DB7 | 6 | 76 | 224 | **0** | 0 / 0 | 89 / 0 | 1,185 | 15 / 3,675,131 / 4,075,229 |
| DB7 | 8 | 19 | 248 | **0** | 0 / 0 | 122 / 0 | 228 | 5 / 1,057,810 / 1,130,435 |
| G7 | 2 | 659 | 83 | **0** | 0 / 0 | 5 / 0 | 10,110 | 5 / 3,621,024 / 4,550,362 |
| G7 | 4 | 49 | 21 | **0** | 0 / 0 | 3 / 0 | 784 | 1 / 1,271,495 / 1,685,741 |
| G7 | 6 | 28 | 89 | **0** | 0 / 0 | 57 / 0 | 340 | 2 / 1,371,344 / 1,529,245 |
| G7 | 16 (pivot) | 32 | - | 0 | - | 0 / 0 | 0 | 0 / 0 / 0 |

(The chain columns compare the free-running packed chain with a free-running reference chain (the two states are not resynced): they grow because the chains diverge after the first unequal code, which is chaotic divergence and not a codec count; the "first" column counts the unequal codes at the first checkpoint (1 to 17), where the chains have had one step to diverge. These chain counts are not classified; the resynced E1/E2 columns are. Row/col unexplained: all 0, in `tab168.md`.)

**Prompt end** (4 items x 24 layers, `results/pe_table168.md` and `results/pe168_*.json`):
- Engine's own prompt-end encode (`fitref168.fit_codes_ref` = the reference's Triton function): **0 unequal** codes / row factors / column factors / reconstructed state in every width, DB7 and G7 (`pe168_*.json`, `engine_ref`). The old torch encode of E-0163: DB7 width 2: 2 codes, 768 row factors, 23 column factors, 3,708 state values unequal; G7 width 2: 2 / 928 / 34 / 5,276; widths 3-6 a few column factors and 200-380 state values. That is why `E168_REFFIT` is part of the variant.
- The whole-tile packed encoder of the harness (`init_state`, `FD=0`; not the engine's path): width 2 DB7 2 codes / 22 rows / 28 cols, G7 2 / 27 / 42; widths 3-4 at most 2 codes; **0 unexplained** (classifier).

**fp16 pivots of G7** (32 heads, 4 items, 51 checkpoints, 24 layers, 106.9 M state elements): the decoded fp16 state of the packed step differs from the reference's `(AO + new).half()` in **9,302 elements (8.7e-5)**, identical to E-0163's count (the pivot path does not use the codec arithmetic; unchanged by the variant). Analysis (`code/mkc168.py` → `st168d.py`, `results/Q_G7_*.pt.piv`): in float64 from the same decoded state and inputs, the exact value y of AO + new was computed for each of the 9,302 elements. All 9,302 are **adjacent fp16 neighbours** (one fp16 ulp apart; 0 non-adjacent). The distance of y to their rounding midpoint, in fp32 ulps of the largest operand (|O|, |a bk t|, |y|), has **maximum 5.23, 0 above 8** (the frozen band of E-0163 is 8 u); measured in ulps of y alone 519 are above 8 (max 27,724), all in cancelling cases (|y| much smaller than |O|). 12 sample elements with both operands are in the `.piv` files; first: layer 0, t 0, item 0, head 3, k 88, v 121: packed -0.005275726, reference -0.005271912, exact y -0.005273819, O -0.003660202, distance 0.58 ulp. So the pivot differences are reassociation flips of an fp32 sum near an fp16 midpoint, not a codec difference. (The reference's own fp16 state differs from the fp16 rounding of the exact value in 3,884 + 1,982 = 5,866 of the 107 M elements: the reference is also an fp32 evaluation.)

**In the engine's own batched path** (`code/test168.py` = E-0126 `test126.py` with our arm and items; `check=True`, graph off, **8 non-verdict items as one batch** (4 MATH 53-75 tokens, 4 ZebraLogic 932-997 tokens), 256 tokens each, 6,120 GDN calls = prompt end → first decode steps → queue fill 0..8 → 28 rollovers; the oracle fits the kernel's own O' tile with the reference fit and compares the decoded stored state): DB7 25.67 G values, 2,008,303 unequal (7.8e-5), **0.966 % of head-rows**; G7 24.60 G values, 1,698,529 unequal, **0.865 %**. These rates equal the E1 column-factor rate of the harness (0.966 % DB7 and 0.848-0.870 % G7 of head-checkpoint-items, `sumTb/Rb`), i.e. the same column-factor differences that the classifier explains; maximum difference 1.9995 code steps. Limit: this oracle counts decoded values, it has no classifier, so "unexplained" is not computed inside the engine run; the equality of the two rates (to the third digit for DB7) is the evidence that the engine's batched path = the harness's per-class kernels. Chunked prefill does not exist in this engine (the prompt is prefilled whole); the chunk-to-decode transition was therefore checked on the vLLM chunk-path states (T), as in E-0163.

## (c) Generated tok/s and device peak (non-verdict items)

Items: `items/tp_mix512.json` = 392 MATH items of E-0118 strata118 that are in none of the E-0162 sets (bins 50/170/140/32 of 2-4K/4-8K/8-12K/12-16K; only 654 non-set items exist, so the mix is longer than set A's 140/690/219/55) + the 120 ZebraLogic items of E-0156 (0 in zebra_A, checked). One RTX PRO 6000, MF 512, B 512, K3 KV, cap 16,384, seed base 168001, `--no-rows`, refill scheduler. Source: `results/tp/timing_tp_*.jsonl`, logs.

| plan | wall s | generated tokens | tok/s whole run | device peak MiB (1 s polling) | torch peak GiB | per row MiB | GPU-h per generation |
|---|---|---|---|---|---|---|---|
| DB7 | 1,625 | 6,493,112 | **3,996** | 91,521 | 86.0 | 131.7 | 0.000882 |
| G7 | 1,601 | 7,490,739 | **4,679** | 91,335 | 86.0 | 131.7 | 0.000869 |

- E-0163 p2 (different 240 + 272 duplicate mix, `fd=1`): DB7 4,562, G7 5,238, peaks 91,641 / 91,615 MiB. The new figures are 12 % and 11 % lower; the mixes differ and I did not isolate the cost of the quotient codec (E-0126 p2 estimated about 1.9 x codec time). Largest batch: MF 512 fits (86.0 GiB torch peak); 512 is the engine's cap (as E-0159, E-0163). The 6,000 tok/s deployment line is **not reached** (deployment figure only; not a condition of the scientific trial). The device peaks of DB7 and G7 differ by 186 MiB (0.2 %); the equal-measured-packed-peak line is a deployment condition not scored here. The tok/s include the long tail of the last rows; other calls (p3) used GPUs 1-7 at the same time, but the device-memory polling shows no co-resident process of more than a few hundred MiB on the GPU of either run.
- ZebraLogic and MATH were not timed separately (same reason as E-0163).
- **RULER-hard timing** (`items/tp_ruler48.json`: 4 items from each of the 12 cells mk3/vt/cwe/qa2 at 8/16/32K, DB7, MF 64, one prompt per batched prefill, `--no-rows`): 175 s for 48 items (1,390 generated tokens, device peak 32 GiB, mostly the HF prefill of up to 32.8K-token prompts). 600 items per plan: about 12.5 x 175 s = 0.61 GPU-h per plan; the 5 plans about 3.0 GPU-h. The vLLM-runner figure of the brief (0.96 for seven plans, 0.69 for five) does not apply to this engine.

**Projection for the five plans** (G7, DB7, A1, sham, B1; the plans differ in generation length, so G7's 0.000869 and DB7's 0.000882 bracket them):

| part | units | GPU-h |
|---|---|---|
| MATH, 930 x 2 seeds x 5 plans | 9,300 generations x 0.00088 | 8.2 |
| ZebraLogic, 546 x 2 x 5 | 5,460 x 0.00088 | 4.8 |
| RULER-hard, 600 items x 5 plans | 5 x 0.61 | 3.0 |
| **scoring total** | | **about 15.9** |

This assumes the non-verdict mix (longer MATH bins than set A's A0-stopped strata, 120 ZebraLogic grids of E-0156) has the token statistics of set A; E-0162's own unit costs scaled by the E-0163 B=512 ratio (0.483) give 12.37 x 0.483 + 10.70 x 0.483 = 11.1 GPU-h for MATH + Zebra, so 11-13 GPU-h is the range for those two tasks. Both are under the 64 GPU-h cap. RULER can run two plans per GPU (32 GiB each).

## (d) Launcher, scorers, RULER path

- `code/queue168.sh GPU QUEUE` (one worker per GPU, workers share a queue through claim directories; GPU must show < 100 MiB; `STOP` file in `/SSD/actquant_rloop/E-0168` ends it) runs `code/serve168.sh` (reference-codec engine, `code/run168.py`) and then `code/score168.py`. `run168.py` = `run98u.py`'s main with `--task math|zebra|ruler`, `--seed S` (engine seed S + item idx), arm row `K3P` (K3 g128 KV + the plan file in `E168_PLAN`), per-item cap for RULER, greedy sampler for RULER (E-0106/E-0108 rule), refill scheduler, rows resumable by item id, one rows file per (plan tag, task, seed). `serve168.sh` sets `MF=64`, `E126_BPMAX=1` for RULER and `MF=512` otherwise.
- Scorers = the recorded ones: MATH `finalize87.score` on `gen_ids` (E-0118/E-0121 `score118.py` path; a capped row = 0), ZebraLogic `tasks99.zebra_score` (E-0132 `score_p5.py`; `value` = exact; capped row set to 0 as the brief counts cap hits as wrong; `cell_acc` kept), RULER `common106.score` (E-0108 `score108.py`). **Known-answer test** (`results/kat168.json`): zebra gold-built answer exact 1.0 / cell_acc 1.0, one swapped cell exact 0 / cell_acc 0.867, empty 0; RULER gold text 1.0 and empty 0.0 on both cells tried; MATH gold in `\boxed` true, wrong false.
- **Smoke, one non-verdict item per task, three plans** (`results/smoke/`, items `items/smoke_*.json`: MATH `mathtrain|counting_and_probability|6` (A0 length 2,071), Zebra `zebra|lgp-test-3x5-39`, RULER `ru_vt|8k|s106106|0` and `ru_mk3|8k|s106106|0`; seed 168000; B = 1-2):

| plan | MATH item | ZebraLogic item | RULER vt@8k / mk3@8k |
|---|---|---|---|
| DB7 (5 widths) | value 1.0, 3,018 tokens | value 0 (hit the 16,384 cap) | 1.0 / 1.0, 16 / 39 tokens |
| G7 (2/4/6 + fp16 pivots) | 1.0, 5,544 | 0 (cap) | 1.0 / 1.0 |
| d (5 widths) | 1.0, 3,720 | 1.0, 14,344 tokens | 1.0 / 1.0 |

  This is a path check, not an accuracy reading (one item). The ZebraLogic smoke item hit the cap in two of the three plans; the scorer and the cap rule are covered by the known-answer test. The RULER rows were generated before and after the final launcher setting (MF 64, one prompt per prefill); both give identical token ids for the three plans.
- RULER-hard prerequisites for the verdict: the common manifest (12 cells x 50 items, E-0106 raw items; `ru_*@8k/16k/32k`) has to be locked and freshness-checked by the caller (p3 / the scoring call); this call only timed the first 4 items of each cell with `--no-rows` and read no score.

## Deviations from the text and limits

1. GPU 3 was occupied by another call's process (64 GB) from the moment of the smoke; a queue worker for it claimed one smoke line and waited; it was stopped and its line rerun on GPU 0. GPUs 0-2 used.
2. The in-engine oracle has no classifier (see above); parity of the engine's kernels with the reference is shown in the per-class harness (identical kernels and per-class switches) and the equal unexplained-rate in the engine.
3. The engine prefills the prompt whole; the vLLM chunked-prefill path is checked through the E-0163 captures, not inside the engine.
4. Throughput mix is not set A (only 654 non-set MATH items exist); its bins are longer than set A's. Throughput of the quotient codec was not compared against `fd=1` on the same mix.
5. After I logged the release of GPUs 0-3 in `jobs.jsonl`, the final ruler smoke (smoke2, 3 jobs) used GPUs 0-2 again; a second release line follows it.
6. 3 of the first ruler smoke jobs, 3 pivot-analysis attempts and 2 RULER timing attempts failed (missing `cell` field; `CHAIN=0`/`CLASSIFY=0` incompatible with `st163.py`; OOM in batched prefill of 16 x 33K-token prompts); each is a separate line with `failed_because` in `jobs.jsonl`.
7. The first stage T/R jobs (`p2T`, `p2R`) used `init_state FD=1`; they were repeated as `p2Tb`, `p2Rb` with `FD=0` (tables above are from the repeats; the `p2T` results `T_*.pt` also give 0 unexplained and are kept on gs15 only).

## Continue (exact commands to score a plan file)

Everything runs inside container `aqrl_main` on gs15, as `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. Pick GPUs with < 100 MiB right before the launch.

```bash
X=/SSD/actquant_rloop/E-0168
# 0. engine copy and patch are in place: python3 $X/code/patch168.py  (idempotent; ref163.py sha256 5accc9e8...)
# 1. item manifests (JSON lists; MATH / Zebra items need id, idx, user, gold; RULER items are the E-0106 items with cap, messages, think, prefix).
#    Write them to $X/items/ (the locked verdict manifests of p3); never use tp_* / smoke_* files for scoring.
# 2. queue file, one line per (plan, task, seed): TAG PLANFILE TASK SEED ITEMS OUTDIR [CAP]
cat > $X/queue_score.txt <<'Q'
G7_math_s162001 /SSD/actquant_rloop/E-0159/plans/plan_G7.pt math 162001 $X/items/MATH_MANIFEST.json $X/score 16384
G7_math_s162002 /SSD/actquant_rloop/E-0159/plans/plan_G7.pt math 162002 $X/items/MATH_MANIFEST.json $X/score 16384
G7_zebra_s162001 /SSD/actquant_rloop/E-0159/plans/plan_G7.pt zebra 162001 $X/items/ZEBRA_MANIFEST.json $X/score 16384
G7_zebra_s162002 /SSD/actquant_rloop/E-0159/plans/plan_G7.pt zebra 162002 $X/items/ZEBRA_MANIFEST.json $X/score 16384
G7_ruler /SSD/actquant_rloop/E-0159/plans/plan_G7.pt ruler 162001 $X/items/RULER_MANIFEST.json $X/score 16384
Q
#    (repeat the 5 lines for DB7, A1, the sham and B1 with their locked plan files; interleave the lines so no plan sits on one GPU)
# 3. one worker per free GPU; workers share the queue (claim directories $X/claims/TAG), each line is run once:
for g in 0 1 2 3; do nohup $X/code/queue168.sh $g $X/queue_score.txt > $X/logs/queue_score_w$g.out 2>&1 < /dev/null & done
# 4. outputs: $X/score/TAG.jsonl (rows with text, gen_ids, signals), $X/score/pu_TAG.jsonl (per-unit scores), TAG.score.log, timing_TAG.jsonl, TAG.mem.log (device memory 1 Hz).
#    Resume after an interruption: delete the claim directory of the unfinished TAG ($X/claims/TAG) and run the worker again; run168.py skips item ids already in TAG.jsonl.
#    Append start/end lines of the workers (in $X/jobs.jsonl) to experiments/E-0168/jobs.jsonl; remember the release line per GPU.
# 5. score a rows file by hand:  source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; export PYTHONPATH=/SSD/actquant_rloop/E-0128/code125:$PYTHONPATH
#    python3 $X/code/score168.py $X/score/TAG.jsonl --task math|zebra|ruler --out $X/score/pu_TAG.jsonl
```
Notes for the caller: the serve line sets `E168_QUOT=1 E163_RC0=1 E168_REFFIT=1` through `code/env168e.sh` (do not run `run168.py` without it); MATH and Zebra use `MF=512` (peak 86.0 GiB, one job per GPU); RULER uses `MF=64` and `E126_BPMAX=1` and can run two jobs per GPU. A plan file is `{'plan': {layer: (bits [768 heads / 24 layers], w [H, K])}}` with widths in {2,3,4,6,8,16,32}; check the ledger before queueing. Seed ids: `162001` and `162002` give engine seeds `162001 + idx` and `162002 + idx`; RULER is greedy. Read no accuracy of a remedy before all plans of the common batch are complete.

## Cleanup

Deleted: Triton cache folders `triton_*` (34) and `/tmp/_x` on gs15 (mine). Kept: `/SSD/actquant_rloop/E-0168/{eng,code,code161,items,results,smoke,tp,logs,claims}` (854 MB; the engine copy and logs are used by the scoring call), `T_*.pt`/`R_*.pt` (first stage runs, `FD=1` init; superseded by `Tb_*`/`Rb_*`; kept for the audit). In the repository: `results/{tab168.md, pe_table168.md, kat168.json, orc168_*.json, pe168_*.json, sum*_*.txt, unexpl*168.txt, Q_G7_*.pt.piv}`, `results/{smoke,tp,items}/`. No process of mine is running (the `<defunct>` entries listed by `ps` are exited shell wrappers). Nothing committed.

status: probed


# experiments/E-0168/results/probes/p3.md
# E-0168 p3: plans, controls, manifests, forecasts and lock

## Answer
**Status: probed (lock built; no verdict item opened, no accuracy read).** All five plans are at 6,998,368 B and frozen in `results/lock/` with sha256 (`LOCK.sha256.json`, 53 files).
- **A1 is not DB7 and not its sham.** Drift table on **23 of the 24 non-verdict traces** (trace 0 could not be captured; see Deviations). A1 differs from DB7 in **14 heads**, from the sham in 15+. It lifts five width-2 heads: 22/16, 19/14, 19/15, 22/17 → 4 bits, 17/13 → 3 bits. Trace-level LB95 of D(2): 22/16 +1.228, 19/14 +0.519, 19/15 +0.369, 22/17 +0.107, 17/13 +0.047 (bound 0.0423). Eq. 8 cost under the native table: DB7 0.000859, A1 0.000876, sham 0.000879. Only 6 heads fail at width 2, 5 at 3, 1 at 4, 1 at 6, 0 at 8. No head lacked an allowed width (fallback to 8 used 0 times).
- **B1 found one winner and stopped.** From DB7, round 1 (24 exchanges, mean JS to the bf16 teacher) had one winner, exchange X1_12 (JS 0.019855 vs 0.020224 DB7). Round 2 from that plan had no winner (best 0.019891), so the search ended after 2 of 3 rounds. **B1 = DB7 plus one exchange (2 heads: width 4→6 and 6→8 class, hist 2/3/4/6/8 = 491/69/114/74/20).** It is a near-copy of DB7; the verdict can only tell whether this exchange matters.
- **Forecast orders (lower = predicted better), frozen:** Eq. 8: DB7 < B1 < A1 < sham < G7 (1.868, 1.869, 1.905, 1.911, 12.6). A1 feasibility-then-Eq. 8: A1 < DB7 < B1 < sham < G7 (DB7, B1 and the sham keep 5 heads at a failing width; G7's 32 width-16 heads count as feasible, unmeasured). B1 replay (bf16-teacher JS): B1 0.01986 < A1 0.01996 < sham 0.02006 < DB7 0.02022 < G7 0.03413.
- Precision, items, seeds and RULER manifest are locked; the scoring path and the one-item smoke per plan are p2's / the scoring call's (not done here).

## Teacher (correction applied)
B1's only objective is mean JS to the **original-weights bf16 teacher**: `/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B` (qwen3_5, bf16 compute, `P68_NOKV=1` = KV never quantized, F32 plan = no state quantization), same 8 prefixes, positions (every 5th), stride-16 chunking and batch shape as the plan cells. The earlier W4+fp32-state+K3 dump (`teacher_wt8_k3on.pt`, run E-0168-p3-b1-teacher) was finished before the correction; it is kept only as a diagnostic.
| check | result |
|---|---|
| bf16 teacher dumped twice (a, b) | top_ids identical, top_lp max abs diff 0.0 |
| bf16 teacher vs itself (F32 cell, same path) | mean JS 0.0, max 0.0 (floor = 0) |
| W4 + fp32 state + K3 cell (ALL32f) vs bf16 teacher | 0.013176 (well above the floor) |
| DB7 vs bf16 teacher | 0.020224 (identical in the search and in the five-plan run: reproducible) |
Diagnostic only, not used: the same plans' distance to the matched reference (W4 + fp32 state + K3): G7 0.02419, DB7 0.00933, A1 0.00920, sham 0.00921, B1 0.00906 (same order as to the bf16 teacher). Cost 0.03 + 0.2 GPU-h.

## Where each piece sits (checklist against the fixed text)
| item of the fixed text | where | status |
|---|---|---|
| DB7 = clean 2K Eq. 8 per-head DP, 768/768 | `code/a1_168.py:36` asserts `p1.plan(c7,REF)==bits_DB7` (E-0167 `p1.py` dp/plan, calib152 ×4.6e-4); E-0167 p1 reproduced it too | reproduced 768/768, 6,998,368 B |
| G7 from E-0159 | `results/lock/bits_G7_E0159.npy` (from `plan_G7.pt`, file sha256 ec138cc5…) | hist 2/4/6/16 = 659/49/28/32; width 16 is out of menu |
| A1 traces: 24 non-verdict p76 (c24) traces | `code/drift168.py` (`--traces`), `mkstreams168.py` (12 not in E-0165 split), E-0165/E-0166 captures for 12 | **23 of 24** (trace 0 missing), 8 of them shorter than 16,384 tokens |
| deployed PW recurrence, FP32-state shadow, common head inputs | `drift168.py:42-58` (`RF.step` frozen codec, fp32 chain on same q,k,v,g,beta) | as E-0166 rep166 |
| slope after token 2,048 per 1K tokens | `a1_168.py:19` (checkpoints ≥ 2048, ≤ trace length, OLS vs c/1024, ≥ 3 points) | |
| LB95 ≤ ln2/16.384 = 0.0423 at trace level | `a1_168.py:7` (THR), `:28` (two-sided t interval over traces, df = n-1) | |
| width 8 if none pass | `a1_168.py:28` (`allowed[fb,4]=True`) | 0 heads needed it |
| DP solved once on allowed widths | `a1_168.py:33` (`np.where(allowed,c7,inf)`, one `p1.plan`) | |
| sham: five width-2 heads with LB95 ≤ 0, closest Eq. 8 marginal cost | `a1_168.py:38-46`: targets = A1's five promoted width-2 heads by D(2); pool = DB7 width-2 heads, LB95(D(2)) ≤ 0, not changed by A1; match on c(2) − c(4); forced to 4, DP re-solved | forced 15/14, 13/9, 1/20, 21/31, 23/11 against targets 22/16, 19/14, 19/15, 22/17, 17/13 |
| B1 start at DB7, ≤ 3 rounds of 24 equal-byte exchanges, increasing Eq. 8 cost, move only to a replay winner, fixed order for ties | `code/p3_b1_search2.py:18-33` (propose), `:55-70` (rounds, `win = S[best] < inc`) | proposals written and hashed before replay (`results/data/b1/proposals_r*.json(.sha256)`) |
| B1 prefixes disjoint from A1's traces and from DB7's selection | `code/mkwt168.py:8` (assert no overlap with the 32 calib152 windows) | 8 WikiText prefixes of E-0154, not model-generated traces (see Deviations) |
| complete-plan replay, mean JS | `code/p3_b1cells.sh` (bf16 teacher, cells), E-0155 `strided128_p155.py` | |
| manifests, seeds 162001/162002, forecasts, analysis, ledgers | `results/lock/manifests.json`, `forecast.json`, `ledgers.json`, `code/analysis168.py` (six contrasts per task, simultaneous max-t, selftest passes) | |

## Manifests and freshness (`results/lock/manifests.json`, `freshness.json`)
MATH: 930 of E-0162 set A (1,104), drawn after removing the 120 set-A items of the E-0163 serving smoke; allocation by A0 length bin 2-4K 118, 4-8K 581, 8-12K 184, 12-16K 47 (seed 168). Zebra: all 546 of zebra_A; 40 puzzles with both dimensions 4-6; 26 puzzles in 3×5/3×6/5×3/6×3 (grids with recorded room above DB7); disjoint from the E-0156 120. RULER-hard: 600 ids (12 cells × 50) of E-0108 prod rows. No overlap with any p2 or E-0163 smoke item file. No unread confirmation manifest exists.

## Cost
Measured from stamps: drift table groups (24 layers × 12 traces) 4 GPUs × 8.3 min = 0.55 GPU-h; captures + drift for the 11 new traces about 1.4 GPU-h (incl. 4 failed capture attempts, about 0.1); B1: teachers 0.07, self/smoke 0.15, search about 1.2, five-plan replays 0.2, matched diagnostic 0.04. **Total about 3.7 GPU-h of 15.** Projected scoring cost stays the brief's about 38.8 GPU-h. Peak memory and tok/s are not measured here (no scoring arm); the chain step rate was 72 s per layer for 160 pseudo-heads × 12 traces.

## Deviations
1. **23 traces, not 24.** Stream 0 (4,608 tokens, c24 id `cal76|…` shortest trace) failed at vLLM engine start (`kv_fq` index assert) at T = 4608, 4480, 4352, 4224. Eight of the 23 traces are shorter than 16,384 tokens (slopes use the checkpoints ≤ their length); traces 4 and 5 were captured at 9,088 tokens (9,344 and 9,216 failed at start).
2. **B1 prefixes are WikiText streams of E-0154, not forced model traces:** all 24 non-verdict traces are A1's, so disjointness left no other forced traces. 8 prefixes × 16,384 tokens, every 5th position.
3. **B1 stopped after 2 rounds** (round 2 had no winner; a third round from the same incumbent would repeat the same proposals).
4. **Sham count.** A1 lifts five width-2 heads, one of them (17/13) to 3, not 4; the sham forces all five to 4 as the text says.
5. Slopes are OLS on 1024-token checkpoints, LB95 a two-sided t interval over traces (the text does not fix either).
6. G7's 32 width-16 heads are counted feasible in the A1 forecast (no drift measure); G7 pairs are flagged out-of-menu coverage limits.
7. Shared-folder collision: p2 overwrote my `chain168.sh` on gs15; my files now live under `/SSD/actquant_rloop/E-0168/p3/` (code in `p3/code`). Three of my early files remain in `/SSD/actquant_rloop/E-0168/code` (drift168.py, drift_worker.sh, mkstreams168.py, mkwt168.py, mkman168.py are mine; nothing of p2's was edited).
8. B1 search first ran on one GPU, was stopped by exact PIDs after 16/25 round-1 cells and resumed on four (finished cells reused; same proposals).
9. The one-item smoke of each locked plan on the scoring path is not part of this call.

## Cleanup
Deleted: all trace captures I made (`p3/cap`, `p3/capout`, about 45 GB at peak, none left). Kept on gs15 under `/SSD/actquant_rloop/E-0168/p3` (469 MB): streams, drift outputs, b1 plans/outs/teachers (bf16 teacher a is the B1 objective file; teacher b, the matched teacher and urun can go), logs. Kept in the repo: `results/lock/`, `results/data/{drift_g*,b1}`. The E-0165/E-0166 captures are not mine and were not touched.

status: probed


# experiments/E-0168/results/probes/p4.md
# E-0168 p4: scoring of the five locked plans, launched

## Scored result (locked analysis, run 12-19 23:18 after all 40 shards were complete; no failed shard, no missing or duplicate row)
**No remedy meets the winner rule.** Accuracy in %, a capped answer counts as wrong.

| task | G7 | DB7 | A1 | A1sham | B1 |
|---|---|---|---|---|---|
| math (930 items) | 25.43 | 53.23 | 51.29 | 55.75 | 54.62 |
| zebra (546 items) | 29.12 | 66.85 | 65.48 | 67.77 | 68.59 |
| ruler (600 items) | 91.17 | 91.28 | 91.33 | 91.33 | 91.17 |
| math capped share | 73.92 | 45.00 | 46.83 | 42.42 | 43.28 |
| zebra capped share | 60.35 | 30.13 | 32.23 | 29.12 | 28.48 |

| task | contrast | diff pp | SE | simultaneous 95 % | capped share diff |
|---|---|---|---|---|---|
| math | A1-B1 | -3.33 | 1.03 | [-5.97, -0.70] | +3.55 |
| math | A1-A1sham | -4.46 | 1.02 | [-7.06, -1.86] | +4.41 |
| math | A1-DB7 | -1.94 | 0.98 | [-4.44, +0.57] | +1.83 |
| math | A1-G7 | +25.86 | 1.23 | [+22.73, +28.99] | -27.10 |
| math | B1-DB7 | +1.40 | 1.01 | [-1.19, +3.98] | -1.72 |
| math | B1-G7 | +29.19 | 1.30 | [+25.88, +32.51] | -30.65 |
| zebra | A1-B1 | -3.11 | 1.19 | [-6.19, -0.04] | +3.75 |
| zebra | A1-A1sham | -2.29 | 1.25 | [-5.49, +0.92] | +3.11 |
| zebra | A1-DB7 | -1.37 | 1.22 | [-4.50, +1.75] | +2.11 |
| zebra | A1-G7 | +36.36 | 1.78 | [+31.77, +40.94] | -28.11 |
| zebra | B1-DB7 | +1.74 | 1.19 | [-1.32, +4.80] | -1.65 |
| zebra | B1-G7 | +39.47 | 1.77 | [+34.93, +44.01] | -31.87 |
| ruler | A1-B1 | +0.17 | | [-0.05, +0.55] (not simultaneous) | |
| ruler | A1-A1sham | +0.00 | | [-0.05, +0.05] (not simultaneous) | |
| ruler | A1-DB7 | +0.05 | | [+0.00, +0.13] (not simultaneous) | |
| ruler | A1-G7 | +0.17 | | [-0.38, +0.77] (not simultaneous) | |
| ruler | B1-DB7 | -0.12 | | [-0.48, +0.10] (not simultaneous) | |
| ruler | B1-G7 | +0.00 | | [-0.50, +0.50] (not simultaneous) | |

Pairwise ordering error of the frozen forecasts (10 pairs; in brackets the pairs whose sign the data resolve):

| task | Eq. 8 | A1 drift rule | B1 replay |
|---|---|---|---|
| math | 0.4 (0.25 of 8) | 0.6 (0.50 of 8) | 0.3 (0.25 of 8) |
| zebra | 0.3 (0.00 of 5) | 0.5 (0.20 of 5) | 0.2 (0.00 of 5) |

### Post-hoc contrasts outside the six registered ones (computed after the verdict was open; unadjusted SE over items)

| task | contrast | diff pp | SE | seed 162001 | seed 162002 | capped diff |
|---|---|---|---|---|---|---|
| math | DB7-G7 | +27.80 | 1.25 | +27.85 | +27.74 | -28.92 |
| math | A1sham-DB7 | +2.53 | 1.02 | +1.61 | +3.44 | -2.58 |
| math | A1sham-B1 | +1.13 | 1.02 | +0.65 | +1.61 | -0.86 |
| math | A1sham-G7 | +30.32 | 1.28 | +29.46 | +31.18 | -31.51 |
| math | A1-DB7 | -1.94 | 0.98 | -2.47 | -1.40 | +1.83 |
| math | B1-DB7 | +1.40 | 1.03 | +0.97 | +1.83 | -1.72 |
| zebra | DB7-G7 | +37.73 | 1.70 | +38.83 | +36.63 | -30.22 |
| zebra | A1sham-DB7 | +0.92 | 1.17 | +1.10 | +0.73 | -1.01 |
| zebra | A1sham-B1 | -0.82 | 1.27 | -0.73 | -0.92 | +0.64 |
| zebra | A1sham-G7 | +38.64 | 1.75 | +39.93 | +37.36 | -31.23 |
| zebra | A1-DB7 | -1.37 | 1.20 | -0.92 | -1.83 | +2.11 |
| zebra | B1-DB7 | +1.74 | 1.20 | +1.83 | +1.65 | -1.65 |

Share of answers that finish (not capped) and are right: 
math {'G7': 97.5, 'DB7': 96.8, 'A1': 96.5, 'A1sham': 96.8, 'B1': 96.3}
zebra {'G7': 73.4, 'DB7': 95.7, 'A1': 96.6, 'A1sham': 95.6, 'B1': 95.9}

12 paired outputs chosen by a fixed rule: `results/score/pairs12.md`; rows: `results/score/rows168.jsonl`. Codex's reading and the PI's agree: winner none (`process/readings/E-0168-p4/reading.md`).

## Launch state (written before scoring ended)
**status: launched.** The five plans (G7, DB7, A1, A1sham, B1) pass the one-item smoke on the scoring path, the verdict manifests are built from the locked ids, and the full scoring queue (40 shards) runs on gs15 on 7 of 8 GPUs. No accuracy has been read. Estimated end about 2026-12-19 23:30 (local); a later call analyses.
- Lock check: 50 of 53 sha256 in `LOCK.sha256.json` match. 3 differ (see Deviations 1); plans, manifests, forecasts, analysis script and ledgers all match.
- Plans on gs15 (`/SSD/actquant_rloop/E-0168/plans/plan_*.pt`): bits equal the locked `.npy` for all five (hist DB7 491/69/113/76/19, G7 659/49/28/32 (16 = fp16 pivots), A1 and sham 483/76/116/75/18, B1 491/69/114/74/20); A1 differs from DB7 in 14 heads, B1 in 2. Ledger 6,998,368 B each (locked `ledgers.json`).
- Smoke (`/SSD/actquant_rloop/E-0168/smoke4`, 15 shards, all rc 0, about 7 min on 8 GPUs, ~0.6 GPU-h): MATH `mathtrain|counting_and_probability|6` ended by stop token in 4,287 (A1), 3,643 (sham), 2,771 (B1), 3,018 (DB7), 5,544 (G7) tokens and scored by the MATH scorer; RULER `ru_vt@8k`/`ru_mk3@8k` ids scored by the RULER scorer, 16 / 39 tokens; ZebraLogic `lgp-test-3x5-39` hit the 16,384 cap in all five plans (scored 0 by the cap rule; the scorer itself is covered by the known-answer test, `kat168.json`). These are path checks on non-verdict items, not accuracy readings.
- RULER-hard: manifest rebuilt from the E-0106 raw items for the 600 locked ids; for every id the recorded E-0108 production row has the same `doc` and the same input token count (`n_in`) as the raw item (asserted in `code/mkitems_p4.py`). The generator itself was not re-run (the raw items are its output).
- Projection: scoring 14,760 generations x 0.00088 GPU-h = 13.0 plus RULER-hard 3.0 = about 16 GPU-h. Used before this call about 6.4 (p2 about 2.8, p3 about 3.7); this call so far about 0.9 (smoke 0.6, launch). Total about 23 of 64 GPU-h; the cap is not reached, so no arm or seed was cut.

## Launch
Queue `/SSD/actquant_rloop/E-0168/queue_score.txt` (40 lines, one per (plan, block)); workers `code/queue168.sh G queue` on GPUs 0,1,3,4,5,6,7 (GPU 2 is held by another process with 4.5 GB the whole time; not used), logs `logs/queue_score_w*.out`, shard outputs `score/TAG.jsonl`, `score/pu_TAG.jsonl`, `TAG.mem.log`, `timing_TAG.jsonl`.
Line order = rounds; inside every round G7, DB7, A1, A1sham, B1: seed 162001 MATH b0, MATH b1, Zebra; seed 162002 MATH b0, MATH b1, Zebra; RULER b0, b1 (seed 162001, greedy). So at any time the five arms are equally complete (within one round). MATH 930 = two blocks of 465 (sorted by bin and id, alternating, so each block keeps the bin mix; manifests `items/MATH_b0.json`, `MATH_b1.json`, sha256 prefixes 6e7d2c1d7491939b / b7abf79327229365); ZebraLogic 546 = one block (`ZEBRA_MANIFEST.json`); RULER 600 = two blocks of 300 (`RULER_b0/b1.json`). Every job runs MF 512 (MATH, Zebra; MF 64 and one prompt per prefill for RULER). Cap 16,384, seed ids 162001 and 162002 (engine seed = seed + item idx). Resume: delete `claims/TAG` of an unfinished shard and start the worker again; `run168.py` skips item ids already in the rows file. A failed shard is rerun once after writing the cause into `jobs.jsonl`.
Run ids: `E-0168-p4-smoke4` (done), `E-0168-p4-score` (running); per-shard `E-0168-<plan>_<task>_s<seed>_b<k>` in gs15 `jobs.jsonl` (mirrored to the repo `jobs.jsonl`).

**Open point at the end of this call:** GPU 5 shows 8-10 GB from another process, so the worker on GPU 5 waits (it needs < 100 MiB) with the claim `DB7_math_s162001_b1`; that shard starts only when GPU 5 frees, and the other workers pass it. If it is still unclaimed-in-practice when the others finish (no `score/pu_DB7_math_s162001_b1.jsonl`), remove `claims/DB7_math_s162001_b1` and rerun it by hand on a free GPU with a one-line queue file; DB7 is then the last arm to complete on that block.

## Completeness check (no accuracy)
```
ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec aqrl_main bash -c "source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; python3 /SSD/actquant_rloop/E-0168/code/collect168.py /SSD/actquant_rloop/E-0168/score /tmp/x /tmp/y --check"'
```
(prints item counts per plan/task/seed, identical id sets, pooled cap-hit counts, duplicates; reads no accuracy). Complete means 930 / 546 items for every plan and seed and 600 RULER ids per plan.

## Analysis command (locked script; run after `--check` reports complete)
```
X=/SSD/actquant_rloop/E-0168; source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh
python3 $X/code/collect168.py $X/score $X/results/rows168.jsonl $X/results/ruler168.jsonl
python3 $X/code/analysis168.py $X/results/rows168.jsonl <repo>/experiments/E-0168/results/lock/forecast.json $X/results/analysis168.json $X/results/ruler168.jsonl
```
(`analysis168.py` sha256 9d68e6e1... in `LOCK.sha256.json`; `collect168.py` only joins the per-unit scores into its input format: capped rows get correct = 0.) Then read `analysis168.json` and compare with `forecast.json`; a later call applies the Decision rules.

## Deviations
1. **Three files differ from `LOCK.sha256.json`:** `code/patch168.py`, `code/serve168.sh`, `code/mkc168.py`. They are p2's later edits (git shows them as modified, not committed): patch168 adds the oracle's reference fit (used only by the `check=True` oracle), serve168 sets MF 64 and `E126_BPMAX=1` for RULER (p2 ruler smoke), mkc168 is a pivot-analysis helper. The files on gs15 have the same sha256 as the repo files. The codec files (`ref163.py`, `fitref168.py`, `run168.py`, `score168.py`, `queue168.sh`, `env168e.sh`) and all plans, manifests, forecasts and ledgers match the lock. I did not edit any locked file.
2. MATH and RULER are run as two blocks each (465 and 300 items) so the five arms spread over the GPUs; 465 rows are below the 512-row guidance, MF is 512 so the engine is full until the tail.
3. 7 GPUs, not 8 (GPU 2 occupied by another process).
4. The Zebra smoke item hit the cap in all five plans (see above); the plan `d` of p2 solved it.
5. RULER prompts were checked against the recorded E-0108 id, doc and `n_in`, not regenerated.
6. B1 is a near-copy of DB7 (2 heads differ) and A1 differs from the sham in 15+ heads, as p3 reported; the verdict can only measure these differences.

## Cleanup
Kept on gs15: `/SSD/actquant_rloop/E-0168/{plans,items,smoke4,score,claims,logs}`. Smoke Triton caches are removed by the queue script. Scratch files only in the session scratchpad. Nothing committed. GPUs are not released (jobs running); release lines follow when the queue ends.

status: launched

## PI note after launch (12-19 21:05)
The waiting worker of GPU 5 was stopped (own pid) and its claim `DB7_math_s162001_b1` removed (no rows had been written); the next free worker takes that shard in normal order, so the "Open point" above needs no hand rerun. GPUs 2 and 5 belong to another user's containers; `code/waitq168.sh` starts a worker there only once the GPU is free, without holding a claim.
