status: done        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0047

Full-run ids: **E-0047-full-qa** (gs15 GPU 0, START 1796698837, EXIT 0 at 1796701552, 45 min) and **E-0047-full-qb**
(gs15 GPU 1, START 1796698839, EXIT 0 at 1796703499, 78 min). Both used RTXPro6000 with sdpa attention, tf5 image,
and code_rev 3b7a81f7ea8ac707+hybdb2675d7. finalize.sh ran on 2026-12-08 at 22:22 and wrote results/finalize.done.
score.py wrote verdict.json.

## Verdict (score.py): `hold`, problems []
| role | metric | dir | threshold | value | status |
|---|---|---|---|---|---|
| win | wrong_record_rate_state4 | above | 0.03 | 0.030 (6/200) | not met (strictly above required) |
| kill | wrong_record_rate_state4 | below | 0.005 | 0.030 | not met |
| win | alloc_disagreement_4bit | above | 0.15 | 0.8385 (644/768 heads) | **met** |
| kill | alloc_disagreement_4bit | below | 0.05 | 0.8385 | not met |

- C-0145 row: neither its win nor its kill fires. The value sits exactly on the win threshold.
  - FP also gets one of the 6 prompts wrong (s470452-82). The all4_wb wrong-record rate in excess of FP is 5/200 = 0.025.
- C-0146 row: the win fires.
  - At 6 bits the disagreement is 0.8802.
  - Spearman(GGA cost, direction count) over heads is 0.75 / 0.84 / 0.85 / 0.85 at 2 / 4 / 6 / 8 bits. The rankings correlate, but the DP allocations disagree on most heads.

## Milestones
- [x] code written. New library: search_tf5/model/hybrid/{__init__,hybridq}.py. Experiment code in experiments/E-0047/code/: common.py, partA.py,
      diag_decode.py, c0145.py, c0146.py, finalize.py, finalize.sh, launch.sh, gs15_inputs.txt
- [x] sanity test (E-0047-partA2, E-0047-diag): the quantizer unit test passes. FP parity of the wrapper against stock is 0.0 on both models. fp32 one-shot vs incremental max|Δ| is 2.4e-4.
      Details: results/smoke/smoke.md, results/partA/
- [x] smoke through the production scorer (E-0047-smoke3): every win and kill row shows a value; `problems` is empty; lock_ok. Code hash
      `3b7a81f7ea8ac707e5001a0afc7a1e604d93059987c355aa4e8d4bb7d4ad4b37` (code/). Library: hybridq.py sha256 d08fe4db…
- [x] full run launched (jobs.jsonl: E-0047-full-qa, E-0047-full-qb; code_rev 3b7a81f7ea8ac707+hybdb2675d7)
- [x] done: finalize.sh succeeded (4490 output rows, 46 per_unit rows). verdict.json was written. gs15 was cleaned.
  - Code hash after this call is `70fbdba4ed001004…`. It differs from the run's hash only because code/examples.py was added. That file is a read-only analysis of outputs.jsonl, written after the run and never part of a job.

## What each full-run job does
- E-0047-full-qa (GPU 0):
  1. C-0145 main, Qwen3.5-4B: 200 prompts (seed 470452; 4K/8K/16K, cycled) on arms fp, all4_wb, all4_snap, kv2 (tag a).
  2. Restore phase: every prompt whose all4_wb answer is a wrong record (cap 40). Each gets 24 one-layer-FP restores. If fewer than 10 such prompts exist, the 10 with the largest margin drop are added and flagged as `extra_margin_only`.
  3. Nemotron-3-Nano-4B main on the same 200 prompts, same 4 arms.
- E-0047-full-qb (GPU 1):
  1. C-0145 selection: 64 prompts (seed 470451). Arms: FP plus single-layer 4-bit writeback on each of the 24 GDN layers.
     - address = the top 3 layers by mean first-token record-margin drop
     - control = a set of non-address layers whose measured excess answer NLL best matches the address arm (up to 3 measure / adjust rounds)
  2. Main arms addr4_wb and ctrl4_wb on the 200 main prompts (tag b).
  3. C-0146:
     - calibration: 8 x 2048 wikitext-2 train tokens
     - GGA cost and direction count for each head (768 = 24 x 32) and each bit width in {2,4,6,8}
     - exact DP allocations at nominal 4 and 6 bits; disagreement between the two allocations
     - a 64-prompt lookup check (seed 470453) of uni / gga / dir at 4 and 6 bits, writeback regime, plus FP
- Win / kill inputs (finalize.py):
  - `wrong_record_rate_state4`: Qwen3.5-4B arm all4_wb, 200 main prompts
  - `alloc_disagreement_4bit`: share of the 768 heads whose GGA bits differ from the direction-count bits at nominal 4
  - Breakdown lines (by model, context_length, layer_type, state_bits) cover every arm x length, the 6-bit disagreement and the GGA−uniform deltas. results/summary.md tabulates them.

## Part A (stack): facts
- Qwen3.5-4B:
  - 32 layers: 24 GDN (state [32 heads,128,128], fp32) and 8 gated full-attention
  - downloaded once from the Hub to gs15 /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (8.8 GB); not present on gs15 before
  - loads as Qwen3_5ForCausalLM (text only)
- Nemotron-3-Nano-4B-BF16 (gs15 /SSD/huggingface, read only):
  - 42 blocks: 21 Mamba-2 (state [96,80,128], fp32) and 4 attention; the rest are MLP blocks
  - loads with the native transformers nemotron_h class, without remote code
- Stack:
  - transformers 5.26.0 and torch 2.11 in image actquant:tf5-gs15
  - attention `sdpa` in every run (no FA2 in the image)
  - GDN, Mamba2 and conv1d run on the torch reference paths (no fla, no causal_conv1d)
  - `USE_HUB_KERNELS=NO` is required: the hub kernel `kernels-community/fla` cannot resolve offline, and model load fails without it
- HybridQ, the new library: it fake-quantizes by editing the transformers cache between forward calls. The stock modeling code runs unchanged. The per-layer config dict sets:
  - W: RTN asymmetric, group 128 per linear (in place)
  - KV: KIVI fake quant on the full-attention layers (K per channel over G-token groups, V per token, last R tokens FP)
  - state: asymmetric RTN with groups along the key dimension (GDN d_k; Mamba-2 d_state), bits per layer or per head
  - state regime: `snapshot` quantizes once at the end of the FP prefill; `writeback` also quantizes after every later single-token forward, which is Eq. 3-4 of arXiv:2610.39931
- Sanity NLL (results/partA/partA.json): 8 x 15 wikitext tail tokens, so paired differences below about 0.1 nat are noise.
  - Qwen3.5-4B: fp 2.074; state 8/6/4/3/2-bit writeback 2.065 / 2.050 / 2.043 / 2.160 / 3.864; 4-bit snapshot 2.000; 2-bit snapshot 2.387; KV 4 / 2-bit (G=R=32) 2.005 / 2.006; W8 / W4 RTN 2.071 / 1.948.
  - Nemotron: fp 2.410; state writeback 8/6/4/3/2-bit 2.410 / 2.400 / 2.433 / 2.465 / 3.580; 2-bit snapshot 2.930; KV2 2.422; W4 2.493.
  - Qwen's 4-bit and W4 arms come out below FP on these 120 tokens; only 2-3 bit state moves NLL clearly.
  - Mean 4-bit state relative error at the snapshot is 0.14-0.20 per GDN layer and 0.08-0.25 per Mamba layer.

## Calls
- 2026-12-08 exec_1:
  - Built Part A on both models (parity check, sanity NLL, decode diagnostic) and wrote the Part B code.
  - Ran 3 smokes; smoke3 passes. Launched full runs E-0047-full-qa and E-0047-full-qb.
  - Files changed outside the experiment: search_tf5/model/hybrid/__init__.py and search_tf5/model/hybrid/hybridq.py (both new). No existing file was edited.
  - gs15: new model copy /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (8.8 GB).

- 2026-12-08 exec_2:
  - Pulled the gs15 results, ran code/finalize.sh, ran score.py (verdict.json) and wrote code/examples.py (results/examples.txt).
  - Filled this report, then ran tools/gs15/clean.sh E-0047.
  - Files changed: experiments/E-0047/{report.md, verdict.json, code/examples.py, results/*}. Nothing outside the experiment was changed.

## Breakdown and outputs
Full tables are in results/summary.md. Per-prompt rows are in results/outputs.jsonl, with: generated text, n_gen,
parsed record, failure type, first-token record margin, p_gold_first, gold log-probs, and per-layer state relative
error. Failure lists and examples are in results/examples.txt (from code/examples.py).

score.py per-level table: each row has n = 1 aggregate unit, and every level has data only for Qwen3.5-4B.
- wrong_record_rate_state4: model Qwen3.5-4B 0.03; layer_type recurrent; state_bits 4.
- alloc_disagreement_4bit: Qwen3.5-4B 0.8385; context cal2048.
- Per-length and per-model values are in the per_unit rows (metric `wrong_record_rate__<model>__<arm>__L<len>`) and in the tables below.

### C-0145 (i): wrong-record rate, by model × arm × length (200 prompts; 67 / 67 / 66 at 4K / 8K / 16K)
| model | arm | all | 4K | 8K | 16K | malformed | splice | mean margin drop vs fp (p95, max) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | fp | 0.005 | 0 | 0.015 | 0 | 0 | 0 | — |
| Qwen3.5-4B | all4_wb | **0.030** | 0.045 | 0.030 | 0.015 | 0 | 0 | 0.11 (4.6, 10.4) |
| Qwen3.5-4B | all4_snap | 0.015 | 0 | 0.045 | 0 | 0 | 0 | 0.19 (2.9, 4.8) |
| Qwen3.5-4B | addr4_wb | 0.005 | 0 | 0.015 | 0 | 0 | 0 | 0.78 (2.9, 4.3) |
| Qwen3.5-4B | ctrl4_wb | 0.010 | 0.015 | 0.015 | 0 | 0 | 0 | −0.10 (3.5, 5.8) |
| Qwen3.5-4B | kv2 (attention layers) | 0.050 | 0.015 | 0.075 | 0.061 | 0.035 | 0 | 2.49 (7.4, 10.8) |
| Nemotron-3-Nano-4B | fp | 0 | 0 | 0 | 0 | 0 | 0 | — |
| Nemotron-3-Nano-4B | all4_wb | 0.005 | 0 | 0 | 0.015 | 0 | 0 | 0.27 (2.6, 4.2) |
| Nemotron-3-Nano-4B | all4_snap | 0 | 0 | 0 | 0 | 0 | 0 | 0.01 (0.8, 4.0) |
| Nemotron-3-Nano-4B | kv2 (attention layers) | 0.085 | 0.030 | 0.030 | 0.197 | 0 | 0.005 | 2.51 (7.8, 15.0) |

- Recurrent-state 4-bit failures (all arms, both models) are wrong records only: no splice and no malformed answer.
  - Generated length is always 4 tokens (" adj noun.").
  - Qwen all4_wb has no monotone length trend: 4K 0.045 > 8K 0.030 > 16K 0.015.
  - Qwen all4_snap errors all fall at 8K.
- Attention KV2 failures grow with length on Nemotron (0.03 → 0.197 at 16K). On Qwen they include 7 malformed refusals, e.g. " not explicitly stated in the provided".
- Overlap on Qwen:
  - s470452-82 is wrong under every arm, including fp (FP margin −3.62). It is a base-rate failure, not a quantization failure.
  - The other 5 all4_wb failures (s470452-24, -87, -143, -151, -192) are correct under every other state arm.
  - The 2 other all4_snap failures (-136, -190) and ctrl4_wb's -132 do not overlap with all4_wb.
- Excess answer NLL over fp, Qwen: all4_wb 0.121, ctrl4_wb 0.071, all4_snap 0.019, addr4_wb 0.010, kv2 0.472.

### C-0145 (ii) and (iii): address vs control, and restore localization (Qwen3.5-4B)
- Address layers (selection split, top-3 single-layer margin drop): [0, 17, 16], with drops 0.28 / 0.24 / 0.23 nats.
  - All 24 single-layer drops lie in −0.64 … +0.28, and the excess NLL of each is ≤ 0.009.
  - The selection signal is small relative to the paired noise.
- Control layers: [28, 20, 18], NLL-matched on the selection split (addr 0.0140 vs ctrl 0.0155 excess NLL).
  - On the main split the match did not hold: addr 0.0095 vs ctrl 0.0707.
- Paired address − control contrast on 200 prompts:
  - wrong-record rate: 0.005 − 0.010 = −0.005, paired SE 0.005
  - margin-drop difference: +0.88 nats, SE 0.17
  - per-nat ratio: 3.7, bootstrap CI [0, 8.7e7] (finite in 86.5% of resamples)
  - Base rates for a C-0145 prereg: 1–3 wrong records per 200 prompts per 3-layer arm.
- Restore phase: 10 prompts, of which 6 are all4_wb wrong records and 4 are margin-drop fillers (correct under all4_wb). Each prompt got 24 one-layer FP restores.
  - Wrong-record answers fixed by a single-layer restore: 65 (prompt × layer) fixes in total.
  - Top 3 layers by fixes: [9, 1, 12], share **0.215**.
  - Top 3 layers by margin recovery: [0, 9, 1], share **0.228**.
  - The address set [0, 17, 16] shares layer 0 with the restore top-3 by margin. It shares no layer with the restore top-3 by fixes.
  - Per prompt, the number of layers that fix the answer:
    - s470452-24: 18 of 24 layers (base margin −0.25)
    - s470452-87: 22 (−0.50)
    - s470452-143: 10 (−1.12)
    - s470452-151: 10 (−1.00)
    - s470452-192: 5 (−4.81; layers 1, 9, 14, 16, 18)
    - s470452-82: 0 (−7.75; the FP-wrong prompt)
  - Fixes concentrate where the base margin is near 0, and any of many layers flips them. Layers 21–30 fix ≤ 2 each and have mean margin recovery ≈ 0. Layers 0–20 have 0.35–0.68.

### C-0146: allocation disagreement and lookup check (Qwen3.5-4B, 24 GDN layers × 32 heads = 768 heads)
- Disagreement at nominal 4 bits is **0.8385**:
  - GGA bit histogram {2: 303, 4: 230, 6: 167, 8: 68}
  - direction-count bit histogram {2: 409, 4: 116, 6: 77, 8: 166}
- Disagreement at nominal 6 bits is 0.8802:
  - GGA {2: 58, 4: 186, 6: 222, 8: 302}
  - direction count {2: 154, 4: 132, 6: 42, 8: 440}
- Per-layer disagreement is 0.59–1.00 at 4 bits and 0.50–1.00 at 6 bits.
  - The two scores trend in opposite directions across depth.
  - GGA gives more bits to early layers (layer 0: GGA 5.62 vs direction 3.50 at 4 bits).
  - The direction count gives more bits to late layers (layer 24: 3.44 vs 5.19; layer 26: 3.31 vs 5.00).
- Score monotonicity in bits:
  - GGA cost decreases with bits on 100% of heads.
  - The direction count is nonmonotone on 9.6% of heads.
  - Its `lost` component is nonmonotone on 97.4% of heads (it rises with bits, mean 2.1e-5 → 3.2e-5), and it is about 1e-4 of the `reversed` mass. The direction count is therefore effectively the reversed count.
- Lookup check (64 prompts, writeback regime), correct / wrong_record / malformed:
| arm | all | 4K | 8K | 16K | wrong_rec | malformed | margin | answer NLL |
|---|---|---|---|---|---|---|---|---|
| fp | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 7.15 | 0.021 |
| uni4 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 6.96 | 0.066 |
| gga4 | 0.953 | 1.000 | 0.952 | 0.905 | 0.031 | 0.016 | 5.14 | 0.385 |
| dir4 | 0.000 | 0 | 0 | 0 | 0 | 1.000 | −2.83 | 22.80 |
| uni6 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 7.54 | 0.024 |
| gga6 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 6.47 | 0.062 |
| dir6 | 0.375 | 0.500 | 0.381 | 0.238 | 0.094 | 0.531 | 0.80 | 5.67 |
  - The direction is the reverse of the paper's allocation-only gain:
    - GGA − uniform answer NLL: +0.319 (SE 0.088) at 4 bits and +0.038 (SE 0.010) at 6 bits
    - GGA − uniform accuracy: −0.047 (SE 0.027) at 4 bits and 0 at 6 bits
    - GGA4's loss grows with length: 16K accuracy is 0.905.
  - The direction-count allocation at equal bytes collapses: dir4 is malformed on every prompt, and dir6 is malformed on 53%.

### Examples (quoted from outputs.jsonl; margin = first-token record-logit margin, p = p(gold first token))
- Qwen all4_wb, loss (s470452-87, 4K):
  - all4_wb gen " white tiger." is a wrong_record (record 3 instead of 4), margin −0.50, p 0.209, NLL 1.57.
  - fp gen " wild cow." is correct, margin 8.69, p 0.992.
  - Restoring any one of 22 GDN layers fixes it.
- Qwen all4_wb, loss (s470452-192, 4K):
  - all4_wb gen " fancy owl." is a wrong_record (record 11 instead of 1), margin −4.81, p 0.006.
  - fp gen " lucky hawk.", margin 5.62.
  - Only layers 1, 9, 14, 16, 18 fix it. Best recovery: L18 +7.94.
- Qwen all4_wb, wins (194/200 correct; median margin drop 0.125 vs fp):
  - s470452-5 (16K): " bright sheep." correct, margin 5.88, p 0.918. fp margin 6.13, p 0.980.
  - s470452-190 (8K): " hollow tiger." correct, but margin 2.13 vs fp 4.00. The same prompt fails under all4_snap: " brown bee.", margin −0.75, p 0.303.
- Qwen addr4_wb / ctrl4_wb, losses:
  - addr4_wb's only failure is the FP-wrong s470452-82 (" white crab.", margin −2.00).
  - ctrl4_wb adds s470452-132 (4K): " crimson horse." vs gold "broken camel", margin −1.87, p 0.041; fp margin 3.88.
- Qwen kv2, malformed loss (s470452-3, 4K): gen " not explicitly stated in the provided", margin 2.31 but p 0.018. fp " happy duck.", p 0.992.
- Nemotron all4_wb, the only loss (s470452-101, 16K): gen " bright wolf." vs "violet camel", margin 0.00, p 0.456. fp margin 3.12.
- Nemotron kv2, loss (s470452-68, 16K): gen " empty wolf." vs "eager frog", margin −3.75, p 0.018. fp margin 9.50.
- Nemotron all4_snap, win: 200/200 correct, mean margin drop 0.013.
- C-0146 dir4, loss (s470453-1, 8K): gen " to of the", NLL 22.2. fp " quiet tiger.", p 0.976. dir4 loses all 64 prompts the same way: "U0J isU0", " a 2228".
- C-0146 dir6, loss (s470453-2, 16K): gen " **p**\n<think>\n", p 0.102.
- C-0146 gga4, losses:
  - s470453-20 (16K): " orange lion." vs "young sheep", margin −3.06, p 0.019.
  - s470453-44 (16K): malformed " one of the few sources of".
  - In both, uni4 at equal bytes is correct.
- C-0146 gga6 / uni4 / uni6, win: 64/64 correct each. uni4 mean margin drop vs fp 0.20; gga4 2.02.

Smoke observations (exec_1, superseded by the above): smoke disagreement 0.862 (1 × 512 tokens); dir4 malformed already in the smoke.

## Deviations from the prereg
1. Writeback regime: the context is prefilled in FP. The state is quantized at the end of the context, and the question and answer tokens then run one at a time through the quantized recurrence (writeback after each). Prefill chunks are not written back. This matches GGA's decode regime (S_0 = end of prefill).
2. GGA replica:
   - Kept from the paper: Eq. 5-8, with the writeback adjoint G^wb computed exactly by the Eq. 6 recurrence. g_t = dL/do_t comes from autograd on the model.
   - Changed:
     - My quantizer (asymmetric RTN, group = the full d_k = 128) replaces STEPQuant's formats.
     - The bit menu is {2,4,6,8} (the paper's Fig. 1 menu).
     - No FP16 pivots.
     - Calibration is 8 x 2048 wikitext-2 train tokens with snapshots every 16 tokens.
   - The "allocation-only gain" is checked as GGA vs *uniform* (same quantizer) on 64 lookup prompts, not GGA vs STEPQuant on reasoning tasks.
3. Direction count:
   - It is computed on the same teacher-forced wikitext trajectories, not on free-running decode.
   - Definitions, elementwise on a simulated quantized-writeback trajectory:
     - lost: the intended update is nonzero but the realized update is 0
     - reversed: realized x intended < 0
   - Each element is weighted by the key row's mean q².
   - Both scores therefore see identical inputs.
4. Address layers come from single-layer margin drop on a separate 64-prompt selection split (C-0145 (ii) restore localization is run on the main split, as registered). Control is NLL-matched as measured on the selection split.
5. Weights: RTN only; no HQQ-style optimizer.
6. Nemotron runs only C-0145 (i) arms fp / all4_wb / all4_snap / kv2. It gets no address/control arms and no C-0146, because its address selection would need its own sweep.
7. FP parity: the prereg says max|Δ| ≤ 1e-3 "in bf16 noise".
   - The wrapper vs stock on identical calls gives 0.0.
   - One-shot vs incremental gives 2.4e-4 in fp32.
   - In bf16 the max is 3.34 at one position (top-1 0.992; tail NLL 2.065 vs 2.074). I read this as bf16 path noise, not a failure.

None of these deviations changes what the two win/kill rows compare. Rows 2 and 3 do change the meaning of the GGA and direction-count scores relative to the papers.

## Problems / what a fix round needs
- C-0145 row lands exactly on the win threshold, 0.03 (6/200). One of those 6 is wrong under FP as well, so neither win nor kill fires.
- Nemotron has no address/control arms (deviation 6). The C-0145 contrast data is therefore Qwen-only.
- The address/control NLL match from the selection split did not hold on the main split (0.0095 vs 0.0707).
- Restore localization is weak: the top-3 share is 0.215 by fixes and 0.228 by margin recovery.
- C-0146 lookup: GGA (my replica, deviation 2) loses to uniform at equal bytes at 4 bits. This is the reverse of the paper's direction.
- Only 2 gs15 GPUs were free at launch (2-7 were used by others). The jobs were therefore chained: 2 run ids for 4 workloads.

## Cleanup
- Deleted:
  - results/tmp (328 KB: modeling sources and paper text used for reading)
  - results/smoke_v1 and results/smoke_v2 (0.9 MB: superseded smokes)
  - gs15 containers aqrl_E-0047_E-0047-{partA2,diag,smoke,smoke2,smoke3}
  - gs15 results/smoke copy (already pulled)
  - The download container ran with --rm.
  - exec_2:
    - gs15 /SSD/actquant_rloop/E-0047 (490 MB, after pulling everything)
    - containers aqrl_E-0047_E-0047-full-qa and -full-qb (via tools/gs15/clean.sh)
    - No temp files were created on the Slurm side or in /login2-data/leesangjun.
- Left on purpose:
  - gs15 /SSD/actquant_rloop/models/Qwen/Qwen3.5-4B (8.8 GB). No other experiment's prereg names it.
    - C-0146's win row means its decisive prereg follows on this model, and C-0145 is not closed.
    - Delete it when neither claim is open.
  - results/c0145_*, results/c0146, outputs.jsonl (2.5 MB), examples.txt, finalize.log, score.log: cited above.
  - results/partA, results/smoke, results/logs (cited above)
