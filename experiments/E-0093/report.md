status: running   # call exec_16 (step 15 fix): the smoke failure was the check's coverage (prompts too short to complete a K group; fk = 128), not the engine. With the check fixed, the smoke PASSES: K and V storage exact at s 0 / 100, both re-quantized and after-switch. Bench (c) / (d) done on GPU 7. Full acceptance: (k) bitwise 4 / 4 and (a) exact (K and V max |diff| 0 at s 0 / 200, 8 prompts) are done; (b) / (g) are still running as E-0093-s15accept (GPU 6, pid 695329). (c): arena / formula 1.0048, but total peak / (W + formula) 1.106. (d): pg 567 / 502 tok/s vs sw 612 / 594. See "Step 15 fix".

# Report E-0093

## Step 15 fix (call exec_16): K coverage of check (a); full acceptance on GPUs 6 / 7 — status: running (acceptance pending; smoke, (c) and (d) done)

### Cause of the exec_15 smoke FAIL: the check's coverage, not the engine
- SINK = 8 and kg = 128 give fk = 128. K positions [0, 128) are the bf16 K sink, so the first packed K group is [128, 256). It exists only once N ≥ 256.
- The exec_15 smoke used prompts of 70 / 86 tokens with M 120, so N = 190 / 206 and ke = 128 = fk. Check (a) had no K group to compare, and every K field was None (`results/s15/smoke_exec15_fail/pg_storage_per.json`: k_n missing on all 72 rows of each s). V was compared and matched exactly.
- Engine: **unchanged** (`engine93pg.py`, `fake93pg.py` untouched).

### Changes (all in `code/`)
- `accept93pg.py`: new `--tests i,j` selects test prompts by index. Without the flag the run is the same as before.
- `check93pg.py`: an (a) row now fails unless all four coverage fields are non-None: K re-quantized, K after switch, V re-quantized, V after switch. A run without K groups can no longer pass.
- `lane93pg2.sh` (new): lane on a given GPU (6 / 7) with lock `results/logs/gpu<G>.lock`, in modes smoke / accept / bench. The commands are those of `lane93pg.sh`.
- Code hash: `8a73b13ccc61ddf28e171a738aa485a3d55e7c1d64e6fcd49a0bbe196229c9d6`. Smoke, accept and bench all run this hash.

### Smoke (E-0093-s15smoke2, GPU 6, 195 s, rc 0): PASS. Details in `results/s15/smoke/smoke.md`
- **Setup:** tests 3 / 4 (348 / 929 tokens), M 240, s ∈ {0, 100}, B 1 / 8, ntok 260, switch S 100 for (b) / (g).
- **(a) storage:** all 36 layers × 2 prompts × 2 s. K max |diff| 0 and V max |diff| 0. Exact fraction 1.0 on each of four regions: K re-quantized, K after switch, V re-quantized, V after switch.

| test | n | s | switch at | K re-quantized | K after switch |
|---|---|---|---|---|---|
| 3 | 348 | 0 | 348 | [128, 256) (prefill) | [256, 512) |
| 3 | 348 | 100 | 448 | [128, 384) (prefill) | [384, 512) |
| 4 | 929 | 0 | 929 | [128, 896) (prefill) | [896, 1152) |
| 4 | 929 | 100 | 1029 | [128, 896) (prefill) + [896, 1024) (quantized in decode at KV4, then re-quantized) | [1024, 1152) |

- **(k) known answer:** pg with s ≥ L vs engine93sw w4kv4, B 1, forced. Bitwise on 3 / 3 runs (predicted difference 0, observed 0).
- **(b):** B 1 vs B 8 bitwise; B 1 graph vs no-graph bitwise. No NaN steps.
- **(g) packed vs fake93pg logits, max / median |diff|:**

| test | before switch | after switch | argmax agreement before / after |
|---|---|---|---|
| 3 | 2.25 / 0.375 | 16.03 / 1.125 | 0.990 / 1.000 |
| 4 | 1.94 / 0.31 | 5.81 / 1.03 | 0.990 / 0.975 |

### (c) peak memory vs formula, (d) speed (E-0093-s15bench, GPU 7, rc 0, `results/s15/bench_pg.json`, `bench_sw_*.json`)
Setup: B 24, p 832, L 16,384, s 12,416. T4 = 13,312 and T2 = 17,280.

- **Memory:**

| quantity | bytes | ratio |
|---|---|---|
| weights (allocated after build) | 6.159 G | |
| arena (packed KV, both phases) | 12.514 G | arena / formula B·max(KV4(p+s), KV2(p+L)) = **1.0048** |
| formula KV (B × 518.9 MB) | 12.454 G | |
| fixed non-arena (sink / ring 32 rows, masks; as every engine93 engine) | 1.277 G | |
| peak allocated (alloc → KV4 at p+s → switch of 24 rows → KV2 at p+L) | 20.588 G | peak / (W + formula) = **1.106**; peak / (W + formula + fixed) = **1.035** |
| transient above post-alloc | 0.638 G | |
| static KV4 at p+L / static KV2 at p+L, for reference | 16.18 G / 8.57 G | |

- The 1 % criterion holds for the arena (0.48 %). It does not hold for the total peak: +10.6 % over W + formula, or +3.5 % with the fixed raw buffers counted. The remainder is the 0.64 GB transient (activations, workspace, graph pool, switch temporaries).

- **Speed, B 24, tok/s (GPU ms per step: other / gemm / attn):**

| state | engine93pg | engine93sw |
|---|---|---|
| all rows KV4, ctx 13,240 (pg) / 13,376 (sw w4kv4) | 567 (9.50 / 6.90 / 23.79) | 612 (7.10 / 6.72 / 23.50) |
| all rows KV2, ctx 17,207 (pg) / 16,384 (sw w4kv2) | 502 (9.49 / 6.89 / 28.24) | 594 (7.14 / 6.76 / 25.21) |
| half KV2 at 16K, half KV4, ctx 17,167 | 464 (9.52 / 6.90 / 26.05) | — |
| sw w4kv4 at 16,384, for reference | — | 542 (6.86 / 6.55 / 27.93) |

- Compared with sw, "other" is higher by about 2.4 ms per step in every state. The pg contexts are not the same as the sw contexts (17,207 vs 16,384).
- The switch step (all 24 rows re-quantize 13,248 positions) takes 2.29 s, which is 0.095 s per row.

### Full acceptance (E-0093-s15accept, GPU 6, pid 695329, log `results/logs/E-0093-s15accept.log`): running
- **Done so far (from the log, at about 1,000 s):**
  - **(k) known answer:** pg with s ≥ L vs sw w4kv4, B 1, 1,024 forced tokens. Bitwise on 4 / 4 prompts (0, 1, 2, 7).
  - **(a) storage, M 400, 8 prompts × 36 layers = 288 rows per s, all 8 switched:**
    - s = 0 and s = 200: K max |diff| 0 and V max |diff| 0.
    - Exact fraction min 1.0 on K re-quantized, K after switch, V re-quantized and V after switch.
    - v_exact_min prints as 0.99999994. This is float32 rounding of the mean, since V max |diff| is 0.
  - **(a) passes.**
- **Pending at hand-over:**
  - (b) B 1 vs 8 vs 24 bitwise, and graph vs no-graph;
  - (g) packed vs fake logits.
- The next call reads `python code/check93pg.py results/s15` once the log ends with EXIT, fills in (b) / (g) and the examples, and sets the status.
- Command: `accept93pg.py --ntest 8 --ntok 1024 --M 400 --S 384 --Sa 0,200 --Bs 1,8,24 --nog 2`, then `check93pg.py results/s15`. Prompts 3-7 are > 128 tokens, so K is covered. The new coverage rule applies.
- Outputs: `results/s15/pg_summary.json`, `pg_storage_per.json`, `pg_steps.json`. `python code/check93pg.py results/s15` prints the table.

### Calls
- 2026-12-10 · exec_16 (step 15 fix):
  - Diagnosed the K-None failure (coverage).
  - Edited `code/accept93pg.py` (`--tests`) and `code/check93pg.py` (coverage rule); added `code/lane93pg2.sh`.
  - Moved the failed exec_15 smoke to `results/s15/smoke_exec15_fail/`.
  - Ran smoke2 (pass) and bench on GPU 7; launched the acceptance on GPU 6.
  - Wrote `results/s15/smoke/*`, `results/s15/bench_*.json`, jobs.jsonl lines and this section. Nothing outside E-0093 was changed.

### Cleanup
- Left on purpose: Triton caches `/SSD/actquant_rloop/E-0093/triton16_6` (used by the running acceptance) and `triton16_7`, plus `triton15` from exec_15. The next call deletes all three after the acceptance ends.
- Left on purpose: `results/s15/smoke_exec15_fail/` (the evidence for the failure).

## Step 15 (call exec_15, PI decision Q-038): engine93pg — progressive KV (E-0089 arm 6) in the packed engine — status: smoke_pending
New files only, all in `code/`: `engine93pg.py` (subclass of engine93sw), `fake93pg.py` (subclass of fake93k3), `unit93pg.py`, `accept93pg.py`, `check93pg.py`, `bench93pg.py`, `lane93pg.sh`. No existing engine and nothing outside E-0093 was edited.
Code hash (code/ without `__pycache__`): `a416322f9fb906772b13202741383ab4c0fd84fbbca0f4225ae3e70043da5ae0`.

### What the engine does
- **Schedule.** Per row: the cfg's KV (W4 + KV4 for arm 6) for the first s generated tokens. After the step that stores generated token s, the row's whole packed cache is re-quantized to KV2, and every later K group / V token is stored at 2 bits. The residual window (K ring 128, V ring 256, sinks) is unchanged.
  - s = 0 switches right after prefill. s >= L never switches (static KV4).
- **Re-quantization rule.** The fake path's (`fake93pg.requant`): its stored bf16 values x4 = deq4 @ H^T are quantized again with the same KIVI / Hadamard rule at 2 bits:
  - K: per channel, over the quantized groups [fk, ke);
  - V: per token, over [SINK, ve);
  - one call each.
  - The packed path (`engine93pg.requant`) rebuilds x4 from its KV4 codes with the same bf16 arithmetic (deq_t, then @ H^T), then applies the same Q2(x4 @ H).
- **Memory.** One int32 arena per (layer, row) of max(KV4 layout words at T4, KV2 layout words at T2) words, with T4 = round128(p + s) and T2 = round128(p + L).
  - Both layouts (codes + bf16 scales + bf16 mins, K and V) are strided views of the same arena. The KV2 data overwrites the KV4 bytes in place: per layer, everything is read before anything is written.
  - Arena rows = B. They are not padded to the 32-row slice: pad rows of a slice mirror the first row's writes (same row, index and value).
  - So the packed bytes per row are max(KV4(p + s), KV2(p + L)), up to the 128-token rounding.
  - The raw sink / ring buffers stay at 32-row slices, as in every engine93 engine.
- **Batch invariance.** The attention kernel `_attn_pg` is engine93sp3's `_attn_sk3` line for line, plus two changes: arena row strides, and a phase gate.
  - It is launched once per phase: KV4 views at TMAX = T4, then KV2 views at TMAX = T2.
  - Each launch skips the rows of the other phase (per-row phase tensor), so every row is computed by exactly one launch with sp3's split, whatever the other rows' phases.
  - Writes of the V token: per row, the inactive layout writes back its own old value.
  - The switch is eager, per row, after the step (after the step's K-group quantization).
- **Graph warm-up.** engine93s backs up the KV buffers around the graph warm-up. engine93pg does not: every write of the body is idempotent for the same inputs. The backup would be a ~5 GB transient at 16K, which would break the peak formula.
  - This is checked as graph vs no-graph, bitwise, in (b).
- **Scope.** No ThinK pruning (asserted; arm 6 is W4 + uniform KV). Prompt length <= p (asserted).

### Done in this call (CPU only)
- **Kernel unit test (`unit93pg.py`, Triton interpreter on CPU, `results/s15/unit_cpu_interp.json`): pass.** Random codes and scales; 3 rows:
  - row 0 in phase KV4 (T4 512);
  - row 1 in phase KV2 (T2 1,024);
  - row 2 is a pad row reading the clamped row.
  - Results: PM / PL / PA of rows 0 and 1 are bitwise equal to the sp3 kernel on contiguous buffers holding the same data (max abs 0). The alias round trip is exact. Chunks of row 0 beyond its length stay untouched (the gate works).
  - Expected value: bitwise; tolerance 0.
- No GPU test has run yet. At 21:03 UTC all 8 GPUs had a process: E-0094 lanes on 0-4 (locks gpu0-4), E-0091 on 5-7.

### Lane E-0093-s15lane (pid 693240, log `results/logs/E-0093-s15lane.log`), running, waiting for a GPU
Order of `code/lane93pg.sh`:
1. **Wait for an empty GPU** in a sleep-300 loop: no compute process, < 1 GB used, and no `gpu<N>.lock` in any experiment. Then take `results/logs/gpu<N>.lock` (released at exit).
2. **`unit93pg.py` on the GPU.**
3. **Smoke:** `accept93pg.py --ntest 2 --ntok 200 --M 120 --S 64 --Sa 0,50 --Bs 1,8 --nog 1`.
   - `check93pg.py` writes `results/s15/smoke/smoke.md` (expected / actual / tolerance per check).
   - The lane stops (rc 3) unless every check passes.
4. **Acceptance:** `accept93pg.py --ntest 8 --ntok 1024 --M 400 --S 384 --Sa 0,200 --Bs 1,8,24 --nog 2`, on prompts and fillers as accept93sp3 (3 short, 5 of 300-3,000 tokens). Checks:
   - **(k) known answer:** pg with s >= L must equal engine93sw on w4kv4 bitwise (forced tokens, B 1, 4 prompts).
   - **(a) storage:** the raw K / V the packed run received go through the fake rule. That is KV4 for the first n0 + s positions, then `fake93pg.requant`, then KV2 from raw. The packed KV2 storage (dequantized, un-rotated) must match it with max |diff| = 0 at s = 0 and s = 200 (M 400 steps). The comparison is split into requantized positions and positions quantized after the switch.
   - **(b) batch invariance:** B 1 vs B 8 / 24 bitwise, plus graph vs no-graph at B 1.
     - The B 24 queue has fillers with their own caps (40-900), so rows enter, and switch, at different global steps. s = 384; p = round128 of the longest prompt in the queue.
   - **(g) logits:** packed vs fake93pg (forced to the fake's greedy tokens), with gap, argmax agreement and margins before and after the switch, and examples of disagreements.
5. **`bench93pg.py` (c) + (d)**, B 24, p 832, L 16,384, s 12,416.
   - **Where s = 12,416 comes from:** the latest multiple of 128 with KV4(p + s) <= RES · (kv2 + kv4) / 2 + 0.01 · T24a / B. That is the 1.01 × T24a cap, with T24a taken as the formula midpoint of W4+KV2 and W4+KV4. The limit is p + s <= 13,375.99.
     - This is my derivation, not E-0094's locked arm-6 pick.
   - **Peak:** measured over alloc → decode at context p → decode at p + s − 48 (KV4) → the switch step (all 24 rows re-quantize over 13,248 positions) → decode at p + L − 48 (KV2). Reported against:
     - W + B × max(KV4(p+s), KV2(p+L)), the kvlayout bytes / token;
     - the same plus the fixed non-arena allocations (rings, masks);
     - arena / formula.
   - **Speed:** tok/s and GPU ms by kernel class in three states: all rows KV4 at p + s, all rows KV2 at 16K, and half / half.
   - **Then `bench93sw.py`** for sw:w4kv2 (B 24, ctx 16,384) and sw:w4kv4 (ctx 13,376 and 16,384) for the tok/s comparison.
- Expected wall time once a GPU is free: about 1 h (smoke ~5 min, acceptance ~30 min, benches ~15 min). Cap 4 GPU-h.

### What the next call does
- Read `results/s15/smoke/smoke.md` and `results/s15/pg_summary.json` (`check93pg.py results/s15` prints the table), `bench_pg.json` and `bench_sw_*.json`.
- Fill in the (a)-(d) tables and the examples, and set the status.
- If the lane stopped at rc 2 / 3, the log names the failing check.

### Breakdown and outputs (step 15)
- Not yet: no GPU result. Planned per-prompt × phase (before / after switch) gaps, per-s storage exactness (requantized vs later positions), per-B bitwise, and per-state speed, in `results/s15/`.

### Calls
- 2026-12-10 · exec_15 (step 15):
  - Wrote `code/{engine93pg.py, fake93pg.py, unit93pg.py, accept93pg.py, check93pg.py, bench93pg.py, lane93pg.sh}`, `results/s15/unit_cpu_interp.json` and this section; appended to jobs.jsonl.
  - Launched E-0093-s15lane.
  - Nothing outside E-0093 was edited. The brief's rule text names E-0086; I followed "This call" (E-0093 step 15).

### Cleanup
- **Deleted:** nothing of size (the CPU interpreter run left no cache; the scratch Triton cache dir did not persist).
- **Released:** briefly took `results/logs/gpu4.lock` while GPU 4 was empty, then released it when E-0094's lanes started there. Nothing ran on it.
- **Left on purpose:**
  - the lane (pid 693240) and its log;
  - `/SSD/actquant_rloop/E-0093/triton15` will be the lane's Triton cache. The next call deletes it after the lane ends.

## Step 12 (call 10, exec_10, PI decision Q-032 + user D-061): engine93sp3, deferred mask, 3-bit bit planes, kvlayout.py
New files, all in `code/`; nothing else changed. engine93sp2.py, fake93k.py and accept93sp2.py are untouched, because lane s11lane2 uses them.
- `engine93sp3.py`: a subclass of engine93sp2.Engine, plus the mixin `DeferMask` and the kernel `_attn_sk3`.
- `fake93k3.py`: fake93k plus the same `DeferMask`.
- `kvlayout.py`, `unit93sp3.py`, `accept93sp3.py`, `check93sp3.py`, `bench93sp3.py`, `lane93sp3.sh`.

### (2) Deferred mask (the same code in both paths: `DeferMask.prefill / step / _decide / _set_masks`)
The mask is decided at the row's first K-group quantization. Masks come from the same search_tf5 ThinK pruners, on the unrotated post-RoPE K / V and the last 32 queries.
- **Prompt n > 128:** decided at prefill over K[:n-128], as in step 11 (unchanged).
- **Prompt n = 128:** decided at prefill over K[:128]. The first group is quantized there; under the old rule (old_len 0) this row got no mask.
- **Prompt n < 128:** the row stays in the BF16 sink / ring. At the decode step that feeds its 128th token, the 128 token ids (prompt + generated) are re-run through the model at batch 1, using the same forward as prefill. The mask is taken from that forward exactly as for a 128-token prompt.
  - **My choice: the re-run supplies only the mask.** The brief does not fix where the queries come from, and the engine keeps no past queries. The stored K / V stay the decode-produced ring values.
  - The re-run is batch-1, so it is batch-invariant. It costs one 128-token forward per short row.
- **Ordering inside that step.**
  - Kept indices are set before the step. Nothing quantized is read at that step: kq_end = 0 and vq_end < SINK.
  - The packed K sink (< fk) is multiplied by m after the step. The fake path does the same in its per-layer loop, after attention.
  - V sink positions are masked when they leave the ring at the next step, as before.
- The n > R assert of engine93sp2 is gone.

### (2b) 3-bit bit planes (engine93sp3 `pack3 / unpack3`, kernel branch `KB == 3` / `VB == 3`)
- **Layout.** A run of 3-bit codes is a 2-bit plane (16 codes per int32, `code & 3` at shift 2i) followed by a 1-bit plane (32 codes per int32, `code >> 2` at shift i).
  - K, per channel and 128-token block: 8 + 4 = **12 words** (was 13 at 10 per word).
  - V, per token over Dv kept channels: ceil(Dv/16) + ceil(Dv/32) words. Dv 128 / 112 / 96 / 80 / 64 gives 12 / 11 / 9 / 8 / 6 words (10-per-word: 13 / 12 / 10 / 8 / 7).
  - 2 / 4 / 8 bits are unchanged.
- **Decode** is shift / mask only. The kernel loads the plane words of a BN tile as `[D, BN/16]` and `[D, BN/32]` vectors and reshapes them (K). For V the tiles are `[BN, 8]` and `[BN, 4]`. No word straddles.
  - The old 3-bit K path loaded one word per code (BN 128 is not a multiple of 10).
- **CPU unit check** (`results/s12/smoke/unit_cpu.json`): random codes, d ∈ {128 … 16}, b ∈ {2, 3, 4, 8}. Packed both ways and unpacked: **codes bitwise equal in all cases**. Word counts equal kvlayout's. The GPU repeat runs first in the lane.
- **Speed vs 10-per-word.** The lane benches sp3 vs sp2 on knap7 and grid344 at 16K, B 24, on the same GPU. The straddling layout (GPTQ / ExLlamaV2) is built only if the bit planes turn out slower.

### (3) `code/kvlayout.py`
- `kv_bytes_per_token(cfg, layout='sp3'|'sp2')` takes the per-layer kb / vb / kg / vg / kp / vp / think lists, in the format of the `[acc] cfg` log line and `engine93sp.set_arch_kv`.
- `formula_per_token(cfg)` is the func.py `_q_mem` formula. `raw_per_row()` is the fixed sink / ring bytes. `breakdown(cfg)` gives the bytes above the formula by cause.
- **Check against measured bytes** (step 11's engine93sp2 buffers, from `results/s11/lane_killed.log`):

| cfg | measured sp2 | kvlayout sp2 | kvlayout sp3 | formula | sp2 / formula | sp3 / formula | sp3 excess: partial V groups |
|---|---|---|---|---|---|---|---|
| knap7 | 20,260 | **20,260** | 19,596 | 19,480 | 1.0400 | **1.0060** | 116 B |
| grid344 | 21,524 | **21,524** | 20,732 | 20,608 | 1.0445 | **1.0060** | 124 B |

  - raw_per_row = 38,928,384 B, equal to the measured value.
  - The sp3 values are predictions until the lane measures them. accept93sp3 asserts exact equality, `kv_bytes.exact_sp3`.
  - The 3-bit word padding (knap7: K 600 + V 64 B; grid344: K 696 + V 96 B) disappears. What remains is the partial last V scale group (4 B per group vs fractional in the formula).
- **grid344 breakdown (Step 11 item (3)):** K 3-bit word padding 696 B, V word padding 96 B, partial V groups 124 B. Without the 3-bit padding, sp2 / formula = 1.006.

### (4) Acceptance (lane E-0093-s12lane, `code/lane93sp3.sh`, log `results/logs/E-0093-s12lane.log`, outputs `results/s12/`)
- **Order:**
  1. Wait for an empty GPU (two checks 300 s apart, mkdir lock `results/logs/gpu<g>.lock`).
  2. `unit93sp3.py cuda`.
  3. **Smoke:** accept93sp3 knap7, 160 tokens, B 1 / 24, gated by `check93sp3.py`. The lane stops on any failed check (rc 2).
  4. accept93sp3 on knap7, then grid344: 1,024 tokens, B 1 / 8 / 24 / 128.
  5. bench93sp3: sp3 / sp2 × knap7 / grid344, 16K, B 24, profiled.
- **Prompts.** 3 single MATH-500 problems as they are, at ≤ 128 tokens (one each from the length bands ≤ 80, 81-110, 111-128). One prompt of about 300 tokens. Four prompts > 512 tokens (600-3,000). B 24 / 128 fillers: half single problems as they are, half joined 130-1,500-token prompts.
- **Checks** (`check93sp3.py`, written to `results/s12/check_<cfg>.md`):
  - (a) After prefill plus 200 forced decode steps in both paths: masks equal; stored K / V exact fraction = 1 (tolerance 0), including the short rows; pruned channels zero in both. For prompts > R: codes / scales equal to engine93sp2's 10-per-word codes. Logit gap and argmax agreement per prompt are reported, split into before / from the row's 128th token.
  - (b) B1 vs B8 / 24 / 128 bitwise.
  - (c) Measured B/token equals kvlayout exactly, with its ratio to the formula and to sp2.
  - (d) tok/s of sp3 vs sp2 (`results/s12/bench_*.json`).
### Smoke (`results/s12/smoke/smoke.md`; knap7, 160 tokens, B 1 / 24, GPU 5, 438 s)
- **Try 1 (E-0093-s12lane): failed on two bugs in my check, not in the engine.**
  - The codes-vs-sp2 compare covered whole buffers, and the two engines had different Tmax.
  - Stored values were compared after 160 decode steps of two separate runs. Their decode K / V differ, because the attention arithmetic differs.
  - Fixed: the fake rule is now applied to the same raw K / V the packed run received (prefill forward + each step's ring entry). The codes compare is sliced to the quantized region.
- **Try 2 (E-0093-s12lane2): every check exact.**
  - The checker flagged one row: a V exact fraction of 0.99999994, which is a float32 mean over 1.4-3.2 M values, with max |diff| 0.0. It now gates on max |diff| = 0. Re-checked on the same output: **PASS**.
  - Masks equal in 288 / 288 layer-prompts, and equal to the old rule for prompts > 128.
  - Stored K / V max |packed − fake| = 0.0, including the 3 short prompts, whose masks are decided at token 128. Pruning is active in 102 of the short prompts' layer-prompts.
  - Codes / scales equal sp2's 10-per-word codes in 180 layer-prompts (K3 140, V3 10).
  - Measured 19,596 B/token = kvlayout sp3. Measured sp2 20,260 = kvlayout sp2. Raw sink / ring bytes per row equal kvlayout's.
  - B1 vs B24 bitwise.
  - Deferred decisions: 3 at B 1; 23 at B 24 (short fillers included). No NaN.
- **Known-answer contrast:** sp2 − sp3 = 664 B/token, measured and predicted (K pad 600 + V pad 64).
- **Logit gap, forced, 160 steps.** Max 1.5-3.75, median 0.31-0.63. Argmax agreement 0.969-1.0; disagreements are at fake margins of 0.0-0.5.
  - Short rows before token 128 (nothing quantized yet; the bf16 vs packed kernels differ): max 0.50-0.68.
  - Step 10 at 1,024 tokens had max 5.2-18.3, median 0.69-1.48, so this is in the same range.

### Full acceptance and speed: running (E-0093-s12lane3, pid 628924, launched 15:58 UTC, GPU 4 from 16:03; same lane script; expected ≈ 1-1.5 h)
- Steps: the smoke again on the current code → knap7 → grid344 → bench.
- The next call reads `results/s12/{check_knap5.155.md, check_grid5.155.md, *_summary.json, bench_sp{2,3}_*.json}` and `results/logs/E-0093-s12lane3.log`.
- (d) speed is read from bench `tok_per_s` and `prof.gpu_ms_per_step.attn`, sp3 vs sp2 at B 24, 16K.
- If the bit planes are slower, the straddling layout is the next build. It does not exist yet.

Code hash (code/ without `__pycache__`), lane3: `f275ede584569b3ae1ee976660524b80c2a818f9adf534287391a1fc7101c22c`.

## Step 11 (call 9, exec_9, PI decision Q-031): rule (a), rotate only the kept channels; packed storage at kept width
New files:
- `code/engine93sp2.py`: subclass of engine93sp.Engine, plus a new kernel `_attn_sk`.
- `code/fake93k.py`: the fake path of rule (a), `rot_kept=True`. It subclasses engine93x.Engine in fake mode.
- `code/accept93sp2.py`, from accept93sp.py.
- `code/bench93sp2.py`, from bench93sp.py. Its `--Bs` argument is fixed: step 10's lane lost it to a comment.
- `code/kvbytes93.py`, `code/lane93sp2.sh`.

engine93sp.py / engine93s.py / engine93x.py are untouched. Nothing outside E-0093 changed. GPU 6 only. Results are in `results/s11/`.

### Rule (a) as implemented (the same in both paths)
- **Masks.** ThinK masks are computed at prefill on the unrotated post-RoPE K / V, using engine93sp.prefill's code and the search_tf5 pruner functions. They are per (row, KV head). The kept index is the mask's nonzero channels in ascending order, Dk = 128 − pruning_dim.
  - Smoke check: the masks equal the old engine93x fake masks in 288 / 288 layer-prompts.
- **Rotation.** Block Hadamard over Dk, with blocks equal to the binary digits of Dk, largest first (112 = 64 + 32 + 16, 96 = 64 + 32, 80 = 64 + 16). Each block is the normalized Sylvester matrix. Dk = 128 gives the old H.
- **Storage** (codes of gather(x, kept) @ Hk, Dk wide):
  - K: per-channel groups of kg tokens, as before.
  - V: per-token groups of vg over the Dk rotated channels. **The last group is partial when vg does not divide Dk** (e.g. Dk 112, vg 64 → 64 + 48). This is a choice I made; the brief does not fix it.
- **Read path.**
  - K: q_k = gather(q, kept) @ Hk in fp32, zero-padded to 128 in the kernel's hi / lo query tile. Code rows ≥ Dk are masked to 0.
  - V: o_q[:Dv] @ Hv^T is scattered to the kept channels. Pruned channels output 0 for quantized tokens.
- **Sink / ring, unchanged from step 10.**
  - K sink (< fk) is stored as m ⊙ K when the prompt has a quantized region.
  - V sink positions become m ⊙ V once they leave the ring.
  - Rings stay raw.
  - The old pre-mask / post-mask difference (kpre, the masked-query tile) disappears: every quantized K token is now zero on pruned channels.
- **Not covered: prompts with n ≤ R = 128.** The fake rule makes no mask for them, so they would need 128-wide storage in a Dk buffer. engine93sp2 asserts n > R when a layer prunes. **This needs a PI decision**, for two reasons:
  - Most MATH prompts are < 128 tokens, so under this rule they are never pruned.
  - The memory formula credits pruning for them anyway.
  - Two fixes: decide masks for such rows at their first K-group quantization (n = 128), or give short rows a 128-wide buffer.

### Smoke (`results/s11/smoke/smoke.md`; knap7, 64 tokens, B 1 / 8, prompts 182-3021 tokens; 127 s)
- Stored K and V (dequantized, un-rotated, scattered) vs the fake93k buffers: **bitwise equal in all 288 layer-prompts**. Pruned channels are zero in both (272 K-pruned / 104 V-pruned layer-prompts).
- B1 vs B8: bitwise on 8 × 64 steps.
- Packed vs fake over 64 steps: max gap 0.69-1.50, median 0.25-0.38. There are 9 argmax disagreements, all where fake's top-1 margin is exactly 0.0.
- No NaN.

### (3) KV bytes per token (packed region; measured = buffer bytes / Tmax / row)
| cfg | measured | formula (func.py _q_mem) | ratio | 3-bit K word padding | V word padding | partial V groups | ratio without 3-bit padding | 128-wide (step 10) formula |
|---|---|---|---|---|---|---|---|---|
| knap7 | 20,260 | 19,480 | **1.040** | 600 | 64 | 116 | 1.006 | 25,248 |

- `kvbytes93.py` reproduces the measured bytes exactly from the layout.
- **The 2 % criterion fails for knap7.** The cause is the existing 3-bit packing (10 codes per int32), not rule (a): 28 of knap7's 36 K layers are 3-bit.
- Rule (a) itself is within 0.6 %. The remainder is partial V scale groups (4 B per group vs fractional in the formula).
- grid344: after the lane.
- Sink / ring raw buffers are a fixed 38.9 MB per row for knap7 (Tmax independent). The formula counts the sink and residual as fp16 too.

### Lanes
**First lane, E-0093-s11lane (pid 609065, 14:59-15:16 UTC): killed by me.**
- My prompt-builder edit had deleted `def queue()` from accept93sp2.py. That gave a NameError at B = 24, after knap7's fake reference and B 1 / 8 had run. The summary is written only at the end, so no numbers were kept.
- What its log (`results/s11/lane_killed.log`) does show: knap7 storage is bitwise equal again on 288 layer-prompts with 1,024-token settings, and the grid344 kvbytes line (below).
- I killed it by exact PIDs; the processes are left `<defunct>`, since PID 1 does not reap.

**Fix and re-smoke.** `queue()` was restored. Re-smoke `results/s11/smoke/smoke2_knap.log` (summary in `results/s11/smoke2/`): knap7, 32 tokens, B 1 / 24, fillers 130-1500 tokens refilled.
- **B1 vs B24 bitwise on all 8 × 32 steps.**
- Storage bitwise.
- Gap max 0.69-1.19.

**Running: E-0093-s11lane2 (GPU 6, pid 612605, started 15:17 UTC, expected end ≈ 16:20 UTC).** Same `code/lane93sp2.sh`:
- accept93sp2 on knap5.155, then grid5.155: 1,024 tokens, B 1 / 8 / 24 / 128.
- Then bench93sp2: sp2:knap5.155, sp2:grid5.155 and e93s:w4kv2 at B 24 / 64, 16K, profiled.

Outputs: `results/s11/{knap5.155,grid5.155}_summary.json` (keys `packed_vs_fake`, `cmp`, `storage`, `kv_bytes`, `gen_len`), `_steps.json`, `bench_*.json`; log `results/s11/lane.log`. Its end line goes to jobs.jsonl.

**What the next call reads:**
- (1) the per-prompt gap / argmax table, and the margins at disagreements;
- (2) `cmp.B1_vs_B{8,24,128}.all_bitwise`;
- (3) grid344's `kv_bytes`, plus `python code/kvbytes93.py results/s11/lane.log` for the breakdown;
- (4) tok/s of sp2 vs e93s:w4kv2 in `bench_*.json`.

**grid344 KV bytes (from the killed lane's log, already final):**
- Measured 21,524 B/token vs formula 20,608 = **1.044**.
- The 128-wide formula is 25,632.
- The breakdown comes with lane2: `kvbytes93.py` runs on the log.

Code hash (lane2 code, after the queue fix): `75f925b1f52a80a63e4e891c4358ce6017254793aeb714975bccfdb5b05cc9f4`. The first smoke ran on `08d5a36f…`, which differs only by the missing queue() and the lane script.

### Lane2 results (E-0093-s11lane2, rc 0, ended 16:03 UTC; read in call 10)
Outputs: `results/s11/{knap5.155,grid5.155}_summary.json`, `_steps.json`, `bench_*.json`. Setup: 8 prompts of 182 / 532 / 682 / 953 / 1229 / 1602 / 2263 / 3021 tokens; 1,024 forced tokens; GPU 6.

**(1) Storage and logits, packed (engine93sp2) vs fake (fake93k)**
- Storage after prefill: masks equal in 288 / 288 layer-prompts for both cfgs.
- Stored K / V are bitwise equal, max |diff| 0.0. Pruned channels are zero in both.
  - knap7: 34 K-pruned layers, 13 V-pruned.
  - grid344: 25 K-pruned layers, 11 V-pruned.

| cfg | prompt len | 182 | 532 | 682 | 953 | 1229 | 1602 | 2263 | 3021 |
|---|---|---|---|---|---|---|---|---|---|
| knap7 | max gap | 7.41 | 4.98 | **40.44** | 11.53 | 14.78 | 11.50 | 12.84 | 8.30 |
| knap7 | median gap | 0.63 | 0.75 | 0.72 | 0.78 | 0.75 | 0.75 | 0.77 | 0.72 |
| knap7 | argmax agree | 98.2 % | 98.2 % | 97.6 % | 98.4 % | 98.8 % | 98.9 % | 98.3 % | 98.0 % |
| grid344 | max gap | 3.84 | 8.97 | 5.78 | 15.61 | 4.91 | 16.25 | 6.14 | 6.34 |
| grid344 | median gap | 0.56 | 0.81 | 0.75 | 0.75 | 0.63 | 0.81 | 1.06 | 0.64 |
| grid344 | argmax agree | 98.9 % | 97.9 % | 97.9 % | 98.1 % | 98.2 % | 98.5 % | 97.6 % | 98.2 % |

- **Disagreements are near-ties, with one exception.** Fake's top-1 margin at the listed disagreements (up to 20 per prompt) is 0.0-1.25 in every case but one.
- **The exception: knap7, 682-token prompt, step 191.**
  - Fake's margin is 23.1 there and packed's is 1.72, with a max logit gap of 40.4.
  - Steps 191-192 are the only steps of that prompt with a gap > 10. The forced run is back below 10 from step 193.
  - This is a single-step logit excursion in the packed path, not a near-tie. I did not trace its cause.
- No NaN in either path.
- Example output, fake knap7, 182-token prompt: "<think>\nOkay, so I need to solve these two problems. Let me start with Problem 1. … Mr. Madoff invests $1000 in a fund that compounds annually …"

**(2) Batch invariance:** B1 vs B8 / B24 / B128 are **bitwise equal on all 8 × 1,024 steps**, for both cfgs. Wall time, knap7: 228 / 33 / 69 / 140 s; grid344: 255 / 35 / 72 / 147 s.

**(3) KV bytes** (`python code/kvbytes93.py results/s11/lane.log`):

| cfg | measured | formula | ratio | K 3-bit word padding | V word padding | partial V groups | ratio without 3-bit padding |
|---|---|---|---|---|---|---|---|
| knap7 | 20,260 | 19,480 | 1.0400 | 600 | 64 | 116 | 1.006 |
| grid344 | 21,524 | 20,608 | 1.0444 | 696 | 96 | 124 | 1.006 |

- Both fail the 2 % bar because of the 3-bit word padding. Step 12's bit planes remove that padding; see Step 12.

**(4) Speed** (bench93sp2, 16K context, Tmax 16,640, 32 timed steps, profiled GPU ms per step):

| engine / cfg | B | tok/s | ms / step | attn ms | gemm ms | other ms | peak GiB |
|---|---|---|---|---|---|---|---|
| e93s w4kv2 (no pruning, 2-bit) | 24 | 565.2 | 42.5 | 20.8 | 13.8 | 5.7 | 33.8 |
| sp2 knap7 | 24 | 250.7 | 95.8 | 72.3 | 14.2 | 6.9 | 39.9 |
| sp2 grid344 | 24 | 288.7 | 83.1 | 60.6 | 14.1 | 6.9 | 40.7 |
| e93s w4kv2 | 64 | 661.9 | 96.7 | 52.3 | 27.5 | 12.2 | 45.9 |
| sp2 knap7 | 64 | 270.4 | 236.7 | 189.3 | 28.4 | 15.2 | 64.5 |
| sp2 grid344 | 64 | 310.9 | 205.9 | 157.9 | 28.2 | 15.2 | 66.2 |

- **sp2 is 2.0-2.4× slower than w4kv2.** The attention kernel accounts for nearly all of the difference: 3.5× more attention time at B 24.
- knap7 has 28 3-bit K layers and is slower than grid344. In sp2 the 3-bit K path loads one word per code (BN 128 is not a multiple of 10).

## Step 10 (call 8, exec_8, user 12-10 "just make it support pruning", D-060): engine93sp, pruning + groups + per-linear W
New files: `code/engine93sp.py` (subclass of engine93s.Engine; engine93s.py / engine93x.py untouched), `code/accept93sp.py` (from accept93s.py), `code/bench93sp.py` (from bench93s.py), `code/lane93sp.sh`. Results in `results/s10/`. GPU 6 only. Nothing outside E-0093 changed.

### The fake rule that was copied (search_tf5)
- **Mask choice.** `model/tf5/attention.py:318-353`. Masks are computed once, at prefill, and only if n > R (old_len = n − 128 > 0). They are per (row, KV head), over the 128 raw (unrotated) channels, after RoPE.
  - K: `_think_key_pruner_query_driven(K[:n−R], Q)`. Score = mean(q²) over the last 32 queries (GQA-averaged) × mean(k²). The `k_pruning_dim` smallest channels are pruned.
  - V: `_think_value_pruner_attention_driven`. Score = Σ (softmax(Q_tail Kᵀ) V)², using the unpruned K.
  - If n ≤ R or the pruning dim is 0, there is no mask (all ones).
- **K, prefill-quantized region [0, kq0), kq0 = (n // 128) × 128** (`KIVICache.py` fake `_update_prefill`, mask applied before and after): K_st = m ⊙ (deq(Q((m ⊙ K)H)) Hᵀ). The sink part is m ⊙ K.
- **K groups quantized at decode** (engine85 `_step`: mask applied before only): K_st = deq(Q((m ⊙ K)H)) Hᵀ. The ring stays raw.
- **V quantized region, prefill and decode** (mask applied before and after): V_st = m ⊙ deq(Q((m ⊙ V)H)) Hᵀ. Sink positions become m ⊙ V once they leave the ring. The ring stays raw.

### How engine93sp reproduces it
- **Masks.** A forward hook on each `q_norm` captures Q during the batch-1 prefill, which runs with residual 1e9 so the cache returns raw K / V. RoPE is applied with the model's `rotary_emb`, and the two search_tf5 pruner functions are called on the same tensors.
- **K scores.** A new kernel `_attn_sp` (a copy of `_attn_s` plus two inputs) takes a second query tile hi / lo((q ⊙ m)H) and a per-row boundary `kpre` = kq0.
  - Packed tiles below kq0 are scored with the masked query, since q · (m ⊙ x) = (q ⊙ m) · x. Tiles at or above kq0 use qH.
  - kq0 is a multiple of 128, so every 64- or 128-token tile lies wholly on one side. Sink K is stored masked.
- **V.** The un-rotated packed output is multiplied by m, so pruned V channels output zero for quantized tokens. When a sink position leaves the ring it is rewritten masked, as in fake.
- **Groups 32 / 64 / 128 per layer.** engine93x / engine93s already handled these: buffers per layer, per-token scale loads when KG < BN, and fk = ceil(8 / g) · g. They were not exercised until now. **W per linear**: `ev.sample(arch)` dequantized to bf16, as before.
- **Storage is not reduced by pruning.** "Store only the kept channels" cannot equal the fake rule under the same rotation. The fake rule rotates the masked 128-vector with a 128-point Hadamard, so all 128 rotated coordinates are nonzero. Packed codes are therefore stored 128 wide, and pruning saves no KV memory in this rule. Saving memory would need a different rule: rotate only the kept channels (a Hadamard of size 128 − p, which is not a power of 2 for p = 16 / 48), or prune after rotation. Either is a change to the method, not to the engine; the PI must decide.

### Acceptance (1): packed vs fake, knap7 (`results/s10/knap5.155_summary.json`, `_steps.json`)
- **Config** (from E-0062 cfgs.json via engine85.arch_of('knap5.155')):
  - K bits: 2 in 8 layers, 3 in 28.
  - V bits: 2, except 3 in 2 layers.
  - K groups 32 / 64 / 128; V groups 64 / 128.
  - K pruning in 34 layers (16-64 channels); V pruning in 13 layers.
- **Storage after prefill, 8 prompts × 36 layers.**
  - K / V masks equal to engine93x fake's: 288 / 288.
  - Dequantized, un-rotated, masked packed K and V vs the fake engine's bf16 buffers: **bitwise equal in every layer and prompt** (exact fraction 1.0, max abs 0.0, `storage.per`). Pruned channels are zero in both.
  - Only prompts 136 and 499 (n > 128) have masks. That gives 68 layer-prompt cases with K pruned and 26 with V pruned. The other 6 prompts test groups and bits only.
- **Logits.** engine93sp at B = 1, forced to fake's greedy tokens, 1,024 steps:

  | prompt length | 33 | 51 | 60 | 69 | 80 | 94 | 136 | 499 |
  |---|---|---|---|---|---|---|---|---|
  | max logit gap | 5.20 | 14.72 | 6.64 | 5.42 | 18.25 | 6.85 | 7.20 | 11.22 |
  | median logit gap | 0.75 | 0.75 | 0.77 | 1.00 | 0.97 | 1.48 | 0.69 | 0.88 |
  | argmax agree | 97.2 % | 98.6 % | 98.4 % | 98.5 % | 97.0 % | 98.7 % | 98.6 % | 97.5 % |

  - Disagreements are at near-ties: fake's top-1 margin is ≤ 0.75 in 131 of the 132 listed (up to 20 per prompt), and the largest is 1.25.
  - For comparison, step 6 / 9 on mixA / mixB (no pruning): engine93x vs fake had max 4.3-27.2, median 0.50-0.75, argmax 97.7-99.3 %. The knap7 medians are somewhat higher (0.69-1.48 vs 0.50-0.88). The pruned prompts (136, 499) are not worse than the unpruned ones.
  - No NaN in either path.
  - The fake text starts: "<think>\nOkay, so I need to compute the value of tan 30 degrees. Hmm, let me think. …"
- **(2) Batch invariance:** B1 vs B8, B1 vs B24 and B1 vs B128 are **bitwise equal on all 8 × 1,024 steps**. B 24 / 128 run with refilled fillers (76,893 tokens at B 128, 110 s).

### Acceptance (1)-(2) on grid344 and (3) speed: running (lane E-0093-s10lane)
- `accept93sp.py --cfg grid5.155` writes `results/s10/grid5.155_summary.json` (≈ 16 min).
- Then `bench93sp.py`, B 24 / 64 at 16K (prefill 16,384 + 32 timed steps), for sp:knap5.155, sp:grid5.155 and e93s:w4kv2. It writes `results/s10/bench_<engine>_<cfg>.json`.
- Expected end ≈ 15:15 UTC. The log is `results/s10/lane.log`, and the end line goes to jobs.jsonl.
- **grid344 storage (already in the log, 14:45 UTC):** masks equal 288 / 288; dequantized stored K / V bitwise equal to fake in every layer and prompt (exact 1.0, max abs 0.0); 25 layers with K pruning, 11 with V pruning.
- Not yet checked by me: grid344's logit gap and B 1 / 8 / 24 / 128 bitwise legs, and the speed ratio vs engine93s w4kv2.

### Smoke
`results/s10/smoke/` (knap7, 64 tokens, B 1 / 8; 72 s): storage bitwise equal, B1 = B8 bitwise, gap max 0.75-2.03. The first try failed with rc 2: an argparse line was cut by a comment in the generated script. This was fixed before the rerun.

Code hash (sorted code/ files excluding __pycache__): `9333638fdf7df42f0826b69611abec279a0ff4edac76522f4f86b88706f1fe62`.
GPU-h this call: ≈ 0.3 so far (smoke + knap); lane total expected ≈ 0.8 (cap 4).

## Step 9 (speed) — call 7 (exec_7, user 12-10 "why is everything so slow")
New files: `code/engine93s.py` (engine; subclass of engine93x.Engine, packed mode only; engine93x.py untouched), `code/kunit93s.py`, `code/sweep93s.py`, `code/bench93s.py`, `code/accept93s.py`, `code/attrib93s.py`, `code/table93s.py`, `code/lane93s.sh`. Results in `results/s9/`. GPU 5 only (GPU 6 turned out to be held by E-0095 awqclip95, see Jobs).

### (a) Profile: where engine93x's decode step went
torch.profiler GPU time per step vs wall time (`results/s9/bench_smoke.json`, B = 24, ctx 1K, w4kv2), plus kernel timing at 16K (`results/s9/kunit93s.log`):
| | wall ms/step | GPU attn | GPU GEMM | GPU other | Python / launch (wall − GPU) |
|---|---|---|---|---|---|
| engine93x, B 24, 1K | 86.4 | 17.2 | 14.3 | 5.4 | ≈ 49 |
| engine93s no graphs, B 24, 1K | 143.1 | 2.6 | 14.0 | 6.2 | ≈ 120 |
| engine93s graphs, B 24, 1K | 24.7 | 2.6 | 14.0 | 6.0 | ≈ 2 |
- At 16K the old attention kernel alone takes 8.25 ms per layer per 32-row slice (KV2), i.e. 297 ms per slice-step over 36 layers. It reads ≈ 36 GB/s, 2 % of the 1.6 TB/s bandwidth. That is the 16K slowness: at B = 64, 16K the step was 604 ms, of which ≈ 594 ms was attention.
- Cause, found by sweeping (`results/s9/sweep93s.log`, `sweep93s_v2.log`): the kernel is latency-bound, not FLOP- or bandwidth-bound. Its packed K words were gathered one element at a time from channel-strided addresses, and its 16-row IEEE-FMA dots ran four times per tile. Time did not depend on the bit width (2 / 3 / 4 bits took the same time).
- At short context the cost was Python: engine93x re-sliced 10 buffer lists per layer (≈ 13,000 tensor views per 32-row slice-step), plus ≈ 200 small launches per layer.

### (b) New attention kernel `_attn_s` (engine93s.py)
- **Split and combine unchanged in kind.** One CTA per (row, kv head, 512-token chunk at absolute positions). The BN-token loop starts at the chunk start, and a sequential combine runs over the row's own chunks (stored for G = 4 heads, not 16 padded rows). Nothing depends on B, other rows or T.
- **Tensor-core dots with a hi / lo split** (bf16 MMA, fp32 accumulate):
  - **Query tile.** One [16, D] query tile holds q (bf16, exact) | hi(qr) | lo(qr) | 0, where qr = q·H in fp32. ONE dot scores a mixed fp / packed key tile. The key tile is exact in bf16: raw K, or the dequantized code bf16(bf16(code·s)+mn).
  - **P·V.** It is likewise ONE dot of the [16, BN] tile hi(p_fp) | lo(p_fp) | hi(p_q) | lo(p_q) against the mixed V tile.
  - **GQA.** The 4 query heads of a KV head share each tile.
- **Loads.**
  - 2 / 4 / 8-bit K and V load whole packed words and unpack them in registers. K tile is [D, BN] with tokens fastest.
  - Group-128 scales load once per tile (one group per channel).
  - 3-bit stays a per-token gather (10 codes per word do not tile to a power of two).
  - Tiles that lie wholly in the packed region skip the sink / ring loads.
  - Base pointers are scalar int64, offsets int32.
- **Tile choice (per layer, compile-time, from `sweep93s_pairs.log`).**
  - BN = 64, 4 warps, 1 stage by default.
  - BN = 128 for layers with a 3-bit K or V, unless K is 8-bit. A K-8 layer at BN 128 spills: 11.3 ms instead of 1.1 ms per layer. This was the cause of mixB's slow first bench, fixed after it (see below).
- **Kernel test (`results/s9/kunit93s.json`, random packed buffers, 32 rows, lens 1 … 16.9K).**
  - New vs old kernel: max abs diff 5e-6 … 2.6e-5 (relative to max |out|: 1.2e-6 … 6.8e-6) for (K, V) bits (2,2) (3,3) (4,4) (8,2) (2,8) (4,3). No NaN.
  - Batch invariance: row alone vs in batch, and row with every other row's data / length / query changed, are **bitwise equal in all 6 bit pairs**.
- **Kernel speed, one layer, 32 rows, 16K:**

  | bits (K, V) | old kernel | new kernel | speedup | KV read |
  |---|---|---|---|---|
  | 2 / 2 | 8.25 ms | 0.78 ms | 10.6× | 388 GB/s |
  | 4 / 4 | 8.62 ms | 0.93 ms | 9.2× | 610 GB/s |
  | 3 / 3 | 8.01 ms | 1.24 ms | 6.4× | 351 GB/s |

### (c) CUDA graphs
- **What is captured.** One captured decode step per 32-row slice (static token / length buffers; attention over a fixed NCH = Tmax / 512 grid, and chunks beyond a row's length exit at once).
- **Inside the graph.**
  - Sink writes (torch.where on the old value).
  - Ring writes.
  - The per-step V quantization, on all MF rows. It is row-independent; positions a row does not use (pad rows, positions < sink) are never read.
- **Outside the graph.** K group quantization runs eagerly after the replay, only for rows that reach a multiple of 128. Legal: layer l's new K group is first read at the next step.
- **Buffers.** `alloc` rounds the row count up to a multiple of 32, so pad rows have storage.
- **Result.** At B = 24, 1K the wall time drops 143 → 24.7 ms per step, with GPU time ≈ wall time.

### (d) W4 weights: kept dequantized bf16 (not done)
- A packed W4A16 GEMM would be a new kernel, and its split-K / tile choice would have to be pinned so MF-row results stay fixed. That is not done in this call.
- After (b) + (c), GEMM is 13.7 ms of a 42 ms step at B 24, 16K, and 27–55 ms at B 64 / 128. This is the bf16 weights read once per 32-row slice (16 GB at about 1.2 TB/s).
- A W4 GEMM would cut that read by about 4×. MF = 64 instead of 32 would halve it, but would break bitwise equality with engine93x's dense ops. It is the next lever, once attention at 16K is no longer dominant.

### Acceptance
- **Attribution (`results/s9/attrib93s.json`).** mixA, B = 1, a 300-token prompt, 96 steps forced to engine93x's tokens.
  - engine93s's graph body with engine93x's OLD kernel equals engine93x **bitwise on 96 / 96 steps**. So graphs, padding, in-graph V quantization and deferred K quantization change nothing.
  - With the new kernel: no step is bitwise equal after the prefill step. Max |logit diff| is 0.125 at the first decode step, 0.16–0.31 after, with argmax agreement 96 / 96.
  - No graphs vs graphs (new kernel): bitwise equal on all steps.
  - So the whole gap is the new kernel's accumulation order (≈ 1e-6 relative at the attention output), amplified by bf16 rounding through 36 layers.
- **mixA (`results/s9/mixA_summary.json`, `mixA_steps.json`).** 8 MATH prompts (33 … 499 tokens), 1,024 greedy tokens each.
  - Reference: engine93x packed at B = 1. Tested: engine93s, forced to the reference tokens. In the JSON, keys named "fake" mean the engine93x packed reference.
  - **Batch invariance: B1 vs B8, B1 vs B24 and B1 vs B128 are bitwise equal on all 8 × 1,024 steps** (B = 24 / 128 with refilled fillers, rows finishing, moving and refilling).
  - Gap of engine93s B = 1 to engine93x B = 1, per prompt:

    | prompt length | 33 | 51 | 60 | 69 | 80 | 94 | 136 | 499 |
    |---|---|---|---|---|---|---|---|---|
    | max logit gap | 6.16 | 18.28 | 6.56 | 6.41 | 8.25 | 20.73 | 22.56 | 13.62 |
    | median logit gap | 0.56 | 0.63 | 0.66 | 0.75 | 0.50 | 0.56 | 0.75 | 0.88 |
    | argmax agree | 98.7 % | 99.0 % | 98.8 % | 99.4 % | 98.0 % | 98.2 % | 97.8 % | 97.6 % |

    - Disagreements fall at near-ties: the reference's top-1 margin at the disagreeing steps is 0.0–0.75 in 117 of the 119 listed (the summary lists up to 20 per prompt); the largest is 2.0.
    - **The same size as step 6's engine93x-vs-fake gap**: max 4.3–27.2, median 0.50–0.75, argmax 97.7–99.3 %.
    - The max gaps come from steps after the KV codes have drifted: teacher forcing keeps the tokens, not the stored codes. Code flips at rounding boundaries then grow the gap.
  - NaN: none in either path.
- **mixB (3-bit layers and 8-bit layers; rerun after the tile fix, `results/s9/mixB_summary.json`).**
  - **Bitwise B1 vs B8 / B24 / B128 on all 8 × 1,024 steps.**
  - Gap to engine93x, per prompt:

    | prompt length | 33 | 51 | 60 | 69 | 80 | 94 | 136 | 499 |
    |---|---|---|---|---|---|---|---|---|
    | max logit gap | 13.95 | 6.52 | 11.62 | 4.77 | 9.08 | 7.75 | 13.44 | 15.21 |
    | median logit gap | 0.50 | 0.54 | 0.53 | 0.73 | 0.50 | 0.50 | 0.52 | 0.75 |
    | argmax agree | 98.5 % | 99.1 % | 98.1 % | 99.0 % | 99.1 % | 99.2 % | 98.2 % | 98.7 % |

  - Reference margins at the disagreements: 0–0.75.
  - Step 6's engine93x-vs-fake gap for the same cfg: max 6.0–17.2, median 0.50–0.72, argmax 97.7–99.1 %.
  - No NaN.

### Speed (`results/s9/table.md`; Tmax = 16,640 buffers, 32 timed steps after 8 warm-up, GPU 5)
| engine | cfg | B | ctx | tok/s | ms/step | GPU ms/step attn / gemm / other | KV GB/step | KV GB/s (attn) | e93x tok/s | x e93x | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e93s | w4kv2 | 24 | 1024 | 997 | 24.1 | 2.63 / 13.95 / 6.0 | 0.51 | 194 | 329 | 3.0 | 33.8 |
| e93s | w4kv2 | 24 | 8192 | 740 | 32.4 | 10.74 / 13.76 / 5.63 | 4.08 | 380 | 181 | 4.1 | 33.8 |
| e93s | w4kv2 | 24 | 16384 | 566 | 42.4 | 20.57 / 13.7 / 5.62 | 8.15 | 396 | 101 | 5.6 | 33.8 |
| e93s | w4kv2 | 64 | 1024 | 1254 | 51.0 | 4.7 / 27.5 / 12.35 | 1.36 | 289 | 453 | 2.8 | 46.0 |
| e93s | w4kv2 | 64 | 8192 | 899 | 71.2 | 26.49 / 27.54 / 12.36 | 10.87 | 410 | 197 | 4.6 | 46.0 |
| e93s | w4kv2 | 64 | 16384 | 666 | 96.0 | 52.26 / 27.5 / 12.34 | 21.74 | 416 | 106 | 6.3 | 46.1 |
| e93s | w4kv2 | 128 | 1024 | 1299 | 98.5 | 8.0 / 55.22 / 24.23 | 2.72 | 340 | 420 | 3.1 | 70.3 |
| e93s | w4kv2 | 128 | 8192 | 885 | 144.6 | 51.84 / 54.97 / 23.63 | 21.74 | 419 | 201 | 4.4 | 70.4 |
| e93s | w4kv2 | 128 | 16384 | 667 | 192.0 | 103.24 / 54.89 / 23.63 | 43.49 | 421 | 107 | 6.2 | 70.5 |
| e93s | w4kv4 | 24 | 1024 | 943 | 25.4 | 2.76 / 13.77 / 5.77 | 0.96 | 349 | 345 | 2.7 | 48.4 |
| e93s | w4kv4 | 24 | 8192 | 697 | 34.4 | 12.87 / 13.59 / 5.62 | 7.70 | 598 | 173 | 4.0 | 48.4 |
| e93s | w4kv4 | 24 | 16384 | 515 | 46.6 | 24.76 / 13.59 / 5.62 | 15.40 | 622 | 97 | 5.3 | 48.4 |
| e93s | w4kv4 | 64 | 1024 | 1229 | 52.1 | 5.18 / 27.65 / 12.65 | 2.57 | 496 | 465 | 2.6 | 69.8 |
| e93s | w4kv4 | 64 | 8192 | 833 | 76.8 | 32.29 / 27.29 / 12.32 | 20.54 | 636 | 190 | 4.4 | 69.9 |
| e93s | w4kv4 | 64 | 16384 | 594 | 107.8 | 64.04 / 27.3 / 12.31 | 41.07 | 641 | 102 | 5.8 | 69.9 |
| e93s | w4kv4 | 128 | 1024 | OOM | | | | | | | |
| e93s | w4kv4 | 128 | 8192 | OOM | | | | | | | |
| e93s | w4kv4 | 128 | 16384 | OOM | | | | | | | |
| e85 | w4kv2 | 24 | 1024 | 467 | 51.4 | - / 18.08 / 5.06 |  |  | 329 | 1.4 | 71.4 |
| e85 | w4kv2 | 24 | 8192 | 407 | 59.0 | - / 47.33 / 4.77 |  |  | 181 | 2.2 | 73.1 |
| e85 | w4kv2 | 24 | 16384 | 260 | 92.2 | - / 81.23 / 4.78 |  |  | 101 | 2.6 | 75.0 |
| e85 | w4kv2 | 64 | 1024 | OOM | | | | | | | |
| e85 | w4kv2 | 64 | 8192 | OOM | | | | | | | |
| e85 | w4kv2 | 64 | 16384 | OOM | | | | | | | |
| e93s | mixB | 24 | 1024 | 959 | 25.0 | 3.33 / 13.99 / 6.02 | 0.92 | 278 | 327 | 2.9 | 47.4 |
| e93s | mixB | 24 | 8192 | 649 | 37.0 | 15.14 / 13.67 / 5.65 | 7.40 | 489 | 178 | 3.6 | 47.4 |
| e93s | mixB | 24 | 16384 | 470 | 51.1 | 29.11 / 13.67 / 5.64 | 14.80 | 508 | 100 | 4.7 | 47.5 |
| e93s | mixB | 64 | 1024 | 1267 | 50.5 | 6.09 / 27.6 / 12.45 | 2.47 | 405 | 386 | 3.3 | 68.7 |
| e93s | mixB | 64 | 8192 | 768 | 83.3 | 37.95 / 27.46 / 12.42 | 19.73 | 520 | 194 | 4.0 | 68.7 |
| e93s | mixB | 64 | 16384 | 536 | 119.3 | 74.99 / 27.45 / 12.43 | 39.46 | 526 | 103 | 5.2 | 68.8 |
| e93s | mixB | 128 | 1024 | OOM | | | | | | | |
| e93s | mixB | 128 | 8192 | OOM | | | | | | | |
| e93s | mixB | 128 | 16384 | OOM | | | | | | | |

(The mixB rows are from the rerun after the tile fix, `bench93s_mixB.json`. Before the fix, mixB got 248 / 267 tok/s at 16K, B 24 / 64, i.e. 2.5×, `bench93s.json`: K-8 / V-3 layers ran BN 128 and spilled.)
- **Target ≥ 5× engine93x at 16K: met for KV2 (5.6 / 6.3 / 6.2× at B 24 / 64 / 128) and KV4 (5.3 / 5.8× at B 24 / 64). mixB (3-bit + 8-bit layers): 5.2× at B 64 but 4.7× at B 24, just below target.** The 3-bit layers still use the per-token gather (1.24 ms vs 0.78 ms per layer for KV2); a slot-space 3-bit tile is the next step there.**
- Achieved KV bandwidth in attention is ≈ 400 GB/s for KV2 and ≈ 620–640 GB/s for KV4 at 8–16K, i.e. 25–40 % of 1.6 TB/s.
- **vs engine85 fake (w4kv2):** engine93s is 566 vs 260 tok/s at B 24, 16K (2.2×), and 997 vs 467 at 1K. engine85 cannot run B = 64 at Tmax 16,640 (OOM; bf16 KV). engine93s runs B = 128 KV2 in 70 GB at 667 tok/s.
- B = 128 with KV4 / mixB is OOM at a 16K cap, for both engines (KV memory; not a regression).
- In the e85 rows of the table, the "x e93x" column is engine85 / engine93x. engine85's SDPA kernels are counted under "gemm" by the name classifier.

### How to use it
`import engine93s as S; X.set_kv_bits(model, kb, vb); eng = S.Engine(model); eng.alloc(B, Tmax); eng.run(items, cap, greedy, seed, on_done)`. Same API as engine93x.Engine in packed mode. `S.Engine(model, graphs=False)` gives the same bits without graphs.

### Jobs (this call; GPU 5 only)
- E-0093-s9kunit, s9sweep, s9attrib: foreground.
- E-0093-s9laneA: pid 586477; mixA acceptance + bench; done, rc 0.
- E-0093-s9laneB: on GPU 6, killed after 40 s by its pid, because GPU 6 was already held by E-0095 awqclip95 (pid 585868, 20 GB). Never co-locate.
- E-0093-s9laneB2: never started, see the note in jobs.jsonl. Its waiter polled a zombie pid; it was killed.
- E-0093-s9laneC: mixB acceptance + mixB bench after the tile fix; done, rc 0.
- GPU-h this call: ≈ 1.3 (GPU 5: laneA 0.55, laneC 0.45, foreground tests / sweeps / attribution ≈ 0.3); cap 6.

Code hash (sha256 of the sorted code/ file hashes; code/__pycache__/k93.cpython-312.pyc belongs to another lane and is included): `fff883859f2706489be712dc63f610e534cb2bc7295e73f2ca0743bdfe86a104`.

## Call 6 (fix round for call 4's lane E-0093-s7lane; GPU 1)
- **Cause of the s7lane failure**: `hyb93b.py` exec'd engine93's kernel text; Triton refuses `@jit` from a string.
- **Fix** (the first part was already on disk from exec_5): kernels live in the real file `code/k93.py` (engine93.py's section, copied; engine93.py untouched), `hyb93b.py` does `from k93 import attn_decode`.
  **New in this call**: `code/k93.py` line 105 launches `_attn_bf16` with `num_stages=1`. Without it the real Qwen3.5-4B (head_dim 256) failed in the first rerun (E-0093-s7lane2) with `OutOfResources: shared memory, required 147456, limit 101376`. The tiny model (smaller D) did not show it. `num_stages` only changes the software pipeline, not the maths or the reduction order (chunks / BN loop unchanged). A 3-row D=256 kernel call on GPU 1 then ran without NaN.
  **`code/lane93h.sh`**: the GPU scan is replaced by `G=${G_ASSIGNED}` (here 1). exec_5 should keep using `k93.py` as it is now (it has `num_stages=1`).
- Jobs: E-0093-s7lane2 (killed by pid after the OutOfResources; its accept runs died in seconds, bench was killed), **E-0093-s7lane3** (pid 580518, GPU 1, log `results/logs/E-0093-s7lane3.log`, jobs.jsonl lines written; it appends its own end line).
- **Results so far**: tiny model on CUDA with the Triton path, both arms (`results/s7/tiny_cuda_kv2p.json`, `tiny_cuda_bf16.json`): bitwise equal to B=1 at B = 8 / 24 / 40 for all 8 test prompts (first_diff None), 0 NaN steps, max |logit| gap vs HF generate 0.0158 (kv2p) / 0.0186 (bf16). Real-model acceptance, kv2p arm: B=1 finished (8,184 calls, 597 s); B=8 running at ~4 calls/s, B 24 / 40 follow. **No real-model acceptance result and no speed result yet.**
- **Open / for the PI**: the lane runs kv2p accept, bf16 accept, then bench93h (`timeout 3600` each). At ~4 calls/s for 32-row steps B=24 / 40 may take well over an hour per arm; if kv2p hits its 3,600 s timeout the lane records rc 1 and goes on. Outputs will appear in `results/s7/acc_kv2p.json`, `acc_bf16.json`, `bench93h.json`; status is in the jobs.jsonl end line for E-0093-s7lane3. GPU-h so far ~0.25 (cap 2).

## Step 8 (call 5, user 12-10 "is there no hybrid kernel?", D-058): engine93hp = hyb93b decode + E-0080 packed storage / kernels + Hadamard KV

### What was built (`code/hyb93hp.py`, nothing outside E-0093 changed; E-0080 files are read, not edited)
- **EngineR** (reference "engine93h fake with the same rotation"): hyb93b with the D-058 rotation. K and V are stored rotated: `x @ H`, where H is the normalised Sylvester Hadamard of head_dim, computed as an fp32 product and stored in BF16. This happens at the decode write (`RSlotLayer.update`) and at the prefill join. KIVI (e61 `fq_masked` / `fq_asym`, G 32, last 32 tokens BF16) runs on the rotated values. Decode attention is engine93's own-length Triton kernel on `(q @ H)` in BF16; the output is multiplied by `H^T`.
- **EnginePK** (engine93hp): the same rotated BF16 K / V are packed per slot row at a fixed capacity `Tcap = ceil(Tmax / 1024) * 1024`:
  - K: `kc [32*nkv, D, Tcap*b/32]` int32 + `kx / km` BF16 (max / min per 32-token channel group);
  - V: `vc [32*nkv, Tcap, D*b/32]` + `vx / vm` (per 32-channel token group);
  - a 64-slot BF16 ring (position p at slot p % 64) for the unquantised window [done, n].
  - Packing uses E-0080's `quant_pack` / `unpack`.
  - Decode attention, per layer: E-0080's `qk_packed` over the whole capacity (t >= done masked to -inf), plus fp32 `q · ring` scores, then one fp32 softmax over Tcap + 64. Then E-0080's `pv_packed` with a FIXED split count (Tcap / 1024), summed in a fixed order, plus `P · ring_v`, then `@ H^T`.
  - W4 is E-0080's `PackedLinear` (`w4packed.safetensors`: codes, scale, zero and the AWQ column scale; E-0080 measured it bit-identical to E-0068's w4).
  - Every decode shape is fixed by (32 rows, Tcap), so the step is static. A CUDA-graph mode is implemented (`EnginePK(..., graph=True)`: one graph per 32-slot slice, captured after a warm-up step). Its correctness is checked against eager bitwise in the GPU lane; that result is not in yet.
  - No CUDA (CPU tests): the two kernels are replaced by `unpack` + an fp32 matmul at the same fixed shapes.
- **V rotation is NOT folded into W_v / W_o.** Qwen3.5's full-attention output gate is elementwise over head_dim and sits between attention and o_proj, so folding into W_o would not be exact. Instead V is rotated at write and the output is un-rotated once per decode step (one D×D product per head-row). Folding into W_v alone would be exact, but it is not done: rotation at write is numerically the same as the fake reference.
- **Not done (open):**
  1. Packed KV3. E-0080's word layout needs 32 % (32 // b) == 0, which fails for b = 3 (10 codes per int32). `PKLayer` asserts. Smallest fix: pack 3-bit as 32 codes in 3 int32 words per group (bit-plane or 96-bit group layout) in both kernels.
  2. Packed PACE48 state. The state stays fp32 under hyb93b's per-row PACE fake path (statequant counter per row). E-0080's PaceState + replay buffer is per-batch and variable-length, so a fixed-shape per-row version needs its own design.
  3. KV16 (no KIVI) is not supported by EnginePK. Use hyb93b.
  - Per-layer KV bits ARE supported (`kvb = {layer: 2 | 4}`; each layer has its own buffers and kernel instantiation). Variable lengths: own-position storage per row (no padding).
- Cost note: every decode step reads the full capacity Tcap for every row (masked), whatever the row's length. That keeps shapes fixed (batch invariance, graph capture) but costs time on short rows. A length-bucketed capacity would cut it but breaks the fixed shape.

### CPU tests (tiny random 4-layer Qwen3.5, real layer types, small dims; `results/s8/tiny_cpu_<arm>.json`, logs alongside)
| check | kv2p (KV2 + PACE48) | kv4 (KV4, fp32 state) |
|---|---|---|
| storage: `unpack(quant_pack(x))` vs `fq_masked` (K) / `fq_asym` (V), rotated K / V of a 130-token prefill, values differing | 0 / 0 (128 tokens) | 0 / 0 (128 tokens) |
| packed vs rotated fake, B = 1, 48 greedy tokens × 8 prompts: first divergence / max logit gap / argmax agreement | none in 8 / 8; max gap 0.0078–0.0156; step-0 gap 0.0 (same prefill); agreement 1.0 | none in 8 / 8; max gap 0.0078 (32 tokens; rerun shorter, see below); agreement 1.0 |
| packed bitwise B = 1 vs B = 8 / 24 (refilled fillers) | PASS / PASS | PASS / not run (B = 24 dropped in the shorter rerun) |
| NaN steps | 0 | 0 |

kv2p: 48 tokens, B 1 / 8 / 24. kv4: the 48-token run was stopped by this call's background time limit after its reference leg, so it was rerun with 32 tokens at B 1 / 8. Tiny-model wall times (CPU): 185–336 s per B = 1 leg.

### GPU (detached lane E-0093-s8lane, `code/lane93hp.sh`, one GPU, cap 4 GPU-h)
The lane waits until E-0093-s6lane and E-0093-s7lane hold their GPUs (or have ended), then for an empty GPU (two checks 300 s apart). It runs:
1. the tiny model on CUDA (the real kernels), both arms;
2. `accept93hp.py` on Qwen3.5-4B, arms kv2p (W4 + KV2 + PACE48) and kv4 (W4 + KV4), the 8 mixed-length E-0090 prompts (length quantiles over the first 200 items), greedy 1,024 tokens. Checked: packed B = 1 vs rotated fake B = 1 (max gap before the first divergence, argmax agreement, first divergence); packed B = 1 vs 8 / 24 bitwise; graph-mode B = 8 vs eager B = 1 bitwise + capture status → `results/s8/acc_<arm>.json`;
3. `bench93hp.py`, B = 50 E-0090 items, 32K caps (Tmax = max prompt + 32,768), n = 1,024 greedy, modes eager / graph / fakeR (rotated fake) → `results/s8/bench_kv2p_<mode>.json` (tok/s, peak GiB);
4. `bench93h.py --n 1024` (hyb93b = engine93h, and the hybrid90 HF path) on the same GPU → `results/s8/bench93h_n1024.json`.

**First launch E-0093-s8lane failed (rc 2).** hyb93b.py `exec`s engine93's Triton kernels, and Triton refuses `@jit` from exec on GPU: "@jit functions should be defined in a Python file". **E-0093-s7lane (step 7) failed the same way** at its first GPU step (rc 2, log `results/logs/E-0093-s7lane.log`), so step 7's GPU acceptance has NOT run. Fix: the kernel section is now a real file, `code/k93.py` (verbatim copy of the engine93.py section), and hyb93b.py imports `attn_decode` from it. hyb93b.py was edited after s7lane had ended; no running job used it. Relaunched as **E-0093-s8lane2** (gpu 2, from 13:18 UTC). s7lane was not relaunched; the PI decides.

GPU results so far (E-0093-s8lane2, RTX PRO 6000; JSON files appear when each script ends):
| check | kv2p (W4 + KV2 + PACE48) | kv4 (W4 + KV4) |
|---|---|---|
| tiny model, CUDA kernels, 64 tokens: packed vs rotated fake (first divergence / max gap per prompt) | none in 8 / 8; 0.0078–0.0293 | none in 8 / 8; 0.0078–0.0332 |
| tiny: bitwise B 1 vs 8 / 24 | PASS / PASS | PASS / PASS |
| tiny: CUDA graph (B 8, vs eager B 1) | capture FAILED: "Cannot copy between CPU and CUDA tensors during CUDA graph capture" (the PACE per-row position path copies from the CPU inside the step). The eager fallback then gives NON-identical logits, because the failed attempt has already run one forward that mutates state (a fallback bug: on failure it should return the warm-up result). | captured 1 graph, 62 replays, **bitwise identical** to eager B 1 |
| Qwen3.5-4B storage: rotated K / V of real prefills, `unpack(quant_pack)` vs fq (layers 3, 7; 1,408 tokens) | 0 / 0 values differ | (pending) |
| Qwen3.5-4B packed B 1 vs fake B 1, greedy 1,024: first divergence step / max gap before it, per prompt | 2 / 6.17, 26 / 8.56, 5 / 6.49, 187 / 12.6, 77 / 13.9, 35 / 7.73, 56 / 11.9, 1 / 5.44. **Confounded:** packed uses E-0080's w4packed (E-0068 AWQ+GPTQ). The fake path uses `$QW` = E-0086 `w4-awqonly` (E-0090's W4). In `layers.0.linear_attn.in_proj_qkv`, 15,434,149 of 20,971,520 values differ (max 0.044). | (pending) |
| Qwen3.5-4B bitwise B 1 vs 8 / 24, graph, wall | running at hand-over (B 1: fake 629 s, packed 1,427 s for 8 × 1,024 tokens; packed pays a W4 unpack of every linear at every step) | pending |
| speed / peak at B 50, 32K caps (eager / graph / fakeR / hyb93b / hybrid90) | pending: `results/s8/bench_kv2p_*.json`, `results/s8/bench93h_n1024.json` | — |

**Same-weights comparison (queued, E-0093-s8wf, `code/lane93hp_wf.sh` → `code/accept93hp_wf.py`).** It starts after s8lane2 ends, on an empty GPU. Packed KV vs fake KV, both with E-0090's fake W4, arms kv2p and kv4, 1,024 tokens, B 1 → `results/s8/acc_wf_{kv2p,kv4}.json`. This is the clean packed-vs-fake number. To run an E-0090 arm with packed W4, E-0086's AWQ-only W4 must first be exported as codes / scales / zeros (E-0080's `awqgptq80.py` export, applied to the AWQ-only build). Until then, use the fake W4 (BF16 weights, packed KV).

### How to run an E-0090 arm with it (after the lane passes)
`run93h.py` with the engine swapped. Replace `R.set_weights(model, 'awqgptq4')` by `HP.load_w4_packed(model, $W4P)` (after set_weights, as accept93hp does), and `H.Engine(model, kvb=..., pace_on=...)` by `HP.EnginePK(model, kvb={i: bits for i in att}, pace_on=True, graph=<True only if the lane's graph check passed>)`. Keep `--bs 50` and the same sampler. Only kv2 / kv4 arms: kv3 needs the 3-bit packing above, and fp stays on hyb93b. The rotation changes the KV codec (D-058), so these outputs are not comparable with E-0090's unrotated arms.

## Step 7 (call 4, user 12-10: batch > 1 must lose no accuracy): batch-invariant hybrid engine
**New file `code/hyb93b.py`** (engine) + `code/run93h.py` (E-0090 arm runner). hybrid90.py, e61, statequant and search_tf5 are not edited: the engine drives the HF Qwen3.5 model from outside.

**Design (hybrid equivalent of call 2's (c))**
- **Fixed row count.** Every decode call runs the HF model on exactly MF = 32 slot rows. Empty slots are dummy rows. B > 32 runs as independent 32-slot slices, each with its own cache. So every GEMM, RMSNorm, gated norm, conv1d update, recurrent gated-delta step, lm_head and the sampler always sees one shape (32 rows; the sampler runs on 1 row). All of these ops are row-local.
- **Recurrent layers (Gated DeltaNet + conv1d).** The recurrent state and the conv state are held per slot row, as 32-row tensors in the HF linear-attention cache layers. The decode step is the model's own per-row kernel on the fixed 32-row shape, so the reduction order is fixed and the state update does not depend on B.
  - Prefill: each item alone at batch 1 through the normal HF path (sdpa). Its states are then copied into its slot.
- **8 full-attention layers.** K / V go in slot buffers (32, nkv, Tmax, D) at the row's own positions; there is no padding. The 1-token decode attention is call 2's own-length Triton split-KV kernel (`attn_decode`, taken verbatim from engine93.py). It is reached by rerouting the `sdpa` entry of ALL_ATTENTION_FUNCTIONS only while the engine decodes.
  - On CPU an fp32 per-row reference is used instead.
- **KIVI (e61 rule: 32-token groups, last 32 tokens BF16).** Fake-quantized per row in own positions at shape (1, h, n, d) after every forward call, the Sess93 rule with pads = 0.
- **PACE48.** The counter per row equals the row's own token count: `statequant.set_positions(model, lens)` runs before every decode call. PACE runs inside arms68's ArmRuntime 'a4' context, as in hybrid90.
- **Continuous batching.** A finished row's slot is refilled with the next item (prefill at batch 1).
- **Not done: packed KV for the hybrid.** Only BF16 and fake KV exist here. engine93's packed kernel assumes the dense KIVI layout (128-token groups, rotation); the hybrid's e61 layout (32-token groups) has no packed kernel yet.

**Results so far**

| test | where | arm | B compared with B = 1 | steps | result |
|---|---|---|---|---|---|
| tiny random-weight 4-layer Qwen3.5 (hidden 256, 3 GDN + 1 full-attention), 8 prompts of 5 / 21 / 33 / 40 / 64 / 70 / 97 / 130 tokens | CPU (fp32 reference attention) | kv2p (KIVI2 + PACE48, calibrated on random tokens) | 8 / 24 / 40 (fillers with random short caps, refilled; B = 40 = two slices) | 48 | **bitwise identical logits, 8/8 prompts, every step**; 0 NaN |
| same | CPU | bf16 | 8 / 24 / 40 | 48 | **bitwise 8/8**; 0 NaN |
| Qwen3.5-4B real weights (BF16), 8 prompts of 38–190 tokens (from the first 40 E-0090 items) | CPU | bf16 | 8 | 3 | bitwise 8/8 (API smoke for the real model) |

- Quantization is active: kv2p and bf16 logits differ from step 0 for all 8 tiny prompts. Step 0 is already affected because PACE rounds at the prompt end and int8-buffers in prefill.
- Engine B = 1 vs HF `generate` at batch 1 (BF16, prompt 1, real model, CPU): step 0 is identical (same prefill). Max |logit gap| over the vocab is 0.22 / 0.30 at decode steps 1 / 2; the argmax agrees at 3/3. These are different arithmetic paths (32-row GEMMs and fp32 attention vs 1-row GEMMs and sdpa), not a batching effect.
- Files: `results/s7/{tiny_cpu_kv2p,tiny_cpu_bf16,real_cpu_smoke_bf16}.json`, logs `results/logs/s7_*.log`.

**GPU acceptance and speed: queued, not run.** No GPU was empty during this call (all 8 had processes). Detached lane **E-0093-s7lane** (pid 547963, `code/lane93h.sh`):
- **GPU choice.** It waits for an empty GPU: no compute process and < 1 GiB used, at two checks 300 s apart. It never takes the GPU of E-0093-lane or E-0093-s6lane (s6lane holds GPU 5). It takes none of 0 / 3 / 7 before E-0093-lane has its GPU, so the earlier lanes keep priority.
- **Steps:**
  1. Tiny model on GPU (Triton kernel path), both arms, 64 steps.
  2. **Acceptance on Qwen3.5-4B:** `accept93h.py --arm kv2p` (W4 AWQ + KIVI2 + PACE48 calibrated as hybrid90) and `--arm bf16`.
     - 8 E-0090 prompts at length quantiles 0 / .14 / … / 1 of the first 200 items.
     - B = 1 / 8 / 24 / 40, fillers refilled. Greedy, 1,024 tokens, no stop.
     - Per step: sha1 of the fp32 logits row, argmax, top-2 margin, NaN flag. PASS = bitwise at every step.
  3. **Speed:** `bench93h.py`, kv2 arm, B = 50 E-0090 items, greedy, 2,048 new tokens each.
     - hybrid90-style HF `generate` (left-padded batch, Sess93 KIVI + own_positions PACE) vs the engine (two 32-slot slices, buffers allocated for max_prompt + 32,768).
     - Records tokens/s (prefill included), the engine's median / p90 decode-call ms and peak GiB.
- **Outputs:** `results/s7/{tiny_cuda_*,acc_kv2p,acc_bf16,bench93h}.json`. Estimate ≈ 1 GPU-h (cap 4).
- **Not yet run anywhere: `run93h.py`** (the sampler and the output format). It only passed `py_compile`. Its first GPU use should be `--smoke --cap 256`.

**How to run an E-0090 arm with it** (uniform arms fp / kv4 / kv3 / kv2; spec / prog arms not ported):
```
source /SSD/actquant_rloop/work/rloop/experiments/E-0093/code/env_hybrid.sh
python -u $E93/code/run93h.py --arm kv2 --shard k --bs 50 --out <dir>      # first: --smoke --cap 256
```
- **Same as hybrid90:** items, chat template, weights, KIVI rule, PACE48, cap 32,768, the E-0064 per-item seeded sampler (T 1.0, top-k 20, top-p .95, one float64 draw per item per token) and the output row fields.
- **Different from hybrid90:**
  - Continuous batching: `--bs` rows are resident and a freed slot takes the next item.
  - Batch-1 prefill.
  - The sampler runs per row.
- **Consequence:** a row's tokens do not depend on `--bs` or on its neighbours. They are not bitwise equal to hybrid90's tokens, which are batch-dependent.
- **Memory:** 2 slices × 32 slots × (prompt + 32K) × 8 layers × 4 KV heads × 256 × 2 (K, V) × 2 B ≈ 68 GiB of KV buffers at `--bs` 50, plus the model. This allocation fits a 96 GB GPU only when the GPU is otherwise empty. With `--bs` ≤ 32 there is one slice (≈ 34 GiB).

## Step 6 (call 3, user D-055 / D-038): packed engine for mixed-bit allocation searches
New file `code/engine93x.py`. It is a copy of engine93; engine93.py is untouched because E-0093-lane uses it.

**What changed**
- (a) **Per-layer, per-K / per-V bits.** engine93 already read `kc.k_bits[l]` / `kc.v_bits[l]` per layer. The kernel takes the bits as compile-time constants, so each (K bits, V bits) pair gets its own compiled kernel. New helper `set_kv_bits(model, kbits, vbits)` sets 36-entry lists on the model's kivi_config, any mix of {2, 3, 4, 8}. Group size stays 128.
  - Batch invariance carries over from call 2: there are no new reductions, the split is still by absolute position, and every op still runs on MF = 32 rows. This still has to be confirmed on GPU (U3 and the acceptance run, below).
- (b) **3-bit packing (HQQ-style: 10 codes per int32, top 2 bits unused).** Exact layout for every bit width:
  - **K:** codes are packed along tokens inside each 128-token block. Block j holds WPK = ceil(128 / PF) words (PF = 32 // bits). Local position p goes to word `j*WPK + p // PF` at shift `(p % PF) * bits`.
  - **V:** codes are packed along channels per token, WPV = ceil(128 / PF) words.
  - A 128-token K block (the quantization unit) never shares a word with another block, so a write is never a read-modify-write.
  - For 2 / 4 / 8 bits, WPK = 128 / PF, so the words are **bitwise identical to engine93's layout** (U1). For 3 bits, WPK = WPV = 13 (130 slots for 128 codes).
  - Quantization is `quant_codes`, the arithmetic of `kivi_packed.quantize_and_pack_last_dim` without the packing. The kernel change is the address and shift formula only.
- (c) **Variable-length continuous batching with per-item caps.** This already existed in engine93: per-item `cap`, `alloc(B, Tmax)` with Tmax rounded to 512, and B > 32 run as 32-row slices. Added: optional per-item `force` tokens (teacher forcing, used by the tests).
  - Checked for B = 24 / 128 with refilled fillers (acceptance, queued) and for B = 24 / 64 / 128 at a 16K cap (bench, queued).
- (d) **Test-script bug fixed.** engine93x fp mode no longer changes the shared kivi_config in `__init__`. It applies `residual_length = 1e9` / `enable_think = False` only inside `prefill` and restores them afterwards.

**Results so far (CPU)**
- **U1 PASS** (`results/unit/unit93x_cpu.json`, log `results/logs/unit93x_cpu.log`). Setup: bits {2, 3, 4, 8} × groups {32, 128}.
  - Unpacking the words returns the codes exactly in all 8 cases. The 3-bit case uses 13 words per 128.
  - For bits 2 / 4 / 8, the words, scales and minimums equal `quantize_and_pack_last_dim` bitwise (6 / 6).
- **U2 / U3: not run on CPU.** The Triton interpreter (`TRITON_INTERPRET=1`, triton 3.6.0) fails on the kernel's scalar loop bound (`range(t_lo, t_hi, BN)` with `t_hi` from a load: "only 0-dimensional arrays can be converted to Python scalars"). They run first in the GPU lane (`unit93x.py --device cuda`). The lane stops if they fail.
- **(d) PASS** (`results/unit/dfix93x.json`). Test: build an fp engine, then an engine85 Engine in the same process (mock model).
  - engine93x: kivi_config unchanged, and engine85 constructs.
  - Old engine93: it changes `residual_length` 128 → 1e9 and `enable_think` True → False, and engine85 then fails its assert. This reproduces the call-2 bug.

**GPU tests: queued, not run.** No GPU was empty during this call. At 11:15 UTC all 8 GPUs had processes, using 24–79 GB each. Detached lane **E-0093-s6lane** (pid 538128, `code/lane93x.sh`, code_rev c1ccfb58):
- **GPU choice.** It waits for a GPU with no compute process and < 1 GiB used, at two checks 300 s apart. It never takes the GPU held by E-0093-lane, and it avoids 0 / 3 / 7 until that lane has taken its GPU.
- **Steps:**
  1. `unit93x.py --device cuda` (U2: mixed layers (3,3) (2,4) (8,2) (4,8), packed kernel vs an fp64 reference; U3: alone vs batch bitwise).
  2. `accept93x.py --cfg mixA` then `--cfg mixB`, with B = 1 / 8 / 24 / 128.
  3. `bench93x.py`.
  4. `accept93d.py --arm fp16 --engines e93:fp,e85` (the engine85 fp16 baseline leg, in one process with the fix).
- **Outputs** go to `results/s6/`. Estimated ≈ 2.5 GPU-h.
- **Acceptance design** (`code/accept93x.py`): 8 prompts, the same as call 2.
  - The fake path runs at B = 1, greedy, 1,024 tokens, and keeps every logits row.
  - The packed path runs at B = 1 / 8 / 24 / 128 with the test rows **forced to the fake tokens**, so all runs see the same inputs.
  - Per step it records a 64-bit checksum (bitwise test across B), argmax and top-2. At B = 1 it also records packed vs fake: max |logit gap| over the vocab, argmax agreement, and the margins at each disagreement.
  - Configs (`code/accept93x_cfgs.py`): mixA K = [4,2,8,4,2,4]×6, V = [2,4,2,8,4,2]×6; mixB (3-bit) K = [3,4,2,3,8,3]×6, V = [3,2,4,3,3,8]×6. Weights W4 (AWQ table), group 128.
- **Cost design** (`code/bench93x.py`): Tmax = 256 + 16,384 (16K generation cap).
  - Packed runs: w4kv4, w4kv2 and mixB at B = 24 / 64 / 128. engine85 fake w4kv2 runs at B = 24.
  - Decode tok/s and peak memory are read at contexts 1K / 8K / 16K.
  - From these: GPU-h per 100 MATH items ≈ 100 × 5,000 / tok/s at the mean context (prompt + ≈ 2.5K) / 3,600 at full batch. This is not computed yet: it needs the bench numbers.

**How to run a mixed-bit arm (dense, packed)**
```
cd /SSD/actquant_rloop/work/search_tf5; source /SSD/actquant_rloop/work/rloop/experiments/E-0093/code/env.sh
# in the runner (as run89.py, with engine93x):
import engine85 as E85, engine93x as X
ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of('w4kv4', cfg['linear']))      # or the arm's own W arch
X.set_kv_bits(model, kbits, vbits)            # 36 + 36 ints in {2,3,4,8}; group 128; no ThinK pruning in packed mode
eng = X.Engine(model, mode='packed'); eng.alloc(B, max_prompt + cap + 16)
eng.run(items, cap, greedy, seed, on_done)    # item['cap'] = per-item cap (<= 16K), continuous batching, B > 32 in 32-row slices
```
Bits must be in {2, 3, 4, 8}. With group 128 and sink 8, the first 128 K tokens stay FP (`fk = 128`), as in engine93.

## Summary (call 2, step 5 — user D-054: solve it in our engine)
- **Fixed dense engine `code/engine93.py`** (a batch-invariant copy of engine85; engine85 itself is untouched). It has three modes: `fp`, `fake` (engine85's fake-quant rule) and `packed` (real 2 / 4 / 8-bit KIVI storage).
  - (a) **Packed attention split.** The split is fixed by absolute position: chunks of 512 tokens of the row's own length. That is stronger than "from T only", because T itself depends on the longest row. Partials are combined in sequential order. `pv_out_fixed` is the T-only-split drop-in for the HF packed path. It is written but not run in any test.
  - (b) **Pad-free quantization.** Kept from engine85: batch-1 prefill, every row stored from its own position 0, K groups and the V window counted in own positions. The packed mode follows the same rule.
  - (c) **Batch-invariant ops.** Every dense decode op runs on a **fixed row count MF = 32**, with dummy rows; a batch above 32 runs in 32-row slices. This covers embedding, RMSNorm, the q/k/v/o and MLP GEMMs, lm_head, the V fake-quant and its Hadamard matmul, and the sampler. cuBLAS therefore always sees one shape. Attention is a new Triton split-KV decode kernel: fp32 IEEE dots, online softmax, fixed 32-token inner blocks, and chunks fixed by absolute position. Each row reads only its own length, so nothing depends on B, T or the other rows. No external `batch_invariant_ops` / vLLM package was used: this is the "fixed-tile torch ops + own Triton kernel" route.
  - Buffers are zero-initialized, which removes exec_1's NaN-tail risk (T3).
- **Kernel unit test (GPU 5, `results/unit/kunit93.json`): PASS.**
  - bf16 kernel vs an fp64 reference: max abs error 3.0e-7.
  - The same row alone vs in a batch of 24 (4 rows tested), at permuted batch positions, and with the other rows' contents and lengths changed: **bitwise identical**.
  - Packed kernel (k2v2 g128, k4v4 g128, k2v2 g32) vs an fp64 reference on the dequantized values: max abs error ≤ 5.6e-7. Alone vs batch: bitwise identical.
- **(d) Fixed hybrid cache `code/fixhybrid93.py`.** For each row, the KIVI K groups and the BF16 residual window are counted from the row's own first real token, and the PACE counter starts at −pads. Left padding is kept. Verified on exec_1's random-weight 4-layer Qwen3.5 setup (`code/test_hybrid93.py`, CPU, `results/unit/hybrid93_cpu.json`):
  - **H4 PASS:** every row's stored K / V equals, bitwise, the alone rule applied to the same raw values. That holds at all positions, for all 4 rows (pads 470 / 380 / 230 / 0), and quantized counts match (64 / 128 / 288 / 512). Before the fix, 64–288 K positions per padded row differed.
  - **H5 PASS:** the instrumented PACE rounding hits (layer, own position) in the batch equal the row's alone run (15 / 15 / 18 / 21 hits).
  - H1 (pad id) and H2 (other rows) stay bitwise.
  - H3 end to end, quantized arm, alone vs batch: logits relative difference is **0.0098–0.0113**. The BF16 arm is 0.0088–0.0099; before the fix it was 0.029–0.033. The stored K / V still differ (max abs 2.1–2.3; relative 0.04–0.08 vs BF16's 0.002–0.007), including the 0-pad row. These are 2-bit code flips caused by the BF16-level numeric differences, which now also include prefill pieces split at the other rows' PACE boundaries. They are not a grid mismatch: H4 shows the grid is identical.
- **Dense acceptance test** (`code/accept93.py`). Setup: Qwen3-8B, 8 E-0089 MATH prompts with thinking template, lengths 33 / 51 / 60 / 69 / 80 / 94 / 136 / 499 (so the K-group and V-window boundaries are crossed during decode); greedy, 1,024 tokens, no stop. B = 1 runs each prompt alone, B = 8 runs the 8 together, and B = 24 runs them among 40 fillers with caps 40–900 that finish, move rows and are refilled. Each test step's fp32 logits row is reduced to a 64-bit checksum, plus argmax and top-2. Results in `results/accept/`.

  | engine / path | B1 vs B8 | B1 vs B24 | NaN steps | wall B=1 (8 × 1,024) / B=8 / B=24 (s, 3 jobs sharing gpu5) |
  |---|---|---|---|---|
  | **engine93 fp (fp16)** | **bitwise, 8/8 prompts, 1,024/1,024 steps** | **bitwise 8/8** | 0 | 957 / 117 / 171 |
  | **engine93 fake (W4KV2)** | **bitwise 8/8** | **bitwise 8/8** | 0 | 1,024 / 121 / 148 |
  | **engine93 packed (W4KV2)** | **bitwise 8/8** | **bitwise 8/8** | 0 | 559 / 71 / 120 (gpu5 shared with E-0091's smoke for part of B = 1) |
  | engine85 fake (W4KV2, current engine) | not bitwise: 5/8 prompts differ | not bitwise: 8/8 differ | see below | 915 / 116 / 179 |
  | engine85 fp (fp16) | not run: harness bug, below | | | |

  - **engine85 NaN logits (exec_1's T3 risk, now seen on GPU).** In these runs, engine85 produced all-NaN logits in many test rows from step 1 on. Greedy then emits token id 1 for the rest of the row.
    - B = 1: 5 of 8 prompts from step 1, and 2 more from steps 286 / 197.
    - B = 8: 6 of 8.
    - B = 24: 2 of 8, plus 1 from step 23 and 1 from step 1,020.
    - Which rows get NaN changes with B and with the process's memory history. engine85 allocates K / V with `torch.empty` (engine85.py:58), and the EFFICIENT SDPA reads the masked tail `[len+1, T)`.
    - engine93 (zero-initialized buffers, own kernel reading only `[0, len]`) had 0 NaN steps.
  - **Registered runs are clean.** A read-only scan of every E-0085 raw file (`/SSD/actquant_rloop/E-0085/raw/*.jsonl`, 100 rows each) and of E-0089's raw files written so far (fp16 / w4kv2 / w4kv3 / w4kv4 200 rows; grid_lo 197, knap_lo 196) found **0 rows with a NaN log-prob and 0 rows with ≥ 32 consecutive token-1**. So the NaN cases here come from this test's conditions: buffers reused after `free()` within one process, and 3 processes on one GPU. I did not find them in the registered runs. They remain a latent risk of engine85.
  - **engine85 numeric non-invariance without NaN.** Prompt 2 (60 tokens) is NaN-free in B = 1 up to step 197 and in B = 24 throughout. Its logits checksums differ from step 1, and its greedy tokens diverge at step 88 (top-1 logit difference 0.25 at the first differing step). This is the kernel-shape effect (GEMM M, SDPA T) that engine93 removes.
  - engine93 packed vs engine93 fake at B = 1: greedy tokens first differ at steps 233 / 99 / 241 / 120 / 122 / 178 / 160 / 45 (prompts by length 33 … 499). The paths do different arithmetic: packed codes come from raw prefill K / V and rotate q in fp32, while fake applies bf16 rotate / unrotate around each quantization. Neither path depends on the batch.
  - engine85 vs engine93 at B = 1 (both greedy, NaN-free rows): token streams first differ at steps 342 / 19 / 197 for prompts 0 / 1 / 2. These are different arithmetic paths (SDPA bf16 vs fp32 IEEE attention, M = 1 vs 32 GEMMs), not a batching effect.
  - Harness bug: in the fp16 process, `engine93.Engine(mode='fp')` sets the shared `kivi_config.residual_length = 1e9` (as engine85's fp mode does). engine85's constructor then failed its `residual_length == 128` assert, so the engine85 fp16 baseline leg did not run (job E-0093-acc-fp16 rc 1 after the engine93 fp leg passed). It is a baseline only; the W4KV2 engine85 leg already shows the non-invariance.
- **Throughput (batch 24 at 16K, engine85 vs engine93) and (e): not measured in this call.** Both are queued in the detached lane E-0093-lane. It waits for the first GPU of 0 / 3 / 7 released by E-0090 phase A (≈ 16–17 h), then writes `results/bench/{w4kv2,fp16}.json` and `results/hyb/cmp.{json,md}`. Wall times in the table above are not throughput measurements: three jobs shared one GPU.

## Jobs (this call)
| run_id | where | what | status at hand-over |
|---|---|---|---|
| E-0093-kunit / -kunit2 / -kunit3 | gpu5 | kernel unit test (the first two failed on test-script bugs: shared memory → `num_stages=1`; a list-slicing bug in the test) | done (kunit3 rc 0) |
| E-0093-acc-w4kv2-e93 | gpu5 | acceptance, W4KV2, engine93 fake + packed, B 1 / 8 / 24 | done rc 0 (both bitwise) |
| E-0093-acc-w4kv2-e85 | gpu5 | the same with the current engine85 (baseline) | done rc 0 |
| E-0093-acc-fp16 | gpu5 | acceptance, fp16, engine93 fp + engine85 | rc 1: engine93 fp passed and saved; engine85 leg hit the harness bug |
| E-0093-lane | waits for the first of gpu 0 / 3 / 7 released by E-0090 phase A (end line + < 1 GiB) | `code/lane93.sh`: throughput bench (w4kv2: e85 / e93 fake / e93 packed; fp16: e85 / e93 fp; B × ctx = 24×16K, 24×1K, 1×16K, 1×1K) → hybrid smoke (2 items, cap 2048) → (e) hybrid93 kv2 then kv4, E-0090 shard 0, B = 50, cap 32K → cmp93 vs E-0090's padded kv2_s0 / kv4_s0 | waiting (pid in jobs.jsonl) |

Note: the three acceptance jobs shared GPU 5 (10:38–11:13 UTC). E-0091's run5d smoke also ran on GPU 5 from 10:49 (exec_p2 note above) while they were there. All E-0093 jobs on GPU 5 have ended; none will restart there.

## How to run an arm with the fixed engine
- Dense: same as run89.py, with `import engine93 as G` and `G.Engine(model, mode='fake' | 'packed' | 'fp')`. The `Engine.run` signature is engine85's, plus an optional per-item `cap`. Environment: `source experiments/E-0093/code/env.sh` (E-0089 env + E-0093/code first, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), cwd = search_tf5. `E93_MF` sets the fixed row count; default 32, and B ≤ 32 is one slice. Packed mode needs no ThinK pruning and bits in {2, 4, 8}.
- Hybrid: `python $E93/code/hybrid93.py --arm kv2|kv4 --shard k --bs 50 --out <dir>` under `code/env_hybrid.sh`. It is hybrid90.py verbatim, except `Sess93` (per-row own-position KIVI) and the `own_positions(pads)` PACE context. Uniform arms only; the spec / prog arms are not ported.

## Step 5 files
`code/engine93.py`, `code/kunit93.py`, `code/accept93.py`, `code/bench93.py`, `code/fixhybrid93.py`, `code/test_hybrid93.py`, `code/hybrid93.py`, `code/cmp93.py`, `code/lane93.sh`, `code/job.sh`, `code/env.sh`, `code/env_hybrid.sh`; results in `results/unit/`, `results/accept/`, `results/bench/`, `results/hyb/`, logs in `results/logs/`.
Code hash at the lane launch: `7616fb009a8bb1d1b40db4c9bb4f75a97b35e86e57b60c351093c8c2e95fa4fd`.



## Call 1 summary (question 1)
- **Dense (engine85, used by E-0085 / E-0089): no batching bug in the codec.** Every prefill runs at batch 1. Each row starts at position 0. The K/V fake quantizer works on one row at a time (K), or on each token separately (V). Over 2,180 row checks, re-quantizing each row by itself gave bit-identical results (T4). Changing the other rows' tokens left row 0 bit-identical (T2). Changing the finite contents of the unused buffer positions also changed nothing (T3b). The batch-of-4 vs batch-of-1 difference (T1) comes only from GEMM / SDPA arithmetic on different shapes, which is question 2. **One open risk:** non-finite values (NaN) in the unused buffer tail `[len+1, T)` turn every row's logits into NaN from step 0 on the CPU SDPA path (T3). engine85 allocates that buffer with `torch.empty` (engine85.py:58). This has not been checked on GPU with the EFFICIENT_ATTENTION kernel that the runs used. The command to run it is below.
- **Hybrid (hybrid90 + e61 + statequant PACE, used by E-0090): question 1 FAILS. This is a systematic, by-design difference.** Pad content does not leak: changing the pad id or the other rows' content gave bit-identical results for every row (H1, H2), and position ids are correct per sequence. But the KIVI group grid, the residual window and the PACE state-rounding schedule all count positions in **padded** coordinates. So a left-padded sequence is quantized differently from the same sequence run alone:
  - On the same raw K values, every quantized K position of every padded row differs (64 / 132 / 288 positions). V differs at 4–22 positions where the residual window boundary moved (H4).
  - The longest row (0 pads) matches exactly.
  - The quantization rule itself is row-independent (bitwise).
  - End to end, the quantized arm's alone-vs-batch K difference is about 40× the BF16 arm's (max abs 2.0–2.3 vs 0.047). Logit relative difference is about 3× (0.029–0.033 vs 0.009). Again, the 0-pad row matches the BF16 level (H3).
- Under the prereg's Use line ("If 1 fails: a bug; affected runs ... get a fix round"), this applies to the E-0090 hybrid quantized arms (B = 50, left-padded). E-0085 / E-0089 dense are not affected by this mechanism. They still depend on the open NaN-tail GPU check.

## Milestones
- [x] code written: `code/test_dense.py`, `code/test_hybrid.py`
- [x] sanity / unit tests run on CPU (results/unit/dense_cpu.json, hybrid_cpu.json; logs in results/logs/)
- [ ] smoke through the production scorer: not applicable. This probe has no registered win / kill rows or per_unit metric. score.py was not run.
- [ ] GPU repeat of step B (no empty GPU during this call)
- [ ] questions 2-3 (not in this call)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0093): `bae3215f66aeacfa5e20950a37c321abca4785bd6d9805fe503302c9c95941a4`

## Step A — code trace (file:line)

### Dense: experiments/E-0085/code/engine85.py
| where | what happens | can a pad or another sequence change this sequence's quantized values? |
|---|---|---|
| engine85.py:68 | prefill = `self.m(torch.tensor([ids]), cache=KIVI cache)`, **batch 1, one sequence per call** (Engine.run calls it per item, :134) | no: no padding and no other sequence in prefill |
| engine85.py:73 | prefill K / V copied into row r at positions `[0, n)`: rows start at their own position 0, no left padding | no |
| engine85.py:58 | buffers `torch.empty(B, 8, Tmax, 128)`: positions `>= len` hold uninitialized memory or stale data of an earlier occupant (move() copies only `[:n]`, :78-81) | only through attention (next row) |
| engine85.py:86-88, 97 | position = each row's own length `ln` (rotary at `ln[:, None]`); SDPA over `K[:A, :, :T]`, `T = roundup16(max(lens)+1)`, bool mask `arange(T) <= ln`: shorter rows see masked positions `(len, T)` | finite tail values: none (T3b bitwise). **non-finite tail values: yes on the CPU path** (T3: NaN logits from step 0). GPU EFFICIENT kernel not tested. A tail exists even at B = 1 (up to 15 positions from the round-up to 16) |
| engine85.py:100-104 | K: rows with `new % 128 == 0` quantized one at a time on `K[r:r+1, :, new-128:new]` (per channel over the row's own 128 tokens; sink group FP; row's ThinK mask) | no (one row per call; group grid in the row's own positions) |
| engine85.py:105-109 | V: rows with `new > 128` gathered (`vi`) and quantized in one call on position `new-129` of each row; fake_quant 'token' = groups over channels within one token (search_tf5/quant/kivi_utils/new_pack.py:304-320) | no in exact arithmetic. The Hadamard rotation `inp @ H` (search_tf5/model/kv_rotation.py:102-103) is one matmul over the gathered rows. On CPU this is bitwise row-independent (T4, up to 4 rows). On GPU a different M could pick a different kernel (not tested) |
| engine85.py:94-98, 110 | batched projections / MLP / lm_head GEMMs | numerics only (question 2) |

### Hybrid: experiments/E-0090/code/hybrid90.py + e61.py (+ E-0068 arms68 / arms, StateQuant)
| where | what happens | pad / other-sequence effect |
|---|---|---|
| hybrid90.py:70, 76 | `tok.padding_side='left'`, the whole shard (B = 50) in one padded `model.generate`; pad = EOT (:71) | — |
| transformers generation/utils.py:950-952 | position ids = `cumsum(attention_mask) - 1` (pads 0) | none: verified per row (first real token at position 0, last at len-1) |
| transformers models/qwen3_5/modeling_qwen3_5.py:606 + masking_utils.py:1543-1551 | GDN input hidden states multiplied by the padding mask in multi-token calls: pads feed zeros to the projections, the causal conv and the delta rule (state stays 0 through pads) | none in exact arithmetic; pad id changes nothing bitwise (H1). Chunk boundaries of the chunked delta rule are in padded coordinates (numerics only) |
| hybrid90.py:36 (= e61.py:211) | `target = ((n - 32) // 32) * 32` with **n = padded cache length**; groups `[d0, target)` in padded positions | **yes (systematic).** A row with p pads has K groups at own positions `[32j - p, 32j + 32 - p)`; alone `[32j, 32j+32)`. The quantized count is `((n_own + p - 32)//32)*32 - p` vs `((n_own - 32)//32)*32` |
| hybrid90.py:38-39, e61.py:137-159; mask from Proc90 hybrid90.py:52-54 | K: `fq_masked` per channel over 32-token groups, min / max over valid (non-pad) entries only. V: `fq_asym` per token over 32-channel groups, pads not masked | the pad *values* do not enter K statistics (H1 bitwise). The group *membership* is shifted (above). The first group of a padded row holds `32 - p mod 32` real tokens. Pad V entries are quantized but masked in attention |
| StateQuant patch.py:98-103, 110, 128-129 (prefill) and :154-163 (decode) | PACE position counter starts at 0 for every row at the first **padded** column; state rounded where `pos % 256 == 0` (prefill) / `% 8` (decode) | **yes (systematic):** rounding happens at own positions shifted by p. Example: a row with 230 pads is rounded at own 26, 282, then decode 306, ...; alone at 256, then 304 (H5, computed from this rule) |
| StateQuant patch.py:49-56, 80-84; presets.py:55-62 | int8 k/v buffer rounding per (batch, position, head); PACE quantizer groups inside one row's state | no |

## Step B — question 1 unit tests (CPU; no GPU was empty, see GPUs)
Setup: random-weight models with the real layer shapes, through the real code. **Dense:** 2-layer Qwen3 with 32 q / 8 KV heads × 128, hidden 4096; engine85's own `Engine` source with `device='cuda'` → `DEV` and the EFFICIENT sdpa context → nullcontext on CPU; W4KV2 cache rule (K / V 2-bit, g128, residual 128, sink 8, Hadamard). Prompt K / V are written by a raw batch-1 forward (engine85 prefills at batch 1 anyway), then 300 teacher-forced decode steps; prompt lengths 40 / 100 / 127 / 200. **Hybrid:** Qwen3.5-4B layers 0-3 (3 GDN + 1 full attention, vocab cut to 2048), kv2 arm without W4 weights; Sess61 with per-layer bits {3: 2} (same code as Sess90.quant_kv), arms68.SessProc (= Proc90 without prog), PACE-4/8 + int8 buffer calibrated on 2 × 1024 random tokens. model.generate with left padding, 40 teacher-forced decode steps; prompt lengths 60 / 150 / 300 / 530 (pads 470 / 380 / 230 / 0). Runtime 17 s (dense); hybrid a few minutes (not timed); 16 threads.

### Dense (results/unit/dense_cpu.json)
| test | row 0 (len 40) | row 1 (100) | row 2 (127) | row 3 (200) |
|---|---|---|---|---|
| T1 batch-of-4 vs alone: K/V bitwise / logits max abs | no / 0.113 | no / 0.133 | no / 0.135 | no / 0.117 |
| T1 control: alone vs alone repeat | bitwise | | | |
| T2 other rows' tokens changed | bitwise (K, V, logits) | | | |
| T3 tail filled NaN vs 0 | **NaN logits from step 0** | NaN | NaN | NaN |
| T3b tail filled 1000.0 vs 0 | bitwise | bitwise | bitwise | bitwise |
| T4 every fake_quant call re-run one row at a time | 614 calls (600 V, up to 4 rows; 14 K, 1 row), 2,180 rows: **0 not bitwise** | | | |
In T1, layer-0 K first differs at decode positions 41 / 111 / 143 / 356, which depend only on the token. So the source is GEMM shape (M = 4 vs 1), not the codec (T4).

### Hybrid (results/unit/hybrid_cpu.json)
| row (len, pads) | H1 pad id 0 vs 7 | H2 other rows changed | quantized tokens batch / alone | H3 quant arm: K3 max abs, rel / logits rel | H3 BF16 arm: K3 max abs, rel / logits rel | H4 same raw values: K / V positions differing | PACE prefill rounds (own pos) batch / alone |
|---|---|---|---|---|---|---|---|
| 0 (60, 470) | bitwise | bitwise | 42 / 64 | 2.006, 0.325 / 0.033 | 0.047, 0.007 / 0.010 | 64 / 22 | [42] / [] |
| 1 (150, 380) | bitwise | — | 132 / 128 | 2.272, 0.259 / 0.031 | 0.047, 0.006 / 0.009 | 132 / 4 | [132] / [] |
| 2 (300, 230) | bitwise | — | 282 / 288 | 2.271, 0.324 / 0.029 | 0.047, 0.007 / 0.009 | 288 / 6 | [26, 282] / [256] |
| 3 (530, 0) | bitwise | bitwise | 512 / 512 | 0.047, 0.002 / 0.009 | 0.035, 0.002 / 0.009 | 0 / 0 | [256, 512] / same |
- H1 / H2 cover every saved tensor (K, V of layer 3; recurrent state and conv state of layers 0-2; logits): all bitwise.
- H4 batch rule applied to each row by itself (with its pads) = batch result, bitwise for K and V in all 4 rows. The rule is row-independent; only the coordinate grid differs.
- State: GDN recurrent-state relative difference alone-vs-batch is 0.029-0.061 in the quantized arm vs 0.004-0.011 in the BF16 arm (layers 1-2), rows 0-2. Row 3 is 0.013-0.018.
- The PACE rounding positions in the table are computed from the patch.py rule (not instrumented).

## GPU repeat (ready; run only on an EMPTY GPU, about 5 min, < 10 GB)
```
cd /SSD/actquant_rloop/work/rloop; E=experiments/E-0093
CUDA_VISIBLE_DEVICES=<g> bash -c "source experiments/E-0085/code/env.sh; python $E/code/test_dense.py --device cuda --out $PWD/$E/results/unit" > $E/results/logs/test_dense_cuda.log 2>&1
CUDA_VISIBLE_DEVICES=<g> bash -c "source experiments/E-0090/code/env.sh; python $E/code/test_hybrid.py --device cuda --out $PWD/$E/results/unit" > $E/results/logs/test_hybrid_cuda.log 2>&1
```
(Wrap with the START / EXIT stamps and add jobs.jsonl lines per rules 4-6 when launched detached.) The key reading is dense T3 on GPU. If NaN tails also poison the EFFICIENT kernel, zero-initialize the buffers (`torch.zeros` at engine85.py:58), or zero the tail in move(), before trusting B > 1 and B = 1 runs alike.

## Probe p2 (exec_p2, 2026-12-10 10:51 UTC): blocked, not run
GPU 5 (the only GPU assigned) was not empty at the check. It had 75.3 GB used by the three E-0093 acceptance jobs (pids 527326 / 527488 / 527406) **and E-0091's run5d smoke (pid 530355, started 10:49)**. The brief says to stop if E-0091 has started on GPU 5, so nothing was launched. Details and what unblocks it: `results/probes/p2.md` (an empty GPU for about 1 GPU-h).

## Calls
- 2026-12-10 · call 10 (exec_10, step 12, Q-032 + D-061).
  - Wrote `code/engine93sp3.py`, `code/fake93k3.py`, `code/kvlayout.py`, `code/unit93sp3.py`, `code/accept93sp3.py`, `code/check93sp3.py`, `code/bench93sp3.py` and `code/lane93sp3.sh`.
  - Results: `results/s12/smoke/*` (incl. smoke.md); logs `results/logs/E-0093-s12lane{,2,3}.log`. `jobs.jsonl` and `report.md` updated.
  - Nothing outside experiments/E-0093 changed. No file used by s11lane2 was edited.
  - Lanes: s12lane failed (rc 2) and s12lane2 failed (rc 2), both at the smoke gate (check bugs, see Step 12). s12lane3 is running.
  - GPU-h so far ≈ 0.3 (2 smokes on GPU 5). Lane3 estimate ≈ 1.5, cap 4.
  - Step 1: read s11lane2's results after it ended (rc 0, 16:03 UTC) and completed Step 11 "Lane2 results".
  - The brief's rule text names E-0086; I followed "This call" (E-0093).
- 2026-12-10 · call 9 (exec_9, step 11, Q-031 rule (a)).
  - Wrote `code/engine93sp2.py`, `code/fake93k.py`, `code/accept93sp2.py`, `code/bench93sp2.py`, `code/kvbytes93.py`, `code/lane93sp2.sh`.
  - Results: `results/s11/` (smoke incl. `smoke/smoke.md`, lane outputs); `jobs.jsonl` and `report.md` updated.
  - Nothing outside experiments/E-0093 changed. engine93sp.py is untouched (step 10's lane had ended, rc 1 on the bench argparse bug, before this call).
  - The brief's rule text names E-0086; I followed "This call" (E-0093).
  - GPU-h: smokes ≈ 0.07 + killed lane ≈ 0.28; lane2 estimate ≈ 1.0 (cap 4).
  - Killed my own lane E-0093-s11lane (bug in my edit), fixed it, re-smoked, relaunched as E-0093-s11lane2.
  - Cleanup: nothing temporary was created outside results/s11. `results/s11/smoke2/knap5.155_steps.json` was deleted (smoke per-step dump, not cited). The Triton cache `/SSD/actquant_rloop/E-0093/triton` stays: the lanes use it.
- 2026-12-10 call 8 (exec_8, step 10): engine93sp (ThinK pruning + groups + per-linear W) built; smoke; knap7 acceptance PASS on storage / batch invariance; lane E-0093-s10lane (grid344 + speed) left running. Files: code/engine93sp.py, code/accept93sp.py, code/bench93sp.py, code/lane93sp.sh, results/s10/*, jobs.jsonl, report.md.
- 2026-12-10 · call 7 (exec_7, step 9 speed).
  - Wrote `code/engine93s.py`, `code/kunit93s.py`, `code/sweep93s.py`, `code/bench93s.py`, `code/accept93s.py`, `code/attrib93s.py`, `code/table93s.py` and `code/lane93s.sh`.
  - Results: `results/s9/*`, logs `results/logs/E-0093-s9lane{A,B,B2,C}.log`; `jobs.jsonl` and `report.md` updated.
  - Nothing outside experiments/E-0093 changed; engine93x.py is untouched.
  - GPU-h ≈ 1.3 (GPU 5).
  - The brief's rule text names E-0086; I followed "This call" (E-0093).
  - `engine93s.py` was edited twice while lane A ran:
    - an `oldk` attribution flag, off by default;
    - the BN rule for K8 + 3-bit layers.
    Lane A had already imported the module. Neither edit changes a mixA layer (mixA has no 3-bit layer). The mixB results come from lane C, on the final code.
- 2026-12-10 · call 5 (exec_5, step 8): wrote `code/hyb93hp.py`, `code/accept93hp.py`, `code/bench93hp.py`, `code/lane93hp.sh`, `code/accept93hp_wf.py`, `code/lane93hp_wf.sh`, `code/k93.py`; edited `code/hyb93b.py` (Triton kernels imported from k93.py; s7lane had already failed); ran CPU tiny tests (`results/s8/tiny_cpu_{kv2p,kv4}.{json,log}`); launched detached lanes E-0093-s8lane (failed rc 2, Triton/exec), E-0093-s8lane2 and E-0093-s8wf (jobs.jsonl launch / submitted lines). Nothing outside experiments/E-0093 changed. GPU-h used by the end of this call ≈ 0.75 (s8lane2 on gpu2 since 13:18 UTC); lane estimate ≈ 3 in all, cap 4. Code hashes (16 hex) at launch: s8lane 618138833b956821, s8lane2 7feef7f2f8fbe993, s8wf 1bc4b8f93dccf368 (s8wf only added new files).
- 2026-12-10 · call 4 (exec_4, step 7): wrote `code/hyb93b.py`, `code/accept93h.py`, `code/bench93h.py`, `code/run93h.py`, `code/lane93h.sh`; ran the CPU tests (`results/s7/*.json`, `results/logs/s7_*.log`); launched the detached lane E-0093-s7lane (jobs.jsonl launch / submitted / note lines). Nothing outside experiments/E-0093 changed. GPU-h used in this call: 0 (lane estimate ≈ 1). Code hash `88cdae9453478f0521e19c115acfbfc01638369749cdcd4dd20ca6cd851e5df3` (the lane's launch line says 31a15c82…; accept93h.py got a CPU-only branch and run93h.py was added before the lane reached python, recorded in a jobs.jsonl note line).
- 2026-12-10 · call 3 (exec_3, step 6).
  - Wrote `code/engine93x.py`, `code/unit93x.py`, `code/dfix93x.py`, `code/accept93x.py`, `code/accept93x_cfgs.py`, `code/accept93d.py`, `code/bench93x.py` and `code/lane93x.sh`.
  - Ran U1 and (d) on CPU: `results/unit/unit93x_cpu.json`, `results/unit/dfix93x.json`, logs `results/logs/{unit93x_cpu,dfix93x_cpu}.log`.
  - Launched the detached lane E-0093-s6lane (jobs.jsonl lines added).
  - Nothing outside experiments/E-0093 changed. GPU-h used in this call: 0 (the lane estimate is ≈ 2.5).
  - The brief's rule text names E-0086; I followed "This call" (E-0093).
  - Code hash: `c1ccfb5810195c55e26914d4ffab7fd28907860170953789b7a7be9062c4c922`.
- 2026-12-10 · call 2 (exec_2, step 5).
  - Wrote fixes (a)–(d): `code/engine93.py`, `code/fixhybrid93.py`, `code/hybrid93.py`.
  - Tests: `code/kunit93.py` (GPU), `code/test_hybrid93.py` (CPU), `code/accept93.py` (GPU, 3 jobs).
  - Throughput and (e) are queued in the detached lane `code/lane93.sh` (`code/bench93.py`, `code/cmp93.py`).
  - Launch helpers: `code/job.sh`, `code/env.sh`, `code/env_hybrid.sh`.
  - Results: `results/unit/{kunit93.json,hybrid93_cpu.json}`, `results/accept/*.json`, `results/logs/*`; `jobs.jsonl` and `report.md` updated.
  - Nothing outside experiments/E-0093 changed. Run-time outputs go to `/SSD/actquant_rloop/E-0093/{raw,triton}`.
  - The prompt's rule text names E-0086; I followed its "This call" section (E-0093), which matches the file's location.
  - GPU-h so far: ≈ 0.9 (gpu5, 3 acceptance jobs ≈ 20–30 min each + unit tests). Lane estimate ≈ 2.6 GPU-h.
- 2026-12-10 · call 1 (exec_1): step A code trace (dense engine85, hybrid90 / e61 / StateQuant patch / transformers Qwen3.5 padding), step B question-1 CPU unit tests. Files: `code/test_dense.py`, `code/test_hybrid.py`, `results/unit/dense_cpu.json`, `results/unit/hybrid_cpu.json`, `results/logs/test_dense_cpu.log`, `results/logs/test_hybrid_cpu.log`, `report.md`. Nothing outside experiments/E-0093 changed. GPU-h used: 0.

- 2026-12-10 · exec_p2: probe p2 blocked (GPU 5 occupied, E-0091 job on it); nothing launched, 0 GPU-h. Files: `results/probes/p2.md`, `report.md`.

## Breakdown and outputs
- Step 5 acceptance: there is no score metric. The breakdown is per prompt (8 lengths) × B (1 / 8 / 24) × path; checksums, argmax and top-2 for every step are in `results/accept/*.json`.
  - Failure types: engine85 NaN rows (all-NaN logits, argmax token id 1 repeated to the cap): 7 / 6 / 4 of 8 prompts at B = 1 / 8 / 24, counting late onsets. engine93: none.
  - Real example (engine85, B = 1, the 69-token prompt): argmax at steps 1–5 = [1, 1, 1, 1, 1], top-2 logits NaN at all 1,023 decode steps. The same prompt at B = 24: [198, 32313, 11, 1077, 752], with finite logits throughout. engine93 at B = 1 / 8 / 24 gives identical checksums on all 1,024 steps.
  - The hybrid (e) comparison will add accuracy, cap rate and output examples once the lane runs.
Per row (sequence length / pad count) and per tensor in the tables above. No generated text: decoding was teacher-forced on random-weight models, so tokens carry no meaning. Signals recorded: raw logits per step and per row (compared bitwise and by max abs / relative difference), stored K / V, GDN recurrent and conv states.

## Deviations from the prereg
- Question 1 was tested on random-weight models with real layer shapes on CPU, not on Qwen3-8B / Qwen3.5-4B on GPU (no empty GPU, brief). The mechanisms found (padded-coordinate grid, NaN tail) do not depend on the weights. Kernel-specific behaviour (GPU EFFICIENT SDPA with NaN at masked positions, GPU matmul row-independence of the Hadamard rotation) is untested until the GPU repeat.
- Dense prefill was a raw batch-1 forward instead of the KIVI prefill. engine85 prefills at batch 1 (engine85.py:68), so the prefill is outside the batch question.
- The hybrid test omits the W4 weight swap. It uses Sess61 with a per-layer bits dict and arms68.SessProc instead of hybrid90's Sess90 / Proc90 (hybrid90.py cannot be imported: argparse at module level). The quant_kv code is identical, and Proc90 = SessProc when prog is None.
- PACE was calibrated on 2 × 1024 random tokens (registered runs: wikitext 8 × 2048).

## Problems / what a fix round needs
- Call 2 / step 5, open items:
  1. (done: packed acceptance passed.)
  2. Throughput and (e) are waiting for a GPU (lane).
  3. The engine85 fp16 baseline leg did not run (harness bug; rerun with engine85 constructed before any engine93 'fp', or in its own process).
  4. engine85's `torch.empty` NaN-tail risk is real on GPU (seen here). Registered runs show no sign of it, but runs that continue on engine85 should zero the buffers, or move to engine93.
  5. Hybrid: after the fix, numeric noise still flips 2-bit codes alone vs batch. That is expected and sits at the BF16 level of the logits. Hybrid fixed copy supports uniform arms only.
- Hybrid (E-0090 quantized arms): sequences in a left-padded batch get a different KIVI group grid, residual window and PACE rounding schedule than alone. Each depends on how much padding the row gets, which depends on the longest prompt in its shard. Fix options:
  1. Per-row offsets: groups and window from each row's own first real position. Sess90.quant_kv needs per-row `d0` / target, and statequant needs `set_positions`-style per-row counters starting at the first real token.
  2. Length bucketing so no row has padding.
  3. B = 1.
  Option 1 keeps B = 50.
- Dense: GPU check of the NaN-tail risk (above).

- 2026-12-10 · call 6 (exec_6): fixed the Triton launch for head_dim 256 (`code/k93.py` num_stages=1), made `code/lane93h.sh` take its GPU from G_ASSIGNED, killed s7lane2 by pid, launched E-0093-s7lane3 on GPU 1; edited jobs.jsonl (append only), report.md.

## Cleanup
- Call 10: nothing deleted. Kept: `results/s12/smoke/*` (cited in smoke.md: unit JSONs, the try-1 / try-2 check outputs, the summary and steps dumps; lane3's smoke overwrites the summary and steps), `code/*sp3*` and `code/kvlayout.py`. The Triton cache `/SSD/actquant_rloop/E-0093/triton` is shared by running lanes. Left running on purpose: E-0093-s12lane3 (pid 628924). It releases its GPU lock `results/logs/gpu<g>.lock` on exit. `code/__pycache__` was written by the lanes' imports and stays while they run.
- Call 8: nothing deleted. Kept: results/s10/smoke/ (cited in Step 10), results/s10/* (lane outputs), code/*93sp*. No temp files outside E-0093; the Triton cache under /SSD/actquant_rloop/E-0093/triton is shared with the other E-0093 lanes and was left as is.
- Call 7:
  - Deleted: `code/__pycache__/accept93x_cfgs.cpython-312.pyc` (< 1 KB, written by my first table93s run) and the session scratchpad (pid files, report draft).
  - `results/s9/bench_smoke.{json,log}` stay: they hold the (a) profile.
  - Kept: `results/s9/*` (cited) and `/SSD/actquant_rloop/E-0093/triton` (Triton cache, used by other E-0093 lanes).
  - No background process of this call remains: lanes A and C exited; lane B / B2 were killed by their pids.
- Call 5: deleted nothing. `code/__pycache__` (2 files) was written by the lanes' imports and is left while they run (delete after they end); the E-0080 extension build cache `~/.cache/e80_packed` already existed and is shared). The CPU tiny kv4 48-token run was stopped by the background time limit; its log was overwritten by the 32-token rerun. Kept: `results/s8/*` (cited). Left running on purpose: E-0093-s8lane2 (pid 578054) and E-0093-s8wf (pid 592748, waits for s8lane2).
- Call 4: deleted `code/__pycache__` (py_compile output, < 100 KB). The first CPU tiny run (full 2560-hidden tiny model, too slow) was killed by its pid; its log was overwritten by the rerun. Kept: results/s7 JSONs and logs (cited). Left running on purpose: E-0093-s7lane (waits for an empty GPU), E-0093-lane, E-0093-s6lane.
- Call 3: deleted nothing. No temporary files were made: runs used PYTHONDONTWRITEBYTECODE, and the interpreter run wrote no cache. Kept the CPU test logs and JSONs (cited above). Left running on purpose: lane E-0093-s6lane (pid 538128). It holds no GPU until one is empty, and it writes `results/s6/`.
- Call 2: deleted nothing. Kept:
  - `/SSD/actquant_rloop/E-0093/triton` (Triton cache; running jobs use it, small);
  - `/SSD/actquant_rloop/E-0093/raw` (the lane's outputs; empty now);
  - all code / results / logs (cited).
  - Failed unit-test logs (`E-0093-kunit.log`, `-kunit2.log`) are kept: they record the shared-memory fix.
- Deleted: nothing (no temporary files, caches or environments were created; PYTHONDONTWRITEBYTECODE=1, no __pycache__).
- Left on purpose: code/, results/unit/*.json, results/logs/*.log (cited above).

## Probe p3 (speed)  — status: running (job E-0093-p3speed)
- Date 2026-12-10. Question: how much faster is hybrid decode (Qwen3.5-4B) with fla `fused_recurrent_gated_delta_rule` + `causal_conv1d_update` than with transformers' reference PyTorch fallback, and do the fast kernels change tokens / batch-invariance.
- **Install (isolated)**: `/SSD/actquant_rloop/E-0093/fastkern` via `pip --no-deps --target`: `fla-core 0.6.1` (pure Triton; the `flash-linear-attention` wrapper package is not needed and was left out) and `causal-conv1d 1.7.0` (built from source, `TORCH_CUDA_ARCH_LIST=12.0`, nvcc, ~9 min). System python unchanged: `python -c "import fla"` still fails there. Only `hyb_p3.py` runs with `PYTHONPATH=fastkern:...` (the "fast" path). CPU import check of both packages: OK.
- **GPU smoke** (kv2, B = 2, 64 steps, GPU 6 chosen by the job as empty): ref path printed the two "falling back to reference PyTorch" warnings, fast path printed none (kernels active); both ran, 128 tokens each. Between the two paths the logits-row crc matched on 0% of steps (different arithmetic, as expected); argmax matched 69.5% over the 64 steps (free-running, so it includes post-divergence steps); max |top-1 logit diff| 8.6 over all steps (also includes post-divergence). Wall 3.3 s ref vs 4.2 s fast at 64 steps (fast includes Triton compile/autotune; not a speed reading).
- **Full matrix (running, sequential on one GPU, no new run after 50 min, cap 1 GPU-h)**: kv2 B = 8 ref / fast; kv2 row 0 alone (B = 1) fast / ref; kv2 B = 50 fast / ref; fp (BF16) B = 8 fast / ref; 4,096 greedy-token cap, first E-0090 items (rows 0..B-1). Per step per row it records argmax, top-1 / top-2 logit and a crc of the fp32 logits row (`results/probes/p3/<run>.npz`, timing in `<run>.json`). Log `results/logs/E-0093-p3speed.log`; the job ends with `DONE`.
- **Results: not yet** (needs ~50 min). Remaining analysis (tokens/s ref vs fast; per-step argmax match, max logit gap, first-divergence step; batch invariance = crc of row 0 in B = 1 vs B = 8 vs B = 50 for the fast path, and for ref) to be done by the next call from the npz files.
- Code (all new, under `experiments/E-0093/code/`): `hyb_p3.py`, `hybrid93_p3.py` (Proc90 copy), `p3.sh`. No file outside `experiments/E-0093/` changed except the new `/SSD/actquant_rloop/E-0093/fastkern` (kept: the running job uses it).
- Cleanup: deleted the causal-conv1d sdist scratch dir (scratchpad). Left on purpose: `fastkern/` (running job), `results/probes/p3/smoke_*` (cited).
- Calls: 2026-12-10 p3 — installed fast kernels isolated, wrote hyb_p3.py / hybrid93_p3.py / p3.sh, smoke OK, launched E-0093-p3speed (appended to jobs.jsonl, report.md).

## Probe p4: hybrid acceptance
Read-only verdict, 2026-12-10 (exec_p4, 0 GPU-h). Sources: `results/s7/acc_{bf16,kv2p}.json`, `results/s7/bench93h.json`, `results/s8/acc_{kv2p,kv4}.json`, `results/s8/bench_kv2p_{eager,graph,fakeR}.json`, `results/s8/bench93h_n1024.json`, `results/logs/E-0093-s8lane2.log`. All GPU runs: RTX PRO 6000, Qwen3.5-4B, 8 mixed-length prompts (36 / 54 / 63 / 69 / 78 / 95 / 128 / 1,414 tokens), greedy 1,024 tokens, MF = 32. NaN steps: 0 in every run.

### Step 7: engine93h (hyb93b, fake KV)
| item | required | measured | verdict |
|---|---|---|---|
| bitwise B 1 / 8 / 24, BF16 | identical logits every step | B 8 and B 24 (and B 40) identical to B 1 for 8 / 8 prompts, 1,024 / 1,024 steps (token-hash compare of all steps: 0 diffs) | PASS |
| bitwise B 1 / 8 / 24, KV2 + PACE48 | same | same: 8 / 8, 0 diffs at B 8 / 24 / 40 | PASS |
| speed vs hybrid90, B 50, 32K caps, n 2,048 (and n 1,024) | no number set; "speed vs hybrid90" | engine93h 230.9 tok/s (n 2,048) / 230.6 (n 1,024); hybrid90 HF path 307.3 / 306.4. Ratio 0.75. | measured, slower by 25 % |
| memory B 50, 32K caps | none set | engine93h peak 76.4 GiB; hybrid90 HF 14.3 GiB (n 2,048) / 12.8 GiB (n 1,024) | measured |
| HF comparison | none | `vs_hf` is only meaningful for BF16 before the first K group (HF has no KIVI); BF16 max logit gap 0.23-0.27 at steps 1-2, then up to 30 | not a gate |

### Step 8: engine93hp (packed W4 + packed Hadamard KV)
| item | required | measured | verdict |
|---|---|---|---|
| bitwise B 1 / 8 / 24, kv2p (W4 + KV2 + PACE48) | identical every step | B 8 and B 24 identical to B 1, 8 / 8 prompts, 1,024 steps | PASS |
| bitwise B 1 / 8 / 24, kv4 | same | same, 8 / 8 | PASS |
| stored values, packed vs fake with rotation (layers 3, 7; 1,408 tokens) | identical | 0 K and 0 V values differ, both arms | PASS |
| Hadamard on K and V | rotated K / V stored, same as the fake reference | rotation at write; output un-rotated once per step. Storage check above shows packed = rotated fake. V rotation is not folded into W_v / W_o (Qwen3.5's elementwise output gate sits before o_proj). | PASS (deployed form differs from D-058: rotation at write, not folded) |
| packed vs fake logits, B 1 (max gap before first divergence / argmax agreement / first divergence step) | small gap, agreement near 1 | kv2p: 5.4-13.9 / 0.02-0.29 / steps 1-187 (median ~30). kv4: 5.7-11.1 / 0.03-0.11 / steps 1-95. Per prompt (kv2p first div, max gap, agree): 2, 6.17, 0.023; 26, 8.56, 0.088; 5, 6.49, 0.032; 187, 12.6, 0.293; 77, 13.9, 0.111; 35, 7.73, 0.060; 56, 11.9, 0.076; 1, 5.44, 0.021. | FAIL as measured, **confounded**: packed W4 is E-0068 AWQ+GPTQ, fake side is `$QW` awq-only; step-0 gap is already 4-6. Not a KV test. The tiny random-weight model, same weights both sides, agreed (no divergence in 8 / 8, gap <= 0.033). |
| CUDA graph, kv4 | bitwise vs eager | captured 1 graph, 1,022 replays, identical for 8 / 8 | PASS |
| CUDA graph, kv2p | bitwise vs eager | capture failed ("Cannot copy between CPU and CUDA tensors during CUDA graph capture"; the PACE per-row position path copies from CPU). Fallback output differs from eager from step 1 on all 8 prompts (the failed attempt already advanced state). | FAIL |
| memory, B 50, 32K caps, kv2p | below fake | eager 19.0 GiB (weights 3.0), graph-mode 19.2 GiB; fake-rotated 76.4 GiB (weights 7.9); engine93h 76.4; hybrid90 HF 12.8 | PASS vs fake (4x lower); hybrid90 HF is lower still |
| speed, B 50, 32K caps, n 1,024, kv2p | no number set | packed eager 126.4 tok/s; "graph" 125.0 (no graph was captured, so this is eager); fake-rotated 221.3; engine93h 230.6; hybrid90 306.4. Packed = 0.41 x hybrid90. B = 8 wall, 1,024 tokens x 8: kv4 eager 301 s vs graph 206 s (1.46x); kv2p 374 s vs 301 s (failed capture, not a graph speed). | measured, packed is the slowest |
| B = 1 packed wall | none | 1,427 s (kv2p), 1,294 s (kv4) vs fake 629 / 500 s: each step unpacks every W4 linear | measured |

Breakdown: bitwise results hold in every cell (2 arms x B 8 / 24 x 8 prompts, all lengths including the 1,414-token prompt). The packed-vs-fake gap does not vary with length (prompt 7, 1,414 tokens, diverges at step 1 like the 36-token prompt); it is present from the prefill, so it comes from the weights, not the KV or the decode path.

### s8wf (E-0093-s8wf)
It is a shell loop (pid 592748, alive) that waited for E-0093-s8lane2 to end (done 15:20 UTC), then for a GPU with no process and < 1 GB, checked twice 300 s apart. Its log holds only the START line and jobs.jsonl has no `gpu` event yet, so `accept93hp_wf.py` has not started. At this read GPUs 2 and 5 showed 0 MiB, so it should start at its next check. It is still needed: it is the only packed-vs-fake test with the same W4 on both sides (kv2p, kv4, B 1, 1,024 tokens, fake W4 + packed KV), and it decides whether the FAIL row above is the weights alone. It does not test packed W4 itself.

### What the hybrid engine still lacks for the E-0091 hybrid arms
1. **Packed KV3.** `PKLayer` asserts for 3 bits (10 codes per int32). The dense engine's 3-bit layout (13 words per 128 codes, steps 9-10 of this report) is not ported to the hybrid kernels (`qk_packed` / `pv_packed`, 32-token groups).
2. **Packed PACE48 state.** The recurrent state stays fp32 with the per-row PACE fake path; E-0080's PaceState is per-batch, not fixed-shape per-row.
3. **W4 = our AWQ.** The packed weights are E-0080's `w4packed` (E-0068 AWQ+GPTQ). E-0095 has the Qwen3.5-4B builds (`/SSD/huggingface/actquant_E-0095/qweights`, `q35_4b-w4-awqonly` and `-awqclipstd`; metas in `experiments/E-0095/results/qweights/`), but no export to codes / scales / zeros exists. Whether the asymmetric-clipping, q / k unclipped build is one of these two is not stated in what I read; the PI must name it. The export (E-0080's `awqgptq80.py` path applied to that build) and bitwise agreement with the fake build still have to be written.
4. **KV16 arms** are not supported by EnginePK (use hyb93b); spec / prog arms are not ported.
5. **kv2p CUDA graph** fails (CPU copy in the PACE position path); the fallback is also wrong (it returns a forward that already mutated state).
6. **Speed.** Packed eager is 0.41 x hybrid90 and 0.57 x engine93h at B 50; the kv4 graph works, but no B 50 graph timing exists. Each step unpacks all W4 linears and reads full Tcap per row.
7. **Packed-vs-fake with equal weights** at full size (s8wf, pending). Without it, no full-size number shows that packed KV matches the fake KV.

### Calls
- 2026-12-10 · exec_p4: read results/s7, results/s8, logs, jobs.jsonl and E-0095 qweights list; wrote this section only. No job launched, no GPU used.

### Cleanup
Nothing created, nothing deleted. s8wf (pid 592748) left running: it is the PI's queued job.

## Step 13 (call exec_11): packed hybrid engine93hq for the E-0091 hybrid arms — status: smoke_pending (lane E-0093-s13lane waits for an empty GPU)
New files only, all in `code/`: `engine93hq.py`, `awqexport93.py`, `unit93hq.py`, `accept93hq.py`, `bench93hq.py`, `lane93hq.sh`.
- `hyb93hp.py` (engine93hp; s8wf uses it), E-0080, E-0095, statequant and search_tf5 are not edited.
- engine93hq imports hyb93hp and subclasses it (`EnginePKQ`, `PKSliceQ`, `PKLayerQ`) rather than copying it. engine93hp's behaviour is unchanged: the subclass only adds to it.
- Outputs go to `results/s13/`. The packed W4 goes to `/SSD/huggingface/actquant_E-0093/w4-awqclipstd-packed.safetensors` (asset folder, about 2.3 GB; written by the lane).
- Code hash at launch: `f275ede584569b3ae1ee976660524b80c2a818f9adf534287391a1fc7101c22c`.

### What was built
1. **W4 = awqclipstd (E-0095 q35_4b).** The saved build holds only the dequantized BF16 `W_eff = bf16(Q(clip(W·diag s)) / s)`, so codes cannot be read back from it.
   - `awqexport93.py` is awqclip95.py verbatim (`--clip std`) with two additions:
     1. It keeps the final quantizer's codes / scale / zero and the AWQ column scale `sv`. The codes are recomputed line for line from `pseudo_quantize_tensor`, and the script asserts that they rebuild `Q` exactly.
     2. It asserts `bf16((Q / sv))` == the build's own W_eff. It also counts, per linear, the values differing from E-0095's `w4.safetensors` (→ `results/s13/w4export.json`).
   - If any linear differs (the rebuild is not deterministic), the lane writes the rebuilt BF16 file and uses it as the fake side. Both sides still carry the same weights.
   - Packed format: int32 words of 8 nibbles along the input dim, fp32 scale, uint8 zero per 128-group, fp32 `sv` (1 where AWQ has no scale).
   - `W4Linear` dequantizes it with a Triton kernel as `bf16(div_rn((c - z) * scale, sv))`, without FMA contraction, then calls `F.linear`. So the GEMM input is the fake matrix bitwise.
   - `W4Swap.check()` counts differing values per linear. CPU tiny model: 0 of 25 linears differ. Qwen3.5-4B: in the lane.
2. **Packed KV3, bit planes (D-061).** Each 32-code group takes 3 int32 words:
   - the 2-bit plane of codes 0-15 (`code & 3` at shift 2i);
   - the 2-bit plane of codes 16-31;
   - the 1-bit plane of all 32 codes (`code >> 2` at shift i).

   Decode is shift / mask only, and no word straddles. K is grouped as 32 tokens per channel, V as 32 channels per token, as for KV2 / KV4, with the Hadamard rotation as in engine93hp. Quantisation uses E-0080's `quant_pack` arithmetic.
   - New Triton kernels `qk3` and `pv3`: fixed shapes; pv3 uses a fixed split count and a fixed in-split order.
   - KV2 / KV4 keep E-0080's CUDA kernels.
   - Word count: 12 per 128 codes (E-0080's 10-per-word layout: 13).
3. **Packed PACE48 state: NOT done; the state stays fp32 with the PACE48 codec applied as fake.** All results are marked `state: fp32 + PACE48 codec applied as fake`. Two things block it:
   - (i) HF's Qwen3.5 GDN layer reads and updates one persistent fp32 `recurrent_states` tensor per layer in place. Keeping only codes needs a cache layer that holds per-row PaceState codes (int4 low heads, int8 Hadamard high heads, plus side data) and a fixed 8-slot per-row buffer (int8 k / v + scales, fp32 g / beta). It also needs a GDN hook that, per layer and step, decodes the codes into a transient fp32 buffer, replays the buffered tokens, runs the step and re-encodes at the boundary.
   - (ii) For fixed shapes (batch invariance, graph), the replay is always 7 masked recurrent steps per GDN layer per decode step.

   Bitwise equality with the fake path looks reachable (same ops at the same shapes; the inverse Hadamard must run on the full-shape tensor, as E-0080's `PaceState.get` does), but it is not built or tested. `bench93hq` reports the codec's byte count as computed (PACE48 bits per value × state size), not measured.
4. **kv2p CUDA graph.** Cause: statequant's decode wrapper keeps a CPU position counter. It branches on it on the host (`bool(hit.any())`) and copies `hit.to(device)` inside the step, and HeadMix moves its CPU head mask to the GPU each call.
   - Fix: inside the packed engine's decode only, the one-token scan path reads a device position buffer (filled before the step, outside the graph). It computes the boundary quantizer every step and keeps it on boundary rows with `torch.where`. This gives the same values as the reference, which computes Sq only when some row hits and then applies the same where / all.
   - The PACE head masks are moved to the GPU once.
   - The capture fallback now returns the warm-up step's output (that step's real result) instead of running the step a second time.
   - Prefill and the fake reference keep statequant's own path.

### Acceptance (lane `code/lane93hq.sh`, log `results/logs/E-0093-s13lane.log`, outputs `results/s13/`; one GPU, cap 6 GPU-h, about 4 h)
Order, with a gate after each of 1-4 (the lane stops on a failure, rc 2):
1. `unit93hq.py cuda`: W4 Triton dequant bitwise; qk3 / pv3 vs unpack3 + fp32 matmul.
2. W4 export, about 10 min.
3. Tiny model on CUDA, kv3 / kv2p, 64 tokens, B 8 / 24, graph B 8 / 1.
4. Qwen3.5-4B smoke: kv2p, 64 tokens, B 8, graph B 8.
5. `accept93hq.py` for kv4, kv3, kv2p.
6. `bench93hq.py` for the 3 arms × eager / graph, plus engine93hp kv2p eager and hyb93b / hybrid90 on the same GPU.

What step 5 covers:
- **Prompts:** 4 single E-0090 items (length quantiles of the first 200) and 4 joined prompts of ≥ 2,300 / 3,500 / 5,000 / 8,000 tokens.
- **Decoding:** greedy, 1,024 tokens.
- (a) Same weights both sides: the fake nn.Linear vs W4Linear (wcheck). Stored rotated K / V, packed vs fq, exact. ref (EngineR, fake) B 1 vs pk (EnginePKQ) B 1, per prompt: step-0 gap (expected 0), max gap before the first argmax divergence, agreement, divergence step, top-2 margins at the divergence. Tokens and margins go to `acc_<arm>_outputs.json`.
- (b) pk B 1 vs eager B 8 / 24 / 50 and graph B 50 / 1, sha of every logits row.
- (c) At B 50, 32K caps: measured peak vs the layout count. The count is W4 packed + the other BF16 tensors + KV (formula, checked equal to the allocated buffers) + state (allocated fp32).
- (d) tok/s.

**Results: none yet.** No GPU was empty at hand-over: at the last check all 8 held 11-53 GB of other users' jobs. GPUs 0 / 5 / 6 were empty when the lane started but were taken before its second check, 300 s later.

CPU smoke, done this call (`results/s13/smoke/smoke.md`; tiny random 4-layer Qwen3.5, 8 prompts of 5-300 tokens):

| arm | W4 packed vs fake | KV storage vs fq | step-0 gap | first divergence / max gap before it | B 1 vs B 8 |
|---|---|---|---|---|---|
| kv3 (16 tok) | 0 values differ, 25 linears | 0 / 0 | 0.0 (8 / 8) | none in 8 / 8; 0.0078-0.0156 | bitwise |
| kv2p (10 tok, PACE via the device path) | 0 | 0 / 0 | 0.0 (8 / 8) | none in 8 / 8; 0.0078-0.0156 | bitwise |

Not covered on CPU: the Triton kernels (qk3, pv3, W4 dequant), graph capture and the real model. The lane covers them.

### Jobs
- E-0093-s13lane: job pid 636946 (lane script 636949), host 163f1ef530de. It waits for an empty GPU and takes the mkdir lock `results/logs/gpu<g>.lock`.
- The `submitted` line in jobs.jsonl holds 636944, the setsid parent that exited at fork; a `pid_correction` line follows it. The lane appends a `gpu` event when it starts and its end line when it exits.

### Next call
- Read `results/s13/{smoke/unit_cuda.json, w4export.json, smoke/tiny_cuda_*.json, smoke/acc_kv2p_n64.json, acc_{kv4,kv3,kv2p}.json, acc_*_outputs.json, bench_*.json, bench_hp_kv2p_eager.json, bench93h_n1024.json}`.
- If a gate failed, the log names the step.

### Calls
- 2026-12-10 · exec_11 (step 13):
  - Wrote `code/{engine93hq.py, awqexport93.py, unit93hq.py, accept93hq.py, bench93hq.py, lane93hq.sh}`, `results/s13/smoke/*` (CPU unit + tiny kv3 / kv2p runs, smoke.md) and this section; appended to jobs.jsonl.
  - Created `/SSD/huggingface/actquant_E-0093/` and `/SSD/actquant_rloop/E-0093/triton13/` (empty; the lane fills them).
  - Launched E-0093-s13lane. Nothing outside E-0093 was edited.

### Cleanup
- Deleted: the tiny W4 export files (`results/s13/smoke/*.tinyw4.safetensors`); accept93hq removes them itself.
- Kept: `results/s13/smoke/*` (cited), the asset folders above (the running lane writes there), and the lane process (it is the hand-over).
- No other process of this call is left running.

## Step 13 fix (call exec_12): KV3 kernel bug fixed, lane relaunched — status: running (lanes E-0093-s13lane6, -s13lane6b)
Code hash at launch (`find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum`): `27a6da1a…` (rev tag `s13fix3 bf7c0244` in jobs.jsonl uses the first 8 hex digits of the same hash computed in the launch shell).

### 1. The unit failure was a real KV3 kernel error, not a tolerance issue
`code/tol93hq.py` (run E-0093-s13tol, GPU 5, 3 s; `results/s13/fix/tol_kv234.json`) uses unit93hq's shapes, data and reference (BHkv 8, R 4, D 256, T 2048, G 32) for b = 2 / 3 / 4. KV2 / KV4 = E-0080's CUDA `qk_packed` / `pv_packed`, KV3 = engine93hq `qk3` / `pv3`. It also adds an fp64 reference. TF32 is off.

| b | qk: kernel − fp32 ref | qk: fp32 ref − fp64 | pv: kernel − fp32 ref | ref scale qk / pv |
|---|---|---|---|---|
| 2 (seed 0 / 1) | 6.7e-6 / 7.6e-6 | 2.0e-6 / 2.2e-6 | 3.6e-7 / 3.6e-7 | 10.5 / 0.81 |
| 4 | 5.7e-6 / 5.2e-6 | 1.9e-6 / 1.9e-6 | 4.2e-7 / 2.2e-7 | 9.1 / 0.90 |
| **3 before the fix** | **6.0e-3 / 5.4e-3** | 2.0e-6 / 2.1e-6 | **8.8e-4 / 2.3e-4** | 9.2 / 0.86 |
| 3 after the fix | 2.4e-6 / 2.4e-6 | 2.0e-6 / 2.1e-6 | 4.8e-7 / 2.2e-7 | 9.2 / 0.86 |

So KV3 was about 1,000× worse than KV2 / KV4 against the same reference. The reference is exact to about 2e-6, so the gap came from the kernel.

**Cause.**
- `dbg93hq.py` (`results/s13/fix/decode_probe.json`) decodes K / V through the kernels using one-hot q / P. On D 256, T 256, 23 K and 14 V values differ from `unpack3`, all of them code-4 values near zero (kernel 0.0, torch 4.8e-7).
- `dbg93hq2.py` (`results/s13/fix/localize.json`) shows the large errors appear only at bigger shapes. Every worst column has exactly 1 decoded element off by one BF16 ulp (e.g. 38.272 vs 38.375).
- The PTX has no FMA (`--fmad=false` is honoured). The cause is the step size:
  - the kernel used IEEE `div_rn(mx − mn, 7)`;
  - PyTorch on CUDA divides by a Python scalar as a multiply by the fp32 reciprocal. Checked on GPU 5 over 4M values: `x / 7 == x * fl32(1/7)` is bitwise True, and it is not equal to the true division.
  - So `quant_pack3` / `unpack3` and the fake path (e61 `fq_asym` / `fq_masked`) all use `(mx − mn) * fl32(1/7)`. The kernel's `s` differed in the last bit, which sometimes flipped the BF16 rounding of `c·s + mn`.
- **Fix** (`code/engine93hq.py`, kernels `_qk3` / `_pv3`): `s = max((mx − mn) * INV7, 1e-10)`, where `INV7 = float(torch.tensor(1.0) / 7)` is passed as an fp32 argument.
- After the fix:
  - decode is bitwise equal to `unpack3` (0 / 0 differing; `decode_probe_fixed.json`);
  - the error is 1.0e-5 – 1.5e-5 at every shape (`localize_fixed.json`);
  - the unit check passes (`results/s13/smoke/unit_cuda.json`: qk3 2.1e-6 on scale 8.86, pv3 3.6e-7, pv3 repeat bitwise, 0.088 ms).
- The unit tolerance stays as written (qk ≤ 1e-3 × scale, pv ≤ 1e-4). KV2 / KV4 sit about 100× under it, and it caught this bug.
- Not affected: the CPU path (`unpack3` on CPU, used by the CPU tiny smoke) does a true division on both sides, so the CPU smoke results of exec_11 stand.

### 2. Two more lane bugs found and fixed on the way (both blocked the acceptance)
- **W4 export** (lane s13lane4 failed, rc 2): inside the export subshell, `source E-0095/code/env.sh` resets `$QW` to E-0068's path, so `--ref` pointed to a file that does not exist. Fix in `lane93hq.sh`: `REF=$QW/w4.safetensors` is set before the subshell.
  - Result (lane s13lane5): `results/s13/w4export.json`: **0 of 200 linears and 0 values differ** from E-0095's awqclipstd `w4.safetensors`. Packed W4 is at `/SSD/huggingface/actquant_E-0093/w4-awqclipstd-packed.safetensors`.
- **Acceptance prompts** (lane s13lane5 failed at the 4B smoke, rc 2, `IndexError` in accept93hq.py:58): E-0090's `items.json` holds 200 items, but the joined long prompts read `its[200:]`.
  - Fix: the joined prompts cycle through the 196 items not used as single prompts, continuing across prompts. The 8,033-token prompt reuses 13 items from the first joined prompt.
  - Prompt lengths (checked on CPU with the tokenizer, then in the lane): 36 / 65 / 89 / 1,414 / 2,333 / 3,657 / 5,010 / 8,033. That is 4 prompts longer than 2K, as the brief requires.

### 3. Lane split (GPU 5 + GPU 6), `code/lane93hq.sh`
New env knobs, with defaults equal to the old behaviour:
- `GPUS`: candidate GPUs.
- `ARMS`: arms for steps 5-6.
- `HPB`: run the engine93hp / hybrid90 bench.
- `ROLE`:
  - `main` runs steps 1-6 and writes `results/s13/smoke/lane_gate.{passed,failed}`;
  - `arms` waits for a gate marker newer than its own start before it takes a GPU, then runs only steps 5-6.

The lanes:
- **E-0093-s13lane6** (GPU 5, job pid 650159): ROLE main, ARMS "kv3 kv2p", HPB 1.
  - Took GPU 5 at 17:13 UTC. Unit, tiny kv3 / kv2p (CUDA, graph) and the 4B smoke all passed; smoke passed at 17:16.
  - Now running `accept93hq --arm kv3 --n 1024`. First output: stored K / V at layers 3 and 7 over 8,032 tokens, 0 / 0 differ, 3 words per 32 codes.
- **E-0093-s13lane6b** (GPU 6, job pid 650177): ROLE arms, ARMS kv4, HPB 0. Gate seen at 17:16:35; running kv4 acceptance, then the kv4 bench.
- Speed caveat: tokens/s from the two lanes run at the same time on separate GPUs, sharing the host CPU.
- Expected GPU time: about 2-4 h on GPU 5 and 1.5-2.5 h on GPU 6. The sum of the per-step timeouts is larger (GPU 5: 2 × 1.5 h + 4 × 0.67 h + 2 × 0.67 h). If every step ran to its timeout, the lanes would exceed the 5 GPU-h cap. Stop them by pid if that happens.
- Used so far: about 0.5 GPU-h (diagnostics plus the failed lanes s13lane4 / s13lane5 on GPU 5).

### 4. 4B smoke readings (kv2p, 64 tokens, B 8; `results/s13/smoke/acc_kv2p_n64.json`), facts only
- W4 wcheck: 0 of 200 linears differ. Storage: 0 / 0. B 1 = B 8 bitwise, graph B 8 bitwise. Step-0 gap 0.0 on 8 / 8.
- Packed vs fake (same weights, PACE48 state codec applied as fake on both sides):
  - logit gaps are 0.3-0.9 from step 1 on every prompt;
  - first divergence on 4 / 8 prompts, at steps 2 / 31 / 41 / 30, with margins at the divergence of ref 0.25 / 0.375 / 0.125 / 0.0 and pk 0.0 / 0.25 / 0.0 / 0.125;
  - prompt 3 (1,414 tokens) has a max gap of **11.44** before its divergence at step 31, and argmax agreement 0.52.

  The tiny CUDA runs gave gaps of 0.008-0.016. The full acceptance (1,024 tokens) will show whether this is a near-tie chain or a real packed/fake difference in the kv2p (PACE) path. It is not examined in this call.

### Hand-over
- Read `results/s13/{acc_kv3,acc_kv2p,acc_kv4}.json` (+ `_outputs.json`), `bench_{kv3,kv2p,kv4}_{eager,graph}.json`, `bench_hp_kv2p_eager.json` and `bench93h_n1024.json`.
- Logs: `results/logs/E-0093-s13lane6{,b}.log`. Each lane appends its end line to jobs.jsonl.

### Calls
- 2026-12-10 · exec_12 (step 13 fix):
  - New: `code/tol93hq.py`, `code/dbg93hq.py`, `code/dbg93hq2.py`, and `results/s13/fix/*` (tol_kv234{,_fixed}.json, decode_probe{,_fixed}.json, localize{,_fixed}.json).
  - Edited: `code/engine93hq.py` (INV7 in `_qk3` / `_pv3`), `code/lane93hq.sh` (export `--ref`, GPUS / ARMS / HPB / ROLE split) and `code/accept93hq.py` (joined prompts).
  - `results/s13/smoke/unit_cuda.json` was overwritten by the passing run; the lanes rewrote the other smoke files.
  - Appended to jobs.jsonl.
  - Runs: s13tol, s13fixchk (foreground, GPU 5), and s13lane4, s13lane4b, s13lane5, s13lane5b (each failed or stopped at a gate, rc 2).
  - Running: s13lane6 and s13lane6b.
  - Nothing outside experiments/E-0093 was edited. Lane s12lane3 (GPU 4) was not touched.
  - The rule text of the brief names E-0086; I followed "This call" (E-0093).

### Cleanup
- Deleted:
  - a pre-edit backup copy of engine93hq.py in the session scratchpad (17 KB);
  - the empty folder `/SSD/huggingface/actquant_E-0093/w4-awqclipstd-rebuild`, made by the export's `--outdir`. Nothing was written to it because the rebuild equals E-0095's file.
- The packed W4 file is 1.8 GB.
- Kept:
  - `results/s13/fix/*` and `code/{tol,dbg,dbg2}93hq.py`: cited above.
  - Logs of the failed lanes: they record the two lane bugs.
  - `/SSD/huggingface/actquant_E-0093/w4-awqclipstd-packed.safetensors` and the Triton cache `/SSD/actquant_rloop/E-0093/triton13`: the running lanes use them.
  - `results/s13/smoke/lane_gate.passed`: the lanes' marker.
- Still running: only the two lanes. No other process of this call is left.

## Step 14 (call exec_13): batch-invariant packed W GEMM for the dense engine (engine93sw) — status: done
New files only, all in `code/`: `k93w4.py` (kernel, packing, AWQ code capture), `engine93sw.py` (subclass of engine93sp3.Engine), `unit93w4.py`, `accept93sw.py`, `bench93sw.py`, `lane93sw.sh`. No existing engine file and nothing outside E-0093 was edited. Outputs are in `results/s14/`. GPU 4 only, under the mkdir lock `results/logs/gpu4.lock`, released by the lane. GPU-h ≈ 0.6 (cap 5).
Code hash (code/ without `__pycache__`): `aed3deb8694c4dc3c06a77f97731553c3c8aff8b623e88804fa02fe8a3260f4d`.

### Why a new kernel
- No Marlin, AWQ (autoawq), GemLite, vLLM, ExLlama or BitBLAS kernel is installed in the container (`pip list`: only hqq 0.2.8, whose W4 path is dequantize + torch matmul).
- E-0080's and engine93hq's W4 path dequantizes and then calls F.linear. That still reads bf16 weights once per 32-row slice, so it is not a W4 GEMM.
- So `k93w4._wmm` is new.

### Weights: exactly the dense engine's AWQ
- The dense engine's W are search_tf5's `awq_table` (`Qwen3-8B_w234_g128_pileval128x512_asym_bf16`, asymmetric clip). That AWQ folds its scales into the previous op and then runs `pseudo_quantize_tensor` in bf16 (g128, asymmetric).
- `k93w4.capture()` wraps that call during `ev.sample(arch)` and keeps the codes c, the bf16 scale s and the zero z for each linear.
- `attach()` asserts that bf16((c − z)·s) equals each module's weight bitwise. Result: **0 differing values in 252 / 252 linears, for both cfgs**. The packed round trip is also asserted.
- **Mixed bits.** knap7's W is mostly 2 / 3 bit (35 × W2, 122 × W3, 95 × W4), so the kernel takes b ∈ {2, 3, 4}:
  - b = 4: 8 codes per int32.
  - b = 2: 16 codes per int32.
  - b = 3: bit planes, 3 words per 32 codes (two 2-bit planes and one 1-bit plane, no straddling, as D-061).
  - Words are laid out [K-words, N] with N fastest. Scale is bf16 and zero is uint8, both [K/128, N].
- **This is a deviation from the brief's "W4 g128" scope**, which knap7 would otherwise barely use: the same kernel serves all three widths.

### Kernel (`k93w4._wmm` + `_red`)
- **Shape.** Decode always has M = MF = 32 rows. The grid is (N/BN, S).
- **Each program.** Program (n, s) owns BN output columns and the K range s·K/S … (s+1)·K/S. It loops over that range in 128-wide steps, one scale / zero row per step.
- **Dequantization.** The [128, BN] tile is dequantized in registers as bf16((float(c) − float(z))·float(s)). This is bitwise the fake weight; the unit test checks it against the torch dequant.
- **Accumulation.** The product uses `tl.dot` with bf16 inputs and fp32 accumulate. The S fp32 partials are summed by `_red` in the fixed order s = 0 … S−1, with no atomics, and then cast to bf16.
- **Pinned tiles.** BN / S / warps / stages are pinned per (N, K) in `k93w4.CFG` and never autotuned at run time:
  - (4096, 4096): BN 64, S 8
  - (1024, 4096): BN 64, S 16
  - (12288, 4096): BN 64, S 4
  - (4096, 12288): BN 64, S 16
  - all with 4 warps and 3 stages.

  So a row's reduction order depends only on (N, K).
- **Partial sweep.** A tile sweep ran and stopped at its timeout after 2 of 12 cells. For 4096², b 4 / 3, the pinned tile was within 1 % of the best.
- **Where the kernel is used.** Only inside engine93sw's captured decode body (`k93w4.ON['decode']`). Prefill and the deferred-mask re-run use dequant + F.linear, i.e. the same fake weight through cuBLAS as engine93sp3. So the step-0 logits are identical to sp3's.
- **Not covered.** lm_head, the embedding and the norms stay bf16.

### Acceptance (lane E-0093-s14lane, `code/lane93sw.sh`, log `results/logs/E-0093-s14lane.log`, rc 0, 21 min)
**Unit (random codes, `results/s14/unit_gpu.json`), 4 shapes × b 2 / 3 / 4:**
- Pack / unpack round trip: exact.
- Triton dequant vs torch: bitwise.
- Row 5 alone vs random other rows vs permuted rows: **bitwise in 12 / 12**.
- 3 repeats: bitwise.
- GPU time per call, timed inside a CUDA graph:
  - kernel 0.011 / 0.008 / 0.027-0.032 / 0.026-0.031 ms;
  - cuBLAS bf16 on the dequantized weight 0.021 / 0.007 / 0.047-0.051 / 0.043-0.044 ms;
  - shapes in the order (4096², 1024×4096, 12288×4096, 4096×12288).
  - The kernel reaches 420-910 GB/s, about 1.5-2× faster than cuBLAS bf16 except at N 1024, where it is about equal and launch-bound.

**(a) Per linear on real inputs.** Inputs are hooked from a 348-token prefill: two 32-row windows per linear, 504 calls per cfg. The table compares wmm with F.linear(x, fake weight). "max rel" is max |diff| divided by max |ref|.
| layer type | bits | knap: n / max abs / max rel / min frac bitwise | w4kv2: n / max abs / max rel / min frac bitwise |
|---|---|---|---|
| q_proj | 3 | 46 / 0.5 / 0.0043 / 0.998 | - |
| q_proj | 4 | 26 / 0.25 / 0.0037 / 0.998 | 72 / 0.25 / 0.0060 / 0.998 |
| k_proj | 3 | 8 / 0.5 / 0.0062 / 0.623 | - |
| k_proj | 4 | 64 / 0.5 / 0.0074 / 0.594 | 72 / 0.25 / 0.0068 / 0.592 |
| v_proj | 3 | 4 / 0.125 / 0.0055 / 0.570 | - |
| v_proj | 4 | 68 / 0.25 / 0.0070 / 0.566 | 72 / 0.25 / 0.0072 / 0.564 |
| o_proj | 3 | 42 / 0.0625 / 0.0028 / 0.998 | - |
| o_proj | 4 | 30 / 0.015625 / 0.0019 / 0.998 | 72 / 0.125 / 0.0041 / 0.998 |
| gate_proj | 2 | 34 / 0.25 / 0.0049 / 0.999 | - |
| gate_proj | 3 | 36 / 0.0625 / 0.0051 / 0.999 | - |
| gate_proj | 4 | 2 / 0.0625 / 0.0016 / 0.999 | 72 / 0.5 / 0.0051 / 0.999 |
| up_proj | 2 | 18 / 0.25 / 0.0040 / 0.999 | - |
| up_proj | 3 | 54 / 0.125 / 0.0053 / 0.999 | - |
| up_proj | 4 | - | 72 / 2 / 0.0043 / 0.997 |
| down_proj | 2 | 18 / 2 / 0.0074 / 0.626 | - |
| down_proj | 3 | 54 / 64 / 0.0071 / 0.625 | - |
| down_proj | 4 | - | 72 / 16 / 0.0076 / 0.625 |
- The bitwise fraction is 0.998-0.999 where S ≤ 8, and 0.56-0.63 where S = 16 (k / v / down). Every gap is ≤ 2 bf16 ulp of the output's largest value (max rel ≤ 0.0076).
- The 64.0 on knap's down_proj W3 is a large absolute value only because that output's values are large: max rel for that type is 0.0071.

**(b) Batch invariance.** engine93sw B 1 vs B 8 / 24 / 128 (fillers, refills, row moves), checksum of every logits row, 8 prompts × 1,024 steps: **bitwise in all 3 comparisons, for both knap5.155 (knap7) and w4kv2**.

**(c) engine93sw vs engine93sp3, forced to sp3's greedy tokens, 1,024 steps per prompt:**
| cfg | prompt len | step-0 gap | max gap | median | p99 | argmax agree | n disagree | max ref margin at disagree | NaN |
|---|---|---|---|---|---|---|---|---|---|
| knap5.155 | 70 | 0 | 20.16 | 0.94 | 4.65 | 0.9805 | 20 | 0.5 | 0 |
| knap5.155 | 86 | 0 | 6.95 | 0.78 | 2.11 | 0.9941 | 6 | 0.5 | 0 |
| knap5.155 | 118 | 0 | 15.89 | 0.72 | 6.67 | 0.9824 | 18 | 0.5 | 0 |
| knap5.155 | 348 | 0 | 8.59 | 0.75 | 3.26 | 0.9863 | 14 | 0.5 | 0 |
| knap5.155 | 929 | 0 | 13.59 | 0.87 | 3.05 | 0.9844 | 16 | 0.5 | 0 |
| knap5.155 | 1350 | 0 | 3.63 | 0.62 | 1.92 | 0.9824 | 18 | 0.5 | 0 |
| knap5.155 | 2287 | 0 | 16.48 | 1.00 | 6.08 | 0.9854 | 15 | 0.75 | 0 |
| knap5.155 | 3070 | 0 | 6.88 | 0.83 | 2.37 | 0.9775 | 23 | 0.5 | 0 |
| w4kv2 | 70 | 0 | 17.05 | 0.90 | 7.11 | 0.9814 | 19 | 0.5 | 0 |
| w4kv2 | 86 | 0 | 11.75 | 1.00 | 5.06 | 0.9863 | 14 | 1 | 0 |
| w4kv2 | 118 | 0 | 13.81 | 0.97 | 8.89 | 0.9785 | 22 | 0.5 | 0 |
| w4kv2 | 348 | 0 | 17.44 | 1.38 | 10.67 | 0.9668 | 34 | 1.25 | 0 |
| w4kv2 | 929 | 0 | 17.56 | 1.38 | 10.14 | 0.9707 | 30 | 1 | 0 |
| w4kv2 | 1350 | 0 | 10.75 | 1.08 | 4.57 | 0.9746 | 26 | 0.75 | 0 |
| w4kv2 | 2287 | 0 | 21.25 | 1.08 | 10.14 | 0.9824 | 18 | 0.5 | 0 |
| w4kv2 | 3070 | 0 | 11.97 | 1.00 | 4.33 | 0.9766 | 24 | 0.5 | 0 |
- **Step 0 is bitwise equal in 16 / 16**, because prefill uses the same weights and the same path.
- **Disagreement margins.** Argmax agreement is 0.967-0.994. The first ≤ 20 disagreements per prompt sit at sp3 top-1 margins of:
  - knap: 0.0 in 80 cases, 0.125 in 10, 0.25 in 28, 0.5 in 8, 0.75 in 1.
  - w4kv2: 0.0 in 69 cases, 0.125-0.5 in 73, 0.625-1.25 in 9.
- **Same range as the attention-kernel swap.** Step 10 / 12 measured packed vs fake at 1,024 tokens with max 5.2-18.3 and median 0.69-1.48. The gap here is the GEMM accumulation order (≈ 1 bf16 ulp per linear), amplified through 36 layers over 1,024 steps.
- **No NaN.**
- **Examples (the token sp3 picked vs the one sw picked, with both margins):**
  - knap, prompt 70, step 69: ref ',' vs sw ' like', both margins 0.0, after "…if we have a quadratic equation".
  - knap, prompt 86, step 487: '.' vs ' or', ref margin 0.25, sw margin 0.0, after "…maybe I need to approximate it".
  - w4kv2, prompt 70, step 300: '(a' vs 'Multip', ref margin 0.0, sw margin 0.25, after "Wait, let me check that again.\n\n".
  - In every case listed, the two candidates are near-ties in both engines.

**(d) + (e) Speed and peak memory at 16K.** Bench on GPU 4, 32 timed steps after 8 warm-up, profiled. "gemm" includes the k93w4 kernels and the bf16 lm_head.

| cfg | B | engine | tok/s | ms/step | GPU attn | GPU gemm | GPU other | peak GiB | weights GB on GPU |
|---|---|---|---|---|---|---|---|---|---|
| knap5.155 | 24 | sp3 | 397.0 | 60.5 | 37.63 | 13.97 | 6.90 | 39.52 | 16.38 |
| knap5.155 | 24 | **sw** | **450.6** | 53.3 | 37.42 | **6.77** | 6.84 | **29.05** | **5.14** |
| knap5.155 | 64 | sp3 | 445.0 | 143.8 | 97.43 | 28.04 | 15.16 | 63.85 | 16.38 |
| knap5.155 | 64 | **sw** | **491.9** | 130.1 | 97.76 | **13.71** | 15.11 | **53.37** | 5.14 |
| w4kv2 | 24 | sp3 | 513.4 | 46.7 | 24.49 | 13.69 | 6.91 | 37.34 | 16.38 |
| w4kv2 | 24 | **sw** | **601.8** | 39.9 | 24.60 | **6.59** | 6.84 | **27.79** | **6.13** |
| w4kv2 | 64 | sp3 | 589.3 | 108.6 | 62.09 | 27.35 | 14.75 | 59.49 | 16.38 |
| w4kv2 | 64 | **sw** | **670.6** | 95.4 | 62.45 | **13.21** | 14.80 | **49.93** | 6.13 |
| both | 128 | sp3 and sw | OOM | | | | | | |

- **GEMM time.** GPU GEMM per step falls 2.06-2.07×: 13.7-14.0 → 6.6-6.8 ms at B 24, and 27.4-28.0 → 13.2-13.7 ms at B 64.
  - It is nearly the same for knap (≈ 2.9 bits average) and W4. The kernel does not reach the bandwidth limit, and the bf16 lm_head (1.24 GB per 32-row slice) is inside this number.
- **Throughput.** tok/s rises by 10.5-17.2 %. Attention (37 / 98 ms for knap; 25 / 62 ms for w4kv2) is now 64-75 % of the step.
- **Weight memory.** Packed linears take 2.65 GB for knap (W2 / W3 / W4 mix) and 3.64 GB for W4, against 13.89 GB of bf16. Weights in total (with the bf16 embed / lm_head / norms, 2.49 GB): 5.14 / 6.13 GB vs 16.38 GB. Peak drops by 9.5-10.5 GiB.
- **B 128 at 16K OOMs on 96 GB for both engines.**
  - At B 64 the peak is 53-64 GiB, and buffers add about 0.6 GB per row.
  - The step-9 numbers "27-55 ms at B 64 / 128" therefore cannot be repeated at 16K. B 128 would need a smaller Tmax or a second GPU.
  - Not run with another setting: the brief fixed 16K.

### Breakdown and outputs (step 14)
- **Per cfg × prompt:** table (c).
- **Per layer type × bits:** table (a).
- **Per B:** (b) bitwise everywhere.
- **Failure types counted:** 0 NaN, 0 batch-dependence. The argmax flips are all at near-ties: ref margin ≤ 0.5 in 268 / 278 listed flips (the first ≤ 20 per prompt), max 1.25.
- **Raw outputs:**
  - per step, the logits checksums, argmax and top-2 of every B, plus the per-step gaps and margins at B 1: `results/s14/<cfg>_sw_steps.json`;
  - the decoded examples: `<cfg>_sw_summary.json` → `disagree_examples`.

### Smoke
`results/s14/smoke/smoke.md` (job E-0093-s14smoke): w4kv2, 64 tokens, B 1 / 8.
- Codes rebuild every weight; step 0 is bitwise; B1 = B8 bitwise.
- Known-answer weight bytes: predicted 3,635,675,136 B = measured.
- Not run: `scripts/score.py`. This step has no registered win / kill rows; it is an engine build, as steps 5-13 were.

### Jobs
- E-0093-s14smoke (pid 654904, rc 0).
- E-0093-s14lane (job pid 655424; the `submitted` line holds the setsid parent, and a `pid_correction` line follows it; rc 0). Its end lines are in jobs.jsonl.

### How to use
```python
import engine93sw as SW
ev, cfg, model, info = SW.build('knap5.155', keep_fake=False)   # any E85 cfg name / arch
eng = SW.Engine(model)                                            # same API as engine93sp3.Engine
```

### Calls
- 2026-12-10 · exec_13 (step 14):
  - Wrote `code/{k93w4.py, engine93sw.py, unit93w4.py, accept93sw.py, bench93sw.py, lane93sw.sh}`, `results/s14/*` and this section; appended to jobs.jsonl.
  - Nothing outside E-0093 was edited.
  - The rule text of the brief names E-0086; I followed "This call" (E-0093 step 14).

### Cleanup
- **Deleted:**
  - the Triton cache `/SSD/actquant_rloop/E-0093/triton14` (420 MB; only this call used it);
  - a scratch table and an empty scratch file in the session scratchpad.
- **Kept:**
  - `results/s14/*`, including the steps JSONs (cited);
  - `results/s14/smoke/unit_sweep.log`: the first unit run and the partial sweep, cited.
- **Processes and locks:** no process of this call is running; the GPU 4 lock is released.

## Step 13 verdict (call exec_14) — status: running (kv3 / kv2p judged; kv4 arm running as E-0093-s13lane5c on GPU 5)
Table with every number: `results/s13/verdict_table.md` (built by `code/verdict93hq.py`; rerun it after the kv4 lane ends and it fills the kv4 rows).

### Lane change
- s13lane6b (kv4, waiting for GPU 6, never held a GPU) stopped by pid 650177 / 650180 (both now zombies of PID 1).
- Relaunched the kv4 arm as **E-0093-s13lane5c**: `SKIPGATE=1 ROLE=arms ARMS=kv4 HPB=0 GPUS=5 code/lane93hq.sh`, same script and settings. The only code change is the `SKIPGATE=1` switch in `lane93hq.sh` (skip the wait for a fresh gate marker: the main lane's gate passed at 17:16, `smoke/lane_gate.passed`).
- Steps run: `accept93hq --arm kv4 --n 1024 --bs 8,24,50 --graph_bs 50,1` (about 50 min from the kv2p / kv3 times), then `bench93hq` kv4 eager and graph (about 4 min each). Expected end about 1.2 h after it takes GPU 5. At this write-up it was still in its 2 x 300 s free-GPU check.

### Acceptance table (exec_11 item 5; kv3 and kv2p measured, kv4 pending)
| item | required | kv4 | kv3 | kv2p | verdict kv3 / kv2p |
|---|---|---|---|---|---|
| 1 W4 weights | packed dequant = fake awqclipstd bitwise | pending | 0 / 200 linears, 0 values differ | same | PASS / PASS |
| 5a stored values | packed K / V = fake, layers 3 and 7, 8,032 tokens | pending | 0 / 0 differ, 3 words per 32 codes | 0 / 0, 2 words per 32 | PASS / PASS |
| 5a step-0 logits | gap 0 | pending | 0.0 on 8 / 8 | 0.0 on 8 / 8 | PASS / PASS |
| 5a decode logit gap, argmax before first divergence | reported (no threshold in the brief) | pending | step-1 gap median 0.31 (0.22-0.50); max gap before divergence 0.375-25.4; first divergence at step 26-396; argmax agreement 0.10-0.89 | step-1 gap median 0.39 (0.33-0.55); max before divergence 0.54-22.8; first divergence at step 2-100; argmax agreement 0.04-0.20 | reported, **not equal** |
| 5b bitwise B 1 = 8 = 24 = 50 | bitwise | pending | True / True / True | True / True / True | PASS / PASS |
| 5b graph = eager, B 50 and B 1 | bitwise | pending | True / True (2 captured, 2,275 and 8,183 replays) | True / True (same counts) | PASS / PASS |
| 5c peak vs layout bytes, B 50, 32K cap | within ~1 GiB, KV formula = allocation | pending | eager 22.96 vs 22.70 GiB (+0.26); graph +0.44 | eager 19.02 vs 18.58 (+0.44); graph +0.63 | PASS / PASS |
| 5d tokens/s B 50, n 1024 | vs engine93hp and hybrid90 | pending | eager 250.6, graph 264.7 | eager 236.9, graph 251.2 | see below |
| NaN steps | 0 | pending | 0 | 0 | PASS / PASS |

("within ~1 GiB" is my reading, the brief gives no number for 5c; the kv4 rows fill in when the lane ends.)

### 5a: the 4B kv2p gap of 0.3-0.9 persists, and it is not from PACE
- The kv2p gap from step 1 on persists in the full run: step-1 gap 0.33-0.55 on all 8 prompts, and 0.14-0.84 over steps 2-8. The first divergence is early (step 2-100) on 8 / 8 prompts, and argmax agreement over the 1,024 tokens is 0.04-0.20.
- **kv3 has the same gap with no PACE in it** (state fp32 on both sides, no state codec): step-1 gap 0.22-0.50 on 8 / 8 prompts, 0.12-0.5 over steps 2-8. So the PACE fake state path is not the source. The kv3 gap is slightly smaller (median 0.31 vs 0.39), and first divergence is later (step 26-396 vs 2-100) and argmax agreement higher on 3 prompts.
- Where it does not come from: the stored values (K / V codes and scales: 0 differing in 8,032 tokens at two layers), the weights (0 of 200 linears differ) and the prefill (step-0 gap exactly 0.0 on 8 / 8). B 1 = B 8 = B 24 = B 50 and graph = eager bitwise, so it is not batch or graph noise either.
- What remains (not isolated, no run in this call tests it): the decode-step arithmetic of the two engines, i.e. the packed W4 dequant GEMM and the packed-KV attention kernel (engine93hq) against fake-weight cuBLAS and sdpa on fake KV (EngineR). The gap is 2-4 BF16 units at the logit scale (a BF16 ulp is 0.125 at |x| 16-32), it appears at step 1 and stays about 0.1-0.5 per step, which looks like accumulated BF16 reordering. Large gaps (up to 25) appear only in the steps just before a divergence, where the margin is large (ref margin at divergence up to 13.4 for kv2p prompt 4, 11.6 for kv3 prompt 6), so on those prompts the divergence is not a near tie. A near tie (margin 0 / 0.125) explains the first divergence on kv2p prompts 0, 2, 3, 5, 6, 7 and kv3 prompts 0, 1, 4, 5.
- Tiny CUDA model (unit smoke) gives 0.008-0.016, so the 4B gap is a size effect of the real model, not a layout error.
- What would isolate it (smallest change): one 4B run of `accept93hq` with fake weights on both sides (the packed engine reading the fake W as BF16) and one with packed W4 and fake KV; I did not run it: the one GPU assigned is held by the kv4 lane.

### 5d speed (B 50, 32K cap, n 1024, prefill included)
| run | tok/s | peak GiB |
|---|---|---|
| engine93hq kv3 eager / graph | 250.6 / 264.7 | 22.96 / 23.14 |
| engine93hq kv2p eager / graph | 236.9 / 251.2 | 19.02 / 19.21 |
| engine93hp kv2p eager | 126.2 | 19.02 |
| hybrid90 HF path, kv2 + PACE48 (fake KV and state) | 306.4 | 12.79 |
| hyb93b engine kv2 + PACE48 | 230.2 | 76.37 |
- engine93hq kv2p is 1.88× engine93hp eager (graph 1.99×) at the same peak (19.02 GiB), and 1.03× hyb93b with 0.25× its peak memory.
- It is **0.77× (eager) / 0.82× (graph) the speed of the hybrid90 HF path**. The HF path's 12.79 GiB peak is not comparable: that path stores no packed KV, B 50 is one batch there, and `peak_gib` there is for a run whose cache cap only bounds generate (bench93h.py docstring), so it does not hold 32K per slot. I did not measure why hq is slower than the HF path.
- Lanes ran one at a time on GPU 5 for these runs (lane s13lane6); the host CPU was shared with other lanes.

### State of the layout (what is fake)
- **PACE48 state is fake**: stored as fp32 with the codec applied (`state: "fp32 + PACE48 codec applied as fake (not packed)"`). Measured kv2p peak 19.02 GiB includes 3.22 GiB of fp32 recurrent state; packed it would be 0.53 GiB (`recurrent_bytes_if_packed` 569,376,768 B at 5.656 bits per value), so the real PACE48 memory saving is not in the measured peak.
- KV2 / KV3 / KV4 (kv4 pending) KV is really packed (kv_formula = kv_alloc, bytes equal); W4 is really packed (1.92 GiB).
- kv3 arm has fp32 state, no codec.

### Ready for the E-0091 hybrid W4 arms? (kv4 not yet measured)
- **W4 + KV3: ready by the brief's criteria** (all items pass; the packed-vs-fake logit gap is reported, it is not zero).
- **W4 + KV2 + PACE48: ready for accuracy and speed runs with the same caveats**: all bitwise and storage items pass; state memory is fake; the packed-vs-fake gap is the same as kv3's (and not PACE-caused).
- **W4 + KV4: not judged**, waiting for E-0093-s13lane5c. Rerun `python code/verdict93hq.py` and read the kv4 rows.
- A decision for the PI: whether the 0.2-0.5 per-step packed-vs-fake logit gap (greedy outputs diverge on 8 / 8 prompts within 1,024 tokens) is acceptable when the E-0091 arms are scored against fake-quant numbers. The packed engine is bitwise stable against itself (B and graph), so its scores are reproducible; they are not bitwise equal to the fake path's.

### Breakdown and outputs
Per-prompt tables above and in `results/s13/verdict_table.md`; generated tokens and margins are in `results/s13/acc_{kv3,kv2p}_outputs.json` (ref / pk tokens and margins per step). Breakdown by prompt length shows no length trend in the step-1 gap (kv3: 0.22 at 1,414 tokens, 0.50 at 8,033; kv2p: 0.33-0.55 at all lengths).

### Hand-over
- Wait for `E-0093-s13lane5c` (log `results/logs/E-0093-s13lane5c.log`; it appends its end line to jobs.jsonl). Then `python code/verdict93hq.py` and fill the kv4 column.
- GPU use of this call: about 0 GPU-h so far; the kv4 lane about 1.2 GPU-h (cap 2).

### Calls
- 2026-12-10 · exec_14 (step 13 verdict): stopped s13lane6b by pid; launched E-0093-s13lane5c (kv4, GPU 5); judged kv3 / kv2p. Changed: `code/lane93hq.sh` (SKIPGATE switch), new `code/verdict93hq.py`, `results/s13/verdict_table.md`, `jobs.jsonl` (appended), this report.
- Nothing outside experiments/E-0093 changed. The brief's rule text names E-0086; I followed "This call" (E-0093).

### Cleanup
- Deleted: nothing (the lock folder I made, `/tmp/gpu5lock`, was removed below).
- Left on purpose: s13lane5c running (it holds GPU 5, writes the kv4 results). Zombie entries of pids 650177 / 650180 belong to PID 1, which never reaps; they hold nothing.

## Step 13 verdict, kv4 (PI, 2026-12-10 19:55 UTC, after lane s13lane5c ended rc 0; `python code/verdict93hq.py` rerun)
- W4 + KV4: PASS. Flags wcheck / storage (4 words per 32) / bitwise / graph / step-0 gap zero all True; step-1 logit gap median 0.392 (same kind as kv3 / kv2p, Q-037); B 50 32K: 432 tok/s eager, 476 graph; peak 27.1-27.3 GiB vs layout 26.8 GiB.
