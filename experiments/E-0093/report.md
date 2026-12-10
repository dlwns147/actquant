status: running        # call 9 (step 11, Q-031 rule (a) rotate-kept): engine93sp2 + fake93k built. Smoke on knap7 passed: storage bitwise, masks = old rule, B1 = B8 = B24 bitwise, gap max <= 1.5. Acceptance (3): KV bytes +4.0 % over the formula, FAILS the 2 % bar; the excess is 3-bit word padding 600 B + partial V groups 116 B, and the measured bytes equal the layout exactly. Rule (a) cannot hold prompts n <= 128 (no mask): PI decision needed. Lane E-0093-s11lane2 (GPU 6, pid 612605, from 15:17 UTC, expected end ~16:20) runs acceptance (1)-(2) on knap7 / grid344 and speed (4); results not yet read. See Step 11.

# Report E-0093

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
