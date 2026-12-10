status: running        # call 2 (step 5): fixes (a)-(d) written and unit-verified; dense acceptance jobs running on GPU 5; throughput + (e) queued in lane E-0093-lane (waits for a GPU of E-0090 phase A)

# Report E-0093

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
- **Dense acceptance test** (`code/accept93.py`: Qwen3-8B, 8 MATH prompts of length 33–499, greedy 1,024 tokens, no stop, B = 1 / 8 / 24 with B = 24 among 40 fillers that finish and move rows; per-step logits checksum): **running** (see Jobs). Results go to `results/accept/`. Throughput and (e) are not measured yet (lane below).

## Jobs (this call)
| run_id | where | what | status at hand-over |
|---|---|---|---|
| E-0093-kunit / -kunit2 / -kunit3 | gpu5 | kernel unit test (the first two failed on test-script bugs: shared memory → `num_stages=1`; a list-slicing bug in the test) | done (kunit3 rc 0) |
| E-0093-acc-w4kv2-e93 | gpu5 | acceptance, W4KV2, engine93 fake + packed, B 1 / 8 / 24 | running |
| E-0093-acc-w4kv2-e85 | gpu5 | the same with the current engine85 (baseline) | running |
| E-0093-acc-fp16 | gpu5 | acceptance, fp16, engine93 fp + engine85 | running |
| E-0093-lane | waits for the first of gpu 0 / 3 / 7 released by E-0090 phase A (end line + < 1 GiB) | `code/lane93.sh`: throughput bench (w4kv2: e85 / e93 fake / e93 packed; fp16: e85 / e93 fp; B × ctx = 24×16K, 24×1K, 1×16K, 1×1K) → hybrid smoke (2 items, cap 2048) → (e) hybrid93 kv2 then kv4, E-0090 shard 0, B = 50, cap 32K → cmp93 vs E-0090's padded kv2_s0 / kv4_s0 | waiting (pid in jobs.jsonl) |

Note: the three acceptance jobs share GPU 5 (my own jobs only). The brief reserves 5 / 6 for E-0091 after E-0089 ends (~11:30). These jobs should end around then, and none of them restarts on GPU 5.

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

## Calls
- 2026-12-10 · call 1 (exec_1): step A code trace (dense engine85, hybrid90 / e61 / StateQuant patch / transformers Qwen3.5 padding), step B question-1 CPU unit tests. Files: `code/test_dense.py`, `code/test_hybrid.py`, `results/unit/dense_cpu.json`, `results/unit/hybrid_cpu.json`, `results/logs/test_dense_cpu.log`, `results/logs/test_hybrid_cpu.log`, `report.md`. Nothing outside experiments/E-0093 changed. GPU-h used: 0.

## Breakdown and outputs
Per row (sequence length / pad count) and per tensor in the tables above. No generated text: decoding was teacher-forced on random-weight models, so tokens carry no meaning. Signals recorded: raw logits per step and per row (compared bitwise and by max abs / relative difference), stored K / V, GDN recurrent and conv states.

## Deviations from the prereg
- Question 1 was tested on random-weight models with real layer shapes on CPU, not on Qwen3-8B / Qwen3.5-4B on GPU (no empty GPU, brief). The mechanisms found (padded-coordinate grid, NaN tail) do not depend on the weights. Kernel-specific behaviour (GPU EFFICIENT SDPA with NaN at masked positions, GPU matmul row-independence of the Hadamard rotation) is untested until the GPU repeat.
- Dense prefill was a raw batch-1 forward instead of the KIVI prefill. engine85 prefills at batch 1 (engine85.py:68), so the prefill is outside the batch question.
- The hybrid test omits the W4 weight swap. It uses Sess61 with a per-layer bits dict and arms68.SessProc instead of hybrid90's Sess90 / Proc90 (hybrid90.py cannot be imported: argparse at module level). The quant_kv code is identical, and Proc90 = SessProc when prog is None.
- PACE was calibrated on 2 × 1024 random tokens (registered runs: wikitext 8 × 2048).

## Problems / what a fix round needs
- Hybrid (E-0090 quantized arms): sequences in a left-padded batch get a different KIVI group grid, residual window and PACE rounding schedule than alone. Each depends on how much padding the row gets, which depends on the longest prompt in its shard. Fix options:
  1. Per-row offsets: groups and window from each row's own first real position. Sess90.quant_kv needs per-row `d0` / target, and statequant needs `set_positions`-style per-row counters starting at the first real token.
  2. Length bucketing so no row has padding.
  3. B = 1.
  Option 1 keeps B = 50.
- Dense: GPU check of the NaN-tail risk (above).

## Cleanup
- Deleted: nothing (no temporary files, caches or environments were created; PYTHONDONTWRITEBYTECODE=1, no __pycache__).
- Left on purpose: code/, results/unit/*.json, results/logs/*.log (cited above).
