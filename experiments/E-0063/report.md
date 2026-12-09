status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0063 — feasibility check for C-0151 (state rounding on Qwen3.5-4B GDN states)

Feasibility only: no win / kill rows, no verdict items scored. Model: **Qwen3.5-4B from the E-0054 copy
/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B** (not present under /SSD/huggingface/Qwen). Stack: container python
(torch 2.11, transformers 5.26), PyTorch reference GDN path (no fla), sdpa, GPUs 7 and 2 of gs15.
Code reused from E-0054: HybridQuant's state store hook and grid (RTN-8 checked identical, S1/S3 below), StateQuant's
PACE-4/8 with E-0054's published cell (int8 k/v decode buffer) and E-0054's calibration (8 x 2048 WikiText tokens).

## Decision conditions of the prereg
| condition | value | met |
|---|---|---|
| (a) RTN-8 gap with capped outputs scored wrong >= 0.10 (4B, E-0054 rows, n 200) | fp − RTN-8 **0.235** [0.165, 0.310]; EF-8 − RTN-8 **0.270** [0.195, 0.345] (stored scoring: 0.205 / 0.230) | yes |
| (b) every arm runs within measured bytes as specified | rtn8 / weyl8 / ef62 8.375 b, ef8 24.375 b, weyl644 6.4375 b: packed tensors, nbytes measured, unpack == fake-quant state on all 24 layers. pace48 6.4375 b is the **statequant formula** (its reference path holds no packed container), not measured | yes for 5 arms; PACE bytes formula only |
| (c) 300 items x arms <= 64 GPU-h at measured pace | 6 arms x 300 items = **3.3 GPU-h** (batch 40, one arm per GPU) | yes |

## Item 1 — units (results/verdict_draw.json)
GSM8K test 1319 items; E-0054 used its 200-item subset (no row outside it). Eligible (not in E-0054): **1119**. E-0061's
GSM8K rows use the same 200 indices, so the stricter pool (not in E-0054 nor E-0061) is also 1119. Verdict pool: 300 ids
drawn with `random.Random(63063).sample` from that pool (ids in the file; nothing run). Dev items: 40 GSM8K **train**
ids, `random.Random(6340)` (results/dev_ids.json).

## Item 2 — E-0054 gap recomputed (results/e0054_gap.json; code/items12.py)
| model / arm | acc stored | acc, capped = wrong | cap hits | correct but capped | capped wrong |
|---|---|---|---|---|---|
| 4B fp | 0.585 | 0.410 | 0.560 | 35 | 77 |
| 4B S8 (RTN-8) | 0.380 | 0.175 | 0.820 | 41 | 123 |
| 4B S8 + EF | 0.610 | 0.445 | 0.515 | 33 | 70 |
| 4B KV4 | 0.580 | 0.405 | 0.570 | 35 | 79 |
| 4B KV4/S8 + EF | 0.615 | 0.460 | 0.520 | 31 | 73 |
| 2B fp | 0.325 | 0.125 | 0.860 | 40 | 132 |
| 2B S8 | 0.115 | 0.020 | 0.975 | 19 | 176 |
| 2B S8 + EF | 0.290 | 0.120 | 0.870 | 34 | 140 |

Paired gaps (bootstrap 95%), capped = wrong: 4B fp−S8 0.235 [0.165, 0.31], EF−S8 0.270 [0.195, 0.345], fp−EF −0.035
[−0.105, 0.03]; 2B fp−S8 0.105 [0.06, 0.155], EF−S8 0.100 [0.055, 0.15]. Scoring capped rows wrong removes 31-41
stored "correct" 4B answers per arm (answers read from unfinished thinking): 30 % of fp's, 54 % of S8's, 27 % of EF's. Only 0-9 capped rows per arm had closed `</think>`.

## Item 3 — six arms on 40 dev items (results/table.md, metrics.json, outputs.jsonl, per_unit.jsonl)
State only (W, KV BF16), thinking mode, cap 4096, E-0054 prompt / sampling (T 1.0, top-p 0.95, top-k 20) / answer rule,
batch 40, seed 0. Arm definitions: code/arms.py docstring.

| arm | acc (capped = wrong) | acc stored | cap hits | median tokens | measured bits / value | bytes / sequence (24 GDN layers) | paired vs rtn8 (capped = wrong) |
|---|---|---|---|---|---|---|---|
| rtn8 | **0.100** | 0.325 | 0.875 | 4096 | 8.375 (packed) | 13.17 MB | — |
| weyl8 | **0.450** | 0.600 | 0.525 | 4096 | 8.375 (packed) | 13.17 MB | +0.350 [0.175, 0.500] |
| ef8 (8 + fp16 residual) | **0.475** | 0.500 | 0.475 | 3089 | 24.375 (packed) | 38.34 MB | +0.375 [0.200, 0.525] |
| ef62 (6 + 2-bit residual) | **0.100** | 0.275 | 0.850 | 4096 | 8.375 (packed) | 13.17 MB | 0.000 [−0.100, 0.100] |
| pace48 (PACE-4/8, int8 buffer) | **0.475** | 0.500 | 0.450 | 3453 | 6.4375 (formula) | 10.13 MB (formula) | +0.375 [0.225, 0.525] |
| weyl644 (6/7-bit Weyl, 2 of 32 heads at 7 b) | **0.075** | 0.225 | 0.825 | 4096 | 6.4375 (packed) | 10.13 MB | −0.025 [−0.150, 0.100] |

Bits include one fp32 scale + one int16 zero per 128 values (0.375 b). ef62's 2-bit residual uses the group's own step
(levels ±1/8, ±3/8 step), so it adds no scale: ef62 has exactly rtn8's bytes. weyl644's head count (2 per layer) is set so
its packed bits equal PACE's 6.4375; its 7-bit heads are the 2 per layer with the largest (s6/δ)² in item 5.
Pairwise (both correct / only first / only second): weyl8 vs ef8 15 / 3 / 4; weyl8 vs pace48 13 / 5 / 6; ef8 vs pace48
15 / 4 / 4; weyl8 vs rtn8 15 only-weyl8 / 1 only-rtn8.

## Item 4 — throughput (gs15 RTX PRO 6000, one arm at a time on its GPU, batch 40, 4096 decode steps per batch)
| arm | wall s (40 items) | generated tok/s | peak GiB | GPU-h for 300 items |
|---|---|---|---|---|
| rtn8 | 245 | 624 | 15.5 | 0.51 |
| weyl8 | 269 | 462 | 15.5 | 0.56 |
| ef8 | 281 | 397 | 16.5 | 0.58 |
| ef62 | 320 | 474 | 17.5 | 0.67 |
| pace48 | 213 | 559 | 15.5 | 0.44 |
| weyl644 | 268 | 562 | 15.5 | 0.56 |

At batch 40 a batch runs the full 4096 steps whenever one item is capped (all batches here), so wall ≈ steps x step time;
tok/s counts only tokens up to each item's end. Sum for 300 items x 6 arms: 3.3 GPU-h (300 items = 8 batches of ≤ 40).
The smoke at batch 1 with six jobs on one GPU ran 8-17 tok/s (not a throughput measure).

## Item 5 — re-derivation inputs (results/state_stats.json; code/state_stats.py)
32 WikiText-2 train segments, prefill 256 tokens, 64 teacher-forced decode steps, BF16, no rounding; per GDN layer
(24) x head (32), medians over segments x steps. u_t = S_t − a_t S_{t−1} (the write), s8 = RTN-8 step of the stored state.

| statistic (over the 768 heads) | p10 | p50 | p90 | max |
|---|---|---|---|---|
| (s8 / rms u)² | 0.0011 | 0.073 | 8.10 | 273 |
| (s6 / rms u)² | 0.018 | 1.20 | 132.7 | 4472 |
| dead-zone fraction 8 b (|u| < s8/2) | 0.086 | 0.451 | 0.934 | 0.995 |
| dead-zone fraction 6 b | 0.282 | 0.798 | 0.993 | 1.000 |
| decay drift 8 b ((1 − a) rms S / s8) | 0.0024 | 0.44 | 20.5 | 77.5 |
| gate retention a = exp(g) | 0.463 | 0.988 | 0.99993 | 0.999999 |
| memory length 1/(1 − a) | 1.9 | 82.6 | 13,381 | 1e6 (clamped) |

By layer (median over heads): layer 0 (s8/δ)² 1.63, dead8 0.93, a 0.9989, drift8 0.04; layer 5 0.009 / 0.28 / 0.932 / 2.4;
layer 10 0.235 / 0.62 / 0.993 / 0.22; layer 26 0.006 / 0.13 / 0.918 / 3.8. Heads with a near 1 have a small drift term
(decay below half a step per store) and a large dead-zone fraction.

## Breakdown and outputs
Breakdown factor: arm only (one model, one task, one setting). score.py: verdict "none", problem "no predictions block"
(by design), lock_ok true (verdict.json). Failure types (finalize.py; "+loop" = 8-gram repeat ratio > 0.5):

| arm | correct | correct but capped | capped, thinking open | capped after thinking | wrong number | loops | mean entropy | median top1−top2 margin |
|---|---|---|---|---|---|---|---|---|
| rtn8 | 4 | 9 | 26 | 0 | 1 | 0 | 0.51 | 4.62 |
| weyl8 | 18 | 6 | 15 | 0 | 1 | 0 | 0.48 | 5.44 |
| ef8 | 19 | 1 | 18 | 0 | 2 | 0 | 0.42 | 6.12 |
| ef62 | 4 | 7 | 27 | 0 | 2 | 0 | 0.55 | 4.88 |
| pace48 | 19 | 1 | 16 | 1 | 3 | 0 | 0.42 | 6.12 |
| weyl644 | 3 | 6 | 25 | 2 | 4 | **37** | 0.28 | 6.75 |

Signals (entropy / margin of the processed next-token distribution, per item mean / median): failed items have higher
entropy and lower margin than correct ones in every arm except weyl644 (rtn8 correct 0.25 / 9.3 vs failed 0.54 / 4.7;
weyl8 0.33 / 7.9 vs 0.60 / 4.1). weyl644 failures are low-entropy repetition (failed: entropy 0.28, repeat ratio 0.72).
Examples (results/examples.md; text tails there):
- rtn8 win idx 510 (gold 180, 1560 tokens, entropy 0.33, margin 7.6); loss idx 51 (gold 160, answer 160 read from an
  unfinished 4096-token trace: correct_but_capped, entropy 0.48).
- weyl8 win idx 51 (2077 tokens, margin 8.75); loss idx 156 (gold 21, answer "2", capped with thinking open, entropy 0.72,
  last-256 entropy 1.00, margin 2.5).
- ef8 win idx 51 (2315 tokens, margin 10.4); loss idx 156 (capped, entropy 0.56, last-256 0.77).
- ef62 win idx 3945 (gold 15, 2302 tokens); loss idx 51 (capped, answer "4", entropy 0.59).
- pace48 win idx 51 (2315 tokens, margin 10.6); loss idx 156 (capped, answer "8", last-256 entropy 0.81).
- weyl644 win idx 4411 (gold 40, 1039 tokens); loss idx 51 (answer 192, repeat ratio 0.56, ends in a repeated line). In the
  smoke the same item ended in `"\n    "` repeated until a model-emitted `<|endoftext|>`.

## Deviations from the prereg / brief
- PACE-4/8 resident bytes are statequant's formula over the calibrated masks, not a measured packed container (the
  reference path fake-quantizes and keeps no buffer); the other five arms are measured from packed tensors.
- EF-8's residual is stored in fp16 (prereg "8 + 16-bit residual"); E-0054's HybridQuant EF keeps it in fp32.
- Batch 40 (E-0054 used 8); sampling RNG seeded per batch as in E-0054, so per-item samples differ from a batch-8 run.
- Weyl-6.44's 7-bit heads: the prereg names no rule; used the 2 heads per layer with the largest (s6/δ)² from item 5
  (WikiText calibration, no GSM8K data). The Weyl phase is per state element, shared across batch rows.
- Rows cut at a model-emitted pad token (`<|endoftext|>`, E-0054's cut rule) count as finished, not capped, even when the
  decoder ran to 4096 steps (seen in weyl644 loops).
- Throughput: two arms ran at the same time on two different GPUs (2, 7); each GPU ran one arm at a time.

## Milestones
- [x] code written: code/{env.sh, arms.py, items12.py, state_stats.py, run_dev.py, sanity.py, smoke.sh, job.sh, launch.sh,
  finalize.py, finalize.sh}
- [x] sanity test PASS (results/smoke/sanity.json, smoke.md): rtn8 == HybridQuant S8 (logits max diff 0.0), fp hook ==
  no hook (0.0), packers round-trip exactly; known answer: RTN erases 20.0 steps of sub-step writes, Weyl 1.23, diff +18.8
- [x] smoke through the production scorer (1 item x 6 arms; score.py rc 0, only problem "no predictions block", lock_ok).
  Code hash at smoke 571b1a97c312e604
- [x] full run (E-0063-full-a GPU 7: rtn8, weyl8, weyl644; E-0063-full-b GPU 2: ef8, ef62, pace48; both done rc 0),
  launch code_rev 7141398500585403
- [x] done: finalize.sh -> results/{per_unit.jsonl, outputs.jsonl, metrics.json, finalize.done}; verdict.json (none).
  Final code hash c6b02169bd4e4c2b (finalize.py "+loop" tag added after launch, re-run on the smoke; __pycache__ removed;
  run_dev.py / arms.py unchanged since the smoke)

GPU use: sanity + item 5 ~0.05 GPU-h, smoke 6 jobs sharing GPU 7 ~0.12 GPU-h, full 810 s + 848 s = 0.46 GPU-h; total
~0.65 GPU-h of the 6 GPU-h cap.

## Calls
- 2026-12-09 exec_1: wrote code/, items 1-2 (CPU), sanity + known answer, item 5 (GPU 7), smoke 1 x 6 arms (GPU 7), full
  40 x 6 arms (GPUs 7, 2), finalize, score.py. Files changed: experiments/E-0063/{report.md, jobs.jsonl, verdict.json,
  code/*, results/*}. Nothing outside E-0063 (E-0054's clones and rows only read).

## Problems / what a fix round needs
None blocking. Open: PACE bytes are formula-based; a measured value needs a packed PACE container (statequant's packed
backend supports Uniform formats only).

## Cleanup
Deleted: results/smoke/state_stats_smoke.{json,log} (smoke of item 5, not cited, ~60 KB), code/__pycache__.
Kept: all results (3.7 MB: dev rows with generated text, per_unit, outputs, metrics, examples, logs, state_stats,
verdict_draw, e0054_gap, smoke/). No background process left; no files created outside the experiment folder.
