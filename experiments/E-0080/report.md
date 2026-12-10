status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0080

**State: jobs running; the Use rule (128K x 16) is not evaluated yet.** Next call, once `results/finalize.done` exists: read
`results/tables.md`, fill "Use rule" below, set `status: done`. If it does not exist: read `results/finalize.log`, rerun
`bash code/finalize.sh` (it needs an end line "done" for all six runs).

| run id | GPU | content | state at hand-over |
|---|---|---|---|
| E-0080-prep-w4pack | 1 | W4 codes / scales / zeros | done |
| E-0080-parity | 1 | item 1, 12 arms x 512 steps | running, 3 / 12 arms |
| E-0080-kv4, then -kv2, then -wdense | 2 | items 2-4; -wdense = throughput control at 16K | kv4 running (at 128K x 16); kv2, wdense wait |
| E-0080-kv16, then -kvprog | 6 | items 2-4 | kv16 running (at 128K x 16); kvprog waits |
| helper E-0080/finalize (pid 434480, 5 h limit) | - | reruns finalize.sh every 2 min until it succeeds | running |

## Milestones
- [x] code written (code/packed80.py, csrc/packed80.cu, mem80.py, parity80.py, finalize80.py, awqgptq80.py)
- [x] sanity test and smoke (results/smoke/smoke.md). score.py on the smoke: verdict "none", one problem "no predictions block in
  prereg.md": the prereg registers no win / kill rows, so this problem cannot go away.
- [x] full run launched (code/launch.sh; code hash in results/smoke/smoke.md)
- [ ] done

## Use rule (registered: withdraw "KV is the lever" if measured KV4 -> KV2 saving < 50% of 8.0 GiB at 128K x 16)
**Pending** (the KV2 and prog cells have not run). Smoke value at 8K x 16, not the registered cell: 0.49 of 0.50 GiB (98%), fp32 state.

It depends on the prefill protocol, which the prereg does not fix:
- *Streaming* (what the cells measure): each 1024-token chunk is packed before the next one.
- *E-0068's long-context protocol* (lc68.py): the whole prompt is held in BF16 KV, then quantized. Its prefill peak is the KV16 arm's
  whatever the KV bits, so KV4 -> KV2 saves nothing at the prefill peak. At 128K x 4, fp32 state: 20.06 GiB vs 9.08 GiB streaming KV4.

## Interim results
### 1. Correctness (3 of 12 arms, all KV16; 8 GSM8K train prompts of 129 tokens, 512 steps, teacher-forced on E-0068's fake path)
W4: 0 of 3,565,158,400 values differ from E-0068's w4.safetensors.

| arm | packed storage vs fake cache, same fp32 attention | packed (kernels) vs E-0068 path: max / p99 / median logit diff | argmax agreement | flips | largest fake-path margin at a flip | free-run first divergence, per prompt |
|---|---|---|---|---|---|---|
| kv16 fp32 | bit-identical at every step; K, V, state 0 differ | 10.4 / 0.954 / 0.156 | 0.9968 | 13 | 0.125 | 315, 43, 343, 338, none, 252, 5, 284 |
| kv16 s8ef | bit-identical; 0 differ | 14.2 / 1.98 / 0.227 | 0.9956 | 18 | 0.125 | 206, 43, 148, none, 288, 252, 52, 56 |
| kv16 pace48 | bit-identical; 0 differ | 13.7 / 6.72 / 0.969 | 0.9875 | 51 | 0.375 | 254, 28, 19, 56, 76, 103, 52, 161 |

- KV4 and prog were bit-identical in storage for all three states in short tests (40-80 steps); KV2 alone is not tested yet.
- Source of the differences to E-0068's path: attention arithmetic (HF sdpa in BF16 vs fp32 logits), not storage. The same fake cache
  read by the two attentions differs as much (kv16 fp32: max 10.5, agreement 0.9976).
- Open: individual steps with a logit difference above 10 have not been traced. The 512 steps are forced past the end of the answer, so
  some may be post-EOS text; not checked. Every flip is in parity_*.json (`flips`: margin, tokens, step).
- **Not covered by parity:** the multi-chunk streaming prefill, where later chunks read already quantized KV. E-0068's does not.

### 2. Live inventory
Unexplained bytes: at most 0.60% of allocated over the 66 finished cells (limit 2%). Per-buffer bytes: `inv` in results/raw/mem_*.jsonl.

### 3. Peak (GiB), finished cells at the largest contexts
| batch | ctx | KV | state | formula | prefill | decode | overall / formula | decode / formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 128K | 16 | fp32 | 7.01 | 7.71 | 7.17 | 1.100 | 1.023 |
| 1 | 128K | 4 | fp32 | 4.26 | 4.97 | 4.42 | 1.167 | 1.038 |
| 4 | 128K | 16 | fp32 | 19.15 | 20.06 | 19.31 | 1.048 | 1.009 |
| 4 | 128K | 4 | fp32 | 8.15 | 9.08 | 8.32 | 1.113 | 1.020 |
| 4 | 128K | 4 | s8ef | 8.20 | 9.08 | 8.37 | 1.107 | 1.020 |
| 4 | 128K | 4 | pace48 | 8.00 | 8.86 | 8.17 | 1.107 | 1.022 |
| 16 | 16K | 4 | fp32 | 6.24 | 9.82 | 6.42 | 1.575 | 1.029 |
| 16 | 64K | 16 | fp32 | 35.72 | 39.27 | 36.10 | 1.099 | 1.011 |
| 16 | 64K | 4 | fp32 | 13.74 | 17.32 | 13.99 | 1.261 | 1.018 |
| 16 | 64K | 4 | s8ef | 13.93 | 17.32 | 14.19 | 1.243 | 1.019 |
| 16 | 64K | 4 | pace48 | 13.14 | 14.96 | 13.41 | 1.139 | 1.021 |

- Decode peak is 1-4% above the formula in every row above; the prefill peak sets the overall peak.
- Prefill workspace at B = 16: 3.7 GiB is the fallback PyTorch GDN rule on a 1024-token chunk, constant in context. PACE splits chunks at 256
  tokens (1.0 GiB), so part of its lower prefill peak is chunk size, not state bits.
- S8EF as E-0068 runs it is larger than fp32: the residual is fp32 (0.97 vs 0.77 GiB state + conv at B = 16).
- Shrink KV4 -> KV2 (smoke, 8K x 16): 1.06 GiB transient, 333,447,168 bytes freed = expected exactly.

### 4. Decode throughput (64K x 16, tokens/s; fp32 / s8ef / pace48)
KV16 81 / 69 / 57. KV4 141 / 115 / 86. Each step unpacks all W4 matrices and takes about 110 ms or more at any batch; -wdense measures the share. 23
timed steps per cell on a shared host: repeats of the same 8K x 16 cell varied 110-139 ms.

## Calls
- 2026-12-10 exec_1: wrote and smoked the code, launched the six runs. Files: E-0080/{code, results, jobs.jsonl, report.md};
  process/helpers (the finalize helper). New asset /SSD/huggingface/actquant_E-0080/w4packed.safetensors (1.9 GB).

## Breakdown and outputs
Per cell in results/tables.md after finalize. No generated-text scoring in this experiment.

## Deviations from the prereg
- Launched without a separate pre-launch check: the brief asks for detached runs and hand-over with run ids.
- E-0051's cache class was not reused: its residual rule and BF16 two-rounding dequantization differ from E-0068's. Its kernels are, with
  (max, min) BF16 per group instead of (scale, min): same bytes, bit-exact.
- statequant has no packed PACE-4/8. Built here: packed state + int8 k/v buffer replayed each step (slower decode); fp32 scales and int16
  zeros, so larger than the 6.4375-bit formula.
- All arms, KV16 included, use one paged attention (row-wise prefill, no repeat_kv). HF's own KV16 path would need more workspace; not measured.
- One growing pass per (KV, batch): the states are measured in turn at N, N+32 and N+64 tokens. S8EF shares fp32's prefill peak; PACE's
  prefill peak is one 928-token chunk ending at N+1024.
- prog shrinks at half the context (E-0078: half the generation cap), after 1024 extra KV4 tokens.
- Decode peak for every state is read after 8 warm-up steps, so PACE's fp32 phase before its first boundary is not in it.

## Problems / what a fix round needs
- None blocking. Decide which prefill protocol the Use rule refers to.

## Cleanup
- Deleted: nothing. Left: w4packed.safetensors and results/raw (jobs use them); results/smoke/raw and its logs (a delete in this call was
  refused by the permission mode); ~/.cache/e80_packed (kernel build the jobs use); scratchpad test outputs.

## Result (PI, 2026-12-10 03:15 UTC; results/tables.md)
Use rule: measured KV4 -> KV2 saving at 128K x 16 = 7.99 GiB of 8.00 projected (streaming prefill) -> the KV-lever
reading STANDS, only for a runtime that quantizes the prompt chunk by chunk; with E-0068's whole-prompt protocol the
saving at the peak is zero. Overall peaks at 128K x 16: KV16 71.3, KV4 27.3, KV2 19.3 GiB with FP32 state; PACE48 is
2.0-2.4 GiB lower than FP32 state, more than its own bytes (GDN workspace), at about 35% lower throughput. In this
long-input regime the progressive arm equals KV2 (the cache is full from the start).
