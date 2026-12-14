| Rank | Runner | Optimization | Expected speedup | Numerical risk | Cheap check |
|---:|---|---|---:|---|---|
| 1 | A, state | Remove synchronous shadow-path diagnostics and dynamic indexing from `s32_118.py:install.gdn_decode` | **1.25–1.8×** | Low | Replay 256 steps, compare shadow states and outputs bitwise |
| 2 | A+B | Pool compatible cells and seeds, continuously refill finished rows | **1.15–1.6× job-level** | Low–medium | Compare identical request IDs, seeds and completion lengths |
| 3 | A, state | Replace codec gather/scatter with slot-indexed Triton kernels in `vllm111.py:gdn_decode` | **1.15–1.4×** | Medium | Compare every stored buffer after shuffled-slot replay |
| 4 | A, state | Execute fp32 heads directly and exclude them from codec computation in `s32_118.py:kernel_plan` | **1.1–1.5×**, potentially much higher for ALL32 | Medium | Compare against original fp32 GDN update |
| 5 | A, PK | Parallelize historical requantization in `vllm111.py:_kvq_prog` | **1.05–1.3×** for transition-heavy jobs | Low | Compare KV bytes across every threshold |
| 6 | A | Capture complete decode steps after removing host decisions and dynamic allocations | **1.05–1.25×** | Medium | Graph versus eager replay with padding and row reuse |
| 7 | B | Batch the serial prefill path used by `engine98x.py:build` and its underlying runner | **1.04–1.15× per 600-s window** | Medium | Compare initial packed state and first 64 logits |
| 8 | B, state | Hoist repeated PW calculations using `gdn98x.py:_p0x` and `HOIST` | **1.03–1.12×** | Medium–high | Compare queue bytes, scales and output before long replay |
| 9 | B, state | Consolidate queue shifts and remove redundant pass-2 programs in `_p2x` | **1.02–1.08×** | Medium | Compare queue after 16 updates including rollover |
| 10 | A+B | Tune live batch, graph buckets and execution capacity by arm | **1.03–1.2×** | Low | Sweep fixed-context throughput and peak allocation |
| 11 | A, KV | Skip inactive quantization launches and defer eviction accounting | **1.02–1.10×** | Low | Compare quantization counts and budget violations |
| 12 | A+B | Share identical prompt computation across seeds through immutable snapshots | **1.01–1.08× job-level** | Medium–high | Compare independent prefill and restored state |
| 13 | B, state | Reduce remaining fp32 intermediate traffic and specialize non-2-bit encoders | **1.03–1.15×** | High | Bitwise codec oracle plus long teacher-forced replay |
| 14 | B | Capture packed decode and eliminate unnecessary layout conversions, where still present | **1.02–1.10×** | Low–medium | CUDA timeline and fixed-batch output comparison |

The ranges are engineering estimates relative to the affected workload, not measured improvements. They overlap and should not be multiplied together. I reviewed the supplied source and engine status without running GPU benchmarks. Several underlying engine modules and the eviction implementation are outside the supplied directory, which limits conclusions about those paths.

## 1. Main diagnosis

The largest immediately actionable opportunity is **A's state implementation**. Its fp32 shadow path contains synchronization, dynamic indexing and duplicated computation inside the 24-layer recurrent decode loop.

The largest opportunity shared by both runners is **keeping the GPU occupied throughout an experiment**.

| Workload | Reported tok/s | Interpretation |
|---|---:|---|
| A0 | 3,450–3,520 | Good baseline including tail |
| A PK@64 | 3,360–3,460 | Approximately baseline throughput |
| A PK@160 | 2,350–2,390 | Approximately 32% below baseline |
| A K3 | 2,990 | Approximately 14% below baseline |
| A S20 | 1,140 | Approximately 3× slower than baseline |
| A S30 | 1,010 | Approximately 3.45× slower |
| A ALL32 | 930 | Approximately 3.75× slower |
| B KV | 5,685–6,253 | High-occupancy decode |
| B state | 4,332–4,580 | High-occupancy decode |

B's reported rates use intervals with at least 95% of the slice live. A's rates include the tail. The apparent 4× state throughput gap therefore combines implementation cost, batch occupancy and measurement methodology.

## 2. Runner A

### 1. Remove shadow-path synchronizations

**Where:** `s32_118.py:install.gdn_decode`, lines 81–131.

This is the first change I would make.

The hot path contains these operations:

- Three `torch.equal` checks on Q, K and V.
- `torch.isin` followed by boolean indexing and another `torch.equal`.
- `int(((ix > 0) & (rix < 0)).sum())`.
- Optional `.tolist()` ownership checking.
- Multiple dynamically sized selections from captured inputs.

The unmapped-slot reduction executes even with `E121_S32_OWNERCHK=0`. Disabling the optional diagnostic alone leaves substantial synchronization overhead.

With fp32 heads in all 24 layers, the equality checks and scalar reduction alone can produce approximately **120 host-visible decisions per decode step**. Boolean indexing introduces additional synchronization and temporary allocation opportunities.

**Change**

1. Move input immutability checks and slot-order assertions behind a diagnostic flag.
2. Pass the selected row indices directly from the caller that constructed the codec subset.
3. Replace the ownership reduction with a persistent device-side error counter and first-failure record.
4. Read counters at reporting intervals and before committing results. Retain synchronous abort mode for validation.
5. Cache per-layer head indices, mapped key-head indices, `A_log`, `dt_bias` and cumulative sequence-length buffers.

Preserve the slot-zero padding convention and the distinction between valid shadow row zero and unmapped row `-1`.

**Check:** Exercise reordered batches, padding, completed requests, freshly allocated slots and recycled slots. Run the existing strict diagnostics against the optimized path for 256 steps.

### 3. Remove codec gather/scatter

**Where:** `vllm111.py:Store.layer`, `gdn_decode`, `gdn_prefill_encode`.

The runner already stores codec data inside vLLM's state allocation. Decode still operates on a selected temporary representation and copies the updated buffers back with `index_copy_`.

For PW state, the affected buffers include codes, auxiliary data, and four queue tensors. Six gathers and six scatters across 24 layers imply potentially **288 extra tensor operations per decode step**, before accounting for the codec kernels themselves.

**Change**

Port the packed engine's kernels to use separate logical and physical row indices.

```python
logical_row = pid // H
head = pid % H
slot = tl.load(SLOTS + logical_row)
```

Use `slot` and the actual storage strides for persistent state addresses. Keep logical rows for Q/K/V, output and transient workspace.

Mask invalid or padded slots before accessing persistent state. Use 64-bit address arithmetic where the state allocation can exceed 2 GB.

This removes the intermediate packed sub-batch and its round-trip memory traffic.

**Check:** Replay noncontiguous slots, random permutations and shrinking batches. Compare codes, aux, `qp`, `qps`, `qv`, `qvs` and outputs after every step.

### 4. Eliminate duplicate fp32-head computation

**Where:** `s32_118.py:kernel_plan`, `install.gdn_decode`, `install.prefill_encode`.

`kernel_plan` converts 32-bit heads to 16-bit entries for the codec plan. The shadow path then runs the fp32 calculation separately and substitutes its output.

This makes the cost of fp32-head experiments increase in two places simultaneously.

**Change**

- Build immutable head lists for fp32, fp16 and each integer width.
- Exclude fp32 heads from codec kernel grids.
- Update fp32 shadow heads directly using the original recurrent-update arithmetic.
- Write results into their final output-head positions.
- Avoid constructing sliced Q/K/V tensors by reading original tensors through head maps.

For **ALL32**, bypass the entire codec and shadow mechanism if the intended state is exactly native fp32 throughout. Retain the requested KV arm and other experimental settings.

This is particularly promising given ALL32's measured 930 tok/s.

**Check:** Establish equivalence against native fp32 using identical prefill states, reset behavior, token traces and gating arithmetic. Verify that the experimental definition does not require an additional transformation before enabling the bypass.

### 5. Parallelize progressive KV transitions

**Where:** `vllm111.py:_kvq_prog`, lines 147–179; `sched121.py:Sched.width`.

The expensive branch is effectively:

```python
if stage_changed:
    for g in range(0, s // G - 1):
        requantize_group(...)
```

At 16,384 positions and `G=128`, a transition can require approximately 127 historical groups per head. The current loop serializes this work within a program.

**Change**

Split normal decode quantization and transition quantization.

| Path | Suggested grid |
|---|---|
| Ordinary group completion | `(rows, kv_heads)` |
| Historical requantization | `(transition_rows, kv_heads, historical_groups)` |
| Long prefill quantization | `(prefill_rows, kv_heads, groups)` |

Use device-resident transition flags or known scheduler positions. Avoid creating a GPU `nonzero()` result whose length must be read by Python every step.

Groups at the same transition are independent. Successive bit-width transitions must retain their existing order and consume the previously quantized values.

**Why PK@160 deserves separate measurement**

PK@64 performs close to baseline despite its tighter simulated budget. PK@160 may retain a substantially longer physical attention history and incur larger historical transitions. Both effects can dominate ordinary quantization cost.

Measure attention time, transition time, eviction time and actual attended length separately before attributing the full slowdown to requantization.

### 6. Enable complete decode graph replay

**Where:** `run121.py:121–123`, `vllm111.py:_patch_impls`, `_patch_gdn`, `vllm121.py:install`.

The runner explicitly selects `PIECEWISE`. Attention and GDN splitting operations remain eager, leaving the custom quantization and recurrent operations outside the captured regions.

A complete decode graph becomes attractive after ranks 1 and 3.

**Change**

- Allocate scratch, slot maps, shadow buffers and metadata before capture.
- Replace Python decisions based on device values with masked device operations.
- Capture decode-only execution separately from prefill.
- Keep stable pointers, updating active row counts and slot indices in place.
- Make padded rows incapable of mutating live state.
- Retain an eager fallback for unsupported mixed steps.

Start with capture sizes drawn from the actual batch histogram, for example:

```text
1, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256,
320, 384, 416, 448, 480, 512
```

Only capture reachable sizes. Large collections of graphs can consume memory that would otherwise support more concurrent requests.

**Check:** Replay the same trace eagerly and under graphs, including batch shrinkage and slot reuse. Compare outputs and persistent state after each graph bucket transition.

### 11. Reduce unnecessary KV launches and accounting

**Where:** `vllm111.py:_patch_impls.fwd`, `_kvq`, `_kvq_prog`; `vllm121.py:kv_fq`, `install.step`.

The attention wrapper provides pre- and post-attention hooks. During a pure decode step, post-prefill quantization has no useful work. Ordinary group quantization is active only at specific positions.

**Change**

- Skip the post-prefill launch when scheduler metadata establishes a pure decode batch.
- Skip stage-zero quantization when all active rows are known to remain above the precision floor and below the first transition.
- Cache row-count metadata instead of creating tensors opportunistically.
- Accumulate enforcement statistics on device and check them before recording accepted results.
- Fuse quantization predicates into existing cache-update kernels when practical.

Avoid introducing a host synchronization to decide whether a small kernel should run.

The external eviction implementation is absent, so its actual cost and opportunities for kernel fusion remain unverified.

## 3. Runner B

### 7. Batch prefill

**Where:** `engine98x.py:build`, `engine98u.py:build`, underlying packed-engine prefill caller.

`engine_status.md` reports approximately 100 seconds of serial prefill for state arms and 33 seconds for KV arms in a 600-second measurement window.

That gives a useful upper bound.

| Arm | Current prefill | If prefill becomes 4× faster | Maximum window throughput gain |
|---|---:|---:|---:|
| State | 100 s | 25 s | 15.0% |
| KV | 33 s | 8.25 s | 4.4% |

These gains assume equivalent steady decode throughput for the recovered time.

**Change**

- Bucket prompts by length.
- Prefill microbatches of 8, 16 and 32.
- Encode final recurrent states together.
- Write KV and state directly into assigned persistent rows.
- Start decoding earlier when doing so improves total completion time.

For multi-million-token experiments, the percentage gain from startup prefill will be smaller than the 600-second estimate.

### 8. Hoist PW computations out of the column-block loop

**Where:** `engine98x.py:_fused_x`, `gdn98x.py:_p0x`, `_p1x`.

The packed engine already has a promising implementation hook.

With `V=128` and `CB=32`, each row-head is divided across four column programs. Several operations in `_p1x` are independent of the output column block:

- Q/K normalization.
- Queue P decoding.
- Decay and projection calculations.
- FP8 requantization of the transformed queued vectors.
- Computation of `cj`.

The existing `_p0x` and `HOIST` branch provide a way to calculate some of this once per row-head.

**Change**

Benchmark a single `_p0x` launch covering all applicable heads, followed by `_p1x` with `HOIST=True`. Where possible, reuse the existing QN/QNS workspace and add a compact CJ buffer.

The trade-off is one extra launch and additional intermediate traffic against eliminating repeated calculations across four blocks.

**Check:** Compare transformed P vectors, FP8 scales, CJ, final output and all persistent queue contents. Reject the optimization if the altered reduction order exceeds the experiment's acceptance criteria.

### 9. Consolidate pass-2 queue updates

**Where:** `engine98x.py:_fused_x:84–93`, `gdn98x.py:_p2x:245–279`.

The current class-specialized design launches pass 1 and pass 2 for every bit class.

For one-pass 2-bit heads and 16-bit heads, pass 2 only needs queue maintenance. Within that queue branch, only `cb == 0` performs the update.

**Change**

- Launch a dedicated queue kernel with one program per row-head for queue-only classes.
- Combine compatible queue-only classes into a single grid.
- Retain full column grids for classes requiring second-pass encoding.
- Consider replacing physical queue shifting with circular indexing.

Circular indexing requires preserving chronological queue traversal. Changing traversal order can change floating-point accumulation.

**Check:** Compare logical queue contents for at least two complete queue rotations, including initially empty queues and recycled rows.

### 13. Reduce remaining intermediate traffic

**Where:** `gdn98x.py:_p1x`, `_p2x`, `_enc_c`; `engine98u.py:_fused_u`.

The fp32 intermediate `X` is large.

For 512 rows, 32 value heads and a 128×128 matrix:

\[
512 \times 32 \times 128^2 \times 4
= 1\ \text{GiB per layer}.
\]

Writing and rereading it across 24 layers would move **48 GiB per decode iteration** if every head required the intermediate.

The actual cost is reduced by the fraction of heads already handled in one pass.

Prioritize:

1. Preserve the current one-pass 2-bit implementation.
2. Specialize 4/6/8-bit heads by their reduction requirements.
3. Explore larger cooperative tiles that preserve row-scale reductions.
4. Profile register spilling, occupancy and DRAM traffic before accepting larger tiles.

`engine98u.py` already documents that the previous `E98U_NOX=1` attempt was slower, 5.28 versus 4.81 ms, with auxiliary-state differences. I would keep it disabled.

### 14. Audit graph replay and layout conversions

**Where:** `engine98x.py:_fused_x:61–63`, `engine98u.py:_scratch_u`.

The fused wrapper requests contiguous Q/K/V, gates and beta, and creates an output tensor.

Determine which `.contiguous()` calls actually allocate. Contiguous inputs already return cheaply.

For materialized copies, pass source tensor strides into Triton or arrange the preceding projection to produce the required layout. Reuse fixed output and scratch buffers when capturing decode.

The imported packed execution loop is unavailable, so verify its existing graph coverage before implementing another capture mechanism.

### Numerical acceptance for B

The current `engine98x` result is promising but still provisional.

The supplied record reports:

- Zero differing codes.
- Approximately 1% differences in live PW queue FP8 scales.
- K2S5 B8 top-1 of 97.99%, two steps short of the 98% threshold.
- 98.24% on the mixed trace.

Keep `E98X_NW=4` as the comparison configuration. The source explicitly warns that two warps can change quantized codes.

Use existing `_fused_x` comparison instrumentation for development, then disable expensive oracle cloning and comparisons during timing.

## 4. Job-level throughput

### 2. Pool cells and seeds

**Where:** `run121.py:101–155`, `cell121.py`, packed benchmark admission loop.

`run121.py` already constructs a list of jobs and submits requests to a persistent engine. Extend the admission pool beyond a single small experiment.

A 120-prompt job cannot fill 416–512 rows by itself. Even a 512-prompt job begins draining immediately when all 512 requests are admitted.

**Recommended pool sizes**

| Live capacity | Minimum queued requests | Preferred queued requests |
|---:|---:|---:|
| 128 | 256 | 512–1,024 |
| 256 | 512 | 1,024–2,048 |
| 416 | 832 | 1,664–3,328 |
| 512 | 1,024 | 2,048–4,096 |

Combine seeds and cells sharing the same model, quantization plan, state representation and scheduler configuration.

The current A implementation uses global configuration and monkey patches. Mixing incompatible arms in one live batch requires making the configuration row-specific. Initially pool compatible workloads only.

Maintain independent request seeds, output files, resume keys, counters and experimental metadata.

The potential improvement is easy to estimate. If 30% of wall time is spent draining at half the full-batch rate, eliminating that tail yields:

\[
\frac{1}{0.7+0.3\times0.5}=1.176.
\]

That is an approximately 18% throughput improvement without changing a kernel.

### 10. Tune `max_num_seqs` independently by arm

**Where:** `run121.py:119–123`, `engine98u.py:bytes_row`, `engine98x.py:build`.

Sweep the following starting points, subject to measured memory capacity.

| Runner | Candidate live rows |
|---|---|
| A, native or fake KV | 64, 96, 128, 160, 192, 224, 256 |
| A, state and shadow | 64, 96, 128, 160, 192 |
| B, KV | 320, 384, 416, 448, 480, 512 |
| B, state | 256, 320, 384, 416, 448, 480, 512 |

A's fake quantization retains physical bf16 KV storage. A simulated 64 MB budget does not imply that each row occupies only 64 MB of GPU memory.

Also measure:

- Actual allocated cache blocks.
- Shadow allocation capacity.
- Graph memory.
- Peak prefill workspace.
- Preemption and recomputation counts.
- Live rows versus padded rows.

Keep preemption at zero for state-codec experiments unless restoration has been explicitly validated.

### 12. Share prompt computation safely

**Where:** `run121.py:105–123`, `vllm111.py:_patch_gdn`, `_kvq_prog`.

Repeated seeds for an identical prompt can reuse its computed starting state.

The existing configuration disables prefix caching and chunked prefill. There are concrete correctness reasons to retain those defaults during initial optimization:

- Progressive KV explicitly skips unsupported continued-prompt handling.
- The GDN patch rejects chunked prefill when codec bytes have replaced the original state.
- Shadow ownership is maintained separately.
- Historical requantization mutates cached KV.

Implement immutable prompt snapshots containing:

- Prompt KV and current quantization stage.
- Recurrent and convolution state.
- Codec and PW queue contents.
- Shadow state.
- Sequence positions and eviction metadata.

Restore private mutable state for each seed. Use copy-on-write for shared KV blocks before any requantization or eviction.

For very long generations, prompt sharing is a lower priority than tail filling.

## 5. Decode roofline

### Hardware and model assumptions

The RTX PRO 6000 Blackwell Workstation Edition provides **1,792 GB/s** memory bandwidth and approximately **503.8 TFLOP/s dense BF16 tensor throughput**. The server variant has different bandwidth, so confirm the installed SKU. [NVIDIA specifications](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/) · [Blackwell architecture specifications](https://www.scribd.com/document/1052563498/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1-1)

Qwen3.5-4B has 8 full-attention layers with 4 KV heads of width 256, and 24 recurrent layers with 32 value heads of dimension 128×128. [Model configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)

The dequantized bf16 model requires approximately 8 GB of weight reads per forward pass.

### Weight-only ceiling

For batch size \(B\):

\[
R_{\text{weights}} \approx
\frac{1.792\times10^{12}B}{8\times10^9}
=224B\ \text{tok/s}.
\]

| Batch | Weight bandwidth ceiling |
|---:|---:|
| 1 | 224 tok/s |
| 32 | 7,168 tok/s |
| 64 | 14,336 tok/s |
| 128 | 28,672 tok/s |
| 256 | 57,344 tok/s |
| 512 | 114,688 tok/s |

The approximate dense compute ceiling before context-dependent attention is:

\[
R_{\text{compute}} \approx
\frac{503.8\times10^{12}}{8\times10^9}
=62,975\ \text{tok/s}.
\]

These weight-only estimates substantially overstate long-context decode performance.

### KV traffic

A bf16 KV cache requires, per historical token per sequence:

\[
8\times 2\times4\times256\times2
=32,768\ \text{bytes}.
\]

Using the packed accounting in `sched121.py:unit_tok` and `plan_tok`:

| KV representation | Bytes per historical token | At 8,192 positions |
|---|---:|---:|
| BF16 / fake quantized | 32,768 | 256 MiB |
| Packed 4-bit | 8,704 | 68 MiB |
| Packed 3-bit | 6,656 | 52 MiB |
| Packed 2-bit | 4,608 | 36 MiB |

These figures assume one ideal read of each retained KV element. Residual rings, repeated reads and auxiliary work increase actual traffic.

### Recurrent-state traffic

For fp32 recurrent state:

\[
24\times32\times128\times128\times4
=48\ \text{MiB per sequence}.
\]

Reading and writing that state costs **96 MiB per generated token**, even before intermediate tensors, convolution state and codec overhead.

### Combined roofline

With effective attended length \(L\), KV bytes per position \(K\), and state traffic \(S\):

\[
R_{\mathrm{BW}} =
\frac{1.792\times10^{12}}
{8\times10^9/B + KL + S}.
\]

An approximate attention-adjusted compute roof is:

\[
R_{\mathrm{compute}} =
\frac{503.8\times10^{12}}
{8\times10^9+131072L}.
\]

Take the lower of the two. The recurrent kernels also perform substantial non-tensor operations, which this optimistic compute model omits.

| Live rows | Effective context | BF16 KV + fp32 state | Packed K3 + fp32 state | Packed K2, excluding state traffic |
|---:|---:|---:|---:|---:|
| 120 | 4,096 | 5,943 | 9,209 | 20,949 |
| 120 | 8,192 | 4,112 | 8,077 | 17,162 |
| 256 | 4,096 | 6,734 | 11,258 | 35,751 |
| 256 | 8,192 | 4,476 | 9,612 | 25,971 |
| 416 | 8,192 | 4,615 | 10,274 | 31,450 |
| 512 | 4,096 | 7,154 | 12,483 | 51,943 |
| 512 | 8,192 | 4,658 | 10,491 | 33,575 |
| 512 | 16,384 | 2,744 | 7,952 | 19,666 |

All rates are idealized tok/s. Some combinations exceed physical memory capacity and are included to illustrate bandwidth scaling. The K2 column is deliberately optimistic because it excludes recurrent-state traffic.

**Practical interpretation**

- A's approximately 3,500 tok/s is already credible for long-context bf16 KV and fp32 recurrence.
- A's state rates around 1,000 tok/s leave substantial implementation headroom.
- B's packed KV creates real bandwidth savings.
- B's remaining state bottleneck includes codec arithmetic, queue updates and intermediate traffic.

At 512 rows and 8K effective context, an ideal packed K3 engine with fp32 state has a roughly **10.5K tok/s bandwidth ceiling**. A practical initial optimization target is 7–8K tok/s for packed KV and 5–6K for packed state, pending matched-context measurements.

## 6. Recommended implementation sequence

| Phase | Work | Success criterion |
|---|---|---|
| 1 | Establish matched throughput measurements | Separate steady decode, prefill, tail and total job time |
| 2 | Remove A shadow synchronization and test ALL32 bypass | Bitwise replay and materially lower CPU launch gaps |
| 3 | Pool compatible seeds and cells | Sustain ≥95% live occupancy until the final drain |
| 4 | Implement indexed codec access and fp32 head specialization | Eliminate gather/scatter and duplicate head computation |
| 5 | Parallelize PK transitions and capture decode graphs | Lower transition latency with identical KV contents |
| 6 | Batch B prefill and benchmark PW hoisting | Improve end-to-end time while passing existing acceptance |
| 7 | Investigate deeper packed-kernel changes | Demonstrate lower DRAM traffic and accepted numerical behavior |

For every phase, benchmark fixed effective contexts of 2K, 4K, 8K and 16K, with fixed live-row counts and identical teacher-forced tokens. Record CUDA kernel time, host gaps, memory bandwidth, quantization events, live occupancy and final job throughput.

**My recommendation:** prioritize A's shadow-path synchronization removal, compatible-job pooling and indexed state access. Those three changes address the largest visible sources of avoidable overhead while preserving the existing experimental algorithms.