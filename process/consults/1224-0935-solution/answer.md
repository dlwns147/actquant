## 1. Ranked solutions

**1. Separate forgetting from storage precision.** Give slow heads deliberate forgetting from token one, even in FP16. Spend spare memory on faithful new writes. As KV grows, shrink state while preserving the intended forgetting rate.

- **New:** The published rule chooses how fast to forget. We choose storage precision and compensate for the forgetting storage already supplies.
- **Risk:** Two-bit rounding may destroy particular memories rather than act like faster decay. Matching average retention may fail.

**2. Shrink heads in signed closing-score order.** At each memory limit, narrow heads whose actual quantization changes most improve closing, subject to a bound on new-write error.

- **New:** Choose heads by their measured effect on closing, rather than their natural decay speed.
- **Risk:** The score rewards premature answers too. Its prediction on fixed texts may not survive free generation.

**3. Switch forgetting on at the first stated answer.** Preserve precise state while working, then shorten slow-head memory and preferentially narrow those heads.

- **New:** Make forgetting depend on generation stage.
- **Risk:** Recognizing a genuine answer without knowing correctness is difficult. The 77-head timing result also suggests little benefit from waiting.

## 2. Best procedure

**Offline**, use random texts and paired state replays. For every head and supported precision, measure old-content retention and new-write error separately. Set the target to the published shortened decay for the slowest 77 heads and native decay elsewhere.

If storage retains fraction \(r\) per write and the desired total retention is \(d\), set explicit retention to \(\min(1,d/r)\). Measure the remaining readout error against a precise reference running the target decay. Include conversion error.

Build a table of nested precision plans minimizing total measured readout error at each state budget. Group heads into hardware-sized tiles. Require that precision can only decrease. Use no answer accuracy.

**Online**, start with FP16 state and three-bit KV where feasible. Before each KV allocation, check actual reserved bytes. Shrink state according to the table, then narrow KV from the first layer as needed. Keep every token. Enforce a two-bit floor and verify the final plan fits 16,384 tokens.

At 99 MB, FP16 leaves about 74 MB for KV and overhead. Seven-MB state leaves 92 MB. The extra 18 MB is temporary. Reserve scales, alignment, allocator slack and conversion scratch within the cap. Repack one tile at a time, reclaiming space immediately. Measure peak including conversions.

Fold compensation into the recurrent decay operation. Runtime costs are a table lookup at allocation boundaries, occasional repacking and potentially fewer heads per fused kernel. No online gradients or shadow state.

## 3. Cheapest killing test

First test the premise without implementing dynamic packing. Repeat the existing early-FP16 experiment with identical published forgetting in both early-FP16 and low-bit arms. Match later state and KV schedules. Use the same 200 maths prompts × 2 and existing ZebraLogic set.

Drop the proposal if maths still loses over 5 points or ZebraLogic retains under 2 points of benefit. These are proposed screening thresholds.

## 4. When the published rule is enough

Give both static and KV-only baselines the same published forgetting. If the dynamic method gains under one accuracy point on both tasks at equal measured peak, with paired uncertainty excluding a two-point gain, use the simpler rule. Count correct answers per prompt, since closing alone can reward mistakes.