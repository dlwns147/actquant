**The full-run counts check out. The verdict is `unscorable` by design** because E-0068 registered measurements without win or kill thresholds. I found no duplicate items, missing items, or seed changes attributable to the relaunches. [Completed audit](audit_template.md)

| Thinking at 16K, 300 paired items | Accuracy gap, 95% CI | Cap-rate gap, 95% CI |
|---|---:|---:|
| a3 − a2, KIVI KV2 versus KV4 | −11.33 pp [−16.57, −6.09] | +12.00 pp [+6.62, +17.38] |
| a6 − a2, W3 versus W4 | −40.00 pp [−46.07, −33.93] | +41.33 pp [+35.17, +47.50] |

Both contrasts exceed paired sampling uncertainty. **a3 − a2 isolates KV width within this configuration** because the W4 weights, S8EF state, prompts, batches and item seeds match. The loss is specific to long thinking in these data. At the 1K non-thinking cap, a3 solved one more item than a2 under each decoder. W3 lost 40 items under greedy decoding and 80 under sampling.

At **128K × batch 16**, KV4 → KV2 saves **7.998 GiB** under the packed-format formula, including KIVI scales, offsets and the BF16 window. The experiment ran dense fake-quantized tensors. A separate live FP16 state copy would add **0.375 GiB** per batch, and the packet lacks the tensor inventory needed to establish whether such a copy coexists with the counted buffers. The evidence supports a memory projection for this regime. An equal-resident-byte deployment choice remains open.

Three validity limitations remain. The supplied code-tree hash differs from the logged full-run revision, one killed attempt lacks an EXIT stamp, and completed runs occupied at least 25.63 GPU-hours against the registered 24. The replacement for the killed attempt logged all six batches, and the final raw files contain the expected distinct items.

```audit
pass: true
verdict: unscorable
interval: "No registered decision interval. Thinking accuracy differences in pp: a3-a2 −11.33 [−16.57, −6.09], a6-a2 −40.00 [−46.07, −33.93]."
full_run_verified: true
scope: "Qwen3.5-4B fixed-item GSM8K and retrieval measurements under the recorded protocols, with formula-based packed-memory estimates."
published:
  - {ref: "HybridQuant BF16 GSM8K", published: 0.600, ours: 0.8267, diff: "+22.7 ±8.0 pp descriptive", status: "not comparable", note: "Different cap, items and scoring protocol"}
  - {ref: "HybridQuant KV-only KV4 GSM8K", published: 0.595, ours: 0.8467, diff: "+25.2 ±7.9 pp descriptive", status: "not comparable", note: "a1 also uses S8EF. The paper has no GSM8K score for the joint cell."}
  - {ref: "HybridQuant KV2/S8 GSM8K", published: 0.030, ours: 0.690, diff: "+66.0 ±5.7 pp descriptive", status: "not comparable", note: "a3 uses W4, KIVI, S8EF and a 16K cap"}
  - {ref: "PACE Table 2 INT8-buffer GSM8K", published: 0.887, ours: 0.8067, diff: "−8.0 pp descriptive, matched uncertainty unavailable", status: "not comparable", note: "a4 adds W4/KIVI KV4 and uses the local thinking protocol"}
  - {ref: "PACE Table 2 resident state bits/value", published: 6.44, ours: 6.4375, diff: "−0.0025 deterministic", status: within, note: "Matches to published rounding for the state-format formula"}
  - {ref: "PACE Table 2 MATH-500 and RULER-32K", published: [0.626, 1.0], ours: null, diff: "unavailable", status: "not comparable", note: "Neither endpoint was run"}
blocking: []
nonblocking:
  - {class: V, flip: "measurement retained with memory scope narrowed to a projection", bound: "a2 projects to 23.932 GiB. An extra FP16 state copy costs 0.375 GiB at batch 16.", finding: "The dense execution and component pack-size checks do not establish whole-arm serving residency.", fix: "Record the totals as projections. Require an equivalent packed arm and live-buffer inventory for a measured equal-byte claim."}
```