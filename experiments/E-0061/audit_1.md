**E-0061 is unscorable as a promote, kill, or hold decision.** The locked engineering preregistration contains no win or kill rows, so it defines no decision threshold or interval. All 19 cells have the registered item counts, and all 76 task-by-cell means agree with the per-unit records. I independently checked the constant-difference retrieval intervals and inspected the remaining paired bootstrap intervals. [Completed audit with per-cell results and validity gates](./audit_template.md)

Three findings narrow how the grid can be used. The memory calculation changes whether a cell fits an 8 GB budget. The reference state dtype changes what the paired losses measure. The GSM8K scorer credits unfinished output in the lowest-precision cells.

```audit
pass: true
verdict: unscorable
interval: "Undefined. The locked preregistration has zero win or kill rows."
blocking: []
nonblocking:
  - class: V
    flip: "unscorable -> unscorable"
    bound: "At 64 × 4K, W16/KV16/S8EF rises from 7.339 to 8.547 GB when its feedback buffer is included."
    finding: "The memory fronts and equal-memory neighbours omit the persistent FP32 error-feedback buffer."
    fix: "Use total_incl_ef for resident-byte comparisons."
  - class: V
    flip: "unscorable -> unscorable"
    bound: "At 64 × 4K, the reference budgets 0.604 GB for a recurrent state whose observed FP32 dtype requires 1.208 GB."
    finding: "The nominal BF16-state reference bypasses conversion. All paired losses therefore measure change from the native-state reference."
    fix: "Label and cost the observed reference as native FP32. An explicit BF16 comparison requires rounding at the matched state-store boundaries."
  - class: V
    flip: "unscorable -> unscorable"
    bound: "All five W2 GSM8K successes reached 4,096 tokens without a box. Requiring a completed box changes the success counts at KV16/4/3/2 from 3/1/1/0 to 0/0/0/0."
    finding: "The final-number fallback credited unfinished numeric text. On unit 438 it extracted the final 2 from a trailing fraction."
    fix: "Keep the registered score and identify capped fallback matches separately when interpreting the GSM8K front."
```