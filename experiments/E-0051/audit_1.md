Both models pass all four registered engineering criteria across all 20 configurations. The formal verdict is **unscorable** because the locked preregistration contains no win or kill rows.

J matched on every paired item. Exact-match scores changed on 17 JSON prompts and one NIAH prompt. Every configuration’s paired 95% interval includes zero, although five extend beyond the ±1.5 percentage-point tolerance applied to the point estimate. The audit identifies which intervals I recomputed and which I inspected. [Completed audit and per-configuration results](audit_template.md)

```audit
pass: true
verdict: unscorable
interval: "No formal verdict interval. All 40 relative J differences are 0% [0%, 0%]. Exact-match differences range from -1 to +1 pp, with every paired 95% interval including zero."
blocking: []
nonblocking:
  - class: V
    flip: "unscorable -> unscorable"
    bound: "All 491,520 paired J positions used prefill or stride-128 SDPA. Single-token decode changed top-1 in 1 of 20 sanity checks."
    finding: "J parity applies to the registered chunked evaluator. The single-token packed kernel follows a different attention path."
    fix: "Record the stride and attention path with the J result."
  - class: V
    flip: "unscorable -> unscorable"
    bound: "Five of 40 exact-match intervals cross a tolerance boundary, reaching -3 or +3 pp. Qwen3 NIAH had zero eligible ranking comparisons out of 28."
    finding: "The point estimates pass. The intervals leave larger effects plausible, and Qwen3 NIAH provides no separated ranking to test."
    fix: "Report the paired intervals alongside the point tolerance and give the eligible-pair count for each ranking claim."
```