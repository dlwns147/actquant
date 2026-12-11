**HOLD.** FP scored 175/200 and W4+KV4 scored 154/200 on the same MATH items. The paired gap was **10.5 percentage points**, with a recomputed 95% interval of **[5.0, 16.5]**. Promotion required an upper bound of at most 5. Kill required a lower bound of at least 15. Neither condition held.

KV4 hit the generation cap on 41 items versus 18 for FP. The historical improvement cannot be attributed to rotation alone. With weights, engine and recurrent-state precision held fixed, rotation changed accuracy by −1.5 points [−6.5, +3.5].

The [completed audit](./audit_template.md) includes both decision rows, all registered breakdowns, output and margin examples, and the validity gates. The full decision rows were present. Missing exit stamps and incomplete smoke-to-production provenance limit process verification.

```audit
pass: true
verdict: hold
interval: "FP minus W4+KV4 +10.5 pp; recomputed paired 95% [5.0, 16.5], tabulated [5.0, 16.0]."
full_run_verified: true
scope: "Production-scored accuracy on 200 paired Qwen3.5-4B MATH items at a 32,768-token cap, comparing BF16 with rotated awqclipstd W4+KV4, both with FP32 recurrent state."
published: []
blocking: []
nonblocking:
  - class: V
    flip: "hold -> hold"
    bound: "Rotation alone −1.5 pp [−6.5, +3.5]. PACE48 versus FP32 state without rotation −19.0 pp [−25.5, −12.5]."
    finding: "The historical KV4 comparison also changes recurrent-state precision, weights and engine."
    fix: "Use the matched rotation contrast for attribution and label state precision in the historical comparison."
  - class: V
    flip: "hold -> hold"
    bound: "Recognizing the equivalent boxed answer on item 3029 adds 0.5 pp each to FP, KV4 and KV3. The primary gap changes by zero."
    finding: "The production scorer rejected 1/2 in a solution list whose gold used a LaTeX fraction."
    fix: "Report production-scored accuracy and normalize equivalent fractions elementwise when measuring mathematical correctness."
```