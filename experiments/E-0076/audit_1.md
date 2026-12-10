**The registered menu rule retains W4 alone.** W3 AWQ clipping came closest. It cleared the non-thinking greedy cutoff with 247/300 correct, then scored 222/300 on sampled thinking, five answers short of the 227 required. Its paired gap against W4 was −6.67 percentage points (95% interval −10.7 to −2.7). The exclusion follows the fixed-item rule, but the interval crosses the five-point threshold.

W3 AutoRound scored 252/300 on greedy and 139/300 on thinking. Of its 161 thinking failures, 156 reached the token cap. The build logs, per-layer settings and loaded-weight fingerprints support the registered 200-iteration W3 build. I found no evidence that a build defect explains the collapse.

The historical W4 scores matched a4 item for item. Historical batch and runner numerics could not be independently verified. That also limits the post hoc codec comparison to the observed configurations. [Completed audit](./audit_template.md)

```audit
pass: true
verdict: unscorable
interval: "No registered win/kill rows. W3 clipping minus W4 on thinking: −6.67 percentage points, paired 95% interval [−10.7, −2.7]."
full_run_verified: true
scope: "W4 alone meets the point-estimate menu rule among the tested Qwen3.5-4B weight recipes on these 300 GSM8K items with KIVI KV4 and PACE48."
published: []
blocking: []
nonblocking:
  - {class: V, flip: "W4 only -> W4 only on the measured menu", bound: "Five more thinking successes would admit W3 clipping.", finding: "The paired interval crosses the menu threshold.", fix: "Record the fixed-item decision with its interval."}
  - {class: V, flip: "W4 only -> W4 only, codec attribution open", bound: "PACE48 scored 71/300 against S8EF at 121/300 on thinking, with 27 PACE-only and 77 S8EF-only successes.", finding: "Codec and experiment of origin coincide. Historical batch and numerical matching could not be verified.", fix: "Report the paired configuration difference as descriptive."}
```