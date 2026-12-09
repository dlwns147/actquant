**KILL.** On 200 paired 32K prompts, 3-bit ingestion writeback produced zero wrong-record answers and 200 malformed answers. FP produced two wrong-record answers. The excess was **−1.0 percentage point**, with a paired 95% interval of **[−2.5, 0]**. Every gold-position third supports the same decision, and all eight registered state cells meet their closure criteria. [Completed audit](/SSD/actquant_rloop/work/rloop/experiments/E-0057/calls/audit_1/audit_template.md)

I independently derived the primary interval from the paired outcomes and inspected the registered finite-draw endpoints. Restoring the single redacted article in the supplied preregistration reproduced its locked SHA-256 exactly.

```audit
pass: true
verdict: kill
interval: "Both primary rows: −2/200, paired 95% [−5, 0] counts, or [−2.5, 0] percentage points."
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill"
    bound: "Two 2-bit/32K prompts emitted token 0 sixty-four times with NaN first-token probabilities. Counting both as wrong records would raise that cell's net from −2 to 0."
    finding: "These two malformed answers were numerical failures, making the cell's mean gold log probability and margin undefined. The primary 3-bit comparison is unaffected."
    fix: "Retain the registered outcome counts, identify the two numerical failures, and report finite signal summaries with their denominator."
```