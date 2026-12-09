**E-0054 is unscorable overall.** The locked preregistration defines acceptance per baseline and supplies no experiment-wide win or kill rule. [Completed audit](./audit_template.md)

On 4B, all four published HybridQuant GSM8K component scores and the 16K KV2 retrieval score fell within their registered acceptance bands. The joint KV4/S8 feedback arm scored **123/200 (0.615)**. It has no published GSM8K comparator. The paper’s 0.600 belongs to state-only feedback. [HybridQuant Table 1](https://arxiv.org/html/2611.38968v1)

The **6.44-bit PACE** configuration missed its target under every tested protocol. Where the full-precision control most closely matched the paper, PACE reached **8.0164**, above the acceptance limit of **7.8407**, and increased NLL on all eight paired windows. The superficially closer result of 7.7147 used a different buffer. The evidence establishes a local reproduction miss and leaves its cause unresolved. [PACE Table 2](https://arxiv.org/html/2610.29545v1)

```audit
pass: true
verdict: unscorable
interval: "No registered experiment-wide win or kill row."
blocking: []
nonblocking:
  - {class: V, flip: "unscorable -> unscorable", bound: "The 4B joint arm has a packing estimate of 98,959,360 bytes at 4096 tokens.", finding: "Measured resident bytes are unavailable.", fix: "Label memory results as packing estimates."}
  - {class: V, flip: "unscorable -> unscorable", bound: "Of 76 credited 4B S8 answers, 41 reached the token cap and 15 contained no box.", finding: "The reproduced GSM8K metric credits extracted answers from unfinished generations.", fix: "Report upstream extracted-answer accuracy under the 4096-token cap."}
  - {class: V, flip: "unscorable -> unscorable", bound: "PACE reached 8.0164 at 6.44 formula bits and 7.7147 at 6.805 formula bits on the same protocol.", finding: "The 6.44-bit shortfall is established only for the tested local protocols.", fix: "Record the published target as unreproduced locally, with cause undetermined."}
```