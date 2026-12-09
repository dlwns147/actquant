**E-0054 is unscorable as a global promote/kill decision.** The locked preregistration defined acceptance per baseline and supplied no global win or kill rows. The 4B BF16, KV4 and S8 GSM8K scores and the 16K KV2 needle score each fall inside their registered acceptance bands. The [completed audit](/SSD/actquant_rloop/work/rloop/experiments/E-0054/calls/audit_1/audit_template.md) includes the per-arm values, intervals, length breakdowns, output examples and validity gates.

Two comparisons change the engineering decision. The 122/200 feedback result reproduces **state-only S8 with full-precision KV**. The registered joint KV4/S8+feedback arm had zero GSM8K observations, and the paper reports no joint GSM8K target. The local PACE preset scored **8.7509**, outside the acceptance band of **[7.5333, 7.8407]**, but used a different buffer configuration from the published ablation. Its full-precision control already exceeded the paper’s by 1.6574 PPL. [HybridQuant Table 1](https://arxiv.org/html/2611.38968v1) · [PACE Table 2](https://arxiv.org/html/2610.29545v1#S7.T2)

```audit
pass: false
verdict: unscorable
interval: "No global interval was registered. Binary acceptance bands were recomputed. Trace bootstrap intervals were inspected only."
blocking:
  - {class: D, flip: "joint KV4/S8+feedback reproduced -> unscorable", bound: "122/200 with KV16, zero observations with KV4/S8+feedback", finding: "The reported pass belongs to the published state-only arm.", fix: "Credit state-only reproduction and remove joint-arm acceptance."}
  - {class: D, flip: "published PACE configuration failed -> unscorable for that configuration", bound: "8.7509 at 6.8047 resident bits with a 4-bit key buffer versus 7.687 at 6.44 bits with an int8 buffer", finding: "The local preset misses tolerance on a different configuration.", fix: "Record the local miss and leave the published ablation unscored until its configuration and evaluation protocol are matched."}
nonblocking:
  - {class: V, flip: "unscorable -> unscorable", bound: "The 85983232 bytes reported for 4B KV4 at T=4096 come from a packing formula.", finding: "The memory results establish estimated format sizes. Live resident bytes were not measured.", fix: "Label the values as estimates and leave measured residency unscored."}
```