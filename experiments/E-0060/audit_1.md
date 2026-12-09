[Completed audit of E-0060](/SSD/actquant_rloop/work/rloop/experiments/E-0060/calls/audit_1/audit_template.md)

**The registered engineering rule calls for remeasuring Banking77, JSON KV and Natural Questions on gs15.** I recomputed all 18 task–configuration score differences from 1,700 paired items. Three exceeded the two-percentage-point tolerance. All tested HotpotQA and Clinic150 configurations passed.

| Task and configuration | A100 → gs15 | Change in pp | Paired 95% interval, pp |
|---|---:|---:|---:|
| Banking77, band 00 | 74% → 78% | +4 | [0.15, 9.84] |
| JSON KV, band 02 | 82% → 90% | +8 | [0.76, 16.19] |
| Natural Questions, band 00 | 36% → 33% | −3 | [−9.51, 2.75] |

Each interval includes its corresponding +2 or −2 tolerance boundary. Natural Questions also includes zero. Its observed three-point drop is sufficient to trigger remeasurement under the registered rule. I independently recomputed four zero-discordance intervals and inspected the other 14 reported endpoints, checking zero inclusion from the paired counts.

```audit
pass: true
verdict: unscorable
interval: "The locked engineering preregistration has no formal win or kill rows. Its separate reuse rule triggers remeasurement in three tasks."
blocking: []
nonblocking:
  - {class: V, flip: "unscorable -> unscorable; engineering action unchanged", bound: "The four registered FP16 gold log-probabilities were unavailable. Two of four quantized proxy checks exceeded 0.1 nats.", finding: "The numerical sanity check leaves the cause of the observed drift unresolved.", fix: "Record the FP16 check as unverified and attribute the differences only to the end-to-end stack."}
  - {class: V, flip: "unscorable -> unscorable; engineering action unchanged", bound: "Four QA pairs had equal parsed fields and different scores. One answer changed from Meri Brown to Cynthia.", finding: "A matching parsed field can conceal a change in the answer itself.", fix: "Use the scored text to classify these four disagreements."}
```