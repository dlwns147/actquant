```text
VERDICT: GO — Whether sacrificing recurrent key rows buys more correctly completed answers than further precision cuts when the next KV block cannot fit remains unmeasured. Size unknown.

DECISION CHAIN
Observe remaining bytes → exhaust progressive KV cuts → price recurrent precision reductions and row deletions by future prediction loss per reclaimed byte → select across both until the block fits.

CLOSEST WORKS

PM-KVQ, July 2026, §3.1
https://arxiv.org/html/2505.18610v2
“Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens”
Same trigger and initial intervention. Stops at KV precision.

GGA+PW, October 2026, §4 and Appendix B
https://arxiv.org/html/2610.39931v1
“Gradients and candidate costs are used only for offline calibration”
Future-loss-sensitive recurrent precision allocation, frozen at deployment. No row competition.

Memory-Length-Aware State Pruning, December 2026, §3.2 and Table 5
https://arxiv.org/html/2612.12939v1
“we score shared query–key channels of linear attention using mask-based Fisher importance”
Also studies GGA quantization separately. Correcting 2K calibration improves average retrieval from 35.22 to 36.63. No joint action selection.

Joint KV/State Quantization, November 2026, §2
https://arxiv.org/html/2611.38968v1
“We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already answers the coarse memory split.

Gossamer, November 2026, §IV-E
https://arxiv.org/html/2611.29497v1
“A comparator unit then selects the single action that yields the highest utility”
Online eviction, merging and quantization after selecting a KV token. The controller concept is published.

RDKV, May 2026, §3 and Appendix C
https://arxiv.org/html/2605.08317v1
“Evicted tokens are removed entirely.”
Zero-rate deletion and positive-rate quantization share an objective, executed once after prefill.

NEED AND COMPARATOR

Hybrid reasoning deployments face genuine state sensitivity. GGA+PW Table 1 reports 69.83 versus STEP+PW 63.67 on 4B. Neither measures this fallback.

Compare against progressive KV plus GGA+PW, memory-length-corrected Fisher pruning alone, and a joint offline rate-distortion allocation allowing zero-bit rows. First measure paired natural-end correctness at identical measured peak bytes, reporting trigger frequency and incremental gains among triggered requests.

SETTINGS
Weights — PM-KVQ §4.1 and GGA §5.1 use BF16. W4 effect unknown.
Items — GGA samples fixed problems without the stated completion filter. Selection effect unknown.
Sampling inherited — GGA matches 1/.95/20. Engine unverified.
Cap — GGA Appendix B charges queues, scales and pivots. PW adds 1.03125 bits/value per queued head.
Exact window — PM-KVQ §4.1 protects first and most recent 128 tokens in INT16. Effect unknown.
KV code — PM-KVQ Table 4 equivalent versus direct shift gives 38.33 versus 12.08 AIME pass@1.
State codec inherited — GGA PW-S8 adds 18.92 points on 4B. Clip/lambda unverified.
Forgetting — https://arxiv.org/html/2611.40077v1 reports κ=2 shortens MATH-500 thinking 11.7–18.6%.
PM-KVQ — 16/8/4/2. Table 5 positional scaling 1→4 adds 1.66 points at 2K calibration.
GGA — 32 FP16 pivots and 2/4/6/8 candidates at @4. Removing pivots unmeasured.
S — §6.6 KV4/state6 feedback raises GSM8K .100→.555. Residual storage must count.
Metric — GGA allows 100K output and repetition stops. Effect unknown.
Remaining settings — no isolated evidence found.

IDS
arXiv:2505.18610v2 | part | progressive KV trigger
arXiv:2505.18610 | part | original progressive schedule
arXiv:2610.39931 | part | recurrent precision cost
arXiv:2612.12939 | part | recurrent row cost
arXiv:2611.38968 | part | joint memory split
arXiv:2611.29497 | part | online competing actions
arXiv:2605.08317 | part | zero-rate deletion
arXiv:2611.40077 | different | changes decay

Following IDs assessed from supplied listings only.
arXiv:2611.07552 | part | fixed projected state ranks
arXiv:2602.04852 | part | recurrent channel removal
arXiv:2612.28739 | part | online low-rank state
arXiv:2602.02195 | part | rank-guided head removal
arXiv:2610.36617 | part | spectral rank allocation
arXiv:2611.14246 | part | online state SVD
arXiv:2612.02307 | part | adaptive value residual
arXiv:2609.30950 | part | future readout distortion
arXiv:2609.38169 | part | propagated write errors
arXiv:2608.27513 | part | decay-weighted precision
arXiv:2612.29580 | part | selective precision restoration
arXiv:2610.29545 | different | periodic rounding
arXiv:2611.12127 | different | completion sensitivity
arXiv:2603.08727 | part | KV demotion or eviction
arXiv:2612.18060 | part | pressure-triggered KV reclamation
arXiv:2609.24298 | part | joint KV bits and rank
arXiv:2610.05685 | part | precision versus retained count
arXiv:2605.06675 | part | KV rate-distortion allocation
arXiv:2608.23599 | part | graded KV allocation
arXiv:2610.18642 | part | sensitivity-priced KV allocation
arXiv:2502.04420 | part | layer precision search
arXiv:2609.37988 | part | precision and depth
arXiv:2610.25431 | part | decoder cache allocation
arXiv:2609.07966 | part | admission-time choice
arXiv:2612.14202 | part | runtime KV policies
arXiv:2609.02029 | part | hybrid KV residency
arXiv:2610.06479 | part | future-logit eviction damage
arXiv:2610.22130 | part | output perturbation eviction
arXiv:2407.21018 | part | key pruning plus quantization
arXiv:2610.09827 | part | dynamic KV channel pruning
arXiv:2608.05326 | part | recoverable KV eviction
arXiv:2611.07025 | part | combined KV compression
arXiv:2510.01290 | part | thought-dependent compression
2026.findings-acl.201 | part | offline KV eviction and quantization
ACL:2026.findings-acl.201 | part | same HqeKV search
acl:2026.findings-acl.201 | part | same HqeKV search
arXiv:2208.11580 | part | offline compression DP
arXiv:2611.35589 | part | Fisher rate allocation
arXiv:2605.18475 | part | global bit allocation
arXiv:2608.30386 | different | checkpoint compression
arXiv:2612.07603 | different | resting-state compression
arXiv:2611.36893 | different | checkpoint changes
arXiv:2612.17776 | different | prefix caching
arXiv:2611.26153 | different | migration scheduling
arXiv:2402.02750 | different | fixed KV codec

All six closest full texts opened. No failed full-text access among them.
```