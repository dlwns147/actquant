```text
VERDICT: GO
Whether choosing a state or KV precision cut by its predicted net gain in finishing capacity improves naturally completed correct answers at equal peak memory remains unmeasured — size unknown.

Steps
1. Replay paired continuations under alternative precision cuts and estimate additional tokens required.
2. At memory exhaustion, probe answer readiness on a separate branch.
3. Subtract predicted additional demand from newly affordable tokens, choose the cut, and continue naturally.

Closest published work

ReCo, Aug 2026 — https://arxiv.org/html/2608.04771v1
§2.2 “compressing the cache can lengthen the subsequent reasoning”. MATH-500 generation grows 38.8–79.0% under R-KV. §§3.2–3.3 coordinate reward-guided retention and answer-confidence stopping. The probe commits an answer instead of selecting a precision cut.

Joint Quantization, Nov 2026 — https://arxiv.org/html/2611.38968v1
§4.5 “the task loss (negative log-likelihood, or one minus accuracy)”. Equation 14 optimizes both stores at fixed context length. §6.6 reports 99.5% budget exhaustion with six-bit state versus 48.5% BF16. No conditional continuation forecast.

RAPS, Dec 2026 — https://arxiv.org/html/2612.12491v1
§3.4 “copies this prefix into an independent branch, appends the model-native thinking terminator”. Calibration schedules probes. Agreement ends generation. Mean accuracy improves 14.61 points with 50.8% fewer tokens, including probes.

PM-KVQ, Jul 2026 revision — https://arxiv.org/html/2505.18610v2
§3.1 “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. The predetermined KV ladder ignores intervention-induced demand.

Cannot Forget, Cannot Stop, Dec 2026 — https://arxiv.org/html/2612.29580v1
§4.3 “Keeping the slowest 10% in fp32 removes most of the degradation”. Table 1 reduces excess budget hits from 21.4 to 2.6 points. Head protection is static.

On-file candidates (L = listing only)
2611.38968 | part | joint static allocation
2608.04771 | part | inflation and commitment probe
2612.12491 | part | calibrated answer branches
2505.18610v2 | part | pressure-triggered KV cuts
2505.18610 | part | original progressive ladder, L
2612.29580 | part | precision-dependent termination
2610.39931 | part | offline state allocation and write protection
2611.40077 | part | changes remaining demand through decay
2611.12127 | part | state-dependent length, L
2607.05316 | part | remaining-length prediction, L
2603.10335 | part | advance length estimation, L
2607.16892 | part | uncertain demand reservation, L
2510.01290 | part | thought-dependent compression and inflation, L
2609.07966 | part | predicted resource feasibility at admission, L
2611.29497 | part | competing actions at capacity, L
2603.08727 | part | online demotion and eviction, L
2612.18060 | part | pressure-driven precision reduction, L
2612.14202 | part | mixed-precision serving policies, L
2609.37988 | part | context-conditioned compression, L
2610.18642 | part | gradient-priced KV allocation, L
2610.05685 | part | precision versus retained count, L
2608.27513 | part | decay-sensitive state bits, L
2609.30950 | part | state error propagation, L
2609.38169 | part | recurrent error sensitivity, L
2611.07552 | different | offline projection ranks, L
2612.11997 | part | forced-answer recovery after compression, L
2611.21946 | part | stopped-answer commitment, L
2609.03633 | part | forced-probe validity, L
2606.00206 | part | correct answers before termination, L
2606.25519 | part | quantization-induced token inflation, L
2612.01177 | part | paired weight-precision lengths, L
2611.37751 | part | termination-sensitive weight allocation, L
2612.12635 | different | fixed forced termination, L
2610.19934 | different | pruning and stopping repair, L
2609.39801 | different | fixed logit intervention, L
2607.11317 | part | calibrated online failure alarm, L
2605.05561 | different | external stopping controller, L
2608.15797 | different | helper-assisted recovery, L
OpenReview:b6qQmQ2F13 | part | memory versus reasoning compute, L

The need is real for memory-limited hybrid reasoning. Compare against the best feasible static joint grid recalibrated with GGA+PW, progressive PM-KVQ, and an identical controller without the readiness probe. Measure paired held-out natural completion accuracy, charging probe peak bytes and tokens. Include originally unfinished items.

Settings
Weights — PM §4.1 uses BF16. W4 interaction unknown.
Items — Joint §5 uses 200 fixed GSM8K problems, without completion filtering. Selection effect unknown.
Sampling, inherited — Joint §5 matches 1/.95/20. Cannot Forget App. A uses .6/.95/20. Interaction unknown.
Cap — Joint §4.5 uses nominal bits. Peak difference unknown.
Exact window — PM §4.1 protects first and recent 128 tokens. Isolated gain unknown.
KV code — PM Table 4 equivalent versus direct shift gains 26.25 AIME points.
State codec — https://arxiv.org/html/2610.39931v1 Oct 2026 §5, PW-S8 adds 18.92 points on 4B. Inherited clip .5/lambda .05 unverified.
Forgetting — https://arxiv.org/html/2611.40077v1 Nov 2026 κ=2 shortens MATH-500 thinking 11.7–18.6%.
PM — 16→8→4→2. Modified ladder effect unknown.
G — GGA+PW beats STEP+PW by 6.16 points on 4B.
S — Joint §6.6 feedback raises six-bit accuracy 10.5→56%, costing 16 extra bits/value.
Metric — RAPS permits forced completion, so its gain cannot establish natural completion gains.

All five closest full texts opened.
```