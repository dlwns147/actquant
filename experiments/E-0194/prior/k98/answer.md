# Codex: GO
```text
VERDICT: GO — Whether one calibration at period 9 can guide joint state and KV reductions as generation progresses remains open. The accuracy lost by using existing allocation methods at the same peak memory is size unknown.

What is proposed
1. Measure each recurrent head’s damage at candidate widths once, at P=9.
2. Predict other periods by multiplying by √(9/P).
3. During generation, choose the next reduction across state widths, write-buffer slots and KV widths under one cap.

Closest published work

PACE, October 2026
https://arxiv.org/html/2610.29545v1
§3.2, Eq. 5: “E_h=e_h/(1-a_h^{2dP}).”
§5.3: “The ranking is computed once per checkpoint on eight held-out windows of 2,048 tokens.”
This nearly supplies steps 1–2. For slow decay, its retained RMS error scales approximately as 1/√P. That approximation need not hold for faster decay or downstream loss. PACE fixes the allocation.

GGA+PW, October 2026
https://arxiv.org/html/2610.39931v1
§4.2.3: “deployment directly uses the frozen pivot set and bit-width table, without backpropagation.”
It prices heads and allocates globally. Its rolling queue still requantizes history every step. Eight slots do not establish a nine-token rounding period.

Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/html/2611.38968v1
§4: “measuring L on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier”.
It answers where to spend memory using uniform widths, without online head decisions.

PM-KVQ, July 2026 revision
https://arxiv.org/html/2505.18610v2
§3.4: “gradually lowering the bit-width from 16-bit to the allocated Fbit”.
Progressive reductions follow predetermined block targets.

Geodesia-KV, August 2026
https://arxiv.org/html/2608.23599v1
§3.2: “Once a block exits the recent window (regulated via a retire_after parameter), its assigned precision becomes immutable.”
It prices irreversible KV reductions without recurrent-state competition.

Need and strongest comparison

Hybrid-model operators face a real trade-off. PACE Appendix A, Table 3a, reports Qwen3.5-4B INT4 averages of 76.7, 84.1 and 86.0 at periods 1, 8 and 32, costing 4.60, 5.28 and 7.64 resident bits respectively.

Compare against PACE’s decay-aware prices, GGA+PW plus progressive KV, and direct calibration at every period using the identical online allocator. First measure ranking errors and naturally completed accuracy on fresh prompts at equal measured peak bytes.

Settings

Weights — GGA and PM-KVQ use BF16. W4 transfer unknown.
Items — GGA §5.1 samples before evaluation. Completion-selection bias unknown.
Sampling — inherited 1/20/.95 matches GGA. Engine unverified.
Cap — PACE Appendix F measures 5.32 versus 5.28 predicted bits.
Exact window — PM-KVQ §4.1 retains first and latest 128 tokens in INT16. Isolated effect unknown.
KV code — PM-KVQ Table 5 positional calibration gains 1.66 points. Shared-code transfer unknown.
State codec — GGA §5.2 PW-S8 adds 18.92 points at 4B. Inherited clip .5 and lambda .05 unverified.
Forgetting — https://arxiv.org/html/2611.40077v1 Table 3, κ=2 shortens MATH-500 thinking 11.7–18.6%.
PM-KVQ — published final choices {2,4} or {4,8}. Port effect unknown.
GGA — retains 32 FP16 heads. Removing them unmeasured.
S — joint paper §4.3 charges 16 residual bits. GSM8K KV4/S6 rises .100→.555 with feedback.
Metric — joint paper reports 48.5% BF16 budget exhaustion at 4096 tokens. Natural-end scoring effect unknown.

IDs reviewed in full or methods
2610.29545 | part | decay-dependent period pricing and fixed head allocation
2610.39931 | part | frozen state prices and rolling writes
2611.38968 | part | joint static width grid
2505.18610 | part | progressive KV reductions
2505.18610v2 | part | predetermined block targets
2608.23599 | part | irreversible KV demotion
2605.08317 | part | rate-distortion allocation frozen after prefill, §6
2610.18642 | part | static layer and token allocation, §3
2611.40077 | different | changes decay directly

Remaining candidates seen only in supplied listings
2610.15709 | part | periodic low-rank write merging
2612.28739 | part | calibrated state ranks
2609.33051 | different | sketches state reads
2610.15139 | different | scale feedback
2611.07552 | part | heterogeneous state ranks
2608.27513 | part | decay-based state precision
2609.30950 | part | propagated state error
2608.30386 | part | decay-based compression
2612.12939 | part | extrapolated pruning sensitivity
2610.36617 | part | spectral state allocation
2612.07603 | different | running versus resting state
2610.13778 | different | replay replaces stored state
2611.14246 | different | online state factorization
2610.19605 | part | mixed key precision
2609.07966 | part | prompt-level budget choice
2610.25431 | part | decoder cache search
2609.02029 | part | per-head retention
2610.14754 | part | state predicts KV eviction
2610.14754v2 | part | state predicts KV eviction
2609.24298 | part | KV bit-rank exchange
OpenReview:Ha1JYBbjAn | part | per-head KV pricing
2605.06675 | part | rate-distortion KV allocation
2610.05685 | part | precision versus token count
2611.10096 | part | coordinated KV precision
2612.22714 | part | query-weighted KV prices
2502.04420 | part | layer sensitivity search
2506.08018 | part | gradient-based KV widths
2512.19206 | part | query-aware KV widths
2606.24033 | part | rotary-aware KV allocation
2608.28911 | part | semantic KV widths
2608.05326 | part | reversible KV precision
2612.14202 | part | serving mixed KV policies
2611.35589 | part | Fisher-based rate allocation
2605.18475 | part | global bit allocation
2609.33923 | part | single-probe pricing
2602.22268 | different | weights and adapters
2611.07946 | different | classification rate-distortion
2208.11580 | part | calibrated discrete allocation
1901.06588 | different | accumulator precision scaling
2402.02750 | different | underlying KV codec

No full-text access failure among the five closest works.
```

# Claude: GO
```
VERDICT: GO — nobody has priced a state head's damage across both bits and write period from one pass, or run a joint state/KV cut queue during generation under a cap; how much accuracy you lose by using the shared (9/P)^0.5 law instead of measuring each period is unknown, so that is the first measurement. The cost of the period itself is measured: PACE Tab. 3, Qwen3.5-4B INT4, 76.7 / 84.1 / 86.0 at dP 1 / 8 / 32.

Closest works (full text opened):
- PACE, arXiv:2610.29545 (2026-10), https://arxiv.org/html/2610.29545v1. §3.2 Eq. 5:
  "E_h = e_h / (1 − a_h^{2dP})" … "A longer period lowers E_h". §5.3: the head
  ranking is "computed once per checkpoint on eight held-out windows". It shares a
  per-head error law in the period. It differs at step 1: the law depends on each
  head's decay, not a common exponent 0.5. Heads with small a_h barely change with P,
  which a shared exponent misprices. The period is fixed per configuration (dP=8),
  bits are 8/4, and nothing is decided online.
- GGA+PW, arXiv:2610.39931 (2026-10), https://arxiv.org/html/2610.39931v1. §4.2.3:
  "Gradients and candidate costs are used only for offline calibration". §6: "Our
  current evaluation mainly considers a fixed window configuration". Eq. 8 has no
  window term, and App. B.5 leaves KV out of the accounting. It shares the per-head
  bit pricing; it differs at the period axis, the KV queue and online choice.
- arXiv:2611.38968 (2026-11), https://arxiv.org/html/2611.38968v1. §4.5: "measuring
  ℒ on a grid of (bkv,bs) pairs and reading off the Pareto frontier". §4.1: "the
  state is quantized after every token". It shares the joint KV/state budget; it
  differs by being offline and uniform, with no period.
- ARKV, arXiv:2603.08727: online full / low-precision / evict under a cap, KV only
  (abstract only; full text not opened).

Ids from the files:
2610.29545 part (step 1: period law exists, decay-shaped, offline)
2610.39931 part (bit prices; fixed m=8, offline, no KV)
2611.38968 part (joint KV+state; static grid)
2505.18610v2 PM-KVQ part (progressive KV cuts during decode; no state)
2603.08727 ARKV part (online cuts under a cap; no state)
2611.29497 Gossamer part (utility controller under a cap; KV only; not opened)
2608.23599 Geodesia-KV part (one-way demotion; KV only)
2609.07966 MetaKV different (one choice at admission)
2603.06060 different (√n for stochastic rounding sums, not decaying RTN)
2611.01864 different (RTN errors correlate; no period law)
1901.06588 different (accumulator swamping)
2610.15709 different (rounding rule)

Is the need real: yes. Serving engines split state and KV pools statically
(SGLang --mamba-full-memory-ratio). The papers above freeze widths offline.
Nobody reallocates during a generation.

Strongest comparison: per-head bit pricing at fixed PW (GGA+PW = arm G), and
PACE's decay-based E_h used as the period price. The extrapolation also has to beat
pricing each period directly, at least at P in {1, 8, 32}.

Check on the law: PACE's averages fit roughly. INT4 losses vs FP (88.7) are 4.6
at dP=8 and 2.7 at dP=32, where (8/32)^0.5 predicts 2.3; INT6 halves, as predicted.
Per-head fit is untested.

Settings:
- Write queue 8 (PW): inherited from GGA+PW (m=8) and PACE (dP=8). PACE shows the
  period matters: INT4 +7.4 points from 1 to 8, +1.9 from 8 to 32.
- Exact window: PM-KVQ keeps the first token exact as well (from the notes on file,
  not reopened).
- Per-token state rounding (2611.38968) is the setting where its grid losses were
  measured. With PW they would differ, as the record already says.
- Others (W4 AWQ, items, sampling, Hadamard KIVI, metric): no published work found
  that sets them otherwise.

Not opened: Gossamer, the PM-KVQ full text, the ARKV body (abstract only).
QBitDelta / STEPQuant 2609.38169 / 2609.30950: seen only in a search listing.
The 2611.38968 PDF would not parse; I used its HTML version instead.
```

Sources:
- [PACE 2610.29545](https://arxiv.org/html/2610.29545v1)
- [GGA+PW 2610.39931](https://arxiv.org/html/2610.39931v1)
- [Joint KV/state 2611.38968](https://arxiv.org/html/2611.38968v1)
- [ARKV 2603.08727](https://arxiv.org/abs/2603.08727)
- [SGLang hybrid models blog](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)
- [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169)
- [Low-Bit Recurrent States 2609.30950](https://arxiv.org/pdf/2609.30950)

