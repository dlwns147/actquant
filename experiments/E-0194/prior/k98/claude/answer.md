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
