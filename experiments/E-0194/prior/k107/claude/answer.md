I found no published paper that folds the state's rounding residual into the pending writes, so my verdict is GO. How much the fold recovers has never been measured.

```
VERDICT: GO — no published codec puts the state's rounding residual into the FP8 queue of pending writes. Full error feedback is known to help a lot: at 4-bit state, GSM8K goes from .045 to .345, and at 6-bit from .105 to .560 (arXiv:2611.38968 §6.6). But it costs 16 bits a value on top of the state. How much of that gain a fold onto a write's right vector keeps at unchanged bytes has never been measured (size unknown), so that is the first measurement.

Steps: (1) round the state; (2) project the residual onto a queued write's right vector and add it to that write's left vector before its FP8 coding; (3) the correction travels with the write's transition and comes back when the write is merged; (4) price each head's lower widths on this corrected code.

Closest works (full text opened as HTML):
- GGA+PW, arXiv:2610.39931 (2026-10), §4.3.2: "The merged old state is then quantized, and the current new write is added to the queue." Eq. 19 does not keep the residual. App. A: PW "changes ... the location at which errors are injected." Shares the queue and the codec; differs at step 2. App. B.3 calibrates on "a PW reference trajectory", with FP32 history, not with a correction (step 4).
- Joint KV/state, arXiv:2611.38968 (2026-11), §4.3: needs "one full-precision residual buffer per layer", 16|S| bits, about 25 MB per request on 4B. Left out of its memory tables. Same aim at step 2, but a dense buffer, with no projection and no queue.
- LeapQuant, arXiv:2609.38166 (2026-09), §3.3: the residual R_p = S_p − K̃Ũᵀ is quantized and the "compensator tokens" (rank-one records of part of the state) are refit at each boundary. Shares rank-one records beside a quantized state. Differs: it does not fold the residual into the buffered writes, and it requantizes every 16 tokens.
- BDR+LRB, arXiv:2610.15709 (2026-10), §3.1–3.2: keeps a key/value bypass; BDR "requires no additional storage". The rounding error is kept nowhere. Part match at step 1 only.

Ids from the files:
2610.39931 part (step 2) | 2611.38968 part (step 2: dense buffer) | 2610.15709 part (step 2) | 2609.38166 part (step 2) | 2610.29545 PACE part (buffer; listing only) | CarryKernel part (dense INT8 residual; listing only) | 2610.18139 part (sigma-delta for weights; listing only) | 2610.16020 part (compensation, weights; listing only) | 2609.30950 different (step 1, diagnosis) | 2611.01864 different (diagnosis) | 2612.29580, 2611.12127, 2604.12374, 2606.15007 different (SR/fp32 instead) | 2612.28739 FastRebase different (step 2; not opened) | 2612.02307 different | 2609.38169, 2608.27513 different (step 4 only).

Need: real. Serving a hybrid under a memory cap, people today use GGA+PW with no feedback, or full error feedback with a residual that goes uncharged, or SR/fp32 for the slowest heads. An 8-bit state without feedback falls from .600 to .345 on GSM8K (2611.38968).

Strongest comparator: GGA+PW-S8 at equal packed bytes. Second, 2611.38968 error feedback with its residual charged at the cap (so a lower state width).

Settings:
- State codec / PW: inherited from 2610.39931 (m=8). The paper "mainly considers a fixed window configuration" (§6). Window length vs. correction reach is untested.
- Pricing under the correction: GGA's own calibration uses FP32 history plus PW, not the corrected code (App. B.3). Effect size unknown.
- Clip .5 and lambda .05: inherited from nowhere in print; OPEN.
- Error feedback in arm S: left out. 2611.38968 shows it changes 6-bit by +45.5 points, so it matters if its residual is charged.
- KV groups of 128: KIVI Table 5 shows 32→128 costs 3.48 GSM8K points (from the files' note, not reopened).
- Other settings: no published work sets them otherwise.

Seen only in listings: PACE, CarryKernel, 2610.18139, 2610.16020, FastRebase. The PDFs of 2610.39931, 2611.38968 and 2610.15709 would not open; I read their HTML versions.
```

Sources:
- [GGA+PW, arXiv:2610.39931](https://arxiv.org/html/2610.39931)
- [Joint KV/state quantization, arXiv:2611.38968](https://arxiv.org/html/2611.38968)
- [BDR+LRB, arXiv:2610.15709](https://arxiv.org/html/2610.15709)
- [LeapQuant, arXiv:2609.38166](https://arxiv.org/html/2609.38166)
- [PACE, arXiv:2610.29545](https://arxiv.org/pdf/2610.29545)
- [Low-Bit Recurrent States, arXiv:2609.30950](https://arxiv.org/pdf/2609.30950)
