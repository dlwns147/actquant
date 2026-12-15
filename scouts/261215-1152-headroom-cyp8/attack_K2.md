**Strongest omitted recipe: PACE (arXiv:2610.29545), the periodic-rounding state codec with an INT8 buffer. Its code is the StateQuant repo.**

- **Why it is eligible.** `process/frontier.md` rank 3 has PACE on Qwen3.5-4B. At 6.44 bits per state value, PACE-4/8 scores 62.6 on MATH-500 against 58.2 for DAMP INT4. At 5.03 bits, PACE-4 averages 79.6 against 75.2 for Q-Mamba DSQ. This is the same model and the same long-output MATH metric the D1 goal uses.
- **Why the candidate leaves it out.** The K2 candidate says S20/S30 is "head-mixed… chosen once by the measured unit costs". It compares only against KIVI, GGA+PW and PM-KVQ. S20/S30 are the only state codecs in the cell search. PACE is neither a baseline nor a candidate cell. GGA+PW is the only state-codec baseline.
- **Outcome in which it would be selected.** The `areas.md` observation says S20 beats fp32 state at 96 MB only through freed pool bytes. If PACE-4 matches or beats S30 accuracy at equal or fewer resident bytes per request, it would win the 96 MB cell. The same holds if its periodic rounding fixes the fresh-item instability of S20, where the dev +3 pt lead did not replicate. Then "best search-picked static cell − best baseline" would be measured against a cell that was not the best available.

**Uncharged cost, which affects both sides.** The 96/128/160 MB accounting does not say what it charges for:
1. PACE's INT8 buffer and kernel scratch (the frontier file says its Appendix F separates nominal width, resident bits and scratch). GGA's pure-write window is charged.
2. The head-mixed S20/S30 layout: per-head scale metadata, and any transient while LS20 switches from fp32 to S20.

If PACE's buffer is charged and S20/S30's scratch is not, the comparison is lopsided.

**A second candidate I rank lower: the shared-basis state in Plane (arXiv:2612.02307).** It reports 7.61 MiB resident state against about 50.33 MB of fp32 state per request. That would free the most pool bytes. It is ineligible for now: its code is unverified, and it was tested with a 4K prompt and a 128-token answer cap, so it has no long-output evidence.

```attack
Strongest omitted eligible recipe: PACE (arXiv:2610.29545; Qwen3.5-4B; 62.6 vs 58.2 MATH-500 at 6.44 bits; code in StateQuant), a periodic-rounding state codec with INT8 buffer. The K2 cell search holds only S20/S30 as state codecs and compares only against KIVI, GGA+PW and PM-KVQ. PACE is neither a candidate cell nor a baseline. Outcome under which it is selected: PACE-4 matches or beats S30 MATH accuracy at equal or fewer resident bytes per request at 96 MB. S20 beats fp32 only through freed pool bytes (areas.md), and PACE would fix the fresh-item instability of S20. Uncharged cost: PACE's INT8 buffer and kernel scratch (frontier.md, PACE Appendix F) and the head-mixed S20/S30 scale metadata and LS20 switch transient are not stated as charged at 96/128/160 MB. If one side's scratch is charged and the other's is not, the +3 pt WIN margin is not comparable. Lower-ranked: Plane shared-basis state (arXiv:2612.02307; 7.61 MiB vs ~50 MB fp32 state), ineligible for now because its code is unverified and it was tested only at a 4K prompt with a 128-token answer cap.
```
