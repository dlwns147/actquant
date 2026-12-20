1. **Add published Weyl as a paired reference.** The proposed quad and nearest comparisons cannot isolate the effect of subtraction. E-0175 already ran non-subtractive Weyl on the same parent manifests and seed. Extract those 350 rows and report `weylsd − weyl` alongside `weylsd − quad`. Published Weyl beat nearest by 2.66 pp on ZebraLogic, so nearest is an imperfect substitute. (`step.md`, `experiments/E-0175/report.md`, `experiments/E-0175/code/mkqueue175.py`)

2. **Verify that subtraction is the only implementation change.** Reuse DM=5's exact encoder and phase computation, changing only reconstruction. The proposed encoder is algebraically equivalent to the published encoder, but FP32 operation order differs. Check encoded-index equality on identical inputs before testing recurrent divergence. (`step.md`, `experiments/E-0175/code/dithlib170.py:53–94`)

3. **Check the replay provenance.** The retained E-0170 replay driver contains only `rtn`, `quad`, and `iid`. Its non-quad dither branch defaults to iid, so simply adding `weylsd` to `ARMS` would silently test the wrong phase. Locate the cited divergent Weyl measurement and explicitly implement the published phase in replay. (`experiments/E-0170/code/dith170.py:10,35`, `step.md`)

4. **Specify what changes the next step.** The experiment directly answers the user's subtraction request. A substantial paired improvement over published Weyl that closes the quad gap would challenge the phase explanation. Failure would support retaining quad, without establishing the proposed drift mechanism. Fixed HX1017 widths do not establish progress on G-80's width model. (`step.md`, `experiments/E-0180/log.md`, `CHARTER.md:18`, `process/goal_sources.md`, G-80 and G-107)

5. **Correct the nearest-reference fallback.** E-0173 inherited nearest from E-0169 p4. If comparability fails, rerunning only quad leaves the frozen prediction against nearest untested. Verify nearest independently or omit that claim. E-0178 also supplies a fresh HX1017 quad reference for the exact MATH subset. (`experiments/E-0173/code/analysis173.py:1`, `experiments/E-0178/code/mkpoc178.py:1–15`, `step.md`)

```text
points: [
  Include paired published Weyl to isolate subtraction.
  Preserve DM=5 encoding and verify index equality.
  Verify replay provenance and explicitly dispatch the Weyl phase.
  Define the decision consequence and limit the G-80 claim.
  Validate nearest independently and reuse E-0178 quad where comparable.
]
would_start: yes after adding matched published Weyl as the primary subtraction control
```