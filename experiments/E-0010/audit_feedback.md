# Blocking issues from audit round 1

- In experiment/code/figs.py line 26, the plotting loop skips the frequency-vector-only and whole-word packing curves for s0le. The resulting four-accounting comparison hides a baseline eligibility change at 5.762 GiB, where whole-word packing puts s0le 5,296,603 bytes above the cap. Plot all four accountings for both arms, preferably in aligned panels, regenerate the figure, and identify the shared cap violation in its caption. [OBS:experiment/code/figs.py] [OBS:experiment/results/full/memory.csv]
