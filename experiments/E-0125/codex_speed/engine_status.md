1598:## exec_22 (2026-12-13): engine98x = engine98u + exec_21's class kernel (`cls1`). State arms gain **+19–21 %** (K2S5 at 512 rows: 3,781 → 4,580 tok/s; K3S5: 3,700 → 4,486; S5 at 416: 3,642 → 4,332), but they are **still below the KV arms** (K2 6,253, K 5,696, R 5,685). D-081: (a) codes_differ 0, but the PW queue's fp8 scales differ from v4's on ~1 % of live queue values; (b) K2S5 top-1 **97.99 % B8 (2 of 8,192 steps short of 98 %)** / 98.24 % mix; (c) 8K MATH smoke within engine98u's spread. **Not accepted yet.** The S5 600-s window, S5 / K3S5 acceptance, the NW 2 oracle and the engine98u op tables are still running
1599-status (exec_22): **running** (E-0098-x22-acc2, -xs5, -prof2 on gs15; see Hand-over). Code hash `1c22777a1b9e4554` (sha256 of engine98x.py + t98x.py + run98x.py + accept22.sh + x22.sh + q22.sh + bench22.py + score22.py, first 16 hex). New files only; nothing that other code imports was edited (gdn98x.py is imported as is). No production rows.
1600-
1601-### Read first
1602-1. **engine98x** (code/engine98x.py) imports engine98u, then replaces `FastStoreK._fused` for PW state rows (S5 / K3S5 / K2S5, KER 4):
1603-   - Per layer, heads are grouped by bit width. The class head lists are built from `Layout.bits` at build time, so the step has no host sync.
1604-   - Pass 1 launches `gdn98x._p1x` once per class with b as a constexpr. 2-bit heads encode in place (`ONE`).
1605-   - Pass 2 launches `_p2x` once per class. For 2-bit heads it only shifts the queue.
1606-   - S3 / Sb rows and the KV arms fall through to engine98u unchanged (Sb uses `_gdn1b` and was never on the codec kernel, so it is not affected).
1607-   - Switches: `E98X=0` gives engine98u exactly; `E98X_ONE=0` gives `cls`; `E98X_NW` (default 4).
1608-   - Stored layout is unchanged.
1609-2. **Throughput** (item 3). bench98t workload: 512 MATH items, cap 16,384, **600-s window**, one gs15 RTX PRO 6000 per run, largest MF that fits (`python code/bench22.py results/exec_22/gs15/bench results/exec_19/gs15/bench/u`).
1610-   - At MF 512 the pool empties at once and live rows drain, so the comparable number is the first 3 intervals with ≥ 95 % of the slice live. The 600-s window rate also includes the one-at-a-time prefill, which takes 100 s for state arms and 33 s for KV arms.
