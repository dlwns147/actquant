# E-0159: can the 7 MB state plans run packed at one measured peak, and is their contest affordable?

status: p1 done; stop rule 2 hit (packed and scored codec differ on identical input after one repair). No accuracy run. Details: `results/probes/p1.md`.

## p1 (plan step 1219-0945-G_80 S1)

- **Ledger.** Six plans (P52DB7, a, b, c, d, G7) are exactly 6,998,368 B; P73HX1017 is 6,997,856 B (512 B lower; its hybrid greedy stops with slack below the cheapest single upgrade, 1,280 B). The 3-bit class stores 8 codes in 3 bytes, as the ledger prices it, so stop rule 1 is not hit. G7 (E-0136, calib118) and the calib152 rule plan differ in 0 heads.
- **Width 3 packed.** Added in a copy of the E-0126 engine (`code/w3/`). K3DB7 and K3d ran with 69 and 163 three-bit heads, 0 fallbacks.
- **Parity (7 plans, 4 real items, 24 layers, 2,048 steps).** The whole-tile prompt-end encode equals the scored codec for every width (init_state and tile_ini: 0 unequal). The packed decode step does not: the same pre-encode tile through the scored codec differs in 0.0082 % of 3-bit values (0.011–0.019 % for 4/6/8-bit, 0.012 % for 2-bit), and one-step resync codes differ in about 1 % (2-bit), 0.0085 % (3-bit), 0.0038 % (4-bit), 0.4 % (6-bit), 0.0009 % (8-bit). First mismatch: the `_sts` encode on a tile that the whole-tile packed encoder reproduces exactly. One repair (single-tile kernel, 8 warps) changed nothing; fqfd, dep, dx, nofd all show the same mismatch. All seven plans are blocked. Plans b and d carry an extra outlier at 3/4/6-bit (b: layers 0–7 and 20–23).
- **Peak.** Torch peak is identical across the seven plans (9.96 / 10.14 GiB at B=1; 23.05 / 44.38 GiB at B=120, T = 2,048 / 16,384). Device peak differs by at most 0.008 GiB at B=1 and 0.52 GiB at B=120. One common cap holds. Per-sequence marginal device peak (123.6 MB at 2K, 314 MB at 16K) is above the engine's own arena (32.8 MB, about 128 MB); the excess is unexplained.
- **Throughput.** DB7 5,912 / 5,918 (cold-start windows) and 6,549 / 6,429 (warm) tok/s; HX1017 5,764 / 5,757 and 6,537 / 6,240. Gap to 6,000: −1.4 % / −4.0 % cold, +8.2 % / +6.5 % warm.
- **S2 cost and precision (proxy variances).** At 480 items and 8 seeds the simultaneous half-width on MATH is 2.05 to 2.92 points and the power is 0.83 (a-b +4) and 0.88 (c-HX1017 +3). Cheapest MATH design resolving both targets: n = 960, s = 3, 26.9 GPU-h (MATH only); with ZebraLogic and RULER-hard 67.4 GPU-h, above 64. 1,078 MATH items are unused; no ZebraLogic grid of 4–6 per dimension is unused.
- GPU time: about 5.3 GPU-h of finished jobs (`jobs.jsonl`); the budget was 12.

Limitations: variances are proxies; b/d outlier localised to layers, not heads; throughput start-up cause inferred; d not timed.
