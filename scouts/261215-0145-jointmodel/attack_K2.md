The rival can produce the reversal on these units. A history that is simply worse leaves more reasoning still to do, and the receiver ordering at a fixed cap already depends on how much generation is left. No trajectory-specific representation is needed.

**The case.** Take the frozen direction where the state-heavy receiver wins after the state-heavy writer (d1 > 0) and loses after the KV-heavy writer (d2 < 0).

1. **Different blocks, generic cause.** A compressed-state writer mostly damages termination (E-0064; E-0100 "almost all through unfinished thinking"). So, as an illustration, 60% of its blocks still need more than 8K tokens after the block. The fp32-state writer's blocks stay A0-like, and 70% close within 4K. This is the rival's "one writer gives the better history" account.
2. **The ordering flips with remaining length.**
   - At one cap (160 MB), compressed state minus fp32 state (SPK − PK) is +2.2 in the 2–4K bin and −4.4 in the 8–12K bin (E-0118 p1, line 11).
   - Outside a fixed cap the gap is wider: K3S5 scores 0.94–0.96 below 8K but 0.66 at 8–16K, while KV4 + fp32 holds 0.85 (E-0108, line 21).
   - The best cell changes with the length a budget allows (E-0108 re-read, line 20).
3. **Resulting numbers.**
   - After the fp32-state (state-heavy) writer, with short remainders: state-heavy receiver 72%, KV-heavy receiver 79%.
   - After the KV-heavy writer, with long remainders: state-heavy receiver 61%, KV-heavy receiver 52%.
   - That gives d2 = +9 and −d1 = +7, so min(−d1, d2) = +7. Both lower bounds can clear +5, since the half-width is about 4.3 at n = 556.

The magnitudes are illustrative. The measured equal-cap bin gaps are ±2–4 pt, but they cross zero at the right boundary.

**Which clause fails.** Every byte and path check passes. Each clause of the WIN rule fires, yet the cause is a model indexed only by the remaining horizon, which the candidate's "cap, length and current codec" rule does not include. That model would make the same choice for any block with the same expected remainder.

**Repair.** Match or stratify on the A0-referenced remaining length at the block end (or distance to `</think>`). Require the reversal within remaining-length strata.

```attack
The rival produces the reversal through remaining generation length, without any trajectory-specific representation. Generic damage: a compressed-state writer mainly impairs termination (E-0064; E-0100 "almost all through unfinished thinking"), so its blocks leave long remainders (illustrative: 60% need >8K more tokens), while fp32-state-writer blocks stay A0-like (70% close within 4K). The receiver ordering already flips with remaining length at a fixed cap: at 160 MB, SPK − PK (compressed vs fp32 state) is +2.2 in the 2-4K bin and −4.4 at 8-12K (E-0118 p1, line 11). Outside a cap: K3S5 0.94-0.96 below 8K vs 0.66 at 8-16K, while KV4+fp32 holds 0.85 (E-0108, line 21); the best cell changes with the length a budget permits (line 20). Resulting illustrative numbers: after the fp32-state writer (short remainders), state-heavy receiver 72% vs KV-heavy 79% (d1 = −7); after the KV-heavy writer (long remainders), 61% vs 52% (d2 = +9). min(−d1, d2) = +7, so both lower bounds can exceed +5 at n = 556 (half-width ~4.3). Measured equal-cap bin gaps are only ±2-4 pt; the magnitudes are illustrative, but the sign crossing is measured. Byte/path checks pass and every WIN clause fires, yet the cause is a horizon-indexed model (expected remaining tokens), which the candidate's "cap, length and current codec" decision rule omits and which would choose the same for any history with the same remainder. Repair: match or stratify on A0-referenced remaining length (or distance to </think>) at the block end, and require the reversal within strata.
```
