**Answer: none.**

**(1) What I accept from Codex and what I withdraw**

I accept Codex's point that nothing on file puts a ceiling on a better allocation or coding. The strongest open lead is the one Codex names: a more exact state giving fewer right answers. On Qwen3.5-4B at .50 and 8K, coding once in 9 writes has a lower distribution error (D −2.05 [−2.43, −1.68]). Yet it gets 7.25 [−11.8, −2.5] fewer right answers than coding every write, at the same state bytes, the same KV cuts and the same wall.

I withdraw three claims:
- **"No step in contribution 1 or 2 can earn 3 points."** Plans of equal reach differ by +4.5 [1.4, 7.6] (method against KV price x 4), +3.8 [1.0, 6.6] (method against KV heads permuted) and −7.25 (once in 9 against every write). Each upper end is 3 or more, so my own kill rule says the line stays open.
- **The 1.6-point ceiling for scoring.** It was taken from pairs where both texts ended, and that set is selected.
- **"Closeness fits every number."** It does not. The gaps come from which texts end before the wall, and the ending part of D (the binary KL of `</think>`) is about 0 in every pair, so D cannot see them.

**(2) The step we would both sign: none**

The crossover cannot beat both unswitched schedules. It could only localise the gap, and the files already do that.
- **The first cut comes almost at the start.** 97.5 % (every write) and 98 % (once in 9) of items are still open there. Before the cut the two rules are level: −0.1 [−1.4, 1.1]. So each switched schedule is in effect one of the unswitched arms.
- **"Every write, then once in 9"** is forecast at −5.6 [−9.7, −1.5] against every write. That is the once-in-9 result again, and it puts the loss in the later writes.
- **"Once in 9, then every write"** is in effect the every-write arm, about 62.0.
- **No forecast above 62.0 exists for either switch.** A method needs 62.0 + 3. The cheaper test (about 4 runs, 2–4 GPU-h, plus an engine change) would still only explain the gap, and the user objects to analyses that lead nowhere.

**May be told to the user as settled:**
- At .50 and 8K, plans of equal reach differ in right answers by more than 3 points, all of it through which texts end before the wall.
- The more exact coding loses 7.25 points at 8K. Among texts both schedules ended, the difference is +0.68 [−0.3, 1.8], and the loss comes from later writes, not early ones (the −5.6 forecast). At 4K the forecast is +0.2.
- The trade-off: once in 9 keeps more content (+3.5 counter lines) but gives fewer right answers. The closeness score prices the content and not the ending.

**May not be told as settled:**
- That the ending effect holds generally over long outputs. It rests on one model and one pair at 8K, and the 4K forecast is +0.2.
- Why rounding on every write makes texts end sooner.
- That any coding schedule beats every write.
- Falcon's stochastic-rounding gain: +1.98 [−0.10, 4.12].
- The GGA head-order reversal: with new draws at 8K it is +2.2 [−1.0, 5.4].

**Where the work should turn.** The user credits endings only if the effect holds over long outputs and its trade-off is shown. So the next question inside contributions 1 and 2 is whether the ending gap between once in 9 and every write holds on runs already on file: 16K, KOR logic and Falcon. Count right answers within the shorter arm's wall next to the counter lines. Only if it holds should a score (contribution 1) or a coding rule (contribution 2) get a term for how long a plan's text runs before it ends. That term must not be built from accuracy, and it should go to joint review before anything is built.

**(3) Bar, cost and outcomes**

The bar for reopening the crossover is a forecast from files, for any switch point, at least 3 points above every write (62.0). The cost now is 0 GPU-h. If such a forecast turns up, the crossover is run at that point, in its smallest form (the two switched arms, 200 items x 2 seeds). If none does, coding-schedule work stays on every write and the ending question above leads.

```
STEP: none. The first-cut crossover cannot beat both unswitched arms: 97.5–98 % are still open at the cut, the pre-cut gap is -0.1 [-1.4, 1.1], the forecast switch is -5.6 [-9.7, -1.5], and no forecast exceeds every write (62.0).
METHOD IF IT PASSES: none now. Only if the ending gap holds on existing 16K / KOR / Falcon files, with its counter trade-off shown, add a term for a plan's text length to the score (contribution 1) or the coding rule (contribution 2); review jointly first.
BAR: reopen the crossover only if a forecast from files reaches every write + 3 (≥ 65.0) at some switch point.
COST: 0 GPU-h now; the crossover would be about 4 runs, 2–4 GPU-h, plus an engine change.
WITHDRAWN: Claude's "no step can earn 3 points" (equal-reach +4.5 [1.4, 7.6], +3.8 [1.0, 6.6], -7.25 [-11.8, -2.5]); the 1.6 ceiling taken from both-ended pairs; "closeness fits every number" (ending part of D ≈ 0 while answers move by 7.25).
```
