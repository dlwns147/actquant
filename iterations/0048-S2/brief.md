**What changed.** We replaced our main new problem. Instead of "error ordering depends on the input type", the top problem is now whether the knapsack's lead on synthetic lookup prompts is real or just a difference in how the answer begins.

**Question.** After two metric tests missed their predictions, which new gaps deserve a thread, and what can the existing results already answer?

**Result.** Three items. First, on 99 synthetic lookup prompts (4 orders each), nearly all of the knapsack's first-token accuracy lead at the two target budgets (about 63 and 50 more correct first tokens out of 396) is the knapsack giving the answer directly while the J-search pick `s0le` opens with the word "The". We only saved the first token, so we do not know whether those answers recover. Second, the grid baseline exceeds its memory cap at all ten budgets, at the two targets by about 0.025 GiB (0.4 to 0.5 percent). That is probably the old 0.5 percent tolerance, so the grid must be re-picked under an exact cap before the final test. Third, the earlier "fidelity ordering flips with input type" idea is withdrawn, because the flip appears only in the lookup half of the synthetic prompts.

**Why we think so.** The readout gap rests on a saved audited run (E-0012, the shuffle-agreement probe), and I verified the net counts by arithmetic. The preamble split and the grid recount are reviewer-reported and I could not re-run them. The first-token versus written-answer mismatch is reported in a verified paper for multiple-choice tasks only.

**What would prove it wrong.** If complete answers recover, the paired difference shrinks to under half the first-token difference, or its interval includes zero. If the grid is within cap under the selection-time accounting, the cap problem disappears.

**Disagreements.** The reviewer wanted a new GPU probe at 4.548 GiB on retrieval mechanisms. I declined it because that budget is not a target and the audited retrieval contribution at the targets is tiny.

**Next.** Replay the lookup prompts with full decoding, about 2 to 4 GPU-hours, and recompute the grid under an exact cap on CPU.

_Written by claude, checked by codex — not approved by the review (codex); read with care._
