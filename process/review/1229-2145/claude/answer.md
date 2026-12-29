# Research review 1229-2145

## Recommendation

**Stop waiting for the user's two answers. Run the one control at the user's open layer/head level that the content task has never had: X with its 64 KV units shuffled, with the state part untouched.** Alongside it, put a no-GPU byte table in front of the user in place of the two open questions.

**Why this, now**

- **A better head-level order has almost nothing left to win on the counters.**
  - At .60, X equals nothing cut (70.6 against 70.6, `grade269b.txt`).
  - At .50, X trails nothing cut by 7.3 points (63.3 against 70.6). Reach accounts for 2,056 of the 3,081 missing right lines (p130).
  - Every price holds the same 6,284 tokens (`price271b.txt`, every row), so no ordering can move reach.
  - What is left inside reach is 135 excess first errors in lines 261 to 375, of which a perfect choice of token blocks wins at most 81 (p131, `feas272.py`).
- **The state's ranking is credited; the KV's is not.** The shuffle arms (XP, XQ, S) permute state heads only. I found no arm in the log since 15:43, or in `plan.md`, that shuffles the KV units on a content task.
- **The KV is where the bytes and the content loss are.** State is 15 to 19 % of freed bytes (`price271b.txt`). A 2-bit KV costs 24 points at an 8-bit state, while an 8-bit state costs nothing (step 268, log 16:47).
- **The only prior is from the wrong instrument.** CHARTER §1.1 says "KV layout at fixed state is neutral (p22)", measured on items where right = ended.

**The test**

- **Arms:** X against X with KV units permuted, K among K and V among V, same widths, times and bytes. Same 100 counter texts, caps .50 and .60.
- **Reading:** `grade269b.py` as frozen: whole right, and new recall errors on matched accesses, over 32 lines back.
- **Most informative cap:** .60, because at .50 every KV unit ends at 2 bit whatever the order.
- **Cost:** about 2 GPU-h, four arms at 0.5 h, under 40 minutes of wall time. The shuffle code exists for the state.

**What each outcome changes**

| Outcome | Meaning | Next |
|---|---|---|
| X better, lower end > 0 on new recall errors | The KV price carries content | Split the gain by K against V and by layer. Test X's KV price against a plain layer order. A better score has its target on the KV side. |
| Level | At head level the KV is a byte count; only when and where in the text bytes are spent can matter | Take this and the byte table to the user. The token stage is then opened on evidence, as their own next stage. |

**The byte table (0 GPU-h, my arithmetic, to be recomputed from the ledger)**

From `sched179.py:15`, a 128-token block costs 1.114 MB at 4 bit and 0.590 MB at 2 bit. Lowering the state from 8 bit to its floor frees 7.6 MB (log 12-28 07:25), which is about 13 two-bit blocks or 1,650 tokens of reach, a constant.

| Class | State's freed bytes as share of uncompressed memory | Reach bonus as share of length |
|---|---|---|
| N4 | about 11 % | about 32 % |
| N8 | about 6 % | about 13 % |
| N16 | about 3 % | about 7 % |

The memory totals assume a 14.6 MB 8-bit state and an 8.4 MB window (RESEARCH.md Queue, 12-28 entries).

- This would explain why the joint lead is reach (c177) and why goal part (b) fails at N16 (RESEARCH.md Now).
- If it holds, the joint method's leverage beyond 8K is KV allocation by construction. That is the fact the user needs to rule on the token stage.

**Against continuing as is.** The current course is to wait (log 20:46), so nothing is learned. Both pending questions can be informed by runs that need no permission.

**Against the strongest alternative, the token-position ceiling.**
- It needs the user's word (goal_sources 12-27 19:31).
- Its own budget caps it at 81 errors of 5,040 accesses at .50, and at nothing at .60.
- The cheapest observation that could change this is the KV shuffle itself: a level result is the strongest argument for the token stage, and a win postpones it.

**Second unmeasured alternative, a published task.** The 19:48 search covered only LongProc's 8K tier. The 2K tier was not gated; reference gates cost about 0.3 GPU-h a task on Slurm. I opened the [LongProc abstract](https://arxiv.org/abs/2501.05414): it says open-weight models "typically falter on 2K-token tasks", so a pass is not likely. I would buy it only after the shuffle.

## Progress

**Six hours (15:45 to 21:45).** The first 2.5 hours were the most productive of the three days; the last three were idle.

- **Step 266 (belief tracking) dropped by its gate.** The uncompressed model is right on 33.4 % of steps (r3556).
- **Step 268 (interleaved counters) passed its gate.** The reference makes 2.80 recall slips a 100 lines (r3567). Three findings followed:
  - KV at 2 bit loses the model's own old output, more with distance: +7.8 [6.1, 9.8] a 100 beyond 32 lines.
  - An 8-bit state loses nothing.
  - The forgetting recipe costs 21.2 points and ends less often (52 against 97 %, r3572).
- **Steps 269, 269b, 269c: the first allocation gain on content.**
  - X beats all four PM-KVQ forms at .50 and .60: +11.1 [8.7, 13.4] and +7.7 [5.1, 10.6] against the best.
  - It makes fewer new recall errors against all four.
  - With state heads shuffled it collapses: −25.9 and −36.8 at caps .639 and .55 (r3581, r3582).
- **Step 270 (LongProc countdown 8K) dropped.** Reference accuracy is 33 % (r3583).
- **Step 271 (need weight) set aside in an hour.** It moves the state share by 0.35 points (p131). The price code is now 4.7 times faster (r3608).
- **18:46 on:** all gs14 cards free, waiting on the user (log 19:48, 20:46).

**What the last chosen direction established.** D1's test ran and came out positive, the first in three days: X − N on content, with missing lines equal and no gain by ending (log 16:51).
- **Left open:** one self-made task, one model, one sample a text.
- **Never tested:** D2's equal-byte state against KV exchange, which was chosen at 15:50.

**Three days.** The instrument was the root cause (right = ended). Within 90 minutes of a content instrument, five questions closed.

**Root cause of the present stall.** The problem as posed at head level has become too small. The band where order can matter lies between .60, where X loses nothing, and .50, where the floor fixes reach. The project still looked for a better order of state heads inside that band. The quantities that set the band, KV bytes and the 2-bit KV's far reads, stayed unexamined.

## Lost time, with cause

- **The exchange test chosen at 15:50 was never run; a new score was built first.** The choice said "no new score before an exchange that wins is seen", yet step 271 followed at 17:13 and cost about 4 GPU-h (log 17:47).
  - As run, 271b also carried squared weights, a different score from the one intended (p130).
  - Cause: the decision's `test` field held only D1's test, and `plan.md` got no row for D2's.
  - Change: each chosen piece gets its own row in `plan.md`.
- **Three idle hours on eight cards (18:46 to 21:45).** An empty card is no fault, but the cause is fixable: both next steps were gated on the user, and no ungated control was sought. Change: when a step waits for the user, the plan names the best ungated control at the current level.
- **Arms sent before the reference gate (step 266, and 267 sent at once).** About ten runs went on a task dropped 16 minutes later (r3557 to r3566). This was corrected at step 268; nothing more is needed.
- **Caps .55 and .639 were re-run at the settled caps** (r3575 to r3582, then 269b). The user caught it; `mk` files should take caps only from the settled list.

## Uncertainties

- The byte table is my arithmetic from constants in `sched179.py` and two log lines; I did not run the ledger.
- I searched only the log since 15:43 and `plan.md` for a KV shuffle; an older one may exist.
- The counters are the project's own task, so the outcome of the shuffle may not transfer.
- I did not verify that every LongProc task has a 2K tier; `p3_tasks.md` lists it for three.
- I ran no code and wrote nothing.

```review
direction: {next: "Run X against X with its 64 KV units shuffled (K among K, V among V; same widths, times, bytes; state part untouched) on the 100 counter texts at .50 and .60, and compute the no-GPU ledger table of the state's byte leverage at N4, N8, N16; bring both to the user in place of the two open questions", why: "A better head-level order has at most about 2 points left on the counters (X = nothing cut at .60; at .50 two thirds of the loss is reach, identical for every price); KV is over 80 % of freed bytes and carries the content loss, yet only the state's ranking has a shuffle control; the result either gives the score search a KV target or opens the token stage on evidence", evidence: "grade269b.txt (X 63.3 / 70.6, nothing cut 70.6); price271b.txt (holds 6284 in every row, state share 15 to 19 %); p130 (2,056 of 3,081 missing lines beyond reach); p131 and feas272.py (at most 81 of 135 late errors); log 16:47 (KV 2 bit +7.8 [6.1, 9.8] far, 8-bit state loses nothing); r3581, r3582 (state shuffle only); sched179.py:15 (block 1.114 / 0.590 MB); log 12-28 07:25 (state frees 7.6 MB)", test: "X - X(KV shuffled) on new recall errors at matched accesses and whole right, grade269b.py as frozen, caps .60 (decisive) and .50", cost: "about 2 GPU-h, under 40 min wall; 0 GPU-h for the ledger table", decide: "if X is better with lower end > 0 on new recall errors then split the gain by K against V and by layer and test X's KV price against a plain layer order; otherwise tell the user that KV at head level is a byte count and ask to open the token stage with the ledger table and the feas272 budget"}
blockers: []
```
