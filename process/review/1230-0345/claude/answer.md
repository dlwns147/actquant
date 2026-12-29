# Research review 1230-0345

## Recommendation

**Judge kept key rows by answers at equal cap, not by summed KL to the common end.** Run the row queue against X on the counters at .50 and on MATH N4 .50, whatever step 288's KL ratio says, unless the texts visibly break. In the same message, ask the user whether a state form below 2 bit may enter the menu.

**Why this is the best next step**

- **The project's own records say order is at its ceiling and reach is the remaining lever.**
  - Step 257 (log 12-29 11:56) found that every order ends at the same token under a cap. It named what is left as "reach below all-2-bit".
  - Steps 273 and 275 found no room in which unit goes down or when (log 22:23, 00:15).
  - All three i6 answers agreed (log 00:20). The Claude answer puts the slope at about 2.0 points per MB at 4K and 0.9 at 8K (`ideas/i6/claude/answer.md`).
- **Kept rows are the first idea in three days that moves that wall.**
  - In one cut on 20 fresh texts, bits plus rows gave .31 [.27, .34] of the KL of X's end widths at equal ledger bytes (step 286, `read286.txt`).
  - In the real gradual queue the row arm reached 589 tokens further at N4 .50 (`read285.txt`).
- **The stop rule measures the quantity the records say hardly moves accuracy.**
  - Step 285 was closed on a KL ratio of 1.40 with "NO answers are run" (log 03:24).
  - Step 288 repeats the rule: "DEAD or between = kept rows end here" (`mk288.py:4-5`).
  - Yet step 257 shows that nearly all of X's damage before the wall is worth +1.5 / +3.2 / −3.2 points, with no interval above 0.
  - My arithmetic: 589 tokens is about 2.7 MB of 2-bit KV, or roughly +5 points at N4 by the i6 slope. A 1.4 times KL before the wall plausibly costs less than that.
  - So even the "dead" queue of step 285 may be a net gain in right answers. Nobody has measured it.
- **The counters are the sharpest place to look.** At .50, 2,056 of X's 3,081 missing right lines lie beyond reach (p130). X holds 6,285 of about 7,031 tokens.

**The test**

- **Arms:** X on file against the row queue P of step 288, or K of step 285 if P is not better in KL.
- **Tasks:** 100 counter texts at .50 graded by `grade269b.py` as frozen, and MATH N4 .50.
- **Charges:** P pays page bytes. X's cap is lowered by the 1.84 MiB a text that p137 found.
- **Cost:** about 0.45 GPU-h per counters arm (r3584) and about 0.6 GPU-h per N4 arm (r3668), so roughly 2 GPU-h in all.

| Outcome | Meaning | Next |
|---|---|---|
| P beats X in lines right or accuracy, lower end above 0 | The floor lever is real | Run the owed rivals (PM-KVQ on a fixed state with rows chosen offline, 2612.12939 or SPARE, per k84 and k85). Then build the real packed row store. |
| P level or worse while reaching further | Row damage past the wall cancels the reach | Close rows with an accuracy number, not a proxy. Move to 9B. |

**Against continuing as is.** The current course lets a KL gate decide. Three days of records (right = ended, step 257, step 243) show fixed-text KL does not carry the verdict in this setting. A third price would be the next purchase on the same proxy.

**Strongest unmeasured alternative: the same idea on the KV side.**
- Dropping key channels or rank per KV head's K or V stays inside the user's unit and involves no token position.
- KV is over 80 % of freed bytes and grows with length. The state's reach bonus is constant: +38 / 16 / 8 % at N4 / N8 / N16 (log 21:56).
- So a KV floor below 2 bit is the only head-level lever that scales to N16, where goal part (b) fails (RESEARCH.md Now).
- I found no test of it as a queue action in the log. Priors k84 and k85 list ThinK and KV-COBRA only as published neighbours.
- Cheapest observation: a no-GPU ledger of tokens gained at N4 / N8 / N16 if the cheapest K heads keep 75 % of channels, then one direct-cut KL as in step 286, about 1 GPU-h.
- It breaks "KV 2, 3, 4 only" and the one-KV-code rule, so it needs the user's word. Ask it together with the rows question.

## Progress

**Six hours (21:45 to 03:45).** All three directions of the last review were run within 40 minutes, then the work moved to a new lever.

- **Step 273 (r3609 to r3613): no room in the exchange rate.**
  - KV price x 4 and x 8 lost 2.9 and 5.0 points of lines right.
  - x .25 was level.
  - The KV shuffle cost 2.6 points at .60.
- **Step 274 A (r3616 to r3623): no better handful of late KV units carries over to other texts.** K at 3 bit protects more than V, which X already does.
- **Step 275 (r3626 to r3641): prices at a lowered KV base give the same queue.** Spearman .98; held-out gain at most 1.5 %.
- **Step 276 a to d: the measured-peak deliverable is nearly met.**
  - The old engine put X 5 GiB above the rivals at equal ledger.
  - After the pool and repairs: X 14.62 GiB against 14.45 to 14.57 for the rivals (r3699 to r3704).
  - Left: 1.2 to 1.84 MiB a text, and X runs 2.2 times slower (6.4 against 14.1 steps a second).
- **Steps 277 to 287: the state below 2 bit.**
  - Head removal is dead (step 278).
  - Turned coordinates round badly (steps 280, 281).
  - Dropping key rows is alive in one cut (steps 284, 286) but dead in the gradual queue at the ratio price (step 285).
  - Direct prices now reproduce that loss (step 287, `back287.py`).
  - Step 288 was sent at 03:42 and is unread.

**What the last chosen direction established.** Order and exchange at head level are closed on the counters, with frozen rules. Left open: a lowered state base, effects beyond first order, and one own task with one sample a text.

**Three days.**
- 12-27: X was built.
- 12-28: the baseline table; goal (b) fails at N16.
- 12-29: right = ended was exposed, the counters gave a content instrument, and order reached its ceiling.
- 12-30: the lever was renamed from order to floor bytes, and memory became measured.

**Root cause where it stalls now.** The test is uninformative for the goal. The project has learned twice that accuracy follows reach, yet new menu items are still gated on KL before the wall.

## Lost time, with cause

- **Three prices failed before a measured one-cut check.**
  - Step 277's removal price, step 283's own score and step 285's ratio price each failed; 285 used 8 cards from 02:58 to 03:24.
  - Cause: a first-order or derived price went into a build before it had to reproduce a measured cut.
  - The fix was adopted at 03:32 ("TEST before any queue"). Keep it as a standing rule in `plan.md`.
- **Step 287 failed its own frozen test by the letter and went on.** Er1 came out at .47 and Er2 at .41 against "within a factor 2". The log says so, and `back287.py` supports going on. Step 288 should be read with that in mind.
- **The token stage was put to the user again and refused a second time.** The cards waited from 22:23 to 23:04 for it, and the user answered at 23:41 that it is not to be asked again. Now recorded in the Queue; nothing more is needed.
- **Voids:** r3614, r3615 (spec path) and r3662 to r3666 (triton source lookup) cost minutes only.

## Uncertainties

- The +5 point figure uses an average slope, not a marginal one. Past X's end the row arm runs at 46.9 m nats a token against 26 before; texts may break there.
- The row arm still stores full heads (`state285.py:7`, per p137). Its bytes are page-ledger bytes, not measured.
- A fixed-state rival with the same rows may capture the whole reach gain. Then the queue adds nothing.
- I did not search the literature. I cite only papers the priors name, and did not open them.
- I ran no code and wrote nothing.

```review
direction: {next: "Run answers for the kept-rows queue against X at equal cap (counters .50, MATH N4 .50) whatever step 288's KL ratio is, and ask the user in the same message whether a state form below 2 bit (and its KV-head analogue) may enter the menu", why: "Order is at its ceiling and accuracy follows reach (step 257, i6); rows are the first lever that moves the wall (+589 tokens at N4 .50), but steps 285 and 288 stop on KL before the wall, which step 257 shows is worth at most about 3 points", evidence: "log 12-29 11:56 step 257 (+1.5/+3.2/-3.2); read285.txt (K/X 1.40, +589 tokens); read286.txt (K/W .31 [.27,.34]); mk288.py:4-5; ideas/i6/claude/answer.md (2.0 points/MB at 4K); p130 (2,056 of 3,081 missing lines beyond reach); p137 (1.84 MiB a text)", test: "X on file vs row queue P (or K of step 285) on 100 counter texts at .50 with grade269b.py and on MATH N4 .50; P charged page bytes, X's cap lowered by 1.84 MiB a text", cost: "about 2 GPU-h, under 1 h wall", decide: "if P beats X in lines right or accuracy with lower end above 0 then run the owed rivals (PM-KVQ on a fixed state with offline rows) and build the real row store; otherwise close rows on the accuracy number and move to 9B, keeping the KV-head channel floor as the one question for the user"}
blockers:
  - {claim: "Step 288's stop rule cannot answer whether kept rows are a better method: it ends the line on summed KL to the common end and ignores the reach the rows buy", evidence: "mk288.py:4-5 'DEAD ... or anything between: kept rows end here'; log 12-29 11:56 step 257: damage before the wall is worth +1.5/+3.2/-3.2 points, no interval above 0; read285.txt: K reaches 589 tokens further at N4 .50", fix: "Before closing rows, run one answers comparison P vs X at N4 .50 and counters .50 (about 2 GPU-h); let the KL gate choose which row queue runs, not whether one does"}
```
