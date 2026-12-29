Reading is done; here is the review.

# Research review 1229-1545

## Recommendation

**Keep step 266, and make the run after it the first test of allocation on content at equal reach.** Step 266 is the right move, and the first in three days that can credit something other than a text ending. It has two gaps that would let the next six hours repeat the old pattern.

**1. Step 266 has no allocation arm.** Its arms are fixed widths with no cap (`mk266.py:1-9`). It can show that 2 bit costs content, but not that choosing which unit to lower matters. The follow-up should be frozen now, before 266 is read:

- **Arms:** X, PM-KVQ on a plain 8-bit state (N), GGA+PW fixed split (G), and X with shuffled state heads (XQ).
- **Task and grade:** the same 100 ToM items, graded by `grade266f.py`.
- **Cap:** the ratio at which N just fits to the last token of this length class. At N8 that was .60 (RESEARCH.md row for r2795: "an 8-bit state with 2-bit KV lasts 12,282 of 12,288 tokens").
- **Why that cap:** every arm finishes, so reach is equal by construction. X can only differ by spending state bytes to hold KV higher. A cap of .50 would bring reach back in: N would be cut by memory and lose "missing" steps.

**2. Read step 266 by slips, split by source, not only by "right of required".** Three facts on file bear on this:

- **Carried errors dominate "right".** Each trace line repeats all four values (log 15:37), so one early slip makes every later step wrong. LongProc reports open 7–8B models at 3.8–5.3 % whole-trace match at 8K (i4 Claude answer). Arm A could miss the frozen 50 % bar from one chance slip per text, and the task would be dropped with a usable signal in hand.
- **Slips have far more power.** `grade266f.py` already prints slips per 100 written steps. That is roughly 100 items × 150 or more steps per arm, against 100 item-level outcomes.
- **KV width cannot touch the copies.** The copy source is a median of one step back, 90 % within 65 tokens (log 15:37). That lies inside the 128-token exact KV window. So a content slip from KV rounding can only come from the read of the story, 3K to 10K tokens back.

So split each slip, with no GPU: is it in the field the story step changes (a far read), or in a field that should have been copied? Compare C against B for the KV and D against Z for the state. That tells which store carries the task's content, which is the quantity a joint criterion trades.

**Why this beats continuing as written.** The plan after 266 is a token weighting by "need for old content" (plan.md line 4). The lead has already found this task cannot show a lag effect. Without a frozen allocation test, 266 ends as a task screen plus a forgetting arm, and the user's question (what does allocation lose?) stays open another cycle.

**Why it beats the strongest alternative, another task first.** Codex proposed a rewritten countdown; Gemini proposed LongGenBench. I opened the LongGenBench abstract: it has 16K and 32K tiers only (32K is ruled out now), and it does not say how outputs are scored, so Gemini's "rule-checked" is unverified. A second task is worth buying only after 266 shows whether fixed-length content is lost at all.

**What each outcome changes.**

| Outcome | What it means | Next |
|---|---|---|
| X − N lower end > 0 on slips, both arms ending ≥ 95 % | First allocation gain that is neither reach nor ending | Test the score: lower X's price-ordered head groups to 2 bit on gold traces and check field-token loss is monotone in price. Build a new weight only where it is not. |
| X ≈ N ≈ XQ at equal reach | Head-level choice does not move content on this task | Tell the user with numbers. Token-position KV (prompt rows against trace rows) then has a measured reason, since the far read is of prompt rows. |
| E − B shows no content loss | Agrees with "96 to 100 % right once ended" in `facts_general.md` | One more probe, on a task where the output's own old content is needed, before asking the user about the setting. |

## Progress

**Six hours (09:45 to 15:45).** About 55 runs were started, and the window closed more than it opened.

- **Early 2-bit family closed.** Step 251 (r3500, r3501): the label-free rule scores 80.2 at N16 .50, against 88.8 for choice by prompt. Step 254 (r3507, r3508): at most 358 of 400 texts attainable, with 363 needed.
- **Position price refuted.** Step 253 (r3506, r3509 to r3515): q = .68 [.61, .74], where 3 was needed. The 162 slow heads make 95 % of a 2-bit stretch's KL.
- **Damage carrier settled.** Step 256 (r3518 to r3525): a clean state removes 80 % of the late damage, a clean KV 1 %. The "fossil error in KV" idea is dead.
- **Ranking credited against a shuffle.** Steps 260 to 262 (r3534 to r3545, r3553): X − XP +12.0 [6.2, 17.8]; X − XQ +22.8 [17.0, 28.5]. This was the control Codex named as missing in c177.
- **Early 3-bit gain does not hold at 16K.** XF3 is +14.3 at N8, +8.8 at N4, and −1.0 [−5.2, 3.2] at N16 (r3538, r3539, r3546).
- **The user's correction at 15:1x.** Forgetting and ending sooner are not allocation. The lead agreed, stopped steps 263 and 265, and built step 266 in about 25 minutes.

**What the last chosen direction established.** All three tests chosen at 09:52 ran to their frozen rules, and all came out negative for a method. The X audit (`audx.txt`) showed X alone has nothing to repair. D2's confound was answered from rows on file: PM-KVQ with added forgetting and no allocation reaches 83.8 at N16 .50, against 80.2 for the rule. Never tested: any measure where a finished answer can be wrong.

**Three days.** The method moved from hand orders to X. The lead over PM-KVQ was shown to be reach (c177, all four models). Every later gain (XW, XR, XC, XE, XF3) was shown to be ending sooner, which forgetting alone also gives.

**Root cause.** The measuring instrument, not the ideas. Items were chosen as those the original solves and ends (`facts_general.md` line 5), so right = ended. No score, order or width could be credited for anything but length. This was known and not applied:

- RESEARCH.md rows from 12-28 morning already say "all misses are texts cut at the full memory, ended texts 100 % right in both" (r2952, r2956).
- The user asked on 12-28 07:0x whether not ending is a factor of this task only (goal_sources line 386). It was answered through c148 and not acted on.
- LongProc tiers were catalogued in `E-0091/results/probes/p3_tasks.md`.

The cost was about a day and a half of accuracy runs that could only measure ending.

**The one change that ends it.** Every result row carries "ended %" and "right among ended" beside "right", as `facts_general.md` does. A gain that leaves "right among ended" unmoved is logged as reach or ending before any follow-up is built on it.

## Lost time, with cause

- **Disk full twice in one day.** `/data-store1` quota at 09:40; gs14 `/SSD` at 0 B at 13:29, which failed r3526 to r3531 while writing results. That is about 5 GPU-h by my estimate from start and failure times. The cause is the same both times: the launcher does not check free space. The fix is a free-space check on both result disks before each start.
- **Steps 263 and 265, c179, c180 (14:55 to 15:18).** About 1.1 GPU-h plus two consults went on a price of ending, against the user's words of 12-26 and 12-28. The lead named this itself; the root-cause change above covers it.

## Uncertainties

- I did not check whether step 266 runs in thinking mode, or how many steps a trace has; the "150 or more" is my estimate from line length.
- Whether .60 is the equal-reach cap for this length class must be computed from the ledger, not taken from N8.
- Arm A runs on a different stack (vLLM), so it is a task gate only.
- Arm F is the whole forgetting recipe, not decay alone (p128). The smoke had 10 of 23 lines with wrong fields in one F text, against 1 of 24 in Z.
- One tracking task cannot show generality either way.
- I ran no code and wrote nothing.

```review
direction: {next: "Finish step 266 and read it by slips per 100 written steps, split into far reads of the story against copies; freeze now, before reading, the follow-up X / N / G / XQ on the same 100 ToM items at the cap where an 8-bit state with 2-bit KV just fits to the last token, graded by grade266f.py", why: "Every gain of three days is reach or ending (user 12-29 15:1x; facts_general.md); step 266 has no allocation arm, and its frozen 'right of required' is dominated by carried errors; copies lie inside the 128-token exact KV window, so only story reads can show which store loses content", evidence: "mk266.py:1-9; grade266f.py:1-4; log 15:37 (lag median 1, 90 % at 65 tokens); RESEARCH.md r2795 (N just fits at .60, N8); c177 (lead is reach); steps 251, 253, 254, 256 (r3500-r3525); steps 260-262 (X - XQ +22.8 [17.0, 28.5], right = ended); p128.md", test: "X - N on slips per 100 written steps at the equal-reach cap, both arms ending >= 95 %, with XQ as the shuffle control; before it, the no-GPU slip split by source on step 266's outputs", cost: "0 GPU-h for the split; about 2 GPU-h for four arms (my estimate from step 266's 0.3 to 0.45 h an arm)", decide: "if X - N lower end > 0 on slips then test whether X's price orders content damage on gold traces and build a weight only where it does not; if X, N and XQ are level then tell the user head-level choice does not move content here and bring token-position KV with these numbers; if E - B shows no content loss then one probe on a task that needs its own old output before asking about the setting"}
blockers: []
```
