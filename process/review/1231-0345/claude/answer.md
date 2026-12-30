# Research review 1231-0345 (blind reviewer: claude)

## Recommendation

**Keep step 322 (other hybrid families), but read it for the absolute damage each plan leaves and make the low-bit Mamba-2 state the main line for contribution 2.** The step's first numbers already show where a general method breaks, and it is neither the queue nor the rounding period.

**The finding that matters** (`code/read322b_nemo4b.txt`, r4120 to r4127; Qwen figures from last.md's quote of `read317.txt`). Whole state at one width, rounded once in 9 writes, nats a token:

| Width | Nemotron-3-Nano-4B | Qwen3.5-4B | Nemotron, once-in-9 / every write |
|---|---|---|---|
| 8 bit | .0032 | not read | .21 |
| 6 bit | .0176 | not read | .35 |
| 4 bit | .101 | not read | .40 |
| 3 bit | .503 | .0129 | .84 |
| 2 bit | .701 | .159 | .89 |

- **Nemotron needs about 3 more bits for the same damage.** Its 6-bit state costs what Qwen's 3-bit state costs.
- **At 3 and 2 bit the loss is not accumulated rounding.** Rounding less often barely helps there (.84, .89), so one rounding alone already destroys the content. The fold-once rule cannot fix that; the representation has to.
- **The cap of .50 forces exactly those widths.** In `plan322_nemo4b.json` our queue J starts at a mean of 3.9 bit (counter texts) or 5.8 bit (puzzle texts) and ends with 72 to 82 % of the 2,016 state heads at 2 bit. The static rival PF ends at nearly the same plan (1,648 against 1,652 heads at 2 bit). PM-KVQ on an 8-bit state holds 0 tokens.
- **The price's failure on level is consistent with this.** Measured over forecast is 1.12 at 8 bit, then .49, .15, .16, .04 from 6 to 2 bit. A first-order price has no ceiling while the KL flattens near .7 nats. The 6-bit miss (KL only .018) is not explained by that; it is high on four of the eight texts and not on the other four.

**Why this is the opportunity and not only a failure.** On Qwen the state is small: state cuts were .10 to .18 of G's real-queue KL (step 318 b, r4095), and three days of state-codec work bought KL but no answers. On Nemotron the state is most of the memory, so a state quantizer that wins back 1 to 2 bits at 3 to 4 bit moves the whole frontier. That is the model on which contribution 2 can be shown, and a 3-bit gap is a concrete target.

**The cheapest decisive test (about 1 to 1.5 GPU-h, my estimate from r4120's .4 h for 10 arms on 2 texts).** Three readings, the first free:

1. **Read the running real queues (r4135 to r4142) as KL a token over time, per arm**, beside the frozen ratios. Qwen's usable end plans sat at 16 to 27 m nats a token (r4017). If J's last quarter on Nemotron is above about .1, cap .50 is not an operating point on this family, and J / PF compares two broken models.
2. **Where the 3- and 4-bit damage sits.** Cut one Mamba layer at a time to 4 and 3 bit under once-in-9, plus four arms by decay quartile. E-0186 put the damage of every-write rounding in fast heads of layers 0 and 1; nothing says where it sits under once-in-9.
3. **Codec or sensitivity (CPU, on dumped states).** The one-shot relative error of a head's matrix at 3 and 4 bit on Nemotron against Qwen, same codec.

**What each outcome changes.**
- **Damage in a few layers or heads (70 % or more in a tenth of them):** the queue already protects them, the method carries over, and the floor comes out of the prices. Run answers at the cap where J's end plan stays under the Qwen level (.60 to .80 by the CPU ledger, all settled caps).
- **Damage spread, relative error far above Qwen's:** the codec is the gap (scales, outliers, grid). That is contribution 2's test on this family: candidates in the same harness against the present row-and-column scale.
- **Damage spread, relative error like Qwen's:** Mamba-2 is simply more sensitive, with no erase to ask for lost content again. The general method then has a floor a family set by price, and the user is told that .50 is not reachable there.

**Against continuing unchanged.** The frozen plan's branch for a failed price is "price horizon and size of the error against first order, on the failing heads". That studies the score in a regime where the model is already broken. The rank test and the real queues are worth finishing; the next build should not be a better price for 2-bit Mamba states.

**Against the strongest alternative, returning to Qwen for owed 1, 2, 13 (rivals under fill, measured peak).** They are needed before any equal-memory claim, but they cannot change what is built next, and the user's 02:27 word puts generality first.

**Strongest alternative nobody has measured.** For fast-decaying Mamba-2 heads the last few writes are nearly the whole state, so a longer write queue with a coarse or absent matrix may beat any matrix codec. That is step 317's (bits, slots) format, retired on Qwen for content and never priced on Mamba-2; ReplaySSM publishes the buffer itself. Reading 2 buys the observation: if the fast quartile carries the damage, price slots there before any new codec.

**One caution on models.** Falcon-H1R-7B was fetched at 03:29 because no small model with attention in every layer passes the answer gate. The user asked for small models and objected to the 9B jump on 12-30 13:44. KL-level generality on the two small Falcons plus answers on Nemotron and Qwen answers the 02:27 word without it. Tell the user before spending cards on 7B.

## Progress

**Six hours (21:45 to 03:45).** The last choice (D2 D3) was run in full and gave clear answers.

| Step | Runs | Result | Settled or open |
|---|---|---|---|
| 317 d, held plans | r4017 | (bits, slots) at .704 / .646 of G; beats the plain swap and the common ratio | Passed, but held end plans overstate |
| 317 e, real queues | r4042 | Q / G .902 / .979; gate of .92 at both not met | Gain sits in the last 128 to 500 tokens |
| 318, main 4K .50 | r4075 | G 58.0, L 61.8, Q 65.8, X 64.2; Q − X +1.5 [−4.2, 7.2] | Reach only; nothing beats X |
| 318, counters | r4072 | Q − G +0.05 [−0.99, 1.09] | Format retired for content |
| 318 b, split | r4095 | State and KV damage add within 3 % in total | Supports one queue; not text by text |
| 318 n, law | r4088 | (9/P)^.5 prices as good as direct ones up to G's end | One pricing pass suffices; exponent matches PACE's, no claim |
| 320, forced answer | r4053 | U − X −1.2 [−3.6, 1.2] on KOR logic | KOR cannot show content loss |
| 321, static rivals | r4101 | X +44.7 at .50, +11.1 / +22.1 at .60 | Holds as reach |
| 322 a, gates | r4110, r4115, r4116 | Only Nemotron passes, on puzzles at 40.4 % (bar 40) | Falcons for KL only |
| 322 b | r4120, r4127 | Once-in-9 passes; price level fails | See above |

The unit-test failure behind last review's B1 was traced to a stale index cache in the test only (r4064); the engine is clean (r4021).

**Three days.** 12-28 built X and the baseline table. 12-29 showed right = ended and built the counters. 12-30 closed the order search and found the write rule. 12-31 closed (bits, slots) and opened other families.

**What the last direction left open.** Rivals under fill on the counters (owed 1, waiting for the user) and equal measured peak (owed 2, 12, 13). G still trails X on the main tasks (−6.2 [−12.5, 0.0]).

**Root cause of the stall: the problem was too small on the model it was studied on.** At .50 on Qwen the answers measure where the text ends, and the state is a minor share of the damage. No state codec or cut order could show there, however good. The ideas were not the weak link. The user's 02:27 word removes that limit, since Nemotron's state is 3.3 times larger against its KV (i19, Codex) and its low-bit damage is 3 bits worse.

## Records missed, work bought twice, GPU time

- **Step 318's counter bar could not be met by reach, and this was computable before launch.** Partner p160 showed at 01:18 that the 384 added tokens hold +.71 points against a bar of +1.5; the runs had started at 00:23. About 6 GPU-h, though the main-task and content readings were still worth having. The cause is that a decide round's bar is frozen without its room line, which the 01:18 entry itself records as a standing rule broken. One change: the launch command refuses a bar without the largest attainable effect beside it.
- **About ten launches died on the lead's own scripts**, each costing minutes of cards and 5 to 20 minutes of clock:
  - r4030 (argv emptied by an import) and r4061 (wrapper recursion);
  - r4034 to r4041 (launched before the specs existed);
  - r4043 to r4049 (probe made a step 4 to 6 times slower);
  - r4076 to r4083 (spec names already on file);
  - r4111, r4112, r4119 (out of memory) and r4114 (wrong first token).
  
  One cause: arrays are queued without a one-row dry run. One change: the launcher runs one row of the first spec and checks name uniqueness before it queues the rest.
- **E-0186's Mamba-2 measurements were used.** Two of the three i19 answers cite them and the bars came from them.
- **GPU use.** gs14 shows 103 card-hours in 24 h at 57 % mean utilization, a third of it slow. The long slow spells are step 318's generation runs (r4070, r4072, r4075, one to two hours each). I cannot tell from the file whether that is shrinking batches or avoidable; 92 runs have no look on record.

## Uncertainties

- r4131 to r4142 had no results on file at 03:36; reading 1 may already answer the regime question.
- The whole-state numbers overstate J's end plan, since the queue sends the cheapest heads to 2 bit first. That is why reading 1 comes first.
- The Qwen and Nemotron figures come from different texts and lengths; the "3 bits" gap is approximate.
- I searched for Q-Mamba and read only the search summary of its abstract (state and channel scales, 4-bit state on Mamba-2). PACE, ReplaySSM and 2611.38968 are cited from the project's files, not opened by me.
- I ran no code and wrote nothing.

Sources: [Q-Mamba, Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.551)

```review
direction: {next: "Finish step 322 b/c, but read the real queues on Nemotron-3-Nano-4B as KL a token over time per arm; then locate the 3- and 4-bit state damage under once-in-9 (one Mamba layer at a time, four decay quartiles) and compare one-shot relative error of the state matrices with Qwen's on CPU; make the low-bit Mamba-2 state the line for contribution 2 and choose caps on that family by the CPU ledger (.60 to .80) so the state is not forced to 2 bit", why: "On Nemotron the state is most of the memory and costs about 3 bits more than on Qwen for equal damage; at 3 and 2 bit rounding once in 9 barely helps, so the loss is the representation, not accumulation; cap .50 puts 72 to 82 % of heads at 2 bit in our queue and in the static rival alike, where the first-order price is 6 to 25 times too high; on Qwen state cuts are only .10 to .18 of the KL, which is why three days of state-codec work bought no answers", evidence: "code/read322b_nemo4b.txt (r4120, r4127): once-in-9 KL .0032/.0176/.101/.503/.701 at 8/6/4/3/2 bit, ratio to every write .21/.35/.40/.84/.89, measured/forecast 1.12/.49/.15/.16/.04; plan322_nemo4b.json: J end 1,449 to 1,652 of 2,016 heads at 2 bit, PF 1,449 to 1,648, P8 reach 0; Qwen 3b+8s .0129, 2b+8s .159 (read317.txt); r4095 state cuts .177/.096 of G; r4072 Q-G +0.05 [-0.99, 1.09]; r4075 Q-X +1.5 [-4.2, 7.2]", test: "KL a token of J's last quarter from r4135 to r4142 against Qwen's 16 to 27 m nats; single-layer and decay-quartile cuts at 4 and 3 bit on 8 texts; per-head relative error at 3 and 4 bit, Nemotron against Qwen", cost: "0 GPU-h for the reading, about 1 to 1.5 GPU-h for the cuts (my estimate from r4120), CPU for the relative error", decide: "if 70 % or more of the damage sits in a tenth of the heads then the queue carries over, the floor comes from the prices and answers are run on Nemotron puzzles at the cap where J's end plan stays near Qwen's level; otherwise if relative error is far above Qwen's, test state codecs (scales, outliers, grid, or longer queue on fast heads) against the present one in the same harness, and if it is like Qwen's, state a floor a family and tell the user .50 is out of reach there"}
blockers: []
```
