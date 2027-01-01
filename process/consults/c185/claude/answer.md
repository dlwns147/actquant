**NONE.** I could not derive a rule that I would forecast at 3 points or more.

**(1) The property.** The rounding changes answers only through *when a text ends*. It does so in a way the size of the error does not rank.

This statement could have been refuted: a code with lower KL would also have had to gain answers among texts that both schedules ended. The records say otherwise:
- **Once in 9 writes:** KL .42 against every write, yet −7.25 answers at 8K. Among texts both ended it is only +0.68 [−0.3, 1.8].
- **Read-shaped rounding:** KL .71, answers 0.0 and −2.5.
- **Write correction:** KL .98, answers +2.25.
- **D on each plan's own text** ranks the once-in-9 pair the wrong way (step 423).

What it does *not* explain:
- Falcon's stochastic-rounding gain, which is counter content, not endings (+1.6 [0.2, 2.9]).
- Why 4K shows no gap (+0.2).
- Which way the effect runs. Rounding less often (once in 9) made Qwen texts run *longer*. The nearest published result predicts the opposite: less rounding bias should shorten them.
- The row-scale and loud-channel findings, which are KL only.

**(2) Why no rule follows.** A rule built on this property must see, while generating, how the rounding moves the chance of ending. The only run-time signal for that is the ending part of D, the KL of `</think>`. In the −7.25 pair it is **E = +0.00 [−0.00, +0.00] m nats a token**, and about 0 in every pair on file (read423.txt).

So the gap is not made token by token. It builds up by divergence over thousands of tokens. On Falcon, 0.193 of items flip answer between draws from one trunk, and showing 3 points needs about 10 draws an item. No packed code of a few operations an entry, with 0 extra bytes, can observe that.

The other branch is a code that keeps content better under falling widths. It has almost nothing left to win:
- **Qwen, three tasks, inside the method's own wall:** all cuts together cost +1.06 [−1.44, 3.59] (nothing lowered − method, step 422).
- **Qwen counters:** the state cuts cost about 0 (step 399).
- **Falcon:** the cuts cost +0.7 [−0.5, 1.9] (step 400).

A better code at the same bytes also cannot add reach. Even 1.4 MB of freed bytes per text would buy only 1.84 / 2.22 points over the three tasks (step 424).

The price of a head cut against a KV unit would have to be the same missing quantity, the change in ending hazard per byte. No recorded signal estimates it. The stored-path price and D both rank plans wrongly where answers move (steps 387, 423).

**(3) Nearest published work.**
- [Lost in Rounding (2611.12127)](https://arxiv.org/pdf/2611.12127): round-to-nearest bias in a bf16 state makes hybrid models reason longer, and stochastic rounding fixes it. It links rounding to length, as here. But on our Qwen3.5-4B, stochastic rounding is 23.9× worse in KL at 4 bit, and once in 9 lengthens texts. Not in it: falling widths, KV against state pricing, the both-ended split.
- [2611.01864](https://arxiv.org/pdf/2611.01864) (stochastic rounding makes accumulated errors cancel in expectation) and [PACE (2610.29545)](https://arxiv.org/pdf/2610.29545) (rounding once every few tokens, the once-in-9 rule) cover the other tried codes.

What would be ours is only the negative finding: with falling widths, error size does not rank answers, because answers move by ending.

**(4) Forecast for the best faithful code, from files.**
- **Qwen 4K:** about +0.2, with a ceiling near +1. The ceiling is my reading of the +1.06 cut cost, which pools the three lengths.
- **Qwen 8K:** between 0 and −5.6 [−9.7, −1.5]. The more a code lowers KL the way once in 9 does, the more it risks the loss recorded after the first cut.
- **Falcon:** at most +0.7 [−0.5, 1.9] on counters.

Check on files, 0 GPU-h: rerun step 419's count for read-shaped rounding against the plain code (X − Op, step 376). If that split shows a loss after the first cut at 8K, the property holds.

**(5) What kills this conclusion.** Any pair on file where the ending part E departs from 0 and predicts which arm ends first. Or any falling-width code that gains 3 or more among texts both arms ended.

**What would reopen it:** a cap of **.40**. There, the depth of lowering over written tokens rises from .41 / .21 / .10 to .72 / .49 / .34 (4K / 8K / 16K, pool413). If cut cost scales with that, the room of about 1.06 could reach 2 to 3.5. That scaling is my assumption, not a measurement.

I read only the files in this folder, plus one web search and one fetch for (3).

```
PROPERTY: rounding moves answers only through when texts end, not by error size (once in 9: KL .42, answers -7.25, both-ended +0.68; RSR KL .71 -> 0/-2.5; correction KL .98 -> +2.25). Not explained: Falcon stochastic content gain, 4K null, the direction (opposite to 2611.12127).
RULE: NONE. The only run-time signal for endings, E, is +0.00 [-0.00, +0.00] m nats a token in the -7.25 pair; content room inside the wall is +1.06 [-1.44, 3.59] Qwen, +0.7 [-0.5, 1.9] Falcon; 0 extra bytes adds no reach (1.4 MB buys only 1.84-2.22).
PRICE: would need ending hazard per byte for state head vs KV unit; no recorded signal estimates it (stored-path price and D both rank wrongly, steps 387, 423).
FORECAST: best faithful code Qwen 4K about +0.2 (ceiling near +1), 8K 0 to -5.6, Falcon <= +0.7; file check (0 GPU-h): step-419 after-first-cut split for X vs Op.
KILL: E nonzero and predicting which arm ends, or a falling-width code +3 among both-ended texts. Reopen: cap .40 (depth of lowering .72/.49/.34 vs .41/.21/.10), room scaled 2-3.5 by assumption.
```
