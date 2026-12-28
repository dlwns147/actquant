**1. Root cause.** X treats rounding error as small zero-mean noise with variance ∝ step², entering once. Under decay/erase/add rounded at every write, that is false. When a head's per-token change (about |S|·ln2 / half-life) falls below half a step, the write is rounded away and the stored state stalls. The error is then a bias the size of the content that should have turned over: bounded per head, and nearly independent of width past the threshold.

- **Width:** FK per random head is .88 at 4 bit (T), .86 at 3 (J), 1.67 at 2 (Z), while X goes 1 : 2.3 : 37. Q→P is FK ×1.17 for X ×2. Quarter A never stalls and is free at 2 bit. X^.25 helping (.67) is the same saturation.
- **Layers:** a stalled state in layers 0-5 is a same-signed error that later layers write into their own states token after token, so it adds coherently. In 18-23 it meets the read-out once. A squared noise price adds both incoherently.
- **Limit:** I do not know what the write queue already absorbs.

Refuter (under 1 GPU-hour, no bf16 floor): dump every head's write inputs from one uncut 7,000-token replay and rerun the write law alone in fp32 at 4/3/2 bit. Measure E(h,w) = mean ‖(S_w − S)q_t‖² / ‖S q_t‖², the relative error of what the head returns. I forecast E(4)/E(3) > .5 for Q's heads, with E growing along the text. If the ratio is below .35 (noise gives .25) and E is flat, I am wrong and the failure is in the read-out.

**2. Method.** price(h,w) = c_h · E(h,w), in FK nats. When memory is full, take the move with the least Δprice per freed byte, jumps allowed (8→3, 8→2).

- **E:** exact, from the recursion above.
- **c_h (nats when the head's read is fully stale):** group rows, each lowering about 48 random heads plus a few KV units at random widths. Regress FK minus the floor on Σ c_h·E.
- **Floor:** measure it first with one batch of uncut duplicates. Groups at the floor are priced zero and never split.
- **Budget:** 12 GPU-hours is about 55 batches, roughly 5,200 rows. With row noise near 15 nats, c_h has sd about .8 against a mean near 2. That supports 768 + 128 coefficients at SNR 2-3, not 3,072 free cells; the width shape must come from E.
- **KV:** written once, so no stall. Its 128 cells are direct coefficients in the same rows and the same currency.

What the table says about adding up:

- **Heads add in FK:** S/K/Z are 1.85/1.89/1.67 a head; T→L is ×2.4 for ×2 heads.
- **Widths saturate:** 4 bit costs a random head as much as 3 (T against J), so 8→3 is cheaper per byte than 8→4.
- **Answers do not add:** S −23, K −21, Z −37; T −47, L −62. Price in FK, never in answers.
- **Warnings:** Q→P loses 17 points for 36 nats, and W has FK 414 for −12. FK misses something both ways.

**3. New.** Today, nothing: KL-a-byte knapsack is LoopKV, cut-when-full is PM-KVQ, per-head state width is GGA. It becomes new only if the refuter passes: "In a state rounded at every write, a width's damage is set by whether the head's per-token write falls under the rounding step, not by error size, so cost is a step in width, bounded per head, and non-monotone in decay (3 bit: G 127, F 488; layers 0-5 30× layers 18-23 at like half-lives), which no gradient price, decay rank or one-step KL knapsack reproduces, and the right plan skips widths."

**4. Test (about 1.5 GPU-hours).**

1. Fit c at (layer × quarter) level, 96 coefficients, from 4 batches of group rows.
2. At 1, 2 and 3 MB freed from token 2,048, run X's set and the c·E set on 15 texts each, uncut in the same batch, two batches.

Kill: the plans share more than 70 % of freed bytes, or paired FK(new)/FK(X) is above .75 at two of three budgets. Forecast: about .9 at 1 MB (both take fast heads first), about .5 at 2-3 MB; P(pass) .55.

Accuracy test: the same budgets on the 160 puzzles with frozen forecasts, then N8 at caps .50 and .60. Pass is +8 points over X at two budgets (se about 4).
