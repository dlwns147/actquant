You are a research partner. Answer in English, at most 500 words, no tool use needed beyond reading this file; records at experiments/E-0194/{log,plan}.md (repo root: /login2-data/leesangjun/SJ/actquant/rloop) if you want to check.

Question: which SCORE should set per-head state bits (768 heads, widths 2,3,4,6,8, 7 MB) and later KV against state, under one memory cap: a gradient price, a measured output divergence (JSD / KL), or something else? The user asks whether we only use gradients. Accuracy may not enter the score; it is the verdict only.

Facts (Qwen3.5-4B hybrid, W4, all plans run in one compensated codec; slip = probability lost at answer tokens the exact state is sure of, x100 a puzzle, 96 fixed texts, lower is better):
- Gradient x residual, squared, summed over writes, integer program (form published, 2610.39931): on 32 WikiText windows slip 18.8 (deployed closed-loop residual), 24.1 (plain residual at 31 places a window); on maths thinking 69.3. Hand-made plan HX1017 7.0. HX1017 costs TWICE our plan on our price.
- HX1017's history: an integer program on per-head weights from the measured output JSD of ONE quantised head at a time, then layers 10-17 chosen by accuracy (55.8 against 37.9), then a greedy at equal bytes.
- Earlier panel, 16 equal-byte plans, accuracy pairs ordered right: label gradient on the task template 46/63, Fisher / JSD form 39/63, published recipe on WikiText 25/63.
- Drawn-label (KL-like) gradient price: its plan I7 has the least KL on held-out thinking texts (10.2 against 25.5 for HX1017) and is 12.3 [9.0, 15.6] natural and 7.3 [5.0, 9.5] enforced points WORSE in accuracy; slip 39.4.
- I7's broken answers are carried by 55 heads held at 3 bit (57 control heads: nothing).
- Step 121, new: I7's errors injected into the exact run. Slip at 1/4, 1/2, full size: all heads -0.5, -0.2, 9.3; the 55 alone -0.1, 0.0, 6.5; HX1017's errors at full size 3.2; the 57 -0.3. Without the 55 I7 equals HX1017 (-0.5 [-1.2, 0.3]). No interaction of the 55 with the rest (0.02 [-2.5, 3.0]). It is their later writes, not the first conversion. The slip sits in 4 of 36 texts. Which text breaks changes with last-digit arithmetic.
- Averages of KL / JSD over all tokens are dominated by thinking tokens; log p has slope about 0 at sure tokens.
Cost: one exact forward + backward for all heads and widths of 32 windows about 1 to 2 GPU-h; one forced forward of one plan on 128 texts about 0.4 GPU-h; many (~200) GPU-h are affordable for a score if needed.

Give: (1) what these facts say each kind of score can and cannot see; (2) the ONE score you would build next, as a formula, with calibration text, tokens, sizes, how heads are combined, cost; (3) the cheapest test, with numbers, that kills it before a plan is built; (4) nearest published work you know, without inventing references.
