You are a blind scientific partner. Think it through by yourself; do not look for our opinion in files. Answer in English, at most 900 words, plain sentences, formulas where they help.

SETTING. Qwen3.5-4B hybrid, weights fixed at 4 bit. 24 linear-attention layers (GatedDeltaNet) keep a recurrent state S per head (768 heads): S <- S(I - b k k') + b v k' style decay and write per token. The state is stored rounded after EVERY write, each head at 2, 3, 4, 6 or 8 bits (shared scale by group, nearest rounding), total 7.0 MB. 8 full-attention layers keep a KV cache (3 bit, oldest blocks go to 2 bit when a fixed memory is full; the same rule and bytes in all arms below). The mean effect of the rounding of a head is lawful: it multiplies old content by (1 - a) per write and new content by (1 - c), besides noise. All plans carry the same known correction constants for weak writes, fitted per width.

DATA (634 long-output items: 546 logic puzzles with a JSON answer, 88 maths; right within 8,192 tokens; one seed; natural end / a forced end of thinking at 7,392 tokens).
- Plan HX (hand-made, by accident good): 80.1 / 92.0. KL to the unrounded model on 32 fixed texts of the model itself (x1000, mean over tokens): 25.5.
- Plan I7: integer program that minimises the sum over writes of (adjoint . rounding residual)^2, gradient of the log-likelihood of labels drawn from the model. KL 10.2, better than HX in every text. Accuracy 69.6 / 85.3. Difference -10.6 [-13.7, -7.4] / -6.6 [-9.0, -4.3].
- The usual published version of that cost (per coordinate squares) gives KL 11.1 and nearly the same plan. An older plan from the published cost had shown the same loss: 52.2 against 74.0 natural without the correction constants, 87.1 / 90.5 forced.
- Exact state: forced end 93.8.
- Failure types of I7 / HX on puzzles, natural: cut while still thinking 140 / 104. Finished and full table but graded wrong 16 / 1; in 11 of the 16 every value is right and a key is copied with wrong letter case ("vacation" for "Vacation"), 3 misspell a value ("hamsterster"). JSON broken 6 / 1 (mostly one missing comma).
- Earlier interventions on the older pair of plans: running the exact state with only each plan's MEAN law (no noise) reproduces the accuracy gap in full; giving the bad plan the good plan's loss of OLD content alone reproduces all of it, its new-content part nothing. 16 heads that HX wipes make texts finish; 56 heads that HX keeps protect the answer (names, structure). Moving the same amount of forgetting to other heads of equal speed gives nothing.
- Bits by layer band 0-7 / 8-15 / 16-23: HX 918 / 776 / 581; I7 802 / 882 / 627.
- A further score (square of the signed sum of all errors of a head) was worse in KL by 2.9 times and is dropped.

GOAL. A score, from a mathematical model of the error and not from accuracy, by which a program can divide a fixed memory between KV and state, and later change the division as the output grows. It must not be built on 'the text does not end': that is one symptom among several. Costs must not use benchmark data. KL itself is not wanted as the cost.

QUESTIONS
1. Why can a plan with 40 percent of the KL lose this many answers? Give the mechanism you find most likely and the strongest alternative, each with what it predicts on data we do not have yet.
2. What functional of the error should the score estimate instead? Derive it: what is first order, what is second order, which tokens carry weight, how do mean law and noise enter, how do errors of many heads and of the KV cache combine. Say how it reduces to a per-head per-width (and per KV block) price, or why it cannot, and how it would be computed.
3. Name the nearest published idea you know for that functional.
4. The cheapest decisive test on FIXED texts (no generation) that would refute your functional: which quantity, which plans, which sign or size, before any new plan is built.
