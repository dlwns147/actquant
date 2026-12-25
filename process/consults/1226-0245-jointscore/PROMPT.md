Research question (the user's, 12-26): what PRINCIPLED score or method should decide bits JOINTLY for the KV cache and the recurrent state of a hybrid model (Qwen3.5-4B: 8 attention layers with KV cache, 24 GatedDeltaNet layers x 32 heads with a 128x128 state matrix each; weights fixed at 4 bit)? The user's objection: scoring or designing by one symptom, 'outputs get long and do not end', is heuristic. Compression also loses solving and answer writing. Later aim: at a fixed memory, shrink state and KV as tokens grow. Accuracy may be used for verdicts only, never inside the score. No eviction; KV 2 to 4 bit; state 2 to 8 bit a head. KL / JSD as the allocation metric itself is excluded by the user's charter (as diagnostic it is fine).

FACTS, STATE (KV 3 bit fixed). State write: M' = (1+a)M + (1+b)(A-M) + (1+c)E + residual; a, b, c = measured mean gain errors of the codec per head and width.
- Plan H (hand made, 7 MB) against plan G (published squared-gradient residual cost + integer program): right answers within 8,192 tokens 74.0 / 52.2; with one enforced end 90.5 / 87.1. The mean law alone (no residual) reproduces .95 to 1.0 of the natural lead, fresh items too; within it the retention error a gives all, the update error b, c nearly nothing. Hard maths, enforced end: law alone +9.5 points, deployed +11.
- Compensating the mean law by constants (no bytes): +2 to +8 points, hard maths 48 -> 55 (uncompressed state 53.5). With compensation, no residual: H = exact (93.7 / 93.8). The residual costs about 2 points there.
- Some heads forgetting MORE than the exact state helps texts end (not solving); it vanishes under an enforced end. So under an enforced end the exact state is the best reference seen.
- Plan S (least loss of old content 1 - exp(a x memory length), guard: published cost <= 1.5 x least; both compensated): over G +2.8 points enforced (development), against compensated H 0 on puzzles, -6 on hard maths. 7 MB leaves 2 points to any allocation; all heads at 2 bits already cost 5.75 MB (scales and a write queue included).
- Failed as scores: average next-token loss on fixed text; sums of single-head effects on ending; squared-gradient cost alone (plan G).
FACTS, KV (a sister project, state exact):
- 4 and 3 bit lose nothing measurable; 2 bit: +15 points not ended, -10 to -15 right, also with the strongest published quantizer (KVarN), also on the original weights; weight and KV losses add. Three quarters or more of the lost answers are texts that do not end; closed at once: 52.6 -> 40.3 % right, a third of it 'solution not reached'.
- About half of the maths loss comes from the part of the value error that is COMMON to all tokens of a block (9 % of the error energy): attention averages token-by-token error away but not a common shift. Removing it (a table of constants) returns that half. Random noise of equal output disturbance also harms, growing with size. Science: only the size part.
- Keys matter less than values.
BYTES: state 7 MB in all; KV 3 bit 6,656 B a token, so 8,192 tokens = 54.5 MB; 3 -> 2 bit saves about 18 MB there; all state allocation freedom at 7 MB is 1.25 MB = 187 tokens of KV.
PUBLISHED (not to be claimed): GGA+PW 2610.39931 (adjoint x raw state residual + DP), DAMP 2608.27513 (decay ranks sensitivity), 2611.38968 (static KV x state grid), PM-KVQ 2505.18610 and Downshift 2612.18060 (narrow KV when memory fills), SealKV 2612.02036 (block centring), KVarN 2606.03458, BDR 2610.15709, 2612.29580, stochastic rounding 2604.12374.

Answer, each briefly, saying what is derived, what is measured and what is a guess:
1. Is there ONE quantity, defined the same way for a KV entry group and a state head, from which the bits should be decided? Write it as a formula with units, and derive it from how the error enters what the layer reads. Which terms are first order (signed) and which second order?
2. Which of the facts above speak AGAINST your quantity?
3. What does it say about which errors should be removed by the codec (no bits) and which must be paid in bits?
4. How does it extend to a growing token count at a fixed memory (what is decided when)?
5. The cheapest test, without accuracy inside, that can kill it, and the accuracy test after it. Give thresholds.
6. Given the byte numbers, is joint allocation worth doing at all, and in which regime (length, memory, batch)? Say it plainly if not.
At most 900 words.
