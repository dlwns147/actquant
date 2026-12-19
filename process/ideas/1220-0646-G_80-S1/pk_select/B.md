## B1
- name: R1 whole-queue fold (re-encode once per 8 writes)
- cause: C1 swallowed writes and C2 build-up of rounding noise, both from re-encoding the whole 2-bit state at every decode step (E-0170 p1: one encode per step); in 72-80% of capped traces the gold answer was already present (E-0153 p5); dither cut caps 13-18 pp (E-0170 fin)
- objective: Encode only when the queue holds D=8 writes: S_code <- Q(fold(decode(S_code), w_1..w_8)), then empty the queue. Q = existing row/column fit plus nearest rounding to z in {-3,-1,1,3}. Rounding events per head fall 8x; the update summed before rounding grows sqrt(8) to 8x relative to the level step
- changed_choice: 1) steps 1-7 after an encode: read decoded state plus exact queue, no encode; 2) step 8: fold all 8 entries in order, refit once, encode once, empty queue; 3) prefill pieces and chunk join: fold the partial queue at the join as now
- incumbent_choice: GGA PW-S8 / DB7 path: every decode step drops the oldest queued write into the state and re-encodes all elements
- example: Illustrative 2-bit element with +0.3 y per token in one direction (records have no per-element write sizes): incumbent rounds each +0.3 away, so the code never moves and 2.4 is lost per 8 tokens; R1 folds 2.4, the code moves one level (+2) and 0.4 is lost
- predicted: MATH 60 +- 6, ZebraLogic 74 +- 4, ZebraLogic finished accuracy >= 96 (derived from E-0169 p5 cap and finish shares and the E-0170 fin cap cut); DB7 52.15/68.41
- rival_predicts: If the exact recent window matters instead (average fill 8 -> 3.5): R1 <= DB7 - 2 on MATH; DB7 52.15/68.41
- falsifier: Paired R1 - DB7 MATH interval with lower bound <= 0, or ZebraLogic finished accuracy < 95% with caps cut
- control: DB7+quad (68.44/70.70) and DB7+iid (64.03/64.65), already scored on the same 930/546 items x 2 seeds
- nearest_method: PACE-4/8 rounds every d_P tokens with buffered writes but uses that period only to price which heads get 8 bits; KIVI holds bf16 tokens until a group completes. R1 changes the engine's re-encode schedule at fixed widths and fixed queue bytes
- cost: Kernel and ref163 oracle change to the drop/encode trigger, about 1-2 days; 0 extra state bytes; encode work about 1/8 per step, so state-kernel time should fall below 21 ms; scoring 2.66 GPU-h per plan, under 8 GPU-h with checks

## B2
- name: R2 decay-matched queue periods at fixed total queue bytes
- cause: C2: rounding noise builds up as (Delta^2/12)/(1-a^{2D}), large only in slow heads; a uniform queue spends slots where they buy nothing (fast heads)
- objective: minimize sum_h 1/(1 - abar_h^{2 D_h}) over D_h in {1..32}, subject to sum_h D_h = 6,144 (768 x 8); abar_h = geometric mean of the GDN decay gate alpha_t over 512 nonbenchmark DeepScaleR prompts; greedy by largest gain per slot is exact because each term shrinks by less per added slot
- changed_choice: 1) measure abar_h with one bf16 pass; 2) greedily assign slots; 3) ragged queue layout with per-head offsets; 4) R1 fold with period D_h per head
- incumbent_choice: 8 queue slots per head and a per-step encode for every head
- example: Head with abar 0.9 vs head with abar 0.999: R1 gives 8 and 8; R2 gives 4 and 12. Noise goes 1.03 -> 1.23 for the fast head and 62.8 -> 42.2 for the slow head
- predicted: R1 + 3 +- 3 pp on each task (guess)
- rival_predicts: If fast heads need the exact window (G-0172): R2 <= R1 - 2 on ZebraLogic
- falsifier: Paired R2 - R1 interval upper bound <= 0 on both tasks, or forced replay with no fall in the slow heads' own built-up error
- control: R1 (uniform D = 8)
- nearest_method: Research note 261220-0058 named queue length as a second allocation variable but gave no rule; PACE prices widths from d_P. R2 sets each head's re-encode period from its decay at fixed widths
- cost: R1 plus ragged queue offsets (768 x 2 B, once per model); one decay pass of about 0.2 GPU-h; scoring 2.66 GPU-h
