Method: While a hybrid model generates under a fixed memory cap shared by KV cache and recurrent state, observe how many more tokens the remaining memory can still hold after all planned bit reductions, and from that switch or raise an added forgetting (faster decay) of the recurrent state, so that the text finishes with a right answer before the memory is full
Goal it serves: find novel, theory-grounded methods that allocate the runtime memory

## Settings it is tested under
Step 179 on (caps .50 / .60; arms Y, Z, C, D, N, M, P, G, U, Q, R). setting: value | where from | how ours departs
- Weights: AWQ 4 bit, KV and state on top | the user (fixed at W4) | -
- Items: per class 200 development items, chosen because the UNCOMPRESSED original ends them near the class length (N4 up to 4K, N8 6K to 10K, N16 above) x 2 seeds | ours | favours texts that can end; no item the original never ends; fresh locked set owed
- Sampling: temperature 1, top_k 20, top_p .95, one generator a row, same seeds in all arms | the model's card (as in q9_ref.py); in the engine: inherited from br185, to be read off the code once | OPEN until read
- Cap: r x (8-bit state + 4-bit KV + 128 exact tokens at the target length) + the item's prompt KV | user 12-28, a ratio | by ledger, not measured peak; peak owed
- Exact window: K 0 to 127, V last 128 tokens, BF16, 4,194,304 B charged | the user's KIVICache | the earlier 256 was ours (told); PM-KVQ's paper: first token exact besides
- KV code: Hadamard + KIVI min / max, groups of 128, 4 / 3 / 2 bit, random signs | the user's KIVI; signs ours, user agreed, in all arms | rivals' own KV codes are not used
- State codec: FP8 write queue of 8 (PW), widths 8 to 2 | GGA+PW 2610.39931 | write correction b, c (clip .5, lambda .05) and quad phase ours: in Y, Z, C, D, Q, R, M; not in N, G. Clip and lambda inherited, OPEN (c145)
- Added forgetting: none in Y, Z, C, D, N; U8a + A2F in Q, R, M; U8h in P | hand-found, the user calls it heuristic | to be replaced by kappa 2 (2611.40077) in both arms, step 193
- PM-KVQ (P, M, C, N): 4 > 3 > 2, whole layers | widths from the user (paper 16 > 8 > 4 > 2) | sensitivity as in the port; learned K scaling left out; state is not part of their method
- GGA+PW (G, D): its cost and DP at the bytes left beside 2-bit KV; .50: all heads 2 bit | paper has no KV; the user: fill the memory | D adds our write correction
- 2611.38968 (U): one width a memory, least loss that fits | its rule on OUR menu (user) | error feedback left out (does not fit any cap), our KV code and window
- Metric: right by a natural end before the cap or the target length; no forced end | user | an answer found but not ended counts wrong: told beside (held189.py, one length: reach190.py)
