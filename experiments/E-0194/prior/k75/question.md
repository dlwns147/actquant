Method: Under one memory limit for recurrent state and KV cache, solve one damage-per-byte queue in advance for the lowest end state; the state heads that end at 2 bit there are put at 2 bit from the first token (state bytes do not grow and a state width can be taken back, because the state is encoded again at every write), KV is lowered only when memory is full; when the model closes its thinking, the same prices are solved again for the short answer still to come, so state heads rise and KV pays. Observes: replay damage per head and KV head, bytes left, the model's own end-of-thinking token, answer lengths of unlabelled texts
Goal it serves: find novel, theory-grounded methods that allocate the runtime memory

## Settings it is tested under
THE RECORD IS settings.json (12-28 08:3x); code/setcheck.py holds every spec against it, code/send.sh sends nothing that differs. Main arms: X (ours), N (PM-KVQ), G (GGA+PW), S (2611.38968). The lines below explain; retired arms (Y, Z, C, D, M, P, U, Q, R) stay for the older rows.
setting: value | where from | how ours departs
- Weights: AWQ 4 bit, KV and state on top | the user (fixed at W4) | -
- Items: per class 200 development items, chosen because the UNCOMPRESSED original ends them near the class length (N4 up to 4K, N8 6K to 10K, N16 above) x 2 seeds | ours | favours texts that can end; no item the original never ends; fresh locked set owed
- Sampling: temperature 1, top_k 20, top_p .95, one generator a row, same seeds in all arms | the model's card (as in q9_ref.py); in the engine: inherited from br185, to be read off the code once | OPEN until read
- Cap: r x (8-bit state + 4-bit KV + 128 exact tokens at the target length) + the item's prompt KV | user 12-28, a ratio | by ledger, not measured peak; peak owed
- Exact window: K 0 to 127, V last 128 tokens, BF16, 4,194,304 B charged | the user's KIVICache | the earlier 256 was ours (told); PM-KVQ's paper: first token exact besides
- KV code: Hadamard + KIVI min / max, groups of 128, 4 / 3 / 2 bit, random signs | the user's KIVI; signs ours, user agreed, in all arms | rivals' own KV codes are not used
- State codec: FP8 write queue of 8 (PW) in EVERY arm (user 12-27 20:57, 12-28 08:28; missing in U until 12-28, this line did not say so), widths 8 to 2 | GGA+PW 2610.39931 | write correction b, c (clip .5, lambda .05) and quad phase ours: in Y, Z, C, D, Q, R, M; not in N, G. Clip and lambda inherited, OPEN (c145)
- Added forgetting: none in Y, Z, C, D, N; U8a + A2F in Q, R, M; U8h in P | hand-found, the user calls it heuristic | to be replaced by kappa 2 (2611.40077) in both arms, step 193
- PM-KVQ (P, M, C, N): 4 > 3 > 2, whole layers | widths from the user (paper 16 > 8 > 4 > 2) | sensitivity as in the port; learned K scaling left out; state is not part of their method
- GGA+PW (G, D): its cost and DP at the bytes left beside 2-bit KV; .50: all heads 2 bit | paper has no KV; the user: fill the memory | D adds our write correction
- 2611.38968 (S; U before, without PW, withdrawn): one state width and one KV width, least loss of its own grid that fits WITH PW: .50 state 2 bit at all lengths and .60 N16 state 8 bit = arm G's plans exactly; .60 N4 4 bit, N8 6 bit | its rule on OUR menu (user) | error feedback left out: with it the state takes 18 bit a value or more, over the unquantized 16; its grid losses were measured without PW
- Metric: right by a natural end before the cap or the target length; no forced end | user | an answer found but not ended counts wrong: told beside (held189.py, one length: reach190.py)
