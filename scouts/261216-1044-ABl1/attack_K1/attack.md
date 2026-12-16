```attack
Rival: the gain from swapping the prefix comes from where the reasoning has got to by the handoff, not from the DG82 state map. The measurements would still come out as WIN predicts.

Mechanism. Score is final-answer accuracy at a 16,384-token cap, and a capped answer scores zero. The loss is largely cap-and-loop loss. At 4,096 tokens, the DG82 donor's prefix is on average further along. It has fewer restarts and loops and has already committed to a solution path. The DW82 recipient is damaged equally after the handoff, because it applies its own per-step writeback for the remaining 12K tokens. Two things follow.

- The prefix swap hands over progress. That leaves more of the cap for finishing, so it recovers accuracy.
- Rebuilding the cache does almost nothing. The FP32 replay is re-encoded into the same DW82 layout, so the recipient starts from nearly the same state it would have had. The recorded E-0120 decay (state difference 39% at +512 tokens, 19% at +2K, next-token KL excess below 1%) suggests the handoff state barely matters after a few hundred tokens. So rebuild ≈ 0 does not show the cache is innocent. It shows the damage is created after the handoff, which the candidate itself says stays possible.

Expected numbers on eligible items (native DW82 = 70, native DG82 = 75.7, matching the 5.7-point deficit):
- Prefix swap alone: 74.
- Rebuild alone: 70.5.
- Both: 74.5.
- Prefix advantage over rebuild: about +3.5 to +4. With a bit more progress effect it clears +4, and the paired lower bounds stay above zero at 480 items.
- Replay parity and the FP32 oracle pass. Cap hits fall in the prefix arms, and the gain comes from completed correct answers, so every secondary check agrees with WIN.

This is not the candidate's own counterexample. That one needs the cache to matter. Here neither the prefix's map-induced path nor the cache is needed. Any more-progressed prefix would give the same gain, whoever produced it.

Separating intervention. Add a donor arm: DW82 prefixes from other seeds of the same items, matched to the DG82 prefixes on progress at 4,096 tokens. Match on a prefix-only progress proxy (a stage marker, a boxed candidate already written, or the loop/repeat fraction). Do not match on outcome. Alternatively use a bf16-teacher prefix.
- If matched DW82 prefixes recover about as much as DG82 prefixes (≥ ~3 of the ~4 points), the cause is progress or cap budget, not the state map's path. Nothing about which prefixes the map reaches is established.
- If the matched DW82 prefixes recover ≤ 1 point while the DG82 prefix recovers ≥ 4, the token-path account holds.

Without this arm the planned crossed design cannot tell the two apart, because DG82 and DW82 prefixes differ in progress as well as in provenance.
```
