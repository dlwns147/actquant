You are an independent researcher. Make ONE fundamental proposal, and a second only if it rests on a different cause. Write in English, at most 1,400 words.
GOAL. A hybrid language model (gated linear attention or Mamba-2 with a recurrent state, beside attention layers with a KV cache), weights fixed at 4 bit, writes a long answer inside a FIXED memory. As the text grows, the precision of KV heads (4, 3, 2 bit) and of recurrent-state heads (8, 6, 4, 3, 2 bit) is lowered step by step. Wanted from us: (1) a score and a search that decide which state head and which KV head goes down, when, to how many bits; (2) a quantization method for the state while its widths fall.
STATE EQUATION. S_t = A_t S_(t-1) + B_t, A_t = a_t (I - beta k k^T), B_t = beta k v^T; coded again after every write. Eight newest writes wait beside it (published PW).
READ in this folder: user_words.md (the user's own words bind), CHARTER.md, tried.md (what was tried and how it ended), facts55.md, facts56.md, facts57.md (measurements), s1 to s5 (related work already read). Do not propose what these already answered. If you can search the web, look for related work in any field and give links; say which pages you opened and which you only know from memory.
THE USER EXPECTS the chain: related work -> fundamental gap -> hypothesis that could be false -> solution -> method. Small variants, hand-set constants, wider settings (other widths, caps, tasks), token positions, eviction, and mere measurements of what is left are refused.
WRITE
1. Root cause: why has no score or state code of ours given better answers than simple published pieces? Give the mechanism as an equation, and the measurements for and against it.
2. Gap: the nearest published works (links) and what all of them assume that is wrong here.
3. Hypothesis, with the number that would refute it.
4. Method: the equations, what is computed when, its cost in bytes and time, which of (1) or (2) it serves.
5. The cheapest test that kills it, first on saved outputs, then at most 10 GPU-hours; what result you forecast.
6. The largest gain it could still return, with the measurement it comes from. If the measurements leave no room, say so and say which assumption of ours made the room vanish.
7. The strongest argument against your own proposal.
