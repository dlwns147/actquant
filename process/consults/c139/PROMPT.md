# Question (one page answer; do not open mine.md; read-only)
Files: experiments/E-0194/code/{sched179.py,con178.py,price164.py}, experiments/E-0194/{verdict178.txt,forecast179_served.txt}, plan.md step 178.
Our method lowers state heads (8>6>4>3>2 bit) and KV heads (4>3>2) in one queue by damage per byte. Price of a state head at a width = half max(I, S) a token (I sum of squared effects of its write errors, S squared summed effect), measured on fixed texts.
Every width has constants (ah, bh, ch) that restore the mean effect of a write: M' = (1+a) M0 + (1+b) D + (1+c) E + noise. A head x width cell whose leftover error after the correction is > .05 (b or c), or a > a quarter of the distance, is taken out of the menu. The user asks whether this is a heuristic. The limits are hand-set; the forecast hardly depends on them (N4 .60: .83 with, .82 without, 1.03 with only the old widths).
1. Was the leftover mean error already inside I and S as measured (which correction constants, if any, were on when p164h prices were measured)? If yes, is the limit double counting or needless? Look at the code (price164h / price164 tools) and say with lines.
2. If not, derive the shortest honest term: damage of leftover (a, b, c) of a head at a token, from quantities on file or from one cheap replay, so that no limit is needed. Say how it adds to max(I, S) (cross term, growth over tokens).
3. The cheapest test that would show the term is right or wrong, with its number.
4. Is it worth doing before the accuracy run of the queue at N4 .60, or not? Say what would change.
