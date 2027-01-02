# Facts for round i55 (measured; no reading of ours)
USER, newest: "kl기반 점수 말고 다른 거 해보는 건 어케됬는데 관련 연구는 찾아봤나?" "목표에 대해서 무슨 근거로 하겠다는 말이 없잖아" "근본적인 원인이나 해결책을 찾는 방향이 아니잖아" "왜 또 이상한 곳으로 빠지는 거지?"
## Pairs at equal memory, .50, Qwen: answers against closeness
| pair (first - second) | answers, points | KL / own-text divergence |
|---|---|---|
| once in 9 writes - every write, 8K | -7.0 [-10.5, -3.5], four draws | KL on given texts about half; own text -2.05 [-2.43, -1.68] of 5.7 m nats: says once in 9 is better |
| GGA+PW head order - our order | 8K + 16K +3.75 [0.9, 6.6]; over 4K, 8K, 16K +1.1 [-1.6, 3.8] | own text +.59 [.35, .83] of 5.0: says worse |
| method - KV price x 4; - KV heads permuted; - PM-KVQ @5 | +4.5; +3.8; +7 to +14 | right order |
Rolling write with nothing lowered: stored error smaller than every write, answers -17.4, length x 1.097. Once in 9, nothing lowered: -4.5, x 1.033. Every write: level with the exact state. Share of a slow head's writing lost at 8 bit: every write .16, rolling .33, once in 9 .12. Change of the log-prob of ending on own text: about 0 in all pairs.
Almost all differences are texts that do not end inside the memory; among texts both end, content differs by about 1 point or less.
## Scores that are not closeness, run so far
agreement of a plan's own two answers: +7.1 [4.8, 9.4] pooled, but +1.9 once all draws end; at one common deadline before any text ends 0.0 [-4.0, 3.8] right, +3.7 [-1.7, 9.3] agreement: parked; cost of pricing one unit 243 GPU-h. Superseded against still valid value: no head tells them apart (+.008 [-.013, .028]). Share of a fact carried by the state alone 3.4 to 3.9 %. Half life of a head as order: dead. Free texts end or not, per head: noise. Perfect choice among four saved orders, both ended: +0.75 [0.12, 1.50].
Never run as a score: loop gain / growth rate of a head's error; time correlation of an error's effect; anything read online from the present queries for KV and state together.
## Related work read today (beside the papers on file)
- 2611.10096 CoMixKV: bits from an attention-error bound on recent queries, keys, values; no gradient, no calibration; per layer and agent, changes while decoding; AIME25; no state.
- 2612.50297 Rounding errors and bit allocation in Mamba: Fisher block / row / diagonal scores of WEIGHTS; proves that a score from Fisher diagonals alone can be far off when errors add with sign; after rotation the gradient score rose while measured KL fell. Static, no state, no long generation.
- 2609.30950: observability Gramian weights the state's distortion, no calibration data; NLL only.
- 2606.00206: in up to 52 % of failures the quantized reasoning model had reached the right answer and did not commit; accuracy against length rho -.73; KL largest at hesitation tokens.
- 2607.08032: information bottleneck view of what to keep; no widths chosen by it.
Steps 434 (KV never cut while the state falls, KOR) and 435 (exact state on Falcon-H1R) are running and end by about 16:45; they measure room, no cause.
LIMITS: widths KV 2 3 4, state 2 3 4 6 8 + PW, caps .50 .60, tasks as set; units single heads; no right / wrong labels in a score; a score whose basis is that texts end sooner is not wanted unless general; no new ceiling runs. About 75 GPU-h left.
