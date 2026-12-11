## PI-20 loop-triggered KV precision promotion
- title: When a long-thinking decode enters a repetition loop under low-bit KV, does temporarily widening the high-precision recent window (paid from the shared pool) and holding it until the loop exits recover the capped items that static and progressive allocations lose, at equal measured peak?
- root_question: E-0097 (audited kill): allocations chosen by four different scores land at 70-72% vs fp 85%; the swaps are capped <-> correct (29 vs 28); E-0091 / E-0100 greedy: KV2 failures are cap_open_think+loop. Is loop onset a detectable, KV-precision-caused event that a runtime policy can reverse?
- contribution: Method: a runtime trigger (n-gram repeat ratio / entropy collapse over the last 256 tokens) that promotes the most recent W tokens' KV from 2-3 bit to 8/16 bit (re-encoded from a bf16 shadow ring of the last W tokens kept only while the trigger is armed) for the duration of the loop; bytes are borrowed from a pool reserve sized into the tier. Win = fewer caps and higher accuracy than PM-KVQ (E-0098 challenger) and the best static allocation at the same measured peak.
- source_type: our observation
- source: E-0097 results/tables.md (failure types, capped <-> correct swaps); E-0091 KV2 repetition loops; E-0100 greedy (cap+loop counts); E-0087 KV2 doubles median output length.
- first_pass: PI 12-12, not gated. Novelty to check: loop / repetition detection in reasoning decoding (e.g. ThinkLess, early-exit, DEER), KV precision promotion on demand (Kitty precision boost, QEvict reactivation).
- thesis: T-4 (hybrid KV), T-1 (mechanism of the benchmark: termination).
- hypothesis: loop onset follows a window of reads whose low-bit error flips near-tie top-2 choices; restoring precision on the recent window breaks the attractor more often than it would at random times.
- rival: (1) the loop is set by the trace content, not by KV precision: promotion at a matched random time recovers as many; (2) PM-KVQ already keeps recent tokens at 16 bit, so the recent window is already precise and the gain is zero.
- estimand: paired accuracy and cap rate on 400 MATH L3-5 items (E-0097 units), Qwen3.5-4B W4, 32K, at the E-0098 tier.
- poc: on E-0097's KV2 rows that hit cap+loop, replay from the loop-onset prefix with (a) promoted recent window, (b) matched random-time promotion, (c) no change; 8 samples per prefix; outcome = finish within 4K and answer correct.
- win_kill: WIN: (a) - (c) finish rate >= +15 points and (a) - (b) >= +10 with lower bounds > 0; KILL: (a) - (b) upper bound < +5.

## PI-21 termination-hazard calibration score for KV width allocation
- title: Allocate per-layer K / V widths by their effect on the end-of-thinking hazard (log-probability of emitting </think> and the answer at positions where the fp trace closes), measured on calibration traces, instead of token-averaged dNLL.
- root_question: E-0097 showed that dNLL-based scores (short KL, long dNLL) pick allocations that differ but score the same; the loss is termination. Does a calibration score aimed at the closing positions rank allocations by their cap rate?
- contribution: A search METRIC (CHARTER §1, not a J variant): teacher-forced change in the closing hazard at the fp trace's own closing region plus its loop-entry hazard (probability mass on repeating the last n-gram), computed per candidate allocation; used inside the same knapsack / grid. Win = its pick beats the dNLL pick and PM-KVQ at equal peak.
- source_type: our observation
- source: E-0097 (score choice moves nothing; termination is the loss); E-0096 p4 (teacher-forced dNLL under-predicts free-generation harm); E-0098 calibration traces (48 fp traces with their closing positions).
- first_pass: PI 12-12, not gated. Novelty to check: termination / stop-token calibration in quantization (none known), reasoning length control under compression.
- thesis: T-1 (per-benchmark mechanism score).
- hypothesis: the closing hazard concentrates in a few layers' K precision; dNLL averages it away.
- rival: the hazard change is proportional to dNLL across allocations (rank correlation ~1), so the pick does not change.
- estimand: first, on the E-0097 candidate allocations already decoded (6 arms x 400 items), the rank correlation between each score and the measured cap rate; then the contest.
- poc: compute the closing-hazard score for the E-0097 / E-0098 arms on the 48 calibration traces (CPU / 1 GPU-h) and correlate with their measured 400-item cap rate and accuracy (6-10 arms): no new decoding.
- win_kill: first test WIN: Spearman(score, cap rate) >= .8 while dNLL's is <= .4 on the same arms; KILL: both within .2 of each other.
