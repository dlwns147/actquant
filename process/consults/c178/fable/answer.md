**A. Fact 2's reading**

It is right only for order and unit on a fixed trajectory. Its hole is that it treats each text's length-to-finish as given.

- **The hole.** The ".80 answers up to the cut token" ceiling assumes a text under .50 would need the same number of tokens as under .80. Fact 3 contradicts this: changing only the state treatment moves results by 6 to 21 points over X at .50 through shorter texts. The negative room at N16 (X beats its own "ceiling" by 3.2 at .50 and 1.2 at .60) hints at the same thing, though both are inside the ±5 noise.
- **Cheapest check (0 GPU-hours).** From existing logs, pair item and seed, and compare finishing token across X .50, X .80, PM-KVQ and PM-KVQ + forgetting. If the arm-to-arm shift exceeds the seed-to-seed shift, the ceiling is not a ceiling.
- **Missing baseline.** Add the unquantised model's finish rate at each target length. Without it, the 24 to 33 % target-length misses at .80 cannot be assigned to the method or to the model.

**B. Root cause of the remaining misses**

The misses are a length problem, not a logit problem: texts that end are 97 % right, so essentially every miss is a text that did not end in time.

- **Tokens.** At .50 the last affordable token is arithmetic: limit minus the 2-bit state, divided by 2-bit KV bytes per token.
- **Logits.** Local log-prob damage, which X prices, is not what binds.
- **Lengths.** What matters is whether the text's finishing time falls before the byte horizon (.50) or the target (.60 and above).

The joint part is this. The state costs constant bytes and the KV costs bytes per token, so a state cut buys a fixed handful of tokens once. But its rounding error does not wash out: fact 4 shows it stays in the 162 long-memory heads, at 25 % after 2,000 tokens. I am inferring from fact 3, not from a direct measurement, that this persistent error delays closing. If so, a state cut is paid for in KV bytes, token after token, and that cost exists only when both stores share one limit. X's price cannot see it, because it measures log-prob damage over 2,048 tokens.

**C. The contribution: rounding-matched retention**

I would derive the state's retention from X's own price instead of adding a forgetting term.

- **Mechanism.** A long-memory head with retention *a* near 1 accumulates each rounding error to roughly (per-merge noise) / (1 − a²). The trained retention is optimal only for a noiseless state.
- **Build.** For each state head and bit-width, take three numbers from the calibration pass X already runs: stored-signal power in price-weighted directions, per-merge rounding-noise power at that width, and mean retention. Choose the one contraction factor that minimises X's price, as lost-signal bias plus accumulated noise. This is a closed-form scalar per head and width.
- **Behaviour.** The factor is about 1 at 8 and 6 bit and falls below 1 only for long-memory heads at 3 and 2 bit. Nothing is hand-set.
- **Unit price.** The price of a state unit becomes this minimised value, so allocation and retention come from one objective.
- **Caveat.** This is forgetting in effect, though derived. You must rule on whether it breaks "no forgetting arms".
- **Nearest work.** Reverse water-filling, Kalman filtering with quantised state and leaky sigma-delta noise shaping; in LLMs, PM-KVQ, Quamba-style state-space quantisation and the forgetting paper of fact 3. I did not search to confirm that nobody has derived retention from quantiser noise.
- **Gain.** The ceiling at .50 is fact 3's gap over X: +5.6 / +20.8 / +18.3. I would expect about half, roughly +3 / +10 / +9. At .60 and .80 I expect little, since the state stays wide.

If this is ruled out, I think no contribution exists in single-text allocation; fact 2 holds there. The one change of setting is the shared pool. A finished text returns its bytes, so the end token is no longer fixed and allocation decides who finishes. The room is X's .80 minus .50: +12 / +10 / +2 points.

**D. First test (about 2 GPU-hours)**

Run 100 N8 items with no memory cut and clean KV, in three paired arms:

1. State at 8 bit.
2. The 162 long-memory heads at 2 bit.
3. Arm 2 with the derived contraction.

Read the share of texts that end before the .50 cut token.

- **Kill the cause:** arm 1 minus arm 2 is under 5 points, meaning state rounding does not lengthen texts.
- **Kill the solution:** arm 3 recovers less than half of that gap, or arm 3 gains under 5 points over arm 2.
