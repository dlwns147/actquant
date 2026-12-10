**K1 — REJECT as posed. K2 — MERGE into parked C-0159.** Neither warrants a new claim ID. K1 asks a consequential question, but its strongest positive result would still admit a published explanation. K2 identifies a useful contrast in trajectories that C-0159 has already generated.

### K1 · Why slow recurrent heads need precision

The most consequential evidence is the decay paper’s **16K** result. On Qwen3.5-4B MATH-Dev, doubling decay across all heads at full-precision state raised accuracy **12.5 percentage points** and reduced unfinished responses from **17% to 9%**. The candidate cites the much smaller accuracy change at 34K, yet proposes a 16K verdict. The published intervention covers all heads, so the slow-head-only result remains open. It does establish a rival effect larger than K1’s eight-point win threshold at the proposed cap. [Forget Faster, Think Shorter, §3 and Appendix C, Table 10 and accompanying budget analysis](https://arxiv.org/html/2611.40077v1)

A common shortening of reasoning can yield an eight-point accuracy gain in the low-bit arm and almost none at full precision if more otherwise-correct low-bit answers lie just beyond 16K. That outcome passes K1’s precision-specific test even when shortening works identically in both arms. Zeroing a slow head’s readout also removes its useful signal and its error together. A tie against an already damaged head gives no estimate of the value of its clean readout. These ambiguities persist even with exact accuracy measurements. At the proposed 240 problems, the stated six-to-seven-point half-width also exceeds the five-point full-precision tolerance, which is judged only by a point estimate.

The strongest allocation account already prices error persistence explicitly. STEPQuant Eq. 8 weights reconstruction distortion by lifetime. GGA weights the residual by sensitivity to future loss. Either can assign extra bits to a head that carries both valuable content and persistent error. The Nemotron slowest-octile result measures the effect of changing the rounding rule on excess generation length. That same octile accounts for **49%** of the teacher-forced KL in the paper’s protection test. Neither observation measures dispensability. [STEPQuant, §3, Eq. 8](https://arxiv.org/html/2609.38169v1) · [GGA, method and long-generation comparisons](https://arxiv.org/abs/2610.39931) · [Lost in Rounding, Table 5](https://arxiv.org/html/2611.12127v1)

E-0074 genuinely leaves the decay intervention open. It tested **which heads receive bits** at 5.78 bits per value. Slow protection beat fast protection by 16 points greedy and seven sampled, while GGA+PW beat the time-constant-blind allocation by 26 points greedy. A K1 win would establish that a checkpoint edit helps the fast-protected arm finish correctly under a cap. It would leave both the reason for that gain and the case for replacing GGA+PW unresolved. A loss would rule out that specific edit as an eight-point remedy. It would leave useful-content and persistent-error explanations viable. [E-0074 outcome](knowledge/outcomes.jsonl)

### K2 · What the progressive KV schedule buys

**C-0159 is the parent.** Its question is how much of a progressive schedule’s long-reasoning advantage is carried by the early text or the stored history. E-0078 already ran K2’s two natural trajectories on the same 120 hard-MATH problems, with the same W4/PACE48 setup, 8K switch and 16K cap. Progressive beat static KV2 by **10.8 points [3.3, 18.3]**, with 17 progressive-only and four static-only correct answers. The raw runs were retained. Their lengths and verdicts suffice to estimate the original-seed contrast on problems still open in both arms. The record reports no such estimate. E-0077’s **27.4-point** both-open gap on GSM8K compares *continued KV4* with continued KV2, so it cannot supply that answer. C-0160/E-0079 is the related, running inherited-versus-current-read investigation. E-0078 gives the more direct parentage. [E-0077 and E-0078 outcomes](knowledge/outcomes.jsonl) · [C-0159 and C-0160 status](HISTORY.md)

The strongest objection is that **still generating at 8K and still on a correct reasoning path at 8K are different conditions**. Suppose a KV2 read has a fixed per-token chance of producing a wrong intermediate result. An affected run can remain open at 8K and carry that mistake in its text. The progressive prefix can then win on both-open problems even though the risk at each read depends solely on current precision. Conversely, a mean difference near zero can hide offsetting benefits and harms. It bounds the *net accuracy benefit* of the early history for those paired survivors. It cannot establish that finish times suffice to choose a switch point. The replay cells can distinguish a text effect from a combined cache-and-recurrent-state effect. They cannot assign the latter to KV rows alone.

Published work leaves this narrower contrast open. PM-KVQ §3.1 shrinks the cache as memory fills, and §4.3.1 compares ways to shrink stored values. Its evaluation retains a protected sink and recent window. The prefix-continuation study does cross prefix source with reader, but Table 5 samples still-generating traces separately by source and measures termination under weight compression. Neither passage predicts a ten-point correct-answer gap on K2’s paired survivors. [PM-KVQ, §§3.1 and 4.3.1](https://arxiv.org/html/2505.18610v1) · [PM-KVQ release, evaluation configuration](https://github.com/thu-nics/PM-KVQ#quantization-and-evaluation) · [How Compression Breaks Long Chain-of-Thought, Table 5 and Appendix](https://arxiv.org/html/2612.11997v1)

A positive survivor difference would show that early precision has value extending past the switch on jointly unfinished problems. A tight upper bound below six points would limit the average size of that benefit at this switch. Both outcomes belong in C-0159. Its existing report already judged the carrier contrast unaffordable at a 4.5-point half-width. K2’s presumed 200 eligible problems and roughly six-point half-width do not establish that the equivalence decision is attainable. With that width, even a point estimate of zero would sit at the proposed boundary. [E-0078 outcome](knowledge/outcomes.jsonl)

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-10; GatedDeltaNet slow heads, doubling decay, A_log, memory lifetime, decay-aware mixed precision, rounding floor, slowest-octile rounding; internal head protection, decay, retention and update-direction allocation"
  nearest: "arXiv:2611.40077 §3 and Table 10 budget analysis; arXiv:2609.38169 §3 Eq. 8; arXiv:2611.12127 Table 5; C-0157 parked, E-0074 feasibility done; G-0165 killed for direction-based allocation"
  shown: "Full-precision all-head decay already gains 12.5 points at the proposed cap. Lifetime-weighted error is already an allocation objective. E-0074 tested slow versus fast bit protection and found GGA+PW stronger; it did not edit decay. G-0165's gradient-matched revival condition is unmet for any replacement allocation claim."
  open: "Whether shortening slow-head retention improves low-bit reasoning through shorter error persistence, independently of changes in completion and useful memory."
  reason: "A common shortening effect with different completion headroom can satisfy the win rule. Muting a damaged head removes signal and error together. The strongest allocation accounts permit both to matter."
  contribution: "Resolving the root question would tell codec designers when changing learned retention can substitute for storing a more accurate state. The proposed win establishes a capped-accuracy remedy on one allocation; a loss rules out that remedy."
- id: "K2"
  verdict: MERGE
  class: moderate
  pattern: "split"
  parent: "C-0159 (parked), progressive KV accuracy carried by early text versus cache history; E-0077 and E-0078 feasibility done. C-0160/E-0079 is related and running."
  missing: ""
  searched: "2026-12-10; progressive KV quantization, early completion, cumulative error, bit-width shrinking, requantization, surviving prefixes, prefix replay and quantized continuations; internal survivor, both-open, carrier, written history and inherited versus read damage"
  nearest: "arXiv:2505.18610 §§3.1 and 4.3.1 and release evaluation configuration; arXiv:2612.11997 Table 5 and prefix sampling appendix; C-0159/E-0078 exploratory done, C-0160/E-0079 running"
  shown: "E-0078 tested the same natural progressive and static trajectories at matched cap KV peak and retained the raw runs. E-0077 tested both-open static continuations at different read precisions. Published prefix swaps test termination under weight compression."
  open: "The paired correct-by-16K difference on E-0078's jointly open runs, and how much survives replay of fixed text with cache and recurrent state rebuilt."
  reason: "The natural-arm survivor contrast is a restriction of E-0078's tested comparison. The replay cells refine C-0159's carrier question. A current-precision per-token risk can itself write persistent mistakes before the switch."
  contribution: "A positive contrast establishes an early-precision benefit that survives the switch on jointly unfinished problems; a tight null bounds that benefit for this schedule and population."
```