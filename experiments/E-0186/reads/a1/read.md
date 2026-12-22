**Keep accumulation as the leading explanation, and test downstream sensitivity next.** Addendum C meets the frozen **CANCELLATION SUPPORTED** rule, with an important qualification. Under hx, writes already reinforce each other on net. V strengthens that reinforcement despite reducing independent-write error. The records do not support saying V destroys net cancellation.

All gates pass. The matched RTN run is the strongest comparator. Both runs use the same four qwen9 histories, exact 1,024-token prefixes, 256 forced steps, fractional matching and L40S hardware. Earlier pilots differ in matching or hardware. Attribution remains to the codec bundle.

| Metric | hx 3-bit | RTN 8-bit |
|---|---:|---:|
| Baseline accumulated / independent | 1.705 | 5.491 |
| After V | 3.513 | 5.802 |
| V independent change | −29.1% | −32.9% |
| V accumulated change | +46.2% | −29.1% |
| KL rescue V/F | −2.740 | +0.680 |

Paired 95% bootstrap intervals for accumulated change are [+9.8%, +86.5%] and [−37.0%, −16.7%], respectively. Both independent changes and KL rescue signs exclude zero. hx baseline coherence is [1.552, 1.898].

**The reversal holds individually.**

| History | hx accumulated Δ | RTN accumulated Δ | hx V/F | RTN V/F |
|---|---:|---:|---:|---:|
| 9 | +16.9% | −19.2% | −5.54 | +0.67 |
| 10 | +3.9% | −13.6% | −1.73 | +0.66 |
| 11 | +88.1% | −39.5% | −3.02 | +0.71 |
| 12 | +84.9% | −33.6% | −0.41 | +0.67 |

The hx accumulated change progresses from −45.8% to −4.6% to +82.1% across the three read windows. The final 128 reads account for 93.5% of excess KL. History 9, read 229 illustrates this directly: R0 KL 0.012, V 3.411, X 0.010. Live accumulated error confirms replay (+45.2%). X reduces both accumulated error (−72.0%) and KL (X/F +0.827).

**Few heads carry the sum.** The hx median head improves 29.8%, while the equal-layer mean worsens 746%. Layer 0 head 19 holds 13.7% of baseline error and improves under V.

Exploratory decomposition identifies different heads driving harm. Layer 0 heads 26, 29, 3, 14 and 27 contribute 82.2% of the net increase together. All five already have baseline coherence above one. Excluding the ten largest positive contributors reverses the remaining change to −17.4%. Yet layer 0 improves overall on histories 9 and 10 despite substantial KL harm. This weakens a purely magnitude-based causal account.

```text
answer: CANCELLATION SUPPORTED by the frozen rule. hx V raises accumulated error 46.2% while lowering independent error 29.1%. Baseline coherence 1.705 excludes net cancellation.
from: pilotC_qwen9_hx_b3.jsonl and pilotC_qwen9_b8.jsonl, paired histories 9–12, accum.out summed over segments, layers and heads. hx acc 885.15→1293.74, ind 519.25→368.26. RTN changes −29.1% and −32.9%.
rival: Downstream sensitivity determines which amplified errors cause KL harm. Saved scalar read energies cannot establish mediation.
next: In a separate follow-up, selectively restore the dominant amplified heads to R0 during live V and compare late KL against matched control heads. Selective KL recovery supports concentrated accumulation as the driver. Little recovery redirects work toward downstream-sensitive heads and value directions.
```