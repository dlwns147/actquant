**STRONG. Proceed with P2 and PW.** A8 recovers 114% of the observed HX-to-exact length gap while improving accuracy. The recovery is overwhelmingly a Zebra result. Keep the frozen pooled decision, but report the head-group contrasts separately by task.

### Paired results

All 634 raw triples match on prompt tokens, seed, generation limit and gold. I verified generated lengths and stopping flags against the graded rows.

| Metric | HX1017+quad | A8 | Exact |
|---|---:|---:|---:|
| Mean tokens | 7,499 | 5,949 | 6,145 |
| Correct | 531 | 575 | 586 |
| Capped | 92 | 56 | 47 |
| Finished wrong | 11 | 3 | 1 |

The frozen paired bootstrap gives **GA = 1,550 tokens [1,300, 1,798]**, comfortably clearing 677. Accuracy improves 6.94 percentage points [4.42, 9.46] against HX.

A8 is **not distinguishable from exact on any pooled primary metric** at the frozen 95% level. A8 minus exact is −195 tokens [−405, 10], −1.74 accuracy points [−3.47, 0], and +1.42 cap points [−0.32, 3.15]. This leaves meaningful accuracy harm possible.

Zebra saves 1,808 tokens/item against HX and gains 37 correct answers. Math costs 54 extra tokens/item and gains seven correct answers. Among 474 Zebra pairs that both finish, A8 saves 781,500 tokens, including 749,045 before `</think>`. Shorter reasoning carries the recovery even without cap transitions.

### The 21 A8-only caps against exact

All 21 are correct under exact. Twelve also cap under HX, marked **\*** below. IDs share the indicated prefix.

- `s2fz187` — 142*, 296, 325, 412*, 455, 460*, 471*, 473*, 525*, 530*, 533.
- `s2m` — 304999, 305594, 305625, 306122, 306136*, 306249, 306728*, 306962*, 307047*, 307072*.

Nineteen never emit `</think>`. The other two, 306122 and 307047, leave only 117 and 749 tokens for their unfinished answers. Decoded tails show renewed case analysis, verification and second-guessing. For example, 187455 is drafting JSON inside reasoning, while 306249 explicitly reopens a projection calculation.

**Exploratory:** A8 caps on 3/488 exact finishes below 8,192 tokens, 8/73 between 8,192 and 12,287, and 10/26 above that. Limited remaining budget explains much of the vulnerability. Conversely, A8 finishes 12 exact caps. Sampling-path variation remains a credible rival to systematic residual codec damage.

```text
answer: STRONG. HX−A8 = 1,550 [1,300, 1,798] tokens versus 677 required. A8 gains 44 correct over HX and trails exact by 11.
from: out/s5/A8_0?.jsonl, out/ex/ex_0?.jsonl, out/s2/HX_s2*_0?.jsonl and results/pu_{A8,HX,EE}_*.jsonl. Paired savings = (987,408 Zebra − 4,775 math)/634. Bootstrap 10,000, rng 0.
rival: Residual 8-bit error versus ordinary trajectory variation on long items remains unresolved.
next: Run frozen P2/PW. Positive G2−GW CI favors two-bit heads, negative favors wider heads, overlap leaves priority unresolved. Require accuracy recovery and use interaction to decide whether additive head pricing is justified.
```