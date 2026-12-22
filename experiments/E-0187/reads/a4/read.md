**Target the later write rule.** State error matters even with identical text, and stopping quantization at the solved boundary removes more than the entire observed excess. Replacing the accumulated GDN state actually lengthens the continuation.

Across 80 Zebra items × 3 paired seeds, the frozen 10,000-item-bootstrap analysis gives:

| Contrast | Mean extra tokens | 95% CI |
|---|---:|---:|
| TOTAL · HX − EX | +939 | [623, 1,251] |
| Later writes · HX − ST | +1,422 | [1,091, 1,743] |
| Stored GDN · ST − SW | −485 | [−760, −205] |
| KV history · SW − EX | +3 | [−246, 247] |

Only later writes meet the naming criterion. Their effect is positive on 67/80 item means and across all three seeds. The negative stored-state contrast suggests that the existing GDN state helps continuation on HX’s text under exact updates. Whether that reflects adaptation to the history or an interaction with the switch remains unresolved.

**Exact state on HX text is substantially shorter.** EX averages 3,577 tokens against resampled HX’s 4,517 and original HX’s 4,531. Original EE averages 3,691 on these same items. EX minus original EE is −113 [−552, 315], descriptive because the prefixes and sampling differ. The original matched HX−EE gap is +841, consistent with the broader 477-pair comparator of +871.

**The excess builds late.** HX−EX grows from +51 at horizon 2,048 to +265 at 4,096 and +939 at 8,192. EX/SW/ST/HX close in 238/237/239/213 of 240 continuations. Both-close pairs contribute +563 of the +939 overall difference. Three early HX stops without `</think>` receive the frozen cap. Counting actual lengths instead reduces TOTAL by only 14 tokens.

Exploratory text inspection finds repeated verification. HX adds 51.4 repeated correct cell assertions per continuation versus EX, 1.7 false assertions and essentially zero newly correct cells using `textfail187.py`. Item 510 seed 0 revisits assignments and rederives the same correct grid over 7,265 versus 1,457 tokens. The reverse occurs on 253 seed 0. Even among 186 pairs where both final JSON grids match gold, HX averages 655 extra tokens.

The cheapest next experiment is a timed switch on these same prefixes, alternating exact and deployed updates before versus after the first 2,048 continuation tokens. This separates early damage with delayed consequences from continuing damage during verification.

```
answer: STATE_MATTERS. HX−EX +939 [623,1251]. WRITES +1422, GDN −485, KV +3.
from: out/s6/s6_00..19.jsonl, 960 matched rows. 4516.85−3577.40 = 1421.94−485.03+2.55 tokens, rounded. Original rows_{EE,HX}_zebra.jsonl matched through results/boundary187.json.
rival: Early write errors may initiate persistent rechecking. The present contrasts cannot localize causal timing or distinguish stored-state adaptation from a switch interaction.
next: Cross early and late exact updates at +2048. Early rescue favors preventing initiation, late rescue favors protecting verification writes, both favor sustained protection.
```