**LATE RESCUE. Target ongoing write error.** Stopping quantization even 4,096 tokens after the qualifying grid saves 630 tokens and raises closure from 75.4% to 95.2%. The frozen threshold is comfortably met. Replacing accumulated state buys much less, with uncertainty spanning zero.

| Contrast | Tokens saved | 95% item-bootstrap CI |
|---|---:|---:|
| HX − ST, future writes | 630 | [458, 798] |
| ST − SW, stored GDN | 166 | [−38, 369] |
| SW − EX, earlier KV | 43 | [−133, 213] |
| HX − EX, total | 839 | [630, 1,046] |

Future writes account for 75% of the estimated total. ST improves mean length on 51/63 items. The earlier step-6b switch also favored ST over HX by 1,422 [1,091, 1,743] tokens, though its population and 8,192-token horizon differ.

**Where the saving comes from.** Across 256 matched prefix-seed pairs, 63 close only under ST, 10 only under HX, 177 under both and six under neither. The discordant pairs contribute 466 of the 630 item-weighted tokens saved. The gap grows from 86 at 1,024 tokens to 248 at 2,048 and 630 at 4,096.

Exploratory text inspection suggests repeated verification and answer preparation. On item 132, HX goes through car and name deductions again while ST finishes checking the clues and closes. Item 154 shows the reverse, with ST debating capitalization. Among 56 ST-only closures where HX actually exhausts its budget, the remaining HX text mentions checking or verification in 54 and JSON or formatting in 50. Yet in 136 pairs surviving 1,024 tokens under both arms, checking appears equally often (97% versus 98%). The difference looks more like failure to finish this behavior than a distinctive new kind of reasoning.

Premature closure looks unlikely to explain the gain. An exploratory exact-value JSON check recovered the gold solution after closure in 58/63 ST-only cases. Seven HX rows ended without `</think>` and receive the frozen cap. Counting their actual lengths still gives 555 [394, 715] tokens saved.

The strongest rival is a general shift in stopping propensity under exact updates. Free continuations cannot identify whether quantization specifically restarts verification or simply delays exit.

```
answer: LATE RESCUE. HX − ST = 630 [458, 798] tokens, versus 839 [630, 1046] for HX − EX.
from: out/s6/s6_c00..c15.jsonl, 1,024 rows. Verified 128 prefixes against 6b HX. Mean seeds then prefixes then 63 items, 10,000 item bootstraps, rng 0. ST-only +520, HX-only −54, both +164.
rival: General stopping-propensity change versus repeated verification induced by ongoing write error. A smaller stored contribution remains possible.
next: Replay identical late verification passages under HX and ST, comparing close probabilities at matched completion cues and ordinary positions. A broad shift favors stopping calibration. Selective divergence around renewed checks favors targeting writes during verification.
```