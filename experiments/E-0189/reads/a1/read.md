**Remove the 32 forced FP16 heads at 7 MB.** Keep 3-bit available, but the reservation explains more than the entire observed accuracy gap on both tasks. The main failure is getting stuck in reasoning until the token cap.

### Attribution

Paired accuracy counts on the same items and seeds, nearest rounding throughout.

| Allocation | MATH /88 | Zebra /546 |
|---|---:|---:|
| G7, published rule | 29 | 132 |
| F3, add 3-bit with heads fixed | 27 | 119 |
| G7M3, add 3-bit and reselect heads | 22 | 93 |
| DPM4, remove reservation without 3-bit | 45 | 364 |
| DB7, remove reservation with 3-bit | 51 | 377 |

The preregistered decomposition gives these percentage-point differences with paired bootstrap 95% intervals.

| Contrast | MATH | Zebra |
|---|---:|---:|
| WIDTH | −2.3 [−10.2, 6.8] | −2.4 [−5.7, 0.9] |
| RESERVE | +27.3 [18.2, 37.5] | +47.3 [43.0, 51.5] |
| RESERVE − WIDTH | +29.5 [13.6, 45.5] | +49.6 [43.2, 56.0] |

F3→DB7 converts 25 MATH and 254 Zebra caps into correct answers, with respectively one and zero reverse transitions. Of those rescued caps, 25 and 244 never reached `</think>`. On `s2m304531`, F3 computes 72 correctly but keeps reconsidering; DB7 boxes 72.

The menu interacts with allocation. Adding 3-bit helps without the reservation by 6 MATH and 13 Zebra answers, while G7M3 loses 7 and 39 against G7. This establishes reservation dominance at this budget, without independently reproducing E-0177’s larger population or establishing a superior cost model.

### Why quad finishes wrong

**228/546 = 41.8% of Zebra**, or 36.0% of all 634 items. Of 228 failures, 223 lack a scorer-recognized solution.

Exploratory text inspection found 150 without a quoted `House 1` field, including 102 valid reasoning-only JSON objects. `s2fz187000` correctly assigns both cars in prose but omits the grid. Another 65 contain an independently decodable, exactly correct `solution` object inside malformed output, including `s2fz187001` with a missing comma.

Quad converts 172 nearest caps and 53 nearest successes into finished errors. Even crediting every finished error gives 386/546, below matched HX1017+quad’s 469/546. Exact state reaches 513/546. Formatting alone cannot close that gap.

```text
answer: Removing the reservation gains 24/88 MATH and 258/546 Zebra over F3, exceeding the total DB7−G7 gains of 22 and 245.
from: E-0189/results/pu_{n-G7,n-F3,n-DB7,n-G7M3,n-DPM4,q-G7M3,HX,EE}_{math,zebra}.jsonl on the cluster asset mount, paired by ID and seed. Texts in rows_*.jsonl. DOMF = DB7−2F3+G7.
rival: Menu interaction remains real. Quad's omitted grids may conceal reasoning errors as well as serialization failures.
next: Retain reservation-free DP. Blind-grade the 150 grid-absent saved answers against gold from prose. High recovery supports constrained answer formatting; low recovery favors addressing reasoning degradation. Neither outcome overturns HX's allocation advantage.
```