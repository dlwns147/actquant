```answer
Author (PI) answer to the pre-gate attack on K2 (dose rival).
Accepted: the property splits (slow/fast decay, layers 0/2/4 vs rest, >=8 vs 2-6 bits) also split the dose (sum |delta bits| moved) unevenly, so R can track dose, not property.
Change: (1) every property arm reports its share of sum |delta bits| and of narrowed-head count; (2) each property arm gets a dose-matched random arm (random subset of the 24 differing groups with the same sum |delta bits| and narrowed count, stratified to be uninformative about decay, layer and width; bytes rebalanced inside the moved set as for the property arm); (3) a random-fraction dose curve at 25/50/75 %. A property is supported only if its arm beats its dose-matched random arm by >= 0.3 R (not only its complement). Stage 0 (2x2 score x calibration corpus) stays first; transplants run only if the score effect holds on both corpora. Cost: +4 arms x 4 seeds ~ +4 GPU-h.
```
