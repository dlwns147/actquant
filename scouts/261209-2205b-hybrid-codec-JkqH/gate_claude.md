I reject K1 as incremental. Published results already show its central prediction running the other way, and an internal pilot points the same way on its method.

## K1: case against

**1. With nearest rounding, where the dead zone exists, Hadamard helps and helps more at longer horizons.**
- The evidence is K1's own source (2), arXiv:2610.15709 Table 2. It uses a GDN, INT4, nearest rounding and 128-element groups along the key dimension, which is K1's primary cell.
- WikiText-103 PPL for INT4 vs INT4+Hadamard is 36.10 vs 35.23 at 1K, and 79.76 vs 53.71 at 8K. PG-19 at 8K is 220.36 vs 137.94.
- K1 predicts Hadamard has the worst 8K error, with a gap that grows against it. K1 quotes the 8K numbers without noticing they contradict it.
- Limits: the paper does not state the Hadamard axis, and the model is its own 1.3B GDN.

**2. With stochastic rounding, which keeps sub-step writes in expectation, rotation still hurts.**
- arXiv:2611.01864 §4.4 and Fig. 4c test key rotation with one scale per value row, spanning the key axis. This is K1's "key-axis groups" under another name.
- They use stochastic rounding and scales from a full-precision copy. This combines both K1 controls, and the penalty remains on some models. My reading of the figure is about 4.7–7.5x on Qwen3.5 and 1.0–1.6x on GDN, but the figure text was garbled. The text itself confirms only "a rotation penalty in some models".
- K1 says the gap should shrink under stochastic rounding.

**3. The strongest rival is missing.**
- The same section attributes the remaining penalty to **query alignment** (Fig. 5): rotation leaks rounding error into query dimensions that are usually suppressed.
- K1 cites the paper only for scale inflation. Query alignment also predicts that a sparse or native basis beats Hadamard, so a stage-A win would not identify the dead-zone mechanism.

**4. The method side is weak.**
- **Codec:** The estimand uses uniform INT4 on slow-decay heads. E-0072 shows uniform 6–7 b nearest rounding already collapses, and the working codecs are per-head mixed.
- **Remedy:** In E-0067 at GGA@44, unbiased (Weyl) rounding, a direct remedy for lost updates, did not help at 8K (-.05, dev 100).
- **Target heads:** In E-0067 the window's error reduction was larger in **short**-time-constant heads (Spearman -.89). K1 proposes to replace that window with a basis whose gain is in the slow heads.
- **Shared Q:** The byte cost forces one Q across about 32 heads per layer, since a per-head Q costs about 16 b/value at batch 1. Those heads' key coordinates have no reason to align, so a common sparsifying direction is unlikely. This is an argument, not a measurement.

**5. Value.** The best outcome matches GGA+PW-S8 with about 1 b/value less state, or about 1.5 MB per sequence on 4B. It does not exceed the best accuracy. If it loses, the field learns little beyond §4.4.

**Still open:** whether any key basis beats native. No sparsifying basis for a quantized GDN state was found. A revival would need a per-head effect that separates write survival from query alignment, in the mixed-width stack.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "wording-only", parent: "", missing: "", searched: "2026-12-09; 'rotation basis recurrent state quantization Gated DeltaNet rank-one update lost below half step sparse key basis'; 'SPARE recurrent state quantization PCA basis repeated requantization'; 'learned rotation recurrent state quantization write absorbed rounding swamping key basis Qwen3.5 GDN'; 'Hadamard rotation key side recurrent state GDN KDA long reasoning query leakage'; opened 2611.01864 (sec. 4.4, Figs. 4-5; appendix E.2/F not readable), 2610.15709 (Tables 2, 5), 2610.39418, 2612.02307, 2610.15139, 2609.38169, github pytenter/GDN-quantization; internal grep: hadamard / dead zone / lost update / swamp / key-side, E-0064 / E-0067 / E-0072", nearest: "arXiv:2611.01864 sec. 4.4 + Fig. 4c/5 (key rotation, one scale per value row, stochastic rounding, oracle scales; query alignment); arXiv:2610.15709 Table 2 (INT4+Had on GDN, nearest rounding, 128-groups along key); internal: C-0153 (parked, E-0067), C-0155 (parked, E-0072), C-0151 (hypothesized, E-0064 hold)", shown: "Nearest rounding: Hadamard helps and the gain grows with horizon (WT-103 36.10->35.23 at 1K, 79.76->53.71 at 8K), opposite to K1 (axis unstated, 1.3B GDN). Stochastic rounding + oracle scales: a rotation penalty remains in some models (figure reading ~4.7-7.5x on Qwen3.5), opposite to K1's 'shrinks under stochastic rounding'; the authors attribute it to query alignment. E-0067 dev: unbiased rounding does not help at GGA@44, and PW's error reduction is larger in short-time-constant heads while K1 acts on slow ones.", open: "Whether a write-sparsifying key basis beats the native one on a GDN state; not found published, but as designed a win would not separate write survival from query alignment.", reason: "The central ordering and the stochastic-rounding prediction both run against published results in K1's own grouping; the published rival (query alignment) is omitted and also predicts sparse/native over Hadamard; the layer-shared Q must sparsify ~32 unrelated heads; best case matches GGA+PW-S8 with ~1 b/value (~1.5 MB/sequence) less state.", contribution: "If it wins: a layer-shared key rotation replaces the pure-write window at about 1 b/value less state for equal accuracy. If it loses: key-side bases do not help a re-rounded GDN state, close to what 2611.01864 sec. 4.4 already reports for random rotations."}
```

```searches
searches:
- {query: "rotation basis recurrent state quantization Gated DeltaNet rank-one update lost below half step requantization sparse key basis", where: "web", found: ["arXiv:2612.02307", "arXiv:2610.39418", "arXiv:2609.04098", "arXiv:2611.38968", "arXiv:2610.39931", "arXiv:2609.38169"], conclusion: "no write-sparsifying key basis found", date: "2026-12-09"}
- {query: "SPARE recurrent state quantization PCA basis linear attention state rotation repeated requantization error", where: "web", found: ["arXiv:2611.07552", "arXiv:2609.38166", "arXiv:2610.29545"], conclusion: "SPARE uses a fixed state-PCA basis per layer and head; no basis vs requantization-horizon analysis seen", date: "2026-12-09"}
- {query: "learned rotation recurrent state quantization linear attention write absorbed rounding swamping key basis Qwen3.5 GDN December 2026", where: "web", found: ["arXiv:2608.27513", "arXiv:2610.15139", "arXiv:2611.01864", "github.com/pytenter/GDN-quantization"], conclusion: "pytenter repo: Qwen3.5-9B INT8_C128 state, key-side Hadamard raises AIME26 18/60 -> 41/60 (FP state 52/60) at an 81,920-token budget; per-token writeback not stated", date: "2026-12-09"}
- {query: "Hadamard rotation key side recurrent state quantization GDN KDA long reasoning AIME learned rotation query leakage", where: "web", found: ["arXiv:2611.01864", "arXiv:2610.15709", "arXiv:2610.05265"], conclusion: "2611.01864 sec. 4.4 names query alignment as the cause of the rotation penalty left after oracle scales", date: "2026-12-09"}
refs:
- {id: "github:pytenter/GDN-quantization", title: "GDN-quantization (repository)", url: "https://github.com/pytenter/GDN-quantization", verified: true, checked_at: "2026-12-09"}
papers:
- {id: "arXiv:2611.01864", note: "sec. 4.4: key rotation under value-axis grouping and stochastic rounding keeps a penalty with oracle scales in some models (Qwen3.5); attributed to query alignment (Fig. 5). Per-model ratios read from garbled figure text; Appendix E.2/F not read"}
- {id: "arXiv:2610.15709", note: "Table 2 GDN 1.3B WT-103 1K/2K/4K/8K: INT4 36.10/36.49/48.15/79.76, INT4+Had 35.23/34.69/40.92/53.71; nearest rounding, 128-element groups along key; lost-update statistics count B_t only"}
```
