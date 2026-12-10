One gap survives, in a narrower form. The second gap from stage 1 is dropped.

**What died and why**
- **Stage-1 gap 2 (KV error carried forward by the recurrent state, so KV and state budgets can't be split per memory): dropped.** E-0079 already finds that on 4B reasoning text, KV2's cost "is the 2-bit read itself". E-0082 finds the KV-carried tail of state error is about 0 at GGA's widths, and E-0068 finds the state codec makes no difference on top of W4+KV4. My test would only repeat that question in free generation instead of teacher forcing, which is a variant.
- **Stage-1 gap 1 (error energy vs bias): kept but changed.** E-0065 parked a related claim (C-0152): zero-byte correction of the constant Jensen softmax bias of KIVI KV2 keys recovered about 0 of the dev gap. So the "mean offset" form of the bias account (SealKV) is mostly refuted for KIVI on this hybrid, and I removed SealKV from the sources. What remains, and what C-0152 never tested, is whether the *deterministic correlation* of rounding errors matters, as opposed to their mean or their energy.
- **Counterexample test changed the contrast.** Gaussian noise matched element-wise could have a different attention-logit error from RTN error that is correlated across channels within a group. That would let the win rule fire while the energy account is true. The control is therefore matched on attention-logit error RMS (q·e on calibration queries), not element-wise RMS.

```gaps
gaps:
- title: "Is low-bit KV's long-generation failure (loops, non-termination) an error-energy effect, or caused by deterministic, correlated rounding?"
  root_question: "When 2-bit KV makes reasoning models loop or fail to terminate, is the damage set by error energy alone, as the field's account says (errors committed once, read through a softmax), or by the deterministic correlation of rounding errors, which a zero-byte decorrelation would remove?"
  contribution: "If it wins: at equal bytes, deterministic 2-bit KV rounding causes loops and non-termination that equal-energy random error does not, and position-seeded subtractive dither recovers most of the KV4–KV2 long-reasoning gap at zero extra bytes. This would reprice KV bits in every W/KV/state allocation (on 4B serving, KV2 saves about 8 GiB, E-0068/E-0080) and change what KV codecs optimise. If it loses: the published energy account is confirmed in closed-loop generation, and bits (or transforms that lower energy) remain the only lever."
  source_type: "bridge (our observation x a paper's account)"
  source: "(1) arXiv:2611.38968 §7.1: equal-RMS Gaussian noise costs +1.061 vs +1.105 nats for quantization ('for the KV cache only the error energy matters'). This was teacher-forced at KV4/S4, and the same paper's KV2+S8 GSM8K is 0.030 with no mechanism given. Removing it leaves no published rival. (2) E-0087 (4B MATH 32K: KV2 55.0 vs 87.5, median output 22.4K vs 11.3K), E-0077 (KV2 loss concentrated in runs still open at 8K), E-0091 (dense Qwen3-8B: KV2 failures are repetition loops on html_to_tsv and unfinished search on countdown; cap .792 vs .444). Removing these leaves no closed-loop failure to explain, and the endpoint would revert to teacher-forced NLL. (3) E-0065 / parked C-0152: removing the mean (Jensen) bias at zero bytes recovers about 0. This is why the hypothesis is about correlation rather than offset; without it the gap would duplicate C-0152. (4) arXiv:2609.39185: low-discrepancy dither beats SR on recurrent-state caches (KL −11 to −49%). It supplies the zero-byte method arm; removing it changes the arm design only, not the question."
  first_pass: "Stage-1 gap 1. Stage 2 removed the offset/SealKV form (refuted by E-0065), added the attention-logit-RMS matching control, and swapped the teacher-forced endpoint for loop and cap endpoints already observed in E-0087/E-0091."
  thesis: "T-4 (hybrid W/KV allocation, where KV bits are the lever per E-0068). It also bears on the dense W+KV lane through E-0091."
  hypothesis: "Deterministic RTN maps similar keys and values (repeated phrases, recurring reasoning steps) to identically biased codes. The attention perturbation is then the same across the rows and steps that a loop revisits, so it adds up coherently rather than averaging out, which raises the hazard of loop onset. Prediction: at equal attention-logit error RMS, committed independent Gaussian noise and subtractive position-seeded dither each cut the KV2 cap-hit rate and recover ≥50% of the KV4–KV2 accuracy gap. The deterministic arm's excess loop hazard should grow with prefix repetition (2612.11997 metric)."
  rival: "Energy account (2611.38968 §7.1): at matched attention-logit error RMS, RTN, committed Gaussian noise and dither give equal accuracy, cap rates and loop hazard (difference ≈0) in free generation as well."
  estimand: "Paired accuracy difference (noise-matched arm − RTN KIVI-2), as a fraction of the KV4 − KV2 gap, on long-thinking items. Secondary: difference in cap-hit rate."
  poc: "Qwen3.5-4B, KIVI-2 (per-channel keys, Hadamard as in E-0091), weights W4 and state PACE48 fixed, packed engine with per-row coordinates (E-0093 fix). 200 hard MATH L3-5 items, thinking at a 16K cap. Arms: KV4, KV2-RTN, KV2+subtractive dither (zero bytes), KV2-RTN error replaced by committed Gaussian noise scaled per layer/head to the RTN logit-error RMS on calibration (non-verdict) queries. Arms are equal in resident bytes. Scorer: answer exact match plus cap and loop flags. Precision: E-0078 gave ±.075 at n=120, so about ±.06 at n=200, against a KV4–KV2 gap of .14–.27 (E-0077/E-0084). Replication arm: dense Qwen3-8B countdown 8k, n=72 (E-0091 cells). Roughly 20–25 A100 GPU-h, within the 64 cap; one-item smoke run first."
  win_kill: "WIN: the noise arm and the dither arm each beat KV2-RTN with paired 95% lower bound >0 and point estimate ≥50% of the (KV4 − KV2) gap, with logit-error RMS matched within 5%. Basis: half the gap is about 0.07–0.13, above the ±.06 resolution. Consequence: dither enters the KV menu as a free codec, and KV2 bytes are repriced in T-4 allocations. KILT: the noise arm is within ±0.05 of RTN with the interval excluding ≥50% of the gap. The energy account then holds in closed loop, the correlation family is closed, and KV bits stay the only currency. MIXED: noise ≈ RTN but dither > RTN. Dither then acts through something other than decorrelation; report it as a method lead, not a mechanism."
```

```searches
searches:
- {query: "quantized KV cache repetition loop onset hazard long chain-of-thought 2-bit KV non-termination mechanism December 2026", where: "web/arXiv", hits: ["arXiv:2604.10044 LoopGuard", "arXiv:2505.18610 PM-KVQ", "arXiv:2510.01290 ThinKV", "arXiv:2512.19206 MixKVQ"], open: "no measured loop-onset hazard under quantized KV; MixKVQ asserts error accumulation without testing it"}
refs:
- {id: "arXiv:2512.19206", title: "MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning", url: "https://arxiv.org/pdf/2512.19206v1", checked: "2026-12-10"}
- {id: "arXiv:2510.01290", title: "ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models", url: "https://arxiv.org/html/2510.01290", checked: "2026-12-10"}
papers: []
```

**What I could not verify:**
- **Joint paper noise control:** I read it through a summary of the HTML. Whether its Gaussian noise was committed once per row or redrawn per read is not stated in what I saw.
- **SealKV and 2609.39185:** I saw only abstracts or search snippets.
- **LoopGuard:** only the abstract.
- **2612.11997 loop-onset metric:** taken from the project's map, not read by me.
- **Dither assumption:** I'm assuming subtractive dither at 2 bits keeps logit-error RMS within 5% of RTN. If it doesn't, the noise arm alone carries the mechanism test.

Sources:
- [LoopGuard (arXiv:2604.10044)](https://arxiv.org/pdf/2604.10044)
- [PM-KVQ (arXiv:2505.18610)](https://arxiv.org/html/2505.18610v1) · [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009118)
- [ThinKV (arXiv:2510.01290)](https://arxiv.org/html/2510.01290)
- [MixKVQ (arXiv:2512.19206)](https://arxiv.org/pdf/2512.19206v1)
