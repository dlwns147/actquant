Search done; writing the answer now. I did not open `mine.md`, the other researchers' answers, or `../c165/facts.md` (you limited me to this folder), so this rests on `c166/facts.md` alone.

## 1. Root cause
Rounding a decaying delta-rule state does two things, and X's price squares away the second: zero-mean error read out through the query (always harm), and a mean contraction of old content at rate ε_b per write (signed).

- **Equation:** ΔL_h(b) ≈ ⟨g_h, m_h(b)⟩ + ½·g_h²·σ²_h(b), where m is the mean displacement and the second term is X's price.
- **Contraction:** effective half life H′ = 1/(1/H + log₂(1/(1−ε_b))). At 2 bit (ε = 4.45 %) every head is capped at about 15 tokens; at 3 bit (ε = .07 %) the cap is about 990 tokens, so nothing changes.
- **W vs V:** W at 2 bit turns D-like heads into B-like heads at a small price (.012). V at 3 bit has no contraction and only the read term (.0146).
- **C at 3 bit:** the harm is pure read error, with no retention lost.
- **Not explained:** W@2 and V@3 have nearly equal summed price but puzzles differ by 45 points. My guess is that harm integrates over text length and W shortens the text.

Refuted if:
- unbiased (dithered) 2-bit on W, same variance, still gives about +52 maths;
- 8-bit W with decay multiplied by (1−ε₂) does not give it;
- V alone at 2 bit shows no maths gain.

## 2. Method: keep the sign
- **Value:** U_h(b) = −⟨g_h, m_h(b)⟩ − P_h(b), in nats per token.
- **m_h(b):** mean of (b-bit state − 8-bit state) from the existing 16-text law replay.
- **g_h:** the gradient of later-token log-prob that X already computes.
- **P_h(b):** X's price, unchanged.
- **When:** heads with U_h(b) > 0 are cut at once, at the start. Zero is the only cut-off and it is a sign, not a tuned number. To guard against sign noise, require the same sign in every leave-one-text-out fold.
- **Queue:** all other heads stay in X's memory-full queue, ranked by −U per byte freed. KV entries sit in the same queue with their existing price per byte and m = 0.
- **Effect on KV:** early cuts free about 1.87 MB (W's figure), which delays KV cuts by roughly 400 tokens.
- **Constants:** ε_b, H and m are all measured on calibration; nothing is set by hand.

## 3. Is it forgetting or ending sooner?
Plainly, yes. A reviewer would say: "2-bit W is a forgetting knob that makes texts end; ended texts are 97–100 % right, so any early stop wins; puzzles after W are only 78 % right." The gain is measured contraction, which sits under your "lowering bits early by a measured value" allowance but is forgetting by mechanism.

Three measurements answer it:
- **Length-matched control:** 8-bit texts force-ended at W's end-length distribution. If it matches W, the gain is only ending.
- **Explicit-decay control:** 8-bit W with decay × (1−ε₂). If it matches, the gain is forgetting and bits are incidental.
- **Accuracy among ended texts** at matched length.

## 4. Nearest work
- [PM-KVQ](https://arxiv.org/abs/2505.18610): progressive, block-level, unsigned sensitivity for KV only. No recurrent state, no early cut by value.
- [STEPQuant](https://arxiv.org/pdf/2609.38169) and [Low-Bit Recurrent States in Hybrid Language Models](https://arxiv.org/pdf/2609.30950): error lifetime and propagation in delta-rule states. From search summaries only (I did not open them), they treat error as harm.
- [Quantized Reasoning Models Think They Need to Think Longer](https://arxiv.org/abs/2606.00206): finds quantization lengthens reasoning and fixes it with a logit penalty. That is opposite in sign to W and will be cited against us.
- Rounding bias is known: the [Nemotron 3 Super report](https://arxiv.org/pdf/2604.12374) treats it as drift to remove.

The claim is thin as "signed first-order term". It is defensible only if the sign, measured on calibration alone, picks the heads.

## 5. Next run
- **Setting:** .50 at 8K, where X is 39.6 maths / 73.9 puzzles.
- **Arm S:** X plus the heads with U > 0 at 2 bit from the start.
- **Controls:** X itself, and S with dithered unbiased 2-bit on the same heads. Three arms fit in 6 GPU-hours.
- **Kill:** S − X below +3 points overall, or puzzles down more than 5, or dither equal to S.
- **Forecast:** maths +10, puzzles −2.
- **Weakest point:** a teacher-forced gradient at a trained model may give ⟨g, m⟩ ≈ 0. Then the sign is noise, the set is not W, and the gain exists only in free running.

Sources:
- [PM-KVQ (arXiv 2505.18610)](https://arxiv.org/abs/2505.18610)
- [STEPQuant (arXiv 2609.38169)](https://arxiv.org/pdf/2609.38169)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv 2609.30950)](https://arxiv.org/pdf/2609.30950)
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/abs/2606.00206)
- [Nemotron 3 Super (arXiv 2604.12374)](https://arxiv.org/pdf/2604.12374)
