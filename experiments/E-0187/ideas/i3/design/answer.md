I could not read the free-generation texts directly: they are stored only as token ids, and decoding them needs a tokenizer run, which this read-only pass does not allow. So I stop at the gap, the hypothesis and the test that tells the explanations apart. I propose no method yet.

# Why state error makes answers run long — E-0187, structural-change angle

**Already chosen by every method so far.** Each tried method stores a dense GDN state in a code that is re-encoded on writes. Each then picks the same thing: the bit width of each head, plus that code's rounding rule or commit period (HX1017, quad dither, PW, Q9 deferral, the Weyl dither from 2609.39185, stochastic rounding (SR)). `tried.md:31-34,47-49`, `question.md:3`. Head-group swaps are also out (`user_words.md:153`, `facts.md:2`).

## 1. Evidence

**Our records (634 fresh items, same seeds)**
- **Accuracy and caps:** exact state 92.4 % accuracy with 7.4 % of answers hitting the 16K token cap; HX 83.8 % / 14.5 %; Q9 82.0 % / 17.8 %. Answers that finish but are wrong: 0.2 / 1.7 / 0.2 %. The exact state solves 35 of the 37 items only Q9 caps (`question.md:50`).
- **Length on the 501 items all three arms finish:** exact 4,476 tokens, HX 5,590, Q9 5,755. Accuracy there is 99.8 / 98.6 / 99.8 % (`question.md:50`).
  - State error makes the reasoning longer, not wrong.
- **Q9 lowers the measured error but not the length.** Q9 halves forced-window KL (T: 0.0213 → 0.0089) and cuts read error at wide heads (4-bit 0.46×, 8-bit 0.13×). At 2-bit heads it is 0.94× (`question.md:15`).
- **All heads at 8 bit (about twice the bytes) recovers it:** length −1,550 tokens vs HX, and only −195 [−405, +10] vs exact (`question.md:55`).
- **Closing tendency on own text:** HX's integrated hazard of `</think>` is +0.95 [+0.62, +1.28] above exact. Q9's is +0.10 [−0.24, +0.41] (`question.md:45`).
  - So Q9 closes about like the exact model, yet runs as long as HX.
- **The 2-bit error is not what the accumulation model predicts.** The replay gate predicted a Q9/HX ratio of 1.81 at 2-bit heads; the measured ratio is 0.94. Every other width matched within 1.25× (`question.md:30`).
  - So at 2 bits, the error is not mainly rounding noise piling up step by step.
- **Scale:** in HX, 421 of 768 heads are at 2 bits (`question.md:51`).

**Published**
- **Lotfi et al., arXiv 2606.00206** (DeepSeek-R1-Distill 1.5–14B and QwQ-32B; AWQ/GPTQ W3/W4, FlatQuant W4A4KV4):
  - Quantization lengthens chain-of-thought; across 28 model–quantization pairs, accuracy loss and length increase correlate at ρ = −0.73 (Sec. 4.1).
  - On MATH-500 under AWQ 3-bit, 139 of 265 errors (52 %) reach the right answer and do not commit to it (Sec. 4.2).
  - Per-token KL between the quantized and BF16 models tracks next-token entropy (ρ = 0.92). The high-KL tokens are "Wait", "But", "Alternatively" (Sec. 4.3).
  - They call their mechanism "intuition…, not a complete causal explanation" (Sec. 6).
  - Their fix, a logit penalty on those marker tokens, is a sampler knob. The charter fixes the sampler (`CHARTER.md:87`) and rules out knobs (`CHARTER.md:69`).
- **KV-eviction studies:** Liu et al., arXiv 2512.12008 (abstract): "eviction strategies at low budgets can produce longer reasoning traces". AbridgeKV, arXiv 2610.20641 (abstract): a model never trained on a cache with entries removed "generates longer, often up to the length limit."
- **Not published anywhere I found:** recurrent-state quantization causing this lengthening, or which kind of error drives it.

## 2. Gap

**Question.** Does state error lengthen reasoning by damaging what the model can retrieve? Or does it add noise without regard to content, at the uncertain fork tokens where the model decides whether to hesitate?

**Why the evidence leaves it open.**
- The published account (Lotfi) is untested intuition, on weight quantization only.
- Our own records cut against the simple noise reading: Q9 has lower KL and a near-exact closing hazard, yet runs as long as HX.
- Our records also rule out the obvious content account in its accumulation form: Q9 cuts rounding events about 9× and changes nothing at 2 bits.

**Gain in goal units.** The ceiling is exact vs HX: +8.7 pp accuracy [6.3, 11.2] and −7.1 pp caps (`question.md:50`). The cheapest scorer, paired over 634 items, has a CI half-width of about ±2.4 pp. How much of the ceiling an equal-byte design can recover is unknown.

## 3. Hypothesis

**H (mine): lost recall of old content.**
- The 2-bit heads' representation floor blurs content written long ago: prompt clues and early deductions.
- The model notices it cannot recall them and re-reads or re-derives them through the full-attention layers. It stays correct, but slow.
- Why this fits the records:
  - Finished-wrong answers stay near 0.2–1.7 %.
  - Q9 cuts error that accumulates step by step and recent-window KL, and neither moves length.
  - 8 bit everywhere removes the floor and the excess length.
- On this reading, the error to target is in reads of old writes at the moments the text goes back to them. Average forced KL is the wrong target.

**R (rival): content-free noise at forks.**
- Zero-mean logit noise raises the probability of minority tokens. For i.i.d. noise with variance σ² per logit, a second-order expansion gives E[Δp_i] = σ²·p_i·(Σ_j p_j² − p_i).
  - Any token with p_i below the collision probability Σ_j p_j² gains. Hesitation markers and `</think>` gain alike.
- This explains HX's +0.95 closing hazard. It does not explain why Q9, at about half the noise, is not shorter than HX.

**T1 (CPU, existing texts, minutes; no GPU).**
- Decode the token ids of the exact, HX, Q9 and 8-bit runs for the 546 Zebra items (`/data-store1/…/E-0187/out/{ex,s2,s5}`).
- Count per 1K tokens, in position bins 0–2K / 2–4K / 4–8K / 8K+, paired with the exact run per item:
  - (a) clue re-quotes: spans of ≥ 8 tokens copied from a prompt clue;
  - (b) restated assertions: a house–attribute pair already asserted earlier, matched by regex on the prompt's attribute lists;
  - (c) Lotfi's hesitation markers;
  - (d) assertions that contradict the gold grid.
- What each account predicts:
  - H: the HX and Q9 excess is in (a) and (b), grows with position, and disappears at 8 bit.
  - R: the excess is in (c), and (a)/(b) match the exact run.
  - (d) also shows whether clues are recalled wrongly (a contradiction followed by retraction).

**T2 (GPU, the decisive intervention; about 3 GPU-h, matching the size of the exact-state arm run r40–r44).**
- Run free generation with the exact state plus i.i.d. Gaussian logit noise. Match its per-position variance to HX's measured Var over the vocabulary of (z_HX − z_EX), taken from the stage-1 forced windows as a function of position.
- Use the same 634 items and seeds.
- **Result that kills H:** this arm caps at ≥ 12 % (inside HX's interval) with HX-like excess length. That would mean noise without content reproduces the damage.
- **Result that kills R:** caps within 2.5 pp of exact (7.4 %).

## 4. Idea

None yet. The ceiling is measured, but H is not supported yet. Without T1 and T2 I have no record-backed case where a new storage design chooses differently from the present code. Any design now would only re-tune the width, rounding or commit period, which are closed.

If T1 and T2 support H, the next design should change what is stored for old writes, so that it no longer goes through the per-head width floor, and score it on retrieval error of re-quoted content. If they support R, the right quantity is logit variance at high-entropy positions. A sampler-side fix would then need the user to lift the fixed sampler in `CHARTER.md:87`.

Sources:
- [Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/html/2606.00206v1)
- [Liu et al., Hold Onto That Thought: Assessing KV Cache Compression On Reasoning (arXiv 2512.12008)](https://arxiv.org/abs/2512.12008)
- [AbridgeKV (arXiv 2610.20641)](https://arxiv.org/abs/2610.20641)
- [Quantization Hurts Reasoning? (arXiv 2504.04823)](https://arxiv.org/html/2504.04823v2)
