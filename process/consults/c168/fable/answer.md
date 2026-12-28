I've read PROMPT.md and facts.md and checked the three paper links; here is my round-7 answer (nothing here has been run).

## 1. Root cause

Head state: S_t = S_{t-1}(a_t·I − b_t·k_t·k_tᵀ) + b_t·v_t·k_tᵀ + ε_t, where ε_t is the rounding of that write. A read with query q is

S_t·q = Σ_s ρ_{s,t}·v_s·(k_sᵀq) + η_t, with η_t = Σ_τ G_{τ→t}·ε_τ·q.

Two kinds of read exist:

- **Diffuse reads** (many s contribute): errors average out. This is most tokens.
- **Addressed reads** (q ≈ one old k_s, rivals k_s′ close by): the token is right only if the margin m_t between v_s and its rival exceeds η_t. These are the house / clue digits, attribute values and copied key strings.

Two failures follow:

- **Noise (solving):** η sums rounding over about one half life of writes, so Var(η) ∝ σ_b²·T½. One step shows nothing; it builds over T½ tokens, and only in slow heads. Retention ρ stays intact, which is why C harms without lost retention, and still does at 3 bit.
- **Shrink (exact wording):** at 2 bit, 4.45 % per write caps a slow head's memory at about 15 writes. Far strings (key spelling) fade.

Closed loop: a flipped digit lands on the page and is re-read as fact; a paraphrase is not.

X averages δ² over all tokens. A hundred tokens at .01 and one token at 1 cost the same, so W at 2 bit (.012, thin) and V at 3 bit (.0146, on a few binding tokens) look alike. A flip is a tail event, |η| > m.

## 2. Score

Per head h (or group) and width b, keep the per-token x_t that X already computes (half squared first-order effect) instead of only its mean:

**P(h,b) = Σ_t x_t² / Σ_t x_t**

This is the damage at the token where the damage lies. It is label-free, has no threshold, and treats one head at a time.

- **Texts:** the model's own unlowered continuations of calibration prompts, teacher-forced, at least 2,048 tokens after the cut so η builds up.
- **KV heads:** same x_t, same formula, same unit (nats).
- **Queue:** unchanged, with P per byte freed replacing X's mean as the key. I expect W to go to 2 bit early and V and C to be held, about memory-neutral (1.87 against 1.79 MB).

## 3. Test (under 1 GPU-hour)

Replay the 7 cuts teacher-forced on 64 stored unlowered puzzle continuations and store the logits. Set d_t = KL(p_t ‖ p̃_t) and P = Σd²/Σd per arm, bootstrapped over texts.

- **Must hold:** every one of A, W at 2 bit, D at 3 bit lies below every one of V, F, D at 2 bit, C.
- **Kill:** P(V at 3) / P(W at 2) lower bound under 2 (X's mean gives 1.2), or any overlap between the groups.
- **Forecast:** C, F, V, D at 2 bit are clearly high; A and D at 3 bit low. W is the risk: its shrink peaks at copied key tokens may lift it. Clean separation about 55 %.
- **If W fails alone:** P is pricing the spelling loss, which is real (broken keys in 21 of W's 29 ended-'wrong' puzzles).

## 4. Maths side

Nothing goes in the score. The +52 is closing, not solving: the answer is on the page about 80 % of the time in every arm. No label-free score may claim it.

Keep W at 2 bit only because P calls it cheap. Report maths split into "answer on page" and "closed", and state the gain as a side effect.

## 5. Papers

- [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141): flips and KL as the distance of a compressed model from the original. This is the nearest, but its flips use correctness and it works at model level.
- [PM-KVQ](https://arxiv.org/abs/2505.18610) and [KVTuner](https://arxiv.org/abs/2502.04420): mean-sensitivity mixed precision for KV caches.

A self-weighted tail price per recurrent-state head, derived from the margin of addressed reads, is ours as far as I know. I have not searched for the exact statistic.
