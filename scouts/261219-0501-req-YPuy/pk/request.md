# Request (user, 2026-12-19 05:0x, verbatim)
"gradient 보다 더 좋은 수학적 모델링이 존재 안하나? gradient 의 단점은 뭐고 사용할만한 아이디어나 연구를 다양한 방면에서 찾으면 안되나? 관련 프로세스를 밟아봐"
(= "Is there no better mathematical modelling than the gradient? What are the gradient's weaknesses, and couldn't you look for usable ideas or research from many directions? Follow the process.")

# What the answer must be
1. The weaknesses of gradient-based state costs (GGA Eq. 8 and its relatives) for this problem. For each: what the theory says, whether our measurements show it, do not show it or speak against it, and which weakness can change a width decision. Also say what the gradient does well here.
2. Models that could beat it, from any field. Survey widely, read primary sources, and open with a table: field | law or model | mapping to our objects (state, write, erasure, read, width, bytes, generation) | which weakness it removes | kept, or why it fails.
3. For each kept model: the equation in our variables with width per head; the assumptions, which hold and which break; how every term is computed without benchmark data and its cost for 768 heads x 5 widths; its limit for small errors (does it return to Eq. 8?); an equal-byte exchange it orders opposite to Eq. 8; the cheapest check that could show it wrong. An analogy is not a model. If no better model can be supported, say that and say why.
"Not gradient" is not a requirement in itself: a model that uses derivatives is allowed when it decides differently from Eq. 8 and says why; GGA's cost under a new name is not.
`derivations.jsonl` lists the models already derived; do not return one under a new name.

# Facts (measured by us; Qwen3.5-4B, W4 AWQ, K3 KV, GGA+PW state codec, 24 recurrent layers x 32 heads)
- State: S_t = a_t (I - b_t k_t k_t^T) S_(t-1) + b_t k_t v_t^T per head; read q_t^T S_t, then an RMS norm over the head's 128 values and an input gate, then a projection that sums the heads. After each token the old state is re-encoded at the head's width {2,3,4,6,8} with scales taken from its current values; the eight newest writes wait in an 8-bit queue.
- Eq. 8: C(h,b) = 1/(2N) sum_t || G_t * (Q_b(S_t) - S_t) ||_F^2, G = the gradient of the summed next-token loss with respect to the stored state, measured on 2,048-token texts with the full-precision state; summed over heads, then a DP.
- Rank correlation with accuracy: 0.90 over a broad range of plans; 0.638 on 21 equal-byte 7 MB plans (210 pairs; a perfect score would reach about 0.95). (E-0153 p4)
- Other scores on the 21 plans: gradient-weighted live readout error 0.681; the same error unweighted 0.482; whole-plan output distance on forced tokens 0.715 (difference to Eq. 8 +0.077 [-0.146, +0.357]); Eq. 8 with the 3-bit KV cache on 0.683 / 0.660 on two texts. None is shown to be better than Eq. 8. (E-0154, E-0155, E-0144)
- As an allocation source at equal bytes: gradient costs beat measured output-distance costs by 5.7 +- 1.4 points at 9.08 MB (same 96-group units) and by 9.2 +- 2.2 at 7 MB (group units); a direction-loss score lost to Eq. 8 by 14 points. (E-0128 p27, p52; E-0050)
- Eq. 8 orders H7 above HG7 and HX1017; accuracy says the reverse by 15.6 and 17.9 points. (E-0154 p2)
- Eq. 8 measured on 16K-token traces instead of 2K text gives a plan 18.75 points worse (SE 2.62). (E-0138)
- A second-order version with cross-time covariance and bias changed the allocation but did not predict held-out loss better. (E-0075)
- Errors are not small at 7 MB: relative state error per layer 0.26-1.26 at token 4,096; one mostly 2-bit layer has a head norm a median 3,824 times the full-precision one. (E-0142 p1)
- Whole-plan distance is 0.14-0.68 of the sum of unit costs (E-0128 p24b). Prices from exact codec replay are 130-270 times smaller than prices that treat each rounding as an independent injection (E-0139).
- The accuracy gap between 7 MB plans is mostly answers that never finish within 16,384 tokens (E-0153).

# Constraints
Benchmark-free cost (accuracy is the verdict only); state first; no network run at stride 1; no prices on a 2-bit base; no head groups in state costs or plans; no eviction; codec and bytes fixed.

# Decision it serves
Which model, if any, goes to a full derivation with a frozen prediction against Eq. 8 at equal bytes, next to the candidates of the batch now running.
