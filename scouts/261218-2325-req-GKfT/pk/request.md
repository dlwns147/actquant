# Request (user, 2026-12-18 23:2x, verbatim)
"좀 다양한 분야를 고려해서 모델링을 제안해보면 안되나? 관련 프로세스를 밟아봐"
"그니까 양자화 뿐만 아니라 적용할수 있는 모든 분야의 연구 같은데서 가져와볼만한 모델링을 제안하면안되나? quant 쪽만 보지말고"
(= "Couldn't you propose modelling that draws on diverse fields? Follow the process." / "Not only quantization: propose
modelling worth importing from research in every field that could apply. Don't look only at the quant side.")

# What the answer must be
Cost models for the mixed-precision RECURRENT STATE (KV second), each imported from a field outside quantization.
- The choice of fields is yours. Survey widely before settling: consider at least eight fields that are far from each
  other, read primary sources (search), and open your answer with a table: field | the law or model it uses for a
  comparable problem | the mapping to our objects (state, key, write, erasure, read, width, bytes, generation) | which
  measured fact below it would explain that Eq. 8 does not | kept, or the reason it fails. One line each.
- An analogy is not a model. A kept import needs: the equation in our variables, which assumption of the source field
  holds here and which breaks, how every term is obtained without benchmark data, the score of a whole plan or the
  price table, and the order of two equal-byte plans it changes against GGA Eq. 8.
- Say for each kept import the nearest existing work in our own area: an imported law that reduces to Eq. 8, STEPQuant
  Prop. 1, the observability-Gramian allocation, reverse water-filling or a plain MSE under a new name is not new.
- `derivations.jsonl` lists the models we already derived; do not return one of them under a new name.

# Facts (measured by us; Qwen3.5-4B, W4 AWQ, K3 KV, GGA+PW state codec, 24 recurrent layers x 32 heads)
- The state: S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T per head, read q_t^T S_t, then a gate and a
  projection that sums the heads. After each token the codec stores the history at the head's width
  {2,3,4,6,8,16 bit}; the eight newest writes are kept apart at 8 bit and merged later.
- Incumbent cost (GGA Eq. 8): one-write snapshot residual squared x squared full-sequence gradient, summed over heads
  (additive table, DP). Broad range of plans: rank correlation with accuracy 0.90. At 7 MB (equal bytes, 21 plans, 210
  pairs, MATH, accuracy 28-56 %): 0.638; a perfect score reaches 0.956 held out (e153_p4.md).
- The accuracy gap between plans is a cap-hit gap: in 312 of 319 plan pairs at least 80 % of it comes from generations
  that never finish within 16,384 tokens, not from finished wrong answers (E-0153).
- At 7 MB plain rivals on the same pairs: worst-head score 0.507, long-memory width rule 0.38, number of 2-bit heads
  -0.06. Without the plans built from Eq. 8 (10 plans): Eq. 8 0.68, worst head 0.68, width rule 0.79, 2-bit count -0.63.
- E-0139: prices from an exact codec replay are 130-270x smaller than prices that treat each token's rounding as an
  independent injection.
- p73: placement across layers 10-17 at equal bytes moves accuracy by +17.9 +- 2.2 points; with K3 KV the state cost of
  layers 0-11 shrinks to 0.15-0.30 of its value with full-precision KV.
- A new whole-plan measurement is running (E-0154): C_w = mean over tokens of the squared, gradient-weighted change of
  each recurrent layer's output on generic 16K text, live run versus full-precision state. Four runs that differ only by
  tiny numerical perturbations gave, for the same plan and the same text: P50D7 2.18 / 2.26 / 4.14 / 4.40; P50DG7 4.24 /
  3.17 / 3.47 / 3.24; G7k3 8.77 / 4.19 / 7.46 / 8.22. Accuracies: not yet compared; C_w has not been scored.
- Swapping the final recurrent state alone changes few answers; what is lost is spread over the generation (observations).

# Constraints
Benchmark-free cost (accuracy is the verdict only); state first; no network run at stride 1; no prices measured on a
2-bit base; no head groups in state costs or plans; no eviction; GGA's gradient cost relabelled is not ours; codec and
bytes fixed (the model decides widths only). JSD is allowed but not required as the score.

# Decision it serves
Which imported model goes to a full derivation with a frozen prediction against Eq. 8 on locked equal-byte plans, next
to or instead of C_w.
