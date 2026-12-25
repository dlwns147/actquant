# Joint error model for KV cache and recurrent state (draft 1, 12-26; NOT checked, no claim)
Notation: item i = (a KV layer's K or V) or (a state head); b_i its width; e_{i,t} = stored minus true value put in at token t.
1. Same reading form. State: S_t = Phi_t(S_{t-1}) + (new write), Phi_t linear once keys, gates and inputs are given. With storage error e_t at each write, dS_T = sum_t Phi_{T,t} e_t; read do_T = q_T^T dS_T. KV values: do_T = sum_t alpha_{T,t} e_t; keys to first order: sum_t alpha_{T,t} (v_t - o_T) (q_T . e_t)/sqrt(d). All: do_T = sum_t W_{T,t} e_t. Exact for state and values at given inputs (keys: first order); the change of later inputs through the text is left out.
2. Split e_t = mu_t + xi_t, mu_t = the part predictable from the stored content and shared by many t (state: a M + b (A - M) + c E; KV: block-common shift), xi_t zero mean and uncorrelated in t (ASSUMPTION A1).
3. Sensitivity G_T (positive semidefinite, of the output of layer to the model's output; what to put here is OPEN: Fisher / label gradient failed as sole target).
   C_i(b) = E_T [ | sum_t W mu_t |^2_G + sum_t |W xi_t|^2_G ].
   For constant signs: first term grows like n^2, second like n, n = number of effectively summed writes (state: memory length tau; KV: 1 / sum alpha^2).
4. What published gradient cost drops: E_t |g_t o e_t|^2 is the diagonal of the same double sum: cross terms t != t' are missing. It is right iff mu = 0 (A1 holds for the whole error). It also counts one encode, not n.
5. Finite size. Retention error multiplies, not adds: after n writes the share left is (1 + a)^n, lost L = 1 - (1 + a)^n = 1 - exp(n log(1 + a)). First order gives -a n, unbounded. Our score S (A2) = this term alone, unweighted (G = 1, no xi, no b, c).
6. Codec first: mu is known at calibration, so the compensation can cancel its mean at no width cost; what must be bought by bits = residual mu after compensation + xi.
7. Choice. min sum_i C_i(b_i; T) subject to B_state(b) + T B_kv(b) <= M (ASSUMPTION A2: costs of items add). Multiplier lambda(T): each item takes the width where its cost fall per byte crosses lambda. KV bytes scale with T, state bytes do not, so as T grows the byte price of KV widths rises against state widths; lambda(T) rises, all widths fall, in the order of cost fall per byte: the dynamic rule. Changing an old item's width later adds one more encode error (conversion), to be charged.
8. Predictions that can fail: (P1) the model explains 'does not end' without using it: state lead in mu (seen: .95 to 1.0 of it), KV half in the block-common 9 % of energy (seen). Both were known before this draft: no test. (P2) scaling: random signs per WRITE of the same e_t cut the cost by about n in slow heads and not in fast ones. AGAINST: step 70: random signs of the error in layers 8-15 kept 69 % [40, 100] of the harm there: at least in that band the residual acts by size. (P3) measured read error of unseen joint plans is ordered by C with Spearman >= .7. (P4) accuracy at equal bytes.
Known against: extra forgetting improves natural ending (reference state not optimal for it; under an enforced end it is); A2's -6 on hard maths; A1 is violated for 2-bit codecs (residuals of successive writes correlated, 2611.01864).
Nearest work: GGA+PW 2610.39931 (adjoint x raw residual, DP), DAMP 2608.27513 (decay), 2611.01864 Prop 3 (errors reinforce across steps: the coherent sum is known), SealKV 2612.02036 (centring), PM-KVQ, Downshift, 2611.38968 (KV x state grid).

## Review 1 (Codex, 12-26, process/consults/1226-jointmodel/answer.md), read whole; taken:
- 1: e_t = stored state - F_t(stored previous state) (one write's own error), else history is counted twice. K and V errors together add a product term.
- 3: for KV the weights sum to 1: a common shift stays constant, independent noise FALLS as sum alpha^2; the n^2 / n growth holds for state only (aligned means). A common KEY shift cancels exactly (softmax): so keys need no centring for it.
- 3: general cost = |sum u|^2_G + all covariances of the rest (A1 fails for 2-bit codecs): covariance terms are kept, not assumed away.
- 4: right for squares of whole inner products per snapshot; Eq. 8 also drops products between coordinates inside one write. The write adjoint already holds future reads.
- 5: our score S follows from the model only for one mode with constant a and G = 1: a special case, not the derived score.
- 7: item costs do not simply add (|sum_i d_i|^2 has products between items). Widths of state need NOT fall as T grows; only the relative price of KV bytes rises. 'all widths fall' is WITHDRAWN.
- G stays open. Its proposal (sampled answer requirements, finite replay) is costly and needs requirements per prompt: not adopted yet.
Kill test taken (step 103): G = 1, real codecs, unseen equal-byte joint plans, held-out texts, predicted against measured squared read error; dead if the bootstrap upper bound of Spearman is below .70. It tests propagation and summing only, not the link to answers.

## From the KV side (qtopics E-0572 model.md, model_fable.md; read whole 12-26 02:54; read only)
Same read form there, found apart from this draft. It fills the open weight G: by the performance difference lemma (Kakade-Langford 2002, published) E_Q Y - E_P Y = sum_t E_{h~Q} sum_a (q - p)(a|h) V(h, a), V = expected outcome when the exact model goes on. First order:
  g_c = E_P sum_t delta_t W_{T,t}^T J_t^T (1_{a_t} - p_t),  delta_t = V(h_{t+1}) - V(h_t);  damage(c) = - g_c . mu_c + (second order for xi_c).
One backward pass from sum_t delta_t log p(a_t) gives g for KV and state heads together.
TAKEN: (1) weight = CHANGE OF VALUE at a step, not next-token loss, not ending. (2) the first term is SIGNED: |.|^2_G above is replaced; a loss of old content that helps comes out as negative damage (our 22 heads), which no squared cost can say. (3) what the squared gradient drops: value change, sign, linear term, cross terms.
NOT KNOWN: whether V can be estimated (gate there: same-question AUC >= .65 on unseen questions, jitter ~ .01 a token; draft step 42, not run). Without V there is no score. No measured result yet on either side. V must be label-free / non-benchmark (charter: accuracy is verdict only).
WHAT THE STATE SIDE CAN TEST AND KV CANNOT: many head groups with known mean errors and measured outcome changes of BOTH signs (22 heads: helps; 17 or 56: harms or nothing; 77 slowest: helps maths, harms puzzles). Signed g . mu must order them; squared costs cannot. Those outcomes are known already: a retrodiction, so unseen groups must follow. Tool: price75.py's adjoint (check r1155) with the objective sum_t delta_t log p(a_t).
Limit: 2-bit wipes are large, first order may fail: use the trapezoid form (exact and deployed texts).

