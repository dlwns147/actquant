## 1. ROOT CAUSE

X makes the growing KV cache determine when recurrent heads change their behaviour, although the useful timing of that change depends on the reasoning task.

Let \(a_i\) be the time of a state cut, \(s_i\) its byte saving, and \(k(t)\) the KV bytes per token. X waits until

\[
S_8-\sum_{a_i\le t}s_i+t k(t)=B.
\]

Consequently, buying more memory delays a change in the recurrent dynamics. Write the linearized effect of advancing a cut as

\[
\delta M_{t+1}=A_t\delta M_t+e_t,\qquad
\delta L=\sum_t\nabla_{M_t}L^\top\delta M_t,
\]

where \(L\) is the number of tokens required to solve the problem. The second expression is signed. X squares the log-probability effect and loses that sign.

The strongest evidence is the common-length comparison. Later cuts cost maths 6.9 points and benefit puzzles 3.4. State damage continues growing for 10,000 tokens while KV damage stays flat. Against this, lowering state bits alone has not measurably changed mean length. The task interaction could disappear under controlled forks.

## 2. SOLUTION

**Separate the recurrent transition clock from the memory-full clock.**

Keep X’s ordered list of state cuts and its codecs. Compute the state schedule that X would use with a virtual budget \(B-d\), starting at 8 bits. Execute those state cuts at their scheduled times. Spend the released bytes on retaining KV precision until the actual budget \(B\) forces a KV cut. Never raise a width.

Learn \(d\geq0\) from calibration problems with known answers. At sampled prefixes of freely generated calibration trajectories, ask a frozen model to give its answer immediately, without further reasoning. Let \(p_d(t)\) be the probability assigned to the correct answer by this probe. Optimize

\[
d^*(x)=\arg\max_d
E\left[\int_0^{T_{\min}}p_d(t)\,dt\mid x\right],
\]

where \(T_{\min}\) is the common physical limit and \(x\) is the prompt representation. Fit a linear predictor of the objective differences from pooled prompt hidden states. Candidate budgets are the distinct state-cut breakpoints. Include zero.

This rewards earlier acquisition of a correct solution without using termination as a score. The probe runs only during calibration.

Runtime costs one prompt projection per candidate, \(2Dm\) operations and \(2Dm\) bytes of FP16 coefficients for dimension \(D\) and \(m\) candidates. State and KV storage are unchanged. Unlike X, a state cut can occur with substantial memory still free. No decay parameter changes.

## 3. WHY OURS

[Joint KV and recurrent-state quantization](https://arxiv.org/abs/2611.38968) studies shared storage with uniform widths. [PM-KVQ](https://arxiv.org/abs/2505.18610) exploits memory pressure to schedule KV reductions. [Rewarding Progress](https://arxiv.org/abs/2410.08146) estimates reasoning progress for search and training.

Our proposed contribution is controlling the timing of a persistent recurrent transition independently of the growing cache that finances it. Fixed widths have no transition. KV alone has no repeatedly rewritten state whose exposure changes when the transition moves.

## 4. SIZE

I predict **+2 / +3 / +3 percentage points** over X at .50 for 4K / 8K / 16K. Recovering half the observed 6.9-point maths reversal on half the items gives 1.7 points. The remaining estimate assumes longer exposure increases the benefit and puzzles retain X’s schedule. This is speculative.

## 5. KILL TEST

Use the existing 6,144-token forks. Compare state-only, KV-only and unchanged continuations on calibration maths and puzzles. Probe correct-answer probability after another 1,024 tokens, stopping within three GPU-hours.

Kill if the maths-minus-puzzles interaction in the state-only probability change is **≤0 percentage points**. I predict +5 points, with KV-only near zero.

## 6. CONFIDENCE

**38%.** The weakest point is whether earlier correct-answer availability actually produces shorter correct generations. The model may already know the answer and continue checking it.