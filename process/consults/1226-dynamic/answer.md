**99 MB is worth testing.** The strongest signal is the state precision gap at 8,192 tokens, where the reported fit allows FP16 state alongside 3-bit KV. The open question is whether a policy can keep that benefit through later narrowing and beat a tuned fixed-state baseline.

### 1. Optimal policy

Let \(x_t\) contain the generated prefix, decoded recurrent state, and stored KV codes and widths. Choose \(a_t\) from the information available at token \(t\). Maximize \(\mathbb E_\pi[Y]\), where \(Y\) is correctness under a common answer protocol, subject on every execution to
\[
\max_{t\le L} B_{\mathrm{peak}}(x_t,a_t)\le M,\qquad L\le16{,}384.
\]
Count temporary conversion buffers in \(B_{\mathrm{peak}}\). Old KV entries can only narrow to the 2-bit floor. State can use a higher width on the next write, but widening cannot recover information lost on earlier writes.

The Bellman policy selects the feasible action with greatest conditional continuation value, \(J_t(x)=\max_a\mathbb E[J_{t+1}(X_{t+1})\mid x,a]\), with correctness as the terminal payoff. Re-solving the static allocation each token is optimal if those allocations form a feasible trajectory and each static minimizer also minimizes the Bellman action cost. A sufficient case is additive per-token damage with no carryover and future feasibility independent of today’s choice. KV irreversibility can make successive static optima unreachable. Recurrent error changes the input to future writes, so even a reachable width assignment can have a different cost depending on its history.

### 2. Score

For item \(i\), candidate width \(b\), and time \(t\), score the **signed change in expected terminal reward** from taking that action now and then following a specified continuation policy. It can be estimated by paired rollouts with a terminal value estimate. For allocation, compare action differences against actual bytes freed. For KV, use the residual from converting the *stored* code. For state, use the residual against the current pre-encode write. The score must capture future reads, survival to those reads, and the cost of giving up future width options.

A fixed-trajectory adjoint gives the first-order codec contribution \(g_{i,t}^{\top}(e_{i,t,b}-e_{i,t,b_0})\). Backpropagate a sum of token log probabilities weighted by estimated advantages, treating the advantages as fixed. The adjoint already includes downstream reads on that trajectory. Sum signed contributions before applying any quadratic metric, which must retain cross terms across writes and items. The adjoint alone misses future memory options, and it can fail when 2-bit changes are large, revisited prefixes differ, or the value estimator cannot rank continuations.

### 3. Headroom

The measured FP16 versus 7 MB state gap is **2.2 points overall and 9.9 on the largest puzzles** at the enforced 8,192-token end. This is an observed opportunity, with neither a bound nor a forecast for either baseline. Gain over **(a)** depends on how much precision the best last-token plan gives up early. Gain over **(b)** depends on the best fixed state affordable with narrowed KV. The one-seed 0.8-point KV result cannot bound that gain.

For 16K, the nominal window starts above the all-2-bit joint footprint and extends until the best static plan can already afford the useful precision throughout. All-3-bit KV plus FP16 state alone totals about **134.25 decimal MB** before overhead. Use measured peaks for the crossover points. The reported 99 MB fit thresholds do not follow from the listed byte counts alone. I’m unsure of the measured 2-bit footprint and how much of the early gain survives the late schedule.

### 4. Cheapest rejection test

Replay held-out 16K prefixes with real codecs and measured peak matching. Compare a small menu of switch times against both baselines. Measure finite replay damage separately before and after narrowing. If even the best schedule per prefix shows no paired improvement over fixed-state KV narrowing on a prespecified surrogate, drop that schedule family at 99 MB. If the surrogate is squared read error, this only rejects the propagation rationale. It takes a validated value metric to make the test decisive for correctness.

Closest work is PM-KVQ for progressive KV allocation, Downshift for in-place narrowing, and Kakade–Langford for continuation-value weighting. [PM-KVQ](https://arxiv.org/abs/2505.18610), [Downshift](https://arxiv.org/abs/2612.18060), [Kakade–Langford](https://www.cs.utexas.edu/~shivaram/readings/b2hd-KakadeLangford2002.html)