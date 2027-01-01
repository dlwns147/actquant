**Gradients are not the limit. I would test agreement between independently generated answers, using saved texts first.** The important change is to score a whole allocation policy by what it accomplishes during generation.

### 1. Score families outside output-distribution distance

Let \(b_i\) be bytes freed by cut \(i\). For marginal costs, lower the unit with the smallest cost per byte.

| Family | Quantity and rationale | Evidence against |
|---|---|---|
| Control and persistence | \(C_i=\sum_{k=1}^{T}\|A_i^k e_i\|^2/b_i\). Protect errors that survive future writes. | Steps 219–222. Cutting the slowest quarter gained 47 maths points and lost 32 puzzle points. |
| Local numerical sensitivity | \(C_i=\mathrm{range}_i\,\mathrm{RMSE}_i/b_i\). Protect fragile stored values regardless of immediate output. | Step 391. PM-KVQ’s simple ordering essentially tied ours on counters, but lost 3.5 answer points. |
| Cache reuse | \(C_i=\sum_k P(\text{reuse at }k)L_i(k)/b_i\), where \(L\) is lost recall. Protect information needed later. | Step 268 supports distance-dependent recall, but step 399 found timing mattered much more than unit choice. |
| Unique information | \(C_i=I(F;M_i\mid M_{-i})/b_i\), estimated through recovery of past facts \(F\). Avoid paying twice for redundant memories. | **Already partly tested.** Corrected step 137 found state supplied only 3.4–3.9% of the fact-retrieval margin. Per-unit conditional recall remains open. |
| Completion control | \(R=P(T_{\rm end}\le B)\), or accumulated closing hazard. Captures changes in generation length that KL misses. | Step 8’s strongest hazard head gained just 0.5 points freely. Step 264’s individual estimates were noisy. |
| Answer progress | \(J=E[\log p(a_{\rm self}\mid x_{\le t})-\log p(a_{\rm self}\mid x_{\le0})]\). Reward arriving at a decision earlier. | Step 6b used gold answers and moved −0.014 nat. Step 1d showed early answer availability despite failure to finish. Self-answer progress remains untested. |
| Outcome agreement | \(R=P(A_1=A_2\ne\varnothing)\). Reward reproducible solutions across independent trajectories. | Consistently wrong answers score highly. Step 244b’s related fork entropy failed on unseen sets. |

The lead’s other correction is important. `agree244.txt` already ranked ten known cuts at .99/1.00 using completion and agreement with the uncut model. Searching whole policies by independent self-agreement remains distinct. Step 294 searched whole queues using KL.

### 2. Pick and novelty

Search a small parameter vector controlling the state/KV exchange rate, state-head ordering mixture and remaining-length dependence. Each candidate generates the existing legal one-unit-at-a-time queue.

The nearest published precedent is [TTRL, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/be690ea16f005c174f6c4102a5970e67-Abstract-Conference.html), which uses sampled-answer consensus as an unlabeled training reward. Our potential contribution is applying such rewards to constrained dynamic hybrid-memory allocation and demonstrating that they select better unseen schedules. Consensus itself is established.

### 3. Noise and cost

Step 383 recorded 27 versus 52 exclusive successes among 400 paired texts. Hence

\[
s=\sqrt{79/400-(25/400)^2}=0.440.
\]

A three-point difference needs approximately 827 independent pairs for a 95% interval of radius three points, or 1,687 for 80% power at two-sided 5%.

Self-agreement needs two draws per item per plan. Assuming the same paired SD, that means **6,748 generated texts across two plans**, roughly **34 GPU-hours** using step 383’s budget of four GPU-hours per 800 texts. Actual agreement variance and its relationship to accuracy are unknown. Estimate both before spending.

### 4. Cheapest falsification

Use existing two-seed answers. Normalize final answers without grading. Report agreement both unconditionally and among items where all four draws finish. Bootstrap by item. The latter comparison has little room given step 383’s identical 97.5% conditional accuracy.

I would authorize only the offline screen. A successful ranking driven entirely by completion still needs evidence across long tasks, including its content trade-off.

```
PICK      Whole-policy self-agreement
QUANTITY  P(two valid independent final answers agree)
TEST      Saved Of/Og, Og/Op, Og/Oh, Og/Oy draws
BAR       Correct direction on all four, pooled paired CI above zero
COST      0 GPU-h screen; approximately 34 GPU-h per powered comparison
KILL      Miss either KL reversal, or gain solely through task-specific endings
```