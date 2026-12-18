## K1

**1. Cause: a rival cause fires every WIN clause. One exists.**

The WIN clauses are "reorders the shared misorders with a frozen sign" and "beats the Eq. 8 DP at 7 MB". The rival is the readout RMS normalization, not saturation or interaction.

- The facts file says each GDN head readout goes through an RMS norm over its 128 values (modeling_qwen3_5.py 587, 734). That norm makes the head's output scale-invariant in the state norm.
- A state-norm outlier then explains the order of the plans. The pi_facts case is layer 22 head 16. It sits at 2 bit in P52DB7 (the Eq. 8 DP plan), and its norm was never measured under any other plan.
- Under a different plan that same head's width swings MATH accuracy from 55.8 (P73HX1017, 2 bit) to 16.7 (P56GC7, 2 bit). The head's own width therefore does not set the damage.
- A path-averaged price along the PW path integrates the gradient at points where the norm is small. There the normalized output has a large gradient. That inflates phi_h for heads whose norm is low along the path and deflates it for outlier heads.
- So the reordering and its sign are fixed by per-head state norm. A first-order price scaled by 1/||S_h|| would reproduce it with no saturation term c(1-e^-u) and no completeness property.
- The scale-invariance also breaks SaturQ's assumption that damage is a monotone function of a sum of unit costs. Under the RMS norm, a cost that shrinks the state norm changes the gain of every later error in that head.
- Clause values: the candidate's own numbers are the 0.14–0.68 fraction from E-0128 p24b and the K = 2 path. The reorder is real and the sign is frozen, because the norm ranking is fixed per head. The 7 MB DP then moves the outlier head to a wider width. That is the same fix E-0142 p1 names as the missing check (layer 22 head 16 at 16 bit under DB7). It beats Eq. 8 because it fixes one head, not because the price is better.
- The test that separates the two: regress phi_h on 1/||S_h|| across heads. If the residual is flat, the rival accounts for all of it.

**2. Method: the strongest omitted recipe is a first-order price with a norm correction.**

- Eq. 8 reweighted per head by the measured state norm, read from the plan's own run. It costs one forward pass, not K backward passes. It is a single price with no iteration.
- Outcome under which it is selected: it matches the path-averaged DP's order on the shared exchanges (H7 / HG7 / HX1017) and its MATH accuracy at 7 MB is within the 2.2-point noise recorded in E-0128. Then the path integral adds cost and no gain.
- Uncharged cost 1: the iteration "repriced at the new plan until it stops changing" has no convergence guarantee, and each repricing needs a PW run per plan.
- Uncharged cost 2: the candidate's own rival line says the whole-plan order cannot beat the divergence it splits. The record already shows that divergence is worse than Eq. 8: 0.715 against 0.638, with a difference of +0.077 [-0.146, +0.357] (E-0155 p2). Measured-divergence allocations lost to Eq. 8 by 5.7 ± 1.4 points at 9.08 MB and 9.2 ± 2.2 at 7 MB (E-0128 p27, p52).
- Completeness makes phi sum exactly to that same divergence. The divergence has no known edge over Eq. 8, so the exact split inherits that. The path integral changes the allocation only through how it splits the divergence, which is the quantity that reduces to the existing price.
- Directive: the K = 2 probes must stay at stride 16–32 (directives.md, "stride 1 (use 16-32)"). A path integral along PW is then taken at coarse stride, so the completeness claim holds only for the strided run, not the deployed one.

Sources: pi_facts.md items 1–5, candidate.md K1, directives.md.
