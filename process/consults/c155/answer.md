**Pick signed marginal damage as the first test. Neither candidate has evidence today that it improves the deployed queue.** Step 191 put the state ranks at .97–.99 against GGA+PW, with identical reach. Step 196 changed the queue and worsened held-out damage in all 12 splits. The next method needs to change what a cut is priced *against*.

### 1. Price each cut against the errors already committed

Let \(u_j\) be the signed first-order effect of candidate cut \(j\) over aligned future readout windows and calibration scenarios. Let \(e_t\) be the sum of the effects of cuts actually taken, shifted by their ages at time \(t\). Price \(j\) by
\[
\frac{\|e_t+u_j\|_W^2-\|e_t\|_W^2}{2\Delta B_j},
\]
where \(W\) weights scenarios and window lengths. Recompute after every accepted cut. A cut can become cheaper when its effect opposes an earlier cut. State and KV use the same readout coordinates, and each action still lowers one head.

At runtime, observe the actual head, transition and time of each committed cut. Store an 8-byte event record and use shared FP32 tables of signed, piecewise-constant effects per transition, switch point and window. At a cap event, reconstruct \(e_t\) by overlapping each event’s age-shifted windows with the forecast windows. With \(C\) committed cuts and \(D\) scenario-window coordinates, this costs \(O(CD)\) operations and \(4D\) scratch bytes, then \(O(D)\) per candidate. Charge the ledger and scratch against the cap. This estimates committed errors from the cut history. Exact accumulated error would require a reference trajectory.

Step 169 measured 1.55× damage from reinforcing writes at matched bytes and squared cost. Step 176 found .99 rank agreement after removing its reinforcement term. That was within-head reinforcement, so the cross-head and state–KV terms remain open. Step 44 shows that even signed first-order sums can miss nonlinear interactions. The closest precedents are recurrent rounding cross terms in LoReS and sequential error compensation in GPTQ. [LoReS](https://arxiv.org/abs/2611.01864) · [GPTQ](https://arxiv.org/abs/2210.17323)

**Kill test.** Extend `cross197.py`. At each recorded switch, seed the accumulator with the same cuts, then continue the queue one head at a time to the same byte target. Use signed width differences from `st_S1r` and aligned KV probes. First give the signed rule the held text’s future effects, then fit on other texts and score the held text. Resample whole texts. Identical actions or a paired 95% upper bound at or below zero on the reduction in signed squared damage kills that screen. The oracle is optimistic within the same-switch linear proxy.

### 2. Price the conversion the current query would actually see

For each candidate, trial-decode the live head at its proposed width. Let \(\delta y_j\) be the difference between its trial and current readout on the latest real query. For state, use \(\delta y_j=(\widehat S_j-S_j)q_j\). For KV, recompute the attention readout with the same query and trial K/V. Score
\[
\frac{F_j+\alpha_j\|\delta y_j\|^2}{\Delta B_j}.
\]
Fit \(\alpha_j\ge0\) on calibration replay. \(F_j\) is the calibrated contribution from subsequent writes, so the conversion enters once.

Retain \(2\sum_j d_{q,j}\) bytes of BF16 queries, counting all query vectors served by each KV head. Stream one codec group at a time. A trial costs \(O(d_kd_v)\) for state or \(O(m(d_k+d_v))\) per KV query over \(m\) cached entries. Step 148 supports sensitivity to the inherited state, with +4.0 points for delaying its cut. Step 196 shows a weak early state penalty at 6 and 4 bits and a flat KV curve, so immediate readout may predict little of the later damage. [GGA+PW](https://arxiv.org/abs/2610.39931) · [DEFECT](https://arxiv.org/abs/2612.22714)

**Kill test.** Use step 197’s leave-one-text-out shared price versus the held text’s oracle width prices at matched bytes. If even future-aware personalization has a paired 95% upper bound at or below zero on savings, drop the live-query predictor. A positive oracle only licenses replay with actual queries.

I’d run candidate 1 first. It targets a missing marginal term directly, and the saved probes can screen it before any kernel work. I could inspect the scripts and logs here. The probe arrays were unavailable in this checkout, so neither screen was run.