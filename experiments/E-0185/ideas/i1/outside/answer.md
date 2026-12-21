## Evidence

**Closed quantity.** The per-head bit-width vector under a fixed state-memory budget. The open decision is which information about a write must survive for the model to behave correctly. Keep HX1017+quad fixed while identifying that information (`question.md:3–4`, `user_words.md:97,144`).

Huang et al. explicitly recognize that equal-magnitude residuals differ through their direction, subsequent queries and downstream mappings. GGA uses future-loss gradients, while PW preserves recent writes separately. On Qwen3.5-4B/9B, GGA+PW-S8 achieved seven-task averages of 69.83%/78.63%. [GGA, introduction and abstract](https://arxiv.org/html/2610.39931v1)

Yao et al. incorporate memory lifetime and key-row readout impact into STEPQuant, reporting near-FP32 accuracy at nominal six bits on Qwen3.8-27B and Kimi-Linear-48B-A3B-Instruct. [STEPQuant, abstract](https://arxiv.org/abs/2609.38169)

Our evidence separates three phenomena.

- **Repeated writes.** On DB7/K3, sustained state restoration reduced nontermination by 62 percentage points at p1. A one-shot restoration changed it by +4 [−12,+21] pp (`experiments/E-0184/results.jsonl:2`).
- **Nonmonotonic restoration.** After the implementation fix, on 200 nonbenchmark HX1017+quad prompts, nontermination was 65% unmodified, 59% with all layers restored, and 53.5% restoring only J={11,12,14}. The all-minus-J difference was +5.5 [1.0,10.5] pp. DB7 had the opposite ordering (`experiments/E-0184/results/d1/finding_d1nb.md:10,20–21`).
- **Format.** On 32 selected B2T ZebraLogic format failures, stopping quantization at answer onset recovered 72.9 [62.5,82.3] pp of format retention. Restoring J recovered 42.7 pp. These are different widths from HX1017 (`experiments/E-0184/results.jsonl:12`).

## Gap

**Can a write error invisible to subsequent exact recurrent reads become behaviorally damaging through the next quantization operation?**

A read-visible versus orthogonal intervention alone cannot distinguish direct readout from an error that changes future rounding boundaries. The latter would make an apparently invisible direction important and undermine a width model based solely on query visibility. Both published accounts above leave this intervention unresolved.

The corrected 5.5 pp reversal measures an exit discrepancy, with approximately 2.4 pp standard error inferred from its interval. Its recoverable accuracy gain is unknown. HX1017+quad achieved 77.80% MATH and 85.90% ZebraLogic, giving absolute accuracy ceilings of 22.20 and 14.10 pp. The historical paired nearest-versus-quad scorer had SE 1.18 and 1.12 pp respectively (`experiments/E-0173/results/probes/p4.md:21–25`). Neither ceiling measures the share addressable by this mechanism.

## Hypothesis

**Cause.** Import the finite-horizon unobservable subspace from control theory. Dahleh, Dahleh and Verghese establish that the nullspace of the stacked observation operator contains precisely the initial perturbations invisible over that horizon ([Discrete-Time Analysis, §24.3, equation 24.3 and following discussion](https://eng.libretexts.org/Bookshelves/Industrial_and_Systems_Engineering/Book%3A_Dynamic_Systems_and_Control_%28Dahleh_Dahleh_and_Verghese%29/24%3A_Observability/24.03%3A_Discrete-Time_Analysis)).

For one head, write the fixed-input recurrence in key-by-value orientation as \(S_i=A_iS_{i-1}+B_i\), with read \(q_i^\top S_i\). Stack rows \(q_i^\top A_i\cdots A_{t+1}\) for the next two reads into \(O\). For realized write residual \(E\), define

\[
V=O^\dagger OE,\qquad N=E-V.
\]

**Proposition.** With identical inputs, unchanged PW contributions and exact subsequent transitions, injecting \(N\) after write \(t\) leaves both reads unchanged. With requantization, this guarantee disappears.

**Proof sketch.** Exact read differences stack to \(ON=0\). At the next write, let \(D(X)=Q(X)-X\). The additional state difference is \(D(X+A_{t+1}N)-D(X)\). This difference need not lie in the remaining observation kernel. Even coordinatewise rounding can map a cancelling pair of perturbations into unequal code changes.

I hypothesize that this conversion of invisible error into visible error contributes materially to repeated-write damage. The strongest rival is direct read visibility followed by token divergence, with requantization contributing little additional causal effect. The restoration reversal could then arise entirely from different generated histories.

## Cheapest discriminating measurement

Use fresh nonbenchmark prompts, the deployed br184q codec and identical dither counters. Preserve the PW queue. The earlier approximate emulator failed deployment parity by 25–27.1 pp (`experiments/E-0184/results.jsonl:6`).

1. At a common prefix, record one historical-state write and the following two transitions. Construct \(V,N\) using the actual future transitions. Scale each to the smaller nonzero Frobenius norm. Report degenerate cases separately.
2. Cross injected component \(V/N\) with the next historical-state write being either live quad or **frozen residual**. Frozen residual applies the unperturbed branch’s recorded additive quantization error to the perturbed prequantized state. Include zero-injection controls in both branches. This keeps the baseline trajectory identical.
3. Replay the two tokens identically. Verify the frozen-\(N\) read difference against numerical precision. Measure second-read change, changed codes, and paired exit/format logit changes. Repeat with opposite injection signs to expose directional asymmetry.
4. For the all-versus-J reversal, cross the first divergent token from each branch with the two pre-token recurrent states, holding KV and sampler draws common. Continue freely to 16,384 tokens. Report the paired nontermination contrast within each imposed token and the token-by-state interaction. Measure answer parsing separately.

**Kill condition.** Retire requantization-mediated invisibility if live-\(N\) produces no resolved excess behavioral effect over frozen-\(N\) while matched \(V\) does, or if the restoration ordering follows the imposed token alone. A null result with insufficient precision remains unresolved.

This changes the information needed by a subsequent width model. The earlier observability derivation reduced to weighted readout MSE (`tried.md:24`). Here the intervention isolates the nonlinear writeback path that its fixed-transition proof excludes.

**No allocation remedy yet.** No recorded head-level case establishes this conversion or an equal-byte width decision it would reverse. Measure that first. The diagnostic adds no serving operations or stored bytes. Its GPU cost and prospective accuracy gain remain unknown.