I've read the charter, directives, ledger, graveyard and the C-0039 claim. Now I'm writing the three S1 proposals for thread T10.

# S1 Diagnose — Thread T10 (C-0039: is the quantization error aimed at answer-separating directions?)

## Summary
This answer covers C-0039 only. C-0039 says that at 5.155 and 5.762 GiB the knapsack has more total error than s0le in the final hidden state, but less error inside the small subspace that separates the model's answer from its top competitors. I propose three cheap diagnostic experiments, all on L40S GPUs and all between 1 and 6 GPU-hours. The top one directly tests whether that subspace ranks the arms differently from total error and from TR (the archived centred-logit MSE reading), because if it does not, C-0039 is just another fidelity variant. I am moderately confident the measurement can discriminate. Neither model knows the outcome yet; the claim currently rests on reasoning only [INFER].

**Caveat on literature.** I did not run a literature search in this session. So I cite no new papers, and the directive to verify every research gap is not yet met for this thread. The cheapest fix is one search pass before any prereg, covering "logit-lens / unembedding-subspace error", "decision-relevant quantization error" and "projected error onto readout directions".

## Theory in one paragraph and the nearest previous attempts
Let δh be the error in the final hidden state and U the unembedding matrix. The error in the logit gap between answer a and competitor c is (u_a − u_c)ᵀδh. A decision flips only through these gaps [INFER]. Let S be span{u_a − u_c : c among the top-5 FP16 competitors}. The decision-relevant energy is then E_in = ‖P_S δh‖², computed with the Gram metric of the difference vectors so that it equals the logit-gap error energy. The remainder is E_⊥ = ‖δh‖² − E_in.

The nearest previous attempts are:
- **TR**, the centred-logit MSE over the whole vocabulary, which ranked the knapsack below s0le (C-0002).
- **R10 spectral S** (graveyard G-0084): its trace control equalled or beat it.
- **Margin erosion H3** (G-0022, ledger R10 H3).

What separates C-0039 from these is that it restricts the error to the answer's own competitor directions. TR averages over all ~150k tokens, which this hypothesis claims is dominated by E_⊥. Margin erosion uses only the signed top-1 margin, not the subspace energy [INFER]. If E_in ranks the arms the same way as TR, C-0039 adds nothing and goes to the graveyard as a TR variant. Proposal 1 is built around exactly that risk.

The answer token on prose is the FP16 top-1 token, so the reading needs no benchmark data. On prose it is not a J variant: it is not a JSD/KL/CE form; it is an energy in a specific subspace [INFER]. A reviewer could still argue that it is a "token-restricted logit fidelity" and so a TR relative. The control in Proposal 1 is what answers that.

---

## Proposal 1 (top): E_in vs E_⊥ vs TR on prose, for the knapsack, s0le and the four other independent arms

1. **What it tests:** the C-0039 predictions directly, plus the question of whether E_in is just TR.

2. **What is measured.** Final hidden states (before the last norm, and after the norm with the norm's Jacobian applied) at every token of 16 gov_report documents at 16K context. These are the same prose documents J uses, so no new corpus is chosen. The configurations are FP16, the knapsack, s0le, rjsd, sgap, genome and cpf at 5.155 and 5.762 GiB. For each position:
   - total ‖δh‖²;
   - E_in, with S built from the FP16 top-1 token and its top-5 FP16 competitors;
   - E_⊥;
   - the ratio ρ = E_in / ‖δh‖²;
   - TR restricted to the same 6 tokens, as a control;
   - E_rand: the energy in a random 5-dimensional subspace, and in a 5-dimensional subspace built from random vocabulary rows (a frequency-matched null).

3. **Predictions under each hypothesis:**

| Hypothesis | Knapsack vs s0le, E_in | Total ‖δh‖² ordering | ρ vs E_rand | Rank of E_in across 6 arms vs TR |
|---|---|---|---|---|
| **C-0039 (error steered off the answer directions)** | knapsack lower at both budgets | knapsack higher | knapsack ρ below the null; s0le ρ near or above the null | differs from TR (Kendall τ < 0.5) |
| **H-TR (E_in is just a rescaled total error)** | knapsack higher (follows total error) | knapsack higher | ρ ≈ E_rand for both arms | same as TR (τ ≥ 0.8) |
| **H-bias (C-0024: a constant class-preference offset drives the decision, not the variance)** | E_in is similar for both arms, but the *mean* of the signed gap error differs | either | either | uninformative; the signed-mean split below separates it |
| **H-irrelevant (decisions on verdict items are not driven by prose subspaces)** | either | either | either | E_in fails on the panel, but Proposal 3 shows low transfer |

   The signed-mean split is a secondary readout. For each competitor direction, decompose the gap error into its mean over positions and its variance. H-bias predicts the knapsack difference lies in the mean; C-0039 predicts it lies in the variance [INFER].

4. **Smallest setup:**
   - Use the existing intact configurations (`archs.csv` per arm) and the existing probe scaffold in `tests/`.
   - That is 7 configurations × 2 budgets, with FP16 shared, so 13 forward passes over 16 documents.
   - Store only per-position scalars plus the FP16 top-6 indices; no hidden states go to disk.
   - Smoke-test on one document first. Wrap the forward pass in `torch.no_grad()` and project in chunks to avoid the 12-02 OOM.

5. **Known-answer sanity checks:**
   - **(a)** FP16 against itself gives E_in = E_⊥ = 0.
   - **(b)** Inject isotropic Gaussian noise into FP16's hidden state: ρ must come out at about 5/d (d = 4096), within the Monte-Carlo error.
   - **(c)** Inject noise only along u_a − u_c: ρ must come out at about 1.
   - **(d)** A TR recomputed for s0le must match the archived TR ordering at both targets.

6. **Cost:** about 13 passes × 16 documents × 16K tokens. Using the timing of the earlier J/TR probes this is about 0.3 GPU-h per pass, so roughly 4–6 L40S GPU-hours including the smoke test. That is well under the 64 GPU-h cap.

7. **What each outcome changes in the ledger:**
   - **C-0039 pattern at both budgets, and E_in rank differs from TR:** C-0039 becomes "supported (diagnostic)". E_in becomes a candidate search metric, and the next stage is S3/S4: a prospective PoC that runs E_in-driven search on fresh six-task items with no knapsack seeding. The panel is used to reject only.
   - **E_in tracks TR:** C-0039 is falsified as stated. A graveyard entry records "competitor-subspace energy = TR variant", with revive_if "a different subspace (e.g. a task-answer subspace) separates from TR".
   - **Mean, not variance, differs:** C-0039 becomes evidence for the T01 offset mechanism (C-0024). This changes T01's picture, so T01 must be notified.

---

## Proposal 2: Does decision-token E_in predict which items flip? (labelled diagnosis on stored verdict prompts)

1. **What it tests:** C-0039's causal link: is error in the answer subspace what flips answers? It also bears on the C-0005 observation (38 ICL items correct only for the knapsack vs 5 only for s0le at 5.762, with first-token top-1 tied at 1.000).

2. **What is measured.** At the decision positions of the stored ICL, TREC coarse and banking77 prompts (verdict items used only as a labelled diagnosis, as the charter allows):
   - E_in, with S built from the gold label's first token against the other label tokens;
   - E_⊥, ‖δh‖² and the 6-token TR.
   The question is whether E_in predicts the per-item discordant outcome (knapsack-only correct vs s0le-only correct) better than total error, scored by AUROC with a cluster bootstrap.

3. **Predictions:**

| Hypothesis | AUROC(E_in difference → discordant direction) | AUROC(total error difference) |
|---|---|---|
| **C-0039** | ≥ 0.65, and above the total-error AUROC | near 0.5 |
| **H-TR** | ≈ the total-error AUROC | ≈ the E_in AUROC |
| **C-0042 (answer stability under shuffling)** | near 0.5, because flips come from instability in which answer is retrieved, not from readout-gap error | near 0.5 |

4. **Smallest setup:** the 5.762 knapsack and s0le arms plus FP16, on the 43 discordant ICL items and matched concordant controls (TREC from C-0008 / R17), with one forward pass per prompt.

5. **Sanity check:** on concordant-correct items the signed gap error must not cross zero. A known flip, an s0le json_kv suffix-copy error from C-0006, must show a large gap error at the failing token.

6. **Cost:** about 2–3 L40S GPU-hours.

7. **Ledger effect and caveat:** this adds an observation linking subspace error to decisions. On its own it cannot support a metric, because the panel is over-used and fit only to reject. Note that HELMET first-token top-1 is 1.000 for both arms on ICL, so the decisive token may be later in the answer span. The probe must use the first token where the two arms diverge.

---

## Proposal 3: Does the prose competitor subspace transfer to the answer subspaces of the task?

1. **What it tests:** whether a benchmark-free E_in can work at all. A prose-built S is only a valid search metric if it overlaps the label and answer directions that tasks score.

2. **What is measured:** principal angles between two subspaces.
   - The pooled prose subspace: the top-k principal components of {u_a − u_c} over all prose positions.
   - The task-answer subspace: the label-difference vectors for banking77, clinic150 and TREC.
   I also measure the share of verdict-position E_in that is captured by the prose subspace.

3. **Predictions:**

| Hypothesis | Captured share for k = 64 |
|---|---|
| **Transfer** (C-0039 can be a metric) | well above the random-subspace share (64/4096 ≈ 1.6%) |
| **No transfer** | ≈ 1.6% |

   Under no transfer, C-0039 can at best be a per-task diagnostic, not a benchmark-free metric. That outcome would push the thread toward an answer subspace built from task structure on non-verdict items.

4. **Setup and cost:** the projection needs only U and the stored FP16 top-k indices from Proposal 1, so it costs about 0 GPU-h on CPU. A further pass of under 1 GPU-h is needed only if the decision-position errors from Proposal 2 have to be recomputed.

5. **Sanity check:** a subspace built from the label tokens themselves must capture 100%.

---

## Why the top proposal beats the others
Proposal 1 is the only one that can kill C-0039 cheaply and cleanly. If E_in ranks the arms the same way as TR, the hypothesis is a fidelity variant and goes to the graveyard, and both later proposals become moot. If it does not, its output is directly the benchmark-free quantity a search metric would use, measured on all six independent arms.

Proposal 2 depends on verdict items, which can only reject, and it cannot establish a metric. Proposal 3 is nearly free but only matters once Proposal 1 shows that E_in separates from TR. Run Proposal 1 first, and fold Proposal 3 into its analysis at no extra GPU cost.

## Parking lot
- If S must come from task structure rather than prose, consider label-set subspaces built from non-verdict synthetic items. That belongs to S3, not here.