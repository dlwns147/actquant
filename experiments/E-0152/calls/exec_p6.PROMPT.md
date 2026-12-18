# E-0152 p6 — do the residuals of the shared-redraw distance formula carry the loss change D of a swap? (cached distributions, CPU)
Basis: reading process/readings/E-0152-p5
Follows: next
Advances: G-80 state cost model — theory (is a per-swap variance change delta the quantity a state cost must predict)
Already measured: E-0152 p3 (M, D), p4 (not a support effect), p5 (J_ij = max(M_i,M_j) within 2.4% / 8.6%; mean D positive by about 3 block SE; spread of D about twice the block SE; D does not repeat between documents). Open fact: whether the departure from max is the loss change.
Plan: the one fact open on the cached data is whether T = J - M equals D; all of it is in this call. Yes -> derive delta from state error statistics; only its mean -> keep the movement model, not for choosing swaps; no -> drop the unequal-variance redraw and restore the cross-covariance with the reference.
Grounding: none — analysis of our own cached outputs.
Analysis: redraw with unequal variances, first changed layers l_i < l_j, downstream energies F_i, F_j, fresh energies F_i + delta_i, F_j + delta_j, all fresh errors orthogonal to each other, to the old ones and to the part shared with the reference: E M_i = 2F_i + delta_i, E D_i = delta_i, E G_ij = F_j, so E[J_ij - M_i] = E[M_j - 2G_ij] = delta_j for every earlier i. No fitted constant; the reference R is not used in T. Unknown: whether T_ij matches D_j and does not depend on i.
Derivation: none — the extension above, to be written out; Feeds: Math target (state precision cost) — the variance change delta as the predicted quantity, or the cross-covariance term.
Prediction: T_ij averaged over i equals D_j in level and between swaps in both documents, vs strongest rival (reference cross term or partial correlation between swaps): T depends on i, or disagrees with D in sign or size, and on separated blocks does not beat the common mean of D.
Stop if: the bias of T - D exceeds its block uncertainty (2 SE) in both documents, or T_ij depends on i beyond 2 SE in both -> the variance-change account ends; write that and skip item 4.
Executor: sonnet. CPU only. Never search the filesystem; never use pgrep -f / pgrep -af / pkill. Vectorised numpy, at most 8 processes with one thread each; about a minute. Reuse code/ana152_p5.py and its cached J; edit no existing result file.
Work:
 1. Write out the model. T_ij = J_ij - M_i for pairs with l_i < l_j only (equal earliest layers excluded from the primary test). First check: do the doc 2 pairs with r > 1 (negative T) fit the D of their j?
 2. Per document and window: mean of T_ij - D_j with block SE; per j the mean over i; dependence on l_i (slope with SE, bootstrap over swaps and over blocks).
 3. Level and per-swap agreement: mean T against mean D; centred error; Spearman of T_j and D_j. T and D share tokens, so label this as shared-noise agreement, no prediction.
 4. Separated blocks: T from one half of the blocks predicts D in the other half (halves split in time with one block dropped between, both directions), against 0 and against the training half's common mean of D; mean squared error with a bootstrap over swaps.
 5. Reliability: split-half Spearman of D within a document, beside the between-document 0.05.
Results (decided before the run): T reproduces level and swap differences in both documents and beats the common mean on separated blocks -> delta is the target. Only the mean -> movement model kept, not for swaps. Signs conflict or T depends on i -> unequal-variance redraw dropped.
Write results/probes/p6.md (Korean, answer first) + append to report.md. Commit only experiments/E-0152. Clean temp files.
