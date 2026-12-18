# E-0152 p4 — does the layer pattern of the plan-to-plan movement M come from tokens switching in and out of the top-20/top-p support? (cached distributions, CPU)
Basis: reading process/readings/E-0152-p3
Follows: next
Advances: G-80 state cost model — theory (what the cost must predict: a sampler-boundary effect or a movement of the common probabilities)
Already measured: E-0152 p2 (no forecast ranks D), p3 (D = M + P; M repeats between documents 0.92, D 0.05; M against the earlier changed layer -0.95). Open fact: where in the output distribution the layer pattern of M sits.
Grounding: none — analysis of our own cached outputs.
Analysis: for two post-sampler distributions with supports SA, SB, a token present in only one side contributes (ln 2 / 2) x its probability to the JSD (natural log). So JSD = U + H exactly, U = (ln 2 / 2) x (mass only in A + mass only in B), H = the part on common tokens (not renormalised). P close to -M follows from small D and is no evidence. Truncation and renormalisation also act on H, so H is not a pre-sampler quantity. Unknown: whether the layer relation of M lives in U or in H.
Derivation: none — exact split; Feeds: Math target (state precision cost) — sampler-boundary model or layer-wise transfer with between-width error covariance.
Prediction: support switching explains the layer pattern: Cov(layer, M) sits mostly in U and the relation of H to the layer vanishes in both documents, vs strongest rival (the common probabilities themselves move): H keeps the strong negative relation to the layer in both documents.
Stop if: U + H does not reproduce the cached JSD to 1e-9 on every token, or the caches do not hold the true positive support -> report and end. No GPU run, no new replay; this does not settle the cause in the logits before truncation.
Executor: sonnet. CPU only. Never search the filesystem; never use pgrep -f / pgrep -af / pkill. Vectorised numpy, at most 8 processes with one thread each; about a minute in all. Reuse code/ana152_p3.py; edit no existing result file.
Work:
 1. Write the identity in the report; check U + H = JSD for M (A vs B), and for JSD(B,R), JSD(A,R).
 2. Per document and pooled, windows all / early (2K-6K) / late (10,241-16,384): means of U and H for M with block SE; D split into D_U and D_H (the U and H parts of JSD(B,R) minus those of JSD(A,R)).
 3. Spearman with bootstrap CI of U and H (for M) and of D_U, D_H against the index of the earlier changed layer; the shares Cov(layer, U) / Cov(layer, M) and Cov(layer, H) / Cov(layer, M).
 4. The same within each width step (2<->3, 3<->4, 4<->6): direction and n only, no claim below n = 5.
 5. Between-document Spearman of D_U and D_H: is either part of D repeatable (p3: D 0.05)?
Results (decided before the run): relation mostly in U and gone in H in both documents -> model the boundary crossing. H keeps it -> the boundary-only route ends; derive a layer-wise transfer with the between-width error covariance. Relation gone within width steps, or the documents disagree -> the layer effect is not identified; no layer-weighted cost. A fit to M alone promotes no allocation candidate.
Write results/probes/p4.md (Korean, answer first) + append to report.md. Commit only experiments/E-0152. Clean temp files.
