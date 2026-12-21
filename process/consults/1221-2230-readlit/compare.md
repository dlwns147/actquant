# Compare PI (_pi.md) vs Codex (answer.md), 1221-2230-readlit
Agreed: GPTQ/OBQ, task-based quantisation, ThinK, Loki/SparQ, STEPQuant, error feedback are the right families; none shows per-write
future-read component as the causal carrier.
Codex adds (PI missed): SQuat (2503.24358) - estimates the future-read subspace from PROMPT queries (SVD) and orthogonalises key quant
error to it: the closest prior for the idea; SketchSSM (2609.33051) - offline basis of EFFECTIVE queries A^T q for GDN reads; SPARE,
Shared Value Basis (low-rank state); Expected Attention, LookaheadKV (future-query distribution proxies); DAMP (decay-based bits).
Evidence on subspace stability: SQuat Fig. 2 (same-domain transfer good, cross-domain worse); SketchSSM / Eigen Attention offline bases
transfer. Caution: our error is read through A (effective query), so q-PCA stability does not imply effective-read stability.
Correction to Codex text: the '78 % in-codec' number is not energy-matched (check c1); in-codec directional specificity not yet shown.
Implication for next step: E-0185 r44 static-basis test should include effective-query (A^T q) bases (SketchSSM-style) and a
prompt-query SVD basis (SQuat-style), cross-task and leave-one-out.
