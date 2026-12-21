# E-0188 facts (incumbent, measured deficit, raw cases)

Incumbent: HX1017 plan (6,997,856 B state) with PW-S8 codec (8-write fp8 queue, re-encode every step) + quad subtractive dither on 2-bit heads; Qwen3.5-4B, AWQ W4, KIVI K3 g128; 24 GDN layers x 32 heads = 768 heads, S 128x128 per head.

Mechanism (E-0185, checked parts in RESEARCH.md Results):
- Residual E_t = decode(Q(S_t)) - S_t; first consumed at t+1 via r = a(I - b k k^T) q (transported read).
- Oracle future-read subspace (rank 8 of next 64 transported reads; 80 % of read energy, 3.2 % of residual energy) carries 87-97 % of forced-window KL damage; equal-energy random / unread ~0 (results/foldm.json, r46 matched-energy PASS).
- Circularity test r54 PASS: basis from half the reads keeps 0.97 (T) / 0.93 (S) of gain on unseen reads (results/fc.json).
- One-shot removal does nothing; repeated (every-step) removal needed.
- Write-time bases fail to reach oracle (results/stab.json, stab2.json): causal (past reads) 0.82 vs oracle 0.95; static / r = Aq / prompt-query (SQuat-style) 0.73-0.86; overlap with oracle 0.43-0.59.
- Fisher-weighted price fails (rho 0.34-0.40); price-from-Fisher plan test failed.
- Headroom: exact state vs HX1017+quad pooled +8.3 pp [4.0, 12.6] (Zebra +13.3, MATH +4.5 n.s.) (results/dev_verdict.json).
- Full error feedback on all 768 heads costs 12.6 MB > budget.

Generality (E-0186 pilot, n=4, simplified per-row RTN harness): Qwen GDN 7 b X/F 0.88, Nemotron Mamba-2 10 b X/F 0.86; causal past-read basis V/F 0.54 GDN vs 0.89 Mamba-2 (delta-rule erase is a candidate reason GDN reads are less predictable).

Running alternative: E-0187 deferred commit (Q9: PW queue repurposed, commit period 9 at exactly 6,997,856 B; D4F funded by HX1017 allocator), stage 1 in progress.

Known priors: SQuat 2503.24358, SketchSSM 2609.33051, Joint KV+State 2611.38968 (error feedback), STEP, GGA (Eq. 8), PACE (deferred), LeapQuant, DAMP, SPARE, Shared Value Basis, Expected Attention, LookaheadKV.

Literature scout 12-22 (process/consults/1222-0110-readsubspace-lit/answer.md): finding not published; nearest = 2609.30950 (diagonal observability Gramian, bit allocation only), STEPQuant 2609.38169 (coordinatewise readout energy); conflicting public note: projecting error out along current readout hurt Mamba-2 ppl (thymeed repo).
