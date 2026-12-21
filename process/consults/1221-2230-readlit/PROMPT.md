# Consult: nearest published work to a measured mechanism (literature map, real links)
Mechanism measured (E-0185, Qwen3.5-4B hybrid, GatedDeltaNet state S per head 128x128, re-quantised every token, 2-8 bit, subtractive dither):
the per-write quantisation residual E_t is ~97 % in directions no future query reads; removing only its projection on the FUTURE-query
subspace (rank 8 of the next 64 reads, 3.2 % of residual energy, 80 % of read energy) recovers 87 % of the damage (78 % when the removal is
re-quantised in-codec); random/unread components of equal energy recover ~0; one-shot removal does nothing (must be every write).
A write-time estimate from the last 64 queries fails; static per-head prices (residual energy, STEPQuant omega E[g^2], Fisher) misrank equal-byte exchanges.
Answer in Korean, plain terms, every claim with a real link (arXiv/ACL/NeurIPS page). For each area, name the closest papers and say exactly
what they do vs our finding (same / weaker / different), and whether any already estimates the future-read subspace at write time:
1. read/output-aware quantisation of weights (GPTQ/OBQ Hessian = input covariance, task-based quantisation, Shlezinger/Eldar);
2. KV cache: query-aware key channel pruning / low-rank keys or queries (ThinK, Loki, SparQ, Eigen Attention, Palu, KVQuant, QJL/PolarQuant...);
3. recurrent/SSM/linear-attention state quantisation or compression (GGA, STEPQuant, PACE, Weyl dither, Quamba, any 2026 work);
4. error feedback / noise shaping into a null space (sigma-delta, GPTQ error propagation, Qronos, joint KV+state 2611.38968);
5. whether query subspaces of a head are stable across text (offline PCA of queries) - evidence for or against.
End with: the 3 closest priors, and what part of our finding is not covered by them.
