# PI blind (from memory, to be checked against Codex links)
Closest: STEPQuant (read-weighted g=A^T q second moment, diagonal/static), GGA Eq. 8 (gradient-weighted residual), GPTQ/OBQ (error weighted by
input covariance = read directions, for weights), ThinK (prunes key channels by query magnitude, static per request), Loki (keys/queries
low-rank, offline PCA basis stable across text), SparQ (top-r query components at decode), task-based quantisation (Shlezinger-Eldar),
error feedback/sigma-delta (shape noise into unread space). Not covered (guess): per-write, every-step, low-rank future-READ subspace of a
recurrent state as the causal carrier of termination failure; and that past queries do not predict it.
