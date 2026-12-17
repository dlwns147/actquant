# PI position (written before reading answer.md)
16K gradient was measured (E-0138 arm C) and lost badly (-18.75). I read the failure as a path problem more than a horizon problem:
the adjoint was taken on fp32 teacher-forced reference traces, so it prices perturbations of a trajectory the deployed 7 MB codec
does not follow (E-0142: by 4K the carried state of some heads is thousands of times off; cap hits dominate the loss). A long-horizon
adjoint on the wrong path amplifies late, trajectory-specific sensitivities, which reorders heads within layers (p3).
Proposal: no new 16K run. (1) Offline on existing tables: compare E (2K), F4 (4K) and C (16K) prices - per-width Spearman and
within-layer plan overlap by horizon - to locate where the horizon reorders heads (CPU only). (2) Carry the horizon into srp1 as a
derived term: the price should be the adjoint on the deployed (replayed codec) path, truncated where the path stays close to the
reference; state when a longer horizon helps vs hurts. 16K reference-path gradient as a selector stays retired.
