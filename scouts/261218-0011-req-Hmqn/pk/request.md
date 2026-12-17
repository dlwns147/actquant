# Request (user, 12-18 00:3x, verbatim)
"16k gradient 를 해도 되는데 맨날 gradeint 를 잴수 있는 건 아니잖아 그거까지 확장하면 좋겠는데"
(= "Using a 16K gradient is fine, but we cannot always measure a gradient; I'd like the method extended to that case too.")
Earlier related user question (12-17): "gradient 를 직접 안구하고 근사할수도 있나? ptq방법들처럼"

# Facts the PI attaches
- Current pricing candidates (E-0138 p1/p2, running): A = Eq. 8 adjoint on WikiText 2x2048; B = A x c(tau,W)^2 (arXiv:2612.12939,
  which also applies the correction to 4-bit GGA state quantization: Table 5, GDN-1.3B RULER-2K corrected 2K 45.78 / raw 2K 41.59 /
  raw 32K 45.82); C = the same adjoint on 24 non-bench 16K reasoning traces (chunked backward); p2 adds E (2K-truncated adjoint on
  the same traces) and F (horizon-masked prices 4K/16K). All need a full-model backward; C/F need it over 16K tokens.
- Why a gradient is not always available: backward over 16K x 32 layers needs checkpointing and several GPU-h per model; every new
  model, KV setting (K3 changes layer 0-11 state costs x0.15-0.30, p73), codec or target length needs a new pass; deployment-side
  or online re-allocation has no backward at all.
- Analysis note 1218-gradfree (note_gradfree.md): exact quadratic price C_T = 1/8 E sum_t ||sum_s G_{t,s} xi_s||^2 (lht1).
  Forward-only local proxy P = f_h/8 * R_h,w(T), R = E sum_t sum_{s<t} ||U_t P(t,s) xi_s||^2 (keeps propagation through gate and
  delta-rule erasure and read alignment; drops downstream paths, cross-write terms; scalar f_h). R accumulates in one forward pass by
  propagating the state-error outer product. Head-dependent f_h can rerank; only a common scale is safe; one JSD total identifies
  one multiplier per head only. Cheapest check: one preselected equal-byte exchange between early heads and layers 10-17 where proxy
  and incumbent disagree, scored on existing long traces.
- p76: direct single-head JSD replay costs ~75 s per head/width cell (16.4 GPU-h per full width grid); p72/p76: long-trace JSD
  orders plans like accuracy; WikiText 2K does not. p29: 2K Eq. 8 Spearman 0.93 with gate memory length.
- p73: the failure sits in layers 10-17 (+17.9±2.2 from swapping them); K3 shrinks layer 0-11 state costs.
- User constraints: no stride 1; no 2-bit base; no head groups in state costs; state-only first; derivation before knob probes;
  minimal, justified long measurements; target length not fixed at 16K; no grid over every head when a one-pass route exists.

# Decision it serves
Whether D1's state allocator can be specified so that it works without a gradient (forward-only, or a one-time short gradient
that transfers), and how close it must stay to the 16K-gradient price to be adopted.
