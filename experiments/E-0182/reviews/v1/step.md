# E-0182 plan (from consult 1221-0050-accerr, agreed with Codex)
Step 1 (<= 0.5 GPU-h, replay only): on the E-0170/E-0180 forced-replay captures (4 traces, T=512, 24 layers), per head and width:
 (a) codec residual statistics quad vs nearest at each width: mean, variance, lag-1..32 autocorrelation of scale-normalized writeback
     residuals, clipping rate;
 (b) gradient-free noise gain G_h(w) = sum over the trace of the propagated injected residual energy through the stored gate/key
     transitions, read through the query (tr C P C^T, rank-one propagation of sampled residuals), compared with replay readout error.
Step 2 (frozen before any generation): 6 equal-byte plans (exact packed budget 6,998,368 B or the HX1017 ledger value) = HX1017 +
 single width swaps and one combined swap (A+B for additivity), chosen where candidate costs disagree: C2 (quad and nearest pricing),
 label-grad C5, flat |d|, published Eq. 8, noise gain G. Every cost's predicted order is written to forecasts.json BEFORE generation.
Step 3 truth (~3 GPU-h, one gs15 GPU): fresh non-benchmark prompts (DeepScaleR not used in E-0172/E-0178 traces) 160 math + 40
 structured-output prompts that demand a JSON answer with request-specific required keys; quad codec, W4 awqclipstd, K3 g128, PW-S8,
 production sampler, seed 182001, cap 16,384. Outcomes: missing </think> exit share, required-key loss share (all items), length.
 Paired by item vs HX1017. Score each cost by pairs ordered correctly among resolved pairs (> 2 pp) and by sign on the combined arm;
 additivity: dY(A+B) vs dY(A)+dY(B). Unresolved -> 512 x 2 seeds (~15 GPU-h, needs budget raise).
No benchmark item is used anywhere in the cost or the truth; accuracy is not read here.
