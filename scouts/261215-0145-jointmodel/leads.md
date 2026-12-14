## L1
Source: E-0121 p1 + E-0128 p3 (areas.md). Question: under which model of error propagation is plan error additive over KV units and state heads (so a 2-D MCKP DP is exact), and which measurable unit cost (horizon, position, metric) does that model prescribe? When is it not additive (KV x state interaction through the next layers / the shared residual stream)?
## L2
Source: GDN recurrence S_t = a_t S_{t-1}(I - b_t k_t k_t^T) + b_t v_t k_t^T. Question: a state quantization error injected every step is propagated by products of a_t (I - b_t k k^T); what does that predict for error growth vs generation length per head (decay rate, effective memory), and does it explain why long-horizon JSD but not short-window JSD tracks accuracy?
## L3
Source: rate-distortion / reverse water-filling bit allocation (classical transform coding) vs our cap- and length-free single search (D-103 / D-104). Question: does a distortion model D_u(b) per unit with a propagation weight give a closed-form allocation (one slope for all units) valid for every cap and length?
