# Decision: the next step after E-0152 p3 on the state cost-model goal (G-80)
Options:
1. Cached split of the plan-to-plan JSD into the part from tokens present in only one top-20/top-p support and the part on common tokens, against the layer of the earlier change (CPU, minutes; ready). Decides whether the layer pattern is a sampler-boundary effect.
2. Null control (GPU, ~16 replays of ~5 min, about 1.3 GPU-h; needs a small hook in the existing replay code): the SAME base plan replayed with a negligible persistent perturbation injected at one layer (layers 1, 5, 9, 13, 17, 22; two amplitudes, 1x and 1/4x), scored as in p3; plus 3 nulls on the fp32-state reference. Decides whether the movement M and the scatter of D are produced by any change at that layer or by the width change itself.
3. Both in one call: 1 first, then 2 with the split of 1 applied to the nulls.
4. Shortest route to the acceptance criterion: skip the diagnosis; build ~20 equal-byte plans that differ in many heads, measure them and score Eq. 8, its variants and a simple rule (about 2-4 GPU-h). No derived design of ours is ready for that contest.
Portfolio: state goal, strategy closures since the last review: 1. KV goal waits behind state (G-81). Follow-up budget of the current hypothesis: 10 GPU-h, 2.3 spent.
