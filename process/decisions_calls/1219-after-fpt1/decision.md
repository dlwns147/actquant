# What follows fpt1 on the state cost goal?
Local accumulated costs and generation-value costs have both ended without a design. Is a per-head cost still reachable, and which step runs next?

Options (outcome -> action):
A. Block-kernel test on stored text (working / checking / looping) across the 21 plans, CPU: a reduced kernel with no plan or history residual -> a transition-based cost is derived; residuals stay -> transition-based per-head costs are closed.
B. Whole-plan replay on the 24 long non-benchmark traces for all 21 locked plans, output distance and NLL change frozen before accuracy is read; about 1-2 GPU-h. Ranks clearly better than Eq. 8 -> what local costs miss is in the replay (interaction with KV noise, saturation, position), and a derivation explains which term; no better -> forced-token replay of any kind is closed as the carrier and only free generation is left.
C. Random equal-byte per-head plans with free generation on non-benchmark problems; about 10-25 GPU-h. Repeatable effects beyond Eq. 8 -> the missing variable is named; none -> the headroom is bounded.
D. KV cost model first test on exchanges where uniform is not the trivial winner, several documents; 5-10 GPU-h.
E. Route to the acceptance criterion: no method test is ready (no design distinct from existing methods survives). Ask the user to reframe: contribution = allocator or plan selector, not the cost.
Parallel starts are possible; say the order and what cancels what. If another step is better, name it.
