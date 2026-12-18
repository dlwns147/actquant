# cst1 — does a benchmark-free stop / continue risk carry the sign of a width plan's effect on finishing correctly?
Source: Codex reading process/readings/E-0153-p5 (`next`); candidate K1 (facts/candidate_K1.md), both gates PARK with the question rated valuable; user G-90. Advances: G-80 — theory.
Framing source: codex process/readings/E-0153-p5/reading.md: "Ask what assumptions let benchmark-free K1 history pairs preserve the sign of that contrast."

The step as the reading poses it (verbatim): "One finite-horizon derivation using vsp1. Define a hybrid that changes only sampled think-close mass on a common W4/K3 prefix, holding the conditional token laws within both branches and the final-answer decoder fixed. The exact one-prefix correctness effect is Δp_close(h) × [V_close(h)−V_continue(h)], where each branch value is the probability of a correct finish by the cap. Telescope over the declared hybrid's prefix distribution to get the close-only plan contrast and identify the remainder from altered history visits and within-branch behavior. [...] Use the p5 early-correct and finished-wrong examples as constraints on those assumptions, and construct examples with the same p5 share but opposite or zero close-only effects."

Question: is there a benchmark-free observable of a width plan (K1's balanced miss + false-stop risk, or another stopping observable you can justify) whose order between two equal-byte plans has the sign of the close-only effect on finishing correctly by the cap, under conditions that can be checked?
Settle, or show wrong:
1. The close-only contrast and its remainder (changed histories, changed tokens inside a branch), exactly, at horizon 16,384.
2. Counterexamples: same p5 share, or same K1 risk, with opposite plan orders.
3. The weakest checkable condition that removes them. Optimal stopping and sequential testing (a boundary crossed by accumulated evidence, a hazard that the quantized state lowers) are allowed sources; say whether one gives a sign result that balanced risk does not.
4. What the sampler does to small close probabilities (temperature, top-p / top-k truncation): when the observable is constant.
5. If a usable observable exists: its equation from widths, what must be measured, its order against Eq. 8 for a nameable kind of plan pair, and the cheapest deciding test (K1's eight-pair smoke is the registered candidate; change it if the result asks for it). The rival to beat is whole-trace teacher-forced NLL (E-0073: .77 / .89 / .93 on cap rates) as well as Eq. 8.
Two plausible answers and the action each warrants (neither or both may hold; say so):
(a) such an observable exists under a checkable condition -> freeze it and run the smoke.
(b) its sign needs benchmark information (which histories occur, what closing is worth) that no benchmark-free quantity supplies -> the balanced score is parked as an allocation objective, no smoke, Eq. 8 stays.
Not allowed: benchmark items or accuracy in the cost, head groups in state costs, 2-bit-base costs, stride-1 network runs, a known cost under a new name.
Framing differences: the PI adds item 3's optimal-stopping sources and item 4 (from the Codex gate's truncation remark); the decision served is unchanged.
