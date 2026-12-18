# Follow-up (2026-12-18, verbatim)
"그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아" (So using accuracy itself makes it too dependent on the benchmark.)
Decision it serves: what benchmark-independent quantity the state precision cost should predict and be built from. Benchmark accuracy on several held-out tasks stays the final verdict only; standing rule: no benchmark data in calibration.
# Facts new since your last answer
- new_3/E-0153-p1.md: on stored MATH development runs (one benchmark, 120 items), GGA Eq. 8, which uses generic text and no answers, has the accuracy sign right in 107/119 decisive equal-byte pairs without plans built from it (plan bootstrap 0.73-1.00); a rule giving more bits to long-memory heads 100/119. 11 of its 12 errors are 7 MB plans whose sums are close (5.1-6.4) while accuracy runs 28-56 %. Lower cap-hit rate goes with higher accuracy in 319/319.
- new_3/E-0148-p1.md: one layer-22 head's state error grew about exponentially over 4K tokens, 8,831 times at 2 bits and 33 times at 3 bits; growth could not be predicted from its early part.
- new_3/vsp1_review_1.md: pricing heads from graded rollouts is out of reach at 64 GPU-h.
- Changing anything early redraws the downstream rounding errors, so sequences from two plans diverge after about 100 tokens whatever the change (E-0128 p39, E-0152 p5).
Please say which benchmark-free targets can work over a 16K generation, which are vacuous there (for example a total-variation or KL bound over whole sequences), and what one check would separate the best one from Eq. 8.
