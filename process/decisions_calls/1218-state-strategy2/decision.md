# Strategy review: state precision cost model (G-80 / G-81 / G-90)
Goal criterion: a state cost, benchmark-free, whose plan order beats the best published state modelling (GGA Eq. 8 with the same DP, STEPQuant, PACE) at equal bytes, with accuracy only as the verdict; then new equal-byte plans that win. UNMET.
Three pursued candidates closed since the last strategy review; facts.md lists what each ruled out.
Question: change approach, continue for a named evidence-backed reason, or reframe the goal with the user? And which step runs next?

Options (outcome -> action):
A. Stop / continue detection risk (candidate_K1.md; both gates PARK with the question rated valuable; the cheap fact they asked for is in e153_p5.md). Eight-pair smoke (~0.25 GPU-h plus parity checks): reference separates finish from continue and the frozen plan pair's risk gap exceeds its projected uncertainty -> derivation of the paired risk, 32-pair scorer (<= 12 GPU-h), one scoring on the 210 locked pairs. No separation or unresolvable gap -> this generator is closed.
B. The stop question at the states where our own traces stated the answer (benchmark traces: diagnosis only, never the cost): does the full-precision state stop there when the low-bit state does not? About 1 GPU-h. Yes -> the mechanism is a lost stop decision, A gets a target; no -> the surplus is a longer check phase for another reason and A loses its basis.
C. KV cost model first test (second goal, waiting longest; DEFECT row, held-out K/V width exchange at fixed bytes), state work pauses. Win / loss against the published query-weighted cost decides whether our KV model work starts from DEFECT or from a new account. Needs a brief; about 5-10 GPU-h.
D. Route to the charter's acceptance criterion: no method test is ready: every state cost tried is at 0.64-0.68 against the 0.91 needed; the only qualified allocator is the DP over Eq. 8, whose cost is not ours.
E. Reframe with the user: the archive can only confirm a near-perfect score; build a fresh equal-byte plan set whose plans are not chosen by Eq. 8 so that moderate gains become visible.
Any combination in parallel is allowed (eight gs15 GPUs plus Slurm are idle); say the order and what cancels what.
