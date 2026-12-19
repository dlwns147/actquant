# E-0169: do a conditional reasoning-exit selector or a rank-1 lost-update carry beat the 7 MB Eq. 8 DP and its scored challengers?

status: running
Trial text: process/ideas/1219-1822-G_80-S1-2/trial.md. Calls: p1 carry codec and the chunked scoring path; p2 exit-survival selectors; p3 fresh manifests and analysis code; a later call locks and scores.

## p1
status: prepared (blocked on GPUs). Carry codec written in the reference (`code/p1/carry169.py`), non-verdict gate frozen (`results/probes/p1_gate_frozen.md`), but no free GPU on p1's lanes 0-2 (p3 held them), so the gate, the chunked path (`results/probes/path.md`: not built) and the engine kernel are not done. One 7 s smoke ran co-resident on GPU 0 (code check only, disclosed in p1.md). Details and commands: `results/probes/p1.md`.

## p2
Exit-survival selectors: 512 bf16-teacher traces built (311 capped), manifest and rule frozen (see results/probes/p2.md); control selector running for the 436 prompts of at most 128 tokens (GPUs 3, 4, 6); `sel_a1` and the 76 longer prompts wait for the 128-token chunk path (p1 path.md not built). No plan selected yet. status: launched
