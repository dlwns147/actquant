# E-0171 p1 — make the dithered state codec and the packed engine faster, bit-identical outputs
Plan step: user: "디더 가 왜 느려지는 거임? 커널 패킹 엔진 최적화 해봐 gs15 gpu 1개 써서"
Method: unchanged — the E-0170 engine (rtn = DB7 codec, quad = subtractive dither, experiments/E-0170/results/probes/p1.md); the numbers decide how far it is from D-151's 6,000 tok/s bar
Basis: review experiments/E-0170/results/probes/p1.md
Analysis: E-0170 p1 item 5: quad adds about 60 32-bit integer operations per state element per token (the two-round psi hash runs twice, at decode and at encode), iid about 41; no extra memory traffic. State kernels per decode step (24 layers, 256 rows): rtn 21.0 ms, quad 29.6 ms (+41 %), iid 26.4 ms; E-0169's full decode step 43.4 ms of which the codec is 20.1 ms. Engine windows: rtn 3,648, quad 2,768 tok/s (noisy, different row mixes). D-151 asks for >= 6,000 tok/s per RTX PRO 6000. What is unknown: where the remaining 23 ms of the step go, and how much of the codec time is compute vs memory.
Contribution: none — engineering of the existing engine; measured because the user asked for the speed (G-100) and D-151 sets 6,000 tok/s
Derivation: none — engineering; correctness is bit equality with the current kernels
Contrast: current E-0170 engine (E170_DM = 0 rtn, 1 quad) vs the optimized engine; same plan DB7, same items, same seeds, same GPU type
Prediction: quad's state-kernel time within +10 % of rtn once psi is computed once per element per step and kept in registers between decode and encode; rtn engine above 4,500 tok/s after the top profile items are fixed; vs rival: the codec is memory-bound and integer work is hidden, so the +41 % comes from something else (register spills / occupancy)
Stop if: any optimized kernel's codes, scales, aux, queue arrays or output `o` differ in a single bit from the current kernel on the E-0170 check set (8 non-verdict ZebraLogic items, 256 steps, chunk path, both modes, sha256 as in E-0170 p1 item 3) -> keep the old kernel, report, change nothing else.
Preflight: first stage — the E-0170 sha256 check with the unmodified copy on gs15 GPU 0 in aqrl_main reproduces `c8bd92c0…` (DM=0) before any edit
Resources: gpus gs15:0; writes 20 GB to /SSD/actquant_rloop/E-0171, free 339 GB (df -h /SSD on gs15); gpu_h 8 of 16
Where: gs15 GPU 0 only, inside aqrl_main: `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < script`. Take GPU 0 only when it shows < 100 MiB; release it at the end (release line in experiments/E-0171/jobs.jsonl). Never other GPUs, never edit E-0163...E-0170 folders: copy the engine into /SSD/actquant_rloop/E-0171/eng.

Work:
1. Profile one decode step of the current engine (DB7, 256 rows, chunk path, graph on; rtn and quad) with torch profiler / nsys: time per kernel, achieved bandwidth vs the GPU peak, registers and occupancy of the state kernels (Triton `n_regs`, `n_spills`). Write the table first.
2. Dither: compute the psi hash once per element per step and reuse it between decode and encode in the same kernel (no formula change, so the values stay identical); check spills; any other change that keeps every bit.
3. Engine: fix the largest items of the profile that keep bit equality (fusion, launch count, graph capture of the remaining python parts, block sizes / num_warps tuning, packing layout). A change that alters any bit is reported as an option with its speed, not applied.
4. Measure on GPU 0 alone: state-kernel ms per step (kbench, median of 20, two passes) and engine tok/s in a 300 s window on the SAME fixed row mix for rtn and quad (fix the mix so the windows are comparable), before and after; peak memory.
5. results/probes/p1.md: Answer first (why quad was slower, the profile table, before/after for rtn and quad, distance to 6,000 tok/s and what would close it), then the exact commands. Run lines in jobs.jsonl, `status: done`.
