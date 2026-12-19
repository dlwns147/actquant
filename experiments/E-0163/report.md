# E-0163: packed engine against a frozen reference that keeps state and queue apart

## p1 (done; details in `results/probes/p1.md`)

- **Answer:** not all seven plans qualify, so the follow-up is the published comparison at 5.79 bits per value.
- **Stage 0:** reference frozen. `reference.md` sha256 `08f0a339…598ed1`, `ref163.py` sha256 `5accc9e8…ce785`. The Triton fit is the arithmetic taken. The RC=1 pass-2 recompute is a difference found later and is listed in p1.md.
- **Stage A:** 0 unexplained. The E-0161 failure was a wrong-reference artifact, and the E-0159 same-tile class is `fq125` MODE-0 against the packed encode.
- **Stage B1:** 0 unexplained except 1 element each in HX1017, c and d (8-bit, L1 t=3, item 3, head 14). It is caused by the RC=1 recompute and disappears with RC=0. A PI decision is needed. The 128-token chunk path (B2) was not run.
- **Serving smoke (240 generations):** at B=240 DB7 gives 4,206 and G7 4,548 tok/s after warm-up. At B=120 DB7 gives 3,168/3,178 (two repeats), G7 3,494/3,498, d 3,040. Device peak is 91,029–91,363 MiB.
- **Cost of the seven-arm contest:** 55 GPU-h at B=240 and 69 GPU-h at B=120, against a limit of 64. RULER-hard is not measured on the packed engine.
- **Disclosure:** one `pkill -n -x sleep` was run inside the container. It was not `-f`, but it did not target an exact PID I had started.
- Nothing was committed. GPU runs were on gs15; `jobs.jsonl` has the start and end lines.

## p2 (done; details in `results/probes/p2.md`)

- **Answer:** the gate is not passed (one unexplained code in the chunk-to-decode transition), so the follow-up fixed by the plan is the published comparison, not the 7 MB contest. The RC blocker of p1 is gone.
- **Step 1, RC=0, seven plans, same script, checkpoints and frozen reference (sha256 checked first):** 0 unexplained in every width of every plan (E1 and E2, queue, prompt end). The 3 RC elements of p1 (HX1017, c, d) disappear. Tables `results/tableR.md`.
- **Step 2, real 128-token chunk path (4 ZebraLogic prompts of 932 to 997 tokens, vLLM chunked prefill with pieces of 128, encode at every chunk end, 7 interior + prompt end, 24 layers):** chunk boundaries 0 unexplained in DB7, d and G7. Transition to decoding (queue fill 0 to 8, rollover, 72 steps): 1 unexplained E2 code in each plan, the same case: layer 5, t=11, item 3 (id 30945), head 19, width 2. Identical tile and factors on both sides; y = -1.999999864924371, 1.13 u below the width-2 code boundary; the packed engine's reciprocal products give -3, the reference quotient -1. The classifier's negative-y interval test misses it (code reading); not changed. Stop rule applied: no second correction.
- **Step 3, serving with RC=0 (240 generations, K3 KV, cap 16,384):** DB7 3,865 tok/s (RC=1: 3,950) and G7 4,481 (4,468) at B=240; DB7 4,562 (4,662) at B=512 and G7 5,238 at B=512. RC=0 costs 2 to 3 % on DB7, nothing measurable on G7; device peak is identical at one batch (91,279 / 91,293 MiB at B=240, 91,641 / 91,615 at B=512). d serving, G7 RC=1 at B=512, separate MATH and Zebra timing and RULER-hard on the packed engine were not run (stop rule).
- **Step 4, cost, each design on its own line (GPU-h, seven plans, B=240 / B=512):** MATH 1,020 x 5 27.4 / 22.9; MATH 960 x 3 15.5 / 12.9; ZebraLogic 120 x 8 7.6 / 6.4; RULER-hard 0.96 (not measured). Totals 36.0 / 30.3 with 1,020 x 5 and 24.0 / 20.3 with 960 x 3, all inside 64.
- 34 jobs, 2.85 GPU-h of 8. Nothing committed. Triton cache folders removed.
