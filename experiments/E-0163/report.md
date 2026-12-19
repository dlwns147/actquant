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
