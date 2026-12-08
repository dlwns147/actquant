# E-0051 smoke (exec_3 CPU part; exec_4 GPU unit test; exec_5 production-scorer smoke, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0051), final, for the pre-launch check:
`b3d4bb7b125b34ff67855b1ebe3a932cc47bcaa66e5fbd29b9feab07e1122fe4`.
The smoke jobs E-0051-smoke3-* ran code_rev 5cc7ccc29754b56f (first 16 hex of the same hash then); the only files
added or changed after their launch are code/launch.sh, code/finalize.sh (wrappers, not run by the smoke) and
code/known_answer.py (the contrast below). run51.py, packed_ext.py, packed3.py, csrc/, finalize.py, job.sh are the
smoked versions.

## Sanity test 1: unit51.py on the GPU (E-0051-unit5-gpu, gs15 gpu0, rc 0, results/smoke/unit51_cuda.json)
Log: results/logs/E-0051-unit5-gpu.log. (E-0051-unit4-gpu: same checks all passed, then rc 1 on writing the JSON
— results/smoke/ path missing in that run; E-0051-unit3-cpu: CPU run, check C failed — superseded by the GPU run.)

| check | expected | actual | tolerance |
|---|---|---|---|
| A pack3 == HQQ BitPack.pack_3bit_32 (verbatim copy); unpack round trip; spare bits zero | equal | true / true / true / true | exact |
| A storage | 13 int32 per 128 codes | 3.25 bits / code | — |
| B codes and dequantised values == fake_quant, bits 2 / 3 / 4 x g32 / g128 x K / V (12 cases) | equal | 12 / 12 frac 1.0, max abs 0.0 | exact |
| C unrotated, 4 mixed layers (K3V3 g32 ThinK K+V; K3V2 g128; K4V4; K2V3 g32 V-prune), prefill 300 + 100 decode steps (K flush crossed): K / V read by decode vs fake cache | frac equal 1.0 | 1.0 all layers, also after decode | exact |
| C unrotated: ThinK keep masks | equal | equal where present | exact |
| C unrotated: decode output vs fp32 fake attention, max abs / max abs ref | < 0.02 | 0.0038 / 0.0034 / 0.0038 / 0.0034 | 0.02 |
| C rotated (Hadamard kv_rotation): K / V frac equal, masks | 1.0, equal | 1.0, equal | exact |
| C rotated: decode output rel | < 0.02 | 0.0085 / 0.0090 / 0.0089 / 0.0088 | 0.02 |
| D qk3 / pv3 kernels vs torch references, T 1 / 37 / 4096 / 16384, g32 / g128, bf16 / fp16 (16 cases) | rel < 1e-5, no NaN | qk max 7.1e-7, pv max 3.2e-7, no NaN | 1e-5 |

## Sanity test 2: per-configuration cache parity inside run51.py (phase `sanity`, gov window 0, prefill 7,680 tokens)
| configuration | K / V frac equal min | masks equal | prefill logit max abs | decode-1 logit max abs | decode-1 top-1 same |
|---|---|---|---|---|---|
| qwen3/s0le6 (AWQ W, KIVI 2/3/4 mixed, ThinK, sink 8, Hadamard) | 1.0 / 1.0 | yes / yes | 0.0 | 0.1875 | yes |
| llama/b3_g32_t1 (3-bit packed3 path, ThinK) | 1.0 / 1.0 | yes / yes | 0.0 | 0.125 | yes |
| llama/b2_g128_t1 | 1.0 / 1.0 | yes / yes | 0.0 | 0.125 | yes |
Expected: K / V bit-identical (frac 1.0), identical prefill logits (sdpa prefill in both modes), decode logits differ at
bf16 rounding of the attention output only (tolerance: top-1 same, max abs <= 0.25 logits). Actual: as above, pass.

## Production-scorer smoke (E-0051-smoke3-qwen3 gpu0 rc 0 129 s; E-0051-smoke3-llama gpu1 rc 0 180 s)
run51.py, 1 gov + 1 wiki window, 2 json_kv, 2 niah per configuration, both modes; finalize.py --raw results/smoke/raw
--out results/smoke -> per_unit.jsonl (36 lines, by: model / configuration / metric / context_length),
outputs.jsonl (18), metrics.json, acceptance.json, breakdown.md, finalize.done.
finalize.py's acceptance (results/smoke/finalize_out.txt): every row true for both models (c1 rank gov / wiki, c2 rel J,
c3 json / niah, c4 no error / NaN); worst |rel J| 0.89% (llama/b2_g128_t1 gov).

`python scripts/score.py experiments/E-0051 --results results/smoke` (results/smoke/score_out.txt):
verdict "none", lock_ok true, problems: ["no ```predictions block with rows in prereg.md"]. The prereg is an
engineering prereg without a predictions block, so score.py has no win / kill rows to fill; the acceptance rows are
evaluated by finalize.py (acceptance.json). Fixing this needs a prereg revision by the PI (executors may not edit it).

## Known-answer contrast (code/known_answer.py on a copy of the smoke raw outputs; results/smoke/known_answer.txt)
| case | change to the packed arm | registered difference: predicted | computed by finalize.py |
|---|---|---|---|
| K1 llama/b3_g32_t1 | packed J := fake J x 1.05 | rel_diff (J_p - J_f) / J_f = +0.0500 on gov and wiki; c2 fails, b3_g32_t1 listed | +0.0500 / +0.0500; listed |
| K2 qwen3/s0le6 | json_000 packed exact 1 -> 0 (n = 2) | diff_pp = -50.0; c3_json fails for s0le6 | -50.0; fails = [s0le6] |
| K3 llama/b2_g128_t1 | packed J := 0.5 x fake J of b3_g32_t1 | ranking flips: identical false, tau_b = -1, c1 fails | false, -1.0, fail (gov and wiki) |
KNOWN_ANSWER PASS.
