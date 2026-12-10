# E-0086 smoke

code hash (find code -type f | sort | xargs sha256sum | sha256sum, in experiments/E-0086, at launch; launch.sh / finalize.sh / the smoke-tested python files unchanged since the smoke): 3047f3107dc9d928d8d8361ec555e00f2dc6ad338089bcd3c5723bf0150fe1df

## Switch check
--clip all, layers 0-3 vs E-0081 w4-awqclip: 25 linears, bit-identical 25, max abs diff 0
Expected: bit-identical (tolerance 0). Actual: see line above. --clip std clips 0 / 24 in_proj_qkv, 0 / 8 q_proj, 0 / 8 k_proj and every other linear (results/qweights/w4-awqclipstd.json "clipped"); --clip none clips nothing.

## Sanity test (results/sanity.json, sanity76.py; as E-0081)
- expected: finite NLL; W4 sets within +0.10 of BF16 (2.1028); 200 linears, 10 types; <= 16 distinct values per group
- actual: w4-awqonly NLL 2.1529 (+0.050), w4-awqclipstd 2.1614 (+0.059), E-0068 W4 2.1073, E-0081 clip (all) 2.1518; max distinct 16 both; tolerance 0.10 -> PASS

## Production runner, 2 train items per arm (thinking cap 2048), finalize86.py --smoke_cap 2048 -> per_unit.jsonl (50 lines)
score.py experiments/E-0086 --results results/smoke: lock_ok true, verdict none, one problem 'no predictions block' (measurement prereg: no win / kill rows).

## Known-answer contrast (finalize68.paired, the pairing used for every difference)
arm {1,1,1,0} vs ref {1,0,1,0}: expected diff +0.25, arm-only 1, ref-only 0; actual +0.25, 1, 0
arm all 0 vs same ref: expected -0.50, arm-only 0, ref-only 2; actual -0.50, 0, 2
