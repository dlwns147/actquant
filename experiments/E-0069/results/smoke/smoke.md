# E-0069 smoke

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0069) at the full launch:
`7af844bf8acce3f75a21ddbf1457274e7955e37a08a6b438d7dadad981e6c179` (smoke3 ran this code; launch.sh / finalize.sh /
analyze.py docstring were the only edits between smoke3's launch line code_rev and this hash; run69.py unchanged).

Runs: E-0069-smoke (rc 1: save step, grad-tracking tensor in the gate hook), E-0069-smoke2 (rc 0, before the
effective-half-life tracker was added), E-0069-smoke3 (rc 0, current code). Units: the 2 dev documents
(pg19-*, freelaw-* 33rd of each source; not among the 64 units), batch 2, all streams, no-op splices on.

## Sanity (results/smoke/sanity.json)
| check | expected | actual | tolerance |
|---|---|---|---|
| rtn(x, 4) == E-0064 arms.quant/deq | bit-identical | True | exact |
| rtn(x, 6) == E-0064 arms.quant/deq | bit-identical | True | exact |
| max abs RTN error / half step (4, 6 bit) | <= 1 | 0.9999995, 0.9999977 | <= 1 |
| attention layers in the cache | 3,7,11,15,19,23 | [3, 7, 11, 15, 19, 23] | exact |
| recurrent state dtype / shape | fp32, [B,16,128,128] | float32, [2,16,128,128] | exact |
| no-op splice, FP snapshot + its own KV rows, NLL steps 1024..2047 | identical to FP stream | identical (max abs diff 0.0) | exact |
| no-op splice, l0q4 released snapshot + its own KV rows | identical to l0q4 stream | identical (max abs diff 0.0) | exact |
| excess NLL of l0q4 at decode step 0 (reads the FP prefill state) | 0 | 0.0 | exact |
| delta-rule wrapper called (ErrTrack) | 18 GDN layers per step | 144 calls / 8 steps, 18 layers | exact |

## Known-answer contrast (results/smoke/known_answer.json; code/known_answer.py through analyze.main)
Synthetic streams, 64 docs: l0q4 = fp + 0.10 after release (+0.05 before), kvswap = fp + 0.03 after release,
recip = fp + 0.07 after release, per-doc noise demeaned over docs; layer-0 gates set to half-life 8.
Registered quantities: removed = 1 - E_kvswap/E_l0q4, carried = E_recip/E_l0q4.
| quantity | expected | actual |
|---|---|---|
| gate half-life | 8 | 8.000001 |
| excess l0q4, >= 20 half-lives | 0.100 | 0.1000 |
| excess l0q4, pre-release | 0.050 | 0.0500 |
| removed fraction | 0.70 | 0.7000 |
| carried fraction | 0.70 | 0.7000 |
| removed - carried | 0 | -3e-7 |
pass (tolerance 0.01).

## Production scorer on the smoke (results/smoke/per_unit.jsonl, metrics.json)
`python scripts/score.py experiments/E-0069 --results results/smoke` -> results/smoke/score_out.json:
verdict "none", problems ["no ```predictions block with rows in prereg.md"], lock_ok true. The prereg is a
feasibility check with no win / kill rows (by design), so there are no rows to show values; per_unit.jsonl carries
`by: {source}` on every line.

## Smoke readings (n = 2, not results)
l0q4 excess NLL pre-release 0.97 nats (argmax flips vs FP 43%); post-release [256, 1024) 0.033; kvswap 0.0085,
recip 0.021 in the same window. Cost at batch 2: 23 s per doc per 2048-step stream (11.5 s per 1024-step splice).
Layer-0 gate-only half-lives: median 648, max 5.2e6 tokens; effective (gate + delta-rule) median 170, max 1178.

## After the full run
analyze.py's loader was fixed (no-op arrays exist only in batch 0 and were dropped by the key intersection; analysis
only, run69.py unchanged) and code/summary.py, code/tail_extra.py were added. The smoke was re-analysed and re-scored
with this code (same values; score_out.json as above). Final code hash:
`79c2955820d8143a05f8e8fa48248148b59b0f09c4701afb2d808f0ee35a1c85`.
