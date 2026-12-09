# E-0075 smoke (exec_1, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0075): 
bbcd573ece8ad6d38f9effcfcec36cb8674a48c118d1c83ff828f4065bb6f5e5 (= the launched code; launch.sh records its first 16 hex).
The smoke ran on the same .py files (launch.sh / pipeline.sh / finalize.sh were written after it, no .py changed since).

## Sanity tests (code/test75.py, GPU 2) — ALL_PASS
| test | expected | actual | tolerance |
|---|---|---|---|
| fit_multi (per-row width / rounding) vs E-0067 fit_codes, 16 options | identical | max abs diff 0.0 for all 16 | 0 (bit for bit) |
| Weyl phase weyl_u_t vs E-0067 statecodecs.weyl_u, t = 0, 7, 1000 | identical | 0.0 | 0 |
| PW with exact queue: O = Q(S_new - R) + R vs Alg. 1 (re-round old state, merge oldest), 40 steps | identical | rel err 0.0 | 1e-5 |

## Scorer (score_sim.py) on 2 split-A items, W = 64 (results/smoke/score, score_w64.log)
| check | expected | actual (item 51 / 206) | tolerance |
|---|---|---|---|
| first-order loss change forward (sum_p g.(o~ - o)) vs adjoint (sum_n <G^wb_n, e_n>) | equal | max rel diff 1.0e-6 / 8.9e-7 | 1e-4 |
| exact fp32 recurrence readout vs the model op's output (generated positions) | equal up to bf16 | rel err 1.7e-3 / 1.8e-3 | 1e-2 |
Wall 5.7 s per item at W = 64 (about 3.2 ms per layer-step for 17 options x 32 heads), peak 10 GiB.

## Allocator (alloc.py) on the 2 smoke items: runs; every allocation has nominal 4.333 b (= GGA@44 locked: (2816 + 16 x 32) / 768).

## Replay (replay.py) on 2 split-B items (156, 750), W = 64, 9 configs incl. fp and two known-answer configs
Known-answer contrast (results/smoke/table.md):
| case | expected dL (whole) | actual | 
|---|---|---|
| L0H0 set to its own locked option (rtn6) as a separate config vs base | exactly 0 (identical arithmetic) | 0.0000 (SE 0.0000) |
| L0H1 locked rtn2 -> fp16 pivot | < 0 (less error), size unknown | -0.0258 (SE 0.1147, 2 items) |
The registered difference (sign accuracy of a score = share of exchanges where sign(pred) = sign(measured mean)) on the
known-answer zero case gives no sign (measured 0 is excluded from the accuracy denominator, as coded in analyze.acc).

## score.py on results/smoke
verdict "none", problems: ["no ```predictions block with rows in prereg.md"] (expected: feasibility prereg without
predictions, as E-0067), lock_ok true, prereg sha256 26833efd...

## Throughput (results/smoke/tput_bs250.log): replay 250 rows, W 128: 0.815 s/step, peak 29.3 GiB
(transformers falls back to the torch reference GDN recurrence and causal conv: no fla / causal_conv1d kernels here).
A first attempt of this throughput test started on GPU 1, which another user's process (pid 379954) had taken
between my GPU check and the launch; I killed my own pids 381841 / 381842 within about a minute and reran it on GPU 2.
