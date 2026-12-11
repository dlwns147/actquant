# E-0039 — exec report (compound byte-balanced exchanges vs ordinary proposals + greedy cap-fill)

E-0039 tested whether a "compound exchange" operator can produce any candidate configurations from the archived 5.762 GiB s0le pick. The operator funds a one-bit weight upgrade with up to four cache changes that together cost exactly the same bytes. The CPU certificate shows that no such exchange exists: across all 76 legal weight upgrades and 1,380 byte-decreasing cache changes, the exact join found 0 compensations. This is the prereg's empty-support path. Both arms keep the common incumbent, both bounds are exactly 0 pp, and no GPU scoring was needed. The known-answer fixture and all byte recounts passed.

## Question
Do bounded exact compound moves (one-bit weight upgrade + ≤4 byte-decreasing K/V cache option changes, net bytes exactly 0) improve a locked pick over ordinary proposals plus greedy cap-fill at the same deployed bytes (Qwen3-8B, 16,384 tokens, 5.762 GiB cap)?

## What was run
- New script `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_exchange_poc.py`. It uses `e0013_frame.py` for legal choices and byte counts (`memory` = `utils/func.compute_memory`).
  1. **Known-answer fixture.** Weight +5 bytes; cache changes −1, −1, −3 on separate slots. The meet-in-the-middle join must match exhaustive search and find exactly the 3-change set with no 1- or 2-change set. The join was also cross-checked against exhaustive search on 200 random small menus with repeated slots (seed 119).
  2. **Incumbent.** The single archived s0le row at budget 5.762 (`archs.csv` idx 6), with bytes recounted.
  3. **Compound support.** For each legal one-bit weight upgrade (2→3 or 3→4 bits), the script enumerated every set of 1–4 byte-decreasing cache option changes on distinct K/V role-layer slots whose deltas sum exactly to −(upgrade bytes). The join is singles plus disjoint pairs indexed by byte sum. An independent check ignores slot distinctness and allows repeated values; because this allows more combinations, an empty result there also implies empty support.
  4. **Rival arm.** Seeded (119) ordinary proposals: one weight upgrade plus 1–4 random cache option changes, kept only if bytes ≤ target (= incumbent bytes). Each was then greedy-repaired: the largest positive single-slot change that fits is applied repeatedly, keeping the upgraded slot fixed, with ≤5 edited slots in total and ties broken by canonical slot then option order. The schedule has 8 proposals and is hash-sorted. Each repaired endpoint was matched against compound endpoints on upgraded slot, K and V edit counts, and bytes.
  5. **Decision path.** Empty support means both locked picks are the common incumbent, and both bounds are recorded as exactly 0 (the prereg's pre-specified path).
- Post-processing: `experiments/E-0039/code/post.py` writes `metrics.json`, `per_unit.jsonl`, the closest-gap check and the figure.

## Commands (from the repo root, through the job command)
```
python -m rloop job --exp E-0039 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/t13_exchange_poc.py --smoke --cap 5.762 --seed 119"   # job 20261204-164739_5f7ab9 -> results/smoke/
python -m rloop job --exp E-0039 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/t13_exchange_poc.py --cap 5.762 --seed 119"           # job 20261204-165109_36da53 -> results/cert/
python3 experiments/E-0039/code/post.py
```
Environment: the actquant image via `cpu_job.sh`, CPU partition with no GPU. Measured compute was 0.0 GPU-h for both jobs. The engine's first pre-run of the one-item command (job 20261204-155731_1c069e, 0.054 GPU-h on an L40S) failed with rc 2 because the script did not exist yet.

## Results (all from `results/cert/result.json` and `results/cert/closest_gap.json`; one search seed, 119)
| Quantity | Predicted / registered | Observed |
|---|---|---|
| Fixture: 3-change compensation found, none with 1–2 changes, join = exhaustive | must pass | pass (join `[(0,1,2)]` = exhaustive; 200/200 random cross-checks equal) |
| Incumbent bytes (recount) | archived 5.7579 GiB | 6,182,513,760 B = 5.757915 GiB; slack to the 6,186,900,389 B cap = 4,386,629 B; hash fb9909fe…, matches archive idx 6 |
| Legal one-bit weight upgrades / byte-decreasing cache changes | – | 76 / 1,380 |
| Exact compound compensations (≤4 changes) for upgrade deltas +524,288 / +2,097,152 / +6,291,456 B | – | 0 / 0 / 0 (join time 0.96 s) |
| Independent check ignoring slot distinctness | – | unreachable for all three deltas. Closest sums miss by 2,720 / 64 / 1,440 B. All cache deltas are multiples of 96 B; the first two upgrade deltas are not (remainder 32 B) |
| Repaired ordinary schedule (8 proposals) | – | final slack to target 20,224 / 63,552 / 11,488 / 46,080 / 4,384 / 47,584 / 7,168 / 23,008 B; repair steps 1–2; 3–5 edited slots; 0 archive matches; 0 matched to compound endpoints |
| Effective matched pairs | ≥1, else the certificate path | 0 → `empty_support_certificate` |
| macro_delta_lower_pp (compound_vs_repaired), win if > 2 | > 2 | 0.0 (exact, certificate) |
| macro_delta_upper_pp (compound_vs_repaired), kill if < 2 | < 2 | 0.0 (exact, certificate) |

Calibration score, elapsed time and peak device memory for a scored endpoint: not produced. No matched pair exists, and the prereg scores only when one does. Peak host RSS and elapsed CPU seconds are in `result.json`.

Figure: `results/figures/balance_gap.png`, listed in `results/figures.yaml`.

## Deviations
- The one-item command was run through the job command on the CPU partition (`--gpus 0`), following the PI directive for CPU-only work, instead of the engine's default 1-GPU allocation. The script and arguments are unchanged.
- No GPU calibration or verdict scoring, no fresh-panel preparation, and no use of the E-0022 eligibility files. This is the prereg's pre-specified empty-support path, not a change to the design.
- Greedy repair may revisit a cache slot already edited by the proposal; in 1 of 8 proposals this restored the slot to the incumbent option. The prereg does not forbid it, and it does not affect the certificate.

## Changed files outside the experiment
- `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_exchange_poc.py` (new; required by the prereg)
- `/login2-data/leesangjun/SJ/actquant/search/PROJECT.md` (one dated pointer line, per the directives)

## Fix round 1 (crash)
The "crash" in `audit_feedback.md` is the engine's first pre-run of the one-item command (job 20261204-155731_1c069e, rc 2): `t13_exchange_poc.py` did not exist yet, so Python could not open it. The script was created afterwards. No code change was needed in this round. I reran the one-item command exactly as registered, including the `pip install` of the two wheels (job `ls -t results/jobs`, latest `*_cpu_job`, rc 0, 0.0 GPU-h). The fixture passed and the path was `empty_support_certificate`. The full run in `results/cert/` was not rerun, because the script is unchanged since then. The precheck passes.
