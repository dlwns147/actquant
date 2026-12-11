# E-0025 — Do task-specific allocation gains transfer? (exec report)

E-0025 is a CPU-only re-analysis of outputs E-0022 had already stored. E-0022 was the band-uniform allocation trial: Qwen3-8B, 16,384-token context, 20 random allocations drawn under each memory cap, scored on 100 question clusters per task. Each task's clusters were split 50/50 by a fixed salted hash. On the first half I picked one "common" allocation (best six-task mean) and one "task-specific" allocation per task. I then compared the two locked choices on the other half. At the primary cap of 5.762 GiB, the task-specific choices scored **−3.0 percentage points (pp)** below the common choice on the held-out half, 95% interval [−6.26, +0.26]. The upper bound is below the +2 pp threshold, so the preregistered rule gives **KILL** (kill_flag = 1, win_flag = 0). All synthetic known-answer, rejection and decision fixtures passed, and the one-item alignment check passed.

**Question.** At 5.762 GiB, does picking a separate allocation per task give a held-out six-task advantage of at least 2 pp over picking one common allocation from the same pool?

## What was run
- Code (new, outside the experiment dir per the directives): `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/task_tradeoff_split.py`. Figures: `experiments/E-0025/code/make_figures.py`.
- Inputs (read only): `E-0022/audit.json` (pass: true), `E-0022/results/panel/{panel_items.jsonl,prompt_sha256.json}` (600 rows: 6 tasks × 100 clusters), `E-0022/results/draws/draws_band_{5.155,5.762}.json` (20 draws each), and `E-0022/results/p1/{band_*_NN,knap7,knap13}.jsonl` (42 arms × 600 rows, all complete).
- Checks applied to every arm before any score was read: no missing, duplicate or unexpected rows; arm identity (`cfg`) matches the manifest name; prompt hash matches the panel; the gold-answer hash matches the panel; the same scoring metric per task as knap13; scores lie in [0, 1]; a single `memory_bytes` per arm that equals the manifest and is ≤ the cap (5,535,139,102 B and 6,186,900,389 B); clusters are disjoint across tasks. All passed.
- Split: key `task|cluster`, sorted by sha256(`T13-73|task|cluster`). The first 50 per task are selection and the remaining 50 are held-out. The same split is used for all arms and both caps.
- Selection uses only the selection half. Ties go to the earliest draw in manifest order.
- Interval: var = Σ_t s_t²/(36·50), where s_t² is the paired per-cluster variance. Welch–Satterthwaite df, two-sided 95% t interval. WIN if lower ≥ +2 pp, KILL if upper < +2 pp, otherwise HOLD.
- Baselines: the common allocation is the rival. Intact knapsack (knap7 at 5.155 GiB, knap13 at 5.762 GiB) is a measured comparator only.

Commands (run from the repository root; each wrapped as `python -m rloop job --exp E-0025 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "<cmd>"`):
1. One-item check and self-test: `python3 -u tests/rloop/task_tradeoff_split.py --selftest --out <E-0025>/results --smoke-pair <E-0023>/results/runs/grid344/grid344.jsonl <E-0023>/results/runs/knap7/knap7.jsonl --task json_kv --limit 1`
2. Full run: `python3 -u tests/rloop/task_tradeoff_split.py --selftest --run --e22 <E-0022> --out <E-0025>/results`
3. Figures: `python3 -u /NAS/SJ/actquant/rloop/experiments/E-0025/code/make_figures.py /NAS/SJ/actquant/rloop/experiments/E-0025/results`

Environment: the cluster CPU partition (cpu-max10) inside the project docker image, numpy, with scipy used only to cross-check the t quantile. No GPU was used. Each job took about 60 s (`results/jobs.jsonl`).

## Checks
- One-item check (`results/jobs/20261204-115130_*`): `fixture_pass: true`. Cluster `jsonkv|4f80e0ee…`: grid344 and knap7 have equal input_sha256 (`0caea68d…`); scores 1.0 / 1.0; diff 0 pp; 100 / 100 generated tokens; first-step top IDs [220, 23, 272, 294, 264] vs [220, 23, 272, 294, 293].
- Self-test (`results/analysis/selftest.json`): all fixtures passed. They cover F=2, T=6, G=4; identical draws → gap 0 and HOLD; a reversal confined to the held-out half → −4 pp held-out and +4 pp on selection; independent win, kill and hold fixtures; t quantile vs scipy; and rejection of missing rows, duplicate keys, prompt hash, gold hash, arm identity, scoring mismatch, over-cap and manifest memory mismatch. It also checks that bf16 ties are not flagged and that a non-argmax first token is flagged.
- Decoding check: no row in any of the 42 arms failed (non-finite or placeholder logits, empty generation, or a first token that is not an argmax). 132 rows have a first generated token that differs from `top20_ids[0]`, but every one is an exact bf16 logit tie with the listed top token (`info.first_token_bf16_tie_rows` in `results/analysis/summary.json`).

## Results (all from `results/analysis/summary.json`; one frozen pool, one greedy run per allocation, n = 50 held-out clusters per task)

| Contrast (held-out half unless noted) | Cap | Predicted | Observed est (pp) | 95% interval (pp) | SE (pp) | df |
|---|---|---|---|---|---|---|
| **task-specific − common (primary)** | 5.762 | lower bound ≥ +2 (win) / upper < +2 (kill) | **−3.00** | [−6.26, +0.26] | 1.65 | 190.7 |
| task-specific − common, selection half | 5.762 | — | +4.00 | [+0.67, +7.33] | 1.69 | 223.1 |
| task-specific − common | 5.155 | secondary | +0.33 | [−3.44, +4.11] | 1.91 | 175.2 |
| task-specific − common, selection half | 5.155 | — | +8.00 | [+3.36, +12.64] | 2.35 | 189.9 |
| task-specific − knap13 | 5.762 | secondary | −6.00 | [−9.53, −2.47] | 1.79 | 249.5 |
| common − knap13 | 5.762 | secondary | −3.00 | [−6.59, +0.59] | 1.82 | 205.6 |
| task-specific − knap7 | 5.155 | secondary | −14.00 | [−18.75, −9.25] | 2.41 | 271.3 |
| common − knap7 | 5.155 | secondary | −14.33 | [−19.09, −9.58] | 2.42 | 277.1 |

Decision flags (`results/metrics.json`): win_flag(heldout_5.762) = 0, kill_flag(heldout_5.762) = 1. At 5.155 GiB the outcome is HOLD (secondary, not a decision row).

Selected allocations:
- 5.762 GiB: common = band_5.762_13. Task-specific choices: json_kv band_5.762_13 (tied with _15), kilt_nq _09, kilt_triviaqa _02, kilt_hotpotqa _08, icl_banking77 _10, icl_clinic150 _09.
- 5.155 GiB: common = band_5.155_05. Task-specific choices: json_kv _05, kilt_nq _05 (5-way tie), kilt_triviaqa _01, kilt_hotpotqa _08, icl_banking77 _04, icl_clinic150 _04 (3-way tie).

Per-task held-out gaps, task-specific − common (pp):
- 5.762 GiB: json_kv 0 (same draw), kilt_nq −12, kilt_triviaqa −6, kilt_hotpotqa +2, icl_banking77 −2, icl_clinic150 0.
- 5.155 GiB: json_kv 0, kilt_nq 0 (same draw for both), kilt_triviaqa −10, kilt_hotpotqa +4, icl_banking77 +2, icl_clinic150 +6.

Held-out native scores per arm and task, with hit-max counts, mean generated tokens and failure kinds (empty, unparsed, partial copy, wrong valid label, invalid label, no or partial overlap), are under `heldout_arm_stats` in the summary. json_kv hits the 100-token cap on all 50 rows in every arm, as in E-0023. Every draw's per-task scores on the selection, held-out and full sets are in `results/analysis/all_draws_task_scores.csv`. The 58 held-out clusters where the task-specific and common draws disagree are in `results/analysis/discordant_heldout.jsonl`, with gen_ids, parsed output, top-20 first-step IDs and logits, and first-step margin. The other eight caps were not measured.

Figures: `results/figures/gap_selection_vs_heldout.png`, `results/figures/heldout_contrasts.png` (listed in `results/figures.yaml`).

## Deviations from the prereg
1. **Decoding-check definition was corrected after a first full run.** The first version flagged any row whose first generated token ≠ `top20_ids[0]`. That invalidated every comparison and gave HOLD. All 132 such rows turned out to be exact bf16 logit ties, where the generated token has the maximum logit. The check was changed to "first token has the maximum logit" (greedy-valid), and a fixture was added for it. The prereg decision rule was not changed. The first-run summary is kept at `results/strict_check_v1/summary_strict_first_token.json`: same point estimates and intervals, all marked invalid on 2–4 tied rows. Under the strict check the primary would be HOLD instead of KILL. The reviewer should know this correction came after seeing the outputs.
2. Gold hash = sha256 of the JSON-serialised panel `answer`, compared with each row's `answer`. The prereg does not define it.
3. Salted-hash input string = `T13-73|<task>|<cluster>`. The prereg gives the salt but not the exact concatenation.
4. Failure taxonomy (score-0 rows): ICL "wrong valid label" means the parsed output is one of the gold labels in this panel's task. This is an approximation of the label set. json_kv "partial copy" means rougeL_recall > 0. KILT "partial overlap" means f1 > 0.
5. The one-item command the engine ran first failed (rc 2) because the script did not exist yet. It was rerun after the script was written.

## Fix round 1 (audit round 0) — figures only
I changed only `code/make_figures.py` and reran it. The figures and `results/figures.yaml` were regenerated. No estimate, interval, flag, `metrics.json` or `per_unit.jsonl` changed.
- `gap_selection_vs_heldout.png`:
  - Selection-half values are now plain points with no interval bars. They are labelled as descriptive, because those scores chose the allocations, and the caption says they carry no post-selection coverage claim.
  - Only the held-out half has 95% intervals.
  - The +2 pp criterion line appears only on the 5.762 GiB (primary) panel, with the annotation "upper +0.26 < +2 -> KILL". The 5.155 GiB panel is marked as secondary with no decision threshold.
- `heldout_contrasts.png`:
  - The zero line is labelled as a sign reference only.
  - The +2 pp primary criterion is drawn separately at 5.762 GiB and annotated.
  - The caption and how-to-read text now say that the primary interval (−6.26 to +0.26 pp) crosses zero but meets the KILL criterion because its upper bound is below +2 pp. The knapsack contrasts are described as pointwise secondary comparisons.

In the results table above, the selection-half intervals are likewise descriptive only. The fixed-choice calculation does not give post-selection coverage for them.

## Changed files outside the experiment
- `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/task_tradeoff_split.py` (new)
- `/login2-data/leesangjun/SJ/actquant/search/PROJECT.md` (one dated pointer line, as the directives require)
