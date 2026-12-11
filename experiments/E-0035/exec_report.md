# E-0035 exec report (interim: status running, dense phase, resubmitted after engine restart)

E-0035 tests whether calibrating with an 8,192-position gap in the rotary position numbers picks a better
compression allocation than ordinary calibration. The calibration phase is complete and both picks are locked. The four
dense-phase jobs (128 queries from seed 12097, 8 allocations) have been submitted to A100-80GB.

- Runner: `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t19_gap.py` (new file, outside the experiment dir; reuses
  the prereg smoke's pool, prompt and forward code). Submit wrapper: `code/run_phase.sh <sanity|cal|dense> <allocs>`.
- A100 sanity: `results/raw/sanity_summary.json`, `results/raw/sanity_rows.jsonl`, frozen pool `results/raw/pool.json`
  (hashes identical to the engine smoke).
- Calibration: 4 jobs, all rc=0 (`results/jobs.jsonl`). Raw rows are in `results/raw/cal_*.jsonl` (8 allocations x 64 queries x
  2 layouts).
- Lock: `python3 code/lock.py results/raw` → `results/raw/lock.json` (lock_sha256 `fed34aa8…`, log
  `results/logs/lock.txt`). It checks that calibration is complete, that the environment and KV config are the same in every
  worker, and that prompt hashes are identical across layouts. Calibration exact-match rates (pool order, 64 queries) are
  ordinary [0.891, 0.625, 1.0, 1.0, 0.844, 1.0, 1.0, 0.0] and skipped [0.813, 0.359, 0.594, 0.953, 0.781, 0.969,
  0.938, 0.0]. Ordinary pick: `65e7c12c9bbb…` (pool index 3, earliest hash among those tied at 1.0). Skipped pick:
  `9eb24d6d3a59…` (pool index 5).
- Dense jobs: `bash code/run_phase.sh dense {0,1|2,3|4,5|6,7}`. The first submission (SLURM 1719154–1719157, 14:50)
  was still pending when the engine restarted, which killed its tracking wrappers. It never ran: no log and no
  `jobs.jsonl` row. It was resubmitted at 16:46 as SLURM 1719976–1719979 (tracked), and the four orphaned pending jobs
  were then cancelled with `scancel` so they could not duplicate the work or run untracked. `lock.json` is unchanged.

Deviation (parser): the smoke compares the whole stripped reply to the answer, so a correct reply such as
"The value for `r11897-0-0` is `9a1ab565a3167a76`." scored exact_match=false. `t19_gap.py` instead parses the first run
of six or more lowercase hex characters after deleting record keys; exact match = parsed value == answer. The smoke's
literal comparison is still stored per row as `smoke_text_match`.

The final report follows after the dense phase.
