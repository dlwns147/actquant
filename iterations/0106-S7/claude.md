E-0035 (skipped-position calibration test) is partway through: the sanity checks passed and the four calibration jobs are queued on A100-80GB GPUs, but there are no results yet.

- **Smoke test:** I didn't rerun the engine's one-item smoke test; I read its log instead. It passed every position, cache and parity check. The prereg asked for the same test to be repeated on an A100-80GB with extra timings, and that also passed. With no position gap, the repeated run gave identical generated tokens and an identical first gold-token logit (difference 0.0). Its output is in `results/raw/sanity_summary.json`.
- **Allocation pool:** 118 allocations fit within 16 MiB below the 5.762 GiB cap. The eight largest are frozen in `results/raw/pool.json`, with the same hashes as the engine smoke test.
- **Cost:** about 11.4 GPU-hours and 2.9 wall-clock hours for the full run in the worst case. The caps are 24 GPU-hours and 6 hours. Measured use so far is about 0.08 GPU-hours.
- **Parser change (deviation):** the smoke test compared the whole reply to the answer, so a correct reply like "The value for `r11897-0-0` is `9a1ab565a3167a76`." was scored wrong. The new runner takes the first run of six or more lowercase hex characters, ignoring record keys, and scores exact match on that. The old whole-reply comparison is still stored for every row.
- **New file outside the experiment folder:** the runner, `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t19_gap.py`.
- **Next:** when the calibration jobs finish, `code/lock.py` records both rankings and picks in `lock.json`. Only then do the dense-phase jobs start; they refuse to run without a lock file whose hash checks out.

```exec-report
status: running
gpu_h_used: 0.08
results_dir: experiments/E-0035/results
sanity_test_passed: true
infeasible: false
deviations: ["Exact match uses a value parser (first run of >=6 lowercase hex chars after deleting record keys) instead of the smoke's whole-reply string equality, which scored a correct sentence-form reply as wrong; the literal comparison is still stored as smoke_text_match.", "Answer-boundary gold logit is read at the decode step that emits the parsed value's first character (step 0 when nothing parses); teacher-forced gold log-probability is computed after the model's own generated prefix up to that step.", "Two-phase execution: calibration jobs, then a CPU lock step, then dense jobs, so picks are locked before dense items are generated."]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t19_gap.py (new)"]
summary: "A100 sanity passed (zero-gap parity exact, rotary/cache checks true, projection 11.4 GPU-h / 2.9 h wall); 4 calibration jobs (8 allocations x 64 queries x 2 layouts) queued on A100-80GB; dense phase waits for lock.json."
```

~~~brief
**What changed.** E-0035 (testing whether calibrating with a gap in the position numbers picks a better compression setting) has started. The checks passed, the four calibration jobs are queued, and there are no results yet.
**What was run.** The single-example test was repeated on an A100-80GB graphics card. It compared ordinary positions, a zero-size gap, an 8,192-position gap and a real 24,512-token prompt, on two allocations: the first in the pool and the one that prunes the cache the most. Next, 64 short calibration questions will be scored on all eight frozen allocations with and without the gap. Both rankings will then be locked before 128 independent long-prompt questions are created and scored.
**Result.** No experimental numbers yet. The full run is projected at about 11.4 GPU-hours and 2.9 wall-clock hours (caps: 24 GPU-hours and 6 hours).
**Checks.** All position and cache checks passed. With no gap, the run reproduced the ordinary run exactly: same generated tokens and a first gold-token logit difference of 0.0. One deviation: answers are now scored by pulling the value out of the model's sentence, because comparing the whole sentence marked correct answers as wrong.
**Caveats.** On the single test example, the allocation that prunes the cache most produced no valid value with ordinary positions or with the long prompt, but answered correctly with the gap. That is one example, not a result.
~~~