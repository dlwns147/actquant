# Process changelog

History of changes to the process (prompts, gates, decision rules, budgets, rubrics). Also log CHARTER changes here, one line each.
Changes to gates, budgets or decision rules require human approval (`rloop/PROCESS.md` §6).

- 0.2.0 (2026-12-02): template created — state machine S0–S8, blind cross-review, alternating synthesis, rule-based
  decisions, claims ledger, prereg locks, citation verification, measured compute, format repair, budget caps,
  git automation, notifications, scheduled retros, deferred tooling in `process/ROADMAP.md`.
- 2026-12-02 (actquant adaptation by Claude, PI request "consider, verify and adapt"): jobs.py -- optional --time, in-allocation run-time measurement from __RLOOP_T0/T1 markers, sacct skipped when executor.slurm.measure != "sacct" (cluster rule: no sacct); cli.py -- `job --slurm=<sbatch option>` per-job partition / QOS. rloop.json -- Claude native binary path, Codex web search, SLURM L40S default, git off (commit only when the PI asks). CHARTER / directives / context / knowledge seeded from SJ/actquant/search/PROJECT.md and twin/codex (LEDGER -> 145 graveyard entries, 12 claims). STATE: calibration_passed = true (baselines and arms already verdict-scored, L40S re-measurement reproduced stored logits), stage S2.

## 2026-12-02 18:18 — engine 0.3.0 (upstream 97f7a38: history views)
- Merged upstream history.py, report_template.html, cli history/show/diff/report, auto HISTORY.md + process/report.html after each iteration. Local changes kept (jobs.py slurm_extra, --slurm, log-based timing). Unit tests 34/34 and smoke PASS in the template tree; installed by atomic mv (running iteration 3 keeps the old loop.py in memory, so HISTORY is regenerated manually after it).

## 2026-12-02 19:01 — engine 0.4.1 (upstream dbd8c07, 8083dda: PI briefs, RESEARCH.md, outsider-readable writing)
- Merged cleanly; tests 37/37 and smoke PASS in the template tree; installed by atomic mv. human_language = en (progress notes are English). Iteration 3 runs the old loop.py in memory but reads the new prompts from disk for its remaining calls; briefs and RESEARCH.md start fully from iteration 4.

## 2026-12-02 19:45 — engine 0.5.0 (upstream de9ea09: idea lineage, hypothesis board, change line, digests)
- Merged cleanly; tests 39/39 and smoke PASS in the template tree; installed by atomic mv. Iteration 3 keeps the old loop.py in memory; lineage/digest act from iteration 4 (digest_every 5).

## 2026-12-02 20:01 — engine 0.6.0 (upstream 2d1d0cb: one-screen HISTORY.md, chapters, per-problem idea graphs, claim titles)
- Merged cleanly; tests 40/40 and smoke PASS in the template tree; installed by atomic mv.

## 2026-12-02 21:28 — engine 0.7.0 (upstream 9a46db7, 4c8cf5b: no truncation, research threads gap->hypothesis->test->PoC->result)
- Merged cleanly; tests and smoke PASS in the template tree; installed by atomic mv.

## 2026-12-03 00:47 — engine 0.8.0 (upstream 144c496: parallel research threads, model-managed work queue)
- Merged cleanly (cli --slurm kept); tests 46/46 and smoke PASS; status/report verified on a copy of the real state before install; installed by atomic mv.
- Project override: threads.exec_slots 2 and 2 concurrent calls per CLI, so parallel threads cannot flood the shared Slurm queue or the 150 GPU-h cap; raise later if the queue allows.
- Iteration 3 still runs the old engine in memory; threads take effect from the next cycle.

## 2026-12-03 01:20 — PI: many GPUs, breadth of ideas
- CHARTER §5/§9: budget 150 -> 1500 GPU-h, per-experiment 8 -> 64 GPU-h; parallel threads expected. rloop.json threads.exec_slots 8, 4 concurrent calls per CLI. Directive added via resolve. STATE gpu_h_cap set to 1500 when iteration 3 ends (running process owns STATE now).

## 2026-12-03 03:38 — engine 0.11.0 (upstream e09176e..5855ed1: readable status, PoC one-pagers, idea/experiment FIFO queue, usage)
- Tests 52/52, smoke PASS; migration verified on a copy (S7 threads -> queue tickets). Old cycle stopped by exact PIDs; running Slurm jobs kept, pending ones cancelled. rloop.json: exec_slots 12, 6 calls per CLI, backlog_max 24. Paused-thread tickets E-0005/6/8 cancelled.

## 2026-12-03 04:26 — engine 0.12.0 (upstream 0b7b904: model + effort per job, leaner bundles)
- Tests 54/54, smoke PASS. Verified: our native claude binary accepts --model/--effort (sonnet -> claude-sonnet-5-5, haiku -> claude-haiku-5-5); codex accepts gpt-6.2-astra / gpt-6.2-sol / gpt-6-luna with model_reasoning_effort. Default route table kept (top tier for hypotheses, adversarial review, analysis, design, audits; sonnet/sol for votes/S2/S4 checks; haiku/luna for repair/digest).
- Installed by atomic mv while the 0.11 cycle runs (9 experiments in flight; the queue cannot resume a killed running ticket), so routing takes effect at the next cycle start.

## 2026-12-03 04:37 — engine 0.12.x (upstream 58d1267..590f66d: Codex follows Claude tier/effort per job)
- Clean patch; tests and smoke PASS; models.py installed by atomic mv; takes effect at next cycle start.

## 2026-12-03 05:20 — engine 0.13.0 (upstream b94fb78: fewer, lighter calls; cross review; votes in synthesis; engine pre-audit check)
- Clean patch; tests and smoke PASS. Code installed by atomic mv; the changed prompts (review, synthesize, synthesis_check) are held in scratchpad/pending_prompts and swapped in at the next cycle restart, because the running 0.11 process reads prompts from disk and its call pattern does not match them.

## 2026-12-03 06:55 — loop stopped by the PI
- Cycle stopped (TaskStop). Three CPU-only Slurm jobs (1701989 E-0013, 1703044/1703045 E-0014) were left to finish and write their results; no GPU jobs remain. Queue state is left as is; on restart, tickets still marked running must be reset to queued (no auto-resume). Pending: 0.13.0 prompts in scratchpad/pending_prompts.
- 2026-12-03: engine 0.13.0 -> 0.16.0 (template b94fb78..HEAD: solo_with_gates process, P/D gates, leases/reconcile/drain/health, ssh/pool executors, lighter model calls); local slurm_extra + log timing kept; process resumed.
- 2026-12-03: template bccc22a (engine PROMOTE/KILL/HOLD verdict.json from preregistered win/kill rows); drained + restarted engine to load it.
- 2026-12-03: local fix viz.metrics skips null metric values (E-0014 metrics.json has nulls -> TypeError interrupted the run).
- 2026-12-03: Slurm job names now aqrl_* (executor.slurm.job_prefix; CHARTER §5 for direct sbatch) to tell this project's jobs from other sessions; max_interrupts 3 so the restart does not fail E-0013.
- 2026-12-03: E-0019 raw npz (1.5 GB) moved to SSD (bundle warning 1552 MB); CHARTER §5 rule for raw files > 50 MB.
- 2026-12-03 21:43: process stopped by the PI (engine killed; 5 CPU jobs aqrl_ 1712104-1712109 left to finish).
- 2026-12-04: template bccc22a..1ebb2dc (restart adoption/resume, usage-limit stop, executor dontAsk permissions + launch probe, pre-run input checks, queue backpressure, slimmer bundles); local slurm_extra/log timing/job_prefix/viz null fix kept; exec_cmd moved to dontAsk + deny guards (also sacct, scontrol write); restarted per UPGRADING.md.
- 2026-12-04 03:2x: template 1ebb2dc..55b4c97 (readable HISTORY/thread pages, idea stage: significance before cost, gaps toward methods); upstream viz null fix replaces ours. Engine had exited at 02:05 because cycle --max-iters defaults to 1; restarted with --max-iters 100000.
- 2026-12-04 03:56: template 55b4c97..49ccf22 (admission checks, one-item pre-run, job provenance, engine-recomputed verdicts, prereg check before queueing); jobs.py rebuilt from upstream + local patches, adoption path also skips sacct; engine killed by pid (UPGRADING §6, PI asked for now) — E-0022 executor session resumed, its Slurm job 1714738 kept.
- 2026-12-04 05:06: CHARTER §5 rule: prereg One-item command must be one runnable wrapped shell line (E-0023's was prose, rc 127).
- 2026-12-04 06:06: template 49ccf22..ae37236 (component-review link fixes, model calls only where they decide, fix_resume, retro_on_signal, override report); engine killed by pid while it only waited on Slurm (no child calls), restarted; E-0022 continued, E-0023 executor resumed, jobs kept.
- 2026-12-04 09:15: engine idle since 08:05 (T13 waiting on E-0022, main@S2 not rescanning): max_interrupts 3->5 (E-0022 at 3; its live SLURM jobs make a restart non-failing), scout requested (breadth >= 4 threads), engine restarted -> process/run_cycle_12040915.log.
- 2026-12-04 11:50: T07 escalation (E-0022 0/40 draws reach knapsack) answered in directives: no pivot, charter 8 not met; E-0022 outputs are context for new threads.
- 2026-12-04 13:01: S2 split only one thread per scan despite the breadth directive; engine stopped, four PI gap threads opened (search-method efficiency, decision-level metric, pruning coupling, length transfer), engine restarted.
- 2026-12-04 13:52: E-0034 blocking escalation (pre-audit size check false positive: Size 520 = seed evals in one trajectory) answered in directives; formal resolve at next restart.
- 2026-12-04 14:56: E-0027 blocking escalation answered (accept failed; design at floor/parser), T14 low priority; formal resolve at the 16:05 restart.
- 2026-12-04 15:36: template 0f8332d..01fa79e (4 commits) adopted (stage19, 114 tests pass; local slurm/job_prefix/measure patches kept), E-0027/E-0034 escalations resolved, T14 low, engine restarted.
- 2026-12-04 16:46: PI asked: template a4267c5..f89c2fb (3 commits) adopted (stage20, 117 tests pass; local slurm/job_prefix/measure patches kept), obsolete experiments.backlog_max removed, engine restarted -> process/run_cycle_12041646.log.
- 2026-12-04 16:55: PI: stop the process for now; drain requested (start nothing new, finish running experiments/jobs, then exit).

## 2026-12-07 16:40 — moved from the rloop engine to the template kit (D-001; template 86632a8)
- UPGRADING "From the rloop engine" + all kit rows to 86632a8: PROCESS.md, prompts/, templates/, hooks/, scripts/ copied; CLAUDE.md built from templates/CLAUDE.md (Kit: 86632a8); hook in search/.claude/settings.local.json (--with-rules).
- Engine pages (ESCALATIONS, HISTORY, history/, research/, README, RESEARCH, .github, engine process files and logs) -> archive/engine/; engine code and state (rloop/, STATE.yaml*, rloop.json, tests/, examples/) -> reference/engine/ (no job runs under the engine: squeue has no aqrl_ job).
- knowledge/outcomes.jsonl written from the engine queue + verdict.json / audit.json (41 closed); E-0035 and E-0038 stay open with experiments/E/jobs.jsonl converted (all engine runs ended). map.jsonl from matrix.csv (72 rows, no dates).
- Directives rewritten as D-001..D-014 (engine-era wording as recorded; experiment-specific and breadth rules retired). New: process/site_notes.md (sbatch instead of `python -m rloop job`), theses.md (T-1..T-3, Q-001), observations.md, decisions.jsonl (Q-001..Q-003), kit.json (issues).
- CHARTER: proposal rule, Contributions, §2b (Q-002), §5 job submission; old charter in archive/engine/.

## 2026-12-07 20:30 — kit 86632a8 -> 472080f (51e4136 watch.py / kit.sh / hook state-first; 0529b4f user-level kit-hook)
- Copied PROCESS.md, prompts/, templates/, hooks/, scripts/ (watch.py, kit.sh, install_hook.py); CLAUDE.md rebuilt (Kit 472080f).
- Kept the project's own SessionStart entry in search/.claude/settings.local.json (row 0529b4f says delete it): the
  user-level kit-hook searches only the session folder and below, and the session opens at the sibling search/, so it
  would find nothing. RESEARCH.md Now gains Method in use / Just finished / Armed wait; waits use scripts/watch.py.

## 2026-12-07 21:32 — kit 472080f -> 563c2e4 (7ac5833: ex registers the claude pid via spawn)
- Copied scripts/kit.sh, hooks/kit-hook.sh; calls_running.txt was empty (no old ex lines).

## 2026-12-07 22:35 — kit 563c2e4 -> cc23c36 (9d8a7eb kit-gap rule in CLAUDE.md; 4421f33 literature.py yaml blocks; eea8af0 watch.py fixes + quota probe)
- Copied kit; CLAUDE.md rebuilt (3,552 B; binary path concrete again since kit.sh reads the field). process/site_status.sh = quota probe only (Slurm, no lanes).
- Kit gaps reported: 261207-2232-actquant-9799 (scout batch script + empty literature slice), 261207-2232-actquant-c3a0 (kit-hook and a sibling project root). Re-ran literature.py add on batch-1 claude.md: it has no searches block (nothing to file).
- Quota probe: /home1 (/dev/sdb1) at 91% of 500 GB.

## 2026-12-08 00:12 — kit cc23c36 -> d29cccb (d324f59 cleanup, fc07891 brief charter sections, d8ebfac .kit-root, 55454ba slots / bg, 45192ee ssh ControlMaster, 61832f0 watch job_id)
- Copied kit; CLAUDE.md rebuilt (3,543 B). search/.kit-root -> this root; search/.claude/settings.local.json removed (it held only the SessionStart entry); the user-level kit-hook prints the Resume there (tested). process/site_cleanup.sh written (closed-experiment results/tmp, /tmp/aqrl_*, E-0045 venvs once closed); first run removed nothing. Issue 261207-2232-actquant-c3a0 done. Model calls now go through slot (slots.py).

## 2026-12-08 02:11 — kit d29cccb -> 86f6978 (585a6b0 no Claude gate after a Codex REJECT; 18bcaa6 watch.py --reconcile; 43295c0 ssh mux not strays)
- Copied PROCESS.md, scripts/watch.py. No project reconcile script to retire.

## 2026-12-08 10:50 — kit 86f6978 -> 8e70a7a (3ae9068: cleanup only closed + finished experiments; pausing rule)
- process/site_cleanup.sh uses the example's removable block; PROCESS.md copied.

## 2026-12-08 12:41 — kit 8e70a7a -> b2dd29f (0806f61: executors refuse background waits via hooks/no-background.py; one-turn rule)
- Copied scripts/kit.sh, hooks/, prompts/executor.md, PROCESS.md.

## 2026-12-08 23:30 — kit b2dd29f -> 8805e9e (cd1eaa9 / 52553a0 / f5544a0 portable projects; fc5011e user directions -> CHARTER 2a)
- Copied PROCESS.md, prompts/, templates/, hooks/, scripts/ (sites.py). process/sites.md (block gsai-login-2), process/memory.md (moved from Claude auto-memory; auto-memory now only points here), CLAUDE.md rebuilt (Site and memory), pid@host stamps, site_cleanup live-call parsing from the example, .gitignore merged, site_notes "## gsai-login-2".
- CHARTER 2a: D-007, D-014, D-024 moved verbatim (retired in directives).
- NOT done: commit / push of the records (D-011: commits only when the user asks) -> Q-008.

## 2026-12-09 01:25 — D-035 hourly GitHub push of the records
- tools/push_records.sh: private-index commit of rloop/ to branch rloop-records (first push f348c3c, ~460 MB); .gitignore excludes packet copies, raw / panel data, npz, tf5 wheel.

## 2026-12-09 02:50 — kit 8805e9e -> f04f0d9 (c129530 project .claude/settings.json hook; ad4a8fa research quality / cost: pre-launch check, audits for feasibility with predictions, closing rules; 61b6a44 reviewer class R)
- Copied kit; .claude/settings.json added (Resume via $CLAUDE_PROJECT_DIR, checked); CLAUDE.md rebuilt.
- To do (ad4a8fa): E-0047 / E-0049 (feasibility with predictions) and E-0048 were closed without audit -> relabelled not final, Codex audits queued; open experiments not yet launched (E-0038, E-0051) follow the pre-launch check (status ready + launch_check).

## 2026-12-09 03:2x — hand-over to gs15 (D-040 / D-041): calls and helpers stopped, MOVE.md written, records and code pushed.
## 2026-12-09 04:50 — moved to site gs15-nas (D-041); kit f04f0d9 -> 325f19f
- 1914ea8: PROCESS.md, templates/sites.md copied from the clone's origin/main; Container line in the gs15-nas block (create line unknown; IS_SANDBOX=1 exported per call).
- No ssh key in the container: template fetch and records push are blocked until the user adds one.
- 2026-12-09 · kit 325f19f -> 37609d5 (site_cleanup example: ${USER:-$(id -un)}); process/site_cleanup.sh patched the same way
- 2026-12-09 · kit 37609d5 -> a8cadaa (watch.py zombie = ended, --lanes GPU checker; PROCESS idle lanes: propose many, ready buffer of preregs)
- 2026-12-09 08:45 kit a8cadaa -> 174f709: PROCESS.md, value_gate.md, templates (methods, milestones), scripts candidates.py + scout_batch.sh; CLAUDE.md rebuilt; process/methods.md backfilled (C-0073, C-0142); Q-011 parks C-0139/C-0140; no milestones.md (no deliverable agreed with the user).
- 2026-12-09 18:00 kit 174f709 -> 48b2d8a: copied PROCESS.md, prompts/, templates/, hooks/, scripts/ (kit.sh had no site lines); CLAUDE.md Kit + Goal line (Q-015 dense lane). Rows 85d6ccc..6dd884f applied.
- 2026-12-09 19:15 kit 48b2d8a -> 939f7b0: copied scripts/kit.sh, PROCESS.md (row 5052e9a); our gates since 18:00 (FHO8, dAsX, pi-gaps) have fenced gate blocks, no re-run needed.
- 2026-12-09 19:25 kit 939f7b0 -> c0bcc00: copied scripts/{kit.sh,literature.py}, PROCESS.md, prompts/ (row 6598085).
- 2026-12-09 21:50 kit c0bcc00 -> f4260b3: copied PROCESS.md, prompts/, templates/; CLAUDE.md rebuilt (language rule, --lanes every wake); scripts/ copied 21:45 after batch 5XG8; frontier reader started.
- 2026-12-10 02:55 UTC kit f4260b3 -> 462e6cb: copied PROCESS.md, prompts/, scripts/watch.py (rows 5c81611, a1e12a5).
- 2026-12-10 04:02 UTC kit 462e6cb -> 2fc00c8: copied PROCESS.md, prompts/ (row 549e052: portfolio rule, user-direction scope).
- 2026-12-10 kit 2fc00c8 -> ae7e9f4: copied PROCESS.md, prompts/ (row 0b4d0b4: decision review); process/decisions_calls/ made.
- 2026-12-10 05:27 UTC kit ae7e9f4 -> 3550548: PROCESS.md, prompts/, scripts/kit.sh (rows 1ee5ee2, 90437f6).
- 2026-12-10 09:20 UTC kit 3550548 -> d64872c: PROCESS.md, prompts/value_gate.md, templates/claude_settings.json; .claude/settings.json env CLAUDE_CODE_AUTO_COMPACT_WINDOW=400000 (rows d65078b, b5a8be8).
- 2026-12-10 10:00 cleanup: deleted /SSD/huggingface/actquant_E-0081 (w4-awqclip) and actquant_E-0086/qweights/w4-awqclipstd (~14 GB; both experiments closed, audited; no running job reads them).
- 2026-12-11: kit 78d8888 -> 4511a4d (fix_check, value_gate_revise, wake.py cron, watch.py local-run liveness, dedicated-first + shared queue filled); CLAUDE.md rebuilt; sites.md Compute dedicated/shared + Shared queue; site_status.sh shared-queue lanes.
- 2026-12-11: kit -> d92ee32 (no total budget); site_status.sh: gs15 GPU lanes (idle gs15:gpuN) + gs15 job.sh EXIT lines (logs < 2 days).
- 2026-12-12: kit -> 11ecda5 (0bacc06: gate verdicts by rule, no PI override; author-scout repair of non-adopted candidates, <= 2 rounds; PARK feasibility checks at once; user gap requests as R: Queue batches). G-29 re-run as R: batch scouts/261212-0303-R-G29-2553d1.
- 2026-12-12: kit -> 6085070 (history.py estimand fallback; slots.py call cap cores//3).
- 2026-12-12: kit -> 39a5eb1 (cost.py spend log; method-contest framing: WIN = beat the strongest eligible recipe at matched cost, cause secondary; split-PARK rule; ideas->experiments trial: areas.md carries a measured baseline record per area, both outcomes worth knowing, executor design repair on archived units, pre-gate attack for causal candidates, dry batches rotate a seat).
- 2026-12-12: kit -> 1e59dfb (Codex model split: astra only for scouts / gates / decisive audit; sol medium cxm / cxmr for reviews, other audits, repairs; sol low cxl / cxs for checks and literature readers).
- 2026-12-12: kit -> e8b9708 (Claude routing: scouts / gates Opus medium; repairs and frontier reader Sonnet; executors Sonnet by default, Sonnet-low for no-code calls, Opus only with a reason line 'Executor: opus — ...').
- 2026-12-12: kit -> fc5435a (prereg '- Runs on:' execution target; rows carry ran_on; score.py refuses others). Hybrid preregs should add '- Runs on: RTXPro6000 (sm_120)' (H200 does not reproduce).
- 2026-12-14 21:3x: kit f079e41 -> ba5a2df (df9524e idea yield: Families line before a method batch, RESEARCH <= 5 KB; e7a2e8f review process: First test route, two design-review rounds, audit once before reliance). RESEARCH.md rewritten to 3.5 KB (old page archive/RESEARCH.pre1214_2130.md).
- 2026-12-14 21:5x: kit -> f7f668f (d94e806: launch-guard heredoc fix, smoke via code/smoke.sh, score.py full Runs-on match, literature slice >= 5 papers).
- 2026-12-14 22:4x: kit -> 1967a26 (63dba7c/951d9b2 watch waits via run_in_background, <=30 min, no blanket --ok idle; 9017e8f PROCESS step-1 table). Cron prompt updated.
- 2026-12-14 23:1x: kit -> f497406 (8b59fa4: Claude gate judges every candidate in parallel with Codex).
- 2026-12-14 23:4x: kit -> f7cb27e (45e6aa4: First test <= 8 GPU-h spread over lanes within the 4 h Cycle).
- 12-15 00:3x kit f7cb27e -> 0ac245e: copied PROCESS.md, prompts/, hooks/no-background.py, docs/PROCESS_history.md; CLAUDE.md patched from templates/CLAUDE.md diff
- 12-15 01:2x kit 0ac245e -> 04fb390: packet.py, PROCESS.md, templates/prereg.md (baseline/feasibility lock without review)
- 12-15 03:4x kit 04fb390 -> 5eb2e6a: kit.sh, watch.py, directives.py, install_hook.py, launch-guard.py, tidy_directives.md, PROCESS.md, CLAUDE.md patched (cron line ends 'status summary.'), directives header; dtidy started
- 12-15 03:5x kit 5eb2e6a -> 3197d9e: kit.sh (dtidy abs path), watch.py (CHECKERS line), PROCESS.md
- 12-15 04:2x kit 3197d9e -> 9810d23: watch.py wait-end label, findings digest every 4 h (process/findings.md), scripts/hourly.py + new cron text, watch gather 120 s, CLAUDE.md rule 4
- 12-15 04:3x directives hand-merge (PI): dtidy pass-2 output + renumbered merged ids D-111..D-114 (pass 2 had reused D-109..D-112) + user D-109/D-110 folded into D-114; every entry line survives (directives.py --check), Active 24 KB -> 5.1 KB (cap 3 KB not yet met). Old file archive/directives.pre1215_0430.md.
- 12-15 05:3x kit 9810d23 -> ca72b0d: Codex never rationed (PROCESS Roles, cost.py 'information only', CLAUDE.md Models line); D-098/D-115 now kit rule 29cd03e
- 12-15 09:3x kit ca72b0d -> e3bed88: watch.py closes ssh runs via end_file (START/EXIT stamps), Ssh route line in sites.md
- 12-15 12:3x kit e3bed88 -> 1e47c3f: copied scripts/watch.py (8bc24f7 follow-up repair check).
- 12-15 14:3x kit 1e47c3f -> a0deb65: PROCESS.md, scripts/watch.py (findings digest for outside readers).
- 12-15 15:3x kit a0deb65 -> 5fc83ee: prompts/launch_check.md (baseline brief lock line).
- 12-15 16:3x kit 5fc83ee -> c056e49: scripts/watch.py (job-written end lines wake the PI).
- 2026-12-16: kit bb03733 -> b383fd3 (c05cd63 fewer PI calls per wake / probe brief lines `Already measured:` and `Plan:`; 014b692 derivation route for `deliverable: math` components). Copied PROCESS.md, watch.py, kit.sh, prompts (derivation, proof_review, scout, scout_stage2, value_gate, result_reading), templates/knowledge/SCHEMA.md, CLAUDE.md PI + Resume sections. Charter `deliverable:` fields and `Idle lanes:` unchanged pending the user's confirmation.
- 2026-12-16 11:2x kit 3f38d38 applied (family harness with arguments, small-slice screen of every arm, prepare-and-launch briefs; PROCESS.md + prompts/executor.md patched).
- 2026-12-16 11:3x kit c1fee59 applied (watch.py wake-once state, directives.py every, Contrast: line replaces Held fixed:, CHARTER Component structure pending user text).
- 2026-12-16 12:1x kit c955763 applied (wake by Monitor, wake text <= 2800 chars + process/last_wake.txt, ended calls moved to process/calls_ended.txt by watch.py; CLAUDE.md patched, hourly cron replaced, wait re-armed with Monitor).
- 2026-12-16 17:2x kit c7be23f -> daa074e: copied scripts/watch.py (server runs close only by EXIT stamp), scripts/issue.py (wait retries fetch timeouts).
- (12-17 00:0x) kit daa074e -> 959e668: copied scripts/watch.py (reconcile from probe EXIT lines).
- (12-17 02:5x) kit 959e668 -> 81ce266: copied prompts/executor.md (Throughput rule).
- (12-17 06:0x) kit 81ce266 -> 021c474: copied scripts/watch.py, prompts/executor.md (remote log stall, EXIT after last START, own log per job).
- (12-17 06:5x) kit 021c474 -> 87a0616 (progress review 12-17): copied PROCESS.md, templates, prompts (executor, prereg_author, reviewer, result_reading), hooks/session-start.sh; CLAUDE.md hunks applied (Derivation on request, stale Queue items, reply format, rejected: directives); D-127 / D-128 rejected: entries added.
- 2026-12-17 11:5x: kit 87a0616 -> 2f28db0 (watch.py --reconcile all experiments; general statements cite drv id or scope; hourly.py UNSCOPED GENERAL). CLAUDE.md hunk 2 (wording only) not applied: local lines carry site additions.
- 2026-12-17 13:5x: kit 2f28db0 -> 67d3bb6 (Resume review; Now five required lines; directives only user instructions). RESEARCH.md rewritten with the five lines; D-129 gradient clause -> DEC-1217-d.
- 2026-12-17 15:5x: kit 67d3bb6 -> b44160d (docs cleanup; PROCESS.md rewritten; prompts updated). CLAUDE.md hunk 2 applied by hand keeping site lines.
- 12-17 18:5x kit b44160d -> 2ba4f39 (8122c34: audits wait when Codex at limit): PROCESS.md copied, CLAUDE.md line patched.
- 12-17 20:4x kit 2ba4f39 -> e622f4e (5b0cbcb: Codex in the choices - readings per result with own next, Basis: line in later briefs, Codex co-proposal on user requests): PROCESS.md, prompts/{result_reading,decision_review,design_proposal}, scripts/{kit.sh,scout_batch.sh,hourly.py}, tests/test_kit.py copied, CLAUDE.md hunk patched.
- 12-17 21:4x kit e622f4e -> 0321ce9 (aece0a8: chain runs name 'after'): watch.py, prompts/executor.md, PROCESS.md copied.
- 12-18 00:0x kit 0321ce9 -> 643c0a1 (a166f2b: Stop if / Follows|Differs in briefs, one reading per brief, two variants -> cause analysis, executor setup check; 31fe29e: Analysis: + Derivation: lines in briefs, analysis_note route, derivation binds probes, idle lane no reason to measure): PROCESS.md, docs, prompts/{analysis_note,executor,proof_review,result_reading}, scripts/kit.sh copied; CLAUDE.md hunk patched; RESEARCH Now Derivations line.
- 12-18 01:2x kit 643c0a1 -> 34e6577: deferred calls (trackd), wake_log; copied PROCESS.md, scripts/kit.sh, scripts/watch.py (issue 261217-2352 fixed).
- 12-18 21:5x kit 2e688c2 -> a7c87c6 (7fb8981: no contribution, not our method; Contribution: line in contest briefs): PROCESS.md, prompts/{derivation,proof_review,decision_review}, scripts/kit.sh, templates copied, CLAUDE.md line patched.
- 12-18 22:5x kit a7c87c6 -> 122ec3c (c9bc74f dead design stays dead; 552bece committed branches get a Codex reading too; 6511042 stricter directive check): PROCESS.md, prompts/{decision_review,tidy_directives}, scripts/{kit.sh,directives.py,issue.py}, templates/CLAUDE.md copied, CLAUDE.md patched. CHARTER names no method of ours as the result.
- 2026-12-19 18:05 +0900 kit f4770b9 -> 1f9aab4 (bd147c5: idea cycle on trial; a new method only from an `idea` step): PROCESS.md, prompts, templates, hooks, scripts, docs, tests copied (session_check.py left out as before: template session only); kit.json idea_cycle set; CLAUDE.md line added.
- 2026-12-19 18:30 kit 1f9aab4 -> 71cd116 (250cb22): scripts/plan.py, prompts/result_reading.md copied.
- 2026-12-19 19:30 kit 71cd116 -> 5399cae (7275e97: slim probe briefs, executor_probe.md; Gemini slot left off): PROCESS.md, prompts, scripts copied.
- 2026-12-19 20:32 kit 5399cae -> 711ef92 (33eca18 form errors all at once, issue 5998; e05299d plan guards; agy slot left off): PROCESS.md, prompts, scripts, templates copied (template_resume.py left out: template session only); CLAUDE.md hunks applied.
- 2026-12-19 21:28 kit 711ef92 -> d4e7f63 (template-session rules and one kit test only; no file of this project changes).
- 2026-12-19 22:30 kit d4e7f63 -> 289dcb5 (c02d407 three idea angles, 'not measured' branch, Preflight line; 6ae8cc8 watch.py old failures; 2b14d1a angles rotate): PROCESS.md, prompts, scripts, templates copied; .gitignore line added. Gemini: agy is not installed on this machine, so cycles run with two authors.
