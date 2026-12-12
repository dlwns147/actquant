# Executor: E-0105 exec_1 (mid-generation state handoff on engine98i: build, smoke, launch)
Executor: opus — new code: per-row state codec switch inside the accepted engine98i, which no existing test checks

You implement and run one preregistered experiment (experiments/E-0105/prereg.md), then stop. The PI reads only
`experiments/E-0105/report.md`. Run every command from the project root /login2-data/leesangjun/SJ/actquant/rloop.

You run as one non-interactive turn: no background waits; each foreground wait <= 10 min, ~20 min in all; longer jobs
are detached (Slurm or gs15 nohup) and handed over in report.md with run ids.

## Rules
- Copy templates/report.md to experiments/E-0105/report.md first (status: running); update it at each milestone.
- Never edit prereg.md. Write only inside experiments/E-0105/ (code/, results/, jobs.jsonl, report.md). Reuse E-0098's
  engine98i code by import (PYTHONPATH), do not edit E-0098 files; subclass / monkeypatch in E-0105/code.
- Before launching any job append its launch line to experiments/E-0105/jobs.jsonl (format: experiments/E-0100/jobs.jsonl,
  see experiments/E-0100/code/sjob.sh, copy it to E-0105/code and change X/exp), then a submitted line with job_id / pid.
- Fake quantization is forbidden for generation (D-055): packed engine only. Speed rule D-077/D-081: packed + kernels +
  max batch; small numerical differences are acceptable.
- Never run sacct, scontrol write batch_script, pkill -f / pgrep -f, find /. Never read HF_TOKEN, ~/.ssh, ~/.claude.
  Kill only exact PIDs you started; cancel only job ids you created.

## GPUs
Slurm RTXPro6000 via sjob rtx (engine98i is accepted on RTXPro6000; not H200), up to 6 jobs. gs15 (ssh -F ~/.ssh/origin.conf
gs02-gs15, container aqrl_main via `docker exec`, code at /SSD/actquant_rloop/work/..., see experiments/E-0098/code/env_x13.sh
and process/site_notes.md): only GPUs with < 1 GiB used at launch; E-0100 short200 jobs on GPUs 0,1,5,6,7 end ~22:30.

## This call
1. Eligible items: from E-0100 raw98g (R and S5 rows; locate the files the way experiments/E-0100/code/finalize100.py does;
   score with the same grader) list items with R correct and S5 capped; write results/eligible.json with fp bin and lengths.
2. Build code/run105.py on engine98i: arm H_t = S5 state codec for the first t generated tokens of each row, then the row's
   state is decoded to fp32 and the row continues without codec (switch per row when its own generated count reaches t;
   rows join at different times, so do it per row, inside the tiered / graph-captured engine — if per-row switching inside
   one slice is too hard, run phase 1 (S5, cap t) and phase 2 (fp32 state initialised from the decoded S5 state + the
   phase-1 KV rows) as two engine runs with state / KV hand-over; either is fine). Arm X_t = re-prefill of prompt + the S5
   run's first t generated tokens (from raw98g gen_ids) with R, continue. Arm C = R with seed offset +1000.
3. Unit tests: (a) H_t with t = cap equals S5 bitwise on 2 items (same seed); (b) H_t with t = 0 equals R bitwise on 2 items;
   (c) at the switch step the fp32 state equals the codec's decoded state. Record in results/smoke/smoke.md.
4. Smoke 4 items x all arms at cap 2K, then launch production: H_1024, H_4096, H_8192, X_1024, X_4096, X_8192, C on all
   eligible items, cap 32,768, max batch. Spread over Slurm rtx and free gs15 GPUs.
5. code/analyze105.py: per arm recovery (correct share), cap rate, tokens, by fp bin and t, bootstrap CI, net of C; run it
   on whatever has finished before you end and write "## exec_1" in report.md with launch ids and the projected end time.
