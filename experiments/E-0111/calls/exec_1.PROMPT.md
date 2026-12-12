# Executor: E-0111 exec_1 (build + smoke; launch at smoke per D-074 while review_1 runs)
Executor: opus — new code (packed reservation measurement + late-switch arm in the contest harness) whose correctness a codec-oracle test must certify
Implement experiments/E-0111/prereg.md (read it whole: its accept_if section is binding and overrides the candidate text), then stop.
Fill experiments/E-0111/report.md ("## exec_1"). Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn:
foreground waits <= 10 min each, ~45 min in all; detach production and hand over.
- Accuracy arms on the vLLM fake-quant runner: reuse E-0110's vllm110.py LS arm (fp32 -> GGA+PW at t*), E-0098 run98v arms for the static
  recipes, a PM-KVQ-style progressive KV arm with fp32 state if the prereg names it (implement as a fake-quant KV precision schedule; say how).
- Reservation and charged bytes from PACKED measurements on engine98x (E-0098 "## exec_22"): measure, per arm, the per-sequence peak incl.
  prompt KV, codec buffers, PW queue and the fp32->codes conversion workspace at the switch; fix ONE reservation for the MATH contest and one
  per RULER length as the accept_if says, then derive each schedule's t* from it. Write results/reservation.json first.
- Smoke: 2 items per arm through the production path and scorer; unit: t* = 0 / t* = cap reproduce the static arms.
- Then launch production (D-074: launch at smoke; review_1 runs in parallel) on free gs15 GPUs (< 1 GiB used; GPU 3 another user's), one arm
  per GPU; E-0110 exec_2 also uses gs15 now. Respect the prereg's GPU-h cap.
Rules: write only in experiments/E-0111 and /SSD/actquant_rloop/E-0111; jobs lines to experiments/E-0111/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
