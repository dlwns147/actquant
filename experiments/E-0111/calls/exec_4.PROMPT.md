# Executor: E-0111 exec_4 (Revision 4: third seed, external adjustment, selection-aware bound)
Read experiments/E-0111/prereg.md whole (accept_if binding; Revisions 2-4) and report.md exec_1..exec_3; append "## exec_4".
Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~40 min in all; detach.
1. Queue seed k = 2 for every arm on the 556 eligible MATH 8-16K items (and the secondary units as registered), one arm per free gs15 GPU
   (< 1 GiB used; GPU 3 another user's), after or beside the running k = 0 / 1 chains; keep the GPU-h cap.
2. analysis111: adjustment coefficient fit on the A0 screening run (external), all items evaluated; whole-item bootstrap with the
   incumbent re-selected per draw; adjusted and unadjusted; the measured within-item seed correlation and the recomputed projected
   half-width written to the report as soon as seeds 0 and 1 finish (before seed 2 is scored).
Rules: write only in experiments/E-0111 and /SSD/actquant_rloop/E-0111; jobs lines to experiments/E-0111/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
