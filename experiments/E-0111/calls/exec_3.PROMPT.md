# Executor: E-0111 exec_3 (Revision 3: screen the whole MATH L3-5 pool, reach the binding MATH 8-16K precision, run)
Read experiments/E-0111/prereg.md whole (accept_if binding; Revisions 2 and 3) and report.md "## exec_1", "## exec_2"; append "## exec_3".
Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~45 min in all; detach.
1. Extend exec_2's A0 screen to the whole MATH L3-5 test pool, then the train split if needed, until >= 470 eligible MATH items with A0 output
   8,192-16,383 (or the pool ends); free gs15 GPUs (< 1 GiB used; GPU 3 another user's), and Slurm H200 for the screen if gs15 is busy
   (screen only: A0 rows are not contrast rows). Report counts per split.
2. On the first 25 % of eligible items run all arms with two seeds, measure the within-item seed correlation and recompute the projected
   SE; write it in the report before launching the rest. If the projected SE >= 0.0204 at the reachable n within the GPU-h cap, stop and
   report the reachable half-width (prereg rule).
3. Otherwise launch the remaining production (all arms x 2 seeds), one arm per free gs15 GPU, with exec_2's PM-KVQ components for arms 3 / 5.
Rules: write only in experiments/E-0111 and /SSD/actquant_rloop/E-0111; jobs lines to experiments/E-0111/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
