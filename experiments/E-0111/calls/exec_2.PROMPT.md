# Executor: E-0111 exec_2 (Revision 2: items, PM-KVQ components, precision; then production)
Executor: opus — new code (PM-KVQ block allocation + calibration in the fake-quant runner) whose correctness a test must certify
Read experiments/E-0111/prereg.md whole (accept_if binding; Revision 2 at the end is what this call implements) and report.md "## exec_1".
Append "## exec_2". Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each,
~45 min in all; detach production and hand over.
1. Items: build the new MATH L3-5 + ZebraLogic pools (exclusions as E-0097 prep97 + every item used by E-0087..E-0110), run the A0 screen on
   free gs15 GPUs (vLLM, A0 arm, cap 16,384), keep A0 output 4K-16K; report the eligible count (target >= 600).
2. PM-KVQ block allocation + calibration for arms 3 / 5 (2505.18610 §4.2-4.3; code release github.com/thu-nics/PM-KVQ if reachable offline,
   else implement from the paper and say which parts); unit test it.
3. analysis111: within-item seed averaging, whole-item bootstrap with incumbent selection in every draw, the locked CUPED adjustment
   (coefficient fit on the first 25 % of items, applied to the rest), unadjusted beside it.
4. Production for all arms on the eligible items, two seeds, one arm per free gs15 GPU (< 1 GiB used; GPU 3 another user's; exec_1's runs
   on GPUs 5-7 continue: reuse their rows where items and settings match). Keep the prereg GPU-h cap; state the projected half-width.
Rules: write only in experiments/E-0111 and /SSD/actquant_rloop/E-0111; jobs lines to experiments/E-0111/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
