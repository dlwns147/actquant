# Executor: E-0109 exec_2 (finish: codec oracle + accuracy table for GGA@5 / @6 + PW)
Continue experiments/E-0109 (read its prereg.md and report.md "## exec_1" first; append "## exec_2"). Project root
/login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn, foreground waits <= 10 min each, ~25 min in all.
1. Check the detached production runs (exec_1's run ids) ended; pull their rows; if any arm or set is missing, relaunch it on a free gs15 GPU
   (< 1 GiB used; GPU 3 is another user's) and hand over.
2. Codec oracle for K3G5 / K3G6 on 2 items (stored codes == statecodecs.fit_codes with that plan, or the known reduction-order differences).
3. The table of the prereg: per arm (K, K3S5, K3G5, K3G6) accuracy pooled and by A0 output-length bin (MATH e90: <4K, 4-8K, 8-16K, cap;
   ZebraLogic: <10K, 10-13K, 13-16K, cap), cap rate, MB per sequence at the item's length, paired bootstrap vs K3S5 and vs K; one line on
   whether a higher GGA budget closes the long-output gap and at what bytes.
Rules: write only inside experiments/E-0109 and /SSD/actquant_rloop/E-0109; jobs lines to experiments/E-0109/jobs.jsonl; never run sacct,
pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
