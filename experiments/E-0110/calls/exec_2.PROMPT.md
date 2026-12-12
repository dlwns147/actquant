# Executor: E-0110 exec_2 (same-runner comparators for the late switch; finish LS) 
Continue experiments/E-0110 (read prereg.md and report.md "## exec_1" first; append "## exec_2"). Project root /login2-data/leesangjun/SJ/
actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~35 min in all; detach production and hand over.
exec_1 found LS beats K3S5 at equal memory (+0.04 / +0.06 / +0.085 at 100 / 125 / 150 MB) but K / K3S5 came from other runs (512 seqs,
chunked prefill, preemptions) and LS left 51 / 23 / 3 items unfinished at the GPU-h cap. Make the contrast same-runner:
1. Run K (t* = cap) and K3S5 (t* = 0) through run110 / vllm110 with exactly LS's runner settings (96 seqs, whole-prompt prefill, same items,
   seeds, cap 16,384), one arm per free gs15 GPU (< 1 GiB used; GPU 3 is another user's); also finish LS's unfinished items (resume).
   Budget for this call: <= 4 GPU-h (the PARK check is done; this is the contrast the adopted K1 contest needs).
2. Re-run analysis110 on same-runner rows: per budget 100 / 125 / 150 MB, LS vs K3S5 vs K under the memory re-read, paired bootstrap, per
   set and pooled; first divergence after the switch now readable (same runner): report the distribution of first divergence vs t*.
Rules: write only in experiments/E-0110 and /SSD/actquant_rloop/E-0110; jobs lines to experiments/E-0110/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
