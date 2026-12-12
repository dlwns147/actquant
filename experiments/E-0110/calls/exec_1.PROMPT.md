# Executor: E-0110 exec_1 (late fp32 -> GGA+PW switch on the vLLM fake-quant runner; bounded PARK check)
You implement and run one preregistered measurement (experiments/E-0110/prereg.md), then stop. Fill experiments/E-0110/report.md
("## exec_1"). Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min each, ~40 min
in all; detach production and hand over. Budget: <= 2 GPU-h of generation (count it).
1. Arm LS in E-0098's vLLM fake-quant runner (run98v / vllm98) via a NEW file or env: per request, state stays fp32 (no codec) while the
   request's generated length < t*; at t* encode the live fp32 state with the S2_GGA_PW codec (GGA@4 plan + empty PW queue) and continue
   with the codec as arm K3S5 does. KV3 g128 throughout. t* per budget from the prereg's byte formula (use E-0108 joint108 kv_bytes / ST).
   Unit test: t* = 0 reproduces K3S5 rows bitwise on 2 items; t* = cap reproduces K rows bitwise.
2. Items: MATH e90 + ZebraLogic items whose A0 output >= 4K (E-0108 rows), cap 16,384, sampler / seeds as exec_17. Budgets 100, 125, 150 MB.
   One budget per free gs15 GPU (< 1 GiB used; GPU 3 is another user's); stop at 2 GPU-h total.
3. Table: per budget, LS vs K3S5 vs K (both read under the same budget by truncation as in the E-0108 memory re-read; LS needs no
   truncation if t* already fits) — accuracy (MATH) / cell accuracy (Zebra), failure count of LS, paired bootstrap; the PARK rule's count.
Rules: write only in experiments/E-0110 and /SSD/actquant_rloop/E-0110; jobs lines to experiments/E-0110/jobs.jsonl; never edit files other
code imports; never run sacct, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.
