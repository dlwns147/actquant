# Executor: E-0098 exec_18 (8-bit state cells for the joint grid on the vLLM fake-quant runner)

You implement and run one small extension, then stop. The PI reads only "## exec_18" in experiments/E-0098/report.md (append one section at the
end; other executors append too). Project root /login2-data/leesangjun/SJ/actquant/rloop. One non-interactive turn: foreground waits <= 10 min
each, ~30 min in all; detach longer runs and hand over.

## Why (user 12-13 01:4x, D-089: the joint KV x state grid needs a third state level; PI pick)
State axis = {fp32, 8-bit, GGA+PW 5.78 b}; KV axis = KIVI g128 {4, 3, 2}. Cells with fp32 and GGA+PW exist (exec_17 prod). Add the 3 cells with
8-bit state: K4S8, K3S8, K2S8 (KV 4 / 3 / 2 + 8-bit state).
8-bit state codec = HybridQuant RTN, group 128, 8 bits, bf16 scale + zero, applied at prompt end and every decode token, NO error feedback
(the EF residual is an fp32 copy that would cancel the memory saving) = E-0098 state98.py 'HQ' with hq=(8, False); reuse that quantizer
(score98 / state98 / rows98 S4 code) so values match it. Bytes: 8 + 32 / 128 = 8.25 b per value -> ~13.0 MB per sequence.

## Rules
- Extend exec_17's runner (experiments/E-0098/code/run98v.py and its fake-quant hook modules) in NEW files or with a new arm name only;
  never change existing arms' behaviour (exec_17 / E-0108 rows depend on them). Push to the gs15 copy as exec_17 does.
- Codec oracle: the hooked 8-bit state equals the state98 'HQ' (8, False) quantize-dequantize of the same fp32 state on 2 items (bitwise or
  report max abs diff).
- Production: MATH short200 + e90, cap 16,384, arms K4S8 / K3S8 / K2S8, one gs15 GPU each (< 1 GiB used at launch; GPU 3 is another user's;
  E-0108 RULER jobs run there too, never stop them), output next to exec_17's prod rows (same format, arm names K4S8 / K3S8 / K2S8).
  Then RULER 8K / 16K / 32K for the same 3 arms with E-0108's RULER runner (experiments/E-0108/code) if it exists, else hand over the command.
- jobs: append launch / submitted / end lines to experiments/E-0098/jobs.jsonl. Never run sacct, pkill -f / pgrep -f, find /; never read
  HF_TOKEN, ~/.ssh, ~/.claude.
## Report "## exec_18": oracle check, tok/s, wall, row counts, file paths, how E-0108's joint108.py should read the new arms.
