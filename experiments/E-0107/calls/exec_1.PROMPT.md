# Executor: E-0107 exec_1 (teacher-forced length-resolved screen on engine98j; build, run, validate)

You implement and run one preregistered experiment (experiments/E-0107/prereg.md), then stop. The PI reads only experiments/E-0107/report.md.
Project root /login2-data/leesangjun/SJ/actquant/rloop; run every command from there. One non-interactive turn: no background waits;
foreground waits <= 10 min each, ~25 min in all; detach longer jobs and hand them over in report.md.

## Rules
- report.md exists (template): fill it, status running, update at milestones. Never edit prereg.md. Write only inside experiments/E-0107/.
- Reuse by import / copy: experiments/E-0098/code/acc13.py (forcing tokens through engine.run's choose() hook), engine98j.py / run100j.py /
  packed98j.py (KV g128, env E98_KVG=128, E98I_ANYCAP=1), E-0100 arms100.py (arm -> KV label / state codec), E-0100 traces in raw98g
  (R arm rows; gen_ids; find the files the way experiments/E-0100/code/finalize100.py / lowbit100.py do: /SSD/actquant_rloop/E-0100/raw98g
  inside the container; Slurm-side copy), E-0100 results/tables.md + results/outputs.jsonl (generation costs for validation).
- Record per item x arm x window: n tokens, sum dNLL vs A0, sum KL(A0||arm) (store A0 log-probs of the forced token + full-vocab KL via
  saving A0 logits is too big: compute KL against A0 by running A0 and each arm in the SAME process on the same batch, or store A0's top-64
  log-probs + logsumexp and use them for a truncated KL; say which).
- Jobs: Slurm (code/sjob.sh copied from E-0106 with pools rtx / h200 / h200zt; all arms on ONE GPU type) or free gs15 GPUs
  (experiments/E-0106/code/job106g.sh pattern). Append launch / submitted lines to experiments/E-0107/jobs.jsonl.
- Never run sacct, scontrol write batch_script, pkill -f / pgrep -f, find /; never read HF_TOKEN, ~/.ssh, ~/.claude.

## This call
1. code/tf107.py: load traces (<= 16,384 gen tokens), batch all rows, force tokens, collect per-window stats for one arm (A0 included as
   its own pass; dNLL from stored per-token log p). Smoke on 4 items x 512 tokens x 2 arms (check: A0 vs A0 dNLL == 0 exactly).
2. Launch the 8 arms (one job each) at full size; report wall time per arm.
3. code/val107.py: per bin and arm the screen cost (per MB, bytes as E-0100 lowbit100 with g128 scales) vs the E-0100 generation cost per
   bin; Spearman, KV-vs-state order per bin, crossover. Run it on whatever finished; write "## exec_1" with the table and the verdict rule.
