# Executor: E-0129 probe p1 (motivation study: length analysis + component sensitivity + why joint; no verdict)
Read experiments/E-0129/prereg.md (design), and as sources: experiments/E-0108, E-0118 (p1-p7, calib118, p6 per-position JSD), E-0121 (p1/p1d tables, kvcal121, Kmix maps), E-0128 (p3d abar.npz, enc128 byte ledger, bytes116), E-0082 / E-0117 reports if present (separability), process/observations.md. Grep first; read only needed passages.
Do (CPU first; figures with matplotlib, saved to experiments/E-0129/results/fig_*.png, data next to them as .csv):
1. A1 memory ledger vs L (KV widths 16/4/3/2 g128 incl. metadata; state fp32/bf16/S20/S30/GGA widths; conv), crossover lengths, shares at 4K/8K/16K/32K.
2. A2 from stored per-position JSD (E-0118 p6 cells): JSD by position bin for KV-only, state-only, joint cells; growth rate per family. List which cells exist; new cells only if E-0128 p2 or p2s has passed (check E-0128 report), then measure the missing KV-only / state-only cells with it (<= 4 GPU-h, gs15 free GPU never 3/6/7, or Slurm RTXPro6000). Never decode replay (D-108).
3. A3 accuracy / cap-hit / unfinished by A0 length bin for KV-only, state-only, joint cells from existing rows.
4. B1, B2, B3 sensitivity tables + figures (per layer heatmaps, top-k share, ā vs cost scatter with Spearman, bytes-normalized cost curves).
5. C: best cell per cap and per length bin from existing grids; separate-optimum vs best-joint at equal bytes; interaction evidence.
6. report.md: "## motivation (1 page)" at the top (Korean, each sentence with its number and source), then "## probe p1" with all tables / figure links and limits (which numbers are dev probes, unreviewed, which path).
Budget <= 4 GPU-h (most of it is CPU). Launch + eta lines in experiments/E-0129/jobs.jsonl if any GPU job.
Write only in experiments/E-0129 (and gs15 /SSD/actquant_rloop/E-0129, /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0129 if GPU).
Rules: never run sacct, pkill -f / pgrep -f, find /; kill only exact PIDs / Slurm ids you started; never read HF_TOKEN (grep -v HF_TOKEN), ~/.ssh, ~/.claude, ~/.codex/auth.json. No docker prune.
- Korean, plain words (D-050, D-075); never wait for the user (D-052). Clean temp files.
