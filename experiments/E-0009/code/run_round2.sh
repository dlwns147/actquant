#!/bin/bash
# E-0009 round 2 (after audit round 1): provenance only. No experiment compute; these are local CPU bookkeeping
# scripts (seconds of runtime), so they were not submitted through the job command.
set -euo pipefail
cd "$(dirname "$0")/.."                                    # experiment directory
T=~/.claude/projects/-home1-leesangjun-SJ-actquant-rloop   # executor transcripts (round 0 exec, round 1 exec)
mkdir -p results/provenance
# 1. record that SLURM accounting cannot answer (scontrol: invalid job id; sacct: root-only)
{ echo "# queried $(date -Iseconds) on $(hostname)"; for j in 1701642 1701667 1701694 $(seq 1702224 1702232); do
    echo "\$ scontrol show job $j"; scontrol show job $j 2>&1 | head -3; done
  echo "\$ sacct -j 1701694,1702224"; sacct -j 1701694,1702224 2>&1 || true; ls -l /usr/bin/sacct; } > results/provenance/slurm_query.txt 2>&1
# 2. log manifest (hashes, T0/T1 markers) and verbatim squeue/scancel transcript excerpts
python3 code/e0009_evidence.py --transcript $T/7f6ac5d5-b3df-4c94-b190-c822c9045f8a.jsonl --transcript $T/c42cf65b-6017-42a2-b7f4-210c1723cbf4.jsonl
# 3. append recovered rows for jobs that ran without a wrapper row (idempotent; existing rows untouched)
cp -n results/jobs.jsonl results/provenance/jobs.jsonl.before_round2
python3 code/e0009_recover_rows.py
# 4. reconcile -> results/provenance.json
python3 code/e0009_provenance.py
