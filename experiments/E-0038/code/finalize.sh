#!/bin/bash
# E-0038 finalize: verdict outputs (results/verdict/<task>/dependency_pick.jsonl; identical picks, so the matched arm is the
# same file) -> results/per_unit.jsonl, outputs.jsonl, metrics.json, analysis/bounds.json; then results/finalize.done.
# Light (stdlib, ~1.3k lines). Fails (no finalize.done) if any of the 1,326 panel items has no output.
set -eu
E=/home1/leesangjun/SJ/actquant/rloop/experiments/E-0038
python3 $E/code/analyze.py --results $E/results --verdict $E/results/verdict | tee $E/results/analysis_stdout.txt
{
  echo "finalized $(date -Iseconds)"
  echo "verdict outputs used:"
  echo "  icl_banking77  E-0038-20261204-185129_0c5106_cpu_job (engine, rc 0)"
  echo "  kilt_nq        E-0038-20261204-185129_64eb1a_cpu_job (engine, rc 0)"
  echo "  json_kv        E-0038-verdict-json_kv (supersedes E-0038-20261204-185129_de53b2_cpu_job)"
  echo "  kilt_triviaqa  E-0038-verdict-kilt_triviaqa (supersedes E-0038-20261204-185129_630ae8_cpu_job)"
  echo "  kilt_hotpotqa  E-0038-verdict-kilt_hotpotqa (supersedes E-0038-20261204-185129_421134_cpu_job)"
  echo "  icl_clinic150  E-0038-verdict-icl_clinic150 (supersedes E-0038-20261204-185129_d2dca2_cpu_job)"
  wc -l $E/results/verdict/*/dependency_pick.jsonl
} > $E/results/finalize.done
cd /home1/leesangjun/SJ/actquant/rloop && python3 scripts/score.py experiments/E-0038 --out experiments/E-0038/verdict.json
