#!/bin/bash
# E-0038 finalize (gs15 tf5 lock): results/lock_tf5/lock.json + verdict outputs -> results/per_unit.jsonl, outputs.jsonl,
# metrics.json, analysis/bounds.json, finalize.done, verdict.json.
# The existing verdict outputs (results/verdict/<task>/dependency_pick.jsonl, 6 x 221) were scored for the 12-04 dependency pick
# (results/lock/lock.json). They are used ONLY if the gs15 lock has identical picks AND that pick is the same arch hash.
# Otherwise it stops with rc 2 (VERDICT_NEEDED) and writes no finalize.done: the new pick(s) need a verdict run first.
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; L=$E/results/lock_tf5/lock.json
rc=0; python3 - $L $E/results/lock/lock.json <<'PY' || rc=$?
import json, sys
n, o = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert not n['hold'], 'gs15 lock is HOLD'
ok = n['identical_picks'] and n['dependency']['arch_hash'] == o['dependency']['arch_hash']
print('LOCK_TF5 dependency', n['dependency']['name'], 'matched', n['matched']['name'], 'identical', n['identical_picks'], 'verdict outputs match', ok)
sys.exit(0 if ok else 2)
PY
[ $rc = 0 ] || { echo "VERDICT_NEEDED: the gs15 picks are not the config the verdict outputs were scored for"; exit 2; }
python3 $E/code/analyze.py --panel_from_verdict --lock $L --results $E/results --verdict $E/results/verdict | tee $E/results/analysis_stdout.txt
{
  echo "finalized $(date -Iseconds)"
  echo "lock: results/lock_tf5/lock.json (E-0038-obj-tf5, gs15 tf5 objective records results/obj_tf5/objective.jsonl)"
  echo "verdict outputs used (config = 12-04 dependency pick, same arch hash as the gs15 lock):"
  echo "  icl_banking77  E-0038-20261204-185129_0c5106_cpu_job (engine, rc 0)"
  echo "  kilt_nq        E-0038-20261204-185129_64eb1a_cpu_job (engine, rc 0)"
  echo "  json_kv        E-0038-verdict-json_kv"
  echo "  kilt_triviaqa  E-0038-verdict-kilt_triviaqa"
  echo "  kilt_hotpotqa  E-0038-verdict-kilt_hotpotqa"
  echo "  icl_clinic150  E-0038-verdict-icl_clinic150"
  wc -l $E/results/verdict/*/dependency_pick.jsonl
} > $E/results/finalize.done
cd /SSD/actquant_rloop/work/rloop && python3 scripts/score.py experiments/E-0038 --out experiments/E-0038/verdict.json
