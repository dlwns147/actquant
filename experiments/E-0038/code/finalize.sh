#!/bin/bash
# E-0038 finalize (fix round 3, 12-09): gs15 lock + the verdict stage's provenance -> per_unit.jsonl, outputs.jsonl, metrics.json,
# analysis/bounds.json, finalize.done, verdict.json. set -o pipefail and no pipe around the analyzer: any analysis failure
# stops before finalize.done and score.py.
#   provenance mode reuse_identical: outputs = results/verdict (12-04 dep2 outputs), identical picks, exact zero contrast.
#   provenance mode scored_gs15: outputs = results/verdict_tf5/<task>/{dependency,matched}_pick.jsonl; the arch hashes in the
#     provenance must equal the lock's; distinct picks give the paired task-stratified bootstrap bounds.
# env (smoke only): E0038_RES results dir (default results), E0038_LOCK lock dir, E0038_VERDICT_OUT verdict.json path.
set -euo pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038
RES=${E0038_RES:-$E/results}; LD=${E0038_LOCK:-$E/results/lock_tf5}; VOUT=${E0038_VERDICT_OUT:-$E/verdict.json}
PROV=$RES/verdict_tf5/provenance.json
rm -f $RES/finalize.done
VDIR=$(python3 - $LD/lock.json $PROV <<'PY'
import json, sys
L, P = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert not L['hold'], 'lock is HOLD'
assert P['mode'] in ('reuse_identical', 'scored_gs15'), P['mode']
assert P['identical_picks'] == L['identical_picks'], 'provenance / lock identical_picks differ'
for arm in ('dependency', 'matched'):
    assert P['arch_hash'][f'{arm}_pick'] == L[arm]['arch_hash'], f'{arm}: verdict outputs are not the locked config'
if P['mode'] == 'reuse_identical': assert L['identical_picks']
print(P['verdict_dir'])
PY
)
PANEL_ARG=--panel_from_verdict
[ -f "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("panel",""))' $PROV)" ] && PANEL_ARG="--panel $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["panel"])' $PROV)"
python3 $E/code/analyze.py $PANEL_ARG --lock $LD/lock.json --results $RES --verdict $VDIR > $RES/analysis_stdout.txt 2>&1 \
  || { echo "ANALYZE_FAILED (no finalize.done):"; tail -5 $RES/analysis_stdout.txt; exit 4; }
cat $RES/analysis_stdout.txt
{
  echo "finalized $(date -Iseconds)"
  echo "lock: $LD/lock.json"
  echo "provenance: $PROV"; cat $PROV
  echo "verdict outputs: $VDIR"
  if grep -q '"reuse_identical"' $PROV; then
    echo "run ids (12-04 dep2 outputs):"
    echo "  icl_banking77  E-0038-20261204-185129_0c5106_cpu_job (engine, rc 0)"
    echo "  kilt_nq        E-0038-20261204-185129_64eb1a_cpu_job (engine, rc 0)"
    echo "  json_kv        E-0038-verdict-json_kv"
    echo "  kilt_triviaqa  E-0038-verdict-kilt_triviaqa"
    echo "  kilt_hotpotqa  E-0038-verdict-kilt_hotpotqa"
    echo "  icl_clinic150  E-0038-verdict-icl_clinic150"
  else
    echo "run ids: E-0038-full-tf5 (objective, lock, verdict on gs15)"
  fi
  wc -l $VDIR/*/*_pick.jsonl
} > $RES/finalize.done
cd /SSD/actquant_rloop/work/rloop && python3 scripts/score.py experiments/E-0038 --results ${RES#$E/} --out $VOUT
