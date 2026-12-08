#!/bin/bash
# E-0038 gs15 smoke of the finalize path (CPU, stdlib): 2 real json_kv verdict items through analyze.py with the gs15 lock format.
#  ident: known-answer lock B (both arms dep2, identical) -> registered contrast exactly 0, bounds [0, 0]  -> results/smoke/{per_unit.jsonl,metrics.json,analysis}
#  ka:    known-answer lock A (dep2 vs matv2_5) with a planted matched file: item 1 matched score 0, item 2 equal (dependency scores 1, 1)
#         -> per-item deltas [+100, 0] pp, macro +50 pp (dependency minus matched), bootstrap bounds [0, 100]  -> results/smoke/ka/
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; S=$E/results/smoke; KA=$S/obj_tf5/known_answer
mkdir -p $S/tf5_verdict/json_kv $S/ka/verdict/json_kv
python3 - $E/results/verdict/json_kv/dependency_pick.jsonl $S/tf5_verdict/json_kv/dependency_pick.jsonl $S/ka/verdict/json_kv <<'PY'
import json, sys
rs = [json.loads(x) for x in open(sys.argv[1])]; two = [r for r in rs if r['score'] == 1.0][:2]; assert len(two) == 2
open(sys.argv[2], 'w').writelines(json.dumps(r) + '\n' for r in two)
open(sys.argv[3] + '/dependency_pick.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in two)
m = [dict(r, cfg='matched_pick') for r in two]; m[0] = dict(m[0], score=0.0, output='PLANTED WRONG', gen_ids=[0])
open(sys.argv[3] + '/matched_pick.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in m)
PY
python3 $E/code/analyze.py --partial --panel_from_verdict --lock $KA/lock_B/lock.json --results $S --verdict $S/tf5_verdict
python3 $E/code/analyze.py --partial --panel_from_verdict --lock $KA/lock_A/lock.json --results $S/ka --verdict $S/ka/verdict
python3 - $S/ka/analysis/bounds.json <<'PY'
import json, sys
b = json.load(open(sys.argv[1])); exp = dict(macro_delta_pp=50.0, macro_delta_lower_pp=0.0, macro_delta_upper_pp=100.0, identical_picks=False)
act = {k: b[k] for k in exp}; ok = all(abs(act[k] - v) < 1e-9 if isinstance(v, float) else act[k] == v for k, v in exp.items())
print('KNOWN_ANSWER_CONTRAST', json.dumps(dict(expected=exp, actual=act, pass_=ok))); sys.exit(0 if ok else 1)
PY
