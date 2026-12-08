#!/bin/bash
# E-0038 smoke of the verdict + finalize path (CPU, stdlib; fix round 3). Locks: results/smoke/obj_tf5/known_answer/lock_{A,B}
# (A: dep2 vs matv2_5, distinct; B: dep2 both, identical; dep2 = the arch hash of the existing 12-04 verdict outputs).
#  1 ident  (lock B, 2 real json_kv items, --partial) -> results/smoke: bounds [0, 0]; score.py kill (values 0).
#  2 ka     (lock A, planted matched: item 1 score 0, item 2 equal; dependency 1, 1) -> results/smoke/ka: deltas [+100, 0] pp,
#           macro +50, bounds [0, 100]; score.py --results results/smoke/ka must give win value 0, kill value 100, verdict hold.
#  3 reuse  (lock B, full 1,326 real outputs via a link) run_verdict.sh -> reuse_identical; finalize.sh -> finalize.done, kill 0/0.
#  4 blocked (lock A, E0038_HELMET_DIR=/nonexistent) run_verdict.sh -> rc 3 VERDICT_BLOCKED, no provenance.json (fix round 4: HELMET is now
#           copied to /SSD/actquant_rloop/E-0038/HELMET; the real scored_gs15 path is smoked by code/smoke_verdict_tf5.sh).
#  5 distinct (lock A, provenance scored_gs15, planted outputs: dependency = the real 1,326 outputs, matched = same items all
#           score 0) finalize.sh -> macro = mean task accuracy of dep2; score.py win/kill values == bounds.json lower/upper.
#  6 guard hash: provenance arch hash != lock -> finalize.sh fails, no finalize.done.
#  7 guard pipefail: a matched task file missing -> analyze fails -> finalize.sh rc 4, no finalize.done, no verdict.json.
set -euo pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; S=$E/results/smoke; KA=$S/obj_tf5/known_answer; ROOT=/SSD/actquant_rloop/work/rloop
TASKS="json_kv kilt_nq kilt_triviaqa kilt_hotpotqa icl_banking77 icl_clinic150"
rm -rf $S/tf5_verdict $S/ka $S/fin_reuse $S/fin_block $S/fin_dist $S/fin_hash $S/fin_pipe
mkdir -p $S/tf5_verdict/json_kv $S/ka/verdict/json_kv
python3 - $E/results/verdict/json_kv/dependency_pick.jsonl $S/tf5_verdict/json_kv/dependency_pick.jsonl $S/ka/verdict/json_kv <<'PY'
import json, sys
rs = [json.loads(x) for x in open(sys.argv[1])]; two = [r for r in rs if r['score'] == 1.0][:2]; assert len(two) == 2
open(sys.argv[2], 'w').writelines(json.dumps(r) + '\n' for r in two)
open(sys.argv[3] + '/dependency_pick.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in two)
m = [dict(r, cfg='matched_pick') for r in two]; m[0] = dict(m[0], score=0.0, output='PLANTED WRONG', gen_ids=[0])
open(sys.argv[3] + '/matched_pick.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in m)
PY
echo "== 1 ident"; python3 $E/code/analyze.py --partial --panel_from_verdict --lock $KA/lock_B/lock.json --results $S --verdict $S/tf5_verdict
(cd $ROOT && python3 scripts/score.py experiments/E-0038 --results results/smoke > $S/score_tf5.txt)
echo "== 2 ka"; python3 $E/code/analyze.py --partial --panel_from_verdict --lock $KA/lock_A/lock.json --results $S/ka --verdict $S/ka/verdict
(cd $ROOT && python3 scripts/score.py experiments/E-0038 --results results/smoke/ka > $S/ka/score.txt)
python3 - $S/score_tf5.txt $S/ka/analysis/bounds.json $S/ka/score.txt <<'PY'
import json, sys
s1 = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2])); s = json.load(open(sys.argv[3]))
v1 = {c['role']: c['value'] for c in s1['checks']}
ok1 = s1['verdict'] == 'kill' and v1 == {'win': 0.0, 'kill': 0.0} and not s1['problems']
print('IDENT score.py', json.dumps(dict(verdict=s1['verdict'], values=v1, problems=s1['problems'], pass_=ok1)))
exp = dict(macro_delta_pp=50.0, macro_delta_lower_pp=0.0, macro_delta_upper_pp=100.0, identical_picks=False)
act = {k: b[k] for k in exp}; okb = all(abs(act[k] - v) < 1e-9 if isinstance(v, float) else act[k] == v for k, v in exp.items())
vs = {c['role']: c['value'] for c in s['checks']}
oks = s['verdict'] == 'hold' and abs(vs['win'] - 0.0) < 1e-9 and abs(vs['kill'] - 100.0) < 1e-9 and not s['problems']
print('KNOWN_ANSWER_CONTRAST', json.dumps(dict(expected=dict(exp, score_win=0.0, score_kill=100.0, verdict='hold'),
      actual=dict(act, score_win=vs['win'], score_kill=vs['kill'], verdict=s['verdict'], problems=s['problems']), pass_=okb and oks)))
sys.exit(0 if ok1 and okb and oks else 1)
PY
echo "== 3 reuse"; mkdir -p $S/fin_reuse; ln -s $E/results/verdict $S/fin_reuse/verdict
bash $E/code/run_verdict.sh $KA/lock_B $S/fin_reuse/verdict_tf5
E0038_RES=$S/fin_reuse E0038_LOCK=$KA/lock_B E0038_VERDICT_OUT=$S/fin_reuse/verdict.json bash $E/code/finalize.sh > $S/fin_reuse/finalize_stdout.txt
python3 - $S/fin_reuse <<'PY'
import json, os, sys
d = sys.argv[1]; v = json.load(open(f'{d}/verdict.json')); b = json.load(open(f'{d}/analysis/bounds.json'))
vals = {c['role']: c['value'] for c in v['checks']}
ok = os.path.exists(f'{d}/finalize.done') and b['n_items'] == 1326 and v['verdict'] == 'kill' and vals == {'win': 0.0, 'kill': 0.0} and not v['problems']
print('REUSE_PATH', json.dumps(dict(n_items=b['n_items'], verdict=v['verdict'], values=vals, problems=v['problems'], pass_=ok))); sys.exit(0 if ok else 1)
PY
echo "== 4 blocked"; rc=0; E0038_HELMET_DIR=/nonexistent/HELMET bash $E/code/run_verdict.sh $KA/lock_A $S/fin_block/verdict_tf5 || rc=$?
[ $rc = 3 ] && [ -f $S/fin_block/verdict_tf5/blocked.json ] && [ ! -f $S/fin_block/verdict_tf5/provenance.json ] && echo "BLOCKED_PATH rc $rc pass" || { echo "BLOCKED_PATH rc $rc FAIL"; exit 1; }
cat $S/fin_block/verdict_tf5/blocked.json
plant () {  # <dir> <arch hash of matched in provenance> <drop matched task or ''>
  python3 - $E/results/verdict $1/verdict_tf5 $KA/lock_A/lock.json "$2" "$3" <<'PY'
import json, os, sys
src, out, lk, mh, drop = sys.argv[1:]; L = json.load(open(lk))
for t in ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']:
    os.makedirs(f'{out}/{t}', exist_ok=True); rs = [json.loads(x) for x in open(f'{src}/{t}/dependency_pick.jsonl')]
    open(f'{out}/{t}/dependency_pick.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in rs)
    if t != drop: open(f'{out}/{t}/matched_pick.jsonl', 'w').writelines(json.dumps(dict(r, cfg='matched_pick', score=0.0)) + '\n' for r in rs)
json.dump(dict(mode='scored_gs15', identical_picks=False, verdict_dir=os.path.abspath(out), arch_hash=dict(dependency_pick=L['dependency']['arch_hash'],
          matched_pick=mh or L['matched']['arch_hash']), platform='PLANTED (smoke)'), open(f'{out}/provenance.json', 'w'), indent=1)
PY
}
echo "== 5 distinct"; plant $S/fin_dist "" ""
E0038_RES=$S/fin_dist E0038_LOCK=$KA/lock_A E0038_VERDICT_OUT=$S/fin_dist/verdict.json bash $E/code/finalize.sh > $S/fin_dist/finalize_stdout.txt
python3 - $S/fin_dist $E/results/verdict <<'PY'
import json, os, sys
d, src = sys.argv[1:]; T = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
acc = {t: 100 * sum(json.loads(x)['score'] for x in open(f'{src}/{t}/dependency_pick.jsonl')) / 221 for t in T}; exp = sum(acc.values()) / 6
v = json.load(open(f'{d}/verdict.json')); b = json.load(open(f'{d}/analysis/bounds.json')); vals = {c['role']: c['value'] for c in v['checks']}
ok = (abs(b['macro_delta_pp'] - exp) < 1e-9 and abs(vals['win'] - b['macro_delta_lower_pp']) < 1e-9 and abs(vals['kill'] - b['macro_delta_upper_pp']) < 1e-9
      and b['macro_delta_lower_pp'] < exp < b['macro_delta_upper_pp'] and os.path.exists(f'{d}/finalize.done') and not v['problems'] and v['verdict'] == 'promote')
print('DISTINCT_PATH', json.dumps(dict(expected_macro=exp, macro=b['macro_delta_pp'], bounds=[b['macro_delta_lower_pp'], b['macro_delta_upper_pp']],
      score_values=vals, verdict=v['verdict'], problems=v['problems'], per_task_acc_dep=acc, pass_=ok))); sys.exit(0 if ok else 1)
PY
echo "== 6 guard hash"; plant $S/fin_hash "deadbeef" ""; rc=0
E0038_RES=$S/fin_hash E0038_LOCK=$KA/lock_A E0038_VERDICT_OUT=$S/fin_hash/verdict.json bash $E/code/finalize.sh > $S/fin_hash/finalize_stdout.txt 2>&1 || rc=$?
[ $rc != 0 ] && [ ! -f $S/fin_hash/finalize.done ] && [ ! -f $S/fin_hash/verdict.json ] && echo "GUARD_HASH rc $rc pass" || { echo "GUARD_HASH rc $rc FAIL"; exit 1; }
echo "== 7 guard pipefail"; plant $S/fin_pipe "" "kilt_nq"; rc=0
E0038_RES=$S/fin_pipe E0038_LOCK=$KA/lock_A E0038_VERDICT_OUT=$S/fin_pipe/verdict.json bash $E/code/finalize.sh > $S/fin_pipe/finalize_stdout.txt 2>&1 || rc=$?
[ $rc = 4 ] && [ ! -f $S/fin_pipe/finalize.done ] && [ ! -f $S/fin_pipe/verdict.json ] && echo "GUARD_PIPEFAIL rc $rc pass" || { echo "GUARD_PIPEFAIL rc $rc FAIL"; exit 1; }
tail -2 $S/fin_pipe/finalize_stdout.txt
echo "SMOKE_FINALIZE_ALL_PASS"
