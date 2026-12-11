#!/bin/bash
# E-0038 verdict stage on gs15 (fix round 3, 12-09): reads the gs15 lock (results/lock_tf5/{lock,cfgs}.json) and produces the
# paired verdict outputs of BOTH locked picks on the same 221 fresh clusters x 6 tasks (1,326 paired items).
#   mode reuse_identical: identical picks AND that pick is the arch hash the existing verdict outputs were scored for
#     (results/lock/lock.json dependency, 12-04 dep2): no generation; the existing results/verdict/<task>/dependency_pick.jsonl
#     (6 x 221, verified 12-07) are the outputs of both arms (prereg: identical picks give an exact zero contrast).
#   mode scored_gs15: otherwise every config in lock_tf5/cfgs.json (one entry if identical, two if distinct) is scored on the
#     frozen panel (code/rebuild_panel.py) with tests/rloop/e0013_score2.py (unchanged) in the tf5 tree -> <out>/<task>/<cfg name>.jsonl. Both arms are
#     scored on the same platform: the 12-04/12-07 A100 / tf4.51 outputs are NOT mixed with gs15 outputs in one contrast
#     (the gs15 objective smoke showed a platform shift). A task whose outputs already exist with a done marker for the same
#     cfgs.json sha256 is reused (resumable), never re-scored.
#   Preconditions of scored_gs15 (checked before any generation): the HELMET copy E0038_HELMET_DIR (fix round 4: default
#     /SSD/actquant_rloop/E-0038/HELMET, copied from the prereg's /login2-data/leesangjun/SJ/HELMET; code + the six tasks' 16K test/demo data)
#     holds every file the scorer opens, and the rebuilt panel has 221 clusters per task. Missing -> rc 3 VERDICT_BLOCKED, <out>/blocked.json.
#   The scorer runs through code/score2_helmet.py (sets utils.helmet.HELMET_DIR to the copy; e0013_score2.py unchanged).
#   E0038_M (smoke only, default 221): items per task (panel rank < M).
# Writes <out>/provenance.json (mode, arch hashes per arm, verdict dir, cfgs sha256). Exit: 0 ok, 3 blocked, other = failure.
# usage: run_verdict.sh [lock dir] [out dir]     (env: E0038_SEARCH tf5 tree, E0038_PANEL_DIR rebuilt-panel dir, E0038_HELMET_DIR, E0038_M)
set -euo pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038
LD=${1:-$E/results/lock_tf5}; OUT=${2:-$E/results/verdict_tf5}
SEARCH=${E0038_SEARCH:-/SSD/actquant_rloop/E-0038/search_tf5}
PANEL_DIR=${E0038_PANEL_DIR:-/SSD/actquant_rloop/E-0038/panel_rebuilt}   # 111 MB: outside the project root
export E0038_HELMET_DIR=${E0038_HELMET_DIR:-/SSD/actquant_rloop/E-0038/HELMET}   # 1.3 GB: outside the project root
PYDEPS=${E0038_PYDEPS:-/SSD/actquant_rloop/E-0038/pydeps312}                     # pytrec_eval cp312 (HELMET's vendored one is cp311)
M=${E0038_M:-221}
TASKS="json_kv kilt_nq kilt_triviaqa kilt_hotpotqa icl_banking77 icl_clinic150"
mkdir -p $OUT; rm -f $OUT/provenance.json $OUT/blocked.json
# frozen panel = registered merge of results/panel/part_<task>.jsonl (results/panel/panel_items.jsonl is a truncated restore)
python3 $E/code/rebuild_panel.py --out $PANEL_DIR --check_verdict $E/results/verdict
PANEL=$PANEL_DIR/panel_items.jsonl
MODE=$(python3 - $LD $E/results/lock/lock.json $OUT $E0038_HELMET_DIR $PANEL <<'PY'
import hashlib, json, os, re, sys, collections
ld, old, out, hd, panel = sys.argv[1:]
L = json.load(open(f'{ld}/lock.json')); assert not L['hold'], 'lock is HOLD: no verdict'
C = json.load(open(f'{ld}/cfgs.json')); names = [c['name'] for c in C]
assert names == (['dependency_pick'] if L['identical_picks'] else ['dependency_pick', 'matched_pick']), names
csha = hashlib.sha256(open(f'{ld}/cfgs.json', 'rb').read()).hexdigest()
o = json.load(open(old))['dependency']['arch_hash']
prov = dict(lock=os.path.abspath(f'{ld}/lock.json'), cfgs_sha256=csha, identical_picks=L['identical_picks'],
            arch_hash=dict(dependency_pick=L['dependency']['arch_hash'], matched_pick=L['matched']['arch_hash']))
if L['identical_picks'] and L['dependency']['arch_hash'] == o:
    prov.update(mode='reuse_identical', verdict_dir=os.path.abspath(f'{out}/../verdict'), platform='A100-80GB, tf4.51.3 (12-04/12-07)')
    json.dump(prov, open(f'{out}/provenance.json', 'w'), indent=1); print('reuse_identical'); sys.exit(0)
why = []
need = ['data.py', 'utils.py', 'scripts/generate_configs.py', 'data/json_kv/test_k220_dep6.jsonl'] + [f'data/kilt/{d}-{s}' for d, s in [
    ('nq', 'dev-multikilt_1000_k105_dep6.jsonl'), ('nq', 'train-multikilt_1000_k3_dep6.jsonl'), ('triviaqa', 'dev-multikilt_1000_k105_dep6.jsonl'),
    ('triviaqa', 'train-multikilt_1000_k3_dep6.jsonl'), ('hotpotqa', 'dev-multikilt_1000_k105_dep3.jsonl'), ('hotpotqa', 'train-multikilt_1000_k3_dep3.jsonl')]] + [
    'hf_offline/PolyAI__banking77', 'hf_offline/clinc__clinc_oos__plus']
miss = [x for x in need if not os.path.exists(os.path.join(hd, x))]
if miss: why.append(f'HELMET copy {hd} (E0038_HELMET_DIR) lacks {miss}')
if not os.path.exists(panel): why.append(f'frozen panel {panel} missing')
else:
    n = collections.Counter(json.loads(x)['task'] for x in open(panel))
    if any(n[t] < 221 for t in ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']): why.append(f'panel has < 221 clusters in a task: {dict(n)}')
if why:
    json.dump(dict(prov, mode='blocked', why=why), open(f'{out}/blocked.json', 'w'), indent=1); print('blocked'); sys.exit(0)
prov.update(mode='scored_gs15', verdict_dir=os.path.abspath(out), platform='gs15 RTX PRO 6000, tf5 stack, sdpa', panel=os.path.abspath(panel), helmet_dir=hd)
json.dump(prov, open(f'{out}/provenance.pending.json', 'w'), indent=1); print('scored_gs15')
PY
)
echo "VERDICT_MODE $MODE"
[ "$MODE" = reuse_identical ] && exit 0
[ "$MODE" = blocked ] && { echo "VERDICT_BLOCKED: $(cat $OUT/blocked.json)"; exit 3; }
[ "$MODE" = scored_gs15 ]
CSHA=$(sha256sum $LD/cfgs.json | cut -c1-64)
for T in $TASKS; do
  if [ "$(cat $OUT/$T/done 2>/dev/null)" = "$CSHA" ]; then echo "REUSE $T (done marker matches cfgs.json)"; continue; fi
  rm -rf $OUT/$T; mkdir -p $OUT/$T
  ( cd $SEARCH && HF_DATASETS_TRUST_REMOTE_CODE=1 PYTHONPATH=$PYDEPS${PYTHONPATH:+:$PYTHONPATH} python3 -u $E/code/score2_helmet.py --cfgs $LD/cfgs.json --panel $PANEL --m $M --tasks $T --out $OUT/$T )
  python3 - $OUT/$T $LD/cfgs.json $M <<'PY'
import json, sys
for c in json.load(open(sys.argv[2])):
    n = sum(1 for _ in open(f'{sys.argv[1]}/{c["name"]}.jsonl')); assert n == int(sys.argv[3]), (c['name'], n)
PY
  echo $CSHA > $OUT/$T/done
done
mv $OUT/provenance.pending.json $OUT/provenance.json
echo "VERDICT_DONE $OUT"
