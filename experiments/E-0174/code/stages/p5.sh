#!/bin/bash
# E-0174 p5: fork174.py with the prefill-stub fix. (1) smoke: oracle on 1 rollout x 200 tokens (crash repro point); (2) full p4 stages only if the smoke ran and every no-op fork was bit-equal.
X=/SSD/actquant_rloop/E-0174; cd $X; source /SSD/actquant_rloop/E-0168/code/env168e.sh
export PYTHONPATH=/SSD/actquant_rloop/E-0169/p1:$PYTHONPATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E98T_MARGIN=4 E126_S=1 E126_AUTO=/SSD/actquant_rloop/E-0168/eng/auto159.json:auto_max E126_BP=0 E169_CHUNK=128
export E168_PLAN=/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt E93_MF=16
sha256sum $X/code/fork174.py
F174_STAGES=moves,oracle F174_NO=200 F174_ORO=1 python3 -u $X/code/fork174.py $X/out/roll16.jsonl $X/out/fork174_p5smoke.json 16 > out/fork_p5smoke.log 2>&1; echo "smoke rc $?"
grep '\[fork174\]' out/fork_p5smoke.log | cut -c1-300
python3 - $X/out/fork174_p5smoke.json <<'P' || { echo SMOKE-FAIL; echo P5-DONE; exit 3; }
import json, sys; R = json.load(open(sys.argv[1])); o = R['stages']['oracle']
assert o.get('ok'), o.get('err'); d = o['row0']
print('smoke A', d['A_decode_replay_twice_equal'], 'D', d['D_batch16_vs_single_row'], 'B', {k: (v['equal'], v['max_abs_dq']) for k, v in d['B_noop_fork'].items()})
print('smoke C', {k: v for k, v in d['C_changed_width_fork'].items()})
assert all(v['equal'] for v in d['B_noop_fork'].values()), 'no-op fork differs'
P
python3 -u $X/code/fork174.py $X/out/roll16.jsonl $X/out/fork174_p5.json 16 > out/fork_p5.log 2>&1; echo "full rc $?"
grep '\[fork174\]' out/fork_p5.log | cut -c1-300
echo P5-DONE
