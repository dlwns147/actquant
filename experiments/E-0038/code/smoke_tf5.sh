#!/bin/bash
# E-0038 gs15 objective smoke (fix round 4, 12-09 exec_8): dep7 through the registered complete-window objective (objective_tf5.py:
# all 16,383 next-token positions per window; per-block single prefill), on the first 2 windows (--nwin 2, timing for the 16-window
# projection), evaluated twice (repeat-forward determinism). In-run asserts: teacher repeat-forward equal (max|dlogit| 0; teacher = ev.model before any sample), identity JSD < 1e-6.
# Known answers: (a) the last block is the reference's scored set, so its JSD under the OLD floored formula (diagnostic field
# jsd_last512_floor_old_per_window) must equal the exec_7 gs15 last-512 record (results/smoke/obj_tf5_r3/objective_last512.jsonl) within 1e-9;
# (b) the NEW formula on window 1's last block must equal the diagnostic's jsd_new(S_fresh, T_ref) 0.10464169085025787 within 1e-7 (the diagnostic took a float32 mean, the objective a float64 mean)
# (results/smoke/diag_last512.json). Then the lock known-answer check on planted records (A-D). Output: results/smoke/obj_tf5/.
set -e -o pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; S=$E/results/smoke/obj_tf5
mkdir -p $S; rm -f $S/objective.jsonl
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
python3 -u $E/code/objective_tf5.py --endpoints $E/results/rank_v2/endpoints.json --names dep7 --repeat 2 --nwin 2 --out $S/objective.jsonl
python3 - $S/objective.jsonl $E/results/smoke/obj_tf5_r3/objective_last512.jsonl <<'PY' | tee $S/smoke_check.json
import json, sys
R = [json.loads(x) for x in open(sys.argv[1])]; ref = json.loads(open(sys.argv[2]).readline())
n = R[0]['n_windows']; d = [abs(a - b) for a, b in zip(R[0]['jsd_last512_floor_old_per_window'], ref['jsd_per_window'][:n])]
d2 = abs(R[0]['jsd_last512_per_window'][1] - 0.10464169085025787)
c = dict(repeat_equal=R[0]['jsd_per_window'] == R[1]['jsd_per_window'], positions=R[0]['n_positions_per_window'],
         positions_ok=R[0]['n_positions_per_window'] == [16383] * n, teacher_repeat_maxdiff=R[0]["teacher_repeat_maxdiff"],
         identity_jsd_max=R[0]['jsd_identity_max'], jsd_complete_per_window=R[0]['jsd_per_window'],
         jsd_last512_per_window=R[0]['jsd_last512_per_window'], jsd_last512_floor_old_per_window=R[0]['jsd_last512_floor_old_per_window'],
         ref_last512_floor_old_per_window=ref['jsd_per_window'][:n], last512_floor_old_absdiff=d, w1_last512_new_vs_diag_absdiff=d2, tol_floor_old=1e-9, tol_new_vs_diag=1e-7, t_s_per_window=R[0]['t_s'] / n, projected_full_run_min=(12 * (16 * R[0]['t_s'] / n + R[0]['t_build_s']) + 60) / 60,
         peak_mem_gib=R[0]['peak_mem_gib'])
c['pass'] = c['repeat_equal'] and c['positions_ok'] and c["teacher_repeat_maxdiff"] == 0 and c['identity_jsd_max'] < 1e-6 and max(d) < 1e-9 and d2 < 1e-7
print(json.dumps(c)); sys.exit(0 if c['pass'] else 1)
PY
python3 -u $E/code/known_answer_lock.py $S/known_answer
