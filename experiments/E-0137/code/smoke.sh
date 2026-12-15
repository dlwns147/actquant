#!/bin/bash
# E-0137 smoke (run from the rloop root on the login node; gs15 GPUs 0 1 2 5 7, each must be at < 300 MiB). Two foreground parts:
#   bash code/smoke.sh gpu    : GPU 0 arena137.py for K3D93, K3G93, K (packed engine, one 2,048-token request each; results/smoke/arena_<row>.json -> arena.json via mkarena.py);
#                               GPU 1 / 2 same-input reference rows (2 items of fresh120_p12, seed 0, cap 16384) for D93 / G93 through the E-0137 worker e137acc.sh;
#                               GPU 5 / 7 the 2-item x 1-seed production smoke rows at cap 1024 (D93sm / G93sm); waits for all (<= 9 min).
#   bash code/smoke.sh check  : pulls rows; production path (finalize.sh) on the smoke rows, the reference rows and the known-answer rows (E-0128 p12 acc12, expected +4.583 pt); decision_cases.py (11 cases through finalize.sh); scripts/score.py.
P=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137; CF=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $CF gs02-gs15"; SC="scp -q -o ControlMaster=no -o ControlPath=none -F $CF"; E=/SSD/actquant_rloop/E-0137; X=/SSD/actquant_rloop/E-0132
cd $P/../.. || exit 1
if [ "$1" = gpu ]; then
  for g in 0 1 2 5 7; do u=$($S "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits" | tr -d ' '); [ "$u" -lt 300 ] || { echo "GPU $g busy ($u MiB)"; exit 3; }; done
  $SC $P/code/*.py $P/code/*.sh $P/code/*.json $P/code/accjobs*.txt gs02-gs15:$E/code/ 2>&1; $SC $P/code/accjobs*.txt gs02-gs15:$E/
  $S "docker exec aqrl_main bash -c 'rm -rf $E/arena $X/acc137smoke $X/acc137ref $X/claims137/acc137smoke.* $X/claims137/acc137ref.* $E/smoke_*.log $X/items/e137_ref2.json $E/ref_*.json; mkdir -p $E/arena'"   # root-owned files: remove inside the container
  $S "docker exec -d -e CUDA_VISIBLE_DEVICES=0 aqrl_main bash -c 'echo START \$(date +%s) > $E/smoke_arena.log; source /SSD/actquant_rloop/work/e98u_code/code/env_x19.sh; export E126C=/SSD/actquant_rloop/E-0126/code E126_PLANDIR=/SSD/actquant_rloop/E-0126/plans TRITON_CACHE_DIR=/tmp/triton137a PYTHONPATH=/SSD/actquant_rloop/E-0126/code:\$PYTHONPATH; cd $E/arena; for r in K3D93 K3G93 K; do timeout 300 python -u $E/code/arena137.py \$r \$r.json > \$r.log 2>&1; echo \$r rc \$? >> $E/smoke_arena.log; done; echo EXIT \$(date +%s) >> $E/smoke_arena.log'"
  $S "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; python3 $E/code/mkref2.py'" || exit 1
  for a in "1 D93ref ref" "2 G93ref ref" "5 D93sm sm" "7 G93sm sm"; do set -- $a
    if [ $3 = ref ]; then ENVS="-e JOBS=$E/accjobs_ref.txt -e OUTD=acc137ref"; else ENVS="-e JOBS=$E/accjobs_smoke.txt -e OUTD=acc137smoke -e CAPV=1024"; fi
    $S "docker exec -d $ENVS aqrl_main bash -c 'echo START \$(date +%s) > $E/smoke_$2.log; bash $E/code/e137acc.sh $1 $2 >> $E/smoke_$2.log 2>&1; echo EXIT \$? \$(date +%s) >> $E/smoke_$2.log'"
  done
  for i in $(seq 1 54); do sleep 10; n=$($S "grep -l '^EXIT' $E/smoke_arena.log $E/smoke_D93ref.log $E/smoke_G93ref.log $E/smoke_D93sm.log $E/smoke_G93sm.log 2>/dev/null | wc -l"); [ "$n" -ge 5 ] && break; done
  $S "tail -qn 2 $E/smoke_*.log"; [ "$n" -ge 5 ] || { echo "not all ended"; exit 9; }
elif [ "$1" = check ]; then
  mkdir -p $P/results/smoke; R=$P/results/smoke
  # (exec_4: the GPU step's remote outputs were cleaned after exec_3; the local copies in results/smoke are the measured ones, pulled only when missing)
  for r in K3D93 K3G93 K; do [ -s $R/arena_$r.json ] || $SC gs02-gs15:$E/arena/$r.json $R/arena_$r.json || exit 1; done
  python3 $P/code/mkarena.py $R $R/arena.json > $R/arena.out || exit 1; $SC $R/arena.json gs02-gs15:$E/arena_smoke.json
  if [ -s $R/pu_D93sm.jsonl ]; then $S "mkdir -p $X/acc137smoke"; $SC $R/pu_D93sm.jsonl $R/pu_G93sm.jsonl gs02-gs15:$X/acc137smoke/; else $SC gs02-gs15:$X/acc137smoke/pu_D93sm.jsonl gs02-gs15:$X/acc137smoke/pu_G93sm.jsonl gs02-gs15:$X/acc137smoke/D93sm_pm.jsonl gs02-gs15:$X/acc137smoke/G93sm_pm.jsonl $R/; fi
  $SC gs02-gs15:$X/acc137ref/pu_D93ref.jsonl gs02-gs15:$X/acc137ref/pu_G93ref.jsonl gs02-gs15:$X/acc137ref/D93ref_pm.jsonl gs02-gs15:$X/acc137ref/G93ref_pm.jsonl $R/   # fresh rows of exec_4's reference job (code/ref137_run.sh; ident files refid137/<TAG>.json, p12 side rows acc12/REF137{D,G}_*)
  $SC $P/code/*.py $P/code/*.sh $P/code/*.json gs02-gs15:$E/code/   # (ref_inputs.py / ref_compare.py fixed after the gpu step)
  # reference pairs: input token ids + checkpoint + runtime dtypes on both sides, then the comparison (exit 1 if any pair's inputs differ)
  $S "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; python3 $E/code/ref_inputs.py $E/ref_inputs.json && python3 $E/code/ref_compare.py $E/ref_compare.json $E/ref_inputs.json'" > $R/ref_compare.out 2>&1; echo "ref_compare rc $?"
  $SC gs02-gs15:$E/ref_inputs.json gs02-gs15:$E/ref_compare.json $R/
  # production smoke rows (2 items x 1 seed, cap 1024) -> results/smoke/{per_unit.jsonl,verdict_record.json}
  env FIN_MODE=ref FIN_ITEMS=items/e137_smoke2.json FIN_D=acc137smoke/pu_D93sm.jsonl FIN_G=acc137smoke/pu_G93sm.jsonl FIN_DARGS="K3 DK93 20004192" FIN_GARGS="K3 JG20 19998304" FIN_NSEEDS=1 FIN_ARENA=$E/arena_smoke.json FIN_OUT=$X/fin137/smoke FIN_LOCAL=$R bash $P/code/finalize.sh > $R/finalize_smoke.out 2>&1
  # same-input reference contrast through the production path
  env FIN_MODE=ref FIN_ITEMS=items/e137_ref2.json FIN_D=acc137ref/pu_D93ref.jsonl FIN_G=acc137ref/pu_G93ref.jsonl FIN_DARGS="K3 DK93 20004192" FIN_GARGS="K3 JG20 19998304" FIN_NSEEDS=1 FIN_ARENA=$E/arena_smoke.json FIN_OUT=$X/fin137/ref FIN_LOCAL=$R/ref bash $P/code/finalize.sh > $R/finalize_ref.out 2>&1
  # known-answer contrast: E-0128 p12 rows (120 items x 4 seeds), expected D - G = +4.583 pt
  env FIN_MODE=ref FIN_ITEMS=items/fresh120_p12.json FIN_D=acc12/pu_D93.jsonl,acc12/pu_D93r.jsonl FIN_G=acc12/pu_G93.jsonl,acc12/pu_G93r.jsonl FIN_DARGS="K3 DK93 20004192" FIN_GARGS="K3 JG20 19998304" FIN_NSEEDS=4 FIN_ARENA=$E/arena_smoke.json FIN_OUT=$X/fin137/ka FIN_LOCAL=$R/ka bash $P/code/finalize.sh > $R/finalize_ka.out 2>&1
  python3 $P/code/decision_cases.py $R/cases cases137 > $R/cases.out 2>&1; echo "decision_cases rc $?"
  (cd $P && python3 ../../scripts/score.py . --results results/smoke > results/smoke/score.out 2>&1); echo "score.py rc $?"
fi
