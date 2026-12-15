#!/bin/bash
# E-0137 finalize = the production path that issues the registered verdict (prereg "Verdict of record": analyze137.py -> results/verdict_record.json; scripts/score.py has no predictions block).
# Run from the rloop root after all 8 stage-1 jobs ended. Default mode (FIN_MODE=full): pulls pu_*.jsonl from gs15, runs analyze137.py on gs15 (aqrl_main) with the packed arena file (results/smoke/arena.json, measured by arena137.py), writes results/{per_unit.jsonl,
# verdict_record.json,outputs.jsonl,finalize.done}. Exit codes: 4 = an input file is missing or analyze137.py refused (arena gate, exit 8 inside; no verdict), 7 = verdict files not retrievable, 14 = stale finalize.done not removable, 6 = arena upload failed, 10-13 = full-mode artifact step failed (10 raw/jobs copy, 11 outputs generator, 12 outputs copy, 13 required output missing; no finalize.done), 5 = verdict 'incomplete' (verdict_record written, no finalize.done), 0 otherwise.
# Full mode first deletes any previous finalize.done (exit 14 if it cannot).
# FIN_MODE=case|ref (decision_cases.py / smoke reference contrast): same analysis step on other inputs; env FIN_ITEMS FIN_D FIN_G (comma lists relative to gs15 E-0132) FIN_DARGS FIN_GARGS FIN_NSEEDS FIN_ARENA (gs15 path) FIN_OUT (gs15 dir) FIN_LOCAL (local dir).
P=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137; CF=/login2-data/leesangjun/.ssh/origin.conf; SSHC="ssh -n -F $CF gs02-gs15"; SC="scp -q -o ControlMaster=no -o ControlPath=none -F $CF"; X=/SSD/actquant_rloop/E-0132; E=/SSD/actquant_rloop/E-0137
MODE=${FIN_MODE:-full}
# test hooks (decision case o only; defaults = the real run): FIN_ACC gs15 dir of the pu/pm files under E-0132, FIN_E gs15 dir for jobs/outputs/arena/final, FIN_RES local results dir, FIN_FORCE_FAIL=copy|gen|outcopy.
ACC=${FIN_ACC:-acc137}; ET=${FIN_E:-$E}; RES=${FIN_RES:-$P/results}
if [ $MODE = full ]; then
  FILES(){ for s in s01 s23; do for h in a b; do echo -n "$ACC/pu_$1$s$h.jsonl,"; done; done | sed 's/,$//'; }
  FIN_ITEMS=items/e137_math240.json; FIN_D=$(FILES D93); FIN_G=$(FILES G93); FIN_DARGS="K3 DK93 20004192"; FIN_GARGS="K3 JG20 19998304"; FIN_NSEEDS=4; FIN_ARENA=$ET/arena.json; FIN_OUT=$ET/final; FIN_LOCAL=$RES
  # launch_3 issue 3: invalidate any previous completion marker before the first fallible step and check the removal
  rm -f $RES/finalize.done; [ -e $RES/finalize.done ] && { echo "cannot remove stale finalize.done"; exit 14; }
  $SC ${FIN_ARENA_SRC:-$P/results/smoke/arena.json} gs02-gs15:$FIN_ARENA || exit 6
fi
mkdir -p $FIN_LOCAL
$SSHC "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; mkdir -p $FIN_OUT; rm -f $FIN_OUT/verdict_record.json $FIN_OUT/per_unit.jsonl; for f in \$(echo $FIN_D,$FIN_G | tr , \" \") $FIN_ARENA; do test -s \$f || { echo missing \$f; exit 4; }; done; python $E/code/analyze137.py --items $FIN_ITEMS --d $FIN_D --g $FIN_G --dargs \"$FIN_DARGS\" --gargs \"$FIN_GARGS\" --arena $FIN_ARENA --reservation /SSD/actquant_rloop/E-0128/code125/reservation.json --nseeds $FIN_NSEEDS --devd acc12/pu_D93.jsonl,acc12/pu_D93r.jsonl --devg acc12/pu_G93.jsonl,acc12/pu_G93r.jsonl --out $FIN_OUT/verdict_record.json --perunit $FIN_OUT/per_unit.jsonl > $FIN_OUT/analyze.out'" || exit 4
$SC "gs02-gs15:$FIN_OUT/verdict_record.json" "gs02-gs15:$FIN_OUT/per_unit.jsonl" $FIN_LOCAL/ || exit 7
V=$(python3 -c "import json,sys; print(json.load(open('$FIN_LOCAL/verdict_record.json'))['verdict'])") || exit 7
echo "verdict: $V"
if [ $MODE = full ]; then
  # every artifact copy / generator step is checked; finalize.done is written only after all required outputs exist (launch_2 issue 3). FIN_FORCE_FAIL=copy|gen|outcopy forces one failure (decision case o).
  rm -f $RES/finalize.done
  mkdir -p $RES/raw || exit 10
  $SC "gs02-gs15:$ET/jobs137_gs15.jsonl" $RES/ || exit 10
  for t in D93 G93; do for s in s01 s23; do for h in a b; do
    src="gs02-gs15:$X/$ACC/pu_$t$s$h.jsonl"; [ "$FIN_FORCE_FAIL" = copy ] && src="gs02-gs15:$X/$ACC/NOPE_$t$s$h.jsonl"
    $SC "$src" $RES/raw/ || { echo "raw-row copy failed: $t$s$h"; exit 10; }
  done; done; done
  GEN="python $E/code/outputs137.py $ET/outputs.jsonl $ACC \$(for t in D93 G93; do for s in s01 s23; do for h in a b; do echo -n \"\$t\$s\$h \"; done; done; done)"; [ "$FIN_FORCE_FAIL" = gen ] && GEN="false"
  $SSHC "docker exec aqrl_main bash -c 'set -e; source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; $GEN'" || { echo "outputs generator failed"; exit 11; }
  OSRC="gs02-gs15:$ET/outputs.jsonl"; [ "$FIN_FORCE_FAIL" = outcopy ] && OSRC="gs02-gs15:$ET/NOPE_outputs.jsonl"
  $SC "$OSRC" $RES/outputs.jsonl || { echo "outputs copy failed"; exit 12; }
  echo "full pm files (gen_ids, text): gs15 $X/acc137/*_pm.jsonl" > $RES/outputs_pointer.txt || exit 12
  [ "$V" = incomplete ] && { echo "verdict incomplete: no finalize.done"; exit 5; }   # (launch_4 issue 5: also when no complete pair exists and per_unit.jsonl is empty)
  for f in $RES/per_unit.jsonl $RES/verdict_record.json $RES/outputs.jsonl $RES/jobs137_gs15.jsonl; do [ -s $f ] || { echo "required output missing: $f"; exit 13; }; done
  [ "$(ls $RES/raw/pu_*.jsonl | wc -l)" = 8 ] || { echo "raw rows != 8"; exit 13; }
  [ "$V" = incomplete ] && { echo "verdict incomplete: no finalize.done"; exit 5; }
  echo "E-0137-w* via jobs137_gs15.jsonl; tags: D93/G93 x s01/s23 x a/b; verdict $V" > $RES/finalize.done || exit 13
else
  [ "$V" = incomplete ] && exit 5
fi
exit 0
