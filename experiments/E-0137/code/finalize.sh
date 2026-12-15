#!/bin/bash
# E-0137 finalize = the production path that issues the registered verdict (prereg "Verdict of record": analyze137.py -> results/verdict_record.json; scripts/score.py has no predictions block).
# Run from the rloop root after all 8 stage-1 jobs ended. Default mode (FIN_MODE=full): pulls pu_*.jsonl from gs15, runs analyze137.py on gs15 (aqrl_main) with the packed arena file (results/smoke/arena.json, measured by arena137.py), writes results/{per_unit.jsonl,
# verdict_record.json,outputs.jsonl,finalize.done}. Exit codes: 4 = an input file is missing (no verdict), 5 = verdict 'incomplete' (verdict_record written, no finalize.done), 0 otherwise.
# FIN_MODE=case|ref (decision_cases.py / smoke reference contrast): same analysis step on other inputs; env FIN_ITEMS FIN_D FIN_G (comma lists relative to gs15 E-0132) FIN_DARGS FIN_GARGS FIN_NSEEDS FIN_ARENA (gs15 path) FIN_OUT (gs15 dir) FIN_LOCAL (local dir).
P=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0137; CF=/login2-data/leesangjun/.ssh/origin.conf; SSHC="ssh -n -F $CF gs02-gs15"; SC="scp -q -o ControlMaster=no -o ControlPath=none -F $CF"; X=/SSD/actquant_rloop/E-0132; E=/SSD/actquant_rloop/E-0137
MODE=${FIN_MODE:-full}
if [ $MODE = full ]; then
  FILES(){ for s in s01 s23; do for h in a b; do echo -n "acc137/pu_$1$s$h.jsonl,"; done; done | sed 's/,$//'; }
  FIN_ITEMS=items/e137_math240.json; FIN_D=$(FILES D93); FIN_G=$(FILES G93); FIN_DARGS="K3 DK93 20004192"; FIN_GARGS="K3 JG20 19998304"; FIN_NSEEDS=4; FIN_ARENA=$E/arena.json; FIN_OUT=$E/final; FIN_LOCAL=$P/results
  $SC $P/results/smoke/arena.json gs02-gs15:$FIN_ARENA || exit 6
fi
mkdir -p $FIN_LOCAL
$SSHC "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; mkdir -p $FIN_OUT; for f in \$(echo $FIN_D,$FIN_G | tr , \" \") $FIN_ARENA; do test -s \$f || { echo missing \$f; exit 4; }; done; python $E/code/analyze137.py --items $FIN_ITEMS --d $FIN_D --g $FIN_G --dargs \"$FIN_DARGS\" --gargs \"$FIN_GARGS\" --arena $FIN_ARENA --reservation /SSD/actquant_rloop/E-0128/code125/reservation.json --nseeds $FIN_NSEEDS --devd acc12/pu_D93.jsonl,acc12/pu_D93r.jsonl --devg acc12/pu_G93.jsonl,acc12/pu_G93r.jsonl --out $FIN_OUT/verdict_record.json --perunit $FIN_OUT/per_unit.jsonl > $FIN_OUT/analyze.out'" || exit 4
$SC "gs02-gs15:$FIN_OUT/verdict_record.json" "gs02-gs15:$FIN_OUT/per_unit.jsonl" $FIN_LOCAL/ || exit 7
V=$(python3 -c "import json,sys; print(json.load(open('$FIN_LOCAL/verdict_record.json'))['verdict'])")
echo "verdict: $V"
if [ $MODE = full ]; then
  mkdir -p $P/results/raw; $SC "gs02-gs15:$E/jobs137_gs15.jsonl" $P/results/
  for t in D93 G93; do for s in s01 s23; do for h in a b; do $SC "gs02-gs15:$X/acc137/pu_$t$s$h.jsonl" $P/results/raw/; done; done; done
  $SSHC "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0128/code125/env128a.sh; cd $X; python $E/code/outputs137.py $E/outputs.jsonl acc137 \$(for t in D93 G93; do for s in s01 s23; do for h in a b; do echo -n \"\$t\$s\$h \"; done; done; done)'"
  $SC "gs02-gs15:$E/outputs.jsonl" $P/results/outputs.jsonl
  echo "full pm files (gen_ids, text): gs15 $X/acc137/*_pm.jsonl" > $P/results/outputs_pointer.txt
  [ "$V" = incomplete ] && { echo "verdict incomplete: no finalize.done"; exit 5; }
  echo "E-0137-w* via jobs137_gs15.jsonl; tags: D93/G93 x s01/s23 x a/b; verdict $V" > $P/results/finalize.done
else
  [ "$V" = incomplete ] && exit 5
fi
exit 0
