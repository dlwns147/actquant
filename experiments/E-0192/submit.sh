#!/bin/bash
# submit.sh: what is still missing of steps 2 and 2b, in order, up to 8 aqrl_ jobs on the queue
cd /login2-data/leesangjun/SJ/actquant/rloop; O=experiments/E-0191/calls; W=/SSD/actquant_rloop/work/rloop/experiments
go() { # name hours done-file note cmd
  [ -f $3 ] && return; q=$(squeue -h -u $USER -o %j); grep -q "$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0192 --gpus 1 --hours $2 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $1 "$5" 2>&1 | tail -1; for i in 1 2 3 4 5 6 7 8; do squeue -h -u $USER -o %j | grep -q "$1$" && break; sleep 2; done; }
# step 4
go u_law_W5S_u2 0.3 $O/law_out/W5S_u2.jsonl.gain.npz "step 4: law of one write with the second-pass constants W5S_u2" "bash $W/E-0191/code/run191c17.sh law W5S_u2"
go u_law_HX1017_u2 0.3 $O/law_out/HX1017_u2.jsonl.gain.npz "step 4: law of one write with the second-pass constants HX1017_u2" "bash $W/E-0191/code/run191c17.sh law HX1017_u2"
for x in W5S HX1017; do for k in 0 1; do go u_free_${x}_u2_$k 0.8 $O/c_out/${x}_u2_$k.jsonl.info.json "step 4 free ${x}_u2 (2-bit overshoot removed) seed set $k" "bash $W/E-0191/code/run191c17.sh free ${x}_u2 $k"; done; done
F=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f
for k in 0 1; do go u_LHU_$k 0.8 $F/fLHU_$k.jsonl.info.json "step 4: exact model with the residual law of HX1017_ou, no noise, seed set $k" "bash $W/E-0191/code/run191u.sh fLHU_$k:LHU:HX1017"; done
go u_law_W5S_uc 0.3 $O/law_out/W5S_uc.jsonl.gain.npz "step 4: law of one write with only the entering write enlarged, W5S_uc" "bash $W/E-0191/code/run191c17.sh law W5S_uc"
for x in W5S HX1017; do for k in 0 1; do go u_free_${x}_ou_$k 0.8 $O/c_out/${x}_ou_$k.jsonl.info.json "step 2 free ${x}_ou seed set $k" "bash $W/E-0191/code/run191c17.sh free ${x}_ou $k"; done; done
go u_s1 0.7 $O/px_out/pc_W5S_ue.jsonl.info.json "step 2b: kernel check, then scalar decay only (ud), erasure only (ue), forced text" "bash $W/E-0192/code/run192s.sh ktest ud ue"
go u_s2 0.6 $O/px_out/pc_W5S_uc.jsonl.info.json "step 2b: whole decay change (ub), entering write (uc), forced text" "bash $W/E-0192/code/run192s.sh ub uc"
go u_p1 0.5 $O/px_out/py_W5S_ou.jsonl.info.json "step 2c: W5S_ou free from the step 20 prefixes" "bash $W/E-0192/code/run192p.sh W5S_ou W5S"
for k in 0 1; do go u_free_DB7_u1_$k 0.8 $O/c_out/DB7_u1_$k.jsonl.info.json "step 2 free DB7_u1 seed set $k" "bash $W/E-0191/code/run191c17.sh free DB7_u1 $k"; done
# step 4b
go u_law_W5S_c2 0.3 $O/law_out/W5S_c2.jsonl.gain.npz "step 4b: law of one write, entering write alone with clean constants W5S_c2" "bash $W/E-0191/code/run191c17.sh law W5S_c2"
go u_p2 0.5 $O/px_out/py_W5S_c2.jsonl.info.json "step 4b: W5S_c2 free from the step 20 prefixes" "bash $W/E-0192/code/run192p.sh W5S_c2 W5S"
# step 5
for y in LDa:HX1017 LHa:HX1017 LDb:HX1017; do IFS=: read -r a p <<< "$y"; for k in 0 1; do go u_${a}_$k 0.8 $F/f${a}_$k.jsonl.info.json "step 5: exact model with one part of the law ($a), no noise, seed set $k" "bash $W/E-0191/code/run191u.sh f${a}_$k:$a:$p"; done; done
# step 4c, 5b
go u_p3 0.5 $O/px_out/py_W5S_u2.jsonl.info.json "step 4c: W5S_u2 free from the step 20 prefixes" "bash $W/E-0192/code/run192p.sh W5S_u2 W5S"
for k in 0 1; do go u_LUa_$k 0.8 $F/fLUa_$k.jsonl.info.json "step 5b: exact model with only LHU's own a, seed set $k" "bash $W/E-0191/code/run191u.sh fLUa_$k:LUa:HX1017"; done
# step 6
for a in DB7N8 DB7H8; do for k in 0 1; do go u_${a}_$k 0.8 $O/c_out/${a}_$k.jsonl.info.json "step 6: DB7 weak update cured, one class of heads near exact ($a), seed set $k" "bash $W/E-0192/code/run192q.sh $a $k"; done; done
# step 7
for k in 0 1; do go u_LU2_$k 0.8 $F/fLU2_$k.jsonl.info.json "step 7: exact model with only the mean law of DB7_u1's two-bit heads, seed set $k" "bash $W/E-0191/code/run191u.sh fLU2_$k:LU2:HX1017"; done
