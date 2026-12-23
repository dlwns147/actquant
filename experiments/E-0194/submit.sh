#!/bin/bash
# submit.sh: what is still missing of steps 1-3, up to 8 aqrl_ jobs on the queue
cd /login2-data/leesangjun/SJ/actquant/rloop; F=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f; W=/SSD/actquant_rloop/work/rloop/experiments
go() { [ -f $F/$3.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours $2 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh $1 "bash $W/E-0191/code/run191u.sh $3:$5:HX1017" </dev/null 2>&1 | tail -2; for i in 1 2 3 4 5; do squeue -h -u $USER -o %j | grep -q "$1$" && break; sleep 1; done; }
G=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193/out
gb() { [ -f $G/b_$1.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "w_b$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, w_b$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.4 --note "step 1b: answer box opened at once after the forced close, $1" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh w_b$1 "bash $W/E-0194/code/run194b.sh $1" </dev/null 2>&1 | tail -2; sleep 3; }
gb F3; gb RSR
for k in 0 1; do go w_L3_$k 0.8 fL3_$k "step 5: exact, only three heads lose old content, seed set $k" L3; done
gr() { r=0; for x in $3; do [ -f $F/$x.jsonl.info.json ] || r=1; done; [ $r = 0 ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours $2 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh $1 "$5" </dev/null 2>&1 | tail -2; sleep 3; }
for k in 0a 0b 1a 1b; do gr w_L22_$k 0.5 fL22_$k "step 6a: exact, only HX1017's own 22 heads lose old content, seed set $k (100 prompts)" "bash $W/E-0191/code/run191u.sh fL22_$k:L22:HX1017"; done
for a in ZERO L22; do gr w_p$a 0.7 "p_long_$a p_short_$a" "step 6b: exact's texts replayed token by token, law $a" "bash $W/E-0194/code/run194p.sh $a"; done
go w_gEX 0.5 g_EX "step 1: exact maths texts forced to close at 14,336" ZERO
go w_gLUa 0.5 g_LUa "step 1: LUa maths texts forced to close at 14,336" LUa
go w_gbEX 0.5 gb_EX "step 1c: exact, forced close and answer box opened at once" ZERO
go w_gbLUa 0.5 gb_LUa "step 1c: LUa, forced close and answer box opened at once" LUa
for k in 0 1; do go w_LDp_$k 0.8 fLDp_$k "step 2: exact + DB7's old-content loss with its own 84 heads protected, seed set $k" LDp; go w_LDo_$k 0.8 fLDo_$k "step 2: exact + DB7's old-content loss on its own 84 heads, seed set $k" LDo; done
for k in 0 1; do go w_LP$k 0.8 fLP${k}_$k "step 3: LUa's losses permuted among like heads in a layer, seed set $k" LP$k; done
gh() { m=; for c in $2; do [ -f $G/h_$1_$c.jsonl.info.json ] || m="$m $1_$c"; done; [ -z "$m" ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "w_h$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, w_h$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.8 --note "step 1d: answer in hand at 0-14,336 tokens, $1" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh w_h$1 "bash $W/E-0194/code/run194h.sh$m" </dev/null 2>&1 | tail -2; sleep 3; }
gh DBR "hi x 0 1 2 3"; gh RSR "hi x 0 1 2"; gh F3 "hi x 0 1 2 3"
Q=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/calls/c_out
gq() { [ -f $Q/$1_$2.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "w_$1_$2$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, w_$1_$2 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.8 --note "step 4a: cured DB7, one class of its two-bit heads near exact ($1), seed set $2" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh w_$1_$2 "bash $W/E-0192/code/run192q.sh $1 $2" </dev/null 2>&1 | tail -2; sleep 3; }
gl() { [ -f $Q/$1_$2.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p L40S -o %j); grep -q "w_$1_$2$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 4 ] && { echo "L40S full, w_$1_$2 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.6 --note "step 4a: $1 seed set 1, half of the prompts ($2), on the L40S pool" -- env PART=L40S EXCL=n95 bash experiments/E-0194/code/sjobcmd194.sh w_$1_$2 "bash $W/E-0192/code/run192q.sh $1 $2" </dev/null 2>&1 | tail -2; sleep 3; }
for k in 0 1; do gq DB7N84 $k; go w_LDf_$k 0.8 fLDf_$k "step 4b: DB7's losses with HX1017's own 22 heads, seed set $k" LDf; go w_LHf_$k 0.8 fLHf_$k "step 4b: HX1017's losses without its own 22 heads, seed set $k" LHf; done
gq DB7N407 0; gl DB7N407 1a; gl DB7N407 1b
gg() { [ -f $F/$1.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p L40S -o %j); grep -q "w_$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 4 ] && { echo "L40S full, w_$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.5 --note "$3" -- env PART=L40S EXCL=n95 bash experiments/E-0194/code/sjobcmd194.sh w_$1 "bash $W/E-0194/code/run194q.sh $1 $2" </dev/null 2>&1 | tail -2; sleep 3; }
for c in 0 1 2 3; do gg q_$c L22 "step 6c: same text under each of the 22 heads alone, texts $c mod 4"; done
