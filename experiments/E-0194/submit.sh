#!/bin/bash
# submit.sh: what is still missing of steps 1-3, up to 8 aqrl_ jobs on the queue
cd /login2-data/leesangjun/SJ/actquant/rloop; F=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f; W=/SSD/actquant_rloop/work/rloop/experiments
go() { [ -f $F/$3.jsonl.info.json ] && return; q=$(squeue -h -u $USER -o %j); grep -q "$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours $2 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $1 "bash $W/E-0191/code/run191u.sh $3:$5:HX1017" </dev/null 2>&1 | tail -2; for i in 1 2 3 4 5; do squeue -h -u $USER -o %j | grep -q "$1$" && break; sleep 1; done; }
G=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193/out
gb() { [ -f $G/b_$1.jsonl.info.json ] && return; q=$(squeue -h -u $USER -o %j); grep -q "w_b$1$" <<< "$q" && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, w_b$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.4 --note "step 1b: answer box opened at once after the forced close, $1" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh w_b$1 "bash $W/E-0194/code/run194b.sh $1" </dev/null 2>&1 | tail -2; sleep 3; }
gb F3; gb RSR
go w_gEX 0.5 g_EX "step 1: exact maths texts forced to close at 14,336" ZERO
go w_gLUa 0.5 g_LUa "step 1: LUa maths texts forced to close at 14,336" LUa
for k in 0 1; do go w_LDp_$k 0.8 fLDp_$k "step 2: exact + DB7's old-content loss with its own 84 heads protected, seed set $k" LDp; go w_LDo_$k 0.8 fLDo_$k "step 2: exact + DB7's old-content loss on its own 84 heads, seed set $k" LDo; done
for k in 0 1; do go w_LP$k 0.8 fLP${k}_$k "step 3: LUa's losses permuted among like heads in a layer, seed set $k" LP$k; done
