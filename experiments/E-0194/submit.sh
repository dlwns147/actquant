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
gr() { r=0; for x in $3; do [ -f $F/$x.jsonl.info.json ] || r=1; done; [ $r = 0 ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "$1$" <<< "$q" && return; r=0; for x in $3; do [ -f $F/$x.jsonl.info.json ] || r=1; done; [ $r = 0 ] && return; [ $(grep -c aqrl_ <<< "$q") -ge 8 ] && { echo "full, $1 waits"; return; }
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
for c in 0 1; do gr w_s$c 0.5 s_$c "step 6d: the 22 heads lose only content of one source, texts part $c" "bash $W/E-0194/code/run194s.sh s_$c L22"; done
for k in 0a 0b 1a 1b; do gr w_S77_$k 0.5 fS77_$k "step 7: exact, the 77 slowest heads lose old content (rule of 2612.29580), seed set $k" "bash $W/E-0191/code/run191u.sh fS77_$k:S77:HX1017"; done
gr w_pS77 0.7 "p_long_S77 p_short_S77" "step 7: exact's texts replayed token by token, the 77 slowest heads" "bash $W/E-0194/code/run194p.sh S77"
for a in T1 T21; do for k in 0a 0b 1a 1b; do gr w_${a}_$k 0.5 f${a}_$k "step 8: exact, only head (17,28) loses old content (T1) or the other 21 (T21): $a, seed set $k" "bash $W/E-0191/code/run191u.sh f${a}_$k:$a:HX1017"; done; done
for a in D1; do for k in 0a 0b 1a 1b; do gr w_${a}_$k 0.5 f${a}_$k "step 8b: real codec, head (17,28) alone changed (D1 = DB7 with HX1017's 2 bit there, H1 = HX1017 with DB7's 3 bit there): $a, seed set $k" "bash $W/E-0194/code/run194d.sh $a $k"; done; done
Y=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194
gx() { [ -f $Y/$2 ] && return; PT=${6:-L40S}; q=$(squeue -h -u $USER -p $PT -o %j); grep -q "$1$" <<< "$q" && return; [ -f $Y/$2 ] && return; [ $(grep -c aqrl_ <<< "$q") -ge 4 ] && { echo "$PT full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours $3 --note "$4" -- env PART=$PT EXCL=n95,n119 QOS=$([ $PT = L40S ] && echo normal || echo add_hpgpu) bash experiments/E-0194/code/sjobcmd194h.sh $1 "$5" </dev/null 2>&1 | tail -2; sleep 2; }
Z=q_0,q_1,q_2,q_3
# first form, judged on 8 texts: 20-30 times too large: for k in 0 1 2 3; do gx w_g9q$k g9_q$k.npz 0.5 "step 9a: close-hazard gradient of all heads, the 32 texts of 6c, part $k" "bash $W/E-0194/code/run194g.sh g9_q$k $Z none $((8*k)) $((8*k+8)) 4" A100-80GB; done
gx w_p17 p10_1728.npz 0.4 "step 10: old part of the readout of (17,28) rotated or taken from another text" "bash $W/E-0194/code/run194k.sh p10_1728 $Z none 17.28 0 32 4"
gx w_p18 p10_1818.npz 0.4 "step 10: same for (18,18)" "bash $W/E-0194/code/run194k.sh p10_1818 $Z none 18.18 0 32 4"
gx w_p10 p10_1012.npz 0.4 "step 10: same for (10,12)" "bash $W/E-0194/code/run194k.sh p10_1012 $Z none 10.12 0 32 4"
gx w_pall p10_all.npz 0.4 "step 10: same for all 22" "bash $W/E-0194/code/run194k.sh p10_all $Z none all22 0 32 4"
gx w_d17 dump/d1728.done 0.3 "step 11: what (17,28) reads: keys, values, readout and gradient on the 32 texts" "bash $W/E-0194/code/run194u.sh d1728 $Z none 17 28 0 32 4" A100-80GB
for k in 0 1 2 3; do gx w_t9q$k t9_q$k.npz 0.6 "step 9, second form: effect of real write laws of every head on the closing, the 32 texts, part $k" "bash $W/E-0194/code/run194t.sh t9_q$k $Z none $((8*k)) $((8*k+8)) 4" A100-80GB; done
gx w_o17 p11_1728.npz 0.4 "step 11b: (17,28) loses only what came from the opening of the thinking, or all but it" "SRC=1 bash $W/E-0194/code/run194k.sh p11_1728 $Z none 17.28 0 32 3"
gx w_oall p11_all.npz 0.5 "step 11b: same for all 22 heads" "SRC=1 bash $W/E-0194/code/run194k.sh p11_all $Z none all22 0 32 3"
# replaced after partner p6: for a in L22 S77; do for k in 0 1; do gx w_x${a}$k p12_${a}_$k.npz 0.6 "step 12: text of $a read by the exact and the $a state, part $k" "CFN=$a SRC=2 bash $W/E-0194/code/run194k.sh p12_${a}_$k x_$a x all22 $((80*k)) $((80*k+80)) 8" H200; done; done
for a in EX:ZERO T1:T1 L22:L22 S77:S77; do gr w_k${a%:*} 0.4 k_${a%:*} "step 13: exact's prefix up to a stated answer, continued freely, arm ${a%:*}" "bash $W/E-0191/code/run191u.sh k_$a:HX1017"; done
for a in L22 S77; do for w in pre post; do gr w_v${a}$w 0.4 v_${a}_$w "step 13b: same prefix, law $a only before or only after the stated answer: $w" "bash $W/E-0194/code/run194v2.sh v_${a}_$w $a $w"; done; done
for a in U1 U21 U76; do for k in 0a 0b 1a 1b; do gr w_${a}_$k 0.5 f${a}_$k "step 14: exact, only head (10,12) forgets (U1), the 22 without it (U21), the 77 without it (U76): $a, seed set $k" "bash $W/E-0191/code/run191u.sh f${a}_$k:$a:HX1017"; done; done
for k in 0 1 2 3 4 5; do gx w_r9q$k r9_q$k.npz 0.6 "step 9e: effect of the write laws of every head on the closing, 48 random texts, part $k" "LAWS='HX1017 DB7 W5S HG7' bash $W/E-0194/code/run194t.sh r9_q$k r48 - $((8*k)) $((8*k+8)) 2" $([ $((k%2)) = 0 ] && echo A100-80GB || echo L40S); done
for a in L22 S77; do for k in 0 1; do gx w_xb${a}$k p12b_${a}_$k.npz 0.5 "step 12, second form: text of $a read by the exact and the $a state, own close included, part $k" "CFN=$a SRC=2 bash $W/E-0194/code/run194kb.sh p12b_${a}_$k x_$a x all22 $((80*k)) $((80*k+80)) 4"; gx w_xe${a}$k p12b_EX${a}_$k.npz 0.5 "step 12, second form: exact's text read by the exact and the $a state, part $k" "CFN=$a SRC=2 bash $W/E-0194/code/run194kb.sh p12b_EX${a}_$k p_long - all22 $((80*k)) $((80*k+80)) 4"; done; done
for k in 0a 0b 1a 1b; do for a in C9 D9; do [ -f $Y/$a.pt ] && gr w_${a}_$k 0.5 f${a}_$k "step 9f: unseen equal-byte plan, real codec, brake heads forget (C9) or keep (D9), all else matched: $a, seed set $k" "bash $W/E-0194/code/run194d.sh $a $k"; done; done
for k in 0a 0b 1a 1b; do for a in A9 B9; do [ -f $Y/$a.pt ] && gr w_${a}_$k 0.5 f${a}_$k "step 9d: unseen equal-byte plan, real codec (A9 = our summed effect, B9 = slowest heads forget): $a, seed set $k" "bash $W/E-0194/code/run194d.sh $a $k"; done; done
