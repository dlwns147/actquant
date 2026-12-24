#!/bin/bash
# submit.sh: what is still missing of steps 1-3, up to 8 aqrl_ jobs on the queue
cd /login2-data/leesangjun/SJ/actquant/rloop; F=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f; W=/SSD/actquant_rloop/work/rloop/experiments
go() { [ -f $F/$3.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "$1$" <<< "$q" && return; false && { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours $2 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh $1 "bash $W/E-0191/code/run191u.sh $3:$5:HX1017" </dev/null 2>&1 | tail -2; for i in 1 2 3 4 5; do squeue -h -u $USER -o %j | grep -q "$1$" && break; sleep 1; done; }
G=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193/out
gb() { [ -f $G/b_$1.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "w_b$1$" <<< "$q" && return; false && { echo "full, w_b$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.4 --note "step 1b: answer box opened at once after the forced close, $1" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh w_b$1 "bash $W/E-0194/code/run194b.sh $1" </dev/null 2>&1 | tail -2; sleep 3; }
gb F3; gb RSR
for k in 0 1; do go w_L3_$k 0.8 fL3_$k "step 5: exact, only three heads lose old content, seed set $k" L3; done
gr() { r=0; for x in $3; do [ -f $F/$x.jsonl.info.json ] || r=1; done; [ $r = 0 ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "$1$" <<< "$q" && return; r=0; for x in $3; do [ -f $F/$x.jsonl.info.json ] || r=1; done; [ $r = 0 ] && return; false && { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours $2 --note "$4" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh $1 "$5" </dev/null 2>&1 | tail -2; sleep 3; }
for k in 0a 0b 1a 1b; do gr w_L22_$k 0.5 fL22_$k "step 6a: exact, only HX1017's own 22 heads lose old content, seed set $k (100 prompts)" "bash $W/E-0191/code/run191u.sh fL22_$k:L22:HX1017"; done
for a in ZERO L22; do gr w_p$a 0.7 "p_long_$a p_short_$a" "step 6b: exact's texts replayed token by token, law $a" "bash $W/E-0194/code/run194p.sh $a"; done
go w_gEX 0.5 g_EX "step 1: exact maths texts forced to close at 14,336" ZERO
go w_gLUa 0.5 g_LUa "step 1: LUa maths texts forced to close at 14,336" LUa
go w_gbEX 0.5 gb_EX "step 1c: exact, forced close and answer box opened at once" ZERO
go w_gbLUa 0.5 gb_LUa "step 1c: LUa, forced close and answer box opened at once" LUa
for k in 0 1; do go w_LDp_$k 0.8 fLDp_$k "step 2: exact + DB7's old-content loss with its own 84 heads protected, seed set $k" LDp; go w_LDo_$k 0.8 fLDo_$k "step 2: exact + DB7's old-content loss on its own 84 heads, seed set $k" LDo; done
for k in 0 1; do go w_LP$k 0.8 fLP${k}_$k "step 3: LUa's losses permuted among like heads in a layer, seed set $k" LP$k; done
gh() { m=; for c in $2; do [ -f $G/h_$1_$c.jsonl.info.json ] || m="$m $1_$c"; done; [ -z "$m" ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "w_h$1$" <<< "$q" && return; false && { echo "full, w_h$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.8 --note "step 1d: answer in hand at 0-14,336 tokens, $1" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh w_h$1 "bash $W/E-0194/code/run194h.sh$m" </dev/null 2>&1 | tail -2; sleep 3; }
gh DBR "hi x 0 1 2 3"; gh RSR "hi x 0 1 2"; gh F3 "hi x 0 1 2 3"
Q=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/calls/c_out
gq() { [ -f $Q/$1_$2.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p RTXPro6000 -o %j); grep -q "w_$1_$2$" <<< "$q" && return; false && { echo "full, w_$1_$2 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.8 --note "step 4a: cured DB7, one class of its two-bit heads near exact ($1), seed set $2" -- env PART=RTXPro6000 bash experiments/E-0194/code/sjobcmd194.sh w_$1_$2 "bash $W/E-0192/code/run192q.sh $1 $2" </dev/null 2>&1 | tail -2; sleep 3; }
gl() { [ -f $Q/$1_$2.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p L40S -o %j); grep -q "w_$1_$2$" <<< "$q" && return; false && { echo "L40S full, w_$1_$2 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.6 --note "step 4a: $1 seed set 1, half of the prompts ($2), on the L40S pool" -- env PART=L40S EXCL=n95 bash experiments/E-0194/code/sjobcmd194.sh w_$1_$2 "bash $W/E-0192/code/run192q.sh $1 $2" </dev/null 2>&1 | tail -2; sleep 3; }
for k in 0 1; do gq DB7N84 $k; go w_LDf_$k 0.8 fLDf_$k "step 4b: DB7's losses with HX1017's own 22 heads, seed set $k" LDf; go w_LHf_$k 0.8 fLHf_$k "step 4b: HX1017's losses without its own 22 heads, seed set $k" LHf; done
gq DB7N407 0; gl DB7N407 1a; gl DB7N407 1b
gg() { [ -f $F/$1.jsonl.info.json ] && return; q=$(squeue -h -u $USER -p L40S -o %j); grep -q "w_$1$" <<< "$q" && return; false && { echo "L40S full, w_$1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.5 --note "$3" -- env PART=L40S EXCL=n95 bash experiments/E-0194/code/sjobcmd194.sh w_$1 "bash $W/E-0194/code/run194q.sh $1 $2" </dev/null 2>&1 | tail -2; sleep 3; }
for c in 0 1 2 3; do gg q_$c L22 "step 6c: same text under each of the 22 heads alone, texts $c mod 4"; done
for c in 0 1; do gr w_s$c 0.5 s_$c "step 6d: the 22 heads lose only content of one source, texts part $c" "bash $W/E-0194/code/run194s.sh s_$c L22"; done
for k in 0a 0b 1a 1b; do gr w_S77_$k 0.5 fS77_$k "step 7: exact, the 77 slowest heads lose old content (rule of 2612.29580), seed set $k" "bash $W/E-0191/code/run191u.sh fS77_$k:S77:HX1017"; done
gr w_pS77 0.7 "p_long_S77 p_short_S77" "step 7: exact's texts replayed token by token, the 77 slowest heads" "bash $W/E-0194/code/run194p.sh S77"
for a in T1 T21; do for k in 0a 0b 1a 1b; do gr w_${a}_$k 0.5 f${a}_$k "step 8: exact, only head (17,28) loses old content (T1) or the other 21 (T21): $a, seed set $k" "bash $W/E-0191/code/run191u.sh f${a}_$k:$a:HX1017"; done; done
for a in D1; do for k in 0a 0b 1a 1b; do gr w_${a}_$k 0.5 f${a}_$k "step 8b: real codec, head (17,28) alone changed (D1 = DB7 with HX1017's 2 bit there, H1 = HX1017 with DB7's 3 bit there): $a, seed set $k" "bash $W/E-0194/code/run194d.sh $a $k"; done; done
Y=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194
gx() { [ -f $Y/$2 ] && return; PT=${6:-L40S}; q=$(squeue -h -u $USER -p $PT -o %j); grep -q "$1$" <<< "$q" && return; [ -f $Y/$2 ] && return; false && { echo "$PT full, $1 waits"; return; }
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
for k in 0a 0b 1a 1b; do go w_LC9_$k 0.4 fLC9_$k "step 18: exact state + the full mean write law of C9, no rounding noise, seed set $k" LC9; done
for a in DB7 HX; do gr w_kR$a 0.6 kR_$a "step 16: same prefix, real codec, unchanged widths, $a" "bash $W/E-0194/code/run194x.sh $a"; done
slot() { PT=RTXPro6000,L40S; QO=normal; EX=n95; return 0; }   # no cap (user 12-24); Slurm takes the first free GPU of both pools. Never A100: its Triton has no fp8e4nv and the generation engine compiles it in every arm (r218-r227 died). H200 jobs waited long 12-24
gz() { [ -f $F/$2.jsonl.info.json ] && return; squeue -h -u $USER -o %j | grep -q "$1$" && return; [ -f $F/$2.jsonl.info.json ] && return; slot ${5:-} || { echo "full, $1 waits"; return; }
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.4 --elsewhere "gs14 fully used by another user's container" --note "$3" -- env PART=$PT QOS=$QO EXCL=$EX bash experiments/E-0194/code/sjobcmd194b.sh $1 "$4" </dev/null 2>&1 | tail -1; for i in 1 2 3 4 5; do squeue -h -u $USER -o %j | grep -q "$1$" && break; sleep 1; done; }
for k in 0a 0b 1a 1b; do gz w_LC9a_$k fLC9a_$k "step 19: exact state + only the forgetting of C9 (no weakened writes, no noise), seed set $k" "bash $W/E-0191/code/run191u.sh fLC9a_$k:LC9a:HX1017"; done
for k in 0a 0b 1a 1b; do gz w_C9u_$k fC9u_$k "step 21: real codec, C9 widths unchanged, weak writes compensated, seed set $k" "bash $W/E-0194/code/run194c.sh $k" fp8; done
for k in 0a 0b 1a 1b; do gz w_D22_$k fD22_$k "step 20: real codec, DB7 widths unchanged + forgetting in the 22 heads, free run, seed set $k" "bash $W/E-0194/code/run194xf.sh $k" fp8; done
for k in 0a 0b 1a 1b; do gz w_D22c_$k fD22c_$k "step 20 control: real codec, DB7 widths + the same forgetting in 22 other heads, free run, seed set $k" "bash $W/E-0194/code/run194xg.sh D22c_$k" fp8; done
for a in LH LC9; do gz w_pl$a p_long_$a "step 19b: exact's maths texts replayed under the full mean law $a" "bash $W/E-0194/code/run194p.sh $a"; done
gy() { r=0; [ -f $F/$1.jsonl.info.json ] && return; for PT in RTXPro6000 L40S; do q=$(squeue -h -u $USER -o %j); grep -q "w_$1$" <<< "$q" && return; [ -f $F/$1.jsonl.info.json ] && return; m=99; [ $(squeue -h -u $USER -p $PT -o %j | grep -c aqrl_) -ge $m ] && continue
  python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.5 --elsewhere "gs14 fully used by another user's container" --note "step 17: presence penalty / original weights: $1" -- env PART=$PT EXCL=$([ $PT = L40S ] && echo n95) bash experiments/E-0194/code/sjobcmd194.sh w_$1 "bash $W/E-0194/code/run194y.sh $2" </dev/null 2>&1 | tail -1; for i in 1 2 3 4 5; do squeue -h -u $USER -o %j | grep -q "w_$1$" && break; sleep 1; done; return; done; echo "full, $1 waits"; }
for k in 0a 0b; do gy y_w16_EX_0_$k w16:EX:0:$k; gy y_w4_HX_1.5_$k w4:HX:1.5:$k; gy y_w4_DB_1.5_$k w4:DB:1.5:$k; gy y_w4_EX_1.5_$k w4:EX:1.5:$k; gy y_w16_EX_1.5_$k w16:EX:1.5:$k; done
for k in 1a 1b; do for a in HX DB EX; do gz w_y_w4_${a}_1.5_$k y_w4_${a}_1.5_$k "step 17, second seed set (first: OPEN by the frozen rule): presence penalty 1.5, W4 $a, $k" "bash $W/E-0194/code/run194y.sh w4:$a:1.5:$k" $([ $a = EX ] || echo fp8); done; done
gz w_k23 k23_DF_g "step 23 smoke: realised loss of old content in HX1017 and DB7 with the 77 slowest heads at 5 % per write" "bash $W/E-0194/code/run194z.sh smoke"
for k in 0a 0b 1a 1b; do for a in LPN L00 LP4; do gz w_${a}_$k f${a}_$k "step 22: exact state, C9's forgetting with the heads of HX1017 added (LPN), its own taken out (L00), only the 4 of the 22 added (LP4): $a, seed set $k" "bash $W/E-0191/code/run191u.sh f${a}_$k:$a:HX1017"; done; done
for k in 0a 0b 1a 1b; do for a in HF DF; do gz w_${a}_$k f${a}_$k "step 23: real codec, the same forgetting (77 slowest heads, 5 % per write) set in HX1017 (HF) and DB7 (DF): $a, seed set $k" "bash $W/E-0194/code/run194z.sh $a $k"; done; done
for k in 0a 0b 1a 1b; do gz w_D9u_$k fD9u_$k "step 25: real codec, D9 widths unchanged (brake heads remember), weak writes compensated, twin of C9u, seed set $k" "bash $W/E-0194/code/run194c2.sh $k"; gz w_E77_$k fE77_$k "step 24: exact, the 77 heads of largest accuracy-free estimate lose old content, against the 77 slowest, seed set $k" "bash $W/E-0191/code/run191u.sh fE77_$k:E77:HX1017"; done
for a in C9 D9; do [ -f $Y/law/${a}u.jsonl.gain.npz ] || gz w_law$a law_$a "step 21 / 25 check (partner p9): law of one write of $a before and after the compensation: does forgetting stay?" "bash $W/E-0194/code/run194l.sh $a"; done
for k in 00 01 02 03 04 05 06 07; do [ -f $Y/b/HF_$k.jsonl.info.json ] || gz w_bHF_$k bHF_$k "step 26: benchmark items, HX1017 7 MB + forgetting in the 77 slowest heads, chunk $k" "bash $W/E-0194/code/run194bh.sh $k"; done
for k in 0a 0b 1a 1b; do for a in C9v C9t; do gz w_${a}_$k f${a}_$k "step 27: real codec, C9 cured in all heads but (8,28) (9,18) (0,31) (C9v) or in these only (C9t): $a, seed set $k" "bash $W/E-0194/code/run194c3.sh $a $k"; done; done
for k in 00 01 02 03 04 05 06 07; do [ -f $Y/b/D22_$k.jsonl.info.json ] || gz w_bD22_$k bD22_$k "step 28: benchmark items, DB7 7 MB + the forgetting of HX1017's 22 heads, chunk $k" "bash $W/E-0194/code/run194bd.sh $k"; done
[ -f $Y/b/p29_smoke.jsonl.info.json ] || gz w_p29s p29_smoke "step 29 smoke: loss by source, shadow state equals the state for whole-source rows" "bash $W/E-0194/code/run194p2.sh smoke"
if [ -f $Y/b/p29_smoke.ok ]; then for k in PA_z0 PA_z1 PG_z0 PG_z1 PP_z0 PP_z1 PA_m PG_m; do [ -f $Y/b/p29_$k.jsonl.info.json ] || gz w_p29_$k p29_$k "step 29: exact state, forgetting of the 77 slowest heads by source, benchmark items, $k" "bash $W/E-0194/code/run194p2.sh $k"; done; fi
if [ -f $Y/b/p29_smoke.ok ]; then for k in EA_z0 EA_z1 EG_z0 EG_z1 EA_m EG_m; do [ -f $Y/b/p29_$k.jsonl.info.json ] || gz w_p29_$k p29_$k "step 30: exact state, forgetting of the 77 heads that act on closing (E77), by source, benchmark items, $k" "bash $W/E-0194/code/run194p2.sh $k"; done; fi
for a in C9u HC; do for k in 00 01 02 03 04 05 06 07; do [ -f $Y/b/${a}_$k.jsonl.info.json ] || gz w_b${a}_$k b${a}_$k "step 31: benchmark items, weak writes compensated at unchanged widths, plan $a, chunk $k" "bash $W/E-0194/code/run194be.sh $a $k"; done; done
[ -f $Y/b/p32_smoke.jsonl.info.json ] || gz w_p32s p32_smoke "step 32 smoke: loss of old content only while thinking" "bash $W/E-0194/code/run194p4.sh smoke"
if [ -f $Y/b/p32_smoke.ok ]; then for k in ET_z0 ET_z1 PT_z0 PT_z1 EB_z0 EB_z1 ET_m PT_m; do [ -f $Y/b/p32_$k.jsonl.info.json ] || gz w_p32_$k p32_$k "step 32: exact state, forgetting only while thinking (EB: throughout), benchmark items, $k" "bash $W/E-0194/code/run194p4.sh $k"; done; fi
for k in 0a 0b 1a 1b; do gz w_LC9v_$k fLC9v_$k "step 33: exact state + full measured law of the cured C9 (three fast heads as uncured), seed set $k" "bash $W/E-0191/code/run191u.sh fLC9v_$k:LC9v:HX1017"; done
for k in 00 01 02 03 04 05 06 07; do [ -f $Y/b/D9u_$k.jsonl.info.json ] || gz w_bD9u_$k bD9u_$k "step 34: benchmark items, twin plan D9 whose brake heads remember, weak writes compensated, chunk $k" "bash $W/E-0194/code/run194be2.sh D9u $k"; done
[ -f $Y/b/p36_smoke.jsonl.info.json ] || gz w_p36s p36_smoke "step 36 smoke: compensated writes + loss only while thinking in the 7 MB codec" "bash $W/E-0194/code/run194r.sh p36_smoke"
if [ -f $Y/b/p36_smoke.ok ]; then for a in HET HPT; do for k in 0a 0b 1a 1b; do gz w_f${a}_$k f${a}_$k "step 36: 7 MB, compensated writes + forgetting only while thinking, $a, development prompts $k" "bash $W/E-0194/code/run194r.sh f${a}_$k"; done
for k in 00 01 02 03 04 05 06 07; do [ -f $Y/b/${a}_$k.jsonl.info.json ] || gz w_b${a}_$k b${a}_$k "step 36: 7 MB, compensated writes + forgetting only while thinking, $a, benchmark items $k" "bash $W/E-0194/code/run194r.sh b${a}_$k"; done; done; fi
[ -f $Y/b/e35_ET.jsonl.info.json ] || gz w_e35a e35_a "step 35: texts that ended inside the thinking go on after </think>: ET PT RSR" "bash $W/E-0194/code/run194e.sh ET PT RSR"
[ -f $Y/b/e35_C9u.jsonl.info.json ] || gz w_e35b e35_b "step 35: same, HC C9u D22" "bash $W/E-0194/code/run194e.sh HC C9u D22"
for k in m z0 z1; do [ -f $Y/b/p37_K2_$k.jsonl.info.json ] || gz w_p37_$k p37_K2_$k "step 37: exact state, all decays doubled (2611.40077), benchmark items $k" "bash $W/E-0194/code/run194k2.sh p37_K2_$k"; done
for k in 0a 0b 1a 1b; do gz w_fK2_$k fK2_$k "step 37: exact state, all decays doubled (2611.40077), development prompts $k" "bash $W/E-0194/code/run194k2.sh fK2_$k"; done
[ -f $Y/b/e35_DBR.jsonl.info.json ] || gz w_e35c e35_c "step 35: same, D9u DBR" "bash $W/E-0194/code/run194e2.sh D9u DBR"
for a in LMa0 LVa0 LMar; do for k in 0a 0b 1a 1b; do gz w_${a}_$k f${a}_$k "step 38: exact state, law of C9 measured / cured, 2 x 2 ($a), seed set $k" "bash $W/E-0191/code/run191u.sh f${a}_$k:$a:HX1017"; done; done
for n in e35_HET_c0 e35_HET_c1 e35_HET_c2 e35f_HET_c0 e35f_HET_c1 e35f_HC_c0; do [ -f $Y/b/$n.jsonl.info.json ] || gz w_$n $n "step 35 for step 36: texts that ended inside the thinking go on after </think>, $n" "bash $W/E-0194/code/run194e3.sh $n"; done
for k in 0a 0b 1a 1b; do gz w_LMau_$k fLMau_$k "step 38, fifth arm: exact state + full measured law of C9 as deployed, seed set $k" "bash $W/E-0191/code/run191u.sh fLMau_$k:LMau:HX1017"; done
for n in e35_HPT_c0 e35_HPT_c1; do [ -f $Y/../E-0191/specs/$n.json ] || continue; [ -f $Y/b/$n.jsonl.info.json ] || gz w_$n $n "step 35 for step 36: texts that ended inside the thinking go on after </think>, $n" "bash $W/E-0194/code/run194e3.sh $n"; done
for n in e35f_HPT_c0; do [ -f $Y/../E-0191/specs/$n.json ] || continue; [ -f $Y/b/$n.jsonl.info.json ] || gz w_$n $n "step 35 for step 36: texts that ended inside the thinking go on after </think>, $n" "bash $W/E-0194/code/run194e3.sh $n"; done
