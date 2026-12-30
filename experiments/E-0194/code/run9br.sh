#!/bin/bash
# run9b.sh STAGE.. (inside the container of kjob_9b.sh, one GPU, one after another; a finished part is not run again): the 9B through the 4B's own programs
#  ref          the uncompressed 9B (W4 weights, BF16 state and KV, vLLM) on the 100 counter texts (ref268.py)          -> E-0194/b/ref268_A.jsonl
#  law2 law3 law4 law6     write law and constants of one width with NOTHING forgotten, three passes (q9_gpu.sh law W none) -> E-0194/q9/{law,coef}
#  smokep       constants file of the price program (price102.py const), the check of its scan (price271f.py bench), one text priced
#  pLO-HI       prices of all 768 heads and 64 KV units at the three cuts, texts LO:HI (price271f.py)                     -> E-0191/out/f/p179h_k1_LO-HI.npz
#  plans        plan files of the 9B (plans9b.py; every stage that needs them starts with it)
#  s179ky s179kn s179ka s179kf     smokes of X, N, A (H, I), G with every check on        q179t69..    an arm on the counters: X.. k194.sh, N.. k184.sh, A.. H.. I.. k214.sh, G.. k100_179.sh
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; export C9=$C; Q=$A/E-0194/q9; rc=0; [ "${E170_DM:-}" = 1 ] || { echo "E170_DM is not 1"; exit 2; }
[ -f $Q/export_meta.json ] && grep -q '"hidden_size": 4096' $A/models/q35_4b_w4awqclipstd_bf16/config.json || { echo "the 9B's tree is not mounted"; exit 2; }
nvidia-smi -L; python -u $C/rebuild9b.py make || exit 3
export M4B=$Q/q35_9b_w4awqclipstd_bf16 W4Q=$Q/w4-awqclipstd-packed.safetensors E190_TAB=$A/E-0190/out/basis_all/rsr_table_all.npz
# the engine's entry points start through q9_run.py (packed W4 of the 9B; asserts hidden 4,096 and packed = loaded weights in 200 linears), also inside the 4B's nested scripts
python() { if [ "${1:-}" = -u ] && [[ ${2:-} == */go183.py || ${2:-} == */refill[0-9]*.py ]]; then command python -u $C9/q9_run.py "${@:2}"; else command python "$@"; fi; }; export -f python
price() { ( cd $A/E-0191; export PYTHONPATH=$C:${PYTHONPATH:-} KVC=KIVI179 KREF=4 S=1152,4224,6144 SEED=0 KVSIGN=1 STATE=1; n=p179h_k1_$1; L=logs/f_$n.log; t=$SECONDS
 [ -f out/f/$n.npz ] && [ "$(tail -n 1 $L 2>/dev/null)" = ok ] && { echo "$n is there"; exit 0; }
 python -u $C/price271f.py out/f/$n.npz r104_0,r104_1 E ${1%-*} ${1#*-} 1 > $L 2>&1 && python -u $C/price179h.py check out/f/$n.npz > $L.chk 2>&1 && { grep "^texts" $L; grep -o "^[0-9].* peak [0-9]* GB" $L; tail -n 1 $L.chk; echo "$n ok, $((SECONDS-t)) s"; } || { tail -n 15 $L | cut -c1-500; tail -n 5 $L.chk 2>/dev/null; echo "$n FAIL"; exit 1; } ); }
plans() { [ -f $A/E-0194/wid9b.json ] || { echo 'no wid9b.json: python3 mk9b.py plans first'; return 1; }; python3 $C/plans9b.py; }
for j in "$@"; do case $j in
 plans) plans || rc=1;;
 ref) bash $C/run268a.sh || rc=1;;
 law[2346]) bash $C/q9_gpu.sh law ${j#law} none > $Q/logs/$j.none.txt 2>&1 && echo "$j ok (numbers in q9/logs/$j.none.txt, not shown)" || { tail -n 3 $Q/logs/$j.none.txt; echo "$j FAIL"; rc=1; };;
 refit[2346]) bash $C/q9_gpu9r.sh refitw ${j#refit} > $Q/logs/$j.none.txt 2>&1 && echo "$j ok" || { tail -n 5 $Q/logs/$j.none.txt; echo "$j FAIL"; rc=1; };;
 smokep) plans || exit 4; L=$A/E-0191/logs/smokep.log; [ -f $A/E-0191/out/coef/P75_const.npz ] || PYTHONPATH=$C:$PYTHONPATH python -u $C/price102.py const > $L 2>&1 || { tail -n 5 $L; exit 4; }
   PYTHONPATH=$C:$PYTHONPATH KVC=KIVI179 KREF=4 S=4224 SEED=0 KVSIGN=1 STATE=1 python -u $C/price271f.py bench 2>&1 | grep "^BENCH\|^largest\|^new\|^old" | cut -c1-300; price 0-1 || rc=1;;
 p[0-9]*-[0-9]*) price ${j#p} || rc=1;;
 *) plans || exit 4; bash $C/seed180.sh $A/E-0194/triton/union180.tar; case $j in s179ky|q179t69X*) k=k194.sh;; s179kn|q179t69N*) k=k184.sh;; s179ka|q179t69[AHI]*) k=k214.sh;; q179t69G*) k=k100_179.sh;; s179kf) k=run179k.sh;; *) echo "bad stage $j"; exit 2;; esac; bash $C/$k $j || rc=1;;
esac; done; exit $rc
