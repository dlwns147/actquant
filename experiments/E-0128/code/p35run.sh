#!/bin/bash
# E-0128 p35 worker (gs15 aqrl_main). usage: p35run.sh <gpu>. Claim-based; any number of workers (one per free GPU) may run it. A GPU job starts only if the GPU has < 100 MiB used.
# Jobs: items(CPU) gen corpus(CPU) calib_w calib_m teacher_w teacher_m u_w_<shard>.. u_m_<shard>.. post(CPU). Accuracy runs are launched separately (p12acc.sh) after plans exist.
G=$1; X=/SSD/actquant_rloop/E-0128; W16=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; T0=$(date +%s)
cd $X || exit 1; export TRITON_CACHE_DIR=/tmp/triton35_$G; mkdir -p p35/claims p35/done p35/cells_w p35/cells_m logs
JL=$X/jobs_gs15.jsonl; SH=$(ls p34/shards | sed s/.txt//)
JOBS="items gen corpus calib_w calib_m teacher_w teacher_m $(for c in w m; do for s in $SH; do echo u_${c}_$s; done; done | paste -sd' ') post"
gpu_free() { U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ]; }
dep_ok() {
  case $1 in
    items) return 0;; gen) [ -e p35/done/items ];; corpus) [ -e p35/done/gen ];;
    calib_*|teacher_*) [ -e p35/done/corpus ];;
    u_w_*) [ -e p35/done/teacher_w ];; u_m_*) [ -e p35/done/teacher_m ];;
    post) [ -e p35/done/calib_w ] && [ -e p35/done/calib_m ] || return 1; for c in w m; do for s in $SH; do [ -e p35/done/u_${c}_$s ] || return 1; done; done;;
  esac
}
needs_gpu() { case $1 in items|corpus|post) return 1;; *) return 0;; esac; }
run_job() {
  J=$1; RID=E-0128-p35-$J; s=$(date +%s); echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"started\", \"t\": $s, \"gpu\": $G}" >> $JL
  case $J in
    items) ( source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; python3 code/p35_items.py ) > logs/$RID.log 2>&1;;
    gen) ( source code/env128g.sh; cd /SSD/actquant_rloop/E-0118 && CUDA_VISIBLE_DEVICES=$G python -u code/gen118.py --arm A0 --items $X/p35/items_cal.json --out $X/p35/gen --k 0 --seed-base 135000 --cap 16384 --max-seqs 64 --tag w16 --model $W16 ) > logs/$RID.log 2>&1;;
    corpus) ( source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; python code/p35_corpus.py ) > logs/$RID.log 2>&1;;
    calib_w|calib_m) c=${J#calib_}; ( source /SSD/actquant_rloop/work/rloop/experiments/E-0067/code/env.sh; export CUDA_VISIBLE_DEVICES=$G
         if [ $c = m ]; then python -u code/calib119.py --model $W16 --corpus p35/calib_math_ids.pt --out p35/calib_m.pt; else python -u code/calib119.py --model $W16 --out p35/calib_w.pt; fi ) > logs/$RID.log 2>&1;;
    teacher_w|teacher_m) c=${J#teacher_}; ( source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G
         python -u code/strided128_p8.py --traces p35/traces_$c.json --items p35/items_$c.json --cells A0:0 --model $W16 --dump-teacher p35/teacher_$c.pt --strides 128 --out p35/tmp_teacher_$c ) > logs/$RID.log 2>&1;;
    u_*) c=${J:2:1}; S=${J:4}; ( source code/env128g.sh; export CUDA_VISIBLE_DEVICES=$G; CELLS=$(sed s#.*#PLAN=p9/urun=\&:1000# p34/shards/$S.txt | paste -sd,)
         python -u code/strided128_p8.py --traces p35/traces_$c.json --items p35/items_$c.json --teacher-file p35/teacher_$c.pt --model $W16 --strides 128 --keep --out p35/cells_$c --cells "$CELLS" ) > logs/$RID.log 2>&1;;
    post) ( source code/env128g.sh; python3 code/p35_post.py ) > logs/$RID.log 2>&1;;
  esac
  rc=$?; echo "{\"run_id\": \"$RID\", \"exp\": \"E-0128\", \"event\": \"end\", \"t\": $(date +%s), \"gpu\": $G, \"rc\": $rc, \"start\": $s}" >> $JL
  return $rc
}
while true; do
  [ $(( $(date +%s) - T0 )) -gt 36000 ] && { echo "time limit"; exit 2; }
  alld=1; prog=0
  for J in $JOBS; do
    [ -e p35/done/$J ] && continue; alld=0
    dep_ok $J || continue
    if needs_gpu $J; then gpu_free || continue; fi
    mkdir p35/claims/$J 2>/dev/null || continue
    if run_job $J; then touch p35/done/$J; else rmdir p35/claims/$J; echo "job $J failed (log logs/E-0128-p35-$J.log)"; exit 1; fi
    prog=1; break
  done
  [ $alld = 1 ] && break
  [ $prog = 0 ] && sleep 30
done
echo "worker $G done"
