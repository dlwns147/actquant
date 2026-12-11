#!/bin/bash
# exec_7: arm 6 lane on one GPU: lane94p.sh <gpu> mem <s,s,..> | smoke <s> | run <s>   (run resume-safe; B 24, n 300, cap 16384)
G=$1; MODE=$2; S=$3
E94=/SSD/actquant_rloop/work/rloop/experiments/E-0094; E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; R=$E94/results
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)" -ge 1024 ] && { echo "lane: GPU $G busy"; exit 4; }
mkdir $R/logs/gpu$G.lock 2>/dev/null || { echo "GPU $G locked"; exit 4; }
trap "rmdir $R/logs/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; source $E93/code/env.sh; export PYTHONPATH=$E94/code:$PYTHONPATH; cd $TF5
case $MODE in
  mem) mkdir -p $R/probes; python -u $E94/code/run94pg.py --arm T24a_prog --out $R/smoke/prog_mem --s 0 --slist $S --memonly $R/probes/${MEMOUT:-prog_mem.json} ;;
  smoke1) mkdir -p $R/smoke/prog; python -u $E94/code/run94pg.py --arm T24a_prog --out $R/smoke/prog --s $S --smoke 4 --B 1 --tag _B1 --cap 600 ;;
  smoke8) mkdir -p $R/smoke/prog; python -u $E94/code/run94pg.py --arm T24a_prog --out $R/smoke/prog --s $S --smoke 4 --B 8 --tag _B8 --cap 600 ;;
  run) mkdir -p $R/math; python -u $E94/code/run94pg.py --arm T24a_prog --out $R/math --n 300 --B 24 --cap 16384 --s $S ;;
esac
