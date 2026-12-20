source /SSD/actquant_rloop/E-0181/code/env171e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0181/out; python3 -u /SSD/actquant_rloop/E-0181/code/eqk171.py ${OUTN:-eqk.json} ${N:-256} ${S:-6} ${LAYERS:-all} ${ONLY:--1} ${R:-15} > ${OUTN:-eqk}.log 2>&1; tail -5 ${OUTN:-eqk}.log
